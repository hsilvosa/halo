"""Triton kernels for Muse Glimmer 30B:
  1. Centered RMSNorm ``(1 + w) * norm(x)`` and fused ``residual + centered_rmsnorm(x)``
     with conditional ``dw`` (skipped when weights are frozen under LoRA).
  2. Fused QK weightless RMSNorm + ``qk_scale_factor`` + RoPE + transpose ``(B, T, H, D) -> (B, H, T, D)``
     in one joint Q+K kernel launch (forward & backward).
  3. Fused attention output gate ``attn_out * sigmoid(gate)`` handling arbitrary ``(B, T, H, D)`` layout
     without intermediate ``.contiguous()`` copies.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


def _rms_launch_params(n_cols: int) -> tuple[int, int]:
    block_n = triton.next_power_of_2(n_cols)
    if block_n <= 1024:
        return block_n, 4
    if block_n <= 4096:
        return block_n, 8
    return block_n, 8


# ---------------------------------------------------------------------------
# 1. Centered RMSNorm: (1 + w) * x * rsqrt(mean(x^2) + eps) [+ residual]
# ---------------------------------------------------------------------------


@triton.jit
def _centered_rmsnorm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    rstd_ptr,
    stride_x,
    stride_res,
    stride_out,
    n_cols,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + row, rstd)

    normed = x * rstd * (1.0 + w)
    out = normed.to(out_ptr.dtype.element_ty)
    if HAS_RESIDUAL:
        res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0)
        out = res + out
    tl.store(out_ptr + row * stride_out + cols, out, mask=mask)


@triton.jit
def _centered_rmsnorm_bwd_dx_kernel(
    dy_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    dx_ptr,
    partial_dw_ptr,
    stride_dy,
    stride_x,
    stride_dx,
    n_rows,
    n_cols,
    rows_per_group,
    COMPUTE_DW: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    group_id = tl.program_id(0).to(tl.int64)
    row_start = group_id * rows_per_group
    row_end = tl.minimum(row_start + rows_per_group, n_rows)

    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w1 = 1.0 + w
    if COMPUTE_DW:
        dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for row in range(row_start, row_end):
        dy = tl.load(dy_ptr + row * stride_dy + cols, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row)

        dy_w = dy * w1
        c = (tl.sum(dy_w * x, axis=0) / n_cols) * (rstd * rstd)
        dx = (dy_w - x * c) * rstd
        tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)

        if COMPUTE_DW:
            dw_acc += dy * (x * rstd)

    if COMPUTE_DW:
        tl.store(partial_dw_ptr + group_id * n_cols + cols, dw_acc, mask=mask)


def _centered_rmsnorm_eager(
    x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    x_f = x.float()
    normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    out = (normed * (1.0 + weight.float())).to(x.dtype)
    return residual + out if residual is not None else out


class _FusedCenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x_2d = x.contiguous().view(-1, n_cols)
        n_rows = x_2d.shape[0]
        has_res = residual is not None
        res_2d = residual.contiguous().view(n_rows, n_cols) if has_res else x_2d

        out = torch.empty_like(x_2d)
        rstd = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_n, num_warps = _rms_launch_params(n_cols)

        _centered_rmsnorm_fwd_kernel[(n_rows,)](
            x_2d,
            res_2d,
            weight,
            out,
            rstd,
            x_2d.stride(0),
            res_2d.stride(0),
            out.stride(0),
            n_cols,
            eps,
            HAS_RESIDUAL=has_res,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, weight, rstd)
        ctx.orig_shape = orig_shape
        ctx.has_res = has_res
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, weight, rstd = ctx.saved_tensors
        n_rows, n_cols = x_2d.shape
        dy_2d = grad_output.contiguous().view(n_rows, n_cols)
        dx = torch.empty_like(x_2d)

        needs_dx = ctx.needs_input_grad[0]
        needs_res = ctx.has_res and ctx.needs_input_grad[1]
        needs_dw = ctx.needs_input_grad[2]

        if not (needs_dx or needs_dw):
            d_res = grad_output if needs_res else None
            return None, d_res, None, None

        block_n, num_warps = _rms_launch_params(n_cols)
        if needs_dw:
            # Cap partial groups at 128 so dw sum is deterministic and tiny
            n_groups = min(128, n_rows)
            rows_per_group = (n_rows + n_groups - 1) // n_groups
            n_groups = (n_rows + rows_per_group - 1) // rows_per_group
            partial_dw = torch.empty((n_groups, n_cols), device=x_2d.device, dtype=torch.float32)
        else:
            rows_per_group = 1
            n_groups = n_rows
            partial_dw = weight  # unused placeholder

        _centered_rmsnorm_bwd_dx_kernel[(n_groups,)](
            dy_2d,
            x_2d,
            weight,
            rstd,
            dx,
            partial_dw,
            dy_2d.stride(0),
            x_2d.stride(0),
            dx.stride(0),
            n_rows,
            n_cols,
            rows_per_group,
            COMPUTE_DW=needs_dw,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )

        d_x = dx.view(ctx.orig_shape) if needs_dx else None
        d_res = grad_output if needs_res else None
        d_w = partial_dw.sum(dim=0).to(weight.dtype) if needs_dw else None
        return d_x, d_res, d_w, None


def fused_centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if not x.is_cuda or x.shape[-1] > 16384:
        return _centered_rmsnorm_eager(x, None, weight, eps)
    return _FusedCenteredRMSNorm.apply(x, None, weight, float(eps))


def fused_centered_rmsnorm_residual_add(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    if not x.is_cuda or x.shape[-1] > 16384:
        return _centered_rmsnorm_eager(x, residual, weight, eps)
    return _FusedCenteredRMSNorm.apply(x, residual, weight, float(eps))


# ---------------------------------------------------------------------------
# 2. Fused QK Weightless RMSNorm + Scale + RoPE + (B, T, H, D) -> (B, H, T, D)
# ---------------------------------------------------------------------------


@triton.jit
def _qk_norm_scale_rope_fwd_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_qob,
    stride_qoh,
    stride_qot,
    stride_kob,
    stride_koh,
    stride_kot,
    stride_cb,
    stride_ct,
    T,
    H_q,
    H_k,
    eps,
    qk_scale,
    HAS_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
):
    bt = tl.program_id(0).to(tl.int64)
    h_idx = tl.program_id(1).to(tl.int64)
    b = bt // T
    t = bt % T

    offs = tl.arange(0, HALF_D)
    is_q = h_idx < H_q

    if is_q:
        in_base = b * stride_qb + t * stride_qt + h_idx * stride_qh
        in_ptr = q_ptr + in_base
        scale = qk_scale
    else:
        hk = h_idx - H_q
        in_base = b * stride_kb + t * stride_kt + hk * stride_kh
        in_ptr = k_ptr + in_base
        scale = 1.0

    x1 = tl.load(in_ptr + offs).to(tl.float32)
    x2 = tl.load(in_ptr + offs + HALF_D).to(tl.float32)

    mean_sq = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / (2 * HALF_D)
    rstd = tl.rsqrt(mean_sq + eps)

    if is_q:
        tl.store(rstd_q_ptr + bt * H_q + h_idx, rstd)
        out_ptr = q_out_ptr + b * stride_qob + h_idx * stride_qoh + t * stride_qot
    else:
        hk = h_idx - H_q
        tl.store(rstd_k_ptr + bt * H_k + hk, rstd)
        out_ptr = k_out_ptr + b * stride_kob + hk * stride_koh + t * stride_kot

    # Match upstream: MuseGlimmerRMSNorm casts normalized output to input dtype, then scales.
    dtype_el = q_out_ptr.dtype.element_ty
    y1 = (x1 * rstd).to(dtype_el).to(tl.float32) * scale
    y2 = (x2 * rstd).to(dtype_el).to(tl.float32) * scale

    if HAS_ROPE:
        c_base = b * stride_cb + t * stride_ct
        c1 = tl.load(cos_ptr + c_base + offs).to(tl.float32)
        c2 = tl.load(cos_ptr + c_base + offs + HALF_D).to(tl.float32)
        s1 = tl.load(sin_ptr + c_base + offs).to(tl.float32)
        s2 = tl.load(sin_ptr + c_base + offs + HALF_D).to(tl.float32)
        y1_r = y1.to(dtype_el).to(tl.float32)
        y2_r = y2.to(dtype_el).to(tl.float32)
        o1 = y1_r * c1 - y2_r * s1
        o2 = y2_r * c2 + y1_r * s2
    else:
        o1 = y1
        o2 = y2

    tl.store(out_ptr + offs, o1.to(dtype_el))
    tl.store(out_ptr + offs + HALF_D, o2.to(dtype_el))


@triton.jit
def _qk_norm_scale_rope_bwd_kernel(
    dq_out_ptr,
    dk_out_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    rstd_q_ptr,
    rstd_k_ptr,
    dq_ptr,
    dk_ptr,
    stride_qob,
    stride_qoh,
    stride_qot,
    stride_kob,
    stride_koh,
    stride_kot,
    stride_qb,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_dqb,
    stride_dqt,
    stride_dqh,
    stride_dkb,
    stride_dkt,
    stride_dkh,
    stride_cb,
    stride_ct,
    T,
    H_q,
    H_k,
    qk_scale,
    HAS_ROPE: tl.constexpr,
    HALF_D: tl.constexpr,
):
    bt = tl.program_id(0).to(tl.int64)
    h_idx = tl.program_id(1).to(tl.int64)
    b = bt // T
    t = bt % T

    offs = tl.arange(0, HALF_D)
    is_q = h_idx < H_q

    if is_q:
        dy_ptr = dq_out_ptr + b * stride_qob + h_idx * stride_qoh + t * stride_qot
        x_ptr = q_ptr + b * stride_qb + t * stride_qt + h_idx * stride_qh
        dx_ptr = dq_ptr + b * stride_dqb + t * stride_dqt + h_idx * stride_dqh
        rstd = tl.load(rstd_q_ptr + bt * H_q + h_idx)
        scale = qk_scale
    else:
        hk = h_idx - H_q
        dy_ptr = dk_out_ptr + b * stride_kob + hk * stride_koh + t * stride_kot
        x_ptr = k_ptr + b * stride_kb + t * stride_kt + hk * stride_kh
        dx_ptr = dk_ptr + b * stride_dkb + t * stride_dkt + hk * stride_dkh
        rstd = tl.load(rstd_k_ptr + bt * H_k + hk)
        scale = 1.0

    dy1 = tl.load(dy_ptr + offs).to(tl.float32)
    dy2 = tl.load(dy_ptr + offs + HALF_D).to(tl.float32)

    if HAS_ROPE:
        c_base = b * stride_cb + t * stride_ct
        c1 = tl.load(cos_ptr + c_base + offs).to(tl.float32)
        c2 = tl.load(cos_ptr + c_base + offs + HALF_D).to(tl.float32)
        s1 = tl.load(sin_ptr + c_base + offs).to(tl.float32)
        s2 = tl.load(sin_ptr + c_base + offs + HALF_D).to(tl.float32)
        g1 = (dy1 * c1 + dy2 * s2) * scale
        g2 = (dy2 * c2 - dy1 * s1) * scale
    else:
        g1 = dy1 * scale
        g2 = dy2 * scale

    x1 = tl.load(x_ptr + offs).to(tl.float32)
    x2 = tl.load(x_ptr + offs + HALF_D).to(tl.float32)

    c = ((tl.sum(g1 * x1, axis=0) + tl.sum(g2 * x2, axis=0)) / (2 * HALF_D)) * (rstd * rstd)
    dx1 = (g1 - x1 * c) * rstd
    dx2 = (g2 - x2 * c) * rstd

    dtype_el = dx_ptr.dtype.element_ty
    tl.store(dx_ptr + offs, dx1.to(dtype_el))
    tl.store(dx_ptr + offs + HALF_D, dx2.to(dtype_el))


class _FusedQKNormScaleRope(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        qk_scale_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q: (B, T, H_q, D), k: (B, T, H_k, D)
        B, T, H_q, D = q.shape
        H_k = k.shape[2]
        assert D % 2 == 0 and (D // 2) & (D // 2 - 1) == 0, f"Expected power-of-2 half head_dim, got D={D}"
        half_d = D // 2

        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.stride(-1) != 1:
            k = k.contiguous()

        q_out = torch.empty((B, H_q, T, D), device=q.device, dtype=q.dtype)
        k_out = torch.empty((B, H_k, T, D), device=k.device, dtype=k.dtype)
        rstd_q = torch.empty((B * T, H_q), device=q.device, dtype=torch.float32)
        rstd_k = torch.empty((B * T, H_k), device=k.device, dtype=torch.float32)

        has_rope = cos is not None and sin is not None
        if has_rope:
            if cos.stride(-1) != 1:
                cos = cos.contiguous()
            if sin.stride(-1) != 1:
                sin = sin.contiguous()
            stride_cb = 0 if cos.shape[0] == 1 else cos.stride(0)
            stride_ct = cos.stride(1)
            cos_arg, sin_arg = cos, sin
        else:
            stride_cb = stride_ct = 0
            cos_arg = sin_arg = q  # unused

        grid = (B * T, H_q + H_k)
        _qk_norm_scale_rope_fwd_kernel[grid](
            q,
            k,
            cos_arg,
            sin_arg,
            q_out,
            k_out,
            rstd_q,
            rstd_k,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_out.stride(0),
            k_out.stride(1),
            k_out.stride(2),
            stride_cb,
            stride_ct,
            T,
            H_q,
            H_k,
            eps,
            qk_scale_factor,
            HAS_ROPE=has_rope,
            HALF_D=half_d,
            num_warps=2,
        )

        if has_rope:
            ctx.save_for_backward(q, k, cos, sin, rstd_q, rstd_k)
        else:
            ctx.save_for_backward(q, k, rstd_q, rstd_k)
        ctx.has_rope = has_rope
        ctx.qk_scale_factor = qk_scale_factor
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        if ctx.has_rope:
            q, k, cos, sin, rstd_q, rstd_k = ctx.saved_tensors
            stride_cb = 0 if cos.shape[0] == 1 else cos.stride(0)
            stride_ct = cos.stride(1)
            cos_arg, sin_arg = cos, sin
        else:
            q, k, rstd_q, rstd_k = ctx.saved_tensors
            stride_cb = stride_ct = 0
            cos_arg = sin_arg = q

        B, T, H_q, D = q.shape
        H_k = k.shape[2]
        half_d = D // 2

        if dq_out.stride(-1) != 1:
            dq_out = dq_out.contiguous()
        if dk_out.stride(-1) != 1:
            dk_out = dk_out.contiguous()

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)

        grid = (B * T, H_q + H_k)
        _qk_norm_scale_rope_bwd_kernel[grid](
            dq_out,
            dk_out,
            q,
            k,
            cos_arg,
            sin_arg,
            rstd_q,
            rstd_k,
            dq,
            dk,
            dq_out.stride(0),
            dq_out.stride(1),
            dq_out.stride(2),
            dk_out.stride(0),
            dk_out.stride(1),
            dk_out.stride(2),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            stride_cb,
            stride_ct,
            T,
            H_q,
            H_k,
            ctx.qk_scale_factor,
            HAS_ROPE=ctx.has_rope,
            HALF_D=half_d,
            num_warps=2,
        )
        return dq, dk, None, None, None, None


def fused_qk_norm_scale_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    qk_scale_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not q.is_cuda or q.shape[-1] != 128:
        q_t = q.transpose(1, 2)
        k_t = k.transpose(1, 2)
        q_n = torch.nn.functional.rms_norm(q_t, (q_t.shape[-1],), None, eps) * qk_scale_factor
        k_n = torch.nn.functional.rms_norm(k_t, (k_t.shape[-1],), None, eps)
        if cos is not None and sin is not None:
            c = cos.unsqueeze(1)
            s = sin.unsqueeze(1)
            q1, q2 = q_n[..., : q_n.shape[-1] // 2], q_n[..., q_n.shape[-1] // 2 :]
            k1, k2 = k_n[..., : k_n.shape[-1] // 2], k_n[..., k_n.shape[-1] // 2 :]
            q_n = (q_n * c) + (torch.cat((-q2, q1), dim=-1) * s)
            k_n = (k_n * c) + (torch.cat((-k2, k1), dim=-1) * s)
        return q_n, k_n
    return _FusedQKNormScaleRope.apply(q, k, cos, sin, float(eps), float(qk_scale_factor))


# ---------------------------------------------------------------------------
# 3. Fused Attention Output Gate: out = attn_out * sigmoid(gate)
# ---------------------------------------------------------------------------


@triton.jit
def _attn_gate_fwd_kernel(
    attn_ptr,
    gate_ptr,
    out_ptr,
    stride_ab,
    stride_at,
    stride_ah,
    stride_gb,
    stride_gt,
    stride_ob,
    stride_ot,
    T,
    H,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    bt = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    b = bt // T
    t = bt % T

    hs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    ds = tl.arange(0, D)
    h_mask = hs < H

    a_offs = b * stride_ab + t * stride_at + hs[:, None] * stride_ah + ds[None, :]
    flat_cols = hs[:, None] * D + ds[None, :]
    g_offs = b * stride_gb + t * stride_gt + flat_cols
    o_offs = b * stride_ob + t * stride_ot + flat_cols

    mask = h_mask[:, None]
    attn = tl.load(attn_ptr + a_offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + g_offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(gate)
    out = attn * sig.to(out_ptr.dtype.element_ty).to(tl.float32)
    tl.store(out_ptr + o_offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _attn_gate_bwd_kernel(
    dy_ptr,
    attn_ptr,
    gate_ptr,
    dattn_ptr,
    dgate_ptr,
    stride_dyb,
    stride_dyt,
    stride_ab,
    stride_at,
    stride_ah,
    stride_gb,
    stride_gt,
    stride_dab,
    stride_dat,
    stride_dah,
    stride_dgb,
    stride_dgt,
    T,
    H,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    bt = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    b = bt // T
    t = bt % T

    hs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    ds = tl.arange(0, D)
    h_mask = hs < H

    flat_cols = hs[:, None] * D + ds[None, :]
    a_offs = b * stride_ab + t * stride_at + hs[:, None] * stride_ah + ds[None, :]
    da_offs = b * stride_dab + t * stride_dat + hs[:, None] * stride_dah + ds[None, :]
    g_offs = b * stride_gb + t * stride_gt + flat_cols
    dg_offs = b * stride_dgb + t * stride_dgt + flat_cols
    dy_offs = b * stride_dyb + t * stride_dyt + flat_cols

    mask = h_mask[:, None]
    dy = tl.load(dy_ptr + dy_offs, mask=mask, other=0.0).to(tl.float32)
    attn = tl.load(attn_ptr + a_offs, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + g_offs, mask=mask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(gate)
    d_attn = dy * sig
    d_gate = dy * attn * sig * (1.0 - sig)

    tl.store(dattn_ptr + da_offs, d_attn.to(dattn_ptr.dtype.element_ty), mask=mask)
    tl.store(dgate_ptr + dg_offs, d_gate.to(dgate_ptr.dtype.element_ty), mask=mask)


class _FusedAttnOutputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        # attn_output: (B, T, H, D) with stride(-1)==1; gate: (B, T, H*D)
        B, T, H, D = attn_output.shape
        if attn_output.stride(-1) != 1:
            attn_output = attn_output.contiguous()
        if gate.stride(-1) != 1:
            gate = gate.contiguous()

        out = torch.empty((B, T, H * D), device=attn_output.device, dtype=attn_output.dtype)
        block_h = 8
        grid = (B * T, triton.cdiv(H, block_h))
        _attn_gate_fwd_kernel[grid](
            attn_output,
            gate,
            out,
            attn_output.stride(0),
            attn_output.stride(1),
            attn_output.stride(2),
            gate.stride(0),
            gate.stride(1),
            out.stride(0),
            out.stride(1),
            T,
            H,
            D=D,
            BLOCK_H=block_h,
            num_warps=4,
        )
        ctx.save_for_backward(attn_output, gate)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        attn_output, gate = ctx.saved_tensors
        B, T, H, D = attn_output.shape
        if grad_output.stride(-1) != 1:
            grad_output = grad_output.contiguous()

        d_attn = torch.empty_like(attn_output)
        d_gate = torch.empty_like(gate)
        block_h = 8
        grid = (B * T, triton.cdiv(H, block_h))
        _attn_gate_bwd_kernel[grid](
            grad_output,
            attn_output,
            gate,
            d_attn,
            d_gate,
            grad_output.stride(0),
            grad_output.stride(1),
            attn_output.stride(0),
            attn_output.stride(1),
            attn_output.stride(2),
            gate.stride(0),
            gate.stride(1),
            d_attn.stride(0),
            d_attn.stride(1),
            d_attn.stride(2),
            d_gate.stride(0),
            d_gate.stride(1),
            T,
            H,
            D=D,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return d_attn, d_gate


def fused_attn_output_gate(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if not attn_output.is_cuda or attn_output.dim() != 4 or attn_output.shape[-1] > 256:
        b, t = gate.shape[:2]
        return attn_output.reshape(b, t, -1).contiguous() * torch.sigmoid(gate)
    return _FusedAttnOutputGate.apply(attn_output, gate)


# ---------------------------------------------------------------------------
# 4. Sequence-chunked BF16 fused linear + logit_scale + softcap + CE loss
# ---------------------------------------------------------------------------


@triton.jit
def _softcap_ce_fwd_bwd_inplace_kernel(
    logits_ptr,
    targets_ptr,
    loss_ptr,
    stride_row,
    V,
    logit_scale,
    softcap,
    COMPUTE_GRAD: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    t_idx = tl.load(targets_ptr + row).to(tl.int64)
    row_ptr = logits_ptr + row * stride_row
    pre_scale = logit_scale / softcap

    m = -float("inf")
    l = 0.0
    target_z = 0.0

    for v_start in range(0, V, BLOCK_V):
        offs = v_start + tl.arange(0, BLOCK_V)
        mask = offs < V
        x = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        t_val = tl.extra.cuda.libdevice.tanh(x * pre_scale)
        z = t_val * softcap
        z_masked = tl.where(mask, z, -float("inf"))
        m_tile = tl.max(z_masked, axis=0)
        m_new = tl.maximum(m, m_tile)
        l = l * tl.exp(m - m_new) + tl.sum(tl.where(mask, tl.exp(z_masked - m_new), 0.0), axis=0)
        m = m_new
        target_z += tl.sum(tl.where(offs == t_idx, z, 0.0), axis=0)

    lse = m + tl.log(l)
    nll = lse - target_z
    tl.store(loss_ptr + row, nll)

    if COMPUTE_GRAD:
        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            t_val = tl.extra.cuda.libdevice.tanh(x * pre_scale)
            z = t_val * softcap
            p = tl.exp(z - lse)
            d_z = p - tl.where(offs == t_idx, 1.0, 0.0)
            d_x = d_z * (1.0 - t_val * t_val) * logit_scale
            tl.store(row_ptr + offs, d_x.to(logits_ptr.dtype.element_ty), mask=mask)


class _FusedLinearSoftcapCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        active_hidden: torch.Tensor,
        weight: torch.Tensor,
        active_targets: torch.Tensor,
        logit_scale: float,
        softcap: float,
        chunk_size: int,
        compute_grad: bool,
    ) -> torch.Tensor:
        if not active_hidden.is_contiguous():
            active_hidden = active_hidden.contiguous()
        if not active_targets.is_contiguous():
            active_targets = active_targets.contiguous()

        n_rows = active_hidden.shape[0]
        if n_rows == 0:
            ctx.save_for_backward()
            return active_hidden.new_zeros((), dtype=torch.float32)

        vocab_size = weight.shape[0]
        max_m = min(chunk_size, n_rows)
        logits_buf = torch.empty((max_m, vocab_size), device=active_hidden.device, dtype=active_hidden.dtype)
        loss_buf = torch.empty((max_m,), device=active_hidden.device, dtype=torch.float32)
        grad_hidden = torch.empty_like(active_hidden) if compute_grad else None

        nll_sum = active_hidden.new_zeros((), dtype=torch.float32)
        for s in range(0, n_rows, chunk_size):
            e = min(s + chunk_size, n_rows)
            m = e - s
            buf = logits_buf[:m]
            torch.mm(active_hidden[s:e], weight.t(), out=buf)
            _softcap_ce_fwd_bwd_inplace_kernel[(m,)](
                buf,
                active_targets[s:e],
                loss_buf,
                buf.stride(0),
                vocab_size,
                logit_scale,
                softcap,
                COMPUTE_GRAD=compute_grad,
                BLOCK_V=4096,
                num_warps=8,
            )
            nll_sum = nll_sum + loss_buf[:m].sum()
            if compute_grad:
                torch.mm(buf, weight, out=grad_hidden[s:e])

        if compute_grad:
            ctx.save_for_backward(grad_hidden)
        else:
            ctx.save_for_backward()
        return nll_sum

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.saved_tensors or not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        (grad_hidden,) = ctx.saved_tensors
        grad_x = grad_output.to(grad_hidden.dtype) * grad_hidden
        return grad_x, None, None, None, None, None, None


def fused_linear_softcap_cross_entropy(
    active_hidden: torch.Tensor,
    weight: torch.Tensor,
    active_targets: torch.Tensor,
    logit_scale: float,
    softcap: float,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Compute scalar fp32 NLL sum over active rows without materializing full logits."""
    compute_grad = bool(torch.is_grad_enabled() and active_hidden.requires_grad)
    return _FusedLinearSoftcapCE.apply(
        active_hidden,
        weight,
        active_targets,
        float(logit_scale),
        float(softcap),
        int(chunk_size),
        compute_grad,
    )


# ---------------------------------------------------------------------------
# 5. Fast LoRA linear (addmm_ + [N, r] scaling + native_dropout)
# ---------------------------------------------------------------------------

try:
    from peft.tuners.lora.layer import Linear as _PeftLoraLinear
except ImportError:
    _PeftLoraLinear = None


class _FastLoRALinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_base: torch.Tensor,
        w_a: torch.Tensor,
        w_b: torch.Tensor,
        scaling: float,
        dropout_p: float,
        training: bool,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1]).contiguous()
        out = torch.mm(x_2d, w_base.t())

        if training and dropout_p > 0.0:
            x_drop, mask = torch.ops.aten.native_dropout(x_2d, dropout_p, True)
        else:
            x_drop, mask = x_2d, None

        h_scaled = torch.mm(x_drop, w_a.t())
        if scaling != 1.0:
            h_scaled.mul_(scaling)
        out.addmm_(h_scaled, w_b.t())

        ctx.save_for_backward(x_drop, mask, h_scaled, w_base, w_a, w_b)
        ctx.x_shape = x_shape
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        return out.view(*x_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_drop, mask, h_scaled, w_base, w_a, w_b = ctx.saved_tensors
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()

        grad_b = torch.mm(dy_2d.t(), h_scaled) if ctx.needs_input_grad[3] else None

        needs_a = ctx.needs_input_grad[2]
        needs_x = ctx.needs_input_grad[0]
        grad_a = None
        grad_x = None

        if needs_a or needs_x:
            d_h = torch.mm(dy_2d, w_b)
            if ctx.scaling != 1.0:
                d_h.mul_(ctx.scaling)
            if needs_a:
                grad_a = torch.mm(d_h.t(), x_drop)
            if needs_x:
                d_x = torch.mm(d_h, w_a)
                if mask is not None:
                    d_x = torch.ops.aten.native_dropout_backward(d_x, mask, 1.0 / (1.0 - ctx.dropout_p))
                d_x.addmm_(dy_2d, w_base)
                grad_x = d_x.view(ctx.x_shape)

        return grad_x, None, grad_a, grad_b, None, None, None


def fast_lora_linear(module: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Fast fused path for frozen-base PEFT LoRA Linear layers on CUDA."""
    if (
        _PeftLoraLinear is None
        or not x.is_cuda
        or type(module) is not _PeftLoraLinear
        or module.disable_adapters
        or module.merged
        or len(module.active_adapters) != 1
    ):
        return module(x)

    adapter = module.active_adapters[0]
    if (
        adapter not in module.lora_A
        or adapter not in module.lora_B
        or adapter in getattr(module, "lora_variant", {})
        or getattr(module, "use_dora", {}).get(adapter, False)
    ):
        return module(x)

    base = getattr(module, "base_layer", None)
    lora_a = module.lora_A[adapter]
    lora_b = module.lora_B[adapter]
    if (
        not isinstance(base, torch.nn.Linear)
        or not isinstance(lora_a, torch.nn.Linear)
        or not isinstance(lora_b, torch.nn.Linear)
        or base.bias is not None
        or lora_a.bias is not None
        or lora_b.bias is not None
        or base.weight.requires_grad
        or base.weight.dtype != x.dtype
        or lora_a.weight.dtype != x.dtype
        or lora_b.weight.dtype != x.dtype
    ):
        return module(x)

    dropout_mod = module.lora_dropout[adapter] if adapter in module.lora_dropout else None
    dropout_p = float(getattr(dropout_mod, "p", 0.0) or 0.0)
    scaling = float(module.scaling[adapter])
    return _FastLoRALinear.apply(
        x,
        base.weight,
        lora_a.weight,
        lora_b.weight,
        scaling,
        dropout_p,
        module.training,
    )
