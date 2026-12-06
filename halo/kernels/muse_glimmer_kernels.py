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


@triton.jit
def _sandwich_centered_rmsnorm_fwd_kernel(
    x_ptr,
    res_ptr,
    w1_ptr,
    w2_ptr,
    res_out_ptr,
    next_out_ptr,
    rstd1_ptr,
    rstd2_ptr,
    stride_x,
    stride_res,
    stride_res_out,
    stride_next_out,
    n_cols,
    eps1,
    eps2,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * stride_res + cols, mask=mask, other=0.0)
    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq1 = tl.sum(x * x, axis=0) / n_cols
    rstd1 = tl.rsqrt(mean_sq1 + eps1)
    tl.store(rstd1_ptr + row, rstd1)

    normed1 = (x * rstd1 * (1.0 + w1)).to(res_out_ptr.dtype.element_ty)
    res_out = res + normed1
    tl.store(res_out_ptr + row * stride_res_out + cols, res_out, mask=mask)

    ro_f = res_out.to(tl.float32)
    mean_sq2 = tl.sum(ro_f * ro_f, axis=0) / n_cols
    rstd2 = tl.rsqrt(mean_sq2 + eps2)
    tl.store(rstd2_ptr + row, rstd2)

    next_out = (ro_f * rstd2 * (1.0 + w2)).to(next_out_ptr.dtype.element_ty)
    tl.store(next_out_ptr + row * stride_next_out + cols, next_out, mask=mask)


@triton.jit
def _sandwich_centered_rmsnorm_bwd_kernel(
    dres_out_ptr,
    dnext_ptr,
    x_ptr,
    res_out_ptr,
    w1_ptr,
    w2_ptr,
    rstd1_ptr,
    rstd2_ptr,
    dx_ptr,
    dres_ptr,
    partial_dw1_ptr,
    partial_dw2_ptr,
    stride_dres_out,
    stride_dnext,
    stride_x,
    stride_res_out,
    stride_dx,
    stride_dres,
    n_rows,
    n_cols,
    rows_per_group,
    COMPUTE_DW1: tl.constexpr,
    COMPUTE_DW2: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    group_id = tl.program_id(0).to(tl.int64)
    row_start = group_id * rows_per_group
    row_end = tl.minimum(row_start + rows_per_group, n_rows)

    cols = tl.arange(0, BLOCK_N)
    mask = cols < n_cols

    w1p = 1.0 + tl.load(w1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    w2p = 1.0 + tl.load(w2_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if COMPUTE_DW1:
        dw1_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    if COMPUTE_DW2:
        dw2_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

    for row in range(row_start, row_end):
        dnext = tl.load(dnext_ptr + row * stride_dnext + cols, mask=mask, other=0.0).to(tl.float32)
        res_out = tl.load(res_out_ptr + row * stride_res_out + cols, mask=mask, other=0.0).to(tl.float32)
        rstd2 = tl.load(rstd2_ptr + row)

        dnext_w = dnext * w2p
        c2 = (tl.sum(dnext_w * res_out, axis=0) / n_cols) * (rstd2 * rstd2)
        d_res_from_next = (dnext_w - res_out * c2) * rstd2
        if COMPUTE_DW2:
            dw2_acc += dnext * (res_out * rstd2)

        d_res_out = tl.load(dres_out_ptr + row * stride_dres_out + cols, mask=mask, other=0.0).to(tl.float32)
        d_res_total = (d_res_out + d_res_from_next).to(dres_ptr.dtype.element_ty)
        tl.store(dres_ptr + row * stride_dres + cols, d_res_total, mask=mask)

        dy1 = d_res_total.to(tl.float32)
        x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        rstd1 = tl.load(rstd1_ptr + row)
        dy1_w = dy1 * w1p
        c1 = (tl.sum(dy1_w * x, axis=0) / n_cols) * (rstd1 * rstd1)
        dx = (dy1_w - x * c1) * rstd1
        tl.store(dx_ptr + row * stride_dx + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        if COMPUTE_DW1:
            dw1_acc += dy1 * (x * rstd1)

    if COMPUTE_DW1:
        tl.store(partial_dw1_ptr + group_id * n_cols + cols, dw1_acc, mask=mask)
    if COMPUTE_DW2:
        tl.store(partial_dw2_ptr + group_id * n_cols + cols, dw2_acc, mask=mask)


class _FusedSandwichCenteredRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        residual: torch.Tensor,
        w_post: torch.Tensor,
        eps_post: float,
        w_next: torch.Tensor,
        eps_next: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x_2d = x.contiguous().view(-1, n_cols)
        n_rows = x_2d.shape[0]
        res_2d = residual.contiguous().view(n_rows, n_cols)

        res_out = torch.empty_like(x_2d)
        next_out = torch.empty_like(x_2d)
        rstd1 = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        rstd2 = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        block_n, num_warps = _rms_launch_params(n_cols)

        _sandwich_centered_rmsnorm_fwd_kernel[(n_rows,)](
            x_2d,
            res_2d,
            w_post,
            w_next,
            res_out,
            next_out,
            rstd1,
            rstd2,
            x_2d.stride(0),
            res_2d.stride(0),
            res_out.stride(0),
            next_out.stride(0),
            n_cols,
            eps_post,
            eps_next,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
        ctx.save_for_backward(x_2d, res_out, w_post, w_next, rstd1, rstd2)
        ctx.orig_shape = orig_shape
        return res_out.view(orig_shape), next_out.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_res_out: torch.Tensor | None, grad_next_out: torch.Tensor | None):
        x_2d, res_out, w_post, w_next, rstd1, rstd2 = ctx.saved_tensors
        n_rows, n_cols = x_2d.shape
        dres_out_2d = (
            torch.zeros_like(x_2d)
            if grad_res_out is None
            else grad_res_out.contiguous().view(n_rows, n_cols)
        )
        dnext_2d = (
            torch.zeros_like(x_2d)
            if grad_next_out is None
            else grad_next_out.contiguous().view(n_rows, n_cols)
        )

        dx = torch.empty_like(x_2d)
        dres = torch.empty_like(x_2d)
        needs_dx = ctx.needs_input_grad[0]
        needs_res = ctx.needs_input_grad[1]
        needs_dw1 = ctx.needs_input_grad[2]
        needs_dw2 = ctx.needs_input_grad[4]

        block_n, num_warps = _rms_launch_params(n_cols)
        if needs_dw1 or needs_dw2:
            n_groups = min(128, n_rows)
            rows_per_group = (n_rows + n_groups - 1) // n_groups
            n_groups = (n_rows + rows_per_group - 1) // rows_per_group
            partial_dw1 = torch.empty((n_groups, n_cols), device=x_2d.device, dtype=torch.float32) if needs_dw1 else w_post
            partial_dw2 = torch.empty((n_groups, n_cols), device=x_2d.device, dtype=torch.float32) if needs_dw2 else w_next
        else:
            rows_per_group = 1
            n_groups = n_rows
            partial_dw1 = w_post
            partial_dw2 = w_next

        _sandwich_centered_rmsnorm_bwd_kernel[(n_groups,)](
            dres_out_2d,
            dnext_2d,
            x_2d,
            res_out,
            w_post,
            w_next,
            rstd1,
            rstd2,
            dx,
            dres,
            partial_dw1,
            partial_dw2,
            dres_out_2d.stride(0),
            dnext_2d.stride(0),
            x_2d.stride(0),
            res_out.stride(0),
            dx.stride(0),
            dres.stride(0),
            n_rows,
            n_cols,
            rows_per_group,
            COMPUTE_DW1=needs_dw1,
            COMPUTE_DW2=needs_dw2,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )

        d_x = dx.view(ctx.orig_shape) if needs_dx else None
        d_res = dres.view(ctx.orig_shape) if needs_res else None
        d_w1 = partial_dw1.sum(dim=0).to(w_post.dtype) if needs_dw1 else None
        d_w2 = partial_dw2.sum(dim=0).to(w_next.dtype) if needs_dw2 else None
        return d_x, d_res, d_w1, None, d_w2, None


def fused_centered_rmsnorm_residual_next_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    eps_post: float,
    w_next: torch.Tensor,
    eps_next: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(res_out, next_norm(res_out))`` where ``res_out = residual + post_norm(x)``."""
    if not x.is_cuda or x.shape[-1] > 16384:
        res_out = _centered_rmsnorm_eager(x, residual, w_post, eps_post)
        return res_out, _centered_rmsnorm_eager(res_out, None, w_next, eps_next)
    return _FusedSandwichCenteredRMSNorm.apply(
        x, residual, w_post, float(eps_post), w_next, float(eps_next)
    )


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
# 5. Triton Fused Philox Dropout + LoRA A, Fast LoRA, & Zero-VRAM Fused Projections
# ---------------------------------------------------------------------------

try:
    from peft.tuners.lora.layer import Linear as _PeftLoraLinear
except ImportError:
    _PeftLoraLinear = None


def _next_dropout_seed() -> int:
    return int(torch.randint(0, 2**31 - 1, (), dtype=torch.int64).item())


@triton.jit
def _fused_dropout_lora_a_fwd_kernel(
    x_ptr,
    wa_ptr,
    h_ptr,
    M,
    K,
    R,
    stride_xm,
    stride_xk,
    stride_war,
    stride_wak,
    stride_hm,
    stride_hr,
    scale_factor,
    dropout_p,
    seed,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    r_offs = tl.arange(0, BLOCK_R).to(tl.int64)
    m_mask = m_offs < M
    r_mask = r_offs < R

    acc = tl.zeros([BLOCK_M, BLOCK_R], dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < K

        x_tile = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        rand_offs = (m_offs[:, None] * K + k_offs[None, :]).to(tl.int32)
        keep = tl.rand(seed, rand_offs) >= dropout_p
        x_masked = tl.where(keep, x_tile, 0.0).to(x_ptr.dtype.element_ty)

        # Load W_A transposed as [BLOCK_K, BLOCK_R]
        wa_tile = tl.load(
            wa_ptr + r_offs[None, :] * stride_war + k_offs[:, None] * stride_wak,
            mask=k_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(x_masked, wa_tile, acc)

    acc = acc * scale_factor
    tl.store(
        h_ptr + m_offs[:, None] * stride_hm + r_offs[None, :] * stride_hr,
        acc.to(h_ptr.dtype.element_ty),
        mask=m_mask[:, None] & r_mask[None, :],
    )


@triton.jit
def _fused_dropout_lora_a_bwd_da_kernel(
    x_ptr,
    dh_ptr,
    partial_da_ptr,
    M,
    K,
    R,
    stride_xm,
    stride_xk,
    stride_dhm,
    stride_dhr,
    stride_pg,
    stride_pr,
    stride_pk,
    inv_keep,
    dropout_p,
    seed,
    n_m_blocks,
    m_blocks_per_group,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    group_id = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)

    mb_start = group_id * m_blocks_per_group
    mb_end = tl.minimum(mb_start + m_blocks_per_group, n_m_blocks)

    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    r_offs = tl.arange(0, BLOCK_R).to(tl.int64)
    k_mask = k_offs < K
    r_mask = r_offs < R

    acc = tl.zeros([BLOCK_R, BLOCK_K], dtype=tl.float32)
    for mb in range(mb_start, mb_end):
        m_offs = mb * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M

        dh_t = tl.load(
            dh_ptr + m_offs[None, :] * stride_dhm + r_offs[:, None] * stride_dhr,
            mask=r_mask[:, None] & m_mask[None, :],
            other=0.0,
        )
        x_tile = tl.load(
            x_ptr + m_offs[:, None] * stride_xm + k_offs[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        rand_offs = (m_offs[:, None] * K + k_offs[None, :]).to(tl.int32)
        keep = tl.rand(seed, rand_offs) >= dropout_p
        x_masked = tl.where(keep, x_tile, 0.0).to(dh_ptr.dtype.element_ty)
        acc = tl.dot(dh_t, x_masked, acc)

    acc = acc * inv_keep
    tl.store(
        partial_da_ptr + group_id * stride_pg + r_offs[:, None] * stride_pr + k_offs[None, :] * stride_pk,
        acc,
        mask=r_mask[:, None] & k_mask[None, :],
    )


@triton.jit
def _fused_dropout_lora_a_bwd_dx_kernel(
    dh_ptr,
    wa_ptr,
    dx_ptr,
    M,
    K,
    R,
    stride_dhm,
    stride_dhr,
    stride_war,
    stride_wak,
    stride_dxm,
    stride_dxk,
    inv_keep,
    dropout_p,
    seed,
    ACCUMULATE_DX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1).to(tl.int64)

    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    r_offs = tl.arange(0, BLOCK_R).to(tl.int64)
    m_mask = m_offs < M
    k_mask = k_offs < K
    r_mask = r_offs < R

    dh_tile = tl.load(
        dh_ptr + m_offs[:, None] * stride_dhm + r_offs[None, :] * stride_dhr,
        mask=m_mask[:, None] & r_mask[None, :],
        other=0.0,
    )
    wa_tile = tl.load(
        wa_ptr + r_offs[:, None] * stride_war + k_offs[None, :] * stride_wak,
        mask=r_mask[:, None] & k_mask[None, :],
        other=0.0,
    )
    dx_tile = tl.dot(dh_tile, wa_tile) * inv_keep

    rand_offs = (m_offs[:, None] * K + k_offs[None, :]).to(tl.int32)
    keep = tl.rand(seed, rand_offs) >= dropout_p
    dx_tile = tl.where(keep, dx_tile, 0.0)

    if ACCUMULATE_DX:
        prev = tl.load(
            dx_ptr + m_offs[:, None] * stride_dxm + k_offs[None, :] * stride_dxk,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dx_tile = dx_tile + prev

    tl.store(
        dx_ptr + m_offs[:, None] * stride_dxm + k_offs[None, :] * stride_dxk,
        dx_tile.to(dx_ptr.dtype.element_ty),
        mask=m_mask[:, None] & k_mask[None, :],
    )


def _fused_dropout_lora_a_fwd(
    x_2d: torch.Tensor,
    w_a: torch.Tensor,
    scaling: float,
    dropout_p: float,
    seed: int,
) -> torch.Tensor:
    M, K = x_2d.shape
    R = w_a.shape[0]
    h = torch.empty((M, R), device=x_2d.device, dtype=x_2d.dtype)
    block_m, block_k = 64, 64
    block_r = max(16, triton.next_power_of_2(R))
    scale_factor = float(scaling) / (1.0 - float(dropout_p))
    _fused_dropout_lora_a_fwd_kernel[(triton.cdiv(M, block_m),)](
        x_2d,
        w_a,
        h,
        M,
        K,
        R,
        x_2d.stride(0),
        x_2d.stride(1),
        w_a.stride(0),
        w_a.stride(1),
        h.stride(0),
        h.stride(1),
        scale_factor,
        float(dropout_p),
        int(seed),
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        num_warps=4,
    )
    return h


def _fused_dropout_lora_a_bwd_da(
    x_2d: torch.Tensor,
    d_h: torch.Tensor,
    dropout_p: float,
    seed: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    M, K = x_2d.shape
    R = d_h.shape[1]
    block_m, block_k = 64, 64
    block_r = max(16, triton.next_power_of_2(R))
    n_m_blocks = triton.cdiv(M, block_m)
    n_groups = min(64, n_m_blocks)
    mb_per_group = (n_m_blocks + n_groups - 1) // n_groups
    n_groups = (n_m_blocks + mb_per_group - 1) // mb_per_group
    partial_da = torch.empty((n_groups, R, K), device=x_2d.device, dtype=torch.float32)
    inv_keep = 1.0 / (1.0 - float(dropout_p))
    _fused_dropout_lora_a_bwd_da_kernel[(n_groups, triton.cdiv(K, block_k))](
        x_2d,
        d_h,
        partial_da,
        M,
        K,
        R,
        x_2d.stride(0),
        x_2d.stride(1),
        d_h.stride(0),
        d_h.stride(1),
        partial_da.stride(0),
        partial_da.stride(1),
        partial_da.stride(2),
        inv_keep,
        float(dropout_p),
        int(seed),
        n_m_blocks,
        mb_per_group,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        num_warps=4,
    )
    return partial_da.sum(dim=0).to(out_dtype)


def _fused_dropout_lora_a_bwd_dx(
    d_h: torch.Tensor,
    w_a: torch.Tensor,
    dx_2d: torch.Tensor,
    dropout_p: float,
    seed: int,
    *,
    accumulate: bool,
) -> None:
    M, K = dx_2d.shape
    R = w_a.shape[0]
    block_m, block_k = 64, 64
    block_r = max(16, triton.next_power_of_2(R))
    inv_keep = 1.0 / (1.0 - float(dropout_p))
    _fused_dropout_lora_a_bwd_dx_kernel[(triton.cdiv(M, block_m), triton.cdiv(K, block_k))](
        d_h,
        w_a,
        dx_2d,
        M,
        K,
        R,
        d_h.stride(0),
        d_h.stride(1),
        w_a.stride(0),
        w_a.stride(1),
        dx_2d.stride(0),
        dx_2d.stride(1),
        inv_keep,
        float(dropout_p),
        int(seed),
        ACCUMULATE_DX=accumulate,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_R=block_r,
        num_warps=4,
    )


def _can_use_fused_dropout_lora(
    x_2d: torch.Tensor, w_a: torch.Tensor, dropout_p: float, training: bool, enabled: bool
) -> bool:
    return (
        enabled
        and training
        and dropout_p > 0.0
        and w_a.shape[0] <= 128
        and (x_2d.shape[0] * x_2d.shape[1]) < (1 << 31)
    )


def _extract_lora_parts(
    module: torch.nn.Module, dtype: torch.dtype
) -> tuple[torch.nn.Linear, torch.Tensor, torch.Tensor, float, float] | None:
    """Return ``(base_linear, w_a, w_b, scaling, dropout_p)`` or ``None`` if ineligible."""
    if (
        _PeftLoraLinear is None
        or type(module) is not _PeftLoraLinear
        or module.disable_adapters
        or module.merged
        or len(module.active_adapters) != 1
    ):
        return None

    adapter = module.active_adapters[0]
    if (
        adapter not in module.lora_A
        or adapter not in module.lora_B
        or adapter in getattr(module, "lora_variant", {})
        or getattr(module, "use_dora", {}).get(adapter, False)
    ):
        return None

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
        or base.weight.dtype != dtype
        or lora_a.weight.dtype != dtype
        or lora_b.weight.dtype != dtype
    ):
        return None

    dropout_mod = module.lora_dropout[adapter] if adapter in module.lora_dropout else None
    dropout_p = float(getattr(dropout_mod, "p", 0.0) or 0.0)
    scaling = float(module.scaling[adapter])
    return base, lora_a.weight, lora_b.weight, scaling, dropout_p


def _lora_branch_fwd(
    x_2d: torch.Tensor,
    w_a: torch.Tensor,
    scaling: float,
    dropout_p: float,
    training: bool,
    use_fused_dropout_lora: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int | None]:
    """Compute ``(h_scaled, x_drop, mask, seed)`` for one LoRA adapter's ``A`` leg."""
    if _can_use_fused_dropout_lora(x_2d, w_a, dropout_p, training, use_fused_dropout_lora):
        seed = _next_dropout_seed()
        h_scaled = _fused_dropout_lora_a_fwd(x_2d, w_a, scaling, dropout_p, seed)
        return h_scaled, x_2d, None, seed
    if training and dropout_p > 0.0:
        x_drop, mask = torch.ops.aten.native_dropout(x_2d, dropout_p, True)
    else:
        x_drop, mask = x_2d, None
    h_scaled = torch.mm(x_drop, w_a.t())
    if scaling != 1.0:
        h_scaled.mul_(scaling)
    return h_scaled, x_drop, mask, None


def _lora_branch_bwd(
    dy_slice: torch.Tensor,
    x_drop: torch.Tensor,
    mask: torch.Tensor | None,
    seed: int | None,
    h_scaled: torch.Tensor,
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    scaling: float,
    dropout_p: float,
    *,
    needs_a: bool,
    needs_b: bool,
    needs_x: bool,
    dx_buf: torch.Tensor | None,
    accumulate_dx: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Backward for one LoRA branch; optionally allocates/accumulates ``dx_buf``."""
    grad_b = torch.mm(dy_slice.t(), h_scaled) if needs_b else None
    grad_a = None
    if needs_a or needs_x:
        d_h = torch.mm(dy_slice, w_b)
        if scaling != 1.0:
            d_h.mul_(scaling)
        if seed is not None:
            if needs_a:
                grad_a = _fused_dropout_lora_a_bwd_da(x_drop, d_h, dropout_p, seed, w_a.dtype)
            if needs_x:
                if dx_buf is None:
                    dx_buf = torch.empty_like(x_drop)
                _fused_dropout_lora_a_bwd_dx(d_h, w_a, dx_buf, dropout_p, seed, accumulate=accumulate_dx)
        else:
            if needs_a:
                grad_a = torch.mm(d_h.t(), x_drop)
            if needs_x:
                d_x_part = torch.mm(d_h, w_a)
                if mask is not None:
                    d_x_part = torch.ops.aten.native_dropout_backward(d_x_part, mask, 1.0 / (1.0 - dropout_p))
                if accumulate_dx and dx_buf is not None:
                    dx_buf.add_(d_x_part)
                else:
                    dx_buf = d_x_part
    return grad_a, grad_b, dx_buf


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
        use_fused_dropout_lora: bool,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1]).contiguous()
        out = torch.mm(x_2d, w_base.t())

        h_scaled, x_saved, mask, seed = _lora_branch_fwd(
            x_2d, w_a, scaling, dropout_p, training, use_fused_dropout_lora
        )
        out.addmm_(h_scaled, w_b.t())

        ctx.save_for_backward(x_saved, mask, h_scaled, w_base, w_a, w_b)
        ctx.x_shape = x_shape
        ctx.scaling = scaling
        ctx.dropout_p = dropout_p
        ctx.seed = seed
        return out.view(*x_shape[:-1], w_base.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_saved, mask, h_scaled, w_base, w_a, w_b = ctx.saved_tensors
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1]).contiguous()
        needs_x = ctx.needs_input_grad[0]
        needs_a = ctx.needs_input_grad[2]
        needs_b = ctx.needs_input_grad[3]

        grad_a, grad_b, dx_buf = _lora_branch_bwd(
            dy_2d,
            x_saved,
            mask,
            ctx.seed,
            h_scaled,
            w_a,
            w_b,
            ctx.scaling,
            ctx.dropout_p,
            needs_a=needs_a,
            needs_b=needs_b,
            needs_x=needs_x,
            dx_buf=None,
            accumulate_dx=False,
        )
        grad_x = None
        if needs_x:
            dx_buf.addmm_(dy_2d, w_base)
            grad_x = dx_buf.view(ctx.x_shape)
        return grad_x, None, grad_a, grad_b, None, None, None, None


def fast_lora_linear(
    module: torch.nn.Module, x: torch.Tensor, *, use_fused_dropout_lora: bool = False
) -> torch.Tensor:
    """Fast fused path for frozen-base PEFT LoRA Linear layers on CUDA."""
    if not x.is_cuda:
        return module(x)
    parts = _extract_lora_parts(module, x.dtype)
    if parts is None:
        return module(x)
    base, w_a, w_b, scaling, dropout_p = parts
    return _FastLoRALinear.apply(
        x,
        base.weight,
        w_a,
        w_b,
        scaling,
        dropout_p,
        module.training,
        bool(use_fused_dropout_lora),
    )


def _ensure_fused_frozen_weights(
    owner: object, attr_name: str, linears: tuple[torch.nn.Linear, ...]
) -> torch.Tensor | None:
    """Concatenate frozen bias-free ``nn.Linear`` weights once and rebind slices in-place (0 net extra VRAM)."""
    if len(linears) < 2:
        return None
    ref = linears[0]
    for lin in linears:
        if (
            not isinstance(lin, torch.nn.Linear)
            or lin.bias is not None
            or hasattr(lin, "_fsdp_state")
            or type(lin.weight.data) is not torch.Tensor
            or not lin.weight.is_cuda
            or lin.weight.requires_grad
            or lin.weight.ndim != 2
            or not lin.weight.is_contiguous()
            or lin.weight.dtype != ref.weight.dtype
            or lin.in_features != ref.in_features
        ):
            return None

    cur_ptrs = tuple(int(lin.weight.data_ptr()) for lin in linears)
    cached = getattr(owner, attr_name, None)
    if cached is not None and cached[1] == cur_ptrs:
        return cached[0]

    w_fused = torch.cat([lin.weight.data for lin in linears], dim=0).contiguous()
    offset = 0
    for lin in linears:
        out_f = lin.out_features
        lin.weight.data = w_fused[offset : offset + out_f]
        offset += out_f
    new_ptrs = tuple(int(lin.weight.data_ptr()) for lin in linears)
    setattr(owner, attr_name, (w_fused, new_ptrs))
    return w_fused


class _FastFusedGateUp(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_gu: torch.Tensor,
        wa_g: torch.Tensor,
        wb_g: torch.Tensor,
        scale_g: float,
        drop_g: float,
        wa_u: torch.Tensor,
        wb_u: torch.Tensor,
        scale_u: float,
        drop_u: float,
        d_g: int,
        training: bool,
        use_fused_dropout_lora: bool,
    ) -> torch.Tensor:
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1]).contiguous()
        gu = torch.mm(x_2d, w_gu.t())

        hg, x_g, mask_g, seed_g = _lora_branch_fwd(
            x_2d, wa_g, scale_g, drop_g, training, use_fused_dropout_lora
        )
        hu, x_u, mask_u, seed_u = _lora_branch_fwd(
            x_2d, wa_u, scale_u, drop_u, training, use_fused_dropout_lora
        )
        gu[:, :d_g].addmm_(hg, wb_g.t())
        gu[:, d_g:].addmm_(hu, wb_u.t())

        # Save x_2d once when using fused Philox (x_g is x_2d and x_u is x_2d)
        x_u_save = None if (x_u is x_g) else x_u
        ctx.save_for_backward(x_g, x_u_save, mask_g, mask_u, hg, hu, w_gu, wa_g, wb_g, wa_u, wb_u)
        ctx.x_shape = x_shape
        ctx.d_g = d_g
        ctx.params = (scale_g, drop_g, seed_g, scale_u, drop_u, seed_u)
        return gu.view(*x_shape[:-1], w_gu.shape[0])

    @staticmethod
    def backward(ctx, grad_gu: torch.Tensor):
        x_g, x_u_save, mask_g, mask_u, hg, hu, w_gu, wa_g, wb_g, wa_u, wb_u = ctx.saved_tensors
        x_u = x_g if x_u_save is None else x_u_save
        d_g = ctx.d_g
        scale_g, drop_g, seed_g, scale_u, drop_u, seed_u = ctx.params

        d_gu_2d = grad_gu.reshape(-1, grad_gu.shape[-1]).contiguous()
        dy_g = d_gu_2d[:, :d_g]
        dy_u = d_gu_2d[:, d_g:]

        needs_x = ctx.needs_input_grad[0]
        grad_ag, grad_bg, dx_buf = _lora_branch_bwd(
            dy_g,
            x_g,
            mask_g,
            seed_g,
            hg,
            wa_g,
            wb_g,
            scale_g,
            drop_g,
            needs_a=ctx.needs_input_grad[2],
            needs_b=ctx.needs_input_grad[3],
            needs_x=needs_x,
            dx_buf=None,
            accumulate_dx=False,
        )
        grad_au, grad_bu, dx_buf = _lora_branch_bwd(
            dy_u,
            x_u,
            mask_u,
            seed_u,
            hu,
            wa_u,
            wb_u,
            scale_u,
            drop_u,
            needs_a=ctx.needs_input_grad[6],
            needs_b=ctx.needs_input_grad[7],
            needs_x=needs_x,
            dx_buf=dx_buf,
            accumulate_dx=True,
        )
        grad_x = None
        if needs_x:
            dx_buf.addmm_(d_gu_2d, w_gu)
            grad_x = dx_buf.view(ctx.x_shape)

        return grad_x, None, grad_ag, grad_bg, None, None, grad_au, grad_bu, None, None, None, None, None


def fused_gate_up_lora(
    mlp_owner: object,
    gate_proj: torch.nn.Module,
    up_proj: torch.nn.Module,
    x: torch.Tensor,
    use_fused_dropout_lora: bool = False,
) -> torch.Tensor | None:
    """Fused ``cat([gate_proj(x), up_proj(x)], dim=-1)`` sharing base weight buffer and input save."""
    if not x.is_cuda:
        return None
    gp = _extract_lora_parts(gate_proj, x.dtype)
    up = _extract_lora_parts(up_proj, x.dtype)
    if gp is None or up is None:
        return None
    base_g, wa_g, wb_g, scale_g, drop_g = gp
    base_u, wa_u, wb_u, scale_u, drop_u = up
    w_gu = _ensure_fused_frozen_weights(mlp_owner, "_halo_fused_gu", (base_g, base_u))
    if w_gu is None:
        return None
    return _FastFusedGateUp.apply(
        x,
        w_gu,
        wa_g,
        wb_g,
        scale_g,
        drop_g,
        wa_u,
        wb_u,
        scale_u,
        drop_u,
        base_g.out_features,
        gate_proj.training,
        bool(use_fused_dropout_lora),
    )


class _FastFusedQKVGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_qkvg: torch.Tensor,
        wa_q: torch.Tensor,
        wb_q: torch.Tensor,
        scale_q: float,
        drop_q: float,
        wa_k: torch.Tensor,
        wb_k: torch.Tensor,
        scale_k: float,
        drop_k: float,
        wa_v: torch.Tensor,
        wb_v: torch.Tensor,
        scale_v: float,
        drop_v: float,
        dims: tuple[int, int, int, int],
        training: bool,
        use_fused_dropout_lora: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dq, dk, dv, _ = dims
        x_shape = x.shape
        x_2d = x.reshape(-1, x_shape[-1]).contiguous()
        qkvg = torch.mm(x_2d, w_qkvg.t())

        hq, x_q, mask_q, seed_q = _lora_branch_fwd(
            x_2d, wa_q, scale_q, drop_q, training, use_fused_dropout_lora
        )
        hk, x_k, mask_k, seed_k = _lora_branch_fwd(
            x_2d, wa_k, scale_k, drop_k, training, use_fused_dropout_lora
        )
        hv, x_v, mask_v, seed_v = _lora_branch_fwd(
            x_2d, wa_v, scale_v, drop_v, training, use_fused_dropout_lora
        )

        o1, o2, o3 = dq, dq + dk, dq + dk + dv
        qkvg[:, :o1].addmm_(hq, wb_q.t())
        qkvg[:, o1:o2].addmm_(hk, wb_k.t())
        qkvg[:, o2:o3].addmm_(hv, wb_v.t())

        x_k_save = None if (x_k is x_q) else x_k
        x_v_save = None if (x_v is x_q) else x_v
        ctx.save_for_backward(
            x_q,
            x_k_save,
            x_v_save,
            mask_q,
            mask_k,
            mask_v,
            hq,
            hk,
            hv,
            w_qkvg,
            wa_q,
            wb_q,
            wa_k,
            wb_k,
            wa_v,
            wb_v,
        )
        ctx.x_shape = x_shape
        ctx.dims = dims
        ctx.params = (scale_q, drop_q, seed_q, scale_k, drop_k, seed_k, scale_v, drop_v, seed_v)

        prefix = x_shape[:-1]
        q = qkvg[:, :o1].view(*prefix, dq)
        k = qkvg[:, o1:o2].view(*prefix, dk)
        v = qkvg[:, o2:o3].contiguous().view(*prefix, dv)
        gate = qkvg[:, o3:].view(*prefix, dims[3])
        return q, k, v, gate

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor | None, dk_out: torch.Tensor | None, dv_out: torch.Tensor | None, dgate_out: torch.Tensor | None):
        (
            x_q,
            x_k_save,
            x_v_save,
            mask_q,
            mask_k,
            mask_v,
            hq,
            hk,
            hv,
            w_qkvg,
            wa_q,
            wb_q,
            wa_k,
            wb_k,
            wa_v,
            wb_v,
        ) = ctx.saved_tensors
        x_k = x_q if x_k_save is None else x_k_save
        x_v = x_q if x_v_save is None else x_v_save
        dq, dk, dv, dgate = ctx.dims
        scale_q, drop_q, seed_q, scale_k, drop_k, seed_k, scale_v, drop_v, seed_v = ctx.params

        n_rows = x_q.shape[0]
        o1, o2, o3 = dq, dq + dk, dq + dk + dv
        d_qkvg = torch.empty((n_rows, o3 + dgate), device=x_q.device, dtype=x_q.dtype)
        for grad_part, start, width in ((dq_out, 0, dq), (dk_out, o1, dk), (dv_out, o2, dv), (dgate_out, o3, dgate)):
            if grad_part is None:
                d_qkvg[:, start : start + width].zero_()
            else:
                d_qkvg[:, start : start + width].copy_(grad_part.reshape(n_rows, width))

        needs_x = ctx.needs_input_grad[0]
        grad_aq, grad_bq, dx_buf = _lora_branch_bwd(
            d_qkvg[:, :o1],
            x_q,
            mask_q,
            seed_q,
            hq,
            wa_q,
            wb_q,
            scale_q,
            drop_q,
            needs_a=ctx.needs_input_grad[2],
            needs_b=ctx.needs_input_grad[3],
            needs_x=needs_x,
            dx_buf=None,
            accumulate_dx=False,
        )
        grad_ak, grad_bk, dx_buf = _lora_branch_bwd(
            d_qkvg[:, o1:o2],
            x_k,
            mask_k,
            seed_k,
            hk,
            wa_k,
            wb_k,
            scale_k,
            drop_k,
            needs_a=ctx.needs_input_grad[6],
            needs_b=ctx.needs_input_grad[7],
            needs_x=needs_x,
            dx_buf=dx_buf,
            accumulate_dx=True,
        )
        grad_av, grad_bv, dx_buf = _lora_branch_bwd(
            d_qkvg[:, o2:o3],
            x_v,
            mask_v,
            seed_v,
            hv,
            wa_v,
            wb_v,
            scale_v,
            drop_v,
            needs_a=ctx.needs_input_grad[10],
            needs_b=ctx.needs_input_grad[11],
            needs_x=needs_x,
            dx_buf=dx_buf,
            accumulate_dx=True,
        )
        grad_x = None
        if needs_x:
            dx_buf.addmm_(d_qkvg, w_qkvg)
            grad_x = dx_buf.view(ctx.x_shape)

        return (
            grad_x,
            None,
            grad_aq,
            grad_bq,
            None,
            None,
            grad_ak,
            grad_bk,
            None,
            None,
            grad_av,
            grad_bv,
            None,
            None,
            None,
            None,
            None,
        )


def fused_qkv_gate_lora(
    attn_owner: object,
    q_proj: torch.nn.Module,
    k_proj: torch.nn.Module,
    v_proj: torch.nn.Module,
    gate_proj: torch.nn.Module,
    x: torch.Tensor,
    use_fused_dropout_lora: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fused ``(q_proj(x), k_proj(x), v_proj(x), gate_proj(x))`` when ``gate_proj`` is frozen plain ``nn.Linear``."""
    if (
        not x.is_cuda
        or type(gate_proj) is not torch.nn.Linear
        or gate_proj.bias is not None
        or gate_proj.weight.requires_grad
        or gate_proj.weight.dtype != x.dtype
    ):
        return None
    qp = _extract_lora_parts(q_proj, x.dtype)
    kp = _extract_lora_parts(k_proj, x.dtype)
    vp = _extract_lora_parts(v_proj, x.dtype)
    if qp is None or kp is None or vp is None:
        return None
    base_q, wa_q, wb_q, scale_q, drop_q = qp
    base_k, wa_k, wb_k, scale_k, drop_k = kp
    base_v, wa_v, wb_v, scale_v, drop_v = vp
    w_qkvg = _ensure_fused_frozen_weights(attn_owner, "_halo_fused_qkvg", (base_q, base_k, base_v, gate_proj))
    if w_qkvg is None:
        return None
    dims = (base_q.out_features, base_k.out_features, base_v.out_features, gate_proj.out_features)
    return _FastFusedQKVGate.apply(
        x,
        w_qkvg,
        wa_q,
        wb_q,
        scale_q,
        drop_q,
        wa_k,
        wb_k,
        scale_k,
        drop_k,
        wa_v,
        wb_v,
        scale_v,
        drop_v,
        dims,
        q_proj.training,
        bool(use_fused_dropout_lora),
    )
