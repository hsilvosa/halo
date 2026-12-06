#!/usr/bin/env python
"""GPU parity tests for Muse Glimmer 30B Triton kernels and family patches."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import GluCombine
from halo.kernels.muse_glimmer_kernels import (
    _fused_dropout_lora_a_bwd_da,
    _fused_dropout_lora_a_bwd_dx,
    _fused_dropout_lora_a_fwd,
    fast_lora_linear,
    fused_attn_output_gate,
    fused_centered_rmsnorm,
    fused_centered_rmsnorm_residual_add,
    fused_centered_rmsnorm_residual_next_rmsnorm,
    fused_gate_up_lora,
    fused_linear_softcap_cross_entropy,
    fused_qk_norm_scale_rope,
    fused_qkv_gate_lora,
)
from halo.models.families.muse_glimmer import (
    UPSTREAM_ATTN_FORWARD,
    UPSTREAM_CAUSAL_LM_FORWARD,
    UPSTREAM_CENTERED_RMS_NORM_FORWARD,
    UPSTREAM_DECODER_LAYER_FORWARD,
    UPSTREAM_MLP_FORWARD,
    UPSTREAM_RMS_NORM_FORWARD,
    UPSTREAM_TEXT_MODEL_FORWARD,
    _select_uncheckpointed_layers,
    apply_muse_glimmer_patches,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.detach().float().reshape(-1), b.detach().float().reshape(-1), dim=0))


def _unpatch_muse_glimmer() -> None:
    modeling_muse_glimmer.MuseGlimmerRMSNorm.forward = UPSTREAM_RMS_NORM_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = UPSTREAM_CENTERED_RMS_NORM_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextMLP.forward = UPSTREAM_MLP_FORWARD
    modeling_muse_glimmer.MuseGlimmerTextAttention.forward = UPSTREAM_ATTN_FORWARD
    patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextDecoderLayer, UPSTREAM_DECODER_LAYER_FORWARD)
    modeling_muse_glimmer.MuseGlimmerTextModel.forward = UPSTREAM_TEXT_MODEL_FORWARD
    modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward = UPSTREAM_CAUSAL_LM_FORWARD
    if hasattr(modeling_muse_glimmer.MuseGlimmerForConditionalGeneration, "_halo_supports_skip_logits"):
        delattr(modeling_muse_glimmer.MuseGlimmerForConditionalGeneration, "_halo_supports_skip_logits")
    if hasattr(modeling_muse_glimmer, "_halo_muse_glimmer_patched"):
        delattr(modeling_muse_glimmer, "_halo_muse_glimmer_patched")


@pytest.mark.parametrize("train_weight", [False, True])
def test_centered_rmsnorm_parity(train_weight: bool):
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    B, T, H = 2, 128, 6656

    x_ref = torch.randn(B, T, H, device=device, dtype=dtype, requires_grad=True)
    w_ref = torch.randn(H, device=device, dtype=dtype) * 0.05
    w_ref = w_ref.detach().requires_grad_(train_weight)
    dy = torch.randn(B, T, H, device=device, dtype=dtype)

    x_fused = x_ref.detach().clone().requires_grad_(True)
    w_fused = w_ref.detach().clone().requires_grad_(train_weight)

    mod = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(H, eps=1e-5).to(device=device, dtype=dtype)
    with torch.no_grad():
        mod.weight.copy_(w_ref)
    mod.weight.requires_grad_(train_weight)

    out_ref = mod(x_ref)
    out_ref.backward(dy)

    out_fused = fused_centered_rmsnorm(x_fused, w_fused, 1e-5)
    out_fused.backward(dy)

    max_diff = float((out_ref - out_fused).abs().max())
    assert max_diff <= 1e-3, f"centered_rmsnorm fwd max_diff={max_diff}"
    assert _cosine(x_ref.grad, x_fused.grad) > 0.9999
    if train_weight:
        assert _cosine(mod.weight.grad, w_fused.grad) > 0.9999


def test_centered_rmsnorm_residual_add_parity():
    torch.manual_seed(1)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    B, T, H = 2, 128, 6656

    x_ref = torch.randn(B, T, H, device=device, dtype=dtype, requires_grad=True)
    r_ref = torch.randn(B, T, H, device=device, dtype=dtype, requires_grad=True)
    dy = torch.randn(B, T, H, device=device, dtype=dtype)

    x_fused = x_ref.detach().clone().requires_grad_(True)
    r_fused = r_ref.detach().clone().requires_grad_(True)

    mod = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(H, eps=1e-8).to(device=device, dtype=dtype)
    with torch.no_grad():
        mod.weight.normal_(std=0.05)
    mod.weight.requires_grad_(False)

    out_ref = r_ref + mod(x_ref)
    out_ref.backward(dy)

    out_fused = fused_centered_rmsnorm_residual_add(x_fused, r_fused, mod.weight, 1e-8)
    out_fused.backward(dy)

    assert float((out_ref - out_fused).abs().max()) <= 1e-3
    assert _cosine(x_ref.grad, x_fused.grad) > 0.9999
    assert torch.equal(r_ref.grad, r_fused.grad)


@pytest.mark.parametrize("with_scale", [False, True])
def test_native_rmsnorm_parity(with_scale: bool):
    torch.manual_seed(2)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    x_ref = torch.randn(2, 64, 6656, device=device, dtype=dtype, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(x_ref)

    mod = modeling_muse_glimmer.MuseGlimmerRMSNorm(6656, eps=1e-5, with_scale=with_scale).to(
        device=device, dtype=dtype
    )
    if with_scale:
        with torch.no_grad():
            mod.weight.normal_(mean=1.0, std=0.05)
        mod.weight.requires_grad_(False)

    out_ref = UPSTREAM_RMS_NORM_FORWARD(mod, x_ref)
    out_ref.backward(dy)

    weight = mod.weight if with_scale else None
    out_fused = F.rms_norm(x_fused, (x_fused.shape[-1],), weight, mod.eps)
    out_fused.backward(dy)

    assert float((out_ref - out_fused).abs().max()) <= 2e-2
    assert _cosine(out_ref, out_fused) > 0.9999
    assert _cosine(x_ref.grad, x_fused.grad) > 0.9999


@pytest.mark.parametrize("has_rope,cos_batch", [(True, 2), (True, 1), (False, 1)])
def test_qk_norm_scale_rope_parity(has_rope: bool, cos_batch: int):
    torch.manual_seed(3)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    B, T, H_q, H_k, D = 2, 128, 32, 2, 128
    eps = 1e-5
    scale = 3.87

    q_ref = torch.randn(B, T, H_q, D, device=device, dtype=dtype, requires_grad=True)
    k_ref = torch.randn(B, T, H_k, D, device=device, dtype=dtype, requires_grad=True)
    q_fused = q_ref.detach().clone().requires_grad_(True)
    k_fused = k_ref.detach().clone().requires_grad_(True)

    qk_norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=eps, with_scale=False)
    if has_rope:
        angles = torch.randn(cos_batch, T, D // 2, device=device, dtype=torch.float32)
        emb = torch.cat([angles, angles], dim=-1)
        cos = emb.cos().to(dtype)
        sin = emb.sin().to(dtype)
    else:
        cos = sin = None

    q_r = qk_norm(q_ref.transpose(1, 2)) * scale
    k_r = qk_norm(k_ref.transpose(1, 2))
    if has_rope:
        q_r, k_r = modeling_muse_glimmer.apply_rotary_pos_emb(q_r, k_r, cos, sin)

    q_f, k_f = fused_qk_norm_scale_rope(q_fused, k_fused, cos, sin, eps, scale)

    dq_out = torch.randn_like(q_r)
    dk_out = torch.randn_like(k_r)
    (q_r * dq_out).sum().add((k_r * dk_out).sum()).backward()
    (q_f * dq_out).sum().add((k_f * dk_out).sum()).backward()

    assert _cosine(q_r, q_f) > 0.99999
    assert _cosine(k_r, k_f) > 0.99999
    torch.testing.assert_close(q_f, q_r, rtol=2e-2, atol=3.5e-2)
    torch.testing.assert_close(k_f, k_r, rtol=2e-2, atol=2e-2)
    assert _cosine(q_ref.grad, q_fused.grad) > 0.9999
    assert _cosine(k_ref.grad, k_fused.grad) > 0.9999


@pytest.mark.parametrize("transposed", [False, True])
def test_attn_output_gate_parity(transposed: bool):
    torch.manual_seed(4)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    B, T, H, D = 2, 64, 32, 128

    if transposed:
        base_a = torch.randn(B, H, T, D, device=device, dtype=dtype, requires_grad=True)
        a_ref = base_a.transpose(1, 2)
        base_a_f = base_a.detach().clone().requires_grad_(True)
        a_fused = base_a_f.transpose(1, 2)
    else:
        a_ref = torch.randn(B, T, H, D, device=device, dtype=dtype, requires_grad=True)
        a_fused = a_ref.detach().clone().requires_grad_(True)

    g_ref = torch.randn(B, T, H * D, device=device, dtype=dtype, requires_grad=True)
    g_fused = g_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(B, T, H * D, device=device, dtype=dtype)

    out_ref = a_ref.reshape(B, T, -1).contiguous() * torch.sigmoid(g_ref)
    out_ref.backward(dy)

    out_fused = fused_attn_output_gate(a_fused, g_fused)
    out_fused.backward(dy)

    assert float((out_ref - out_fused).abs().max()) <= 1e-2
    assert _cosine(out_ref, out_fused) > 0.9999
    if transposed:
        assert _cosine(base_a.grad, base_a_f.grad) > 0.9999
    else:
        assert _cosine(a_ref.grad, a_fused.grad) > 0.9999
    assert _cosine(g_ref.grad, g_fused.grad) > 0.9999


def test_swiglu_combine_parity():
    torch.manual_seed(5)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    g_ref = torch.randn(2, 64, 19968, device=device, dtype=dtype, requires_grad=True)
    u_ref = torch.randn(2, 64, 19968, device=device, dtype=dtype, requires_grad=True)
    g_f = g_ref.detach().clone().requires_grad_(True)
    u_f = u_ref.detach().clone().requires_grad_(True)
    dy = torch.randn_like(g_ref)

    out_ref = F.silu(g_ref) * u_ref
    out_ref.backward(dy)

    out_f = GluCombine.silu()(g_f, u_f)
    out_f.backward(dy)

    assert _cosine(out_ref, out_f) > 0.9999
    assert _cosine(g_ref.grad, g_f.grad) > 0.9999
    assert _cosine(u_ref.grad, u_f.grad) > 0.9999


@pytest.mark.parametrize("dtype,min_cos,max_loss_diff", [(torch.float32, 0.9999, 1e-4), (torch.bfloat16, 0.98, 2e-3)])
def test_end_to_end_tiny_muse_glimmer_lora_parity(dtype: torch.dtype, min_cos: float, max_loss_diff: float):
    _unpatch_muse_glimmer()
    torch.manual_seed(42)
    device = torch.device("cuda")

    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device=device, dtype=dtype)
    base.config._attn_implementation = base.config.text_config._attn_implementation = "sdpa"
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
        bias="none",
    )
    ref_model = get_peft_model(copy.deepcopy(base), lora_cfg).train()
    # Non-zero lora_B so lora_A receives real non-zero gradients during backward parity check
    with torch.no_grad():
        for name, param in ref_model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.02)
    fused_model = copy.deepcopy(ref_model).train()

    vocab = base.config.get_text_config().vocab_size
    input_ids = torch.randint(0, vocab, (2, 64), device=device)
    labels = input_ids.clone()
    labels[:, :20] = -100  # ~31% masked prompt tokens

    out_ref = ref_model(input_ids=input_ids, labels=labels, use_cache=False)
    out_ref.loss.backward()

    try:
        apply_muse_glimmer_patches()
        out_fused = fused_model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True)
        assert out_fused.logits is None
        out_fused.loss.backward()

        # Also test 0-active-token edge case
        empty_labels = torch.full_like(labels, -100)
        out_zero = fused_model(input_ids=input_ids, labels=empty_labels, use_cache=False, skip_logits=True)
        assert float(out_zero.loss) == 0.0
    finally:
        _unpatch_muse_glimmer()

    loss_diff = abs(float(out_ref.loss) - float(out_fused.loss))
    assert loss_diff < max_loss_diff, f"End-to-end loss diff={loss_diff}"

    ref_grads = {n: p.grad for n, p in ref_model.named_parameters() if p.requires_grad}
    fused_grads = {n: p.grad for n, p in fused_model.named_parameters() if p.requires_grad}
    assert set(ref_grads) == set(fused_grads) and len(ref_grads) > 0
    for name in ref_grads:
        assert ref_grads[name] is not None and fused_grads[name] is not None
        cos = _cosine(ref_grads[name], fused_grads[name])
        assert cos > min_cos, f"Grad cosine too low for {name}: {cos}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_linear_softcap_cross_entropy_parity(dtype: torch.dtype):
    torch.manual_seed(11)
    device = torch.device("cuda")
    N, H, V = 64, 256, 4103
    logit_scale = 0.196
    softcap = 20.0

    h_ref = (torch.randn(N, H, device=device, dtype=dtype) * 0.5).requires_grad_(True)
    h_fused = h_ref.detach().clone().requires_grad_(True)
    weight = torch.randn(V, H, device=device, dtype=dtype, requires_grad=False) * 0.1
    targets = torch.randint(0, V, (N,), device=device, dtype=torch.long)

    # Eager reference in fp32 softcap/CE matching upstream modeling_muse_glimmer.py
    logits_raw = torch.mm(h_ref, weight.t()).float()
    logits_ref = torch.tanh(logits_raw * (logit_scale / softcap)) * softcap
    loss_ref = F.cross_entropy(logits_ref, targets, reduction="sum")
    loss_ref.backward()

    loss_fused = fused_linear_softcap_cross_entropy(
        h_fused, weight, targets, logit_scale=logit_scale, softcap=softcap, chunk_size=17
    )
    loss_fused.backward()

    rel_loss_diff = abs(float(loss_ref) - float(loss_fused)) / max(1.0, abs(float(loss_ref)))
    if dtype == torch.float32:
        assert abs(float(loss_ref) - float(loss_fused)) < 1e-4
        assert _cosine(h_ref.grad, h_fused.grad) > 0.99999
    else:
        assert rel_loss_diff < 1e-3
        assert _cosine(h_ref.grad, h_fused.grad) > 0.999

    # no_grad mode check
    with torch.no_grad():
        loss_ng = fused_linear_softcap_cross_entropy(
            h_fused.detach(), weight, targets, logit_scale=logit_scale, softcap=softcap, chunk_size=17
        )
    assert abs(float(loss_ng) - float(loss_fused)) < 1e-4


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
def test_fast_lora_linear_parity(dtype: torch.dtype, dropout_p: float):
    torch.manual_seed(17)
    device = torch.device("cuda")
    B, T, in_f, out_f, r = 2, 32, 128, 256, 8

    base_linear = torch.nn.Linear(in_f, out_f, bias=False, device=device, dtype=dtype)
    wrapper = torch.nn.Module()
    wrapper.proj = base_linear
    lora_cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=dropout_p, target_modules=["proj"], bias="none")
    peft_mod = get_peft_model(wrapper, lora_cfg).train()
    with torch.no_grad():
        for name, param in peft_mod.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)

    lora_layer = peft_mod.base_model.model.proj
    lora_layer_fused = copy.deepcopy(lora_layer).train()

    x_ref = torch.randn(B, T, in_f, device=device, dtype=dtype, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)
    dy = torch.randn(B, T, out_f, device=device, dtype=dtype)

    torch.manual_seed(999)
    out_ref = lora_layer(x_ref)
    out_ref.backward(dy)

    torch.manual_seed(999)
    out_fused = fast_lora_linear(lora_layer_fused, x_fused, use_fused_dropout_lora=False)
    out_fused.backward(dy)

    min_cos = 0.99999 if dtype == torch.float32 else 0.9999
    assert _cosine(out_ref, out_fused) > min_cos
    assert _cosine(x_ref.grad, x_fused.grad) > min_cos
    adapter = lora_layer.active_adapters[0]
    assert _cosine(lora_layer.lora_A[adapter].weight.grad, lora_layer_fused.lora_A[adapter].weight.grad) > min_cos
    assert _cosine(lora_layer.lora_B[adapter].weight.grad, lora_layer_fused.lora_B[adapter].weight.grad) > min_cos

    # Guard fallback checks (trainable base weight and disable_adapters)
    lora_layer_fused.base_layer.weight.requires_grad_(True)
    out_fb1 = fast_lora_linear(lora_layer_fused, x_fused.detach())
    assert out_fb1.shape == (B, T, out_f)
    lora_layer_fused.base_layer.weight.requires_grad_(False)
    lora_layer_fused.enable_adapters(False)
    out_fb2 = fast_lora_linear(lora_layer_fused, x_fused.detach())
    lora_layer_fused.enable_adapters(True)
    torch.testing.assert_close(out_fb2, lora_layer_fused.base_layer(x_fused.detach()))


@pytest.mark.parametrize("train_weight", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sandwich_centered_rmsnorm_parity(train_weight: bool, dtype: torch.dtype):
    torch.manual_seed(21)
    device = torch.device("cuda")
    B, T, H = 2, 64, 1024
    eps1, eps2 = 1e-6, 1e-5

    x_ref = torch.randn(B, T, H, device=device, dtype=dtype, requires_grad=True)
    res_ref = torch.randn(B, T, H, device=device, dtype=dtype, requires_grad=True)
    w1_ref = (torch.randn(H, device=device, dtype=dtype) * 0.05).requires_grad_(train_weight)
    w2_ref = (torch.randn(H, device=device, dtype=dtype) * 0.05).requires_grad_(train_weight)

    x_f = x_ref.detach().clone().requires_grad_(True)
    res_f = res_ref.detach().clone().requires_grad_(True)
    w1_f = w1_ref.detach().clone().requires_grad_(train_weight)
    w2_f = w2_ref.detach().clone().requires_grad_(train_weight)

    d_res_out = torch.randn(B, T, H, device=device, dtype=dtype)
    d_next = torch.randn(B, T, H, device=device, dtype=dtype)

    n1 = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(H, eps=eps1).to(device=device, dtype=dtype)
    n2 = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(H, eps=eps2).to(device=device, dtype=dtype)
    with torch.no_grad():
        n1.weight.copy_(w1_ref)
        n2.weight.copy_(w2_ref)
    n1.weight.requires_grad_(train_weight)
    n2.weight.requires_grad_(train_weight)

    res_out_ref = res_ref + n1(x_ref)
    next_ref = n2(res_out_ref)
    (res_out_ref * d_res_out).sum().add((next_ref * d_next).sum()).backward()

    res_out_f, next_f = fused_centered_rmsnorm_residual_next_rmsnorm(x_f, res_f, w1_f, eps1, w2_f, eps2)
    (res_out_f * d_res_out).sum().add((next_f * d_next).sum()).backward()

    min_cos = 0.99999 if dtype == torch.float32 else 0.9999
    assert _cosine(res_out_ref, res_out_f) > min_cos
    assert _cosine(next_ref, next_f) > min_cos
    assert _cosine(x_ref.grad, x_f.grad) > min_cos
    assert _cosine(res_ref.grad, res_f.grad) > min_cos
    if train_weight:
        assert _cosine(n1.weight.grad, w1_f.grad) > min_cos
        assert _cosine(n2.weight.grad, w2_f.grad) > min_cos


@pytest.mark.parametrize("r", [8, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_dropout_lora_a_parity(r: int, dtype: torch.dtype):
    torch.manual_seed(29)
    device = torch.device("cuda")
    M, K = 256, 256
    scaling, p, seed = 2.0, 0.05, 13579

    x = torch.randn(M, K, device=device, dtype=dtype)
    x2 = torch.randn(M, K, device=device, dtype=dtype)
    w_a = torch.randn(r, K, device=device, dtype=dtype) * 0.1
    d_h = torch.randn(M, r, device=device, dtype=dtype)

    h = _fused_dropout_lora_a_fwd(x, w_a, scaling, p, seed)
    h2 = _fused_dropout_lora_a_fwd(x2, w_a, scaling, p, seed)
    grad_a = _fused_dropout_lora_a_bwd_da(x, d_h, p, seed, dtype)
    dx = torch.empty_like(x)
    _fused_dropout_lora_a_bwd_dx(d_h, w_a, dx, p, seed, accumulate=False)

    # Bilinear Euler identities hold iff fwd/bwd_da/bwd_dx use the exact same Philox mask:
    #   <h, d_h> == <dx, x> == <grad_a, w_a / scaling> (since d_h already carries downstream scaling)
    #   <h2, d_h> == <dx, x2>
    lhs1 = float((h.float() * d_h.float()).sum())
    dx_x1 = float((dx.float() * x.float()).sum()) * scaling
    da_w1 = float((grad_a.float() * w_a.float()).sum()) * scaling
    lhs2 = float((h2.float() * d_h.float()).sum())
    dx_x2 = float((dx.float() * x2.float()).sum()) * scaling

    tol = 2e-3 if dtype == torch.float32 else 1.5e-2
    assert abs(lhs1 - dx_x1) / max(1.0, abs(lhs1)) < tol
    assert abs(lhs1 - da_w1) / max(1.0, abs(lhs1)) < tol
    assert abs(lhs2 - dx_x2) / max(1.0, abs(lhs2)) < tol

    # Also test ACCUMULATE_DX=True
    dx_acc = dx.clone()
    _fused_dropout_lora_a_bwd_dx(d_h, w_a, dx_acc, p, seed, accumulate=True)
    assert _cosine(dx_acc, 2.0 * dx) > 0.99999


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("dropout_p", [0.0, 0.05])
def test_fused_gate_up_and_qkv_gate_parity(dtype: torch.dtype, dropout_p: float):
    torch.manual_seed(37)
    device = torch.device("cuda")
    B, T, H, I = 2, 64, 128, 256
    dq, dk, dv = 128, 64, 64

    class DummyMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(H, I, bias=False, device=device, dtype=dtype)
            self.up_proj = torch.nn.Linear(H, I, bias=False, device=device, dtype=dtype)
            self.down_proj = torch.nn.Linear(I, H, bias=False, device=device, dtype=dtype)

    class DummyAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(H, dq, bias=False, device=device, dtype=dtype)
            self.k_proj = torch.nn.Linear(H, dk, bias=False, device=device, dtype=dtype)
            self.v_proj = torch.nn.Linear(H, dv, bias=False, device=device, dtype=dtype)
            self.gate_proj = torch.nn.Linear(H, dq, bias=False, device=device, dtype=dtype)

    container = torch.nn.Module()
    container.mlp = DummyMLP()
    container.attn = DummyAttn()
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=dropout_p,
        target_modules=r"(mlp\.(gate_proj|up_proj|down_proj)|attn\.(q_proj|k_proj|v_proj))",
        bias="none",
    )
    peft_ref = get_peft_model(container, lora_cfg).to(device=device, dtype=dtype).train()
    with torch.no_grad():
        for n, p in peft_ref.named_parameters():
            if "lora_B" in n:
                p.normal_(std=0.05)
    peft_fused = copy.deepcopy(peft_ref).train()

    x_ref = torch.randn(B, T, H, device=device, dtype=dtype, requires_grad=True)
    x_fused = x_ref.detach().clone().requires_grad_(True)
    d_gu = torch.randn(B, T, 2 * I, device=device, dtype=dtype)
    dq_out = torch.randn(B, T, dq, device=device, dtype=dtype)
    dk_out = torch.randn(B, T, dk, device=device, dtype=dtype)
    dv_out = torch.randn(B, T, dv, device=device, dtype=dtype)
    dg_out = torch.randn(B, T, dq, device=device, dtype=dtype)

    # Gate+Up check
    mlp_r, mlp_f = peft_ref.base_model.model.mlp, peft_fused.base_model.model.mlp
    gu_ref = torch.cat([mlp_r.gate_proj(x_ref), mlp_r.up_proj(x_ref)], dim=-1)
    gu_fused = fused_gate_up_lora(mlp_f, mlp_f.gate_proj, mlp_f.up_proj, x_fused, use_fused_dropout_lora=True)
    assert gu_fused is not None
    # Verify in-place rebind shares storage (0 net extra VRAM)
    assert mlp_f.gate_proj.base_layer.weight.data_ptr() == mlp_f._halo_fused_gu[0].data_ptr()

    (gu_ref * d_gu).sum().backward()
    (gu_fused * d_gu).sum().backward()

    # QKV+Gate check
    attn_r, attn_f = peft_ref.base_model.model.attn, peft_fused.base_model.model.attn
    xr2 = torch.randn(B, T, H, device=device, dtype=dtype, requires_grad=True)
    xf2 = xr2.detach().clone().requires_grad_(True)
    qr, kr, vr, gr = attn_r.q_proj(xr2), attn_r.k_proj(xr2), attn_r.v_proj(xr2), attn_r.gate_proj(xr2)
    qkvg = fused_qkv_gate_lora(
        attn_f, attn_f.q_proj, attn_f.k_proj, attn_f.v_proj, attn_f.gate_proj, xf2, use_fused_dropout_lora=True
    )
    assert qkvg is not None
    assert attn_f.q_proj.base_layer.weight.data_ptr() == attn_f._halo_fused_qkvg[0].data_ptr()
    qf, kf, vf, gf = qkvg
    ((qr * dq_out).sum() + (kr * dk_out).sum() + (vr * dv_out).sum() + (gr * dg_out).sum()).backward()
    ((qf * dq_out).sum() + (kf * dk_out).sum() + (vf * dv_out).sum() + (gf * dg_out).sum()).backward()

    min_cos = 0.9999 if (dropout_p == 0.0 and dtype == torch.float32) else (0.99 if dropout_p == 0.0 else 0.92)
    assert _cosine(gu_ref, gu_fused) > min_cos
    assert _cosine(x_ref.grad, x_fused.grad) > min_cos
    assert _cosine(qr, qf) > min_cos
    assert _cosine(vr, vf) > min_cos
    assert _cosine(xr2.grad, xf2.grad) > min_cos
    for (nr, pr), (nf, pf) in zip(
        sorted((n, p) for n, p in peft_ref.named_parameters() if p.grad is not None),
        sorted((n, p) for n, p in peft_fused.named_parameters() if p.grad is not None),
        strict=True,
    ):
        assert nr == nf
        assert _cosine(pr.grad, pf.grad) > min_cos, f"Low grad cos on {nr} (drop={dropout_p}): {_cosine(pr.grad, pf.grad)}"


def test_sac_restores_flags_and_matches_parity():
    _unpatch_muse_glimmer()
    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    base = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(device=device, dtype=dtype)
    base.config._attn_implementation = base.config.text_config._attn_implementation = "sdpa"
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))",
        bias="none",
    )
    ref_model = get_peft_model(copy.deepcopy(base), lora_cfg).train()
    with torch.no_grad():
        for name, param in ref_model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.02)
    ref_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    fused_model = copy.deepcopy(ref_model).train()
    text_model = fused_model.base_model.model.model.language_model
    assert all(getattr(layer, "gradient_checkpointing", False) for layer in text_model.layers)

    # Huge token count exceeds GPU headroom and must choose 0 uncheckpointed layers cleanly
    assert _select_uncheckpointed_layers(text_model, device, 10_000_000_000, 4096, 2, True) == []

    vocab = base.config.get_text_config().vocab_size
    input_ids = torch.randint(0, vocab, (2, 64), device=device)
    labels = input_ids.clone()
    labels[:, :16] = -100

    out_ref = ref_model(input_ids=input_ids, labels=labels, use_cache=False)
    out_ref.loss.backward()

    try:
        apply_muse_glimmer_patches()
        out_fused = fused_model(input_ids=input_ids, labels=labels, use_cache=False, skip_logits=True)
        out_fused.loss.backward()
        assert all(getattr(layer, "gradient_checkpointing", False) for layer in text_model.layers)
    finally:
        _unpatch_muse_glimmer()

    assert abs(float(out_ref.loss) - float(out_fused.loss)) < 3e-3
    for name, p_ref in ref_model.named_parameters():
        if p_ref.requires_grad:
            p_f = dict(fused_model.named_parameters())[name]
            assert _cosine(p_ref.grad, p_f.grad) > 0.98, f"Low SAC+v3 grad cos for {name}"
