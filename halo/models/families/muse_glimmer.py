"""Muse Glimmer 30B fast-path patches:
  - Active-token chunked ``MuseHeadTransform`` + cross-entropy (skips full ``[B, T, 202048]`` logits
    and ``-100`` prompt tokens when ``skip_logits=True`` during training).
  - Fused Triton centered ``(1 + w)`` RMSNorm (+ residual add) and native ``F.rms_norm`` for
    ``MuseGlimmerRMSNorm``.
  - Halo's fused Triton SwiGLU combine (``GluCombine.silu``) on ``MuseGlimmerTextMLP``.
  - Fused QK weightless RMSNorm + ``qk_scale_factor`` + RoPE + layout transpose, and fused
    attention output gate (``attn_output * sigmoid(gate_proj(x))``).

Every pillar is enabled by default when ``HALO_MUSE_GLIMMER_OPT=1`` and can be toggled
individually via ``HALO_MUSE_OPT_{HEAD,NORM,GLU,ATTN,LORA,FUSED_PROJ,DROPOUT_LORA,SAC}=0/1``.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable

import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.head_logprobs import chunked_head_logprobs
from halo.kernels.muse_glimmer_kernels import (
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
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_ATTN_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward
UPSTREAM_TEXT_MODEL_FORWARD = modeling_muse_glimmer.MuseGlimmerTextModel.forward
UPSTREAM_CAUSAL_LM_FORWARD = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward

_PATCHED_ATTR = "_halo_muse_glimmer_patched"
_USE_FAST_LORA = True
_USE_FUSED_PROJ = True
_USE_FUSED_DROPOUT_LORA = False
_USE_SAC = True


def _proj(module: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if _USE_FAST_LORA:
        return fast_lora_linear(module, x, use_fused_dropout_lora=_USE_FUSED_DROPOUT_LORA)
    return module(x)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not hidden_states.is_cuda:
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    weight = self.weight if getattr(self, "with_scale", True) else None
    if weight is not None and weight.dtype != hidden_states.dtype:
        return F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), weight.float(), self.eps).type_as(
            hidden_states
        )
    return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight, self.eps)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda:
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, x)
    return fused_centered_rmsnorm(x, self.weight, self.eps)


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda:
        combine = getattr(self, "_halo_glu_combine", None)
        if combine is None and not getattr(self, "_halo_glu_probed", False):
            combine = resolve_fused_glu_mul(getattr(self, "act_fn", None))
            self._halo_glu_combine = combine
            self._halo_glu_probed = True
        if isinstance(combine, GluCombine):
            if _USE_FUSED_PROJ and _USE_FAST_LORA:
                gu = fused_gate_up_lora(self, self.gate_proj, self.up_proj, x, _USE_FUSED_DROPOUT_LORA)
                if gu is not None:
                    return _proj(self.down_proj, combine.packed(gu))
            return _proj(self.down_proj, combine(_proj(self.gate_proj, x), _proj(self.up_proj, x)))
    return UPSTREAM_MLP_FORWARD(self, x)


@takes_legacy_cache_names
@functools.wraps(UPSTREAM_ATTN_FORWARD)
def _attn_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    if not hidden_states.is_cuda or cache is not None or self.head_dim != 128:
        return UPSTREAM_ATTN_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )

    input_shape = hidden_states.shape[:-1]
    if len(input_shape) != 2:
        return UPSTREAM_ATTN_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            **kwargs,
        )
    hidden_shape = (*input_shape, -1, self.head_dim)

    fused_qkvg = (
        fused_qkv_gate_lora(
            self,
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.gate_proj,
            hidden_states,
            _USE_FUSED_DROPOUT_LORA,
        )
        if (_USE_FUSED_PROJ and _USE_FAST_LORA)
        else None
    )
    if fused_qkvg is not None:
        q_raw, k_raw, v_raw, gate = fused_qkvg
        q = q_raw.view(hidden_shape)
        k = k_raw.view(hidden_shape)
        value_states = v_raw.view(hidden_shape).transpose(1, 2)
    else:
        q = _proj(self.q_proj, hidden_states).view(hidden_shape)
        k = _proj(self.k_proj, hidden_states).view(hidden_shape)
        value_states = _proj(self.v_proj, hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    query_states, key_states = fused_qk_norm_scale_rope(
        q, k, cos, sin, self.qk_norm.eps, self.qk_scale_factor
    )

    attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    if fused_qkvg is None:
        gate = self.gate_proj(hidden_states)
    attn_output = fused_attn_output_gate(attn_output, gate)
    attn_output = _proj(self.o_proj, attn_output)
    return attn_output, attn_weights


@takes_legacy_cache_names
@functools.wraps(UPSTREAM_DECODER_LAYER_FORWARD)
def _decoder_layer_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    **kwargs,
) -> torch.Tensor:
    if not hidden_states.is_cuda:
        return UPSTREAM_DECODER_LAYER_FORWARD(
            self,
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )

    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)

    hidden_states, _ = self.self_attn(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    post_attn = self.post_attention_layernorm
    pre_ff = self.pre_feedforward_layernorm
    if isinstance(post_attn, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm) and isinstance(
        pre_ff, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    ):
        residual, hidden_states = fused_centered_rmsnorm_residual_next_rmsnorm(
            hidden_states, residual, post_attn.weight, post_attn.eps, pre_ff.weight, pre_ff.eps
        )
    else:
        if isinstance(post_attn, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
            hidden_states = fused_centered_rmsnorm_residual_add(hidden_states, residual, post_attn.weight, post_attn.eps)
        else:
            hidden_states = residual + post_attn(hidden_states)
        residual = hidden_states
        hidden_states = pre_ff(hidden_states)

    hidden_states = self.mlp(hidden_states)
    post_ff = self.post_feedforward_layernorm
    if isinstance(post_ff, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
        hidden_states = fused_centered_rmsnorm_residual_add(hidden_states, residual, post_ff.weight, post_ff.eps)
    else:
        hidden_states = residual + post_ff(hidden_states)

    return hidden_states


@takes_legacy_cache_names
@functools.wraps(UPSTREAM_CAUSAL_LM_FORWARD)
def _causal_lm_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    labels: torch.LongTensor | None = None,
    use_cache: bool | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    mm_encoder_outputs=None,
    **kwargs,
):
    skip_logits = bool(kwargs.pop("skip_logits", False))
    can_chunk_head = (
        skip_logits
        and labels is not None
        and self.training
        and isinstance(logits_to_keep, int)
        and logits_to_keep == 0
        and not hasattr(self.lm_head, "lora_A")
        and getattr(self.lm_head, "weight", None) is not None
        and self.lm_head.weight.is_cuda
    )
    if not can_chunk_head:
        return UPSTREAM_CAUSAL_LM_FORWARD(
            self,
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )

    num_items_in_batch = kwargs.pop("num_items_in_batch", None)
    outputs = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )

    hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
    shift_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_labels = labels[..., 1:].reshape(-1)

    active_mask = shift_labels != -100
    active_hidden = shift_hidden[active_mask]
    active_targets = shift_labels[active_mask]

    if active_targets.numel() == 0:
        loss = (hidden_states.sum() * 0.0).to(torch.float32)
    else:
        text_cfg = self.config.get_text_config()
        if (
            not self.lm_head.weight.requires_grad
            and getattr(self.lm_head, "bias", None) is None
            and active_hidden.dtype in (torch.bfloat16, torch.float32)
            and self.lm_head.weight.dtype == active_hidden.dtype
            and text_cfg.final_logit_softcapping is not None
        ):
            nll_sum = fused_linear_softcap_cross_entropy(
                active_hidden,
                self.lm_head.weight,
                active_targets,
                float(text_cfg.output_multiplier),
                float(text_cfg.final_logit_softcapping),
            )
        else:
            logps, _ = chunked_head_logprobs(
                active_hidden,
                self.lm_head.weight,
                active_targets,
                getattr(self.lm_head, "bias", None),
                1.0,
                logit_scale=text_cfg.output_multiplier,
                softcap=text_cfg.final_logit_softcapping,
                compute_entropy=False,
            )
            nll_sum = (-logps).sum()
        if num_items_in_batch is not None:
            if isinstance(num_items_in_batch, torch.Tensor):
                num_items_in_batch = num_items_in_batch.to(device=nll_sum.device, dtype=nll_sum.dtype)
            loss = nll_sum / num_items_in_batch
        else:
            loss = nll_sum / active_targets.numel()

    return modeling_muse_glimmer.MuseGlimmerCausalLMOutputWithPast(
        loss=loss,
        logits=None,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        video_outputs=outputs.video_outputs,
    )


def _select_uncheckpointed_layers(
    text_model,
    device: torch.device,
    n_tokens: int,
    seq_len: int,
    elem_bytes: int,
    use_fused_dropout_lora: bool,
) -> list[int]:
    """Choose how many and which decoder layers can run without activation checkpointing within GPU headroom."""
    ckpt_indices = [
        i for i, layer in enumerate(text_model.layers) if getattr(layer, "gradient_checkpointing", False) is True
    ]
    if not ckpt_indices or n_tokens <= 0:
        return []

    cfg = text_model.config
    H = int(cfg.hidden_size)
    I = int(cfg.intermediate_size)
    q_dim = int(cfg.num_attention_heads * cfg.head_dim)
    kv_dim = int(cfg.num_key_value_heads * cfg.head_dim)

    total_mem = int(torch.cuda.get_device_properties(device).total_memory)
    alloc_mem = int(torch.cuda.memory_allocated(device))
    reserve_bytes = max(int(0.09 * total_mem), min(int(16 * (1024**3)), total_mem // 3))

    # Boundary activations across checkpointed layers + LM head chunk workspace / grad_hidden
    boundary_per_tok = (len(ckpt_indices) + 6) * H * elem_bytes * 1.25
    avail_bytes = total_mem - alloc_mem - reserve_bytes - int(n_tokens * boundary_per_tok)
    if avail_bytes <= 0:
        return []

    # Saved internals of one uncheckpointed layer (norms, attn, FA4, o_proj, gate+up+down, SwiGLU)
    base_elems_per_tok = 6 * H + 3 * q_dim + 4 * kv_dim + 3 * I
    if not use_fused_dropout_lora:
        base_elems_per_tok += int(1.5 * (5 * H + q_dim + I))
    layer_bytes = int(n_tokens * base_elems_per_tok * elem_bytes * 1.00)
    n_unckpt = min(len(ckpt_indices), avail_bytes // max(1, layer_bytes))
    if n_unckpt <= 0:
        return []
    if n_unckpt >= len(ckpt_indices):
        return ckpt_indices

    layer_types = getattr(cfg, "layer_types", None) or []
    if seq_len >= 4096 and len(layer_types) >= len(text_model.layers):
        full_attn = [i for i in ckpt_indices if layer_types[i] == "full_attention"]
        sliding = [i for i in ckpt_indices if layer_types[i] != "full_attention"]
        ordered = [*full_attn, *sliding]
    else:
        ordered = ckpt_indices
    return ordered[:n_unckpt]


@functools.wraps(UPSTREAM_TEXT_MODEL_FORWARD)
def _text_model_forward(
    self,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache=None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    **kwargs,
):
    if not (_USE_SAC and self.training and torch.is_grad_enabled()):
        return UPSTREAM_TEXT_MODEL_FORWARD(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    tensor_ref = inputs_embeds if inputs_embeds is not None else input_ids
    if tensor_ref is None or not tensor_ref.is_cuda or tensor_ref.ndim < 2:
        return UPSTREAM_TEXT_MODEL_FORWARD(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    seq_len = int(tensor_ref.shape[1])
    n_tokens = int(tensor_ref.shape[0] * seq_len)
    if inputs_embeds is not None:
        elem_bytes = inputs_embeds.element_size()
    else:
        elem_bytes = self.embed_tokens.weight.element_size()

    unckpt = _select_uncheckpointed_layers(
        self,
        tensor_ref.device,
        n_tokens,
        seq_len,
        elem_bytes,
        _USE_FUSED_DROPOUT_LORA,
    )
    if not unckpt:
        return UPSTREAM_TEXT_MODEL_FORWARD(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

    saved_flags = [(i, self.layers[i].gradient_checkpointing) for i in unckpt]
    try:
        for i in unckpt:
            self.layers[i].gradient_checkpointing = False
        return UPSTREAM_TEXT_MODEL_FORWARD(
            self,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
    finally:
        for i, prev in saved_flags:
            self.layers[i].gradient_checkpointing = prev


def apply_muse_glimmer_patches() -> None:
    """Idempotent opt-in patches for Muse Glimmer 30B."""
    if not env_flag("HALO_MUSE_GLIMMER_OPT", True):
        return

    global _USE_FAST_LORA, _USE_FUSED_PROJ, _USE_FUSED_DROPOUT_LORA, _USE_SAC
    _USE_FAST_LORA = env_flag("HALO_MUSE_OPT_LORA", True)
    _USE_FUSED_PROJ = env_flag("HALO_MUSE_OPT_FUSED_PROJ", True)
    _USE_FUSED_DROPOUT_LORA = env_flag("HALO_MUSE_OPT_DROPOUT_LORA", False)
    _USE_SAC = env_flag("HALO_MUSE_OPT_SAC", True)

    if getattr(modeling_muse_glimmer, _PATCHED_ATTR, False):
        return

    if env_flag("HALO_MUSE_OPT_NORM", True):
        verify_upstream_parameters(
            UPSTREAM_RMS_NORM_FORWARD, ("self", "hidden_states"), "_rms_norm_forward"
        )
        verify_upstream_parameters(
            UPSTREAM_CENTERED_RMS_NORM_FORWARD, ("self", "x"), "_centered_rms_norm_forward"
        )
        modeling_muse_glimmer.MuseGlimmerRMSNorm.forward = _rms_norm_forward
        modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward = _centered_rms_norm_forward
        patch_layer_forward(modeling_muse_glimmer.MuseGlimmerTextDecoderLayer, _decoder_layer_forward)

    if env_flag("HALO_MUSE_OPT_GLU", True):
        verify_upstream_parameters(UPSTREAM_MLP_FORWARD, ("self", "x"), "_mlp_forward")
        modeling_muse_glimmer.MuseGlimmerTextMLP.forward = _mlp_forward

    if env_flag("HALO_MUSE_OPT_ATTN", True):
        expected_attn = tuple(inspect.signature(UPSTREAM_ATTN_FORWARD).parameters)
        if "hidden_states" not in expected_attn or "position_embeddings" not in expected_attn:
            raise RuntimeError(f"Unexpected MuseGlimmerTextAttention.forward signature: {expected_attn}")
        modeling_muse_glimmer.MuseGlimmerTextAttention.forward = _attn_forward

    if _USE_SAC:
        expected_tm = tuple(inspect.signature(UPSTREAM_TEXT_MODEL_FORWARD).parameters)
        if "input_ids" not in expected_tm or "inputs_embeds" not in expected_tm:
            raise RuntimeError(f"Unexpected MuseGlimmerTextModel.forward signature: {expected_tm}")
        modeling_muse_glimmer.MuseGlimmerTextModel.forward = _text_model_forward

    if env_flag("HALO_MUSE_OPT_HEAD", True):
        expected_lm = tuple(inspect.signature(UPSTREAM_CAUSAL_LM_FORWARD).parameters)
        if "labels" not in expected_lm or "logits_to_keep" not in expected_lm:
            raise RuntimeError(f"Unexpected MuseGlimmerForConditionalGeneration.forward signature: {expected_lm}")
        modeling_muse_glimmer.MuseGlimmerForConditionalGeneration._halo_supports_skip_logits = True
        modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.forward = _causal_lm_forward

    setattr(modeling_muse_glimmer, _PATCHED_ATTR, True)
