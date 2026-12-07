# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @hsilvosa
- Branch of the public fork that holds the final code: opt-meta-muse-glimmer
- Writeup: https://halo-flash-performance-atlas.lovable.app/

## What changed and why

We implemented seven targeted optimizations for `meta-models/Muse-Glimmer-30B` SFT in [halo/kernels/muse_glimmer_kernels.py](halo/kernels/muse_glimmer_kernels.py) and [halo/models/families/muse_glimmer.py](halo/models/families/muse_glimmer.py), wired cleanly via [halo/model_loading/model_preparation.py](halo/model_loading/model_preparation.py) and [halo/trainers/sft.py](halo/trainers/sft.py) (with `HALO_MUSE_GLIMMER_OPT` and `HALO_MUSE_OPT_{HEAD,NORM,GLU,ATTN,LORA,FUSED_PROJ,DROPOUT_LORA,SAC}`):
1. **Active-token fused BF16 linear + logit scaling + tanh softcap + cross-entropy (`_FusedLinearSoftcapCE`):** skips `-100` prompt/padding rows during training (`skip_logits=True`), avoids materializing the `[B, T, 202048]` logit tensor (~49 GiB peak saved at 32k tokens), and executes chunked BF16 GEMMs with an in-place 2-pass online-softmax Triton kernel (`tl.extra.cuda.libdevice.tanh`).
2. **Fused sandwich centered `(1 + w)` RMSNorm + residual add:** custom Triton kernel (`_FusedSandwichCenteredRMSNorm`) fusing the residual add and next centered `(1 + w)` RMSNorm across `residual -> post_attention_layernorm` / `pre_feedforward_layernorm` and `mlp -> post_feedforward_layernorm`, skipping `dw` computation when weights are frozen under LoRA.
3. **Fused QK weightless RMSNorm + `qk_scale_factor` + RoPE + layout transpose:** single joint Q+K Triton kernel replacing multiple tiny elementwise and transpose launches across all 52 layers.
4. **Fused attention output gate:** `attn_output * sigmoid(gate)` in Triton reading non-contiguous `(B, T, H, D)` attention output directly without `.contiguous()` copies.
5. **Zero-VRAM packed projections + fused SwiGLU MLP:** strided zero-copy fusion of frozen `QKV+Gate` (`_FastFusedQKVGate`) and `Gate+Up` (`_FastFusedGateUp`) weights paired with Halo `GluCombine.silu.packed(gu)`.
6. **Fast LoRA linear (`_FastLoRALinear`):** replaces PEFT's unfused scale/addition chain on all adapted linear projections with `torch.mm` + `[N, r]`-space scaling + `out.addmm_` without extra buffer copies, preserving exact `native_dropout` when `lora_dropout > 0`.
7. **Memory-budgeted Selective Activation Checkpointing (SAC):** `_select_uncheckpointed_layers` keeps a safe B200 VRAM reserve budget and converts leftover headroom into uncheckpointed decoder layers (prioritizing expensive `full_attention` layers at `seq >= 4096`).

## Result

- Metric (`tokens per second per GPU, geometric mean over the reference row's points`, unit `tokens/s/GPU`, `1x NVIDIA B200`, `seed: 42`, `repeats: 3`, `steps: 25`, dataset `HuggingFaceH4/ultrachat_200k` `train_sft`, base commit `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`): **baseline `3752.6` -> FlashMuse `6574.0` (`1.7518x`, `+75.18%` geometric mean)**, all 11 distinct points outside noise, all accuracy/integrity checks passing (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`, `728/728` stepped LoRA parameters).
- Peak allocated VRAM across all `32,768`-token configurations (`1k×32`, `2k×16`, `4k×8`, `8k×4`, `16k×2`, `32k×1`): **`165.9 GiB -> 151.6 GiB` (`-14.3 GiB`)** after converting freed VRAM headroom into uncheckpointed SAC layers.

| Point | Base (tok/s/GPU) | FlashMuse (tok/s/GPU) | Speedup | Peak VRAM (base -> head) |
| --- | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 1,822.4 | 3,857.2 | 2.117x | 61.0 -> 74.9 GiB |
| `seq 1k, batch 32` | 4,100.2 | 6,914.9 | 1.686x | 165.9 -> 151.6 GiB |
| `seq 2k, batch 1` | 3,521.0 | 7,240.8 | 2.056x | 64.4 -> 92.3 GiB |
| `seq 2k, batch 16` | 4,103.1 | 6,832.2 | 1.665x | 165.9 -> 151.6 GiB |
| `seq 4k, batch 1` | 3,943.6 | 8,323.7 | 2.111x | 71.2 -> 126.3 GiB |
| `seq 4k, batch 8` | 4,064.5 | 6,727.4 | 1.655x | 165.9 -> 151.6 GiB |
| `seq 8k, batch 1` | 4,112.5 | 7,456.2 | 1.813x | 84.7 -> 142.6 GiB |
| `seq 8k, batch 4` | 4,203.9 | 6,607.9 | 1.572x | 165.9 -> 151.6 GiB |
| `seq 16k, batch 1` | 4,147.6 | 6,750.2 | 1.627x | 111.8 -> 143.3 GiB |
| `seq 16k, batch 2` | 4,163.4 | 6,489.1 | 1.559x | 165.9 -> 151.6 GiB |
| `seq 32k, batch 1` | 4,022.6 | 6,215.0 | 1.545x | 165.9 -> 151.6 GiB |
| `seq 32k, batch max (1)` | 4,022.6 | 6,215.0 | 1.545x | 165.9 -> 151.6 GiB |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

GPUs: `1` × `NVIDIA B200`, `1.3` minutes for `compare.py measure --point 4096x1` (full 12-point 3-repeat `compare.py run` wall time: `253.7` minutes).

## What it builds on

Halo's shipped fused SwiGLU kernel (`halo/kernels/fused_glu.py`) and chunked head log-probs fallback (`halo/kernels/head_logprobs.py`).

## Limits

Measured on `1x NVIDIA B200` for single-GPU LoRA SFT (`muse-glimmer-30b-sft-lora-1gpu`). `fused_linear_softcap_cross_entropy` activates when `lm_head` is frozen without bias in `bf16`/`fp32` (falling back to `chunked_head_logprobs` otherwise); `_FastLoRALinear` and zero-VRAM packed `QKV+Gate`/`Gate+Up` fusion target frozen-base single-adapter plain PEFT `lora.Linear` layers (without DoRA or bias); and memory-budgeted SAC prioritizes keeping `full_attention` layers uncheckpointed at `seq >= 4096` within a GPU reserve budget. Vision tower forwards, full-parameter FSDP2, and multi-GPU TP/CP/PP were not GPU-benchmarked; staged privately (`final_review: false`) until final publish.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hsilvosa, 2026-12-06
