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

## What changed and why

We implemented six targeted optimizations for `meta-models/Muse-Glimmer-30B` SFT in [halo/kernels/muse_glimmer_kernels.py](halo/kernels/muse_glimmer_kernels.py) and [halo/models/families/muse_glimmer.py](halo/models/families/muse_glimmer.py), wired cleanly via [halo/model_loading/model_preparation.py](halo/model_loading/model_preparation.py) and [halo/trainers/sft.py](halo/trainers/sft.py) (with `HALO_MUSE_GLIMMER_OPT` and per-pillar flags):
1. **Active-token fused BF16 linear + logit scaling + tanh softcap + cross-entropy (`_FusedLinearSoftcapCE`):** skips `-100` prompt/padding rows during training (`skip_logits=True`), avoids materializing the `[B, T, 202048]` logit tensor (~49 GiB peak saved at 32k tokens), and executes chunked BF16 GEMMs with an in-place 2-pass online-softmax Triton kernel (`tl.extra.cuda.libdevice.tanh`).
2. **Fused centered `(1 + w)` RMSNorm + residual add:** custom Triton kernel avoiding fp32 casts and residual copies while skipping `dw` computation when weights are frozen under LoRA, plus native `F.rms_norm` for weightless/standard `MuseGlimmerRMSNorm`.
3. **Fused QK weightless RMSNorm + `qk_scale_factor` + RoPE + layout transpose:** single joint Q+K Triton kernel replacing multiple tiny elementwise and transpose launches across all 52 layers.
4. **Fused attention output gate:** `attn_output * sigmoid(gate)` in Triton reading non-contiguous `(B, T, H, D)` attention output directly without `.contiguous()` copies.
5. **Fused SwiGLU MLP:** dispatches `MuseGlimmerTextMLP` through Halo's `GluCombine.silu` Triton kernel.
6. **Fast LoRA linear (`_FastLoRALinear`):** replaces PEFT's unfused scale/addition chain on all 7 adapted linear projections (`364` modules/step) with `torch.mm` + `[N, r]`-space scaling + `out.addmm_`, preserving exact `native_dropout` when `lora_dropout > 0`.

## Result

- Metric (`tokens per second per GPU, geometric mean over the reference row's points`, unit `tokens/s/GPU`, `1x NVIDIA B200`, `seed: 42`, `repeats: 3`, `steps: 25`, dataset `HuggingFaceH4/ultrachat_200k` `train_sft`, base commit `f08583f65e4bb927f0f3d61d6d16daaa01ef7824`): **baseline `3732.8` -> FlashMuse `5467.7` (`1.4648x`, `+46.48%` geometric mean)**, all 11 distinct points outside noise, all accuracy/integrity checks passing (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`, `728/728` stepped LoRA parameters).
- Peak allocated VRAM across all `32,768`-token configurations (`1k×32`, `2k×16`, `4k×8`, `8k×4`, `16k×2`, `32k×1`): **`165.9 GiB -> 91.6 GiB` (`-74.3 GiB`, `-44.8%`)**.

| Point | Base (tok/s/GPU) | FlashMuse (tok/s/GPU) | Speedup | Peak VRAM (base -> head) |
| --- | ---: | ---: | ---: | ---: |
| `seq 1k, batch 1` | 1,842.4 | 2,081.1 | 1.130x | 61.0 -> 58.7 GiB |
| `seq 1k, batch 32` | 4,043.6 | 6,658.2 | 1.647x | 165.9 -> 91.6 GiB |
| `seq 2k, batch 1` | 3,681.7 | 4,557.2 | 1.238x | 64.4 -> 59.7 GiB |
| `seq 2k, batch 16` | 4,065.7 | 6,580.4 | 1.619x | 165.9 -> 91.6 GiB |
| `seq 4k, batch 1` | 3,906.0 | 5,659.5 | 1.449x | 71.2 -> 61.9 GiB |
| `seq 4k, batch 8` | 3,921.2 | 6,463.8 | 1.648x | 165.9 -> 91.6 GiB |
| `seq 8k, batch 1` | 4,027.0 | 5,964.1 | 1.481x | 84.7 -> 66.1 GiB |
| `seq 8k, batch 4` | 4,176.0 | 6,365.9 | 1.524x | 165.9 -> 91.6 GiB |
| `seq 16k, batch 1` | 4,108.2 | 6,083.4 | 1.481x | 111.8 -> 74.6 GiB |
| `seq 16k, batch 2` | 4,143.9 | 6,230.8 | 1.504x | 165.9 -> 91.6 GiB |
| `seq 32k, batch 1` | 4,009.1 | 5,968.7 | 1.489x | 165.9 -> 91.6 GiB |
| `seq 32k, batch max (1)` | 4,009.1 | 5,968.7 | 1.489x | 165.9 -> 91.6 GiB |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

GPUs: `1` × `NVIDIA B200`, `1.3` minutes for `compare.py measure --point 4096x1` (full 12-point 3-repeat `compare.py run` wall time: `253.0` minutes).

## What it builds on

Halo's shipped fused SwiGLU kernel (`halo/kernels/fused_glu.py`) and chunked head log-probs fallback (`halo/kernels/head_logprobs.py`).

## Limits

Measured on `1x NVIDIA B200` for single-GPU LoRA SFT (`muse-glimmer-30b-sft-lora-1gpu`). `fused_linear_softcap_cross_entropy` activates only when `lm_head` is frozen without bias in `bf16`/`fp32` (otherwise falling back to `chunked_head_logprobs`), and `_FastLoRALinear` targets frozen-base single-adapter plain PEFT `lora.Linear` layers (without DoRA or bias). Vision tower forwards, full-parameter FSDP2, and multi-GPU TP/CP/PP were not GPU-benchmarked; staged privately (`final_review: false`) until final publish.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hsilvosa, 2026-12-05
