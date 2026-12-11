# RewindCast — Point-in-Time Causal Forecasting & Evidence-Grounded Research on Inkling-2-Mini

- **Track:** `ft-inkling` (`thinkingmachines/Inkling-2-Mini`, Halo 1.3.1 `f46dfdbb0bd1217101ed308fd449485d0602d01e`)
- **Partner tracks:** `modal`, `white-circle`, `lovable`
- **Branch:** `ft-inkling-rewindcast`
- **Team lead:** `@hsilvosa`
- **Writeup & Demo:** `https://rewindcast.lovable.app/`
- **Checkpoint & Dataset:** `hsilvosa/rewindcast-inkling2-mini` (13 BF16 shards, public), `hsilvosa/rewindcast-v1` (public)

## Summary

We built a 1,528-market zero-leakage causal forecasting benchmark using resolved binary Polymarket events paired with dual-query point-in-time frozen web sources (**Linkup Rewind**, `asOf = as_of_date`, prediction-market domains stripped), **Daytona**-verified `python_calc` scripts, and **White Circle** 3-policy inline audits, and post-trained `thinkingmachines/Inkling-2-Mini` (Looped MoE) with **Halo 1.3.1** calc-first LoRA SFT (`sft_v3`) plus full v1 SFT+SMPO calibration ablations.

## Primary Held-Out 2026 Results (`v2/test.jsonl`, `n = 206`, 3 seeds: `42, 43, 44`, Modal H200)

| Model | Budget (`effort`) | Strict Grounded Pass ↑ | JSON Valid ↑ | Schema Valid ↑ | PyCalc Match ↑ | All Quotes Exact ↑ | Brier ↓ | Log Score ↓ | Dir Acc ↑ | p50 Latency ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | 768 (`0.2`) | 4.53% | 5.83% | 5.50% | 5.66% | 4.85% | 0.2550* | 0.7071 | 3.07% | 8.16 s |
| Base `Inkling-2-Mini` | 1536 (`0.1`) | 76.21% | 96.12% | 84.79% | 94.66% | 88.03% | 0.2567 | 0.7167 | 54.69% | 14.71 s |
| **RewindCast SFT v3** | **768 (`0.2`)** | **89.81% ± 2.22%** | **99.51%** | **99.51%** | **97.90%** | **91.42%** | **0.2514** (`0.2494` cons.) | **0.7011** | **57.77%** (`0.6165` AUC) | **7.13 s** |

- **General Guardrails**: **`GSM8K-40 = 100.0%`**, **`Format-IF-20 = 100.0%`** (Base: `100.0%` / `95.0%`).
- **Daytona Live Sandbox**: `59/60` (`98.33%`) exec / `58/60` (`96.67%`) match on SFT v3 test `python_calc` scripts (`3.54 s`), plus `50/50` train and `60/60` v1 SMPO test scripts.
- **White Circle Inline Audit** (`n = 206 × 2 = 412` events): **`0/206` temporal hindsight flags** on both Base 1536 (`94.66%`) and SFT v3 (`94.17%`, `p50 = 197.5 ms`).
- **v1 SFT+SMPO Calibration Ablation (`n = 187`)**: Stage-2 on-policy SMPO v2 further lifted strict grounded pass to `90.55%` (`100.0%` JSON, `99.64%` PyCalc) and cut ECE `-49.9%` (`0.1702 → 0.0853`).

## Reproducibility

- Full writeup: `projects/rewindcast/WRITEUP.md`
- Model card: `projects/rewindcast/MODEL_CARD.md`
- Training config: `projects/rewindcast/configs/sft_v3_inkling2_mini_lora_1gpu.yaml` (plus v1 SFT/SMPO ablation configs)
- Verifier tests & evaluator: `python -m pytest projects/rewindcast/tests/ -q` (`5 passed`), `python -m projects.rewindcast.eval.eval_rewindcast --model hsilvosa/rewindcast-inkling2-mini --test-file projects/rewindcast/data/v2/test.jsonl --seeds 42,43,44 --reasoning-effort 0.2 --max-new-tokens 768 --batch-size 24 --run-general`

## Acknowledgment

- Rules read and accepted by: @hsilvosa, 2026-12-11
