# RewindCast — Point-in-Time Causal Forecasting & Evidence-Grounded Research on Inkling-2-Mini

- **Track:** `ft-inkling` (`thinkingmachines/Inkling-2-Mini`, Halo 1.3.1 `f46dfdbb0bd1217101ed308fd449485d0602d01e`)
- **Partner tracks:** `modal`, `white-circle`, `lovable`
- **Branch:** `ft-inkling-rewindcast`
- **Team lead:** `@hsilvosa`

## Summary

We post-trained `thinkingmachines/Inkling-2-Mini` (Looped MoE) with **Halo 1.3.1** (Stage-1 calc-first calibrated LoRA SFT + Stage-2 on-policy outcome-calibrated SMPO) on a 772-event zero-leakage causal forecasting benchmark built from resolved binary Polymarket events paired with point-in-time frozen web sources (**Linkup Rewind**, `asOf = as_of_date`, prediction-market domains stripped), **Daytona**-verified `python_calc` scripts, and **White Circle** 3-policy inline audits.

## Headline Held-Out 2026 Results (`n = 187`, 3 seeds: `42, 43, 44`, Modal H200)

| Model | Budget (`effort`) | Strict Grounded Pass ↑ | JSON Valid ↑ | Schema Valid ↑ | PyCalc Match ↑ | All Quotes Exact ↑ | Brier ↓ | ECE ↓ | Log Score ↓ | Dir Acc ↑ | p50 Latency ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | 768 (`0.2`) | 4.63% | 6.24% | 6.24% | 5.88% | 5.53% | 0.2500* | — | — | 3.57% | 6.00 s |
| Base `Inkling-2-Mini` | 1536 (`0.1`) | 78.25% | 95.90% | 85.38% | 94.47% | 89.13% | 0.2678 | 0.1702 | 0.7355 | 47.95% | 11.41 s |
| Ablation: Naive SFT v1 | 768 (`0.2`) | 48.13% | 100.00% | 68.09% | 78.07% | 92.69% | 0.2782 | 0.1695 | 0.7850 | 56.15% | 4.65 s |
| Stage-1 Calc-First SFT v2 | 768 (`0.2`) | 89.13% | 99.82% | 99.82% | 98.75% | 89.84% | 0.2619 | 0.1060 | 0.7228 | 50.62% | 6.55 s |
| **Stage-2 RewindCast SMPO v2** | **768 (`0.2`)** | **90.55% ± 0.62%** | **100.00%** | **99.29%** | **99.64%** | **91.09%** | **0.2563 ± 0.0021** | **0.0853 ± 0.0072** | **0.7109** | **54.19%** | **6.26 s** |

- **General Guardrails**: `GSM8K-40 = 97.5%`, `Format-IF-20 = 100.0%` (Base: `100.0%` / `95.0%`).
- **Daytona Live Sandbox**: `60/60` (`100.0%`) sampled SMPO v2 test `python_calc` scripts executed and matched `probability` (`exit_code=0`, `5.93 s`), plus `50/50` train SFT scripts.
- **White Circle Inline Audit** (`n = 187 × 3 = 561` events, full untruncated `asOf` sources): `0` temporal hindsight flags and `0` fabricated quote flags across all 561 events (`p50 = 166.1 ms`).
- **Zero-Leakage Audit**: `0` event/market/slug/question overlaps, `0` prediction-market URLs in sources, strictly chronological splits (`test` strictly 2026).

## Reproducibility

- Full writeup: `projects/rewindcast/WRITEUP.md`
- Model card: `projects/rewindcast/MODEL_CARD.md`
- Training configs: `projects/rewindcast/configs/sft_v2_inkling2_mini_lora_1gpu.yaml`, `projects/rewindcast/configs/smpo_v2_inkling2_mini_lora_1gpu.yaml`
- Deterministic evaluator & unit tests: `python -m pytest projects/rewindcast/tests/ -q` (`5 passed`), `python -m projects.rewindcast.eval.eval_rewindcast --model hsilvosa/rewindcast-inkling2-mini --test-file projects/rewindcast/data/v1/test.jsonl --seeds 42,43,44 --reasoning-effort 0.2 --max-new-tokens 768 --batch-size 24 --run-general`
