---
license: apache-2.0
base_model: thinkingmachines/Inkling-2-Mini
datasets:
  - hsilvosa/rewindcast-v1
language:
  - en
library_name: transformers
tags:
  - halo-competition
  - white-circle-halo
  - ft-inkling
  - inkling2
  - forecasting
  - calibration
  - smpo
  - linkup-rewind
  - daytona
---

# RewindCast Inkling-2-Mini (`hsilvosa/rewindcast-inkling2-mini`)

Point-in-time causal binary forecaster and evidence-grounded research analyst fine-tuned from `thinkingmachines/Inkling-2-Mini` (Looped MoE) with **Halo 1.3.1** (Stage-1 calc-first calibrated LoRA SFT + Stage-2 on-policy outcome-calibrated SMPO) for the **White Circle Halo Competition** (`ft-inkling` track).

## What It Does

Given a binary event question, resolution criteria, a strict cutoff date (`as_of_date`), and 3–5 frozen point-in-time web sources (retrieved via Linkup Rewind `/v1/rewind/search` with `asOf = as_of_date`, excluding all prediction-market domains), RewindCast thinks step-by-step inside `<|content_thinking|>` using a calc-first arithmetic protocol and outputs a single compact JSON forecast object containing:

- `base_rate`, `probability`, `direction`, `confidence_band` (`low` / `moderate` / `high` tied strictly to `|p - 0.5|`)
- `evidence[]`: 1–4 byte-exact verbatim quotes (`>= 20` chars) copied directly from the frozen `as_of_date` sources with `PRO_YES` / `PRO_NO` / `CONTEXT` stances
- `python_calc`: executable single-line Python arithmetic (`base = ...; pro_yes = ...; pro_no = ...; p = round(base + pro_yes - pro_no, 4)`) verifying `abs(p - probability) <= 0.025`
- `key_drivers` and `uncertainty_note`

## Held-Out 2026 Benchmark (`n = 187`, 3 seeds: `42, 43, 44`, Modal H200)

All test questions closed in **2026** (`2026-02-03` to `2026-12-07`, `as_of` `2026-01-08` to `2026-11-24`). Zero event/market/slug/question overlaps with `train` (`<= 2025-08-31`) or `val` (late 2025), and zero prediction-market URLs in sources (`v1_leakage_audit.json`).

| Model | Budget (`effort`) | Strict Grounded Pass ↑ | JSON Valid ↑ | Schema Valid ↑ | PyCalc Match ↑ | All Quotes Exact ↑ | Brier Score ↓ | ECE ↓ | Log Score ↓ | Dir Acc ↑ | p50 Latency ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | 768 (`0.2`) | 4.63% | 6.24% | 6.24% | 5.88% | 5.53% | 0.2500* | — | — | 3.57% | 6.00 s |
| Base `Inkling-2-Mini` | 1536 (`0.1`) | 78.25% | 95.90% | 85.38% | 94.47% | 89.13% | 0.2678 | 0.1702 | 0.7355 | 47.95% | 11.41 s |
| Ablation: Naive SFT v1 | 768 (`0.2`) | 48.13% | 100.00% | 68.09% | 78.07% | 92.69% | 0.2782 | 0.1695 | 0.7850 | 56.15% | 4.65 s |
| Stage-1 Calc-First SFT v2 | 768 (`0.2`) | 89.13% | 99.82% | 99.82% | 98.75% | 89.84% | 0.2619 | 0.1060 | 0.7228 | 50.62% | 6.55 s |
| **RewindCast Stage-2 SMPO v2** | **768 (`0.2`)** | **90.55% ± 0.62%** | **100.00%** | **99.29%** | **99.64%** | **91.09%** | **0.2563 ± 0.0021** | **0.0853 ± 0.0072** | **0.7109** | **54.19%** | **6.26 s** |

\*Base 768 failed to finish JSON on `93.8%` of rows and defaulted to `0.50` (`Brier = 0.2500`), making Base 1536 (`effort=0.1`) the fair apples-to-apples baseline.

- **General Capability Guardrails**: `GSM8K-40 = 97.5%` (vs Base `100.0%`, SFT v2 `95.0%`), `Format-IF-20 = 100.0%` (vs Base `95.0%`).
- **Daytona Sandbox Execution**: `60/60` (`100.0%`) sampled SMPO v2 test `python_calc` scripts executed and matched `probability` inside an isolated Daytona v0 sandbox (`5.93 s`, `exit_code = 0`).
- **White Circle 3-Policy Inline Audit** (`n = 187 × 3` models, full untruncated `asOf` sources): `0/187` temporal hindsight flags and `0/187` fabricated quote flags across Base 1536 (`94.12%` overall), SFT v2 (`96.26%`), and SMPO v2 (`93.58%`, `p50 = 166.1 ms`).

## Training Recipe (Halo 1.3.1, 1× NVIDIA H200)

1. **Stage-1 Calc-First SFT v2** (`projects/rewindcast/configs/sft_v2_inkling2_mini_lora_1gpu.yaml`): LoRA `r=32, alpha=64` on attention `.linear` modules, `387` train / `78` val blind traces (`openai: gpt-5.4-mini`, strictly seeing only `as_of_date` frozen sources), `packing: true`, `max_length: 8192`, `lr=8e-5`, best checkpoint `checkpoint-180` (`eval_loss = 0.2357`, `1,528 s`).
2. **Stage-2 On-Policy Outcome-Calibrated SMPO v2** (`projects/rewindcast/configs/smpo_v2_inkling2_mini_lora_1gpu.yaml`): `K=3` on-policy rollouts of SFT v2 on `train` (494) and `val` (91) ranked by deterministic proper-scoring + citation reward (`357` train / `63` val pairs; 83%–95% pure on-policy), `beta=1.5`, `target_margin=0.35`, `chosen_sft_ratio=0.85`, `lr=2.5e-5`, 2 epochs (`1,727 s`), merged into 13 BF16 shards (`76 s`).

## Usage (`transformers` + Halo `apply_inkling2_patches`)

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from halo.models.families.inkling2 import apply_inkling2_patches

apply_inkling2_patches()
model_id = "hsilvosa/rewindcast-inkling2-mini"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
```

## Limitations

- Trained and evaluated on English binary event markets (`p_market(asOf) ∈ [0.12, 0.88]`) with 3–5 web snippets; without live order-book prices or polling aggregators, Brier (`0.2563`) still trails the real-money Polymarket crowd (`0.2310`) overall (though SMPO v2 matches or beats the crowd on several subsets like 2026 geopolitics).
- `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) is not yet supported by vLLM, so inference uses `transformers` eager attention (`~6.26 s` p50 on H200).
