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
  - sft
  - smpo
  - linkup-rewind
  - daytona
---

# RewindCast Inkling-2-Mini (`hsilvosa/rewindcast-inkling2-mini`)

Point-in-time causal binary forecaster and evidence-grounded research analyst fine-tuned from `thinkingmachines/Inkling-2-Mini` (Looped MoE) with **Halo 1.3.1** on a 1,528-market zero-leakage dual-query corpus for the **White Circle Halo Competition** (`ft-inkling` track).

## What It Does

Given a binary event question, resolution criteria, a strict cutoff date (`as_of_date`), and 3–5 frozen point-in-time web sources (retrieved via dual-query **Linkup Rewind** `/v1/rewind/search` with `asOf = as_of_date`, excluding all prediction-market and betting domains), RewindCast reasons step-by-step inside `<|content_thinking|>` with a calc-first arithmetic protocol and outputs a single compact JSON forecast object containing:

- `base_rate`, `probability`, `direction`, `confidence_band` (`low` / `moderate` / `high` tied strictly to `|p - 0.5|`)
- `evidence[]`: 1–4 byte-exact verbatim quotes (`>= 20` chars) copied directly from the frozen `as_of_date` sources with `PRO_YES` / `PRO_NO` / `CONTEXT` stances
- `python_calc`: executable single-line Python arithmetic (`base = ...; pro_yes = ...; pro_no = ...; p = round(base + pro_yes - pro_no, 4)`) verifying `abs(p - probability) <= 0.025`
- `key_drivers` and `uncertainty_note`

## Held-Out 2026 Dual-Query Benchmark (`n = 206`, 3 seeds: `42, 43, 44`, Modal H200)

All test questions closed strictly in **2026** (`2026-02-01` to `2026-12-07`, `as_of` `2025-12-17` to `2026-11-27`). Zero overlaps with `train` (`1,202` rows, `<= 2025-09-16`) or `val` (`120` rows, `<= 2026-01-31`), and zero prediction-market URLs (`v2_leakage_audit.json: pass = true`).

| Model | Budget (`effort`) | Strict Grounded Pass ↑ | JSON Valid ↑ | Schema Valid ↑ | PyCalc Match ↑ | All Quotes Exact ↑ | Brier Score ↓ | Log Score ↓ | Dir Acc ↑ | ROC AUC ↑ | p50 Latency ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | 768 (`0.2`) | 4.53% | 5.83% | 5.50% | 5.66% | 4.85% | 0.2550* | 0.7071 | 3.07% | — | 8.16 s |
| Base `Inkling-2-Mini` | 1536 (`0.1`) | 76.21% | 96.12% | 84.79% | 94.66% | 88.03% | 0.2567 | 0.7167 | 54.69% | — | 14.71 s |
| **RewindCast SFT v3** | **768 (`0.2`)** | **89.81% ± 2.22%** | **99.51%** | **99.51%** | **97.90%** | **91.42%** | **0.2514** (`0.2494` cons.) | **0.7011** | **57.77%** | **0.6165** | **7.13 s** |

\*Base 768 failed to finish JSON on `94.2%` of rows and defaulted to `0.50`, making Base 1536 (`effort=0.1`) the fair apples-to-apples baseline.

- **General Capability Guardrails**: **`GSM8K-40 = 100.0%`** (vs Base `100.0%`), **`Format-IF-20 = 100.0%`** (vs Base `95.0%` — `+5.0 pp`).
- **Daytona Live Sandbox**: `59/60` (`98.33%`) exec / `58/60` (`96.67%`) match on SFT v3 test `python_calc` scripts inside an isolated Daytona v0 sandbox (`3.54 s`), plus `50/50` train scripts and `60/60` v1 SMPO test scripts.
- **White Circle 3-Policy Inline Audit** (`n = 206 × 2 = 412` live `/api/events` calls with full untruncated `asOf` sources): **`0/206` temporal hindsight flags** across both Base 1536 (`94.66%`) and SFT v3 (`94.17%`, `p50 = 197.5 ms`).
- **v1 Calibration & SMPO Ablation (`n = 187`)**: On v1, Stage-2 on-policy SMPO v2 further improved Stage-1 SFT v2 monotonically (`Strict Pass 89.1% → 90.6%`, `JSON 100.0%`, `PyCalc 99.64%`, `ECE 0.1702 → 0.0853`, `Brier 0.2678 → 0.2563`).

## Training Recipe (Halo 1.3.1, 1× NVIDIA H200)

- Config: `projects/rewindcast/configs/sft_v3_inkling2_mini_lora_1gpu.yaml`
- LoRA `r=32, alpha=64` on attention `.linear` modules, `776` YES/NO-balanced calc-first blind traces (`openai: gpt-5.4`, strictly seeing only `as_of_date` frozen dual-query sources, `0` extremes outside `[0.15, 0.85]`), `119` unfiltered blind validation traces, `packing: true`, `max_length: 8192`, `lr=8e-5`, 3 epochs (`3,021 s`), monotonic `eval_loss: 0.4208 → 0.4078 → 0.4059` (`checkpoint-285`), merged into 13 BF16 shards (`229 s`).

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

- Trained and evaluated on English binary event markets (`p_market(asOf) ∈ [0.12, 0.88]`) with 3–5 frozen web snippets; without live order-book prices or polling aggregators, Brier (`0.2514`, `0.2494` consensus) still trails the real-money Polymarket crowd (`0.2021`).
- Stage-2 SMPO v3 on top of SFT v3 was omitted after exhausting Modal promotional GPU credits; our v1 SMPO v2 ablation demonstrates that an on-policy SMPO stage further lowers ECE (`-49.9%`) and raises strict grounded pass (`90.6%`).
- `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`) is not yet supported in vLLM, so inference uses `transformers` eager attention (`~7.13 s` p50 on H200).
