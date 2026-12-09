# RewindCast: Point-in-Time Causal Forecasting & Evidence-Grounded Research on Inkling-2-Mini

**Team lead:** @hsilvosa  
**Track:** `ft-inkling` (`thinkingmachines/Inkling-2-Mini`, White Circle Halo Competition)  
**Partner tracks:** `modal`, `white-circle`, `lovable`  
**Base commit:** `f46dfdbb0bd1217101ed308fd449485d0602d01e` (Halo 1.3.1)

---

## 1. What We Built and Why

LLM forecasting benchmarks routinely suffer from two hidden leaks: live web search pulls post-resolution articles, and multi-market event groups leak across train and test splits. On top of that, base reasoning models like `thinkingmachines/Inkling-2-Mini` either exhaust short token budgets inside `<|content_thinking|>` (finishing only `6.2%` of structured forecasts at 768 tokens) or emit overconfident, poorly calibrated probabilities even when given double the token budget (`1,536` tokens: `Brier = 0.2678`, `ECE = 0.1702`, `Direction Acc = 47.95%`, `11.41 s` p50).

**RewindCast** turns `thinkingmachines/Inkling-2-Mini` (a 24-layer Looped MoE with 3× core looping and 128 experts) into a fast, strictly verifiable point-in-time forecaster that:
1. Reasons strictly as of `as_of_date` from frozen web articles retrieved via **Linkup Rewind** (`/v1/rewind/search`, `asOf = as_of_date`), with all prediction-market domains stripped.
2. Emits compact JSON with byte-exact verbatim quotes (`>= 20` chars) and an executable single-line `python_calc` script audited inside isolated **Daytona** sandboxes.
3. Cuts calibration error (`ECE`) in **half** (`0.1702 → 0.0853`), lifts `strict_grounded_pass` from `4.63%` (same budget) / `78.25%` (2× budget) to **`90.55%`**, reaches **`100.0%` JSON** and **`99.64%` `python_calc` match**, improves **Brier (`0.2678 → 0.2563`)**, **Log Score (`0.7355 → 0.7109`)**, and **Direction Accuracy (`47.95% → 54.19%`)**, cuts p50 latency **`-45.2%`** (`11.41 s → 6.26 s`), and keeps general capabilities intact (`GSM8K-40 = 97.5%`, `Format-IF-20 = 100.0%`).

---

## 2. Zero-Leakage Causal Corpus (`hsilvosa/rewindcast-v1`)

We constructed 772 resolved binary Polymarket questions filtered to genuinely uncertain pre-resolution windows (`p_market(asOf) ∈ [0.12, 0.88]`, 4–60 days before resolution, max 1 market per event), paired with 3–5 frozen Linkup Rewind articles (`4.94` distinct non-market domains per row) and strictly chronological splits:

| Split | Rows | YES Rate | `as_of_date` Window | `closed_date` Window | Market Crowd Brier |
|---|---:|---:|---|---|---:|
| `train` | 494 | 38.5% | `2023-03-01` .. `2025-08-26` | `2023-03-23` .. `2025-08-31` | 0.1792 |
| `val` | 91 | 44.0% | `2025-07-04` .. `2026-01-24` | `2025-09-01` .. `2026-02-01` | 0.1918 |
| `test` (2026 only) | 187 | 46.0% | `2026-01-08` .. `2026-11-24` | `2026-02-03` .. `2026-12-07` | 0.2310 |

Deterministic anti-leakage audit (`projects/rewindcast/artifacts/v1_leakage_audit.json`):
- `0` overlaps across `id`, `market_id`, `event_id`, `slug`, and `question`
- `0` `as_of_date >= closed_date` violations; strictly monotonic chronological `closed_date` splits
- `0` prediction-market URLs (`polymarket`, `metaculus`, `kalshi`, `manifold`, `predictit`) in sources
- Maximum train–test question 5-gram Jaccard similarity: `0.375`

---

## 3. Method & Ablation: Diagnosing Rejection-Sampling Overconfidence

### Ablation v1 (Why Naive Brier-Filtered SFT Fails)
Our first pipeline (`train_sft.jsonl`, 236 traces from blind `openai: gpt-5.4-mini`) filtered out traces with `brier > 0.40` and used multiplicative Bayesian odds in `python_calc`. On 2026 `test`, **SFT v1** revealed two classic post-training failure modes:
1. **Rejection-sampling survivorship bias**: discarding surprising outcomes taught the model to emit extreme guesses (`42/187` predictions `<0.15` or `>0.85`, `mean |p - 0.5| = 0.229`), hurting Brier (`0.2782`) and leaving `ECE = 0.1695`.
2. **Mental-math & boundary drift**: short `<reasoning>` blocks (`672` chars) wrote `probability` before computing `python_calc`, causing `53/187` `confidence_band` threshold mismatches (`schema_valid = 68.1%`) and `21.9%` `python_calc` mismatches (`strict_pass = 48.1%`).

### Champion v2 (Calc-First Calibrated SFT + On-Policy Outcome-Calibrated SMPO)
We fixed both root causes strictly on `train`/`val` (zero access to `test`):
1. **Stage-1 Calc-First SFT v2** (`sft_v2_inkling2_mini_lora_1gpu.yaml`, `387` train / `78` val blind traces from `openai: gpt-5.4-mini`):
   - Computes an exact additive update (`base = ...; pro_yes = ...; pro_no = ...; p = round(base + pro_yes - pro_no, 4)`) and verifies `confidence_band` thresholds inside `<|content_thinking|>` *before* emitting JSON.
   - Removes aggressive Brier filtering and moderates uncertain priors inside `[0.24, 0.76]` (`0` extremes).
   - Trained in Halo 1.3.1 on `1× H200` (`r=32, alpha=64`, `packing: true`, `max_length: 8192`, `lr=8e-5`, `1,528 s`), cutting validation loss `41%` vs v1 (`0.4014 → 0.2357` at `checkpoint-180`).
2. **Stage-2 On-Policy Outcome-Calibrated SMPO v2** (`smpo_v2_inkling2_mini_lora_1gpu.yaml`):
   - Generated `K=3` on-policy rollouts of SFT v2 across `train` (494) and `val` (91) on 9 parallel Modal H200 shards (`1,469 s`).
   - Built `357` train (`83%` pure on-policy) and `63` val (`95%` pure on-policy) preference pairs contrasting strictly grounded, accurate rollouts (`chosen`: `Brier 0.1802`, `strict 100%`, `Dir Acc 81.2%`) against worse rollouts (`rejected`: `Brier 0.2729`, `strict 65.3%`, `Dir Acc 40.3%`).
   - Trained in Halo 1.3.1 SMPO (`beta=1.5`, `target_margin=0.35`, `chosen_sft_ratio=0.85`, `lr=2.5e-5`, 2 epochs, `1,727 s`) and merged into 13 BF16 shards (`76 s`).

---

## 4. Results (Held-Out 2026 Test, `n = 187`, 3 Seeds: `42, 43, 44`)

| Model | Budget (`effort`) | Strict Pass ↑ | JSON ↑ | Schema ↑ | PyCalc ↑ | Quotes Exact ↑ | Brier ↓ | ECE ↓ | Log Score ↓ | Dir Acc ↑ | p50 Lat ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | 768 (`0.2`) | 4.63% | 6.24% | 6.24% | 5.88% | 5.53% | 0.2500* | — | — | 3.57% | 6.00 s |
| Base `Inkling-2-Mini` | 1536 (`0.1`) | 78.25% | 95.90% | 85.38% | 94.47% | 89.13% | 0.2678 | 0.1702 | 0.7355 | 47.95% | 11.41 s |
| Ablation: SFT v1 | 768 (`0.2`) | 48.13% | 100.00% | 68.09% | 78.07% | 92.69% | 0.2782 | 0.1695 | 0.7850 | 56.15% | 4.65 s |
| Stage-1 SFT v2 | 768 (`0.2`) | 89.13% | 99.82% | 99.82% | 98.75% | 89.84% | 0.2619 | 0.1060 | 0.7228 | 50.62% | 6.55 s |
| **Stage-2 SMPO v2** | **768 (`0.2`)** | **90.55%** | **100.00%** | **99.29%** | **99.64%** | **91.09%** | **0.2563** | **0.0853** | **0.7109** | **54.19%** | **6.26 s** |

- **3-seed ensemble (`consensus_n3`)**: `Brier = 0.2554`, `Direction Acc = 54.55%` (vs Base 1536 consensus `0.2650` / `49.20%`).
- **General Guardrails**: `GSM8K-40 = 97.5%`, `Format-IF-20 = 100.0%` (Base: `100.0%` / `95.0%`).
- **Daytona Live Sandbox Audit**: `50/50` (`100%`) train SFT scripts + `60/60` (`100%`) SMPO v2 test scripts executed and verified inside real Daytona v0 sandboxes (`artifacts/daytona_sandbox_verification.json`, `artifacts/daytona_test_verification.json`).
- **White Circle 3-Policy Inline Audit** (`n = 187 × 3 = 561` real `/api/events` calls with full untruncated `asOf` sources): `0` temporal hindsight flags and `0` fabricated quote flags across all 561 calls; overall pass rate Base 1536 `94.12%` (`p50=167.0 ms`), SFT v2 `96.26%` (`p50=168.3 ms`), SMPO v2 `93.58%` (`p50=166.1 ms`, `artifacts/whitecircle_audit.json`).

### `reasoning_effort` Ablation on Stage-2 SMPO v2 (Seed 42, `n = 187`)

| `reasoning_effort` | Strict Pass ↑ | Brier ↓ | ECE ↓ | Dir Acc ↑ | p50 Latency ↓ |
|---:|---:|---:|---:|---:|---:|
| `0.1` | 90.37% | 0.2613 | 0.1374 | 48.66% | 6.26 s |
| **`0.2` (default)** | **90.91%** | **0.2539** | **0.0895** | **52.94%** | **6.19 s** |
| `0.6` | 88.77% | 0.2619 | 0.1011 | 51.34% | 6.26 s |

---

## 5. How to Reproduce

Inside the Halo 1.3.1 container (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`) on `1× H200`:

```bash
# 1. Run deterministic verifier unit tests
python -m pytest projects/rewindcast/tests/ -q

# 2. Reproduce Stage-1 SFT v2 and Stage-2 SMPO v2 with Halo 1.3.1
python scripts/training/sft.py projects/rewindcast/configs/sft_v2_inkling2_mini_lora_1gpu.yaml
python scripts/training/preference/smpo.py projects/rewindcast/configs/smpo_v2_inkling2_mini_lora_1gpu.yaml

# 3. Evaluate base vs fine-tuned model across 3 seeds (42, 43, 44)
python -m projects.rewindcast.eval.eval_rewindcast \
  --model hsilvosa/rewindcast-inkling2-mini \
  --test-file projects/rewindcast/data/v1/test.jsonl \
  --tag smpo-v2-inkling2-mini \
  --seeds 42,43,44 \
  --reasoning-effort 0.2 \
  --max-new-tokens 768 \
  --batch-size 24 \
  --run-general
```

---

## 6. Platforms Used

- **Modal (NVIDIA H200, `halo:hopper-1.3.1`)**: Executed all Stage-1 SFT (v1/v2), Stage-2 SMPO (v1/v2), parallel `K=3` on-policy rollouts (9 shards), multi-seed evaluations (6 shards), and BF16 shard merging on Modal Volume `halo-runs` v2 (~4.5 total H200-hours across all runs and ablations).
- **White Circle (`/api/events`, inline policies)**: Audited all 187 held-out 2026 forecasts across Base 1536, Stage-1 SFT v2, and Stage-2 SMPO v2 (561 live API calls, `p50 ≈ 167 ms`) against 3 custom inline policies for temporal hindsight leakage, verbatim quote integrity, and forecast contract consistency.
- **Lovable**: Hosts the public interactive 2026 Forecast Explorer, calibration dashboard, and technical writeup built from measured JSON artifacts.
- **Linkup Rewind (`/v1/rewind/search`, non-partner tool)**: Retrieved point-in-time frozen web snapshots strictly at `asOf = as_of_date` across all 772 markets to guarantee zero future-news leakage.
- **Daytona (`daytona[v0-sdk]`, non-partner tool)**: Executed isolated sandbox verification of 50 training and 60 held-out test `python_calc` scripts (`110/110` passed).
- **OpenAI API (`openai: gpt-5.4-mini`, non-partner tool)**: Generated blind point-in-time teacher traces strictly on `train`/`val` frozen sources (never seeing outcomes or test rows).
- **Hugging Face Hub**: Hosts the public dataset `hsilvosa/rewindcast-v1` and BF16 checkpoint `hsilvosa/rewindcast-inkling2-mini`.

---

## 7. Third-Party Materials & Limitations

- **Third-party materials**: Base model `thinkingmachines/Inkling-2-Mini` (Thinking Machines Lab); Polymarket public Gamma/CLOB historical resolution metadata; frozen web excerpts retrieved via Linkup Rewind; Halo 1.3.1 training framework (`whitecircle/halo`, Apache 2.0 with Supplemental Terms); GSM8K (`openai/gsm8k`).
- **Limitations**:
  1. Reading 3–5 frozen news snippets without live market prices or polling aggregators cannot consistently beat the real-money Polymarket crowd (`0.2310` Brier) across all domains (`SMPO v2` achieves `0.2563`, beating Base `0.2678` and cutting ECE by `49.9%`, though still slightly above naive `0.2500` primarily due to 2026 `policy_elections` surprises).
  2. `Inkling-2-Mini` (`inkling2_loop`) is not yet supported in vLLM, so inference uses `transformers` eager attention (`~6.26 s` p50 on H200).
  3. On `policy_elections` (`n=55`, YES rate `58%`), frozen news articles alone carry high residual variance compared to live polling/betting markets.
