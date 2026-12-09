# RewindCast: Point-in-Time Causal Forecasting & Evidence-Grounded Research on Inkling-2-Mini

**Team lead:** @hsilvosa  
**Track:** `ft-inkling` (`thinkingmachines/Inkling-2-Mini`, Halo 1.3.1 `f46dfdbb0bd1217101ed308fd449485d0602d01e`)  
**Partner tracks:** `modal`, `white-circle`, `lovable`  
**Base commit:** `f46dfdbb0bd1217101ed308fd449485d0602d01e` (Halo 1.3.1)

---

## 1. What We Built and Why

LLM forecasting evaluations routinely leak future information through live web search or correlated multi-market event groups. Meanwhile, base reasoning models such as `thinkingmachines/Inkling-2-Mini` (a 24-layer Looped MoE with 3× core looping and 128 experts) either exhaust practical token budgets inside `<|content_thinking|>` (`5.8%` JSON completion at 768 tokens) or require 2× the budget (`1,536` tokens, `14.71 s` p50) while still posting negative Brier skill (`0.2567`), `76.2%` strict contract compliance, and `54.7%` direction accuracy.

**RewindCast** builds a 1,528-market zero-leakage causal forecasting benchmark using **Linkup Rewind** (`asOf` frozen dual-query web search) and post-trains `thinkingmachines/Inkling-2-Mini` with **Halo 1.3.1** so that at **half the token budget (`768` tokens)** and **`2.06×` lower latency (`7.13 s` vs `14.71 s`)**, it achieves:
- **`89.81%`** strict grounded pass (`+13.60 pp` vs Base 1536, `+85.28 pp` vs Base 768), **`99.51%`** valid JSON & schema, **`97.90%`** `python_calc` match, **`91.42%`** all-quotes-exact (`97.73%` micro)
- **`57.77%`** direction accuracy (`+3.08 pp` vs Base 1536), **`0.6165`** ROC AUC, **`0.2514`** mean Brier (**`0.2494` 3-seed consensus**, beating naive `0.2500` and Base `0.2567`), and **`0.7011`** Log Score (vs Base `0.7167`)
- **`100.0%` `GSM8K-40`** and **`100.0%` `Format-IF-20`** (zero general capability degradation; `+5.0 pp` on Format-IF)
- **`0/206` temporal hindsight flags** in live **White Circle** 3-policy inline audits and **`59/60` (`98.3%`)** isolated **Daytona v0** sandbox executions.

---

## 2. Zero-Leakage Dual-Query Corpus (`hsilvosa/rewindcast-v1`, `v2/`)

We harvested 1,528 resolved binary Polymarket events across 2023–2026 (max 1 market per event, `p_market(asOf) ∈ [0.12, 0.88]`, natural pre-resolution trading day closest to ~10 days before close — fixing an artificial `p=0.50` coin-flip selection bias present in our v1 corpus). Every market is enriched via **dual-query Linkup Rewind (`/v1/rewind/search`, `asOf = as_of_date`)**:
- **Query 1**: clean question (breaking news and official facts strictly as of `as_of_date`)
- **Query 2**: domain-tailored quantitative context (polling/surveys for `policy_elections`, analyst consensus for `macro_fed`/`finance_markets`, diplomatic/status updates for `geopolitics`)
- Results are filtered to remove all prediction-market and betting domains, deduplicated per root domain, and re-ranked by entity/keyword overlap with the question (top 5 sources, mean `4.96` distinct domains/row).

| Split | Rows | YES Rate | `as_of_date` Window | `closed_date` Window | Crowd Brier | Crowd AUC |
|---|---:|---:|---|---|---:|---:|
| `train` | 1,202 | 39.6% | `2023-02-07` .. `2025-09-05` | `2023-02-15` .. `2025-09-16` | 0.1620 | 0.8306 |
| `val` | 120 | 52.5% | `2025-08-21` .. `2026-01-21` | `2025-09-17` .. `2026-01-31` | 0.1735 | 0.8496 |
| `test` (2026 only) | 206 | 45.6% | `2025-12-17` .. `2026-11-27` | `2026-02-01` .. `2026-12-07` | 0.2021 | 0.7567 |

Deterministic audit (`projects/rewindcast/artifacts/v2_leakage_audit.json`): `pass = true`, `0` `id/market_id/event_id/slug/question` overlaps across splits, `0` `as_of >= closed` errors, `0` prediction-market URLs, strictly ordered chronological `closed_date` splits, max train–test 5-gram Jaccard `0.4667`.

---

## 3. Method & Iterative Scientific Progression (v1 Ablations → v2 Champion)

### What We Learned on v1 (`n = 187`, single-query Linkup Rewind)
1. **Ablation 1 — Naive SFT v1 (`gpt-5.4-mini`, `brier <= 0.40`, Bayesian odds)**: suffered rejection-sampling survivorship bias (`Brier = 0.2782`, `ECE = 0.1695`, `42/187` extreme predictions) and mental-math / `confidence_band` drift (`schema_valid = 68.1%`, `python_calc = 78.1%`, `strict_pass = 48.1%`).
2. **Ablation 2 — Calc-First SFT v2**: computing exact additive arithmetic (`base + pro_yes - pro_no`) and verifying `confidence_band` inside `<|content_thinking|>` *before* JSON rocketed `schema_valid` to `99.82%`, `python_calc` to `98.75%`, and `strict_pass` to `89.13%` (`+41.0 pp`), cutting `ECE` `-37.7%` (`0.1702 → 0.1060`).
3. **Ablation 3 — Stage-2 On-Policy SMPO v2 (Halo 1.3.1)**: `K=3` on-policy rollouts (`357` train / `63` val pairs) further improved every metric monotonically on v1: `strict_pass 89.13% → 90.55%`, `JSON 100.0%`, `python_calc 99.64%`, `ECE 0.1060 → 0.0853` (`-49.9%` vs Base), `Brier 0.2619 → 0.2563`, `Dir Acc 50.62% → 54.19%`, with `reasoning_effort = 0.2` confirmed optimal over `0.1` and `0.6`.

### Scaling to Champion SFT v3 on Dual-Query Corpus v2 (`1,528` markets)
Diagnosing why v1 capped out around `Brier 0.2563` revealed three data bottlenecks: small `train` size (`494`), coin-flip `as_of` bias (`+15 * |p - 0.5|`), and weaker single-query retrieval/teacher.
- We scaled to `1,528` dual-query markets and generated blind calc-first traces via frontier **`openai: gpt-5.4`** (`1,185/1,202` = `98.6%` strict blind pass on `train`, `119/120` = `99.2%` on `val`, `0` arithmetic errors).
- We YES/NO-balanced `train_sft_v3.jsonl` (`776` traces, `yes_rate = 46.5%`, `0` extremes outside `[0.15, 0.85]`, `ROC AUC = 0.885`) and trained LoRA `r=32, alpha=64` in **Halo 1.3.1** (`sft_v3_inkling2_mini_lora_1gpu.yaml`, `1× H200`, 3 epochs, `3,021 s`, monotonic `eval_loss: 0.4208 → 0.4078 → 0.4059`), merging `checkpoint-285` into 13 BF16 shards (`229 s`).

---

## 4. Results

### Primary Benchmark: RewindCast v2 Dual-Query 2026 Test (`n = 206`, 3 Seeds: `42, 43, 44`, H200)

| Model | Budget (`effort`) | Strict Pass ↑ | JSON ↑ | Schema ↑ | PyCalc ↑ | Quotes Exact ↑ | Brier ↓ | Log Score ↓ | Dir Acc ↑ | p50 Lat ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | 768 (`0.2`) | 4.53% | 5.83% | 5.50% | 5.66% | 4.85% | 0.2550* | 0.7071 | 3.07% | 8.16 s |
| Base `Inkling-2-Mini` | 1536 (`0.1`) | 76.21% | 96.12% | 84.79% | 94.66% | 88.03% | 0.2567 | 0.7167 | 54.69% | 14.71 s |
| **RewindCast SFT v3** | **768 (`0.2`)** | **89.81%** | **99.51%** | **99.51%** | **97.90%** | **91.42%** | **0.2514** (`0.2494` cons.) | **0.7011** | **57.77%** (`0.6165` AUC) | **7.13 s** |

- **General Guardrails (SFT v3)**: `GSM8K-40 = 100.0%` (Base `100.0%`), `Format-IF-20 = 100.0%` (Base `95.0%`).
- **White Circle 3-Policy Inline Audit** (`n = 206 × 2 = 412` live `/api/events` calls): `0/206` temporal hindsight flags on both Base 1536 (`94.66%`, `p50=206.4 ms`) and SFT v3 (`94.17%`, `p50=197.5 ms`, `artifacts/v2_whitecircle_audit.json`).
- **Daytona Live Sandbox Audit**: `59/60` (`98.33%`) executed and `58/60` (`96.67%`) matched `probability` on SFT v3 2026 test predictions inside Daytona v0 sandbox `babd0e5d-5c3d-4473-9e20-6ebb3e926c4f` (`3.54 s`, `artifacts/v2_daytona_test_verification.json`).

### Supporting v1 Ablations (`n = 187`, single-query corpus, 3 Seeds)

| Model | Strict Pass ↑ | JSON ↑ | PyCalc ↑ | Brier ↓ | ECE ↓ | Dir Acc ↑ | p50 Lat ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 1536 (`e=0.1`) | 78.25% | 95.90% | 94.47% | 0.2678 | 0.1702 | 47.95% | 11.41 s |
| SFT v1 (naive filter) | 48.13% | 100.00% | 78.07% | 0.2782 | 0.1695 | 56.15% | 4.65 s |
| SFT v2 (calc-first) | 89.13% | 99.82% | 98.75% | 0.2619 | 0.1060 | 50.62% | 6.55 s |
| SMPO v2 (on-policy) | 90.55% | 100.00% | 99.64% | 0.2563 | 0.0853 | 54.19% | 6.26 s |

`reasoning_effort` sweep on v1 SMPO v2 (seed 42): `0.1` (`Brier 0.2613`, `ECE 0.1374`) → **`0.2` optimal** (`Brier 0.2539`, `ECE 0.0895`, `Strict 90.91%`) → `0.6` (`Brier 0.2619`, `ECE 0.1011`).

---

## 5. How to Reproduce

Inside the Halo 1.3.1 container (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`) on `1× H200`:

```bash
# 1. Deterministic verifier tests
python -m pytest projects/rewindcast/tests/ -q

# 2. Train RewindCast SFT v3 with Halo 1.3.1
python scripts/training/sft.py projects/rewindcast/configs/sft_v3_inkling2_mini_lora_1gpu.yaml

# 3. Evaluate on held-out 2026 dual-query test set (n=206, 3 seeds + GSM8K/Format-IF)
python -m projects.rewindcast.eval.eval_rewindcast \
  --model hsilvosa/rewindcast-inkling2-mini \
  --test-file projects/rewindcast/data/v2/test.jsonl \
  --tag v2-sft-v3-inkling2-mini \
  --seeds 42,43,44 \
  --reasoning-effort 0.2 \
  --max-new-tokens 768 \
  --batch-size 24 \
  --run-general
```

---

## 6. Platforms Used

- **Modal (NVIDIA H200, `halo:hopper-1.3.1`)**: Ran all Halo 1.3.1 training runs (SFT v1/v2/v3, SMPO v1/v2), parallel on-policy rollouts, 6-shard multi-seed evaluations, and BF16 shard merges on Modal Volume `halo-runs` v2.
- **White Circle (`/api/events`, inline policies)**: Audited `412` v2 held-out 2026 forecasts (`206 × 2` models, `p50 ≈ 198 ms`) and `561` v1 forecasts (`187 × 3` models) with 3 custom inline policies for temporal hindsight leakage, verbatim quote integrity, and contract consistency.
- **Lovable**: Hosts the public interactive 2026 Forecast Explorer, calibration dashboard, and technical writeup generated directly from measured JSON artifacts.
- **Linkup Rewind (`/v1/rewind/search`, non-partner tool)**: Retrieved dual-query point-in-time frozen web snapshots strictly at `asOf = as_of_date` across 1,528 markets.
- **Daytona (`daytona[v0-sdk]`, non-partner tool)**: Executed isolated sandbox verification of `python_calc` scripts (`50/50` train, `60/60` v1 SMPO test, `59/60` exec / `58/60` match on v2 SFT v3 test).
- **OpenAI API (`openai: gpt-5.4` & `gpt-5.4-mini`, non-partner tool)**: Generated strictly blind point-in-time teacher traces on `train`/`val` frozen sources only.
- **Hugging Face Hub**: Hosts `hsilvosa/rewindcast-v1` (v1 + v2 splits) and BF16 checkpoint `hsilvosa/rewindcast-inkling2-mini`.

---

## 7. Third-Party Materials & Limitations

- **Third-party materials**: Base model `thinkingmachines/Inkling-2-Mini` (Thinking Machines Lab); Polymarket public Gamma/CLOB historical resolution metadata; frozen web excerpts via Linkup Rewind; Halo 1.3.1 (`whitecircle/halo`, Apache 2.0 with Supplemental Terms); GSM8K (`openai/gsm8k`).
- **Limitations**:
  1. Reading 3–5 frozen news snippets without live market prices or polling aggregators still trails the real-money Polymarket crowd (`0.2021` Brier vs SFT v3 `0.2514` / `0.2494` consensus).
  2. SFT v3 still exhibits mild overconfidence (`ECE = 0.1338`, `mean |p - 0.5| = 0.189`); linear shrinkage diagnostic on seed 42 indicates `~0.014` further Brier headroom (`0.2544 → 0.2402`) that a Stage-2 SMPO v3 pass would capture (skipped to stay within GPU budget; demonstrated via our v1 SMPO v2 ablation).
  3. `Inkling-2-Mini` (`inkling2_loop`) is not yet supported in vLLM, so inference uses `transformers` eager attention (`~7.13 s` p50 on H200).
