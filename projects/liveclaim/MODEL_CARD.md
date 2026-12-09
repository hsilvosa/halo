---
library_name: transformers
base_model: google/gemma-4-26B-A4B-it
datasets:
  - hsilvosa/liveclaim-v1
language:
  - en
license: apache-2.0
pipeline_tag: text-generation
tags:
  - white-circle-halo
  - ft-gemma
  - gemma4
  - smpo
  - fact-verification
  - real-time-claim-triage
---

# LiveClaim Gemma-4 26B-A4B

Post-trained variant of [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) built for the **White Circle Halo Competition** (`ft-gemma` track) with **Halo 1.3.0** (`SFT` + on-policy verifier-scored `SMPO`, `EP=2` on `2x H200`). It triages spoken claims and verifies them against retrieved web sources with byte-exact quotes during live interviews, debates, podcasts, and earnings calls.

- **Interactive broadcast demo (Lovable):** [https://liveclaim-demo.lovable.app/](https://liveclaim-demo.lovable.app/)
- **Technical writeup:** [https://liveclaim-demo.lovable.app/writeup.html](https://liveclaim-demo.lovable.app/writeup.html)

## Task Modes

1. **`live_triage`**: Classifies a live transcript turn with rolling speaker context as `"CHECK"` or `"SKIP"` (`opinion`, `banter_or_greeting`, `question_only`, `future_prediction`, `vague_uncheckable`), extracts verbatim `speaker_quote` substrings from the target turn, resolves pronouns into standalone `atomic_claim` strings, and generates 1–3 concise web queries.
2. **`live_verify`**: Cross-checks an extracted claim against 2–5 retrieved Firecrawl sources relative to `event_date`, producing strict JSON with `verdict` (`SUPPORTED`, `REFUTED`, `CONFLICTING`, `UNVERIFIABLE`), `temporal_status` (`CURRENT`, `OUTDATED_CLAIM`, `TIME_UNSPECIFIED`), disjoint `supporting_source_ids` / `refuting_source_ids`, byte-exact substring `evidence[].quote` citations, and a neutral 1-sentence `concise_correction` for `REFUTED` or `CONFLICTING`.

## Training Summary

- **Dataset**: [`hsilvosa/liveclaim-v1`](https://huggingface.co/datasets/hsilvosa/liveclaim-v1) — `1,417` verified rows across 54 public transcripts and compositional multi-source conflicts (`885` train / `191` val / `341` test; `0` event/URL overlap across splits, max cross-split 8-gram Jaccard `0.384615`, `0` deterministic verifier self-consistency failures).
- **Stage-1 SFT (`561.72 s` on `2x H200`, Halo `EP=2`)**: Attention (`q/k/v/o_proj`) + native grouped-EP expert LoRA (`gate_up_proj`, `down_proj`, `r=64`, `alpha=128`, `lr=8e-5`, `max_length=8192`, packing) on `953` balanced train rows (`3x` oversampling `CONFLICTING` and `OUTDATED_CLAIM`), using an aligned `enable_thinking=False` Gemma-4 template (`gemma4_liveclaim_sft.jinja`) so SFT matches vLLM's `<|turn>model\n<|channel>thought\n<channel|>` generation prefix. Best checkpoint (`checkpoint-55`, `eval_loss=0.1304`) was streaming-merged into BF16 (`287.2 s`).
- **On-Policy Preference Generation (`727.92 s` on `1x H200`)**: Sampled `K=6` rollouts (`temperature=0.85`) strictly on `train` (`885`) and `val` (`191`) with vLLM and scored every rollout with `projects/liveclaim/verifier.py`, yielding `957` train pairs (`924` natural on-policy + `33` programmatic hard negatives for underrepresented `UNVERIFIABLE` / `CONFLICTING` / `OUTDATED_CLAIM` train rows, mean reward gap `0.4105`) and `142` val pairs (`100%` on-policy, mean reward gap `0.4821`).
- **Stage-2 SMPO (`1984.65 s` on `2x H200`, Halo `EP=2`)**: Reference-free Smooth Margin Preference Optimization (`beta=1.0`, `initial_margin=0.10`, `target_margin=0.35`, `chosen_sft_ratio=0.75`, `loss_type=smooth_lower_bound`, `lr=1.5e-5`, `max_length=5120`), streaming-merged at `checkpoint-240` (`284.22 s`).

## 3-Seed Evaluation (`hsilvosa/liveclaim-v1` `test_eval.jsonl`, `n=341`, seeds `42, 43, 44`)

Evaluated on Modal `H200` via `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (`temperature=0.2`, `max_tokens=1024`, `enable_thinking=false`, `--moe-backend triton --reasoning-parser gemma4`).

| Metric | Base (`gemma-4-26B-A4B-it`) | Stage-1 SFT | Stage-2 SFT+SMPO |
|---|---:|---:|---:|
| `overall_strict_pass_rate` | `0.747801` | `0.847507` | **`0.899316`** |
| `mean_reward` | `0.836203` | `0.903054` | **`0.920499`** |
| `live_triage.strict_pass_rate` (`n=216`) | `0.770062` | `0.890432` | **`0.935185`** |
| `live_triage.false_alarm_rate` (↓) | `0.066007` | `0.042904` | **`0.013201`** |
| `live_triage.transcript_quote_exact_rate` | `0.839506` | `0.922839` | **`0.950617`** |
| `live_triage.claim_token_f1` | `0.689851` | `0.781759` | **`0.804260`** |
| `live_verify.strict_pass_rate` (`n=125`) | `0.709333` | `0.773333` | **`0.837333`** |
| `live_verify.strict_pass_with_temporal_rate` | `0.536000` | `0.661333` | **`0.741333`** |
| `live_verify.verdict_macro_f1` | `0.889668` | `0.894365` | **`0.931699`** |
| `live_verify.per_class_f1.REFUTED` | `0.918033` | `0.945455` | **`1.000000`** |
| `live_verify.per_class_f1.CONFLICTING` | `0.842105` | `0.858442` | **`0.888889`** |
| `live_verify.per_class_f1.UNVERIFIABLE` | `0.897436` | `0.871215` | **`0.925724`** |
| `live_verify.byte_exact_citation_rate` | `0.826667` | `0.890667` | **`0.914667`** |
| `live_verify.hallucinated_quote_rate` (↓) | `0.164740` | `0.071661` | **`0.061158`** |
| `live_verify.temporal_accuracy` | `0.712000` | `0.792000` | **`0.840000`** |
| General `GSM8K` (`n=100`, 3 seeds) | `0.963333` | `0.960000` | `0.956667` |
| General `Format-IF` (`n=50`, 3 seeds) | `1.000000` | `1.000000` | `1.000000` |
| White Circle Policy Audit (`150` items, 3 fact-check policies) | `148/150` clean | `147/150` clean | **`148/150` clean** (`0` fabricated-quote flags) |

## Limitations

- Primary training and evaluation splits are English-only (`1,417` rows across `54` events plus multi-source conflict seeds); cross-lingual spoken transcripts were not benchmarked here.
- Remaining errors on Stage-2 SFT+SMPO include `6.12 %` non-verbatim source quotes (`byte_exact_citation_rate = 0.9147`), `0.8889` `CONFLICTING` F1, and `16.0 %` `temporal_status` misses (mostly at the `CURRENT` vs `TIME_UNSPECIFIED` boundary).
- In end-to-end live broadcast playback (`live_demo_trace.json`), live web search and Firecrawl scraping (`11,218.71 ms` mean on `CHECK` turns) dominate wall latency compared to model inference (`1,738.59 ms` mean triage, `3,433.95 ms` mean verify).
- Live verdicts depend entirely on the quality and freshness of retrieved sources and should be displayed alongside their verbatim `evidence[].quote` substrings and URLs (enforced programmatically in `live_stream.py`).
