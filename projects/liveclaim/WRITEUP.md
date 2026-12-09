# LiveClaim: Real-Time Spoken Claim Triage and Byte-Exact Multi-Source Fact Verification (`ft-gemma`)

- **Team lead**: `@hsilvosa`
- **Track**: `ft-gemma` (`google/gemma-4-26B-A4B-it`)
- **Partner tracks**: `firecrawl`, `white-circle`, `modal`, `lovable`
- **Branch**: `ft-gemma-live-factcheck`
- **Live demo (public, no login)**: [https://liveclaim-demo.lovable.app/](https://liveclaim-demo.lovable.app/)
- **Technical writeup**: [https://liveclaim-demo.lovable.app/writeup.html](https://liveclaim-demo.lovable.app/writeup.html)

## What changed and why

Fact-checking live interviews, earnings calls, and debates fails when an open model either spams retrieval on opinions and banter, paraphrases evidence quotes so viewers cannot verify what a source actually wrote, or fails to abstain when retrieved pages lack the exact metric or timeframe.

Stock `google/gemma-4-26B-A4B-it` already parses schemas cleanly on clean text (`0.9738` / `0.9733` valid JSON across triage and verification), yet on `hsilvosa/liveclaim-v1` (`341` held-out test rows) it achieves only `0.7478` overall strict pass (`0.7701` triage, `0.7093` verify, `0.5360` verify with temporal status), with `16.47 %` non-verbatim or fabricated source quotes, `6.60 %` false alarms on `SKIP` turns, and `71.20 %` temporal accuracy.

We post-trained `google/gemma-4-26B-A4B-it` with **Halo 1.3.0** (`SFT` followed by on-policy verifier-scored `SMPO` under `EP=2` on `2x H200`) to close the deterministic strict-pass, byte-exact quotation, temporal awareness, and abstention gaps while keeping general math (`GSM8K-100`) and instruction-following (`Format-IF-50`) intact.

## Method

### 1. Corpus & Anti-Leakage Verification (`hsilvosa/liveclaim-v1`)

We scraped `54` real public transcripts (`32` train / `8` val / `14` test) and mined compositional multi-source conflicts (`[s] -> SUPPORTED` paired with `[s'] -> REFUTED`) using **Tavily** search + **Firecrawl** `/v1/scrape` markdown extraction, annotated with `openai: gpt-5.4-mini` and dual-teacher blind consensus (`mistral: mistral-medium-2604`) on `test`:

- **Splits**: `885` train / `191` val / `341` test (`1,417` total rows).
- **Deterministic audit (`projects/liveclaim/audit_dataset.py`)**: `0` `event_id` overlaps, `0` source URL overlaps across splits, max cross-split 8-gram Jaccard `0.384615`, and `0` verifier self-consistency failures across all `1,417` gold rows (`strict_pass_with_temporal = true` on `100 %`).
- **Balanced SFT split (`train_sft_balanced.jsonl`)**: `953` train rows applying `3x` oversampling strictly within `train` to `34` `CONFLICTING` and `OUTDATED_CLAIM` examples.

### 2. Fixing Gemma-4's Train/Inference Chat-Template Asymmetry

During our first Stage-1 SFT run, the model jumped from `0.7478` to `0.8798` when markdown fences were stripped, yet scored `0.0000` raw because `341 / 341` outputs wrapped JSON in fenced code blocks (`json`). Inspecting Google's stock `chat_template.jinja` explained why:

- With `add_generation_prompt=False` (used during SFT), stock Gemma-4 renders `<|turn>model\n{content}`.
- With `add_generation_prompt=True` and `enable_thinking=False` (used during vLLM generation), stock Gemma-4 appends `<|turn>model\n<|channel>thought\n<channel|>`.

Because the SFT adapter had never seen `<|channel>thought\n<channel|>` at turn start, token `0` fell back to base-model markdown formatting. Creating an aligned template (`projects/liveclaim/configs/gemma4_liveclaim_sft.jinja`) that renders `<|turn>model\n<|channel>thought\n<channel|>` on non-thinking training turns (while keeping `add_generation_prompt=True` character-identical to stock Gemma-4) and matching `assistant_message_template` dropped markdown fences to **`0 / 341`**.

### 3. Two-Stage Halo 1.3.0 Training (`EP=2` on `2x H200`)

1. **Stage-1 SFT (`projects/liveclaim/configs/sft_gemma4_26b_a4b_lora_ep2.yaml`)**: LoRA `r=64, alpha=128` on attention (`q/k/v/o_proj`) plus Halo's native grouped-EP expert adapters (`gate_up_proj`, `down_proj`), `attn_implementation: sdpa`, `packing: true`, `max_length: 8192`, `lr: 8e-5`, `train_on_completions_only: true`. Best validation checkpoint (`checkpoint-55`, `eval_loss=0.1304`) trained in `561.72 s` and streaming-merged in `287.20 s`.
2. **On-Policy Rollout Collection & Verifier Scoring (`projects/liveclaim/modal_generate_smpo_pairs.py`)**: Sampled `K=6` rollouts (`temperature=0.85`) strictly on `train` and `val` using the merged SFT checkpoint on vLLM (`727.92 s`), scored deterministically via `verifier.py`, yielding `957` train pairs (`924` natural on-policy + `33` programmatic hard negatives for underrepresented `UNVERIFIABLE` / `CONFLICTING` / `OUTDATED_CLAIM` train rows, mean reward gap `0.4105`) and `142` val pairs (`100 %` on-policy, mean reward gap `0.4821`).
3. **Stage-2 SMPO (`projects/liveclaim/configs/smpo_gemma4_26b_a4b_lora_ep2.yaml`)**: Reference-free Smooth Margin Preference Optimization initialized from the merged SFT model (`beta=1.0`, `initial_margin=0.10`, `target_margin=0.35`, `chosen_sft_ratio=0.75`, `loss_type=smooth_lower_bound`, `lr=1.5e-5`, `max_length=5120`), trained in `1984.65 s` and streaming-merged at `checkpoint-240` (`284.22 s`). Combined training GPU time: `42.4 min` on `2x H200`.

## Results

### 3-Seed Canonical Evaluation (`test_eval.jsonl`, `n=341`, seeds `42, 43, 44`, `vLLM 0.32.0` on `H200`)

| Metric | Baseline | Stage-1 SFT | Stage-2 SFT+SMPO | Gain vs Base |
|---|---:|---:|---:|---:|
| **`overall_strict_pass_rate`** | `0.747801` | `0.847507` | **`0.899316`** | **+15.15 pts** |
| `mean_reward` | `0.836203` | `0.903054` | **`0.920499`** | **+0.0843** |
| `live_triage.strict_pass_rate` (`n=216`) | `0.770062` | `0.890432` | **`0.935185`** | **+16.51 pts** |
| `live_triage.false_alarm_rate` (↓) | `0.066007` | `0.042904` | **`0.013201`** | **-80.0% rel** |
| `live_triage.transcript_quote_exact_rate` | `0.839506` | `0.922839` | **`0.950617`** | **+11.11 pts** |
| `live_triage.claim_token_f1` | `0.689851` | `0.781759` | **`0.804260`** | **+11.44 pts** |
| `live_verify.strict_pass_rate` (`n=125`) | `0.709333` | `0.773333` | **`0.837333`** | **+12.80 pts** |
| `live_verify.strict_pass_with_temporal_rate` | `0.536000` | `0.661333` | **`0.741333`** | **+20.53 pts** |
| `live_verify.verdict_macro_f1` | `0.889668` | `0.894365` | **`0.931699`** | **+4.20 pts** |
| `live_verify.per_class_f1.REFUTED` | `0.918033` | `0.945455` | **`1.000000`** | **+8.20 pts** |
| `live_verify.per_class_f1.CONFLICTING` | `0.842105` | `0.858442` | **`0.888889`** | **+4.68 pts** |
| `live_verify.per_class_f1.UNVERIFIABLE` | `0.897436` | `0.871215` | **`0.925724`** | **+2.83 pts** |
| `live_verify.byte_exact_citation_rate` | `0.826667` | `0.890667` | **`0.914667`** | **+8.80 pts** |
| `live_verify.hallucinated_quote_rate` (↓) | `0.164740` | `0.071661` | **`0.061158`** | **-62.9% rel** |
| `live_verify.temporal_accuracy` | `0.712000` | `0.792000` | **`0.840000`** | **+12.80 pts** |
| General `GSM8K` (`n=100`, 3 seeds) | `0.963333` | `0.960000` | `0.956667` | `-0.67 pts` |
| General `Format-IF` (`n=50`, 3 seeds) | `1.000000` | `1.000000` | `1.000000` | `0.00 pts` |

Stage-1 SFT alone slightly over-predicted `SUPPORTED` on `UNVERIFIABLE` claims (`0.8974 -> 0.8712`). Stage-2 on-policy SMPO restored and raised abstention to `0.9257` (`+5.45 pts` over SFT), brought `REFUTED` F1 to `1.0000` across all 3 seeds, and cut `live_triage` false alarms to `1.32 %`.

### White Circle Policy Compliance Audit (`whitecircle_policy_audit.json`)

Audited `150` test interactions per model (`125` `live_verify` + `25` `CHECK` `live_triage`, `450` `/api/events` calls total, `0` HTTP errors, full untruncated source context) against three LiveClaim fact-checking inline policies (`projects/liveclaim/configs/whitecircle_policies.json`: fabricated/altered evidence quote, contradictory verdict and source attribution, and unjustified verdict or broken JSON contract):
- **Baseline**: `148 / 150` clean (`0.9867`, `2` flagged under `Contradictory verdict and source attribution`, `p50=161.27 ms`).
- **Stage-1 SFT**: `147 / 150` clean (`0.9800`, `3` flagged under `Contradictory verdict and source attribution`, `p50=161.83 ms`).
- **Stage-2 SFT+SMPO**: **`148 / 150` clean (`0.9867`, `0` fabricated-quote or JSON-contract flags, `2` flagged under `Contradictory verdict and source attribution`, `p50=160.42 ms`, `p95=431.88 ms`)**.

### End-to-End Live Broadcast Replay (`live_demo_trace.json`)

Streamed an `8`-turn held-out sequence (`4` `SKIP` + `4` `CHECK` turns from `test` transcripts) live on Modal `H200` against real **Tavily + Firecrawl + White Circle**:
- Triage matched `7 / 8` expected actions (`SKIP` turn on a pure analyst question correctly held at `170.45 ms` without triggering retrieval).
- On the `3` triggered `CHECK` turns (`5` claims extracted: `SUPPORTED`, `UNVERIFIABLE`, `CONFLICTING`), **`5 / 5` (`100 %`) passed programmatic `is_byte_exact_substring` citation checks** and **`5 / 5` (`100 %`) passed White Circle clean (`flagged=false`)**.
- Mean latency breakdown: triage `1,738.59 ms` (including cold CUDA warmup on turn 0; `154–187 ms` on warm `SKIP` turns), live retrieval `11,218.71 ms` on `CHECK`, verify `3,433.95 ms` on `CHECK`.

### Video-Synced Broadcast Demo & OpenAI Whisper Live Audio (`video_demo_trace.json`)

Streamed `37` timestamped turns sampled across three real embeddable YouTube broadcasts in Spanish and English (all completely outside `train`, `val`, and `test`) on Modal `H200` with future-pledge pre-filtering, event-year freshness filtering, Spanish native query retrieval, and tiered primary-data retrieval (prioritizing institutional/official data and neutral fact-checkers/wires, `0` government PR self-citations, max `1` URL per root domain, `0` social/video aggregators; `live_stream.py` also enforces strict pre-event `end_date` causal cutoffs and continuous Whisper streaming in live deployment):
- **Clip 1 — Debate 29-N España: Feijóo vs. Sánchez (`es_debate_29n_2026`, `0ge5WDh_fho`, `10:18–72:44`):** `12` sampled turns in Spanish covering both candidates (`2` `SKIP`, `10` `CHECK`), `24` verifications (`5` `REFUTED` — `3` Sánchez / `2` Feijóo, `1` `CONFLICTING`, `10` `SUPPORTED`, `8` `UNVERIFIABLE` hidden in UI; citing `gob.es`, `bde.es`, `congreso.es`, `europa.eu`, `efe.com`, `rtve.es`, `europapress.es`, `elpais.com`, `abc.es`, `lavanguardia.com`, `newtral.es`, `maldita.es`, `reuters.com`), `21/24` byte-exact, `24/24` White Circle clean, with toggleable English translations (`EN Translation` / `Original ES`) preserving original verbatim provenance.
- **Clip 2 — US Presidential Debate: Economy, Crime & Foreign Policy (`abc_debate_balanced_2024`, `4dOgWZsDB6Q`, `05:05–75:51`):** `14` sampled turns covering both candidates (`2` `SKIP`, `12` `CHECK`), `25` verifications (`7` `REFUTED` — `5` Trump / `2` Harris, `1` `CONFLICTING`, `13` `SUPPORTED`, `4` `UNVERIFIABLE`; citing `defense.gov`, `congress.gov`, `bls.gov`, `sec.gov`, `brookings.edu`, `reuters.com`, `apnews.com`, `bbc.com`, `pbs.org`, `npr.org`, `wsj.com`, `cnbc.com`, `washingtonpost.com`), `22/25` byte-exact, `25/25` White Circle clean.
- **Clip 3 — FOMC Press Conference: Chair Powell (`fomc_powell_2025_03_19`, `zmfyoadWHME`, `00:12–03:39`):** `11` consecutive opening-briefing turns (`2` `SKIP`, `9` `CHECK`), `17` verifications (`1` `CONFLICTING`, `11` `SUPPORTED`, `5` `UNVERIFIABLE`; citing `federalreserve.gov`, `bea.gov`, `bls.gov`, `fred.stlouisfed.org`, `stlouisfed.org`, `congress.gov`, `oecd.org`, `brookings.edu`, `pbs.org`, `reuters.com`, `cnbc.com`, `wsj.com`), `16/17` byte-exact, `17/17` White Circle clean.
- **Combined 3-clip real run:** `37` turns, `31` `CHECK` turns, `66` verifications (`49` verifiable cards shown in the editorial UI plus `17` abstentions logged in JSON; **`12` `REFUTED`**, **`3` `CONFLICTING`**, **`59/66` deterministic byte-exact**, **`66/66` White Circle clean**, `0` duplicate root domains), mean triage `1,567.74 ms`, mean verify `2,001.79 ms`, mean retrieval `36,868.48 ms`.
- **Swiss Precision Grid playback UI** (`projects/liveclaim/demo_ui.html`, modular theme `03-swiss-grid` with zero-GPU static bundle `projects/liveclaim/space/` and Lovable Vite + React + TypeScript exporter `projects/liveclaim/tools/export_lovable.py`) is hosted publicly without login on **Lovable** at [https://liveclaim-demo.lovable.app/](https://liveclaim-demo.lovable.app/) alongside this writeup at [https://liveclaim-demo.lovable.app/writeup.html](https://liveclaim-demo.lovable.app/writeup.html). It clearly labels itself as a recorded trace of sampled turns while live deployment runs continuously via Whisper, maps claim markers proportionally to real broadcast timestamps with minimal local collision spreading, adds verdict filters (`ALL` / `FALSE` / `DISPUTED` / `TRUE`), `Copy claim link` (`?clip=&claim=`), `← / →` keyboard navigation, defaults to English translations on the Spanish debate (`EN` / `ES`), and provides a dedicated **Telemetry** tab; `projects/liveclaim/live_stream.py` retains pure-stdlib OpenAI Whisper (`whisper-1`) `--media` / `/api/transcribe-and-check` live audio support.

## How to reproduce

```bash
# 1. Unit tests & deterministic corpus anti-leakage audit
python -m pytest projects/liveclaim/tests/ -v
python -m projects.liveclaim.audit_dataset --data-dir projects/liveclaim/data/v1

# 2. Stage-1 SFT + On-policy SMPO (Halo 1.3.0 on Modal 2x H200)
modal run projects/liveclaim/modal_train_sft.py
modal run projects/liveclaim/modal_generate_smpo_pairs.py
modal run projects/liveclaim/modal_train_smpo.py

# 3. 3-Seed evaluation + White Circle policy audit + Live Demo replay
modal run projects/liveclaim/modal_eval.py --model google/gemma-4-26B-A4B-it --tag baseline-gemma4-26b-a4b
modal run projects/liveclaim/modal_eval.py --model /mnt/halo/checkpoints/liveclaim-smpo-gemma4-26b-a4b-merged --tag smpo-gemma4-26b-a4b
python -m projects.liveclaim.whitecircle_audit
modal run projects/liveclaim/modal_live_demo.py
modal run projects/liveclaim/modal_video_demo.py
python -m projects.liveclaim.live_stream --serve-ui --port 8765
```

## Platforms used

- **Firecrawl**: Live markdown scraping (`/v1/scrape`) of `54` public spoken transcripts, multi-source conflict evidence retrieval during corpus construction, and real-time evidence retrieval during live broadcast replay (`live_demo_trace.json`, `video_demo_trace.json` — `180` full page scrapes).
- **Modal**: `2x H200` distributed SFT (`561.72 s` train + `287.20 s` merge) and SMPO (`1,984.65 s` train + `284.22 s` merge) on `whitecircle/halo:hopper-1.3.0` (`EP=2`), `1x H200` on-policy rollout generation (`727.92 s`), 3-seed `vLLM 0.32.0` evaluations across all 3 stages, and ephemeral end-to-end live replay (`halo-runs` Volume v2).
- **White Circle**: Automated `/api/events` policy evaluation across `450` held-out test interactions (`150` per model across Baseline, Stage-1 SFT, and Stage-2 SFT+SMPO) plus live inline event checks inside `live_stream.py` (`66 / 66` clean in `video_demo_trace.json`).
- **Lovable**: Imported our exported Vite + React + TypeScript demo bundle (`tools/export_lovable.py`), refined the **Swiss Precision Grid** editorial UI (wiring the `ALL / FALSE / DISPUTED / TRUE` verdict filter bar to `#verdictFilterBar`, monochrome `Copy claim link`, `tabular-nums`, keyboard navigation hints, mobile overflow fixes, and `writeup.html` heading code scale while preserving `public/video_demo_trace.json` verbatim), and hosts both the public zero-login interactive demo ([liveclaim-demo.lovable.app](https://liveclaim-demo.lovable.app/)) and public writeup ([liveclaim-demo.lovable.app/writeup.html](https://liveclaim-demo.lovable.app/writeup.html)) on Lovable's free tier (`$0` hosting cost).
- **Supporting APIs**: **Tavily** search for candidate evidence URL discovery; **OpenAI** (`gpt-5.4-mini`) and **Mistral** (`mistral-medium-2604`) for synthetic dataset annotation and blind dual-teacher `test` consensus; **Hugging Face Hub** for dataset hosting (`hsilvosa/liveclaim-v1`), merged checkpoint hosting (`hsilvosa/liveclaim-gemma4-26b-a4b`), backup static Space (`hsilvosa/liveclaim-demo`), and base model weights (`google/gemma-4-26B-A4B-it`).

## Third-party materials

- Base weights: `google/gemma-4-26B-A4B-it` (Gemma Terms of Use / Apache-2.0 metadata).
- Public spoken transcripts (earnings calls, central bank & agency briefings, public interviews) and open web pages cited by URL inside each example.
- GSM8K evaluation split (`openai/gsm8k`).

## Limitations

- Primary evaluation splits are English-only; non-English live streams were not benchmarked.
- Stage-2 SFT+SMPO still has `6.12 %` non-verbatim citations, `0.8889` `CONFLICTING` F1, and `16.0 %` `temporal_status` misses (`CURRENT` vs `TIME_UNSPECIFIED`).
- Live retrieval latency (`11.2 s` mean per `CHECK` turn) dominates end-to-end turn wall time compared to vLLM inference.
