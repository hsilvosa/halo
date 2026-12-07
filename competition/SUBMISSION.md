# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: firecrawl, white-circle, modal, lovable
- Team lead: @hsilvosa
- Branch of the public fork that holds the final code: ft-gemma-live-factcheck

## What changed and why

Post-training `google/gemma-4-26B-A4B-it` with Halo (SFT + SMPO/Offline-GRPO) for real-time spoken claim triage and multi-source fact verification during live interviews, debates, and podcasts. The model operates in two deterministic strict-JSON modes: `live_triage` (separating checkable factual assertions from opinions/banter with byte-exact transcript quotes and web queries) and `live_verify` (cross-checking 2–5 retrieved Firecrawl sources to produce calibrated `SUPPORTED` / `REFUTED` / `CONFLICTING` / `UNVERIFIABLE` verdicts, temporal status, and byte-exact evidence quotes). Includes a Swiss Precision Grid video-synced single-claim fact-check UI and Telemetry inspector hosted publicly without login on Lovable (`https://liveclaim-demo.lovable.app/`, writeup at `https://liveclaim-demo.lovable.app/writeup.html`) covering unseen Spanish and English broadcasts (`projects/liveclaim/demo_ui.html`, `projects/liveclaim/artifacts/video_demo_trace.json`) with tiered primary-data retrieval, static backup Space bundle (`projects/liveclaim/space/`), reproducible Vite exporter (`projects/liveclaim/tools/export_lovable.py`), and OpenAI Whisper audio CLI support (`projects/liveclaim/live_stream.py`).

## Result

- Metric (`liveclaim_strict_pass_rate`, fraction): baseline `google/gemma-4-26B-A4B-it` = `0.747801`; Stage-2 SFT+SMPO (`EP=2` LoRA) = `0.899316` (3 repeats, seeds `42, 43, 44`, `vLLM 0.32.0 (H200)`, `temp=0.2`, `max_tokens=1024`, `enable_thinking=false` on `hsilvosa/liveclaim-v1` `test_eval.jsonl`, `341` rows).

## How to reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/sft.py projects/liveclaim/configs/sft_gemma4_26b_a4b_lora_ep2.yaml && torchrun --nproc_per_node=2 scripts/training/preference/smpo.py projects/liveclaim/configs/smpo_gemma4_26b_a4b_lora_ep2.yaml
python -m projects.liveclaim.eval_liveclaim --api-base http://127.0.0.1:8000/v1 --model google/gemma-4-26B-A4B-it --eval-data hsilvosa/liveclaim-v1 --hf-file test_eval.jsonl --seeds 42,43,44
```

Hardware: `2` GPUs (`H200`), combined SFT+SMPO training runtime `42.4` minutes (`eval` ran on `H200`).

## What it builds on

Nothing (dataset `hsilvosa/liveclaim-v1` built from public spoken transcripts and Firecrawl/Tavily retrieval via `projects/liveclaim/data_pipeline/`, annotated with `openai: gpt-5.4-mini` and `mistral: mistral-medium-2604`).

## Limits

- English-only benchmark across public spoken transcripts and mined multi-source conflicts.
- Public demo & writeup are live on Lovable (`https://liveclaim-demo.lovable.app/` and `https://liveclaim-demo.lovable.app/writeup.html`); checkpoint `hsilvosa/liveclaim-gemma4-26b-a4b`, dataset `hsilvosa/liveclaim-v1`, backup Space `hsilvosa/liveclaim-demo`, and `final_review: false` on private `ft-gemma-live-factcheck` stay staged until final publish.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hsilvosa, 2026-12-04
