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

We post-trained `google/gemma-4-26B-A4B-it` with Halo 1.3.0 (Stage-1 `EP=2` LoRA SFT followed by Stage-2 on-policy verifier-scored SMPO) for spoken claim triage and multi-source fact verification during live interviews, debates, and podcasts. The model runs in two strict-JSON modes: `live_triage` (separating checkable claims from opinions and banter with byte-exact transcript quotes and search queries) and `live_verify` (cross-checking 2–5 Firecrawl sources to output `SUPPORTED`, `REFUTED`, `CONFLICTING`, or `UNVERIFIABLE` verdicts, temporal status, and byte-exact evidence quotes). Aligning Gemma-4's non-thinking training template (`projects/liveclaim/configs/gemma4_liveclaim_sft.jinja`) with vLLM's `<|channel>thought\n<channel|>` prefix removed all markdown-fence wrapping (`0/341`). A public zero-login video-synced demo and Telemetry view run on Lovable (`https://liveclaim-demo.lovable.app/`, writeup at `https://liveclaim-demo.lovable.app/writeup.html`), backed by `projects/liveclaim/artifacts/video_demo_trace.json`, a static Space bundle (`projects/liveclaim/space/`), Vite exporter (`projects/liveclaim/tools/export_lovable.py`), and Whisper audio CLI (`projects/liveclaim/live_stream.py`).

## Result

Measured on `1x H200` (`vLLM 0.32.0`, `temp=0.2`, `max_tokens=1024`, `enable_thinking=false`, 3 repeats, seeds `42, 43, 44`) on `hsilvosa/liveclaim-v1` `test_eval.jsonl` (`341` rows):

- Overall `liveclaim_strict_pass_rate`: `0.747801` (Base `google/gemma-4-26B-A4B-it`) -> `0.899316` (Stage-2 SFT+SMPO), `mean_reward` `0.836203 -> 0.920499`.
- Triage (`n=216`): strict pass `0.770062 -> 0.935185`, false alarms `0.066007 -> 0.013201`, verbatim transcript quotes `0.839506 -> 0.950617`.
- Verify (`n=125`): strict pass `0.709333 -> 0.837333` (`0.536000 -> 0.741333` with temporal status), verdict macro F1 `0.889668 -> 0.931699`, byte-exact citations `0.826667 -> 0.914667`, hallucinated quotes `0.164740 -> 0.061158`, temporal accuracy `0.712000 -> 0.840000`.
- General checks: GSM8K (`n=100`, 3 seeds) `0.963333 -> 0.956667`, Format-IF (`n=50`, 3 seeds) `1.000000 -> 1.000000`; White Circle audit (3 fact-checking policies, `150` test items) `148/150` clean (`0` fabricated-quote or JSON-contract flags).

## How to reproduce

```bash
python -m projects.liveclaim.eval_liveclaim --spawn-vllm --model hsilvosa/liveclaim-gemma4-26b-a4b --eval-data hsilvosa/liveclaim-v1 --hf-file test_eval.jsonl --seeds 42,43,44 --out /tmp/liveclaim_eval.json
```

Pass `--model google/gemma-4-26B-A4B-it` for the base model (runs on `1x H200` in `whitecircle/halo:vllm-0.32.0-1.3.0`, `~8.0` minutes per model). Training uses `2x H200` (`42.4` minutes combined SFT+SMPO via `torchrun --nproc_per_node=2 scripts/training/sft.py projects/liveclaim/configs/sft_gemma4_26b_a4b_lora_ep2.yaml && torchrun --nproc_per_node=2 scripts/training/preference/smpo.py projects/liveclaim/configs/smpo_gemma4_26b_a4b_lora_ep2.yaml`).

## What it builds on

Nothing (dataset `hsilvosa/liveclaim-v1` built from public spoken transcripts and Firecrawl/Tavily retrieval via `projects/liveclaim/data_pipeline/`, annotated with `openai: gpt-5.4-mini` and `mistral: mistral-medium-2604`).

## Limits

- English-only benchmark across public spoken transcripts and mined multi-source conflicts.
- Public demo & writeup are live on Lovable (`https://liveclaim-demo.lovable.app/` and `https://liveclaim-demo.lovable.app/writeup.html`); checkpoint `hsilvosa/liveclaim-gemma4-26b-a4b`, dataset `hsilvosa/liveclaim-v1`, backup Space `hsilvosa/liveclaim-demo`, and `final_review: false` on private `ft-gemma-live-factcheck` stay staged until final publish.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hsilvosa, 2026-12-04
