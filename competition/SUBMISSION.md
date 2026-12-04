# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: firecrawl, white-circle, modal, openrouter
- Team lead: @hsilvosa
- Branch of the public fork that holds the final code: ft-gemma-live-factcheck

## What changed and why

Post-training `google/gemma-4-26B-A4B-it` with Halo (SFT + SMPO/Offline-GRPO) for real-time spoken claim triage and multi-source fact verification during live interviews, debates, and podcasts. The model operates in two deterministic strict-JSON modes: `live_triage` (separating checkable factual assertions from opinions/banter with byte-exact transcript quotes and web queries) and `live_verify` (cross-checking 2–5 retrieved Firecrawl sources to produce calibrated `SUPPORTED` / `REFUTED` / `CONFLICTING` / `UNVERIFIABLE` verdicts, temporal status, and byte-exact evidence quotes).

## Result

Measurements are currently in progress (baseline and post-trained evaluations on `google/gemma-4-26B-A4B-it` will be recorded here once executed).

## How to reproduce

```bash
# Pending finalized eval command once dataset and trained checkpoint are ready.
```

2 GPUs (`H200`), runtime pending measurement.

## What it builds on

Nothing (pending final audit of third-party transcript/dataset sources).

## Limits

Current initial scaffold only includes the deterministic verifier and schema; corpus construction, training, and 3-seed evaluation are pending.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hsilvosa, 2026-12-04
