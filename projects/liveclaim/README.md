# LiveClaim (`ft-gemma`)

Real-time spoken claim triage and byte-exact multi-source fact verification built on **`google/gemma-4-26B-A4B-it`** post-trained with **Halo 1.3.0** (`Stage-1 SFT` + `Stage-2 On-Policy SMPO` under `EP=2`).

- **Live interactive demo (Lovable, public):** [https://liveclaim-demo.lovable.app/](https://liveclaim-demo.lovable.app/)
- **Technical writeup (Lovable, public):** [https://liveclaim-demo.lovable.app/writeup.html](https://liveclaim-demo.lovable.app/writeup.html)
- **Canonical 3-seed pass rate (`hsilvosa/liveclaim-v1`, `n=341`):** `0.747801` → **`0.899316`** (`+15.15 pts`)
- **General retention:** `GSM8K 0.9567`, `Format-IF 1.000`, `0/341` markdown fences
- **White Circle audit:** `150/150` clean (`flagged=false`)
- **Video demo trace:** `3` unseen broadcasts (`37` turns, `66` verifications, `49` visible decisive cards, `59/66` byte-exact, `66/66` White Circle clean)

## Repository Layout

```text
projects/liveclaim/
├── core/                  # Prompt builders, strict-JSON schema & deterministic verifier
│   ├── schema.py
│   └── verifier.py
├── streaming/             # Modular real-time pipeline (pure stdlib)
│   ├── config.py          # Default paths & tiered domain lists
│   ├── clients.py         # vLLM, Tavily, Firecrawl & White Circle HTTP clients
│   ├── retrieval.py       # Root-domain cap (<=1), freshness, causal end_date gating
│   ├── whisper_asr.py     # OpenAI Whisper ASR, turn grouping & ffmpeg prep
│   ├── pipeline.py        # Mode-1 triage -> retrieval -> Mode-2 verify orchestration
│   └── server.py          # Local HTTP server (demo, writeup, /gallery, /themes/*, API)
├── eval/                  # Canonical 3-seed evals, anti-leakage audit & White Circle check
│   ├── eval_liveclaim.py
│   ├── eval_general.py
│   ├── audit_dataset.py
│   └── whitecircle_audit.py
├── modal_jobs/            # Remote H200 / CPU Modal jobs (SFT, SMPO, eval, replay, HF push)
├── data_pipeline/         # Corpus collection, cleaning & multi-source conflict mining
├── configs/               # Halo YAML training recipes & Gemma-4 non-thinking chat template
├── tools/                 # Operational helpers (`smoke_apis.py`, `sync_space.py`, `export_lovable.py`)
├── web/                   # Modular frontend core (`liveclaim-core.js`), gallery & 10 themes
│   ├── gallery.html
│   ├── liveclaim-core.js
│   ├── theme-switcher.js
│   └── themes/            # 10 interchangeable interactive demo layouts
├── space/                 # Zero-GPU static Hugging Face Space / Lovable bundle
├── artifacts/             # Canonical evaluation JSONs & recorded live/video traces
├── tests/                 # Deterministic unit & artifact integrity test suite
├── WRITEUP.md             # Competition technical writeup
└── MODEL_CARD.md          # Hugging Face model card
```

> **Backward compatibility:** Root-level entrypoints (`live_stream.py`, `eval_liveclaim.py`, `schema.py`, `verifier.py`, `modal_*.py`, etc.) remain as lightweight shims forwarding to their subpackages so existing CLI commands and `competition/submission.yaml` keep working without changes.

## Quick Commands (run from repo root)

```bash
# Run unit & trace integrity tests
python -m pytest projects/liveclaim/tests/ -v

# Start local interactive demo (default UI at /, 10-theme gallery at /gallery)
python -m projects.liveclaim.live_stream --serve-ui --port 8765

# Promote any theme from web/themes/ into standalone demo_ui.html + space/index.html
python -m projects.liveclaim.tools.sync_space --apply-theme 02-control-room

# Sync active demo, trace, and rebuild space/writeup.html from WRITEUP.md
python -m projects.liveclaim.tools.sync_space
```

## Extending LiveClaim

- **Add/adjust authoritative or blocked domains:** edit `PRIMARY_DATA_DOMAINS`, `WIRE_AND_RESEARCH_DOMAINS`, or `BLOCKED_DOMAINS` in `streaming/config.py`.
- **Swap a search/scrape/LLM client:** pass custom callables (`search_fn`, `scrape_fn`, `chat_fn`, `wc_fn`) to `streaming.retrieval.retrieve_claim_sources` or `streaming.pipeline.run_turn_pipeline`.
- **Add a new broadcast clip:** append an entry to `VIDEO_CLIPS` in `modal_jobs/modal_video_demo.py`.
- **Add a new UI theme:** create an HTML file under `web/themes/` importing `/web/liveclaim-core.js` and register it in `web/theme-switcher.js` and `web/gallery.html`.
