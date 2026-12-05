---
title: LiveClaim Broadcast Chyron Demo
emoji: 🎙️
colorFrom: blue
colorTo: slate
sdk: static
app_file: index.html
pinned: false
---

# LiveClaim — Real-Time Spoken Claim Triage & Byte-Exact Verification

Interactive video-synced broadcast chyron playback produced by **LiveClaim** (`google/gemma-4-26B-A4B-it` post-trained with Halo Stage-1 SFT + Stage-2 On-Policy SMPO):

- **Clip 1:** ABC News Presidential Debate — Harris vs. Trump (September 10, 2024, unseen broadcast with live false claims refuted on-screen)
- **Clip 2:** FOMC Press Conference — Chair Jerome Powell (March 19, 2025, 100% unseen broadcast outside dataset splits)
- **Clip 3:** Satya Nadella on Dwarkesh Podcast (February 19, 2025, held-out test event)

Every spoken turn in `video_demo_trace.json` was generated end-to-end by serving the Stage-2 SMPO checkpoint on Modal (`H200`, `vLLM 0.32.0`) with live Tavily + Firecrawl evidence retrieval, deterministic byte-exact substring validation, and White Circle policy auditing.
