---
title: LiveClaim — Real-Time Broadcast Fact-Checker
emoji: 🎙️
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
---

# LiveClaim — Real-Time Spoken Claim Triage & Byte-Exact Verification

Video-synced editorial demonstration powered by **LiveClaim** (`google/gemma-4-26B-A4B-it` post-trained with Halo Stage-1 SFT + Stage-2 On-Policy SMPO):

1. **Presidential Debate — Crime, FBI Data & Jobs** (ABC News, Sept 10, 2024 — unseen broadcast)
2. **Senate Confirmation Hearing — Medicaid & Medicare** (NBC News, Jan 29, 2025 — unseen broadcast)
3. **FOMC Press Conference — GDP, Jobs & Inflation** (Federal Reserve, Mar 19, 2025 — unseen broadcast)

Every verdict in `video_demo_trace.json` was generated end-to-end by serving the Stage-2 SMPO checkpoint on Modal (`H200`, `vLLM 0.32.0`) with authoritative Tavily + Firecrawl retrieval, deterministic byte-exact substring verification, and White Circle policy auditing.
