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

1. **Debate 29-N España — Feijóo vs. Sánchez (Debate Completo)** (Diario ABC, Nov 19, 2026 — unseen Spanish election debate)
2. **US Presidential Debate — Harris vs. Trump (Full Broadcast Highlights)** (ABC News, Sept 10, 2024 — unseen clip)
3. **US Senate Hearing — Healthcare, Medicaid & Medicare** (NBC News, Jan 29, 2025 — unseen clip)
4. **FOMC Press Conference — GDP, Jobs & Inflation** (Federal Reserve, Mar 19, 2025 — unseen clip)

Every verdict in `video_demo_trace.json` was generated end-to-end by serving the Stage-2 SMPO checkpoint on Modal (`H200`, `vLLM 0.32.0`) with official primary-data and neutral wire retrieval (1 URL per root domain), deterministic byte-exact substring verification, and White Circle policy auditing.
