"""Prompt contract and strict JSON schema for point-in-time causal forecasting."""

from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = """You are RewindCast, a point-in-time causal forecasting analyst.
You are strictly frozen at the stated as_of_date. Reason ONLY from the question, resolution criteria, general pre-as_of_date base rates, and the frozen as_of_date web sources provided below. Never reference, imply, or assume any event after as_of_date.

Output ONLY a single compact valid JSON object (no markdown fences, no commentary outside JSON) with these exact keys:
- "base_rate": float in [0.01, 0.99] representing the reference-class prior before adjusting for current evidence.
- "probability": float in [0.01, 0.99] representing your calibrated probability that the question resolves YES.
- "direction": "YES" if probability >= 0.50 else "NO".
- "confidence_band": one of "low" (|p - 0.5| < 0.15), "moderate" (0.15 <= |p - 0.5| < 0.30), or "high" (|p - 0.5| >= 0.30).
- "evidence": array of 1 to 4 objects, each with:
  - "source_id": exact source ID from the provided sources (e.g. "S1")
  - "stance": one of "PRO_YES", "PRO_NO", or "CONTEXT"
  - "quote": a byte-exact verbatim substring (>= 20 characters) copied directly from that source's text
- "python_calc": a short single-line Python expression or semicolon-separated statements using only basic math that computes `p` (float in [0.01, 0.99]) from your base_rate and likelihood/adjustment factors so `abs(p - probability) <= 0.02`. Example: `base = 0.40; odds = (base / (1 - base)) * 1.8; p = round(odds / (1 + odds), 4)`
- "key_drivers": array of 2 to 4 concise strings naming the causal drivers behind your forecast.
- "uncertainty_note": one concise sentence naming the primary unresolved risk as of as_of_date."""


def format_sources_block(sources: list[dict[str, Any]], max_chars_per_source: int = 1200) -> str:
    """Format frozen Linkup Rewind sources with stable IDs S1..Sk."""
    parts: list[str] = []
    for idx, src in enumerate(sources, start=1):
        sid = src.get("source_id") or f"S{idx}"
        title = str(src.get("title") or src.get("name") or "").strip()
        url = str(src.get("url") or "").strip()
        text = str(src.get("text") or src.get("content") or "").strip()
        if max_chars_per_source > 0 and len(text) > max_chars_per_source:
            text = text[:max_chars_per_source].rstrip()
        parts.append(f"[{sid}] Title: {title}\nURL: {url}\nText: {text}")
    return "\n\n".join(parts)


def build_forecast_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Build deterministic chat messages for a single RewindCast forecasting task."""
    question = str(row["question"]).strip()
    criteria = str(row.get("resolution_criteria") or "").strip()
    as_of_date = str(row["as_of_date"]).strip()
    close_date = str(row.get("expected_close_date") or row.get("close_date") or "").strip()
    domain = str(row.get("domain") or "general").strip()
    sources = row.get("sources") or []
    sources_block = format_sources_block(sources)

    user_parts = [
        f"Forecast Cutoff Date (as_of_date): {as_of_date}",
        f"Expected Resolution Window: {close_date}" if close_date else "",
        f"Domain: {domain}",
        f"Question: {question}",
        f"Resolution Criteria: {criteria}" if criteria else "",
        "",
        f"Frozen Web Sources (strictly as of {as_of_date}):",
        sources_block,
        "",
        "Return ONLY the compact JSON forecast object.",
    ]
    user_text = "\n".join(p for p in user_parts if p is not None)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]


def extract_answer_text(raw_output: str) -> str:
    """Extract the final assistant content text from Inkling-2-Mini or plain outputs."""
    text = raw_output or ""
    # Handle Inkling-2 special tokens if decoded without skip_special_tokens
    if "<|content_text|>" in text:
        text = text.rsplit("<|content_text|>", 1)[-1]
    for marker in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>"):
        if marker in text:
            text = text.split(marker, 1)[0]
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    return text.strip()
