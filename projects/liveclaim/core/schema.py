"""Strict JSON schemas, prompt builders, and structural validators for LiveClaim.

Uses Python standard library only so evaluation runs cleanly inside the Halo container
with zero extra package installs.
"""

from __future__ import annotations

import json
import re
from typing import Any

TRIAGE_ACTIONS: tuple[str, ...] = ("CHECK", "SKIP")
SKIP_REASONS: tuple[str, ...] = (
    "opinion",
    "banter_or_greeting",
    "question_only",
    "future_prediction",
    "vague_uncheckable",
)
VERDICTS: tuple[str, ...] = ("SUPPORTED", "REFUTED", "CONFLICTING", "UNVERIFIABLE")
TEMPORAL_STATUSES: tuple[str, ...] = ("CURRENT", "OUTDATED_CLAIM", "TIME_UNSPECIFIED")
EVIDENCE_STANCES: tuple[str, ...] = ("SUPPORTS", "REFUTES", "CONTEXT")

MIN_QUOTE_CHARS = 12

TRIAGE_SYSTEM_PROMPT = (
    "You are LiveClaim-Triage, a real-time spoken-claim detector for live interviews, "
    "debates, and earnings calls. Output STRICT JSON ONLY (no markdown fences, no prose "
    "before or after the JSON object).\n\n"
    "Decide whether the target speaker turn contains at least one concrete, checkable "
    "factual claim (numbers, dates, quotes, policy/legal facts, historical events, "
    "corporate/technical metrics).\n"
    '- Return action="SKIP" for opinions, value judgments, greetings/banter, pure '
    "questions, future predictions, or vague statements with no checkable fact. "
    'When action="SKIP", ALWAYS include a valid non-null "skip_reason" and set '
    '"claims": [].\n'
    '- Return action="CHECK" when at least one verifiable claim appears. When '
    'action="CHECK", ALWAYS set "skip_reason": null, extract EVERY distinct '
    'concrete factual claim in the target turn into "claims", resolve '
    "pronouns/references from prior context turns into self-contained atomic_claim "
    "strings, copy speaker_quote as an EXACT verbatim substring of target_turn, and "
    "provide 1 to 3 concise web search_queries.\n\n"
    "Schema:\n"
    '{"mode":"live_triage","action":"CHECK"|"SKIP","skip_reason":null|"opinion"|'
    '"banter_or_greeting"|"question_only"|"future_prediction"|"vague_uncheckable",'
    '"claims":[{"claim_id":"c1","speaker":"...","speaker_quote":"<exact substring of '
    'target turn>","atomic_claim":"...","search_queries":["..."]}]}'
)

VERIFY_SYSTEM_PROMPT = (
    "You are LiveClaim-Verify, a real-time multi-source fact verifier. Output STRICT "
    "JSON ONLY (no markdown fences, no prose before or after the JSON object).\n\n"
    "Verify the atomic spoken claim ONLY against the provided retrieved sources "
    "(do not rely on memory when sources are silent or incomplete).\n"
    "- Verdict rules:\n"
    '  * "SUPPORTED": >=1 source supports the claim and none refute it.\n'
    '  * "REFUTED": >=1 source refutes the claim and none support it.\n'
    '  * "CONFLICTING": >=1 source supports and >=1 source refutes the claim.\n'
    '  * "UNVERIFIABLE": provided sources do not verify or refute the specific claim '
    "(missing metric, wrong entity, wrong year/scope, or off-topic).\n"
    '- temporal_status: "CURRENT" (claim matches current timeframe/event_date), '
    '"OUTDATED_CLAIM" (claim cites an older superseded figure/fact as current), or '
    '"TIME_UNSPECIFIED".\n'
    "- Every evidence[].quote MUST be an EXACT byte-for-byte verbatim substring "
    f"(at least {MIN_QUOTE_CHARS} characters) copied from that source_id's content.\n"
    "- For REFUTED or CONFLICTING, write a neutral 1-sentence concise_correction "
    "grounded strictly in the cited quotes; otherwise set concise_correction to null.\n\n"
    "Schema:\n"
    '{"mode":"live_verify","verdict":"SUPPORTED"|"REFUTED"|"CONFLICTING"|'
    '"UNVERIFIABLE","temporal_status":"CURRENT"|"OUTDATED_CLAIM"|"TIME_UNSPECIFIED",'
    '"supporting_source_ids":["S1"],"refuting_source_ids":[],"evidence":[{"source_id":'
    '"S1","stance":"SUPPORTS"|"REFUTES"|"CONTEXT","quote":"<exact substring of source>"]}'
    ',"concise_correction":null|"..."}'
)

_GEMMA_THOUGHT_RE = re.compile(r"^<\|channel>thought\n.*?<channel\|>\s*", re.DOTALL)


def build_triage_messages(
    event_date: str,
    event_title: str,
    context_turns: list[dict[str, Any]],
    target_turn: dict[str, Any],
) -> list[dict[str, str]]:
    """Build chat messages for Mode 1 (live spoken claim triage)."""
    ctx_lines = [
        f"[{t.get('timestamp', '00:00')}] {t.get('speaker', 'Speaker')}: {t.get('text', '')}"
        for t in context_turns
    ]
    ctx_block = "\n".join(ctx_lines) if ctx_lines else "(none)"
    target_line = (
        f"[{target_turn.get('timestamp', '00:00')}] "
        f"{target_turn.get('speaker', 'Speaker')}: {target_turn.get('text', '')}"
    )
    user_content = (
        f"Event: {event_title}\n"
        f"Event Date: {event_date}\n\n"
        f"Recent Context Turns:\n{ctx_block}\n\n"
        f"Target Turn (speaker_quote MUST be a verbatim substring of the text below):\n"
        f"{target_line}\n"
        f"Target Text Only:\n{target_turn.get('text', '')}"
    )
    return [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_verify_messages(
    event_date: str,
    event_title: str,
    transcript_excerpt: str,
    atomic_claim: str,
    sources: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build chat messages for Mode 2 (multi-source evidence verification)."""
    src_blocks = []
    for src in sources:
        sid = src["source_id"]
        title = src.get("title", "")
        url = src.get("url", "")
        pub_date = src.get("published_date") or "unknown"
        content = src.get("content", "")
        src_blocks.append(
            f"=== SOURCE {sid} ===\n"
            f"Title: {title}\n"
            f"URL: {url}\n"
            f"Published Date: {pub_date}\n"
            f"Content:\n{content}"
        )
    sources_text = "\n\n".join(src_blocks)
    user_content = (
        f"Event: {event_title}\n"
        f"Event Date: {event_date}\n"
        f"Transcript Excerpt: {transcript_excerpt}\n"
        f"Atomic Claim to Verify: {atomic_claim}\n\n"
        f"Retrieved Sources:\n{sources_text}"
    )
    return [
        {"role": "system", "content": VERIFY_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_json_output(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse strict JSON output.

    Rejects markdown code fences and surrounding prose so strict JSON compliance
    is measured honestly. Strips an optional leading empty or closed Gemma thought
    channel block if emitted before the JSON object.
    """
    if not isinstance(raw_text, str):
        return None, "output is not a string"
    cleaned = _GEMMA_THOUGHT_RE.sub("", raw_text).strip()
    if not cleaned:
        return None, "empty output"
    if not (cleaned.startswith("{") and cleaned.endswith("}")):
        return None, "output must be a single JSON object without prose or markdown fences"
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"json decode error: {exc}"
    if not isinstance(parsed, dict):
        return None, "top-level JSON value must be an object"
    return parsed, None


def _is_nonempty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def validate_triage_payload(obj: dict[str, Any]) -> list[str]:
    """Validate structural and logical consistency of a Mode 1 triage payload."""
    errors: list[str] = []
    if obj.get("mode") != "live_triage":
        errors.append("mode must be 'live_triage'")
    action = obj.get("action")
    if action not in TRIAGE_ACTIONS:
        errors.append(f"invalid action: {action!r}")
        return errors

    skip_reason = obj.get("skip_reason")
    claims = obj.get("claims")
    if not isinstance(claims, list):
        errors.append("claims must be a list")
        return errors

    if action == "SKIP":
        if skip_reason not in SKIP_REASONS:
            errors.append(f"SKIP requires skip_reason in {SKIP_REASONS}, got {skip_reason!r}")
        if len(claims) != 0:
            errors.append("SKIP requires claims to be empty")
    else:  # CHECK
        if skip_reason is not None:
            errors.append("CHECK requires skip_reason to be null")
        if len(claims) == 0:
            errors.append("CHECK requires at least one claim")
        for idx, item in enumerate(claims):
            if not isinstance(item, dict):
                errors.append(f"claims[{idx}] must be an object")
                continue
            for field in ("claim_id", "speaker", "speaker_quote", "atomic_claim"):
                if not _is_nonempty_str(item.get(field)):
                    errors.append(f"claims[{idx}].{field} must be a non-empty string")
            queries = item.get("search_queries")
            if (
                not isinstance(queries, list)
                or not (1 <= len(queries) <= 3)
                or not all(_is_nonempty_str(q) for q in queries)
            ):
                errors.append(f"claims[{idx}].search_queries must be 1..3 non-empty strings")
    return errors


def _validate_source_id_list(
    val: Any, field_name: str, valid_source_ids: set[str], errors: list[str]
) -> list[str]:
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        errors.append(f"{field_name} must be a list of strings")
        return []
    if len(set(val)) != len(val):
        errors.append(f"{field_name} contains duplicate source_ids")
    unknown = [x for x in val if x not in valid_source_ids]
    if unknown:
        errors.append(f"{field_name} contains unknown source_ids: {unknown}")
    return val


def validate_verify_payload(obj: dict[str, Any], valid_source_ids: set[str]) -> list[str]:
    """Validate structural and logical consistency of a Mode 2 verify payload."""
    errors: list[str] = []
    if obj.get("mode") != "live_verify":
        errors.append("mode must be 'live_verify'")
    verdict = obj.get("verdict")
    if verdict not in VERDICTS:
        errors.append(f"invalid verdict: {verdict!r}")
    temporal = obj.get("temporal_status")
    if temporal not in TEMPORAL_STATUSES:
        errors.append(f"invalid temporal_status: {temporal!r}")

    sup_ids = _validate_source_id_list(
        obj.get("supporting_source_ids"), "supporting_source_ids", valid_source_ids, errors
    )
    ref_ids = _validate_source_id_list(
        obj.get("refuting_source_ids"), "refuting_source_ids", valid_source_ids, errors
    )
    if set(sup_ids) & set(ref_ids):
        errors.append("supporting_source_ids and refuting_source_ids must be disjoint")

    evidence = obj.get("evidence")
    valid_ev_items: list[dict[str, str]] = []
    if not isinstance(evidence, list):
        errors.append("evidence must be a list")
    else:
        for idx, ev in enumerate(evidence):
            if not isinstance(ev, dict):
                errors.append(f"evidence[{idx}] must be an object")
                continue
            sid = ev.get("source_id")
            stance = ev.get("stance")
            quote = ev.get("quote")
            if not isinstance(sid, str) or sid not in valid_source_ids:
                errors.append(f"evidence[{idx}].source_id invalid: {sid!r}")
            if stance not in EVIDENCE_STANCES:
                errors.append(f"evidence[{idx}].stance invalid: {stance!r}")
            if not isinstance(quote, str) or len(quote.strip()) < MIN_QUOTE_CHARS:
                errors.append(
                    f"evidence[{idx}].quote must be a string of at least {MIN_QUOTE_CHARS} chars"
                )
            if (
                isinstance(sid, str)
                and sid in valid_source_ids
                and stance in EVIDENCE_STANCES
                and isinstance(quote, str)
                and len(quote.strip()) >= MIN_QUOTE_CHARS
            ):
                valid_ev_items.append({"source_id": sid, "stance": stance, "quote": quote})

    sup_ev_sids = {ev["source_id"] for ev in valid_ev_items if ev["stance"] == "SUPPORTS"}
    ref_ev_sids = {ev["source_id"] for ev in valid_ev_items if ev["stance"] == "REFUTES"}
    correction = obj.get("concise_correction")

    if verdict == "SUPPORTED":
        if len(sup_ids) < 1 or len(ref_ids) != 0:
            errors.append("SUPPORTED requires >=1 supporting_source_ids and 0 refuting_source_ids")
        if not (set(sup_ids) & sup_ev_sids):
            errors.append("SUPPORTED requires at least one SUPPORTS evidence item for supporting_source_ids")
    elif verdict == "REFUTED":
        if len(ref_ids) < 1 or len(sup_ids) != 0:
            errors.append("REFUTED requires >=1 refuting_source_ids and 0 supporting_source_ids")
        if not (set(ref_ids) & ref_ev_sids):
            errors.append("REFUTED requires at least one REFUTES evidence item for refuting_source_ids")
        if not _is_nonempty_str(correction):
            errors.append("REFUTED requires a non-empty concise_correction")
    elif verdict == "CONFLICTING":
        if len(sup_ids) < 1 or len(ref_ids) < 1:
            errors.append("CONFLICTING requires >=1 supporting_source_ids and >=1 refuting_source_ids")
        if not (set(sup_ids) & sup_ev_sids) or not (set(ref_ids) & ref_ev_sids):
            errors.append("CONFLICTING requires both SUPPORTS and REFUTES evidence items")
        if not _is_nonempty_str(correction):
            errors.append("CONFLICTING requires a non-empty concise_correction")
    elif verdict == "UNVERIFIABLE":
        if len(sup_ids) != 0 or len(ref_ids) != 0:
            errors.append("UNVERIFIABLE requires empty supporting_source_ids and refuting_source_ids")

    return errors
