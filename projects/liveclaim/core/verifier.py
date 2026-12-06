"""100% deterministic offline verifier and scorer for LiveClaim (Modes 1 & 2).

Computes per-row metrics, deterministic rewards in [0.0, 1.0] for SMPO/Offline GRPO,
and aggregated benchmark reports (Macro-F1, FAR, byte-exact citation rate, abstention F1)
using Python standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from projects.liveclaim.core.schema import (
    MIN_QUOTE_CHARS,
    VERDICTS,
    parse_json_output,
    validate_triage_payload,
    validate_verify_payload,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def is_byte_exact_substring(quote: str, text: str, min_len: int = MIN_QUOTE_CHARS) -> bool:
    """Return True iff quote is a verbatim byte-exact substring of text with min_len."""
    if not isinstance(quote, str) or not isinstance(text, str):
        return False
    if len(quote.strip()) < min_len:
        return False
    return quote in text


def token_f1(pred: str, gold: str) -> float:
    """Compute multiset token F1 between two strings."""
    p_toks = _tokenize(pred or "")
    g_toks = _tokenize(gold or "")
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def set_f1(pred: set[Any], gold: set[Any]) -> float:
    """Compute exact F1 between two sets (1.0 when both are empty)."""
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if tp == 0:
        return 0.0
    prec = tp / len(pred)
    rec = tp / len(gold)
    return 2.0 * prec * rec / (prec + rec)


def _best_claim_match(
    pred_claims: list[dict[str, Any]], gold_claims: list[dict[str, Any]]
) -> tuple[float, float]:
    """Return (best_quote_overlap, best_atomic_claim_f1) averaged across gold claims."""
    if not gold_claims:
        return (1.0 if not pred_claims else 0.0), (1.0 if not pred_claims else 0.0)
    if not pred_claims:
        return 0.0, 0.0
    quote_scores: list[float] = []
    claim_scores: list[float] = []
    for gc in gold_claims:
        gq = gc.get("speaker_quote", "")
        ga = gc.get("atomic_claim", "")
        best_q = max(token_f1(pc.get("speaker_quote", ""), gq) for pc in pred_claims)
        best_a = max(token_f1(pc.get("atomic_claim", ""), ga) for pc in pred_claims)
        quote_scores.append(best_q)
        claim_scores.append(best_a)
    return sum(quote_scores) / len(quote_scores), sum(claim_scores) / len(claim_scores)


def score_triage_row(pred_text: str, example: dict[str, Any]) -> dict[str, Any]:
    """Score a single Mode 1 (live_triage) prediction against its gold example."""
    gold = example["gold"]
    gold_action = gold["action"]
    target_text = example["target_turn"]["text"]
    gold_claims = gold.get("claims", [])

    parsed, parse_err = parse_json_output(pred_text)
    if parsed is None:
        return {
            "id": example.get("id", ""),
            "mode": "live_triage",
            "json_valid": False,
            "errors": [parse_err or "invalid json"],
            "gold_action": gold_action,
            "pred_action": None,
            "action_exact": False,
            "is_false_alarm": False,
            "is_missed_claim": False,
            "transcript_quote_exact": False,
            "claim_token_f1": 0.0,
            "strict_pass": False,
            "reward": 0.0,
        }

    schema_errors = validate_triage_payload(parsed)
    json_valid = len(schema_errors) == 0
    pred_action = parsed.get("action")
    action_exact = pred_action == gold_action
    is_false_alarm = gold_action == "SKIP" and pred_action == "CHECK"
    is_missed_claim = gold_action == "CHECK" and pred_action == "SKIP"

    pred_claims = parsed.get("claims") if isinstance(parsed.get("claims"), list) else []

    if gold_action == "SKIP":
        transcript_quote_exact = pred_action == "SKIP" and json_valid
        claim_f1 = 1.0 if pred_action == "SKIP" else 0.0
        skip_reason_exact = parsed.get("skip_reason") == gold.get("skip_reason")
        strict_pass = json_valid and action_exact
        if not json_valid:
            reward = 0.0
        else:
            reward = (
                0.20
                + (0.65 if action_exact else 0.0)
                + (0.15 if (action_exact and skip_reason_exact) else 0.0)
            )
    else:
        all_quotes_in_turn = bool(pred_claims) and all(
            is_byte_exact_substring(
                c.get("speaker_quote", ""),
                target_text,
                min_len=min(MIN_QUOTE_CHARS, max(4, len(target_text.strip()))),
            )
            for c in pred_claims
            if isinstance(c, dict)
        )
        quote_overlap, claim_f1 = _best_claim_match(
            [c for c in pred_claims if isinstance(c, dict)], gold_claims
        )
        transcript_quote_exact = all_quotes_in_turn and quote_overlap >= 0.4
        strict_pass = json_valid and action_exact and transcript_quote_exact and claim_f1 >= 0.4
        if not json_valid:
            reward = 0.0
        else:
            reward = (
                0.15
                + (0.40 if action_exact else 0.0)
                + (0.25 if transcript_quote_exact else 0.0)
                + 0.20 * claim_f1
            )

    return {
        "id": example.get("id", ""),
        "mode": "live_triage",
        "json_valid": json_valid,
        "errors": schema_errors,
        "gold_action": gold_action,
        "pred_action": pred_action,
        "action_exact": action_exact,
        "is_false_alarm": is_false_alarm,
        "is_missed_claim": is_missed_claim,
        "transcript_quote_exact": transcript_quote_exact,
        "claim_token_f1": round(claim_f1, 6),
        "strict_pass": strict_pass,
        "reward": round(max(0.0, min(1.0, reward)), 6),
    }


def _signed_source_set(obj: dict[str, Any]) -> set[tuple[str, str]]:
    sup = {(sid, "SUP") for sid in (obj.get("supporting_source_ids") or []) if isinstance(sid, str)}
    ref = {(sid, "REF") for sid in (obj.get("refuting_source_ids") or []) if isinstance(sid, str)}
    return sup | ref


def score_verify_row(pred_text: str, example: dict[str, Any]) -> dict[str, Any]:
    """Score a single Mode 2 (live_verify) prediction against its gold example."""
    gold = example["gold"]
    sources = example["sources"]
    source_map = {s["source_id"]: s.get("content", "") for s in sources}
    valid_source_ids = set(source_map.keys())

    parsed, parse_err = parse_json_output(pred_text)
    if parsed is None:
        return {
            "id": example.get("id", ""),
            "mode": "live_verify",
            "json_valid": False,
            "errors": [parse_err or "invalid json"],
            "gold_verdict": gold["verdict"],
            "pred_verdict": None,
            "verdict_exact": False,
            "temporal_exact": False,
            "all_quotes_byte_exact": False,
            "hallucinated_quote_count": 0,
            "total_quote_count": 0,
            "source_attribution_f1": 0.0,
            "strict_pass": False,
            "strict_pass_with_temporal": False,
            "reward": 0.0,
        }

    schema_errors = validate_verify_payload(parsed, valid_source_ids)
    json_valid = len(schema_errors) == 0

    pred_verdict = parsed.get("verdict")
    verdict_exact = pred_verdict == gold["verdict"]
    temporal_exact = parsed.get("temporal_status") == gold["temporal_status"]

    evidence = parsed.get("evidence") if isinstance(parsed.get("evidence"), list) else []
    total_quotes = len(evidence)
    exact_quotes = 0
    hallucinated_quotes = 0
    for ev in evidence:
        if not isinstance(ev, dict):
            hallucinated_quotes += 1
            continue
        sid = ev.get("source_id")
        quote = ev.get("quote", "")
        if sid in source_map and is_byte_exact_substring(quote, source_map[sid]):
            exact_quotes += 1
        else:
            hallucinated_quotes += 1

    if total_quotes == 0:
        # UNVERIFIABLE may legitimately emit 0 quotes (or CONTEXT quotes),
        # while SUPPORTED/REFUTED/CONFLICTING require grounded quotes (checked by schema).
        all_quotes_byte_exact = pred_verdict == "UNVERIFIABLE"
        quote_exact_score = 1.0 if all_quotes_byte_exact else 0.0
    else:
        all_quotes_byte_exact = hallucinated_quotes == 0
        quote_exact_score = exact_quotes / total_quotes

    pred_signed = _signed_source_set(parsed)
    gold_signed = _signed_source_set(gold)
    source_attr_f1 = set_f1(pred_signed, gold_signed)

    strict_pass = (
        json_valid
        and verdict_exact
        and all_quotes_byte_exact
        and source_attr_f1 >= 0.666
    )
    strict_pass_with_temporal = strict_pass and temporal_exact

    if not json_valid:
        reward = 0.0
    else:
        raw_reward = (
            0.15
            + (0.35 if verdict_exact else 0.0)
            + 0.25 * quote_exact_score
            + 0.15 * source_attr_f1
            + (0.10 if temporal_exact else 0.0)
        )
        if hallucinated_quotes > 0:
            raw_reward -= 0.25
        reward = max(0.0, min(1.0, raw_reward))

    return {
        "id": example.get("id", ""),
        "mode": "live_verify",
        "json_valid": json_valid,
        "errors": schema_errors,
        "gold_verdict": gold["verdict"],
        "pred_verdict": pred_verdict,
        "verdict_exact": verdict_exact,
        "temporal_exact": temporal_exact,
        "all_quotes_byte_exact": all_quotes_byte_exact,
        "hallucinated_quote_count": hallucinated_quotes,
        "total_quote_count": total_quotes,
        "source_attribution_f1": round(source_attr_f1, 6),
        "strict_pass": strict_pass,
        "strict_pass_with_temporal": strict_pass_with_temporal,
        "reward": round(reward, 6),
    }


def score_row(pred_text: str, example: dict[str, Any]) -> dict[str, Any]:
    """Dispatch scoring by example mode."""
    mode = example.get("mode") or example.get("gold", {}).get("mode")
    if mode == "live_triage":
        return score_triage_row(pred_text, example)
    if mode == "live_verify":
        return score_verify_row(pred_text, example)
    raise ValueError(f"Unsupported example mode: {mode!r}")


def _binary_f1(tp: int, fp: int, fn: int) -> float:
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom > 0 else 0.0


def aggregate_scores(row_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-row scores into benchmark metrics for Modes 1 & 2."""
    triage_rows = [r for r in row_results if r["mode"] == "live_triage"]
    verify_rows = [r for r in row_results if r["mode"] == "live_verify"]

    triage_summary: dict[str, Any] = {"n": len(triage_rows)}
    if triage_rows:
        n_t = len(triage_rows)
        tp = sum(
            1
            for r in triage_rows
            if r["gold_action"] == "CHECK" and r["pred_action"] == "CHECK"
        )
        fp = sum(1 for r in triage_rows if r["is_false_alarm"])
        fn = sum(1 for r in triage_rows if r["is_missed_claim"])
        skip_gold = sum(1 for r in triage_rows if r["gold_action"] == "SKIP")
        triage_summary.update(
            {
                "json_valid_rate": round(sum(r["json_valid"] for r in triage_rows) / n_t, 6),
                "action_accuracy": round(sum(r["action_exact"] for r in triage_rows) / n_t, 6),
                "triage_f1": round(_binary_f1(tp, fp, fn), 6),
                "false_alarm_rate": round((fp / skip_gold) if skip_gold else 0.0, 6),
                "transcript_quote_exact_rate": round(
                    sum(r["transcript_quote_exact"] for r in triage_rows) / n_t, 6
                ),
                "claim_token_f1": round(sum(r["claim_token_f1"] for r in triage_rows) / n_t, 6),
                "strict_pass_rate": round(sum(r["strict_pass"] for r in triage_rows) / n_t, 6),
                "mean_reward": round(sum(r["reward"] for r in triage_rows) / n_t, 6),
            }
        )

    verify_summary: dict[str, Any] = {"n": len(verify_rows)}
    if verify_rows:
        n_v = len(verify_rows)
        per_class_f1: dict[str, float] = {}
        present_classes: list[str] = []
        for cls in VERDICTS:
            tp = sum(
                1
                for r in verify_rows
                if r["gold_verdict"] == cls and r["pred_verdict"] == cls
            )
            fp = sum(
                1
                for r in verify_rows
                if r["gold_verdict"] != cls and r["pred_verdict"] == cls
            )
            fn = sum(
                1
                for r in verify_rows
                if r["gold_verdict"] == cls and r["pred_verdict"] != cls
            )
            f1 = _binary_f1(tp, fp, fn)
            per_class_f1[cls] = round(f1, 6)
            if any(r["gold_verdict"] == cls for r in verify_rows):
                present_classes.append(cls)

        macro_f1 = (
            sum(per_class_f1[c] for c in present_classes) / len(present_classes)
            if present_classes
            else 0.0
        )
        total_quotes = sum(r["total_quote_count"] for r in verify_rows)
        total_hallucinated = sum(r["hallucinated_quote_count"] for r in verify_rows)

        verify_summary.update(
            {
                "json_valid_rate": round(sum(r["json_valid"] for r in verify_rows) / n_v, 6),
                "verdict_accuracy": round(sum(r["verdict_exact"] for r in verify_rows) / n_v, 6),
                "verdict_macro_f1": round(macro_f1, 6),
                "per_class_f1": per_class_f1,
                "abstention_f1": per_class_f1["UNVERIFIABLE"],
                "byte_exact_citation_rate": round(
                    sum(r["all_quotes_byte_exact"] for r in verify_rows) / n_v, 6
                ),
                "hallucinated_quote_rate": round(
                    (total_hallucinated / total_quotes) if total_quotes else 0.0, 6
                ),
                "source_attribution_f1": round(
                    sum(r["source_attribution_f1"] for r in verify_rows) / n_v, 6
                ),
                "temporal_accuracy": round(
                    sum(r["temporal_exact"] for r in verify_rows) / n_v, 6
                ),
                "strict_pass_rate": round(sum(r["strict_pass"] for r in verify_rows) / n_v, 6),
                "strict_pass_with_temporal_rate": round(
                    sum(r["strict_pass_with_temporal"] for r in verify_rows) / n_v, 6
                ),
                "mean_reward": round(sum(r["reward"] for r in verify_rows) / n_v, 6),
            }
        )

    n_all = len(row_results)
    return {
        "n_total": n_all,
        "overall_strict_pass_rate": round(
            (sum(r["strict_pass"] for r in row_results) / n_all) if n_all else 0.0, 6
        ),
        "mean_reward": round(
            (sum(r["reward"] for r in row_results) / n_all) if n_all else 0.0, 6
        ),
        "live_triage": triage_summary,
        "live_verify": verify_summary,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Score LiveClaim predictions deterministically.")
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL with {id, prediction}")
    parser.add_argument("--gold", type=Path, required=True, help="JSONL with gold LiveClaim rows")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report")
    args = parser.parse_args()

    gold_rows = _load_jsonl(args.gold)
    pred_rows = _load_jsonl(args.predictions)
    preds_by_id = {str(r["id"]): r.get("prediction", "") for r in pred_rows}

    scored = [score_row(preds_by_id.get(str(ex["id"]), ""), ex) for ex in gold_rows]
    summary = aggregate_scores(scored)
    payload = {"summary": summary, "rows": scored}

    text = json.dumps(summary, indent=2)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
