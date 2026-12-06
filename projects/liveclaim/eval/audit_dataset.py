"""Anti-leakage, verifier self-consistency, and length auditor for LiveClaim datasets.

Pure Python standard library only. Exits non-zero if any leakage or verification check fails.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from projects.liveclaim.core.schema import build_triage_messages, build_verify_messages
from projects.liveclaim.core.verifier import score_row

_WORD_RE = re.compile(r"[a-z0-9]+")


def _normalize_url(url: str) -> str:
    u = url.strip().split("#", 1)[0]
    if u.endswith("/") and u.count("/") > 3:
        u = u.rstrip("/")
    return u.lower()


def _ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = _WORD_RE.findall(text.lower())
    if len(toks) < n:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def _row_claim_texts(row: dict[str, Any]) -> list[str]:
    if row["mode"] == "live_triage":
        texts = [row["target_turn"]["text"]]
        for c in row["gold"].get("claims", []):
            if c.get("atomic_claim"):
                texts.append(c["atomic_claim"])
        return texts
    return [row.get("atomic_claim", ""), row.get("transcript_excerpt", "")]


def _prompt_char_length(row: dict[str, Any]) -> int:
    if row["mode"] == "live_triage":
        msgs = build_triage_messages(
            row["event_date"], row["event_title"], row["context_turns"], row["target_turn"]
        )
    else:
        msgs = build_verify_messages(
            row["event_date"],
            row["event_title"],
            row["transcript_excerpt"],
            row["atomic_claim"],
            row["sources"],
        )
    return sum(len(m["content"]) for m in msgs) + len(json.dumps(row["gold"], ensure_ascii=False))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def audit_dataset(data_dir: Path, max_jaccard: float = 0.50) -> tuple[bool, dict[str, Any]]:
    splits: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "val", "test"):
        p = data_dir / f"{split}_eval.jsonl"
        splits[split] = _load_jsonl(p) if p.exists() else []

    train_events = {r["event_id"] for r in splits["train"]}
    val_events = {r["event_id"] for r in splits["val"]}
    test_events = {r["event_id"] for r in splits["test"]}

    event_overlap_train_test = sorted(train_events & test_events)
    event_overlap_val_test = sorted(val_events & test_events)

    def _urls(rows: list[dict[str, Any]]) -> set[str]:
        out: set[str] = set()
        for r in rows:
            for s in r.get("sources", []):
                if s.get("url"):
                    out.add(_normalize_url(s["url"]))
        return out

    train_urls = _urls(splits["train"])
    val_urls = _urls(splits["val"])
    test_urls = _urls(splits["test"])
    url_overlap_train_test = sorted(train_urls & test_urls)
    url_overlap_val_test = sorted(val_urls & test_urls)

    # Near-duplicate 8-gram Jaccard check between train and test
    train_grams = [
        (r["id"], _ngrams(txt, 8))
        for r in splits["train"]
        for txt in _row_claim_texts(r)
        if txt.strip()
    ]
    max_observed_jaccard = 0.0
    near_dups: list[dict[str, Any]] = []
    for r in splits["test"]:
        for txt in _row_claim_texts(r):
            if not txt.strip():
                continue
            tg = _ngrams(txt, 8)
            for tr_id, trg in train_grams:
                sim = _jaccard(tg, trg)
                if sim > max_observed_jaccard:
                    max_observed_jaccard = sim
                if sim >= max_jaccard:
                    near_dups.append({"test_id": r["id"], "train_id": tr_id, "jaccard": round(sim, 4)})

    # 100% Verifier self-consistency check across all splits
    verifier_failures: list[dict[str, Any]] = []
    length_stats: dict[str, dict[str, int]] = {}
    balance_stats: dict[str, dict[str, Any]] = {}

    for split, rows in splits.items():
        tok_ests: list[int] = []
        triage_counts: Counter[str] = Counter()
        verdict_counts: Counter[str] = Counter()
        temporal_counts: Counter[str] = Counter()

        for r in rows:
            sc = score_row(json.dumps(r["gold"], ensure_ascii=False), r)
            strict_ok = sc.get("strict_pass_with_temporal", sc["strict_pass"])
            if not strict_ok or sc["reward"] < 0.99:
                verifier_failures.append(
                    {"split": split, "id": r["id"], "errors": sc.get("errors"), "reward": sc["reward"]}
                )
            tok_ests.append(int(_prompt_char_length(r) / 3.8))
            if r["mode"] == "live_triage":
                triage_counts[r["gold"]["action"]] += 1
            else:
                verdict_counts[r["gold"]["verdict"]] += 1
                temporal_counts[r["gold"]["temporal_status"]] += 1

        tok_ests.sort()
        if tok_ests:
            length_stats[split] = {
                "p50_tokens_est": tok_ests[len(tok_ests) // 2],
                "p95_tokens_est": tok_ests[min(len(tok_ests) - 1, int(len(tok_ests) * 0.95))],
                "max_tokens_est": tok_ests[-1],
            }
        else:
            length_stats[split] = {"p50_tokens_est": 0, "p95_tokens_est": 0, "max_tokens_est": 0}

        balance_stats[split] = {
            "total_rows": len(rows),
            "live_triage": dict(triage_counts),
            "live_verify": dict(verdict_counts),
            "temporal_status": dict(temporal_counts),
        }

    ok = (
        len(splits["train"]) > 0
        and len(splits["test"]) > 0
        and not event_overlap_train_test
        and not event_overlap_val_test
        and not url_overlap_train_test
        and not url_overlap_val_test
        and not near_dups
        and not verifier_failures
    )
    report = {
        "audit_passed": ok,
        "event_overlap_train_test": event_overlap_train_test,
        "event_overlap_val_test": event_overlap_val_test,
        "url_overlap_train_test": url_overlap_train_test,
        "url_overlap_val_test": url_overlap_val_test,
        "max_observed_8gram_jaccard": round(max_observed_jaccard, 6),
        "near_duplicates_over_threshold": near_dups[:10],
        "verifier_failure_count": len(verifier_failures),
        "verifier_failures_sample": verifier_failures[:10],
        "length_estimates": length_stats,
        "class_balance": balance_stats,
    }
    return ok, report


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit LiveClaim dataset splits for leakage and verifier consistency.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--max-jaccard", type=float, default=0.50)
    args = parser.parse_args()

    ok, report = audit_dataset(args.data_dir, max_jaccard=args.max_jaccard)
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
