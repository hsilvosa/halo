"""Deterministic anti-leakage and chronological split audit for RewindCast v1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    toks = text.lower().split()
    if len(toks) < n:
        return {tuple(toks)}
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def main() -> None:
    base = Path("projects/rewindcast/data/v1")
    splits = {name: _load(base / f"{name}.jsonl") for name in ("train", "val", "test")}

    report: dict[str, Any] = {"splits": {k: len(v) for k, v in splits.items()}, "checks": {}}

    # 1. Exact ID / event_id / slug / question overlap
    for field in ("id", "market_id", "event_id", "slug", "question"):
        tv = set(r[field] for r in splits["train"]) & set(r[field] for r in splits["val"])
        tt = set(r[field] for r in splits["train"]) & set(r[field] for r in splits["test"])
        vt = set(r[field] for r in splits["val"]) & set(r[field] for r in splits["test"])
        report["checks"][f"overlap_{field}"] = {"train_val": len(tv), "train_test": len(tt), "val_test": len(vt)}

    # 2. Strict causal temporal check: every row has as_of_date < closed_date
    bad_causal = sum(
        1 for rows in splits.values() for r in rows if str(r["as_of_date"]) >= str(r["closed_date"])
    )
    report["checks"]["as_of_strictly_before_closed_failures"] = bad_causal

    # 3. Chronological split ordering on closed_date
    train_max_close = max(r["closed_date"] for r in splits["train"])
    val_min_close = min(r["closed_date"] for r in splits["val"])
    val_max_close = max(r["closed_date"] for r in splits["val"])
    test_min_close = min(r["closed_date"] for r in splits["test"])
    report["checks"]["chronological_closed_dates"] = {
        "train_max": train_max_close,
        "val_min": val_min_close,
        "val_max": val_max_close,
        "test_min": test_min_close,
        "ordered": bool(train_max_close <= val_min_close and val_max_close <= test_min_close),
    }

    # 4. Cross-split 5-gram question Jaccard max
    train_ng = [_ngrams(r["question"], 5) for r in splits["train"]]
    max_jac = 0.0
    for r in splits["test"]:
        tg = _ngrams(r["question"], 5)
        for g in train_ng:
            u = len(tg | g)
            if u:
                jac = len(tg & g) / u
                if jac > max_jac:
                    max_jac = jac
    report["checks"]["max_train_test_5gram_jaccard"] = round(max_jac, 4)

    # 5. Zero Polymarket/prediction-market URLs in sources
    blocked = ("polymarket.com", "kalshi.com", "metaculus.com", "predictit.org", "manifold.markets")
    leaked_urls = sum(
        1
        for rows in splits.values()
        for r in rows
        for s in r.get("sources", [])
        if any(b in str(s.get("url", "")).lower() for b in blocked)
    )
    report["checks"]["blocked_market_urls_in_sources"] = leaked_urls

    out = Path("projects/rewindcast/artifacts/v1_leakage_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
