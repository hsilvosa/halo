"""Sanitize Firecrawl/HTML whitespace in LiveClaim v1 and rebuild SFT datasets.

Cleans non-breaking spaces (\xa0), zero-width spaces (\u200b), and jagged HTML
indentation/newlines consistently across sources, transcripts, and gold quotes,
re-verifies 100% deterministic strict_pass on all splits, rebuilds SFT JSONLs
with the updated TRIAGE_SYSTEM_PROMPT, and creates a balanced train SFT file
oversampling CONFLICTING and OUTDATED_CLAIM train examples (3x).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from projects.liveclaim.core.schema import build_triage_messages, build_verify_messages
from projects.liveclaim.core.verifier import score_row

DATA_DIR = Path("projects/liveclaim/data/v1")
STATS_PATH = Path("projects/liveclaim/artifacts/v1_dataset_stats.json")


def clean_ws(text: str) -> str:
    """Normalize HTML/Firecrawl whitespace artifacts deterministically."""
    if not isinstance(text, str):
        return ""
    s = text.replace("\xa0", " ").replace("\u200b", "")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n[ \t]+", "\n", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _to_sft_record(row: dict[str, Any]) -> dict[str, Any]:
    if row["mode"] == "live_triage":
        msgs = build_triage_messages(
            row["event_date"],
            row["event_title"],
            row["context_turns"],
            row["target_turn"],
        )
    elif row["mode"] == "live_verify":
        msgs = build_verify_messages(
            row["event_date"],
            row["event_title"],
            row["transcript_excerpt"],
            row["atomic_claim"],
            row["sources"],
        )
    else:
        raise ValueError(f"Unsupported mode: {row.get('mode')!r}")
    msgs.append({"role": "assistant", "content": json.dumps(row["gold"], ensure_ascii=False)})
    return {"id": row["id"], "mode": row["mode"], "messages": msgs}


def sanitize_eval_row(row: dict[str, Any]) -> dict[str, Any]:
    """Sanitize whitespace in sources/transcripts and cited quotes, then verify gold."""
    mode = row["mode"]
    if mode == "live_verify":
        for src in row.get("sources", []):
            src["content"] = clean_ws(src.get("content", ""))
        for ev in row.get("gold", {}).get("evidence", []):
            ev["quote"] = clean_ws(ev.get("quote", ""))
        sc = score_row(json.dumps(row["gold"], ensure_ascii=False), row)
        assert sc["strict_pass"] is True, f"Verify strict_pass failed for {row['id']}: {sc}"
        assert sc["strict_pass_with_temporal"] is True, (
            f"Verify strict_pass_with_temporal failed for {row['id']}: {sc}"
        )
    elif mode == "live_triage":
        if isinstance(row.get("target_turn"), dict):
            row["target_turn"]["text"] = clean_ws(row["target_turn"].get("text", ""))
        for turn in row.get("context_turns", []):
            if isinstance(turn, dict):
                turn["text"] = clean_ws(turn.get("text", ""))
        for claim in row.get("gold", {}).get("claims", []):
            if isinstance(claim, dict):
                claim["speaker_quote"] = clean_ws(claim.get("speaker_quote", ""))
        sc = score_row(json.dumps(row["gold"], ensure_ascii=False), row)
        assert sc["strict_pass"] is True, f"Triage strict_pass failed for {row['id']}: {sc}"
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")
    return row


def main() -> None:
    sanitized: dict[str, list[dict[str, Any]]] = {}
    for split in ("train", "val", "test"):
        path = DATA_DIR / f"{split}_eval.jsonl"
        rows = [sanitize_eval_row(r) for r in _load_jsonl(path)]
        _write_jsonl(path, rows)
        sanitized[split] = rows
        print(f"[{split}] sanitized & verified {len(rows)} eval rows", flush=True)

    train_sft = [_to_sft_record(r) for r in sanitized["train"]]
    val_sft = [_to_sft_record(r) for r in sanitized["val"]]
    _write_jsonl(DATA_DIR / "train_sft.jsonl", train_sft)
    _write_jsonl(DATA_DIR / "val_sft.jsonl", val_sft)

    # Balanced train SFT strictly from train split (3x total for CONFLICTING or OUTDATED_CLAIM)
    balanced_rows: list[dict[str, Any]] = []
    oversampled_count = 0
    for r, sft_rec in zip(sanitized["train"], train_sft):
        balanced_rows.append(sft_rec)
        if r["mode"] == "live_verify":
            gold = r["gold"]
            if gold.get("verdict") == "CONFLICTING" or gold.get("temporal_status") == "OUTDATED_CLAIM":
                balanced_rows.append(sft_rec)
                balanced_rows.append(sft_rec)
                oversampled_count += 1

    rng = random.Random(42)
    rng.shuffle(balanced_rows)
    _write_jsonl(DATA_DIR / "train_sft_balanced.jsonl", balanced_rows)

    print(
        f"[sft] train_sft={len(train_sft)}, val_sft={len(val_sft)}, "
        f"train_sft_balanced={len(balanced_rows)} (3x oversampled {oversampled_count} unique train rows)",
        flush=True,
    )

    stats: dict[str, Any] = {}
    if STATS_PATH.exists():
        stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    stats["sanitized_ws"] = True
    stats["train_sft_balanced_rows"] = len(balanced_rows)
    stats["train_sft_oversampled_unique_rows"] = oversampled_count
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
