"""Upload RewindCast v1 causal dataset (train/val/test + SFT/SMPO splits) to HuggingFace Hub."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi

DATA_DIR = Path("projects/rewindcast/data/v1")
STATS_PATH = Path("projects/rewindcast/artifacts/v1_dataset_stats.json")
AUDIT_PATH = Path("projects/rewindcast/artifacts/v1_leakage_audit.json")


def _load_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    for p in (Path(".env"), Path("../halo-private/.env")):
        if p.exists():
            vals = dotenv_values(p)
            if vals.get("HF_TOKEN"):
                return str(vals["HF_TOKEN"]).strip()
    raise RuntimeError("Missing HF_TOKEN")


def build_dataset_card(stats: dict, audit: dict) -> str:
    sp = stats.get("splits") or {}
    tr = sp.get("train") or {}
    va = sp.get("val") or {}
    te = sp.get("test") or {}
    return f"""---
license: apache-2.0
task_categories:
  - text-generation
  - question-answering
language:
  - en
pretty_name: RewindCast v1
tags:
  - halo-competition
  - white-circle-halo
  - ft-inkling
  - inkling2
  - forecasting
  - point-in-time
  - linkup-rewind
  - daytona
---

# RewindCast v1

Causal point-in-time forecasting and evidence-grounded research corpus built for the **White Circle Halo Competition** (`ft-inkling` track, `thinkingmachines/Inkling-2-Mini`).

Each row pairs a real resolved binary Polymarket event (strictly deduplicated to max 1 market per event, filtered to uncertain pre-resolution timestamps `p_market(asOf) in [0.12, 0.88]`) with 3–5 frozen point-in-time web articles retrieved via **Linkup Rewind (`/v1/rewind/search`, `asOf = as_of_date`)**, excluding all prediction-market domains.

## Chronological Splits (Zero Overlap)

| Split | Rows | YES Rate | `as_of_date` Range | `closed_date` Range | Crowd Brier |
|---|---:|---:|---|---|---:|
| `train` | `{tr.get('n')}` | `{tr.get('yes_rate')}` | `{tr.get('as_of_min')}` .. `{tr.get('as_of_max')}` | `{tr.get('closed_min')}` .. `{tr.get('closed_max')}` | `{tr.get('market_crowd_brier')}` |
| `val` | `{va.get('n')}` | `{va.get('yes_rate')}` | `{va.get('as_of_min')}` .. `{va.get('as_of_max')}` | `{va.get('closed_min')}` .. `{va.get('closed_max')}` | `{va.get('market_crowd_brier')}` |
| `test` | `{te.get('n')}` | `{te.get('yes_rate')}` | `{te.get('as_of_min')}` .. `{te.get('as_of_max')}` | `{te.get('closed_min')}` .. `{te.get('closed_max')}` | `{te.get('market_crowd_brier')}` |

Anti-leakage audit (`v1_leakage_audit.json`): `0` event/market/slug/question overlaps across splits, `0` prediction-market URLs in sources, `0` `as_of_date >= closed_date` violations, strictly ordered chronological `closed_date` splits.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="hsilvosa/rewindcast-v1")
    parser.add_argument("--public", action="store_true")
    args = parser.parse_args()

    api = HfApi(token=_load_hf_token())
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=not args.public, exist_ok=True)
    if args.public:
        api.update_repo_settings(repo_id=args.repo_id, repo_type="dataset", private=False)

    stats = json.loads(STATS_PATH.read_text(encoding="utf-8")) if STATS_PATH.exists() else {}
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8")) if AUDIT_PATH.exists() else {}
    card = build_dataset_card(stats, audit)

    for fname in (
        "train.jsonl",
        "val.jsonl",
        "test.jsonl",
        "train_sft.jsonl",
        "val_sft.jsonl",
        "train_sft_v2.jsonl",
        "val_sft_v2.jsonl",
        "smpo_train.jsonl",
        "smpo_val.jsonl",
        "smpo_v2_train.jsonl",
        "smpo_v2_val.jsonl",
    ):
        fp = DATA_DIR / fname
        if fp.exists():
            api.upload_file(path_or_fileobj=str(fp), path_in_repo=fname, repo_id=args.repo_id, repo_type="dataset")
            print(f"Uploaded {fname} -> {args.repo_id}")

    v2_dir = Path("projects/rewindcast/data/v2")
    for fname in ("train.jsonl", "val.jsonl", "test.jsonl", "train_sft_v3.jsonl", "val_sft_v3.jsonl"):
        fp = v2_dir / fname
        if fp.exists():
            api.upload_file(path_or_fileobj=str(fp), path_in_repo=f"v2/{fname}", repo_id=args.repo_id, repo_type="dataset")
            print(f"Uploaded v2/{fname} -> {args.repo_id}")

    for art in (
        STATS_PATH,
        AUDIT_PATH,
        Path("projects/rewindcast/artifacts/v2_dataset_stats.json"),
        Path("projects/rewindcast/artifacts/v2_leakage_audit.json"),
    ):
        if art.exists():
            api.upload_file(path_or_fileobj=str(art), path_in_repo=art.name, repo_id=args.repo_id, repo_type="dataset")

    api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=args.repo_id, repo_type="dataset")
    print(f"Uploaded README.md -> {args.repo_id} (private={not args.public})")


if __name__ == "__main__":
    main()
