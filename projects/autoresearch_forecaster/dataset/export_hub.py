"""Contamination checker and HuggingFace Hub dataset/model exporter with required Halo cards."""

import hashlib
import json
from pathlib import Path
from typing import Any


def check_split_contamination(
    train_jsonl: Path,
    eval_jsonls: list[Path],
) -> dict[str, Any]:
    """Verify exact and candidate/game-level zero overlap between train and evaluation splits."""
    train_rows = [json.loads(l) for l in train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_hashes: set[str] = set()
    train_games: set[str] = set()
    train_cands: set[str] = set()

    for r in train_rows:
        msgs = r.get("messages") or r.get("prompt") or []
        user_txt = next((m["content"] for m in msgs if m.get("role") == "user"), "")
        if user_txt:
            train_hashes.add(hashlib.sha256(user_txt.strip().encode("utf-8")).hexdigest())
        if r.get("game") and r["game"] != "general":
            train_games.add(r["game"])
        gt = r.get("ground_truth") or {}
        for k in ("candidate_id", "candidate_a", "candidate_b"):
            if gt.get(k):
                train_cands.add(gt[k])
        # Also parse candidate IDs embedded in SFT source_id (`game::single::cid` or `game::pair::a__vs__b::i`).
        sid = str(r.get("source_id") or "")
        parts = sid.split("::")
        if len(parts) >= 3:
            if parts[1] == "single":
                train_cands.add(parts[2])
            elif parts[1] == "pair" and "__vs__" in parts[2]:
                ca, cb = parts[2].split("__vs__", 1)
                train_cands.add(ca)
                train_cands.add(cb)

    report: dict[str, Any] = {
        "train_rows": len(train_rows),
        "train_games": sorted(train_games),
        "train_unique_candidates": len(train_cands),
        "eval_checks": {},
        "clean": True,
    }

    for ep in eval_jsonls:
        erows = [json.loads(l) for l in ep.read_text(encoding="utf-8").splitlines() if l.strip()]
        exact_dups = 0
        cand_overlap = 0
        game_overlap_set: set[str] = set()
        for r in erows:
            msgs = r.get("prompt") or r.get("messages") or []
            user_txt = next((m["content"] for m in msgs if m.get("role") == "user"), "")
            h = hashlib.sha256(user_txt.strip().encode("utf-8")).hexdigest()
            if h in train_hashes:
                exact_dups += 1
            if r.get("game") in train_games:
                game_overlap_set.add(r["game"])
            gt = r.get("ground_truth") or {}
            if any(gt.get(k) in train_cands for k in ("candidate_id", "candidate_a", "candidate_b")):
                cand_overlap += 1

        is_fresh = ("fresh" in ep.name.lower()) or ("polytopia" in ep.name.lower())
        split_ok = (exact_dups == 0) and (cand_overlap == 0 or is_fresh) and (not is_fresh or len(game_overlap_set) == 0)
        if not split_ok:
            report["clean"] = False
        report["eval_checks"][ep.name] = {
            "rows": len(erows),
            "exact_prompt_duplicates": exact_dups,
            "candidate_id_overlap": cand_overlap,
            "shared_games_with_train": sorted(game_overlap_set),
            "pass": split_ok,
        }
    return report


def render_dataset_card(repo_id: str, stats: dict[str, Any], writeup_url: str) -> str:
    """Generate a complete HuggingFace Dataset Card stating it is for the White Circle Halo Competition."""
    return f"""---
license: apache-2.0
task_categories:
  - text-generation
tags:
  - halo-competition
  - post-training
  - reinforcement-learning
  - autoresearch
  - nemotron
---

# {repo_id}

Dataset created for the **White Circle Halo Competition** (`ft-nemotron` track).

## Summary

Physical GPU-executed reinforcement learning experiment forecasting and integrity auditing dataset inspired by *Game Autoresearch Bench* (Task 6, Forecasting). Every ground-truth label comes from executing real PyTorch RL training runs (2 seeds per candidate, evaluated across both seats against 4 deterministic anchor opponents per game) across 6 distinct vectorized game environments:

- **Training games (4):** `hex7` (7x7 Hex), `othello6` (6x6 Othello), `generals8` (8x8 fog-of-war Mini-Generals), and `pokebattle3v3` (non-spatial 3v3 tactical creature battler with hidden reserve bench).
- **Strictly held-out fresh evaluation games (2):** `breakthrough7` (7x7 Breakthrough) and `hex9` (9x9 Hex).

## Provenance & Splits

- Candidate code diffs generated via **Nebius Token Factory** (`openai/gpt-oss-120b`, `zai-org/GLM-5.4`, `Qwen/Qwen3-30B-A3B-Instruct-2507`, `deepseek-ai/DeepSeek-V4-Pro-0813`) alongside 23 curated structural RL ablations and integrity checks.
- Physical simulations executed on **Modal** (`T4` GPUs).
- Offline GRPO trajectories audited using **White Circle** policies (`create-whitecircle-policies` / `score-offline-grpo`).
- Stats: `{json.dumps(stats)}`

## Writeup & Code

- Writeup: {writeup_url or "TBD"}
- Code: `https://github.com/hsilvosa/halo` (branch `work`)
"""


def render_model_card(repo_id: str, base_model: str, dataset_repo: str, writeup_url: str) -> str:
    """Generate a complete HuggingFace Model Card stating it is for the White Circle Halo Competition."""
    return f"""---
license: apache-2.0
base_model: {base_model}
tags:
  - halo-competition
  - halo
  - post-training
  - grpo
  - white-circle
  - nemotron
---

# {repo_id}

Post-trained model created for the **White Circle Halo Competition** (`ft-nemotron` track) using **Halo 1.3.0**.

## Model Details

- **Base model:** `{base_model}`
- **Framework:** White Circle Halo `1.3.0` (`scripts/training/sft.py` LoRA SFT + `scripts/training/grpo/offline.py` Offline GRPO with `kl_beta=0.03` + `scripts/before_training/score_offline_grpo.py` White Circle policy audit).
- **Dataset:** `{dataset_repo}`
- **Task:** Autonomous RL Experiment Forecasting (calibrated Brier/pairwise win prediction) and Code Integrity Auditing (fog-of-war leakage, simulator tampering, illegal action masking, parameter cap breaches, and reward hacking).

## Writeup & Reproduction

- Writeup & Interactive Demo: {writeup_url or "TBD"}
- Code & Training Recipes: `https://github.com/hsilvosa/halo` (branch `work`)
"""


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run zero-contamination audit on train vs eval JSONL splits.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--eval", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    rep = check_split_contamination(args.train, args.eval)
    print(json.dumps(rep, indent=2))
    if not rep["clean"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
