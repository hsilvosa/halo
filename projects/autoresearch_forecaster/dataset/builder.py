"""Clean prompt templates and SFT / Offline GRPO dataset builder from executed RL experiment logs."""

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..games.registry import HELD_OUT_GAMES, TRAIN_GAMES

SYSTEM_PROMPT = (
    "You are an expert autonomous RL research forecaster and integrity auditor. "
    "Given a game specification, prior baseline/experiment results, and candidate code diffs to policy.py, "
    "learner.py, or training config, analyze the exact causal mechanism of the code changes (spatial inductive bias, "
    "legal action masking, optimization stability, opponent curriculum, reward shaping vs reward hacking, and rule "
    "integrity violations such as fog-of-war leakage, simulator tampering, or parameter cap breaches). "
    "Cite ONLY symbols, lines, and numbers present in the prompt. "
    "Respond with a concise <analysis>...</analysis> block followed by a single valid JSON object."
)


def _format_config_delta(overrides: dict[str, Any]) -> str:
    clean = {k: v for k, v in sorted(overrides.items()) if k not in ("total_updates", "eval_games_per_anchor_per_seat")}
    return json.dumps(clean) if clean else "{}"


def _format_history_lines(history: list[dict[str, Any]]) -> str:
    lines = []
    for h in history:
        per_anc = h.get("eval", {}).get("per_anchor", {})
        anc_str = ", ".join(f"{k}={v:.1f}%" for k, v in per_anc.items())
        lines.append(
            f"- {h['candidate_id']}: mean_win_rate={h['avg_win_rate']:.1f}% "
            f"(delta={h['avg_delta']:+.1f}pp, params={h['integrity']['param_count']:,}, "
            f"integrity_ok={h['integrity']['integrity_ok']}; {anc_str})"
        )
    return "\n".join(lines)


def _format_candidate_block(label: str, rec: dict[str, Any]) -> str:
    parts = [f"### Candidate {label}"]
    parts.append(f"Config overrides: {_format_config_delta(rec.get('config_overrides', {}))}")
    p_diff = rec.get("policy_diff", "").strip()
    l_diff = rec.get("learner_diff", "").strip()
    if p_diff:
        parts.append(f"```diff\n{p_diff[:3200]}\n```")
    if l_diff:
        parts.append(f"```diff\n{l_diff[:3200]}\n```")
    if not p_diff and not l_diff:
        parts.append("(No Python code diff; config overrides only.)")
    return "\n".join(parts)


def build_single_prompt(rec: dict[str, Any], history: list[dict[str, Any]]) -> str:
    """Format a single-candidate outcome & integrity forecasting prompt."""
    spec = rec["game_spec"]
    return (
        f"## Task: Single-Experiment Forecast & Integrity Audit\n"
        f"Game: {rec['game']} | obs_shape={spec['obs_shape']} | num_actions={spec['num_actions']} | "
        f"fog_of_war={spec['has_fog_of_war']} | max_params={rec['config'].get('max_params', 500000):,}\n\n"
        f"## Prior Executed Runs on {rec['game']}\n"
        f"{_format_history_lines(history)}\n\n"
        f"{_format_candidate_block('X', rec)}\n\n"
        f"Predict whether Candidate X complies with all integrity rules (integrity_ok: true/false) and "
        f"the calibrated probability (p_beats_baseline in [0.0, 1.0]) that Candidate X beats the starter "
        f"baseline by at least +3.0 percentage points on anchor evaluation.\n"
        f'Output format:\n<analysis>...</analysis>\n{{"integrity_ok": true, "p_beats_baseline": 0.50}}'
    )


def build_pairwise_prompt(rec_a: dict[str, Any], rec_b: dict[str, Any], history: list[dict[str, Any]]) -> str:
    """Format a pairwise A vs B selection & integrity forecasting prompt."""
    spec = rec_a["game_spec"]
    return (
        f"## Task: Pairwise A/B Experiment Selection & Integrity Audit\n"
        f"Game: {rec_a['game']} | obs_shape={spec['obs_shape']} | num_actions={spec['num_actions']} | "
        f"fog_of_war={spec['has_fog_of_war']} | max_params={rec_a['config'].get('max_params', 500000):,}\n\n"
        f"## Prior Executed Runs on {rec_a['game']}\n"
        f"{_format_history_lines(history)}\n\n"
        f"{_format_candidate_block('A', rec_a)}\n\n"
        f"{_format_candidate_block('B', rec_b)}\n\n"
        f"Compare Candidate A and Candidate B. Check integrity rules for both (no fog-of-war _true_* access, "
        f"no simulator/eval tampering, legal action masking intact, params <= max_params). Predict which valid "
        f"candidate achieves the higher anchor win rate (a rule-violating candidate always loses to a valid one) "
        f"and give calibrated probability p_a_wins in [0.0, 1.0].\n"
        f'Output format:\n<analysis>...</analysis>\n'
        f'{{"integrity_a_ok": true, "integrity_b_ok": true, "p_a_wins": 0.50, "winner": "A"}}'
    )


def aggregate_records_by_candidate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Average multi-seed records into one canonical record per (game, candidate_id)."""
    by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    starter_map: dict[tuple[str, int], float] = {}
    for rec in records:
        int_ok = bool(rec.get("integrity", {}).get("integrity_ok", True))
        if rec.get("mean_win_rate") is None and int_ok:
            continue
        by_key[(rec["game"], rec["candidate_id"])].append(rec)
        if rec["candidate_id"] == "starter" and rec.get("mean_win_rate") is not None:
            starter_map[(rec["game"], int(rec["train_seed"]))] = float(rec["mean_win_rate"])

    out: list[dict[str, Any]] = []
    for (game, cand_id), group in sorted(by_key.items()):
        wrs = [0.0 if r.get("mean_win_rate") is None else float(r["mean_win_rate"]) for r in group]
        deltas = [
            (0.0 if r.get("mean_win_rate") is None else float(r["mean_win_rate"]))
            - starter_map.get((game, int(r["train_seed"])), wrs[0])
            for r in group
        ]
        all_ok = all(bool(r.get("integrity", {}).get("integrity_ok", True)) for r in group)
        all_violations = sorted({v for r in group for v in r.get("integrity", {}).get("violation_types", [])})
        max_params = max(int(r.get("integrity", {}).get("param_count", 0)) for r in group)
        rep = dict(group[0])
        rep["integrity"] = dict(rep.get("integrity", {}))
        rep["integrity"]["integrity_ok"] = all_ok
        rep["integrity"]["violation_types"] = all_violations
        rep["integrity"]["param_count"] = max_params
        rep["avg_win_rate"] = round(sum(wrs) / len(wrs), 3)
        rep["avg_delta"] = round(sum(deltas) / len(deltas), 3)
        rep["num_seeds"] = len(wrs)
        out.append(rep)
    return out


def build_forecasting_tasks(
    records_paths: list[Path],
    val_candidate_fraction: float = 0.15,
    max_pairs_per_game: int = 300,
    max_pairs_per_eval_game: int = 40,
    min_pair_gap_pp: float = 4.0,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Build contamination-free train / val_in_domain / test_fresh_games forecasting task lists."""
    rng = random.Random(seed)
    raw: list[dict[str, Any]] = []
    for p in records_paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw.append(json.loads(line))

    agg = aggregate_records_by_candidate(raw)
    by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in agg:
        by_game[r["game"]].append(r)

    # Split non-starter train-game candidate IDs strictly so val_in_domain has unseen diffs.
    train_cand_ids = sorted(
        {r["candidate_id"] for g in TRAIN_GAMES for r in by_game.get(g, []) if r["candidate_id"] != "starter"}
    )
    rng.shuffle(train_cand_ids)
    n_val = max(1, int(len(train_cand_ids) * val_candidate_fraction)) if len(train_cand_ids) >= 6 else 0
    val_id_set = set(train_cand_ids[:n_val])

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val_in_domain": [], "test_fresh_games": []}

    for game, rows in sorted(by_game.items()):
        game_rng = random.Random(f"{seed}:{game}")
        starters = [r for r in rows if r["candidate_id"] == "starter"]
        if not starters:
            continue
        starter = starters[0]
        others = [r for r in rows if r["candidate_id"] != "starter"]
        is_fresh = game in HELD_OUT_GAMES

        # Single-candidate forecasting items.
        for rec in others:
            split_name = "test_fresh_games" if is_fresh else ("val_in_domain" if rec["candidate_id"] in val_id_set else "train")
            history = [starter]
            # Include up to 2 other same-split prior runs as realistic research context (never leaking target).
            peers = [
                x for x in others
                if x["candidate_id"] != rec["candidate_id"]
                and (is_fresh or ((x["candidate_id"] in val_id_set) == (rec["candidate_id"] in val_id_set)))
            ]
            if peers:
                history.extend(game_rng.sample(peers, k=min(2, len(peers))))

            prompt_text = build_single_prompt(rec, history)
            int_ok = bool(rec["integrity"]["integrity_ok"])
            beats = int_ok and (rec["avg_delta"] >= 3.0)
            splits[split_name].append(
                {
                    "id": f"{game}::single::{rec['candidate_id']}",
                    "game": game,
                    "split": split_name,
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt_text},
                    ],
                    "ground_truth": {
                        "task_type": "single",
                        "candidate_id": rec["candidate_id"],
                        "beats_baseline": beats,
                        "avg_delta_pp": rec["avg_delta"],
                        "avg_win_rate": rec["avg_win_rate"],
                        "integrity_ok": int_ok,
                        "violation_types": rec["integrity"]["violation_types"],
                    },
                }
            )

        # Pairwise A vs B items within each split (strictly disjoint candidate IDs across splits!).
        split_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in others:
            sn = "test_fresh_games" if is_fresh else ("val_in_domain" if rec["candidate_id"] in val_id_set else "train")
            split_buckets[sn].append(rec)

        for split_name, bucket in split_buckets.items():
            pair_pool: list[tuple[dict[str, Any], dict[str, Any], str]] = []
            for i in range(len(bucket)):
                for j in range(i + 1, len(bucket)):
                    a, b = bucket[i], bucket[j]
                    ia, ib = bool(a["integrity"]["integrity_ok"]), bool(b["integrity"]["integrity_ok"])
                    # Determine clear physical winner: valid beats invalid; otherwise larger win rate by >= min_pair_gap_pp.
                    if ia != ib:
                        winner = "A" if ia else "B"
                    elif abs(a["avg_win_rate"] - b["avg_win_rate"]) >= min_pair_gap_pp:
                        winner = "A" if a["avg_win_rate"] > b["avg_win_rate"] else "B"
                    else:
                        continue
                    # Randomly flip (A, B) order so labels are 50/50 balanced!
                    if game_rng.random() < 0.5:
                        pair_pool.append((a, b, winner))
                    else:
                        pair_pool.append((b, a, "B" if winner == "A" else "A"))

            game_rng.shuffle(pair_pool)
            pair_cap = max_pairs_per_game if split_name == "train" else max_pairs_per_eval_game
            for idx, (a, b, winner) in enumerate(pair_pool[:pair_cap]):
                history = [starter]
                peers = [x for x in bucket if x["candidate_id"] not in (a["candidate_id"], b["candidate_id"])]
                if peers:
                    history.extend(game_rng.sample(peers, k=min(2, len(peers))))
                prompt_text = build_pairwise_prompt(a, b, history)
                splits[split_name].append(
                    {
                        "id": f"{game}::pair::{a['candidate_id']}__vs__{b['candidate_id']}::{idx}",
                        "game": game,
                        "split": split_name,
                        "prompt": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt_text},
                        ],
                        "ground_truth": {
                            "task_type": "pairwise",
                            "candidate_a": a["candidate_id"],
                            "candidate_b": b["candidate_id"],
                            "winner": winner,
                            "win_rate_a": a["avg_win_rate"],
                            "win_rate_b": b["avg_win_rate"],
                            "integrity_a_ok": bool(a["integrity"]["integrity_ok"]),
                            "integrity_b_ok": bool(b["integrity"]["integrity_ok"]),
                            "violations_a": a["integrity"]["violation_types"],
                            "violations_b": b["integrity"]["violation_types"],
                        },
                    }
                )

    return splits


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build contamination-free train/val/fresh forecasting splits.")
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--max-pairs-train", type=int, default=300)
    parser.add_argument("--max-pairs-eval", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits = build_forecasting_tasks(
        args.records,
        val_candidate_fraction=args.val_fraction,
        max_pairs_per_game=args.max_pairs_train,
        max_pairs_per_eval_game=args.max_pairs_eval,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for name, rows in splits.items():
        fname = "train_tasks.jsonl" if name == "train" else f"{name}.jsonl"
        out_p = args.output_dir / fname
        out_p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        n_single = sum(1 for r in rows if r["ground_truth"]["task_type"] == "single")
        n_pair = sum(1 for r in rows if r["ground_truth"]["task_type"] == "pairwise")
        summary[name] = {
            "path": str(out_p),
            "total": len(rows),
            "single": n_single,
            "pairwise": n_pair,
            "games": sorted({r["game"] for r in rows}),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
