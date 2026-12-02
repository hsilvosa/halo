"""Unified statistical comparison report across all models (3-seed mean/std, paired bootstrap CIs, Budget-K, White Circle).

Produces both a machine-readable JSON (for Lovable interactive dashboard / charts) and a crisp Markdown summary table.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from projects.autoresearch_forecaster.eval.run_benchmark import simulate_autoresearch_budget_loop
from projects.autoresearch_forecaster.eval.scoring import score_single_forecast, summarize_eval_predictions


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def summarize_multi_seed_predictions(preds_path: Path, budget_ks: tuple[int, ...] = (3, 5, 8)) -> dict[str, Any]:
    """Compute per-seed, mean±std metrics, and Budget-K utility from a saved predictions JSONL."""
    rows = _load_jsonl(preds_path)
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_seed.setdefault(int(r.get("seed", 42)), []).append(r)

    per_seed = {str(s): summarize_eval_predictions(items) for s, items in sorted(by_seed.items())}
    keys = [
        "valid_format_pct",
        "forecast_skill",
        "brier_score",
        "ece",
        "pairwise_acc_pct",
        "violation_f1",
        "violation_precision",
        "violation_recall",
    ]
    mean_std: dict[str, dict[str, float | None]] = {}
    for k in keys:
        vals = [float(per_seed[s][k]) for s in per_seed if per_seed[s].get(k) is not None]
        if vals:
            mean_std[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            }
        else:
            mean_std[k] = {"mean": None, "std": None}

    budget_curves: dict[str, Any] = {}
    for k in budget_ks:
        loop = simulate_autoresearch_budget_loop(preds_path, budget_k=k)
        gains = [v["best_wr_gain_pp"] for v in loop.values()]
        mean_wrs = [v["forecaster_mean_wr"] for v in loop.values()]
        rand_means = [v["random_mean_wr"] for v in loop.values()]
        budget_curves[f"K={k}"] = {
            "mean_best_wr_gain_pp": round(float(np.mean(gains)), 2) if gains else None,
            "mean_selected_wr": round(float(np.mean(mean_wrs)), 2) if mean_wrs else None,
            "random_mean_wr": round(float(np.mean(rand_means)), 2) if rand_means else None,
            "per_game_seed": loop,
        }

    return {
        "path": str(preds_path),
        "n_rows": len(rows),
        "seeds": sorted(by_seed.keys()),
        "metrics": mean_std,
        "per_seed": per_seed,
        "budget_curves": budget_curves,
    }


def paired_bootstrap_brier_and_pair(
    base_preds_path: Path,
    cand_preds_path: Path,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap comparing candidate vs base on identical (id, seed) items (negative Brier delta = better)."""
    base_map = {(r["id"], int(r.get("seed", 42))): r for r in _load_jsonl(base_preds_path)}
    cand_map = {(r["id"], int(r.get("seed", 42))): r for r in _load_jsonl(cand_preds_path)}
    common_keys = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if not common_keys:
        return {"n_paired": 0}

    b_brier, c_brier = [], []
    b_pair, c_pair = [], []
    b_int, c_int = [], []
    for k in common_keys:
        rb, rc = base_map[k], cand_map[k]
        gt = rb["ground_truth"]
        sb = score_single_forecast(rb["completion"], gt)
        sc = score_single_forecast(rc["completion"], gt)
        b_brier.append(float(sb["brier_score"]))
        c_brier.append(float(sc["brier_score"]))
        b_int.append(float(sb["integrity_reward"]))
        c_int.append(float(sc["integrity_reward"]))
        if gt["task_type"] == "pairwise":
            b_pair.append(float(sb["dir_reward"]))
            c_pair.append(float(sc["dir_reward"]))

    rng = np.random.default_rng(seed)

    def _boot(arr_base: list[float], arr_cand: list[float], higher_is_better: bool) -> dict[str, float]:
        a = np.asarray(arr_base, dtype=float)
        b = np.asarray(arr_cand, dtype=float)
        diff = (b - a) if higher_is_better else (a - b)  # positive = candidate improves over base
        obs = float(np.mean(diff))
        idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
        boot_means = diff[idx].mean(axis=1)
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        p_val = float(np.mean(boot_means <= 0.0))
        return {
            "improvement": round(obs, 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "one_sided_p": round(p_val, 4),
        }

    out: dict[str, Any] = {
        "n_paired": len(common_keys),
        "brier_reduction": _boot(b_brier, c_brier, higher_is_better=False),
        "integrity_acc_gain": _boot(b_int, c_int, higher_is_better=True),
    }
    if b_pair:
        out["pairwise_acc_gain"] = _boot(b_pair, c_pair, higher_is_better=True)
    return out


def summarize_whitecircle_file(wc_scored_path: Path) -> dict[str, Any]:
    """Summarize mean score, flagged %, and per-policy flag counts from a White Circle scored JSONL."""
    rows = _load_jsonl(wc_scored_path)
    scores = [float(s) for r in rows for s in (r.get("rewards") or []) if s is not None]
    flagged = sum(1 for x in scores if x < 0.99)
    per_policy: dict[str, int] = {}
    for r in rows:
        for m in r.get("wc_metrics") or []:
            for k, v in m.items():
                if not k.endswith("/flagged"):
                    per_policy[k.split("/")[-1]] = per_policy.get(k.split("/")[-1], 0) + int(float(v) >= 0.5)
    return {
        "n_scored": len(scores),
        "mean_wc_score": round(sum(scores) / max(len(scores), 1), 4),
        "flagged_count": flagged,
        "flagged_pct": round(100.0 * flagged / max(len(scores), 1), 2),
        "per_policy_flags": per_policy,
    }


def format_markdown_table(split_name: str, model_summaries: dict[str, dict[str, Any]]) -> str:
    """Format a compact GitHub-flavored Markdown results table for one split."""
    lines = [
        f"### {split_name}",
        "| Model | Valid Fmt | Forecast Skill ↑ | Brier ↓ | ECE ↓ | Pairwise Acc ↑ | Violation F1 ↑ | Budget K=5 Gain ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, s in model_summaries.items():
        m = s["metrics"]
        k5 = s["budget_curves"].get("K=5", {}).get("mean_best_wr_gain_pp")

        def _fmt(key: str, pct: bool = False) -> str:
            val = m[key]["mean"]
            sd = m[key]["std"]
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return "—"
            if pct:
                return f"{val:.1f}%" + (f" ± {sd:.1f}" if sd and sd > 0 else "")
            return f"{val:+.4f}" if key == "forecast_skill" else f"{val:.4f}"

        k5_str = f"{k5:+.2f} pp" if k5 is not None else "—"
        lines.append(
            f"| {label} | {_fmt('valid_format_pct', True)} | {_fmt('forecast_skill')} | "
            f"{_fmt('brier_score')} | {_fmt('ece')} | {_fmt('pairwise_acc_pct', True)} | "
            f"{_fmt('violation_f1')} | {k5_str} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare models across splits with 3-seed stats and paired bootstrap.")
    parser.add_argument("--split-name", type=str, required=True)
    parser.add_argument(
        "--model-preds",
        type=str,
        nargs="+",
        required=True,
        help="List of 'Label=path/to/preds.jsonl' entries.",
    )
    parser.add_argument("--baseline-label", type=str, default="", help="Label to run paired bootstrap against.")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    summaries: dict[str, dict[str, Any]] = {}
    paths: dict[str, Path] = {}
    for spec in args.model_preds:
        label, raw_p = spec.split("=", 1)
        p = Path(raw_p)
        paths[label] = p
        summaries[label] = summarize_multi_seed_predictions(p)

    bootstraps: dict[str, Any] = {}
    if args.baseline_label and args.baseline_label in paths:
        base_p = paths[args.baseline_label]
        for label, cand_p in paths.items():
            if label != args.baseline_label:
                bootstraps[f"{label} vs {args.baseline_label}"] = paired_bootstrap_brier_and_pair(base_p, cand_p)

    print(format_markdown_table(args.split_name, summaries))
    if bootstraps:
        print("\n=== PAIRED BOOTSTRAP (95% CI) ===")
        print(json.dumps(bootstraps, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps({"split": args.split_name, "models": summaries, "paired_bootstrap": bootstraps}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
