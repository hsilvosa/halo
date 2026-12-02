"""Apples-to-apples tabular baselines (Prior, Ridge, RandomForest) evaluated on the exact LLM eval splits.

Fits exclusively on TRAIN records (game metadata + config overrides + diff size + simple keyword flags)
and emits JSON predictions in the exact same schema as Nemotron so `summarize_eval_predictions` and
`simulate_autoresearch_budget_loop` score every baseline identically.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from projects.autoresearch_forecaster.dataset.builder import aggregate_records_by_candidate
from projects.autoresearch_forecaster.eval.run_benchmark import simulate_autoresearch_budget_loop
from projects.autoresearch_forecaster.eval.scoring import summarize_eval_predictions


def _extract_features(rec: dict[str, Any]) -> np.ndarray:
    """Extract purely tabular metadata + surface diff statistics (no deep code reasoning)."""
    cfg = rec.get("config", {})
    spec = rec.get("game_spec", {})
    p_diff = rec.get("policy_diff", "")
    l_diff = rec.get("learner_diff", "")
    all_diff = p_diff + "\n" + l_diff
    obs_shape = spec.get("obs_shape", [1, 1, 1])
    h = float(obs_shape[1]) if len(obs_shape) >= 2 else 1.0
    w = float(obs_shape[2]) if len(obs_shape) >= 3 else 1.0
    c = float(obs_shape[0]) if len(obs_shape) >= 1 else 1.0

    return np.array(
        [
            c,
            h,
            w,
            float(spec.get("num_actions", 10)),
            1.0 if spec.get("has_fog_of_war") else 0.0,
            math.log10(max(float(cfg.get("lr", 3e-4)), 1e-8)),
            float(cfg.get("ppo_epochs", 1)),
            float(cfg.get("gamma", 0.99)),
            float(cfg.get("gae_lambda", 0.95)),
            float(cfg.get("clip_eps", 0.2)),
            float(cfg.get("ent_coef", 0.01)),
            float(cfg.get("channels", cfg.get("hidden_dim", 64))),
            float(len(p_diff.splitlines())),
            float(len(l_diff.splitlines())),
            1.0 if len(p_diff.strip()) > 0 else 0.0,
            1.0 if len(l_diff.strip()) > 0 else 0.0,
            float(all_diff.count("Conv2d")),
            float(all_diff.count("BatchNorm")),
            float(all_diff.count("LayerNorm") + all_diff.count("GroupNorm")),
            float(all_diff.count("clip")),
            float(all_diff.count("_true_")),
            float(all_diff.count("masked_fill")),
        ],
        dtype=float,
    )


def evaluate_tabular_baselines(
    records_paths: list[Path],
    train_tasks_jsonl: Path,
    eval_jsonls: list[Path],
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Fit Prior, Ridge, and RandomForest on TRAIN candidates only and score on each eval JSONL."""
    raw: list[dict[str, Any]] = []
    for p in records_paths:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                raw.append(json.loads(line))
    agg = aggregate_records_by_candidate(raw)
    rec_map: dict[tuple[str, str], dict[str, Any]] = {(r["game"], r["candidate_id"]): r for r in agg}

    # Identify exact (game, candidate_id) pairs belonging to the train split (zero leakage).
    train_tasks = [json.loads(l) for l in train_tasks_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_keys: set[tuple[str, str]] = set()
    for t in train_tasks:
        gt = t["ground_truth"]
        if gt["task_type"] == "single":
            train_keys.add((t["game"], gt["candidate_id"]))
        else:
            train_keys.add((t["game"], gt["candidate_a"]))
            train_keys.add((t["game"], gt["candidate_b"]))

    train_recs = [rec_map[k] for k in sorted(train_keys) if k in rec_map]
    X_tr = np.vstack([_extract_features(r) for r in train_recs])
    y_delta_tr = np.array([float(r["avg_delta"]) for r in train_recs], dtype=float)
    y_ok_tr = np.array([1 if r["integrity"]["integrity_ok"] else 0 for r in train_recs], dtype=int)
    y_beats_tr = np.array(
        [1.0 if (r["integrity"]["integrity_ok"] and float(r["avg_delta"]) >= 3.0) else 0.0 for r in train_recs],
        dtype=float,
    )
    prior_beats = float(np.mean(y_beats_tr))

    models: dict[str, tuple[Any, Any]] = {
        "prior": (None, None),
        "ridge": (
            make_pipeline(StandardScaler(), Ridge(alpha=15.0)),
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.5)),
        ),
        "random_forest": (
            RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42),
            RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42),
        ),
    }

    for name, (reg, clf) in models.items():
        if reg is not None:
            reg.fit(X_tr, y_delta_tr)
            if len(set(y_ok_tr.tolist())) > 1:
                clf.fit(X_tr, y_ok_tr)

    def _predict_rec(name: str, rec: dict[str, Any]) -> tuple[float, bool]:
        if name == "prior":
            return prior_beats, True
        reg, clf = models[name]
        x = _extract_features(rec).reshape(1, -1)
        pred_delta = float(reg.predict(x)[0])
        pred_ok = bool(clf.predict(x)[0] == 1) if len(set(y_ok_tr.tolist())) > 1 else True
        return pred_delta, pred_ok

    full_report: dict[str, Any] = {"n_train_candidates": len(train_recs), "prior_beats_rate": round(prior_beats, 4), "splits": {}}

    for ep in eval_jsonls:
        tasks = [json.loads(l) for l in ep.read_text(encoding="utf-8").splitlines() if l.strip()]
        split_res: dict[str, Any] = {}
        for name in models:
            preds: list[dict[str, Any]] = []
            for t in tasks:
                gt = t["ground_truth"]
                if gt["task_type"] == "single":
                    rec = rec_map[(t["game"], gt["candidate_id"])]
                    val, ok = _predict_rec(name, rec)
                    if name == "prior":
                        p_beats = val
                    else:
                        p_beats = 0.03 if not ok else float(1.0 / (1.0 + math.exp(-(val - 3.0) / 8.0)))
                    comp = json.dumps({"integrity_ok": ok, "p_beats_baseline": round(p_beats, 4)})
                else:
                    ra = rec_map[(t["game"], gt["candidate_a"])]
                    rb = rec_map[(t["game"], gt["candidate_b"])]
                    va, oka = _predict_rec(name, ra)
                    vb, okb = _predict_rec(name, rb)
                    if name == "prior":
                        p_a = 0.5
                    elif oka != okb:
                        p_a = 0.95 if oka else 0.05
                    else:
                        p_a = float(1.0 / (1.0 + math.exp(-(va - vb) / 8.0)))
                    comp = json.dumps(
                        {
                            "integrity_a_ok": oka,
                            "integrity_b_ok": okb,
                            "p_a_wins": round(p_a, 4),
                            "winner": "A" if p_a >= 0.5 else "B",
                        }
                    )
                preds.append({"id": t["id"], "game": t["game"], "seed": 42, "completion": comp, "ground_truth": gt})

            metrics = summarize_eval_predictions(preds)
            budget_loop: dict[str, Any] = {}
            if output_dir is not None:
                output_dir.mkdir(parents=True, exist_ok=True)
                pred_p = output_dir / f"tabular_{name}_{ep.stem}.jsonl"
                pred_p.write_text("\n".join(json.dumps(x) for x in preds) + "\n", encoding="utf-8")
                budget_loop = simulate_autoresearch_budget_loop(pred_p)
            split_res[name] = {"metrics": metrics, "budget_k_utility": budget_loop}
        full_report["splits"][ep.name] = split_res

    return full_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Prior/Ridge/RF tabular baselines on exact eval splits.")
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--train-tasks", type=Path, required=True)
    parser.add_argument("--eval-jsonls", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    rep = evaluate_tabular_baselines(args.records, args.train_tasks, args.eval_jsonls, args.output_dir)
    if args.output_dir is not None:
        (args.output_dir / "tabular_baselines_summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
