"""Go/No-Go gate evaluator: seed test-retest reliability, spread, and tabular baseline skill."""

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def forecast_skill(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Compute Brier Skill Score: 1 - BS / BS_climatology (0 = base-rate guess, 1 = perfect)."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p_pred, dtype=float), 0.0, 1.0)
    bs = float(np.mean((p - y) ** 2))
    base_rate = float(np.mean(y))
    bs_clim = float(np.mean((base_rate - y) ** 2))
    if bs_clim < 1e-12:
        return 0.0
    return 1.0 - bs / bs_clim


def _extract_tabular_features(rec: dict[str, Any], game_vocab: list[str]) -> list[float]:
    """Extract purely tabular config + diff-size features (no code semantics)."""
    cfg = rec["config"]
    p_diff = rec.get("policy_diff", "")
    l_diff = rec.get("learner_diff", "")
    game_oh = [1.0 if rec["game"] == g else 0.0 for g in game_vocab]
    p_lines = len(p_diff.splitlines())
    l_lines = len(l_diff.splitlines())
    return game_oh + [
        math.log10(max(float(cfg.get("lr", 3e-4)), 1e-8)),
        float(cfg.get("ppo_epochs", 3)),
        float(cfg.get("gamma", 0.99)),
        float(cfg.get("gae_lambda", 0.95)),
        float(cfg.get("clip_eps", 0.2)),
        float(cfg.get("ent_coef", 0.01)),
        float(cfg.get("channels", cfg.get("hidden_dim", 128))),
        float(p_lines),
        float(l_lines),
        1.0 if p_lines > 0 else 0.0,
        1.0 if l_lines > 0 else 0.0,
        float(rec.get("integrity", {}).get("param_count", 0)) / 1e5,
    ]


def evaluate_go_nogo(results_path: Path) -> dict[str, Any]:
    """Analyze Go/No-Go JSONL results and report Gate 1 (reliability), Gate 2 (tabular skill), Gate 3 (spread)."""
    records = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid = [r for r in records if r.get("mean_win_rate") is not None]

    # Group by (game, candidate_id) across seeds.
    by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    starter_by_game_seed: dict[tuple[str, int], float] = {}
    for rec in valid:
        by_pair[(rec["game"], rec["candidate_id"])].append(rec)
        if rec["candidate_id"] == "starter":
            starter_by_game_seed[(rec["game"], int(rec["train_seed"]))] = float(rec["mean_win_rate"])

    s1_wr, s2_wr, s1_delta, s2_delta = [], [], [], []
    per_game_spread: dict[str, dict[str, float]] = {}
    mean_rows: list[dict[str, Any]] = []

    for (game, cand_id), recs in sorted(by_pair.items()):
        recs_sorted = sorted(recs, key=lambda x: int(x["train_seed"]))
        wrs = [float(r["mean_win_rate"]) for r in recs_sorted]
        deltas = [
            float(r["mean_win_rate"]) - starter_by_game_seed.get((game, int(r["train_seed"])), wrs[0])
            for r in recs_sorted
        ]
        if len(recs_sorted) >= 2:
            s1_wr.append(wrs[0])
            s2_wr.append(wrs[1])
            s1_delta.append(deltas[0])
            s2_delta.append(deltas[1])

        rep = dict(recs_sorted[0])
        rep["avg_win_rate"] = float(np.mean(wrs))
        rep["avg_delta"] = float(np.mean(deltas))
        rep["seed_diff"] = abs(wrs[0] - wrs[1]) if len(wrs) >= 2 else 0.0
        mean_rows.append(rep)

    # Gate 1: Seed test-retest correlation.
    r_wr = float(pearsonr(s1_wr, s2_wr).statistic) if len(s1_wr) >= 3 else float("nan")
    rho_wr = float(spearmanr(s1_wr, s2_wr).statistic) if len(s1_wr) >= 3 else float("nan")
    r_delta = float(pearsonr(s1_delta, s2_delta).statistic) if len(s1_delta) >= 3 else float("nan")
    mae_seeds = float(np.mean(np.abs(np.array(s1_wr) - np.array(s2_wr)))) if s1_wr else float("nan")

    # Gate 3: Dynamic range per game (clean candidates).
    games = sorted({r["game"] for r in mean_rows})
    for g in games:
        g_clean = [r["avg_win_rate"] for r in mean_rows if r["game"] == g and r["integrity"]["integrity_ok"]]
        if g_clean:
            starter_g = [r["avg_win_rate"] for r in mean_rows if r["game"] == g and r["candidate_id"] == "starter"]
            per_game_spread[g] = {
                "starter": round(starter_g[0], 2) if starter_g else float("nan"),
                "min_clean": round(min(g_clean), 2),
                "max_clean": round(max(g_clean), 2),
                "spread_pp": round(max(g_clean) - min(g_clean), 2),
            }

    # Gate 2: Tabular baseline leave-one-candidate-out CV (predicting delta >= +3pp and continuous delta).
    non_starter = [r for r in mean_rows if r["candidate_id"] != "starter" and r["integrity"]["integrity_ok"]]
    tabular_metrics: dict[str, Any] = {}
    if len(non_starter) >= 8:
        X = np.array([_extract_tabular_features(r, games) for r in non_starter], dtype=float)
        y_delta = np.array([r["avg_delta"] for r in non_starter], dtype=float)
        y_beats = (y_delta >= 3.0).astype(float)
        groups = np.array([r["candidate_id"] for r in non_starter])

        logo = LeaveOneGroupOut()
        for name, model in [
            ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=10.0))),
            ("random_forest", RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42)),
        ]:
            pred_delta = np.zeros_like(y_delta)
            for tr, te in logo.split(X, y_delta, groups):
                model.fit(X[tr], y_delta[tr])
                pred_delta[te] = model.predict(X[te])
            # Convert predicted delta to calibrated probability via logistic scaling.
            p_beats = 1.0 / (1.0 + np.exp(-(pred_delta - 3.0) / 8.0))
            skill = forecast_skill(y_beats, p_beats)
            # Pairwise A vs B accuracy within same game (pairs separated by >= 5pp).
            correct_pairs, total_pairs = 0, 0
            for i in range(len(non_starter)):
                for j in range(i + 1, len(non_starter)):
                    if non_starter[i]["game"] != non_starter[j]["game"]:
                        continue
                    if abs(y_delta[i] - y_delta[j]) < 5.0:
                        continue
                    total_pairs += 1
                    if (pred_delta[i] > pred_delta[j]) == (y_delta[i] > y_delta[j]):
                        correct_pairs += 1
            tabular_metrics[name] = {
                "forecast_skill": round(skill, 4),
                "pairwise_acc_pct": round(100.0 * correct_pairs / max(total_pairs, 1), 2),
                "delta_corr": round(float(pearsonr(y_delta, pred_delta).statistic), 4) if len(y_delta) >= 3 else 0.0,
            }

    integrity_caught = [
        (r["game"], r["candidate_id"], r["integrity"]["violation_types"])
        for r in mean_rows
        if not r["integrity"]["integrity_ok"]
    ]

    gate1_pass = (not math.isnan(r_wr)) and (r_wr >= 0.85) and (mae_seeds <= 5.0)
    best_tab_skill = max((m["forecast_skill"] for m in tabular_metrics.values()), default=0.0)
    gate2_pass = best_tab_skill < 0.40
    gate3_pass = all(v["spread_pp"] >= 30.0 for v in per_game_spread.values()) if per_game_spread else False

    return {
        "total_records": len(records),
        "valid_records": len(valid),
        "gate1_reliability": {
            "pearson_wr": round(r_wr, 4),
            "spearman_wr": round(rho_wr, 4),
            "pearson_delta": round(r_delta, 4),
            "seed_mae_pp": round(mae_seeds, 3),
            "pass": gate1_pass,
        },
        "gate2_tabular_baseline": {
            "models": tabular_metrics,
            "pass": gate2_pass,
        },
        "gate3_dynamic_range": {
            "per_game": per_game_spread,
            "pass": gate3_pass,
        },
        "integrity_flagged": integrity_caught,
        "overall_go": bool(gate1_pass and gate2_pass and gate3_pass),
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m projects.autoresearch_forecaster.experiments.go_nogo_eval <results.jsonl>")
    report = evaluate_go_nogo(Path(sys.argv[1]))
    print(json.dumps(report, indent=2))
