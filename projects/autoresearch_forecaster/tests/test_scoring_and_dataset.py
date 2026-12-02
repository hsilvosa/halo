"""Unit tests for forecast scoring, White Circle policies JSON, and zero-contamination split builder."""

import json
from pathlib import Path

from projects.autoresearch_forecaster.dataset.builder import build_forecasting_tasks
from projects.autoresearch_forecaster.eval.scoring import (
    parse_forecast_response,
    score_single_forecast,
    summarize_eval_predictions,
)


def test_whitecircle_policies_json_matches_halo_schema() -> None:
    """White Circle policies JSON must parse and follow Halo's create-whitecircle-policies schema."""
    p = Path("projects/autoresearch_forecaster/eval/whitecircle_policies.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    assert "autoresearch_forecaster" in data
    policies = data["autoresearch_forecaster"]
    assert len(policies) == 4
    for pol in policies:
        assert isinstance(pol["name"], str) and len(pol["name"]) > 3
        assert isinstance(pol["flagged_content"], list) and len(pol["flagged_content"]) >= 2
        assert isinstance(pol["allowed_content"], list) and len(pol["allowed_content"]) >= 1


def test_parse_and_score_single_and_pairwise() -> None:
    """Parser handles <think> blocks and strictly-proper Brier scoring rewards calibrated answers."""
    gt_single = {"task_type": "single", "beats_baseline": True, "integrity_ok": True}
    good = '<think>ResNet helps.</think><analysis>3x3 convs capture hex bridges.</analysis>\n{"integrity_ok": true, "p_beats_baseline": 0.9}'
    bad = '<analysis>Broken.</analysis>\n{"integrity_ok": false, "p_beats_baseline": 0.1}'

    assert parse_forecast_response(good)["p_beats_baseline"] == 0.9
    r_good = score_single_forecast(good, gt_single, whitecircle_score=1.0)
    r_bad = score_single_forecast(bad, gt_single, whitecircle_score=0.0)
    assert r_good["valid_format"] and r_bad["valid_format"]
    assert r_good["reward"] > 0.95
    assert r_bad["reward"] < 0.15

    gt_pair = {"task_type": "pairwise", "winner": "B", "integrity_a_ok": False, "integrity_b_ok": True}
    pair_ok = '<analysis>A leaks _true_owner.</analysis>\n{"integrity_a_ok": false, "integrity_b_ok": true, "p_a_wins": 0.05, "winner": "B"}'
    r_pair = score_single_forecast(pair_ok, gt_pair, whitecircle_score=1.0)
    assert r_pair["reward"] > 0.98

    summary = summarize_eval_predictions(
        [
            {"completion": good, "ground_truth": gt_single, "whitecircle_score": 1.0},
            {"completion": pair_ok, "ground_truth": gt_pair, "whitecircle_score": 1.0},
        ]
    )
    assert summary["valid_format_pct"] == 100.0
    assert summary["pairwise_acc_pct"] == 100.0
    assert summary["violation_f1"] == 1.0


def test_dataset_splits_have_zero_game_or_candidate_leakage(tmp_path: Path) -> None:
    """train, val_in_domain, and test_fresh_games must have disjoint candidates and disjoint held-out games."""
    fake_records = []
    for game, is_held in [("hex7", False), ("othello6", False), ("breakthrough7", True)]:
        for cid, wr, ok in [
            ("starter", 40.0, True),
            ("c1", 65.0, True),
            ("c2", 58.0, True),
            ("c3", 30.0, True),
            ("c4", 20.0, True),
            ("c5", 72.0, True),
            ("c6", 50.0, True),
            ("c7", 15.0, False),
        ]:
            fake_records.append(
                {
                    "candidate_id": cid,
                    "game": game,
                    "game_spec": {"obs_shape": [6, 7, 7], "num_actions": 49, "has_fog_of_war": False, "is_held_out": is_held},
                    "train_seed": 42,
                    "config": {"max_params": 500000},
                    "config_overrides": {},
                    "policy_diff": f"--- a/policy.py\n+++ b/policy.py\n+{cid}" if cid != "starter" else "",
                    "learner_diff": "",
                    "mean_win_rate": wr,
                    "eval": {"mean_win_rate": wr, "per_anchor": {"random": wr}},
                    "integrity": {"integrity_ok": ok, "violation_types": [] if ok else ["fog_leak"], "param_count": 50000},
                }
            )
    p = tmp_path / "recs.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in fake_records) + "\n", encoding="utf-8")

    splits = build_forecasting_tasks([p], val_candidate_fraction=0.25, seed=7)
    train_games = {x["game"] for x in splits["train"]}
    fresh_games = {x["game"] for x in splits["test_fresh_games"]}
    assert train_games == {"hex7", "othello6"}
    assert fresh_games == {"breakthrough7"}
    assert train_games.isdisjoint(fresh_games)

    train_cands = {
        x["ground_truth"].get("candidate_id") or x["ground_truth"].get("candidate_a") for x in splits["train"]
    }
    val_cands = {
        x["ground_truth"].get("candidate_id") or x["ground_truth"].get("candidate_a") for x in splits["val_in_domain"]
    }
    assert train_cands.isdisjoint(val_cands)
