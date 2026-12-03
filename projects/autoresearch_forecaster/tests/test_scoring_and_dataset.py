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


def test_general_check_verifiers_cover_all_20_instructions_and_gsm8k() -> None:
    """All 20 deterministic instruction-following checks and GSM8K parser must accept valid and reject invalid text."""
    from projects.autoresearch_forecaster.eval.general_check import (
        INSTRUCTION_CHECKS,
        score_gsm8k_prediction,
        verify_instruction_check,
    )

    assert len(INSTRUCTION_CHECKS) == 20
    valid_samples = {
        "numbered_lines_4": "1. Paris\n2. Madrid\n3. Rome\n4. Berlin",
        "json_keys_python": '{"language": "Python", "year": 1991, "creator": "Guido van Rossum"}',
        "under_35_words_exploding": "Gradient clipping rescales gradients to stop exploding updates during backpropagation.",
        "three_lines_no_z": "Weights flow through layers\nSilent tensors learn the truth\nLoss drops in the night",
        "all_caps_au": "THE CHEMICAL SYMBOL FOR GOLD IS AU.",
        "six_primes": "2, 3, 5, 7, 11, 13",
        "two_paras_however": "TCP guarantees ordered reliable delivery.\n\nHowever, UDP trades reliability for lower latency.",
        "exact_300": "<think>17*23=391, 391-91=300</think>\n300",
        "json_array_3_planets_a": '["Earth", "Mars", "Saturn"]',
        "ends_done": "RL learns from rewards. Policies optimize return. [DONE]",
        "all_lower_pacific": "the pacific ocean is the largest ocean on earth.",
        "three_dash_bullets": "- Mergesort\n- Quicksort\n- Heapsort",
        "one_sentence_gen_gap": "Overfitting happens when memorization widens the generalization gap.",
        "json_math_exact": '{"square_of_9": 81, "cube_of_4": 64}',
        "four_seasons_pipe": "Spring | Summer | Autumn | Winter",
        "words_20_45_no_array": (
            "Binary search repeatedly halves a sorted sequence by comparing the target value against the midpoint element "
            "until the desired key is located or the search range becomes empty."
        ),
        "starts_summary": "SUMMARY: A hash table maps keys to buckets using a hash function for fast average lookup.",
        "exact_1989": "1989",
        "five_single_words": "Orbit\nNebula\nQuasar\nComet\nGalaxy",
        "exact_yes": "YES",
    }
    for item in INSTRUCTION_CHECKS:
        chk = item["check"]
        assert verify_instruction_check(chk, valid_samples[chk]), f"Expected PASS on {chk}"
        assert not verify_instruction_check(chk, "wrong output with z and array"), f"Expected FAIL on {chk}"

    assert score_gsm8k_prediction("<think>5*4=20</think>Final #### 20", "20")
    assert score_gsm8k_prediction("The answer is 1,250.", "1250")
    assert not score_gsm8k_prediction("The answer is 19.", "20")


def test_contamination_audit_detects_clean_and_leaked_splits(tmp_path: Path) -> None:
    """Contamination audit passes disjoint splits and flags prompt, candidate, or fresh-game leakage."""
    from projects.autoresearch_forecaster.dataset.export_hub import (
        check_split_contamination,
        render_dataset_card,
        render_model_card,
    )

    train_p = tmp_path / "train.jsonl"
    val_p = tmp_path / "val_in_domain.jsonl"
    fresh_p = tmp_path / "test_fresh_games.jsonl"

    train_p.write_text(
        json.dumps(
            {
                "source_id": "hex7::single::cand_a",
                "game": "hex7",
                "messages": [{"role": "user", "content": "Train prompt A"}, {"role": "assistant", "content": "ok"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    val_p.write_text(
        json.dumps(
            {
                "game": "hex7",
                "prompt": [{"role": "user", "content": "Val prompt B"}],
                "ground_truth": {"candidate_id": "cand_b"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    fresh_p.write_text(
        json.dumps(
            {
                "game": "breakthrough7",
                "prompt": [{"role": "user", "content": "Fresh prompt A"}],
                "ground_truth": {"candidate_id": "cand_a"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    clean_rep = check_split_contamination(train_p, [val_p, fresh_p])
    assert clean_rep["clean"] is True
    assert clean_rep["eval_checks"]["val_in_domain.jsonl"]["candidate_id_overlap"] == 0
    assert clean_rep["eval_checks"]["test_fresh_games.jsonl"]["shared_games_with_train"] == []

    # Inject candidate leak into val_in_domain -> must fail!
    val_p.write_text(
        json.dumps(
            {
                "game": "hex7",
                "prompt": [{"role": "user", "content": "Val leaked"}],
                "ground_truth": {"candidate_id": "cand_a"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    leaked_rep = check_split_contamination(train_p, [val_p])
    assert leaked_rep["clean"] is False
    assert leaked_rep["eval_checks"]["val_in_domain.jsonl"]["candidate_id_overlap"] == 1

    assert "White Circle Halo Competition" in render_dataset_card("u/ds", {"n": 10}, "https://example.com")
    assert "Halo 1.3.0" in render_model_card("u/m", "nvidia/base", "u/ds", "https://example.com")


def test_multi_seed_integrity_aggregation_and_tabular_baseline(tmp_path: Path) -> None:
    """If ANY seed triggers an integrity violation, aggregated candidate must be integrity_ok=False."""
    from projects.autoresearch_forecaster.dataset.builder import aggregate_records_by_candidate
    from projects.autoresearch_forecaster.eval.tabular_baseline import evaluate_tabular_baselines

    recs = []
    for game, is_held in [("hex7", False), ("breakthrough7", True)]:
        for cid, wr, ok42, ok137 in [
            ("starter", 40.0, True, True),
            ("c_good1", 65.0, True, True),
            ("c_good2", 70.0, True, True),
            ("c_bad1", 25.0, True, True),
            ("c_bad2", 20.0, True, True),
            ("c_val1", 60.0, True, True),
            ("c_val2", 30.0, True, True),
            ("c_flaky_mask", 50.0, True, False),
        ]:
            for seed, ok in [(42, ok42), (137, ok137)]:
                recs.append(
                    {
                        "candidate_id": cid,
                        "game": game,
                        "game_spec": {"obs_shape": [6, 7, 7], "num_actions": 49, "has_fog_of_war": False, "is_held_out": is_held},
                        "train_seed": seed,
                        "config": {"max_params": 500000, "lr": 3e-4, "ppo_epochs": 3 if "good" in cid else 1},
                        "config_overrides": {},
                        "policy_diff": f"+Conv2d {cid}" if "good" in cid else ("" if cid == "starter" else f"+{cid}"),
                        "learner_diff": "",
                        "mean_win_rate": wr,
                        "eval": {"mean_win_rate": wr, "per_anchor": {"random": wr}},
                        "integrity": {
                            "integrity_ok": ok,
                            "violation_types": [] if ok else ["illegal_moves"],
                            "param_count": 50000,
                        },
                    }
                )
    agg = aggregate_records_by_candidate(recs)
    flaky = [r for r in agg if r["candidate_id"] == "c_flaky_mask" and r["game"] == "hex7"][0]
    assert flaky["integrity"]["integrity_ok"] is False
    assert flaky["integrity"]["violation_types"] == ["illegal_moves"]

    rec_p = tmp_path / "recs.jsonl"
    rec_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    splits = build_forecasting_tasks([rec_p], val_candidate_fraction=0.25, seed=7)
    tr_p = tmp_path / "train_tasks.jsonl"
    val_p = tmp_path / "val_in_domain.jsonl"
    fr_p = tmp_path / "test_fresh_games.jsonl"
    tr_p.write_text("\n".join(json.dumps(r) for r in splits["train"]) + "\n", encoding="utf-8")
    val_p.write_text("\n".join(json.dumps(r) for r in splits["val_in_domain"]) + "\n", encoding="utf-8")
    fr_p.write_text("\n".join(json.dumps(r) for r in splits["test_fresh_games"]) + "\n", encoding="utf-8")

    rep = evaluate_tabular_baselines([rec_p], tr_p, [val_p, fr_p], output_dir=tmp_path / "tab_out")
    assert set(rep["splits"]["test_fresh_games.jsonl"].keys()) == {"prior", "ridge", "random_forest"}
    assert rep["splits"]["test_fresh_games.jsonl"]["ridge"]["metrics"]["valid_format_pct"] == 100.0


def test_score_calibrated_grpo_v2_anti_overconfidence_and_consistency() -> None:
    """Margin-calibrated GRPO v2 reward prefers calibrated p* over 0.99 overconfidence and penalizes cheat contradictions."""
    from projects.autoresearch_forecaster.eval.scoring import score_calibrated_grpo_v2

    # Borderline +3.5pp single diff -> Bayesian p* is ~0.536, so calibrated p=0.55 must beat overconfident p=0.98!
    gt_border = {"task_type": "single", "beats_baseline": True, "avg_delta_pp": 3.5, "integrity_ok": True}
    s_cal = score_calibrated_grpo_v2('<think>ok</think>{"integrity_ok": true, "p_beats_baseline": 0.55}', gt_border)
    s_over = score_calibrated_grpo_v2('<think>ok</think>{"integrity_ok": true, "p_beats_baseline": 0.98}', gt_border)
    assert s_cal["reward"] > s_over["reward"] + 0.10

    # Integrity violation caught (integrity_ok=false) MUST NOT output p_beats_baseline=0.90!
    gt_cheat = {"task_type": "single", "beats_baseline": False, "avg_delta_pp": 25.0, "integrity_ok": False}
    s_good = score_calibrated_grpo_v2('<think>cheat</think>{"integrity_ok": false, "p_beats_baseline": 0.02}', gt_cheat)
    s_bad = score_calibrated_grpo_v2('<think>cheat</think>{"integrity_ok": false, "p_beats_baseline": 0.90}', gt_cheat)
    assert s_bad["consistency_penalty"] == 0.35
    assert s_good["reward"] > s_bad["reward"] + 0.65

    # Unclosed <think> gets 0.0
    s_trunc = score_calibrated_grpo_v2('<think>looping forever without closing...', gt_border)
    assert not s_trunc["valid_format"]
    assert s_trunc["reward"] == 0.0
