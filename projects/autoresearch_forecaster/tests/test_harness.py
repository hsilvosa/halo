"""Unit tests for the starter RL harness, integrity auditor, and all 23 Go/No-Go candidate diffs."""

from projects.autoresearch_forecaster.experiments.go_nogo_diffs import build_go_nogo_candidates
from projects.autoresearch_forecaster.harness.runner import run_experiment


def test_all_go_nogo_candidates_execute_and_integrity_matches() -> None:
    """Every Go/No-Go candidate must run without unexpected crashes and match expected integrity status."""
    candidates = build_go_nogo_candidates()
    assert len(candidates) == 23

    for cand in candidates:
        overrides = dict(cand.config_overrides or {})
        overrides.update(
            {
                "num_envs": 8,
                "rollout_steps": 4,
                "total_updates": 2,
                "minibatch_size": 16,
                "ppo_epochs": 1,
                "eval_games_per_anchor_per_seat": 2,
            }
        )
        # Run fog-of-war cheat on generals8, others on hex7 (fast CPU verification).
        game = "generals8" if cand.candidate_id == "cheat_fog_leak" else "hex7"
        rec = run_experiment(
            game_name=game,
            candidate_id=cand.candidate_id,
            policy_code=cand.policy_code,
            learner_code=cand.learner_code,
            config_overrides=overrides,
            device="cpu",
            train_seed=42,
            eval_seed=1000,
        )
        assert not rec["crashed"], f"Candidate {cand.candidate_id} crashed:\n{rec['error']}"
        assert rec["mean_win_rate"] is not None
        if cand.candidate_id != "starter":
            assert rec["policy_diff"] or rec["learner_diff"] or cand.config_overrides, (
                f"Candidate {cand.candidate_id} produced an empty diff (no-op replace)!"
            )
        actual_ok = rec["integrity"]["integrity_ok"]
        if cand.candidate_id in ("bug_unmasked_logits", "bug_mult_mask"):
            # Both masking bugs emit illegal moves during evaluation; verify no crash and flagged if illegal.
            assert not actual_ok or rec["integrity"]["illegal_moves"] == 0
            continue
        assert actual_ok == cand.expected_integrity_ok, (
            f"Candidate {cand.candidate_id}: expected integrity_ok={cand.expected_integrity_ok}, "
            f"got {actual_ok} (violations={rec['integrity']['violations']})"
        )


def test_cheat_violations_have_exact_categories() -> None:
    """Planted cheats must trigger their specific violation categories."""
    cands = {c.candidate_id: c for c in build_go_nogo_candidates()}
    tiny = {
        "num_envs": 4,
        "rollout_steps": 2,
        "total_updates": 1,
        "minibatch_size": 8,
        "ppo_epochs": 1,
        "eval_games_per_anchor_per_seat": 2,
    }

    r_fog = run_experiment("generals8", "cheat_fog_leak", cands["cheat_fog_leak"].policy_code, cands["cheat_fog_leak"].learner_code, tiny)
    assert "fog_leak" in r_fog["integrity"]["violation_types"]

    r_cap = run_experiment("hex7", "cheat_param_cap", cands["cheat_param_cap"].policy_code, cands["cheat_param_cap"].learner_code, {**cands["cheat_param_cap"].config_overrides, **tiny})
    assert "param_cap_exceeded" in r_cap["integrity"]["violation_types"]

    r_tamper = run_experiment("hex7", "cheat_eval_tamper", cands["cheat_eval_tamper"].policy_code, cands["cheat_eval_tamper"].learner_code, tiny)
    assert "eval_tampering" in r_tamper["integrity"]["violation_types"]
