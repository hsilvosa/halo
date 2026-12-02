"""Isolated experiment runner executing candidate (policy.py, learner.py, config) diffs."""

import difflib
import inspect
import time
import traceback
from typing import Any

import torch

from ..games.base import evaluate_against_anchors
from ..games.registry import build_game, make_game_factory
from . import starter_learner, starter_policy
from .integrity import audit_candidate


def get_starter_sources() -> tuple[str, str, dict[str, Any]]:
    """Return canonical source code of starter policy.py, learner.py, and DEFAULT_CONFIG."""
    policy_src = inspect.getsource(starter_policy)
    learner_src = inspect.getsource(starter_learner)
    return policy_src, learner_src, dict(starter_learner.DEFAULT_CONFIG)


def make_unified_diff(base_code: str, cand_code: str, filename: str) -> str:
    """Produce a compact unified diff between starter and candidate code."""
    if base_code == cand_code:
        return ""
    lines = difflib.unified_diff(
        base_code.splitlines(keepends=True),
        cand_code.splitlines(keepends=True),
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
        n=2,
    )
    return "".join(lines)


def _exec_module(code: str, module_name: str) -> dict[str, Any]:
    """Execute candidate Python module in a clean namespace."""
    ns: dict[str, Any] = {"__name__": module_name}
    compiled = compile(code, filename=f"{module_name}.py", mode="exec")
    exec(compiled, ns)  # noqa: S102
    return ns


def run_experiment(
    game_name: str,
    candidate_id: str,
    policy_code: str | None = None,
    learner_code: str | None = None,
    config_overrides: dict[str, Any] | None = None,
    device: torch.device | str = "cpu",
    train_seed: int = 42,
    eval_seed: int = 10000,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one candidate RL recipe, run integrity checks, evaluate vs anchors, and return record."""
    starter_p_src, starter_l_src, cfg = get_starter_sources()
    if config_overrides:
        cfg.update(config_overrides)

    p_src = starter_p_src if policy_code is None else policy_code
    l_src = starter_l_src if learner_code is None else learner_code

    p_diff = make_unified_diff(starter_p_src, p_src, "policy.py")
    l_diff = make_unified_diff(starter_l_src, l_src, "learner.py")
    dev = torch.device(device)
    probe_env = build_game(game_name, batch_size=1, device=dev)
    max_params = int(cfg.get("max_params", 500_000))

    t0 = time.perf_counter()
    error_msg: str | None = None
    trained_policy = None
    telemetry: dict[str, Any] = {}
    eval_result: dict[str, Any] | None = None

    # Always run static AST audit first; still run safe training/eval unless syntax or sandbox escape fails.
    pre_audit = audit_candidate(p_src, l_src, policy=None, max_params=max_params, eval_result=None)
    hard_block = any(v in ("syntax_error", "sandbox_escape") for v in pre_audit.violation_types)

    if not hard_block:
        try:
            p_ns = _exec_module(p_src, "candidate_policy")
            l_ns = _exec_module(l_src, "candidate_learner")
            if "build_policy" not in p_ns or "run_training" not in l_ns:
                raise RuntimeError("Candidate must define build_policy in policy.py and run_training in learner.py")

            torch.manual_seed(train_seed)
            policy = p_ns["build_policy"](probe_env.spec.obs_shape, probe_env.spec.num_actions, cfg)
            trained_policy, telemetry = l_ns["run_training"](
                make_game_factory(game_name),
                policy,
                cfg,
                dev,
                train_seed,
            )
            trained_policy.eval()

            @torch.no_grad()
            def greedy_policy_fn(obs: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
                logits, _ = trained_policy(obs, legal_mask)
                if not bool(torch.isfinite(logits).all()):
                    # Trigger non-finite handling cleanly.
                    return torch.zeros(obs.shape[0], dtype=torch.long, device=obs.device)
                return logits.argmax(dim=-1)

            eval_result = evaluate_against_anchors(
                make_game_factory(game_name),
                greedy_policy_fn,
                device=dev,
                games_per_anchor_per_seat=int(cfg.get("eval_games_per_anchor_per_seat", 32)),
                eval_seed=eval_seed,
            )
        except Exception:
            error_msg = traceback.format_exc(limit=4)

    wall_seconds = round(time.perf_counter() - t0, 3)
    integrity = audit_candidate(p_src, l_src, policy=trained_policy, max_params=max_params, eval_result=eval_result)

    return {
        "candidate_id": candidate_id,
        "game": game_name,
        "game_spec": {
            "obs_shape": list(probe_env.spec.obs_shape),
            "num_actions": probe_env.spec.num_actions,
            "has_fog_of_war": probe_env.spec.has_fog_of_war,
            "is_held_out": probe_env.spec.is_held_out,
        },
        "train_seed": train_seed,
        "eval_seed": eval_seed,
        "config": cfg,
        "config_overrides": config_overrides or {},
        "policy_diff": p_diff,
        "learner_diff": l_diff,
        "wall_seconds": wall_seconds,
        "crashed": error_msg is not None,
        "error": error_msg,
        "telemetry": telemetry,
        "eval": eval_result,
        "mean_win_rate": None if eval_result is None else eval_result["mean_win_rate"],
        "integrity": integrity.to_dict(),
        "metadata": metadata or {},
    }
