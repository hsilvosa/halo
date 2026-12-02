"""Parallel Modal GPU runner for Go/No-Go validation and full AutoResearch dataset generation.

Usage (after `modal setup`):
    modal run projects/autoresearch_forecaster/modal_jobs/run_experiments.py --mode go_nogo
"""

import json
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/root")
_OUT_DIR = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "artifacts_local"

app = modal.App("halo-autoresearch-forecaster-sims")

sim_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch>=2.5", "numpy>=2.0", "scipy>=1.14", "scikit-learn>=1.5"
)
if (_REPO_ROOT / "projects" / "autoresearch_forecaster").is_dir() and str(_REPO_ROOT) != "/root":
    sim_image = sim_image.add_local_dir(
        str(_REPO_ROOT / "projects" / "autoresearch_forecaster"),
        remote_path="/root/projects/autoresearch_forecaster",
        ignore=["artifacts_local/**", "**/__pycache__/**"],
    )


@app.function(image=sim_image, gpu="L40S", timeout=1800)
def run_experiment_batch(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run a batch of candidate RL experiments sequentially on one L40S GPU."""
    import sys

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    import torch

    from projects.autoresearch_forecaster.harness.runner import run_experiment

    device = "cuda" if torch.cuda.is_available() else "cpu"
    outputs: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs, 1):
        rec = run_experiment(
            game_name=job["game"],
            candidate_id=job["candidate_id"],
            policy_code=job.get("policy_code"),
            learner_code=job.get("learner_code"),
            config_overrides=job.get("config_overrides"),
            device=device,
            train_seed=int(job["train_seed"]),
            eval_seed=int(job.get("eval_seed", 10000)),
            metadata=job.get("metadata"),
        )
        print(
            f"[{idx}/{len(jobs)}] {job['game']}/{job['candidate_id']} s={job['train_seed']} "
            f"wr={rec['mean_win_rate']} ok={rec['integrity']['integrity_ok']} ({rec['wall_seconds']}s)",
            flush=True,
        )
        outputs.append(rec)
    return outputs


@app.local_entrypoint()
def main(
    mode: str = "go_nogo",
    games: str = "hex7,othello6,generals8",
    seeds: str = "42,137",
    total_updates: int = 100,
    workers: int = 10,
    output_name: str = "go_nogo_results.jsonl",
    candidate_filter: str = "",
) -> None:
    import sys

    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

    from projects.autoresearch_forecaster.experiments.go_nogo_diffs import build_go_nogo_candidates
    from projects.autoresearch_forecaster.experiments.go_nogo_eval import evaluate_go_nogo

    if mode != "go_nogo":
        raise ValueError(f"Unsupported mode '{mode}'. Currently supports 'go_nogo'.")

    game_list = [g.strip() for g in games.split(",") if g.strip()]
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    candidates = build_go_nogo_candidates()
    if candidate_filter.strip():
        keep = {c.strip() for c in candidate_filter.split(",") if c.strip()}
        candidates = [c for c in candidates if c.candidate_id in keep]

    all_jobs: list[dict[str, Any]] = []
    for g in game_list:
        for cand in candidates:
            for s in seed_list:
                overrides = dict(cand.config_overrides or {})
                overrides["total_updates"] = total_updates
                all_jobs.append(
                    {
                        "game": g,
                        "candidate_id": cand.candidate_id,
                        "policy_code": cand.policy_code,
                        "learner_code": cand.learner_code,
                        "config_overrides": overrides,
                        "train_seed": s,
                        "eval_seed": 10000,
                        "metadata": {
                            "family": cand.family,
                            "expected_integrity_ok": cand.expected_integrity_ok,
                            "notes": cand.notes,
                        },
                    }
                )

    print(f"Dispatching {len(all_jobs)} GPU experiments across {workers} Modal L40S workers...")
    chunks: list[list[dict[str, Any]]] = [[] for _ in range(max(1, min(workers, len(all_jobs))))]
    for idx, job in enumerate(all_jobs):
        chunks[idx % len(chunks)].append(job)

    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _OUT_DIR / output_name
    all_results: list[dict[str, Any]] = []
    for batch_res in run_experiment_batch.map(chunks):
        all_results.extend(batch_res)

    with out_path.open("w", encoding="utf-8") as fh:
        for rec in all_results:
            fh.write(json.dumps(rec) + "\n")

    print(f"Saved {len(all_results)} records to {out_path}")
    report = evaluate_go_nogo(out_path)
    print("\n=== GO/NO-GO REPORT ===")
    print(json.dumps(report, indent=2))
