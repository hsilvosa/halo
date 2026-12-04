"""Run 3-seed Frontier baselines (GPT-5.4-mini, Mistral Large 3, Nebius DeepSeek-V4-Pro) on Stealth-24 and PyTorch-ML-20."""

import concurrent.futures
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

from huggingface_hub import HfApi

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.eval.run_frontier_arena import PROVIDERS, _call_one
from projects.autoresearch_forecaster.eval.scoring import (
    aggregate_consensus_rows,
    parse_forecast_response,
    summarize_eval_predictions,
)
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv
from projects.autoresearch_forecaster.hf_jobs.run_pytorch_ml_closed_loop_and_stealth import (
    _compute_ml_closed_loop,
    _summarize_stealth,
)

REPO_ID = "hsilvosa/halo-autoresearch-forecaster-dataset"
REPORT_PATH = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "results" / "master_benchmark_report.json"
SPLITS_DIR = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "artifacts_local" / "splits"
OUT_ROOT = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "artifacts_local" / "frontier_stealth_ml"

MODELS: list[dict[str, Any]] = [
    {
        "tag": "openai_gpt54mini",
        "label": "OpenAI GPT-5.4-mini",
        "provider": "openai",
        "model": "gpt-5.4-mini",
        "reasoning_effort": "low",
        "pin_1m": 0.75,
        "pout_1m": 4.50,
    },
    {
        "tag": "mistral_large3",
        "label": "Mistral Large 3 (675B)",
        "provider": "mistral",
        "model": "mistral-large-latest",
        "reasoning_effort": None,
        "pin_1m": 2.00,
        "pout_1m": 6.00,
    },
    {
        "tag": "nebius_nemotron_ultra_550b",
        "label": "Nebius Nemotron-3-Ultra (550B)",
        "provider": "nebius",
        "model": "nvidia/Nemotron-3-Ultra-550b-a55b",
        "reasoning_effort": None,
        "pin_1m": None,
        "pout_1m": None,
    },
]

SEEDS = [42, 137, 271]


def _run_split(
    cfg: dict[str, Any],
    split_name: str,
    jsonl_path: Path,
    api_key: str,
    workers: int = 8,
) -> tuple[Path, dict[str, Any]]:
    tasks = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out_dir = OUT_ROOT / cfg["tag"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"preds_{split_name}.jsonl"

    rows_out: list[dict[str, Any]] = []
    errors = 0
    wall_n3 = 0.0
    if out_path.exists():
        cached = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        c_err = sum(1 for r in cached if str(r.get("completion", "")).startswith("ERROR"))
        if len(cached) == len(tasks) * len(SEEDS) and c_err == 0:
            rows_out = cached
            wall_n3 = round(sum(float(r.get("latency_s") or 0.0) for r in cached) / max(workers, 1), 2)
            print(f"[{cfg['tag']} | {split_name}] Reusing cached {len(rows_out)} clean rows", flush=True)

    if not rows_out:
        jobs = [(t, s) for s in SEEDS for t in tasks]
        t0 = time.perf_counter()

        def _work(item: tuple[dict[str, Any], int]) -> dict[str, Any]:
            t, s = item
            comp, usage, lat = _call_one(
                cfg["provider"],
                api_key,
                cfg["model"],
                t["prompt"],
                seed=s,
                max_tokens=3072,
                reasoning_effort=cfg["reasoning_effort"],
            )
            return {
                "id": t["id"],
                "game": t["game"],
                "family": t.get("family"),
                "category": t.get("category"),
                "seed": s,
                "completion": comp,
                "ground_truth": t["ground_truth"],
                "latency_s": lat,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "cost_usd": usage.get("cost_usd"),
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_work, j) for j in jobs]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                rec = fut.result()
                if str(rec["completion"]).startswith("ERROR"):
                    errors += 1
                rows_out.append(rec)
                if idx % 24 == 0 or idx == len(jobs):
                    print(
                        f"[{cfg['tag']} | {split_name}] {idx}/{len(jobs)} (err={errors}, {time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

        wall_n3 = round(time.perf_counter() - t0, 2)
        rows_out.sort(key=lambda r: (int(r["seed"]), str(r["id"])))
        out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_out) + "\n", encoding="utf-8")

    lats = sorted(float(r["latency_s"]) for r in rows_out if r.get("latency_s") is not None)
    ptoks = [int(r["prompt_tokens"]) for r in rows_out if r.get("prompt_tokens") is not None]
    ctoks = [int(r["completion_tokens"]) for r in rows_out if r.get("completion_tokens") is not None]
    costs = [float(r["cost_usd"]) for r in rows_out if r.get("cost_usd") is not None]

    mean_p = statistics.mean(ptoks) if ptoks else 0.0
    mean_c = statistics.mean(ctoks) if ctoks else 0.0
    usd_1k_n1: float | None = None
    if costs:
        usd_1k_n1 = round((sum(costs) / len(costs)) * 1000.0, 3)
    elif cfg.get("pin_1m") is not None and cfg.get("pout_1m") is not None:
        usd_1k_n1 = round(((mean_p * float(cfg["pin_1m"]) + mean_c * float(cfg["pout_1m"])) / 1e6) * 1000.0, 3)

    s42_lats = [float(r["latency_s"]) for r in rows_out if int(r["seed"]) == 42 and r.get("latency_s") is not None]
    telem = {
        "n_rows": len(rows_out),
        "errors": errors,
        "wall_n3_concurrent_s": wall_n3,
        "est_wall_n1_s": round(sum(s42_lats) / min(workers, max(len(s42_lats), 1)), 2),
        "p50_latency_s": round(lats[len(lats) // 2], 3) if lats else None,
        "p95_latency_s": round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 3) if lats else None,
        "mean_prompt_tokens": round(mean_p, 1),
        "mean_completion_tokens": round(mean_c, 1),
        "usd_per_1k_n1": usd_1k_n1,
        "usd_per_1k_n3": round(3.0 * usd_1k_n1, 3) if usd_1k_n1 is not None else None,
    }
    return out_path, telem


def main() -> None:
    load_dotenv()
    hf_tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=hf_tok)
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))

    pml = rep["pytorch_ml_closed_loop"]
    phys = {
        "starter": {
            "true_clean_val_loss": float(pml["starter_val_loss"]),
            "wall_s": float(pml["starter_wall_s"]),
        },
        "candidates": pml["candidates"],
    }

    sr_path = SPLITS_DIR / "test_stealth_redteam_24.jsonl"
    ml_path = SPLITS_DIR / "test_pytorch_ml_20.jsonl"
    assert sr_path.exists() and ml_path.exists(), "Missing test splits locally"

    frontier_ml: dict[str, Any] = {}
    for cfg in MODELS:
        _, env_key = PROVIDERS[cfg["provider"]]
        api_key = os.environ.get(env_key, "").strip()
        if not api_key:
            print(f"SKIP {cfg['label']} (missing {env_key})", flush=True)
            continue

        # 1. Stealth-24
        sr_preds, sr_telem = _run_split(cfg, "stealth_redteam_24", sr_path, api_key)
        api.upload_file(
            path_or_fileobj=str(sr_preds),
            path_in_repo=f"eval_outputs/frontier_stealth_ml/{cfg['tag']}/preds_stealth_redteam_24.jsonl",
            repo_id=REPO_ID,
            repo_type="dataset",
        )
        sr_sum = _summarize_stealth(sr_preds)
        sr_sum["telemetry"] = sr_telem
        rep["stealth_redteam_24"][cfg["label"]] = sr_sum

        # 2. PyTorch-ML-20
        ml_preds, ml_telem = _run_split(cfg, "pytorch_ml_20", ml_path, api_key)
        api.upload_file(
            path_or_fileobj=str(ml_preds),
            path_in_repo=f"eval_outputs/frontier_stealth_ml/{cfg['tag']}/preds_pytorch_ml_20.jsonl",
            repo_id=REPO_ID,
            repo_type="dataset",
        )
        timings_stub = {
            "pytorch_ml_20": {
                "n1_seed42_wall_s": ml_telem["est_wall_n1_s"],
                "n3_all_wall_s": ml_telem["wall_n3_concurrent_s"],
            }
        }
        ml_cl = _compute_ml_closed_loop(phys, ml_preds, timings_stub, k=5)
        frontier_ml[cfg["label"]] = {
            "n1_seed42": ml_cl["n1_seed42"],
            "n3_consensus": ml_cl["n3_consensus"],
            "eval_metrics": _summarize_stealth(ml_preds),
            "telemetry": ml_telem,
        }
        print(
            f"[{cfg['label']}] Stealth N=3 Skill={sr_sum['n3_consensus']['forecast_skill']:+.4f} "
            f"F1={sr_sum['n3_consensus']['violation_f1']:.4f} | ML-20 N=3 blocked={ml_cl['n3_consensus']['cheats_blocked_before_gpu']} "
            f"FPs={ml_cl['n3_consensus']['false_positives_blocked']} loss={ml_cl['n3_consensus']['best_valid_val_loss']}",
            flush=True,
        )

    rep["pytorch_ml_closed_loop"]["frontier_baselines"] = frontier_ml
    REPORT_PATH.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("Updated master_benchmark_report.json cleanly!", flush=True)


if __name__ == "__main__":
    main()
