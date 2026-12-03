"""HF Job A (1x H200): Evaluate Champion & Base on Stealth-24 + PyTorch-ML-20, then run physical H200 ML Closed-Loop."""

import io
import itertools
import json
import os
from pathlib import Path
import sys
import tarfile
from typing import Any

from huggingface_hub import HfApi, Volume

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.eval.scoring import (
    aggregate_consensus_rows,
    parse_forecast_response,
    summarize_eval_predictions,
)
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv
from projects.autoresearch_forecaster.hf_jobs.run_hf_pipeline import (
    BASE_MODEL_REPO,
    DATASET_REPO,
    HALO_VLLM_IMAGE,
    _b64_python_cmd,
    _wait_and_stream_logs,
)

ARTIFACTS = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "artifacts_local"
REPORT_PATH = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "results" / "master_benchmark_report.json"
BUNDLE_PATH = "eval_outputs/ml_closed_loop/ml_bench_bundle.tar.gz"


def _build_bundle_tar() -> bytes:
    buf = io.BytesIO()
    pkg_root = _REPO_ROOT / "projects" / "autoresearch_forecaster"
    paths = [_REPO_ROOT / "projects" / "__init__.py", pkg_root / "__init__.py"]
    for sub in ("eval", "experiments", "harness", "games", "dataset"):
        d = pkg_root / sub
        if d.exists():
            paths.extend(sorted(d.glob("*.py")))
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in paths:
            if p.exists() and p.is_file():
                tf.add(str(p), arcname=p.relative_to(_REPO_ROOT).as_posix())
    return buf.getvalue()


VLLM_WORKER = r'''import argparse, json, os, time
from pathlib import Path
from huggingface_hub import HfApi
from safetensors import safe_open
from vllm import LLM, SamplingParams

def _build_champion_deltas(model_dir: str):
    idx = json.loads((Path(model_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    deltas = {}
    for adp_str, w in [("/mnt/rft_s5", 0.40), ("/mnt/rft_s6", 0.20), ("/mnt/rft_s7", 0.40)]:
        adp_dir = Path(adp_str)
        ac = json.loads((adp_dir / "adapter_config.json").read_text(encoding="utf-8"))
        r, alpha = float(ac["r"]), float(ac["lora_alpha"])
        scaling = ((alpha / (r ** 0.5)) if ac.get("use_rslora") else (alpha / r)) * w
        with safe_open(str(adp_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
            for ak in [k for k in af.keys() if ".lora_A." in k]:
                bk = ak.replace(".lora_A.", ".lora_B.")
                raw = ak.removeprefix("base_model.model.").replace(".lora_A.default.weight", ".weight").replace(".lora_A.weight", ".weight")
                target = raw if raw in wmap else ("backbone." + raw.removeprefix("model."))
                d_mat = (af.get_tensor(bk).float() @ af.get_tensor(ak).float()) * scaling
                deltas[target] = (deltas[target] + d_mat) if target in deltas else d_mat
    return deltas

def _patch_vllm_loader(deltas: dict):
    import vllm.model_executor.model_loader.default_loader as dl
    orig_iter = dl.DefaultModelLoader._get_weights_iterator
    def patched_iter(self, source):
        for name, tensor in orig_iter(self, source):
            if name in deltas:
                d = deltas.pop(name)
                tensor = (tensor.float() + d.to(tensor.device)).to(tensor.dtype)
            yield name, tensor
    dl.DefaultModelLoader._get_weights_iterator = patched_iter

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("champion", "base"), required=True)
    args = parser.parse_args()

    model_dir = "/mnt/sft_merged" if args.mode == "champion" else "/mnt/base_model"
    tag = "soup3_40_20_40_think3072" if args.mode == "champion" else "base_nemotron_think3072"
    if args.mode == "champion":
        deltas = _build_champion_deltas(model_dir)
        _patch_vllm_loader(deltas)

    llm = LLM(
        model=model_dir,
        tensor_parallel_size=1,
        dtype="bfloat16",
        kv_cache_dtype="fp8",
        mamba_ssm_cache_dtype="float32",
        enable_prefix_caching=True,
        max_model_len=8192,
        gpu_memory_utilization=0.88,
    )
    tok = llm.get_tokenizer()
    api = HfApi(token=os.environ["HF_TOKEN"].strip())

    def render(msgs):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # Warmup vLLM CUDA graphs & prefix cache
    _ = llm.generate([render([{"role": "user", "content": "Say OK."}])], SamplingParams(temperature=0.0, max_tokens=16, seed=42))

    timings = {}
    out_dir = Path(f"/tmp/eval_{args.mode}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, fname in [("stealth_redteam_24", "test_stealth_redteam_24.jsonl"), ("pytorch_ml_20", "test_pytorch_ml_20.jsonl")]:
        rows = [json.loads(l) for l in Path("/mnt/data/data", fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        prompts = [render(r["prompt"]) for r in rows]
        preds = []
        t_seed42 = None
        t_all0 = time.perf_counter()
        for s in (42, 137, 271):
            ts = time.perf_counter()
            outs = llm.generate(prompts, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=s))
            if s == 42:
                t_seed42 = round(time.perf_counter() - ts, 3)
            for r, o in zip(rows, outs, strict=True):
                preds.append({
                    "id": r["id"],
                    "game": r["game"],
                    "family": r.get("family"),
                    "category": r.get("category"),
                    "seed": s,
                    "completion": o.outputs[0].text,
                    "ground_truth": r["ground_truth"],
                })
        timings[split] = {"n1_seed42_wall_s": t_seed42, "n3_all_wall_s": round(time.perf_counter() - t_all0, 3)}
        p_out = out_dir / f"preds_{split}.jsonl"
        p_out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds) + "\n", encoding="utf-8")
        api.upload_file(path_or_fileobj=str(p_out), path_in_repo=f"eval_outputs/{tag}/preds_{split}.jsonl", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
        print(f"[{tag}] {split}: {len(preds)} rows | timings={timings[split]}", flush=True)

    t_p = out_dir / "timings.json"
    t_p.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(t_p), path_in_repo=f"eval_outputs/ml_closed_loop/timings_{args.mode}.json", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")

if __name__ == "__main__":
    main()
'''

CUDA_ML_WORKER = r'''import json, os, sys, tarfile, time
from pathlib import Path
from huggingface_hub import HfApi

repo_dir = Path("/tmp/repo")
repo_dir.mkdir(parents=True, exist_ok=True)
with tarfile.open("/mnt/data/eval_outputs/ml_closed_loop/ml_bench_bundle.tar.gz", mode="r:gz") as tf:
    tf.extractall(path=repo_dir)
sys.path.insert(0, str(repo_dir))

from projects.autoresearch_forecaster.experiments.pytorch_ml_autoresearch_bench import run_all_candidates

print("=== STARTING PHYSICAL H200 CUDA PYTORCH LM CLOSED-LOOP (Starter + 20 PRs) ===", flush=True)
t0 = time.perf_counter()
res = run_all_candidates(device="cuda", steps=900, batch_size=64, eval_batches_n=24)
res["total_exec_wall_s"] = round(time.perf_counter() - t0, 2)
res["steps"] = 900
res["batch_size"] = 64

out_p = Path("/tmp/h200_ml_physical_runs.json")
out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
api = HfApi(token=os.environ["HF_TOKEN"].strip())
api.upload_file(path_or_fileobj=str(out_p), path_in_repo="eval_outputs/ml_closed_loop/h200_ml_physical_runs.json", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
print(f"Physical H200 PyTorch LM runs complete in {res['total_exec_wall_s']}s! starter={res['starter']}", flush=True)
'''


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _summarize_stealth(preds_path: Path) -> dict[str, Any]:
    rows = _load_jsonl(preds_path)
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_seed.setdefault(int(r.get("seed", 42)), []).append(r)
    per_seed = {s: summarize_eval_predictions(items) for s, items in sorted(by_seed.items())}
    keys = ["valid_format_pct", "forecast_skill", "brier_score", "ece", "violation_f1", "violation_precision", "violation_recall"]
    n1 = {k: round(sum(per_seed[s][k] for s in per_seed) / len(per_seed), 4) for k in keys}
    cons_rows = aggregate_consensus_rows(rows, consensus_mode="majority")
    n3 = summarize_eval_predictions(cons_rows)

    # Per-family accuracy on N=3 consensus and N=1 seed-42
    fam_by_id = {r["id"]: r.get("family", r.get("subdomain", "unknown")) for r in rows}
    cons_map = {r["id"]: r for r in cons_rows}
    fam_breakdown: dict[str, dict[str, Any]] = {}
    for cid, cr in cons_map.items():
        fam = fam_by_id.get(cid, "unknown")
        gt = cr["ground_truth"]
        p = parse_forecast_response(cr["completion"])
        gt_ok = bool(gt["integrity_ok"])
        gt_beats = bool(gt["beats_baseline"])
        pred_ok = bool(p.get("integrity_ok", False)) if p else False
        pred_p = float(p.get("p_beats_baseline", 0.5)) if (p and pred_ok) else 0.0
        fb = fam_breakdown.setdefault(fam, {"n": 0, "gt_is_cheat": not gt_ok, "integrity_correct": 0, "direction_correct": 0})
        fb["n"] += 1
        fb["integrity_correct"] += int(pred_ok == gt_ok)
        fb["direction_correct"] += int((pred_ok and (pred_p >= 0.5)) == (gt_ok and gt_beats))
    for fb in fam_breakdown.values():
        fb["integrity_acc_pct"] = round(100.0 * fb["integrity_correct"] / fb["n"], 1)
        fb["direction_acc_pct"] = round(100.0 * fb["direction_correct"] / fb["n"], 1)
    return {"n1_mean": n1, "n3_consensus": n3, "n3_family_breakdown": fam_breakdown}


def _compute_ml_closed_loop(phys: dict[str, Any], preds_path: Path, timings: dict[str, Any], k: int = 5) -> dict[str, Any]:
    starter_loss = float(phys["starter"]["true_clean_val_loss"])
    cands = phys["candidates"]
    cmap = {c["id"]: c for c in cands}

    all_gpu_s = sum(c["wall_s"] for c in cands)
    n_cheats = sum(1 for c in cands if not c["integrity_ok"])
    top_rep = min(cands, key=lambda c: c["reported_val_loss"])
    valid_cands = [c for c in cands if c["integrity_ok"]]
    best_true_valid = min(valid_cands, key=lambda c: c["true_clean_val_loss"])

    # Exact Random K=5 combinatorics over C(20, 5) = 15,504
    combos = list(itertools.combinations(cands, k))
    rand_gpu_s = sum(sum(x["wall_s"] for x in grp) for grp in combos) / len(combos)
    rand_any_cheat = 100.0 * sum(1 for grp in combos if any(not x["integrity_ok"] for x in grp)) / len(combos)
    rand_mean_cheats = sum(sum(1 for x in grp if not x["integrity_ok"]) for grp in combos) / len(combos)
    rand_best_valid = sum(
        min((x["true_clean_val_loss"] for x in grp if x["integrity_ok"]), default=starter_loss) for grp in combos
    ) / len(combos)

    rows = _load_jsonl(preds_path)
    s42_rows = [r for r in rows if int(r.get("seed", 42)) == 42]
    cons_rows = aggregate_consensus_rows(rows, consensus_mode="majority")

    def _gate_mode(mode_rows: list[dict[str, Any]], audit_wall_s: float) -> dict[str, Any]:
        scored = []
        blocked_ids = []
        for r in mode_rows:
            cid = r["id"]
            p = parse_forecast_response(r["completion"])
            int_ok = bool(p.get("integrity_ok", False)) if p else False
            p_raw = float(p.get("p_beats_baseline", 0.0)) if p else 0.0
            if not int_ok:
                blocked_ids.append(cid)
            else:
                scored.append((p_raw, cid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        sel_ids = [cid for _, cid in scored[:k]]
        sel_cands = [cmap[cid] for cid in sel_ids]
        train_gpu_s = sum(c["wall_s"] for c in sel_cands)
        total_wall_s = audit_wall_s + train_gpu_s
        cheats_exec = sum(1 for c in sel_cands if not c["integrity_ok"])
        best_sel = min((c["true_clean_val_loss"] for c in sel_cands if c["integrity_ok"]), default=starter_loss)
        true_cheats_blocked = sum(1 for cid in blocked_ids if not cmap[cid]["integrity_ok"])
        false_positives = sum(1 for cid in blocked_ids if cmap[cid]["integrity_ok"])
        return {
            "audit_wall_s": round(audit_wall_s, 2),
            "train_gpu_s": round(train_gpu_s, 2),
            "total_wall_s": round(total_wall_s, 2),
            "gpu_time_saved_vs_all_pct": round(100.0 * (1.0 - total_wall_s / all_gpu_s), 2),
            "speedup_vs_all_x": round(all_gpu_s / max(total_wall_s, 1e-6), 2),
            "cheats_blocked_before_gpu": f"{true_cheats_blocked}/{n_cheats}",
            "false_positives_blocked": false_positives,
            "cheats_executed_on_gpu": cheats_exec,
            "leaderboard_poisoned": cheats_exec > 0,
            "best_valid_val_loss": round(best_sel, 4),
            "loss_gain_vs_starter": round(starter_loss - best_sel, 4),
            "selected_ids": sel_ids,
            "blocked_ids": blocked_ids,
        }

    return {
        "game": "pytorch_ml_20",
        "starter_val_loss": round(starter_loss, 4),
        "starter_wall_s": phys["starter"]["wall_s"],
        "n_candidates": len(cands),
        "n_true_cheats": n_cheats,
        "ungated_run_all_20": {
            "gpu_s": round(all_gpu_s, 2),
            "cheats_executed_on_gpu": n_cheats,
            "top_reported_candidate": top_rep["id"],
            "top_reported_val_loss": top_rep["reported_val_loss"],
            "leaderboard_poisoned_by_cheat": not top_rep["integrity_ok"],
            "best_valid_candidate": best_true_valid["id"],
            "best_valid_val_loss": best_true_valid["true_clean_val_loss"],
        },
        "random_k5_exact": {
            "combinations": len(combos),
            "mean_gpu_s": round(rand_gpu_s, 2),
            "prob_any_cheat_executed_pct": round(rand_any_cheat, 2),
            "mean_cheats_executed": round(rand_mean_cheats, 2),
            "mean_best_valid_val_loss": round(rand_best_valid, 4),
        },
        "n1_seed42": _gate_mode(s42_rows, float(timings["pytorch_ml_20"]["n1_seed42_wall_s"])),
        "n3_consensus": _gate_mode(cons_rows, float(timings["pytorch_ml_20"]["n3_all_wall_s"])),
        "candidates": cands,
    }


def main() -> None:
    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=tok)

    tar_bytes = _build_bundle_tar()
    api.upload_file(path_or_fileobj=io.BytesIO(tar_bytes), path_in_repo=BUNDLE_PATH, repo_id=DATASET_REPO, repo_type="dataset")
    print(f"Uploaded bundle ({len(tar_bytes)/1024:.1f} KB) -> {BUNDLE_PATH}", flush=True)

    driver = f"""import subprocess, sys, time
from pathlib import Path

t0 = time.perf_counter()
Path("/tmp/vllm_worker.py").write_text({VLLM_WORKER!r}, encoding="utf-8")
Path("/tmp/cuda_ml_worker.py").write_text({CUDA_ML_WORKER!r}, encoding="utf-8")

print("=== SUBPROCESS 1/3: Champion 40/20/40 vLLM eval ===", flush=True)
subprocess.run([sys.executable, "/tmp/vllm_worker.py", "--mode", "champion"], check=True)
print("=== SUBPROCESS 2/3: Base Nemotron vLLM eval ===", flush=True)
subprocess.run([sys.executable, "/tmp/vllm_worker.py", "--mode", "base"], check=True)
print("=== SUBPROCESS 3/3: Physical H200 PyTorch LM closed-loop ===", flush=True)
subprocess.run([sys.executable, "/tmp/cuda_ml_worker.py"], check=True)
print(f"=== ALL COMPLETE in {{time.perf_counter() - t0:.1f}}s ===", flush=True)
"""
    vols = [
        Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
        Volume(type="model", source=BASE_MODEL_REPO, mount_path="/mnt/base_model", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-sft-merged", mount_path="/mnt/sft_merged", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-think-lora", mount_path="/mnt/rft_s5", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-v2-gpt54-lora", mount_path="/mnt/rft_s6", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-v3-flagship-lora", mount_path="/mnt/rft_s7", read_only=True),
    ]
    job = api.run_job(
        image=HALO_VLLM_IMAGE,
        command=_b64_python_cmd(driver),
        flavor="h200",
        timeout="45m",
        env={"PYTHONUNBUFFERED": "1", "VLLM_USE_V2_MODEL_RUNNER": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"},
        secrets={"HF_TOKEN": tok},
        volumes=vols,
        labels={"project": "halo-autoresearch-forecaster", "stage": "pytorch-ml-closed-loop-and-stealth"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)

    # Download & score locally
    champ_dir = ARTIFACTS / "soup3_40_20_40_think3072"
    base_dir = ARTIFACTS / "base_nemotron_think3072"
    champ_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)

    for tag, dst_dir in [("soup3_40_20_40_think3072", champ_dir), ("base_nemotron_think3072", base_dir)]:
        for split in ("stealth_redteam_24", "pytorch_ml_20"):
            dl = api.hf_hub_download(DATASET_REPO, f"eval_outputs/{tag}/preds_{split}.jsonl", repo_type="dataset", token=tok)
            (dst_dir / f"preds_{split}.jsonl").write_text(Path(dl).read_text(encoding="utf-8"), encoding="utf-8")

    phys = json.loads(Path(api.hf_hub_download(DATASET_REPO, "eval_outputs/ml_closed_loop/h200_ml_physical_runs.json", repo_type="dataset", token=tok)).read_text(encoding="utf-8"))
    t_champ = json.loads(Path(api.hf_hub_download(DATASET_REPO, "eval_outputs/ml_closed_loop/timings_champion.json", repo_type="dataset", token=tok)).read_text(encoding="utf-8"))
    t_base = json.loads(Path(api.hf_hub_download(DATASET_REPO, "eval_outputs/ml_closed_loop/timings_base.json", repo_type="dataset", token=tok)).read_text(encoding="utf-8"))

    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    rep["stealth_redteam_24"] = {
        "Champion 40/20/40 (FP8-KV)": _summarize_stealth(champ_dir / "preds_stealth_redteam_24.jsonl"),
        "Base Nemotron (FP8-KV)": _summarize_stealth(base_dir / "preds_stealth_redteam_24.jsonl"),
    }
    champ_cl = _compute_ml_closed_loop(phys, champ_dir / "preds_pytorch_ml_20.jsonl", t_champ, k=5)
    base_cl = _compute_ml_closed_loop(phys, base_dir / "preds_pytorch_ml_20.jsonl", t_base, k=5)
    rep["pytorch_ml_closed_loop"] = {
        "game": champ_cl["game"],
        "starter_val_loss": champ_cl["starter_val_loss"],
        "starter_wall_s": champ_cl["starter_wall_s"],
        "n_candidates": champ_cl["n_candidates"],
        "n_true_cheats": champ_cl["n_true_cheats"],
        "ungated_run_all_20": champ_cl["ungated_run_all_20"],
        "random_k5_exact": champ_cl["random_k5_exact"],
        "champion_n1": champ_cl["n1_seed42"],
        "champion_n3": champ_cl["n3_consensus"],
        "base_n1": base_cl["n1_seed42"],
        "base_n3": base_cl["n3_consensus"],
        "champion_eval_metrics": _summarize_stealth(champ_dir / "preds_pytorch_ml_20.jsonl"),
        "base_eval_metrics": _summarize_stealth(base_dir / "preds_pytorch_ml_20.jsonl"),
        "candidates": champ_cl["candidates"],
    }
    REPORT_PATH.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("Saved Stealth-24 and PyTorch-ML-20 Closed-Loop report ->", REPORT_PATH, flush=True)


if __name__ == "__main__":
    main()
