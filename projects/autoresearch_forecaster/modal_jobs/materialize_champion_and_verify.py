"""Block C (Modal H200): Merge winning BF16 Champion to Volume, push private HF repo if quota allows, and verify halo_eval_entrypoint.py."""

import io
import json
import os
from pathlib import Path
import sys
import tarfile
from typing import Any

import modal

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/root")
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

app = modal.App("halo-forecaster-materialize-verify")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0", add_python="3.12")
    .entrypoint([])
    .pip_install("modal>=1.0.0", "typing_extensions>=4.14", "aiohttp>=3.12")
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        }
    )
)

BASE_MODEL_REPO = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
SFT_MERGED_REPO = "hsilvosa/halo-nemotron-forecaster-sft-merged"
CHAMPION_HUB_REPO = "hsilvosa/halo-nemotron-3.5-forecaster-champion"
DATASET_REPO = "hsilvosa/halo-autoresearch-forecaster-dataset"

ADAPTER_REPOS = {
    "s5": ("hsilvosa/halo-nemotron-forecaster-rft-think-lora", "/mnt/halo/checkpoints/rft_s5"),
    "s6": ("hsilvosa/halo-nemotron-forecaster-rft-v2-gpt54-lora", "/mnt/halo/checkpoints/rft_s6"),
    "s7": ("hsilvosa/halo-nemotron-forecaster-rft-v3-flagship-lora", "/mnt/halo/checkpoints/rft_s7"),
    "s8": ("hsilvosa/halo-nemotron-forecaster-rft-v4-stage8-lora", "/mnt/halo/checkpoints/rft_stage8_lora_final"),
}


def _build_code_tar_bytes() -> bytes:
    buf = io.BytesIO()
    pkg = _REPO_ROOT / "projects" / "autoresearch_forecaster"
    paths = [_REPO_ROOT / "projects" / "__init__.py", pkg / "__init__.py", pkg / "cli.py"]
    for sub in ("eval", "experiments", "harness", "games"):
        d = pkg / sub
        if d.exists():
            paths.extend(sorted(d.glob("*.py")))
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in paths:
            if p.exists() and p.is_file():
                tf.add(str(p), arcname=p.relative_to(_REPO_ROOT).as_posix())
    return buf.getvalue()


_WORKER_PY = r'''import argparse, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file
import torch

def merge_soup_bf16(src_dir: Path, dst_dir: Path, adapter_specs: list[tuple[str, float]]) -> dict:
    t0 = time.perf_counter()
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    idx = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    deltas = {}
    counts = {}
    for adp_str, w in adapter_specs:
        adp_dir = Path(adp_str)
        ac = json.loads((adp_dir / "adapter_config.json").read_text(encoding="utf-8"))
        r, alpha = float(ac["r"]), float(ac["lora_alpha"])
        scaling = ((alpha / (r ** 0.5)) if ac.get("use_rslora") else (alpha / r)) * w
        n_loaded = 0
        with safe_open(str(adp_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
            for ak in [k for k in af.keys() if ".lora_A." in k]:
                bk = ak.replace(".lora_A.", ".lora_B.")
                raw = ak.removeprefix("base_model.model.").replace(".lora_A.default.weight", ".weight").replace(".lora_A.weight", ".weight")
                target = raw if raw in wmap else ("backbone." + raw.removeprefix("model."))
                if target not in wmap:
                    raise RuntimeError(f"Unmatched LoRA key: {ak} -> {target}")
                dm = (af.get_tensor(bk).float() @ af.get_tensor(ak).float()) * scaling
                deltas[target] = (deltas[target] + dm) if target in deltas else dm
                n_loaded += 1
        counts[adp_str] = {"weight": w, "tensors": n_loaded}

    total_expected = len(deltas)
    for item in src_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and not item.name.startswith("."):
            shutil.copy2(item, dst_dir / item.name)

    shards = sorted(set(wmap.values()))
    folded = 0
    for si, shard_name in enumerate(shards, 1):
        out_tensors = {}
        with safe_open(str(src_dir / shard_name), framework="pt", device="cpu") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                if k in deltas:
                    d = deltas.pop(k)
                    assert tuple(t.shape) == tuple(d.shape), f"Shape mismatch {k}"
                    out_tensors[k] = (t.float() + d).to(torch.bfloat16)
                    folded += 1
                else:
                    out_tensors[k] = t
        save_file(out_tensors, str(dst_dir / shard_name), metadata={"format": "pt"})
        del out_tensors
    assert not deltas, f"Missed deltas: {list(deltas.keys())[:5]}"
    return {
        "merge_wall_s": round(time.perf_counter() - t0, 1),
        "shards": len(shards),
        "tensors_folded": folded,
        "adapter_specs": counts,
    }

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapters-csv", required=True)
    p.add_argument("--push-private-hub", action="store_true")
    p.add_argument("--kv-dtype", default="auto")
    args = p.parse_args()

    tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=tok)

    # Ensure code bundle extracted
    repo_dir = Path("/tmp/repo")
    if repo_dir.exists():
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open("/mnt/halo/tmp/verify_code_bundle.tar.gz", mode="r:gz") as tf:
        tf.extractall(path=repo_dir)

    # Ensure SFT merged + adapters + Base + Dataset snapshots exist on Volume
    sft_dir = Path("/mnt/halo/models/sft_merged")
    if not (sft_dir / "model.safetensors.index.json").exists():
        snapshot_download("hsilvosa/halo-nemotron-forecaster-sft-merged", local_dir=str(sft_dir), token=tok)
    base_dir = Path("/mnt/halo/models/base_nemotron")
    if not (base_dir / "config.json").exists():
        snapshot_download("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", local_dir=str(base_dir), token=tok)
    data_dir = Path("/mnt/halo/hf_dataset_snap")
    snapshot_download("hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset", allow_patterns=["data/*.jsonl", "data/general_check_prompts.json"], local_dir=str(data_dir), token=tok)

    repo_map = json.loads(os.environ["STAGE_ADAPTER_MAP_JSON"])
    adp_specs = []
    for part in [x.strip() for x in args.adapters_csv.split(",") if x.strip()]:
        key, ws = part.split(":", 1)
        hf_r, loc_d = repo_map[key]
        if not (Path(loc_d) / "adapter_model.safetensors").exists():
            snapshot_download(hf_r, local_dir=loc_d, token=tok)
        adp_specs.append((loc_d, float(ws)))

    champ_dir = Path("/mnt/halo/models/champion_bf16")
    merge_stats = merge_soup_bf16(sft_dir, champ_dir, adp_specs)
    print("Merge stats:", json.dumps(merge_stats, indent=2), flush=True)

    hub_upload = {"attempted": bool(args.push_private_hub), "status": "skipped", "private": True}
    if args.push_private_hub:
        try:
            t_up = time.perf_counter()
            api.create_repo(repo_id="hsilvosa/halo-nemotron-3.5-forecaster-champion", repo_type="model", private=True, exist_ok=True)
            api.upload_folder(folder_path=str(champ_dir), repo_id="hsilvosa/halo-nemotron-3.5-forecaster-champion", repo_type="model")
            hub_upload = {
                "attempted": True,
                "status": "uploaded",
                "repo": "hsilvosa/halo-nemotron-3.5-forecaster-champion",
                "private": True,
                "wall_s": round(time.perf_counter() - t_up, 1),
            }
            print("Uploaded PRIVATE Champion BF16 -> hsilvosa/halo-nemotron-3.5-forecaster-champion!", flush=True)
        except Exception as exc:
            hub_upload = {"attempted": True, "status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}", "private": True}
            print("Private Hub upload note:", json.dumps(hub_upload), flush=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_dir)
    entry = str(repo_dir / "projects" / "autoresearch_forecaster" / "eval" / "halo_eval_entrypoint.py")
    eval_file = str(data_dir / "data" / "test_polytopia7.jsonl")

    def run_entry(model_path: str, out_dir: str, tag: str) -> dict:
        t_s = time.perf_counter()
        cmd = [
            sys.executable, entry,
            "--model", model_path,
            "--eval-dataset", eval_file,
            "--eval-split", "test_polytopia7",
            "--seeds", "42,137,271",
            "--enable-thinking",
            "--max-new-tokens", "3072",
            "--use-vllm",
            "--enable-prefix-caching",
            "--kv-cache-dtype", args.kv_dtype,
            "--run-general-check",
            "--output-dir", out_dir,
        ]
        subprocess.run(cmd, env=env, check=True)
        sm = json.loads((Path(out_dir) / "summary_test_polytopia7.json").read_text(encoding="utf-8"))
        sm["wall_s"] = round(time.perf_counter() - t_s, 1)
        sm["kv_cache_dtype"] = args.kv_dtype
        print(f"[{tag}] {sm['wall_s']}s | N=1={sm['mean_metrics']} | N=3={sm['consensus_n3_metrics']} | gen={sm['general_check']}", flush=True)
        return sm

    champ_sm = run_entry(str(champ_dir), "/mnt/halo/eval_verify/champ", "champion")
    base_sm = run_entry(str(base_dir), "/mnt/halo/eval_verify/base", "base")

    report = {
        "eval_split": "test_polytopia7",
        "kv_cache_dtype": args.kv_dtype,
        "merge": merge_stats,
        "hub_upload": hub_upload,
        "champion": champ_sm,
        "base": base_sm,
    }
    out_p = Path("/mnt/halo/eval_verify/official_entrypoint_verification.json")
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(out_p),
        path_in_repo="eval_outputs/official_entrypoint_dryrun/verification_report_canonical.json",
        repo_id="hsilvosa/halo-autoresearch-forecaster-dataset",
        repo_type="dataset",
    )
    print("Saved canonical verification report!", flush=True)

if __name__ == "__main__":
    main()
'''


@app.function(
    image=vllm_image,
    gpu="H200:1",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def materialize_and_verify(
    code_tar: bytes,
    adapters_csv: str = "s5:0.40,s6:0.20,s7:0.40",
    push_private_hub: bool = True,
    kv_dtype: str = "auto",
) -> dict[str, Any]:
    import shutil
    import subprocess

    volume.reload()
    tmp_dir = Path("/mnt/halo/tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (tmp_dir / "verify_code_bundle.tar.gz").write_bytes(code_tar)
    worker = tmp_dir / "materialize_verify_worker.py"
    worker.write_text(_WORKER_PY, encoding="utf-8")

    vllm_py = next(
        (p for p in ("/usr/bin/python3", "/usr/bin/python", "/opt/venv/bin/python") if p and Path(p).exists()),
        "python3",
    )
    env = dict(os.environ)
    env["STAGE_ADAPTER_MAP_JSON"] = json.dumps(ADAPTER_REPOS)
    cmd = [vllm_py, str(worker), "--adapters-csv", adapters_csv, "--kv-dtype", kv_dtype]
    if push_private_hub:
        cmd.append("--push-private-hub")
    subprocess.run(cmd, env=env, check=True)
    volume.commit()
    return json.loads(Path("/mnt/halo/eval_verify/official_entrypoint_verification.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(adapters_csv: str = "s5:0.40,s6:0.20,s7:0.40", push_private_hub: bool = True, kv_dtype: str = "auto") -> None:
    res = materialize_and_verify.remote(
        code_tar=_build_code_tar_bytes(),
        adapters_csv=adapters_csv,
        push_private_hub=push_private_hub,
        kv_dtype=kv_dtype,
    )
    out = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "results" / "official_entrypoint_verification.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"Saved canonical verification -> {out}")
