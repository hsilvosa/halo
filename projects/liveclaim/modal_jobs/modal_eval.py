"""Ephemeral Modal runner for 3-seed LiveClaim + General evaluation on Halo's vLLM image.

Follows human-docs/modal.md ('Serving with vLLM') strictly:
- Uses public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
- VLLM_SERVER_DEV_MODE=0, no public web endpoint
- Commits results to Modal Volume v2 ('halo-runs') and returns compact JSON locally
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import modal

app = modal.App("halo-liveclaim-eval")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        f"ln -sf $(command -v python3) /usr/local/bin/python && python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets"
    )
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets"})
    .add_local_dir(
        "projects/liveclaim",
        "/workspace/projects/liveclaim",
        ignore=["data_cache", "data_cache/**", "data", "data/**", "artifacts", "artifacts/**", "**/__pycache__", ".pytest_cache"],
    )
)


def _wait_for_vllm(proc: subprocess.Popen, log_path: Path, timeout_s: int = 600) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(3)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
    raise TimeoutError(f"vLLM failed to become healthy within {timeout_s}s:\n{tail}")


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_eval(
    model_id: str,
    tag: str,
    hf_dataset_id: str = "hsilvosa/liveclaim-v1",
    eval_filename: str = "test_eval.jsonl",
    seeds: str = "42,43,44",
    run_general: bool = True,
    max_model_len: int = 16384,
) -> dict:
    from huggingface_hub import hf_hub_download

    volume.reload()
    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")

    for sub in ("hf", "hf/datasets", "evals/liveclaim"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    out_dir = Path("/mnt/halo/evals/liveclaim") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    vllm_log = out_dir / "vllm.log"

    local_eval = Path("/workspace/projects/liveclaim/data/v1") / eval_filename
    if local_eval.exists():
        eval_path = str(local_eval)
    else:
        eval_path = hf_hub_download(
            repo_id=hf_dataset_id,
            filename=eval_filename,
            repo_type="dataset",
        )

    cmd = [
        "vllm",
        "serve",
        model_id,
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--max-model-len",
        str(max_model_len),
        "--enable-prefix-caching",
        "--moe-backend",
        "triton",
        "--reasoning-parser",
        "gemma4",
        "--served-model-name",
        model_id,
    ]
    with vllm_log.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        _wait_for_vllm(proc, vllm_log, timeout_s=600)

        from projects.liveclaim.eval.eval_liveclaim import evaluate_liveclaim

        seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
        lc_report = evaluate_liveclaim(
            api_base="http://127.0.0.1:8000/v1",
            model=model_id,
            eval_data=eval_path,
            seeds=seed_list,
            temperature=0.2,
            max_tokens=1024,
            enable_thinking=False,
            concurrency=16,
        )
        preds = lc_report.pop("seed0_predictions", [])
        row_scores = lc_report.pop("seed0_row_scores", [])

        (out_dir / "liveclaim_eval.json").write_text(
            json.dumps(lc_report, indent=2), encoding="utf-8"
        )
        with (out_dir / "seed0_predictions.jsonl").open("w", encoding="utf-8") as fh:
            for p, sc in zip(preds, row_scores):
                fh.write(json.dumps({**p, "score": sc}, ensure_ascii=False) + "\n")

        gen_report: dict | None = None
        if run_general:
            from projects.liveclaim.eval.eval_general import eval_general

            gen_report = eval_general(
                api_base="http://127.0.0.1:8000/v1",
                model=model_id,
                seeds=seed_list,
                gsm8k_limit=100,
                temperature=0.2,
                concurrency=16,
            )
            (out_dir / "general_eval.json").write_text(
                json.dumps(gen_report, indent=2), encoding="utf-8"
            )

        combined = {
            "tag": tag,
            "model_id": model_id,
            "hardware": "H200",
            "liveclaim": lc_report,
            "general": gen_report,
        }
        (out_dir / "combined_eval.json").write_text(
            json.dumps(combined, indent=2), encoding="utf-8"
        )
        volume.commit()
        return combined
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.local_entrypoint()
def main(
    model: str = "google/gemma-4-26B-A4B-it",
    tag: str = "baseline-gemma4-26b-a4b",
    hf_dataset_id: str = "hsilvosa/liveclaim-v1",
    seeds: str = "42,43,44",
    run_general: bool = True,
) -> None:
    res = run_eval.remote(
        model_id=model,
        tag=tag,
        hf_dataset_id=hf_dataset_id,
        seeds=seeds,
        run_general=run_general,
    )
    out_path = Path("projects/liveclaim/artifacts") / f"{tag}_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
