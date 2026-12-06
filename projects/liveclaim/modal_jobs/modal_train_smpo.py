"""Modal runner for Halo Stage-2 SMPO (EP=2 on 2x H200) and streaming LoRA merge."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("halo-liveclaim-smpo")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(
        f"ln -sf $(command -v python3) /usr/local/bin/python && python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(
        "projects/liveclaim",
        "/workspace/projects/liveclaim",
        ignore=[
            "data_cache",
            "data_cache/**",
            "data",
            "data/**",
            "artifacts",
            "artifacts/**",
            "**/__pycache__",
            ".pytest_cache",
        ],
    )
)


def _ckpt_step(path: Path) -> int:
    m = re.search(r"checkpoint-(\d+)$", path.name)
    return int(m.group(1)) if m else -1


@app.function(
    image=train_image,
    gpu="H200:2",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_smpo(
    base_merged_dir: str = "/mnt/halo/checkpoints/liveclaim-sft-gemma4-26b-a4b-merged",
    dataset_dir: str = "/mnt/halo/datasets/liveclaim-v1-smpo",
    config_path: str = "/workspace/projects/liveclaim/configs/smpo_gemma4_26b_a4b_lora_ep2.yaml",
    output_dir: str = "/mnt/halo/checkpoints/liveclaim-smpo-gemma4-26b-a4b-lora",
    merged_dir: str = "/mnt/halo/checkpoints/liveclaim-smpo-gemma4-26b-a4b-merged",
) -> dict[str, Any]:
    volume.reload()
    os.chdir("/workspace")

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "datasets"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    assert (Path(base_merged_dir) / "config.json").exists(), f"Missing merged SFT base at {base_merged_dir}"
    assert (Path(dataset_dir) / "dataset_dict.json").exists(), f"Missing SMPO dataset at {dataset_dir}"

    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    subprocess.run(
        ["torchrun", "--nproc_per_node=2", "scripts/training/preference/smpo.py", config_path],
        check=True,
    )
    train_seconds = round(time.perf_counter() - t0, 2)

    ckpts = sorted(
        [p for p in out_path.glob("checkpoint-*") if p.is_dir()],
        key=_ckpt_step,
    )
    assert ckpts, f"No checkpoint-* directories created in {output_dir}"

    state_candidates = [out_path / "trainer_state.json", *(p / "trainer_state.json" for p in reversed(ckpts))]
    state: dict[str, Any] = {}
    for cand in state_candidates:
        if cand.exists():
            state = json.loads(cand.read_text(encoding="utf-8"))
            break

    log_history = state.get("log_history", []) if isinstance(state, dict) else []
    eval_keys = (
        "step",
        "epoch",
        "eval_loss",
        "eval_rewards/accuracies",
        "eval_rewards/margins",
        "eval_sft_loss/chosen",
    )
    eval_history = [
        {k: entry[k] for k in eval_keys if k in entry}
        for entry in log_history
        if isinstance(entry, dict) and "eval_loss" in entry
    ]
    train_logs = [entry for entry in log_history if isinstance(entry, dict) and "loss" in entry]

    best_ckpt = ckpts[-1]
    scored_evals = [e for e in eval_history if (out_path / f"checkpoint-{e.get('step')}").is_dir()]
    if scored_evals:
        scored_evals.sort(
            key=lambda e: (
                -float(e.get("eval_rewards/accuracies", 0.0)),
                float(e.get("eval_loss", 1e9)),
            )
        )
        best_ckpt = out_path / f"checkpoint-{scored_evals[0]['step']}"

    merged_path = Path(merged_dir)
    if merged_path.exists():
        shutil.rmtree(merged_path)

    t1 = time.perf_counter()
    subprocess.run(
        [
            "python3",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(best_ckpt),
            "--output_dir",
            str(merged_path),
            "--streaming",
        ],
        check=True,
    )
    merge_seconds = round(time.perf_counter() - t1, 2)

    assert (merged_path / "config.json").exists(), f"Missing config.json in {merged_path}"
    assert list(merged_path.glob("*.safetensors")), f"No .safetensors files in {merged_path}"

    summary: dict[str, Any] = {
        "base_merged_dir": base_merged_dir,
        "dataset_dir": dataset_dir,
        "config_path": config_path,
        "train_seconds": train_seconds,
        "merge_seconds": merge_seconds,
        "checkpoints": [str(p) for p in ckpts],
        "best_checkpoint": str(best_ckpt),
        "merged_dir": str(merged_path),
        "eval_history": eval_history,
        "final_train_metrics": train_logs[-1] if train_logs else {},
    }
    (out_path / "smpo_train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    volume.commit()
    return summary


@app.local_entrypoint()
def main() -> None:
    res = run_smpo.remote()
    out_path = Path("projects/liveclaim/artifacts/smpo_train_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
