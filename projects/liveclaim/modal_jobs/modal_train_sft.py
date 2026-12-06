"""Modal runner for Halo Stage-1 SFT (EP=2 on 2x H200) and streaming LoRA merge."""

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

app = modal.App("halo-liveclaim-sft")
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


def _load_messages_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                obj = json.loads(line)
                rows.append({"messages": obj["messages"]})
    return rows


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
def run_sft(
    hf_dataset_id: str = "hsilvosa/liveclaim-v1",
    train_file: str = "train_sft_balanced.jsonl",
    val_file: str = "val_sft.jsonl",
    config_path: str = "/workspace/projects/liveclaim/configs/sft_gemma4_26b_a4b_lora_ep2.yaml",
    output_dir: str = "/mnt/halo/checkpoints/liveclaim-sft-gemma4-26b-a4b-lora",
    merged_dir: str = "/mnt/halo/checkpoints/liveclaim-sft-gemma4-26b-a4b-merged",
) -> dict[str, Any]:
    from datasets import Dataset, DatasetDict
    from huggingface_hub import hf_hub_download

    volume.reload()
    os.chdir("/workspace")

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "datasets"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    train_dl = Path(hf_hub_download(repo_id=hf_dataset_id, filename=train_file, repo_type="dataset"))
    val_dl = Path(hf_hub_download(repo_id=hf_dataset_id, filename=val_file, repo_type="dataset"))

    train_rows = _load_messages_jsonl(train_dl)
    val_rows = _load_messages_jsonl(val_dl)

    ds_dir = Path("/mnt/halo/datasets/liveclaim-v1-sft")
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dict = DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "validation": Dataset.from_list(val_rows),
        }
    )
    ds_dict.save_to_disk(str(ds_dir))

    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    subprocess.run(
        ["torchrun", "--nproc_per_node=2", "scripts/training/sft.py", config_path],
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
    eval_history = [
        {k: entry[k] for k in ("step", "epoch", "eval_loss") if k in entry}
        for entry in log_history
        if isinstance(entry, dict) and "eval_loss" in entry
    ]
    train_losses = [
        entry["loss"]
        for entry in log_history
        if isinstance(entry, dict) and "loss" in entry
    ]
    final_train_loss = train_losses[-1] if train_losses else None

    best_ckpt = ckpts[-1]
    if eval_history:
        sorted_evals = sorted(eval_history, key=lambda e: float(e["eval_loss"]))
        for item in sorted_evals:
            cand_dir = out_path / f"checkpoint-{item.get('step')}"
            if cand_dir.is_dir():
                best_ckpt = cand_dir
                break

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
        "hf_dataset_id": hf_dataset_id,
        "train_file": train_file,
        "val_file": val_file,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "config_path": config_path,
        "train_seconds": train_seconds,
        "merge_seconds": merge_seconds,
        "checkpoints": [str(p) for p in ckpts],
        "best_checkpoint": str(best_ckpt),
        "merged_dir": str(merged_path),
        "eval_history": eval_history,
        "final_train_loss": final_train_loss,
    }
    (out_path / "sft_train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    volume.commit()
    return summary


@app.local_entrypoint()
def main() -> None:
    res = run_sft.remote()
    out_path = Path("projects/liveclaim/artifacts/sft_train_summary.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
