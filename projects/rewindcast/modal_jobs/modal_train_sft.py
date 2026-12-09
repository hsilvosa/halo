"""Modal runner for Halo 1.3.1 Stage-1 LoRA SFT on thinkingmachines/Inkling-2-Mini (1x H200)."""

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

app = modal.App("halo-rewindcast-sft")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

train_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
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
        "projects/rewindcast",
        "/workspace/projects/rewindcast",
        ignore=["data_cache", "data_cache/**", "artifacts", "artifacts/**", "**/__pycache__", ".pytest_cache"],
    )
)


def _ckpt_step(path: Path) -> int:
    m = re.search(r"checkpoint-(\d+)$", path.name)
    return int(m.group(1)) if m else -1


@app.function(
    image=train_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_sft(
    config_path: str = "/workspace/projects/rewindcast/configs/sft_inkling2_mini_lora_1gpu.yaml",
    output_dir: str = "/mnt/halo/checkpoints/rewindcast-sft-inkling2-mini-lora",
    merged_dir: str = "/mnt/halo/checkpoints/rewindcast-sft-inkling2-mini-merged",
    train_jsonl: str = "/workspace/projects/rewindcast/data/v1/train_sft.jsonl",
    val_jsonl: str = "/workspace/projects/rewindcast/data/v1/val_sft.jsonl",
    dataset_dir: str = "/mnt/halo/datasets/rewindcast-v1-sft",
) -> dict[str, Any]:
    import torch
    from datasets import Dataset, DatasetDict
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    volume.reload()
    os.chdir("/workspace")

    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "datasets"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    def _load_msgs(p: Path) -> list[dict[str, Any]]:
        return [{"messages": json.loads(l)["messages"]} for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]

    train_rows = _load_msgs(Path(train_jsonl))
    val_rows = _load_msgs(Path(val_jsonl))
    ds_dir = Path(dataset_dir)
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    DatasetDict({"train": Dataset.from_list(train_rows), "validation": Dataset.from_list(val_rows)}).save_to_disk(str(ds_dir))

    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    subprocess.run(["python", "scripts/training/sft.py", config_path], check=True)
    train_s = round(time.perf_counter() - t0, 2)

    ckpts = sorted([p for p in out_path.glob("checkpoint-*") if p.is_dir()], key=_ckpt_step)
    assert ckpts, f"No checkpoint-* created in {output_dir}"

    # Pick lowest eval_loss checkpoint if logged, else latest
    state_file = next((p for p in [out_path / "trainer_state.json", *(c / "trainer_state.json" for c in reversed(ckpts))] if p.exists()), None)
    best_ckpt = ckpts[-1]
    eval_hist: list[dict[str, Any]] = []
    if state_file:
        st = json.loads(state_file.read_text(encoding="utf-8"))
        eval_hist = [
            {k: e[k] for k in ("step", "epoch", "eval_loss") if k in e}
            for e in st.get("log_history", [])
            if isinstance(e, dict) and "eval_loss" in e
        ]
        if eval_hist:
            best_entry = min(eval_hist, key=lambda e: e["eval_loss"])
            cand = out_path / f"checkpoint-{best_entry['step']}"
            if cand.exists():
                best_ckpt = cand

    # Merge LoRA adapter into BF16 checkpoint for Stage-2 SMPO and fast eval
    t_merge = time.perf_counter()
    m_path = Path(merged_dir)
    if m_path.exists():
        shutil.rmtree(m_path)
    m_path.mkdir(parents=True, exist_ok=True)

    base = AutoModelForImageTextToText.from_pretrained("thinkingmachines/Inkling-2-Mini", dtype=torch.bfloat16, device_map="cpu")
    peft_model = PeftModel.from_pretrained(base, str(best_ckpt))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(m_path), safe_serialization=True, max_shard_size="5GB")
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    tok.save_pretrained(str(m_path))
    merge_s = round(time.perf_counter() - t_merge, 2)

    summary = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_seconds": train_s,
        "merge_seconds": merge_s,
        "best_checkpoint": best_ckpt.name,
        "merged_dir": str(m_path),
        "eval_history": eval_hist,
    }
    volume.commit()
    return summary


@app.local_entrypoint()
def main(version: str = "v1") -> None:
    if version == "v3":
        res = run_sft.remote(
            config_path="/workspace/projects/rewindcast/configs/sft_v3_inkling2_mini_lora_1gpu.yaml",
            output_dir="/mnt/halo/checkpoints/rewindcast-sft-v3-inkling2-mini-lora",
            merged_dir="/mnt/halo/checkpoints/rewindcast-sft-v3-inkling2-mini-merged",
            train_jsonl="/workspace/projects/rewindcast/data/v2/train_sft_v3.jsonl",
            val_jsonl="/workspace/projects/rewindcast/data/v2/val_sft_v3.jsonl",
            dataset_dir="/mnt/halo/datasets/rewindcast-v3-sft",
        )
        out = Path("projects/rewindcast/artifacts/sft_v3_train_summary.json")
    elif version == "v2":
        res = run_sft.remote(
            config_path="/workspace/projects/rewindcast/configs/sft_v2_inkling2_mini_lora_1gpu.yaml",
            output_dir="/mnt/halo/checkpoints/rewindcast-sft-v2-inkling2-mini-lora",
            merged_dir="/mnt/halo/checkpoints/rewindcast-sft-v2-inkling2-mini-merged",
            train_jsonl="/workspace/projects/rewindcast/data/v1/train_sft_v2.jsonl",
            val_jsonl="/workspace/projects/rewindcast/data/v1/val_sft_v2.jsonl",
            dataset_dir="/mnt/halo/datasets/rewindcast-v2-sft",
        )
        out = Path("projects/rewindcast/artifacts/sft_v2_train_summary.json")
    else:
        res = run_sft.remote()
        out = Path("projects/rewindcast/artifacts/sft_train_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
