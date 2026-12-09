"""Modal runner for Halo 1.3.1 Stage-2 Outcome-Calibrated SMPO on Inkling-2-Mini (1x H200)."""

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

app = modal.App("halo-rewindcast-smpo")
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
def run_smpo(
    base_merged_dir: str = "/mnt/halo/checkpoints/rewindcast-sft-inkling2-mini-merged",
    config_path: str = "/workspace/projects/rewindcast/configs/smpo_inkling2_mini_lora_1gpu.yaml",
    output_dir: str = "/mnt/halo/checkpoints/rewindcast-smpo-inkling2-mini-lora",
    merged_dir: str = "/mnt/halo/checkpoints/rewindcast-smpo-inkling2-mini-merged",
    smpo_train_jsonl: str = "/workspace/projects/rewindcast/data/v1/smpo_train.jsonl",
    smpo_val_jsonl: str = "/workspace/projects/rewindcast/data/v1/smpo_val.jsonl",
    dataset_dir: str = "/mnt/halo/datasets/rewindcast-v1-smpo",
) -> dict[str, Any]:
    import torch
    from datasets import Dataset, DatasetDict
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    volume.reload()
    os.chdir("/workspace")

    # Rebuild dataset dir directly from curated local JSONLs
    smpo_train_p = Path(smpo_train_jsonl)
    smpo_val_p = Path(smpo_val_jsonl)
    if smpo_train_p.exists() and smpo_val_p.exists():
        tr_rows = [json.loads(l) for l in smpo_train_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        va_rows = [json.loads(l) for l in smpo_val_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        ds_dir = Path(dataset_dir)
        if ds_dir.exists():
            shutil.rmtree(ds_dir)
        DatasetDict(
            {"train": Dataset.from_list(tr_rows), "validation": Dataset.from_list(va_rows)}
        ).save_to_disk(str(ds_dir))
        print(f"Rebuilt {ds_dir}: train={len(tr_rows)}, validation={len(va_rows)}")

    out_path = Path(output_dir)
    if out_path.exists():
        shutil.rmtree(out_path)
    out_path.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    subprocess.run(["python", "scripts/training/preference/smpo.py", config_path], check=True)
    train_s = round(time.perf_counter() - t0, 2)

    ckpts = sorted([p for p in out_path.glob("checkpoint-*") if p.is_dir()], key=_ckpt_step)
    assert ckpts, f"No checkpoint-* created in {output_dir}"
    best_ckpt = ckpts[-1]

    state_file = next((p for p in [out_path / "trainer_state.json", *(c / "trainer_state.json" for c in reversed(ckpts))] if p.exists()), None)
    eval_hist: list[dict[str, Any]] = []
    if state_file:
        st = json.loads(state_file.read_text(encoding="utf-8"))
        eval_hist = [
            {k: e[k] for k in ("step", "epoch", "eval_loss", "eval_rewards/accuracies", "eval_rewards/margins") if k in e}
            for e in st.get("log_history", [])
            if isinstance(e, dict) and "eval_loss" in e
        ]

    t_merge = time.perf_counter()
    m_path = Path(merged_dir)
    if m_path.exists():
        shutil.rmtree(m_path)
    m_path.mkdir(parents=True, exist_ok=True)

    base = AutoModelForImageTextToText.from_pretrained(base_merged_dir, dtype=torch.bfloat16, device_map="cpu")
    peft_model = PeftModel.from_pretrained(base, str(best_ckpt))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(m_path), safe_serialization=True, max_shard_size="5GB")
    tok = AutoTokenizer.from_pretrained(base_merged_dir)
    tok.save_pretrained(str(m_path))
    merge_s = round(time.perf_counter() - t_merge, 2)

    summary = {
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
        res = run_smpo.remote(
            base_merged_dir="/mnt/halo/checkpoints/rewindcast-sft-v3-inkling2-mini-merged",
            config_path="/workspace/projects/rewindcast/configs/smpo_v3_inkling2_mini_lora_1gpu.yaml",
            output_dir="/mnt/halo/checkpoints/rewindcast-smpo-v3-inkling2-mini-lora",
            merged_dir="/mnt/halo/checkpoints/rewindcast-smpo-v3-inkling2-mini-merged",
            smpo_train_jsonl="/workspace/projects/rewindcast/data/v2/smpo_v3_train.jsonl",
            smpo_val_jsonl="/workspace/projects/rewindcast/data/v2/smpo_v3_val.jsonl",
            dataset_dir="/mnt/halo/datasets/rewindcast-v3-smpo",
        )
        out = Path("projects/rewindcast/artifacts/smpo_v3_train_summary.json")
    elif version == "v2":
        res = run_smpo.remote(
            base_merged_dir="/mnt/halo/checkpoints/rewindcast-sft-v2-inkling2-mini-merged",
            config_path="/workspace/projects/rewindcast/configs/smpo_v2_inkling2_mini_lora_1gpu.yaml",
            output_dir="/mnt/halo/checkpoints/rewindcast-smpo-v2-inkling2-mini-lora",
            merged_dir="/mnt/halo/checkpoints/rewindcast-smpo-v2-inkling2-mini-merged",
            smpo_train_jsonl="/workspace/projects/rewindcast/data/v1/smpo_v2_train.jsonl",
            smpo_val_jsonl="/workspace/projects/rewindcast/data/v1/smpo_v2_val.jsonl",
            dataset_dir="/mnt/halo/datasets/rewindcast-v2-smpo",
        )
        out = Path("projects/rewindcast/artifacts/smpo_v2_train_summary.json")
    else:
        res = run_smpo.remote()
        out = Path("projects/rewindcast/artifacts/smpo_train_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
