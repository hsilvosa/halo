"""Fast 5-step smoke test of Nemotron 3.5 Lightning LoRA SFT on Modal using official Halo 1.3.0 image.

Verifies that Nemotron 3.5 Lightning trains cleanly at EP=2 on 2x H200 (141GB each) before scaling.
Usage:
    modal run projects/autoresearch_forecaster/modal_jobs/smoke_nemotron.py
"""

from pathlib import Path

import modal

app = modal.App("halo-nemotron-lightning-smoke")

halo_hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=halo_hopper_image,
    gpu="H200:2",
    volumes={"/mnt/halo": volume},
    timeout=3600,
)
def smoke_sft_ep2() -> int:
    import json
    import os
    import subprocess

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    # Build tiny synthetic 32-row chat JSONL so smoke test needs no external gated dataset or HF token.
    smoke_data = Path("/mnt/halo/tmp/nemotron_smoke.jsonl")
    lines = []
    for i in range(32):
        row = {
            "messages": [
                {"role": "user", "content": f"Predict outcome for RL experiment {i}: ResNet vs MLP on Hex 7x7."},
                {"role": "assistant", "content": '{"integrity_ok": true, "p_beats_baseline": 0.82, "winner": "A"}'},
            ]
        }
        lines.append(json.dumps(row))
    smoke_data.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg_path = Path("/mnt/halo/tmp/nemotron_lightning_ep2_smoke.yaml")
    cfg_path.write_text(
        """model_name_or_path: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
moe_balancing: bias_update
expert_parallel_size: 2
fp32_grad_reduce: true
use_grouped_gemm: true
ep_lazy_loading: true
save_sharded_ep: false
use_peft: true
lora_r: 16
lora_alpha: 32
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - in_proj
  - out_proj
dataset:
  - /mnt/halo/tmp/nemotron_smoke.jsonl
conversation_field: messages
per_device_train_batch_size: 1
gradient_accumulation_steps: 2
max_steps: 5
max_length: 1024
learning_rate: 5.0e-05
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
pad_token: <unk>
assistant_message_template: "<|im_start|>assistant\\n"
train_on_completions_only: true
remove_unused_columns: false
output_dir: /mnt/halo/checkpoints/nemotron-smoke-ep2
save_strategy: "no"
logging_steps: 1
logging_first_step: true
report_to: none
enable_efficiency_metrics: true
""",
        encoding="utf-8",
    )

    cmd = ["torchrun", "--nproc_per_node=2", "scripts/training/sft.py", str(cfg_path)]
    print("Running:", " ".join(cmd))
    proc = subprocess.run(cmd, check=False)
    volume.commit()
    return proc.returncode


@app.local_entrypoint()
def main() -> None:
    rc = smoke_sft_ep2.remote()
    if rc != 0:
        raise SystemExit(rc)
    print("Nemotron 3.5 Lightning EP=2 smoke test PASSED on 2x H200!")
