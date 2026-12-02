"""End-to-end Halo 1.3.0 Modal pipeline for Nemotron 3.5 Lightning (ft-nemotron).

Covers:
  1. LoRA SFT (EP=2 on 2x H100, ~34 GB/GPU) + byte-exact PEFT merge for serving.
  2. Batched vLLM 0.32.0 inference (1x H200) for Offline GRPO rollouts and 3-seed evaluation.
  3. White Circle policy creation and offline completion scoring via `score_offline_grpo.py`.
  4. LoRA Offline GRPO (EP=2 on 2x H100, kl_beta=0.03) for Run A (numeric) vs Run B (+White Circle).
"""

import json
from pathlib import Path
from typing import Any

import modal

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/root")

app = modal.App("halo-nemotron-forecaster-train")

halo_hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace:/root",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
        }
    )
)

if (_REPO_ROOT / "projects" / "autoresearch_forecaster").is_dir() and str(_REPO_ROOT) != "/root":
    halo_hopper_image = halo_hopper_image.add_local_dir(
        str(_REPO_ROOT / "projects" / "autoresearch_forecaster"),
        remote_path="/root/projects/autoresearch_forecaster",
        ignore=["artifacts_local/**", "**/__pycache__/**"],
    )

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"


@app.function(image=halo_hopper_image, volumes={"/mnt/halo": volume}, timeout=600)
def upload_jsonl_to_volume(remote_rel_path: str, content: str) -> str:
    """Write a JSONL or YAML file onto the persistent Modal halo-runs volume."""
    target = Path("/mnt/halo") / remote_rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    volume.commit()
    return str(target)


@app.function(image=halo_hopper_image, volumes={"/mnt/halo": volume}, timeout=600)
def read_file_from_volume(remote_rel_path: str) -> str:
    """Read a text/JSONL file back from the Modal halo-runs volume."""
    volume.reload()
    return (Path("/mnt/halo") / remote_rel_path).read_text(encoding="utf-8")


@app.function(
    image=halo_hopper_image,
    gpu="H100:2",
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_sft_lora(
    train_jsonl_rel: str,
    run_name: str = "nemotron-forecaster-sft",
    num_epochs: float = 2.0,
    lr: float = 5e-5,
    lora_r: int = 32,
    max_length: int = 4096,
    grad_accum: int = 8,
    seed: int = 42,
    merge_after: bool = True,
) -> dict[str, Any]:
    """Run LoRA SFT on Nemotron 3.5 Lightning (EP=2 on 2x H100) and optionally merge for vLLM."""
    import os
    import subprocess

    volume.reload()
    os.chdir("/workspace")
    out_dir = Path("/mnt/halo/checkpoints") / run_name
    merged_dir = Path("/mnt/halo/checkpoints") / f"{run_name}-merged"
    cfg_path = Path("/mnt/halo/tmp") / f"{run_name}_sft.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_path.write_text(
        f"""model_name_or_path: {BASE_MODEL}
moe_balancing: bias_update
expert_parallel_size: 2
fp32_grad_reduce: true
use_grouped_gemm: true
ep_lazy_loading: true
save_sharded_ep: false
use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_r * 2}
lora_dropout: 0.05
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - in_proj
  - out_proj
dataset:
  - /mnt/halo/{train_jsonl_rel}
conversation_field: messages
test_size: 0.05
packing: true
max_length: {max_length}
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {grad_accum}
num_train_epochs: {num_epochs}
learning_rate: {lr}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_ratio: 0.08
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
pad_token: <unk>
assistant_message_template: "<|im_start|>assistant\\n"
train_on_completions_only: true
remove_unused_columns: false
dataloader_num_workers: 2
seed: {seed}
data_seed: {seed}
output_dir: {out_dir}
save_strategy: "epoch"
save_total_limit: 1
save_only_model: true
eval_strategy: "steps"
eval_steps: 25
logging_steps: 1
logging_first_step: true
report_to: none
enable_efficiency_metrics: true
""",
        encoding="utf-8",
    )

    rc = subprocess.run(["torchrun", "--nproc_per_node=2", "scripts/training/sft.py", str(cfg_path)], check=False).returncode
    if rc != 0:
        volume.commit()
        raise RuntimeError(f"SFT failed with exit code {rc}")

    if merge_after:
        # Locate final saved adapter directory (root out_dir or latest checkpoint-*).
        adapter_dir = out_dir
        if not (adapter_dir / "adapter_model.safetensors").exists():
            ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            if ckpts:
                adapter_dir = ckpts[-1]
        rc_m = subprocess.run(
            [
                "python",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(adapter_dir),
                "--output_dir",
                str(merged_dir),
                "--streaming",
            ],
            check=False,
        ).returncode
        if rc_m != 0:
            volume.commit()
            raise RuntimeError(f"PEFT merge failed with exit code {rc_m}")

    volume.commit()
    return {"adapter_dir": str(out_dir), "merged_dir": str(merged_dir) if merge_after else None}


@app.function(
    image=vllm_image,
    gpu="H200:1",
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def sample_vllm_batch(
    model_path: str,
    prompts_jsonl_rel: str,
    output_jsonl_rel: str,
    n_samples: int = 6,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 768,
    seed: int = 42,
) -> dict[str, Any]:
    """Run fast batched offline vLLM generation on 1x H200 (141 GB) for rollouts or 3-seed eval."""
    from vllm import LLM, SamplingParams

    volume.reload()
    rows = [
        json.loads(line)
        for line in (Path("/mnt/halo") / prompts_jsonl_rel).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    llm = LLM(
        model=model_path,
        tensor_parallel_size=1,
        dtype="bfloat16",
        mamba_ssm_cache_dtype="float32",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
    )
    tok = llm.get_tokenizer()
    rendered = [
        tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        for r in rows
    ]
    params = SamplingParams(
        n=n_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        seed=seed,
    )
    outputs = llm.generate(rendered, params)

    out_path = Path("/mnt/halo") / output_jsonl_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row, out in zip(rows, outputs, strict=True):
            comps = [[{"role": "assistant", "content": o.text}] for o in out.outputs]
            rec = {
                "id": row.get("id"),
                "game": row.get("game"),
                "split": row.get("split"),
                "prompt": row["prompt"],
                "completions": comps,
                "ground_truth": row.get("ground_truth"),
            }
            fh.write(json.dumps(rec) + "\n")

    volume.commit()
    return {"rows": len(rows), "n_samples": n_samples, "output": str(out_path)}


@app.function(
    image=halo_hopper_image,
    gpu="H100:2",
    volumes={"/mnt/halo": volume},
    timeout=4 * 3600,
)
def train_offline_grpo_lora(
    base_model_path: str,
    scored_jsonl_rel: str,
    run_name: str = "nemotron-forecaster-grpo",
    kl_beta: float = 0.03,
    lr: float = 1e-5,
    lora_r: int = 32,
    num_epochs: float = 1.0,
    grad_accum: int = 8,
    seed: int = 42,
    merge_after: bool = True,
) -> dict[str, Any]:
    """Run Halo Offline GRPO with LoRA + live k3 KL (EP=2 on 2x H100) and merge final export."""
    import os
    import subprocess

    volume.reload()
    os.chdir("/workspace")
    out_dir = Path("/mnt/halo/checkpoints") / run_name
    merged_dir = Path("/mnt/halo/checkpoints") / f"{run_name}-merged"
    cfg_path = Path("/mnt/halo/tmp") / f"{run_name}_offline_grpo.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)

    cfg_path.write_text(
        f"""model_name_or_path: {base_model_path}
moe_balancing: none
expert_parallel_size: 2
fp32_grad_reduce: true
use_grouped_gemm: true
ep_lazy_loading: true
save_sharded_ep: false
use_peft: true
lora_r: {lora_r}
lora_alpha: {lora_r * 2}
lora_dropout: 0.0
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - in_proj
  - out_proj
dataset:
  - /mnt/halo/{scored_jsonl_rel}
test_size: 0.05
advantage_method: quantile_norm
loss_type: dapo
kl_beta: {kl_beta}
initial_min_log_prob: -0.5
use_chunked_grpo_logprobs: true
max_prompt_length: 3072
max_completion_length: 1024
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {grad_accum}
num_train_epochs: {num_epochs}
learning_rate: {lr}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_ratio: 0.08
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
pad_token: <unk>
remove_unused_columns: false
dataloader_num_workers: 2
dataloader_drop_last: true
seed: {seed}
data_seed: {seed}
output_dir: {out_dir}
save_strategy: "epoch"
save_total_limit: 1
save_only_model: true
eval_strategy: "steps"
eval_steps: 25
logging_steps: 1
logging_first_step: true
report_to: none
enable_efficiency_metrics: true
""",
        encoding="utf-8",
    )

    rc = subprocess.run(["torchrun", "--nproc_per_node=2", "scripts/training/grpo/offline.py", str(cfg_path)], check=False).returncode
    if rc != 0:
        volume.commit()
        raise RuntimeError(f"Offline GRPO failed with exit code {rc}")

    if merge_after:
        adapter_dir = out_dir
        if not (adapter_dir / "adapter_model.safetensors").exists():
            ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            if ckpts:
                adapter_dir = ckpts[-1]
        rc_m = subprocess.run(
            [
                "python",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(adapter_dir),
                "--output_dir",
                str(merged_dir),
                "--streaming",
            ],
            check=False,
        ).returncode
        if rc_m != 0:
            volume.commit()
            raise RuntimeError(f"Offline GRPO PEFT merge failed with exit code {rc_m}")

    volume.commit()
    return {"adapter_dir": str(out_dir), "merged_dir": str(merged_dir) if merge_after else None}
