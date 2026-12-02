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
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=1800,
)
def setup_whitecircle_policies(environment_id: str, region: str = "us", dry_run: bool = False) -> str:
    """Create/sync our 4 White Circle audit policies using Halo's official CLI on a CPU-only container."""
    import os
    import subprocess

    os.chdir("/workspace")
    policies_path = "/root/projects/autoresearch_forecaster/eval/whitecircle_policies.json"
    cmd = [
        "python",
        "scripts/before_training/create_whitecircle_policies.py",
        "--environment-id",
        environment_id,
        "--policies",
        policies_path,
        "--region",
        region,
    ]
    if dry_run:
        cmd.append("--dry-run")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(f"create_whitecircle_policies failed ({proc.returncode}):\n{output}")
    return output


@app.function(
    image=halo_hopper_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=3600,
)
def score_offline_grpo_with_whitecircle(
    rollouts_jsonl_rel: str,
    out_wc_scored_rel: str,
    out_run_a_rel: str,
    out_run_b_rel: str,
    environment_id: str,
    region: str = "us",
    policy_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Run Halo's official score_offline_grpo.py with White Circle (CPU-only) and build Run A & Run B datasets."""
    import os
    import subprocess
    import sys

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from projects.autoresearch_forecaster.eval.scoring import score_single_forecast

    volume.reload()
    os.chdir("/workspace")
    in_path = Path("/mnt/halo") / rollouts_jsonl_rel
    wc_out_path = Path("/mnt/halo") / out_wc_scored_rel
    wc_cfg_path = Path("/mnt/halo/tmp/wc_score_cfg.yaml")
    wc_cfg_path.parent.mkdir(parents=True, exist_ok=True)

    pol_yaml = f"\n    policies: {json.dumps(policy_ids)}" if policy_ids else ""
    wc_cfg_path.write_text(
        f"""model_name_or_path: {BASE_MODEL}
rewards:
  - source: whitecircle
    name: forecaster_audit
    weight: 1.0
    environment_id: {environment_id}
    region: {region}
    view: final
    max_concurrency: 16
    on_error: neutral{pol_yaml}
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            "python",
            "scripts/before_training/score_offline_grpo.py",
            str(wc_cfg_path),
            "--input",
            str(in_path),
            "--output",
            str(wc_out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"score_offline_grpo failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    # Merge Halo's White Circle scores with our deterministic Brier/Pairwise/Integrity verifier
    # to produce BOTH matched Offline GRPO datasets: Run A (no White Circle) and Run B (+White Circle).
    raw_rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    wc_rows = [json.loads(l) for l in wc_out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_by_prompt = {json.dumps(r["prompt"], sort_keys=True): r for r in raw_rows}

    run_a_path = Path("/mnt/halo") / out_run_a_rel
    run_b_path = Path("/mnt/halo") / out_run_b_rel
    run_a_path.parent.mkdir(parents=True, exist_ok=True)
    run_b_path.parent.mkdir(parents=True, exist_ok=True)

    n_rows = 0
    wc_scores_all: list[float] = []
    with run_a_path.open("w", encoding="utf-8") as fa, run_b_path.open("w", encoding="utf-8") as fb:
        for wrow in wc_rows:
            key = json.dumps(wrow["prompt"], sort_keys=True)
            orig = raw_by_prompt.get(key)
            if not orig or not orig.get("ground_truth"):
                continue
            gt = orig["ground_truth"]
            comps = wrow["completions"]
            wc_rews = wrow["rewards"]
            rews_a, rews_b = [], []
            for comp_msgs, wc_r in zip(comps, wc_rews, strict=True):
                text = comp_msgs[0]["content"] if comp_msgs else ""
                sa = score_single_forecast(text, gt, whitecircle_score=None)["reward"]
                sb = score_single_forecast(text, gt, whitecircle_score=float(wc_r))["reward"]
                rews_a.append(sa)
                rews_b.append(sb)
                wc_scores_all.append(float(wc_r))
            fa.write(json.dumps({"prompt": wrow["prompt"], "completions": comps, "rewards": rews_a}) + "\n")
            fb.write(json.dumps({"prompt": wrow["prompt"], "completions": comps, "rewards": rews_b}) + "\n")
            n_rows += 1

    volume.commit()
    mean_wc = sum(wc_scores_all) / max(len(wc_scores_all), 1)
    flagged_pct = 100.0 * sum(1 for x in wc_scores_all if x < 0.99) / max(len(wc_scores_all), 1)
    return {
        "rows_written": n_rows,
        "completions_scored": len(wc_scores_all),
        "mean_whitecircle_score": round(mean_wc, 4),
        "flagged_pct": round(flagged_pct, 2),
        "run_a": str(run_a_path),
        "run_b": str(run_b_path),
    }


@app.function(
    image=halo_hopper_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=1800,
)
def audit_eval_predictions_whitecircle(
    eval_jsonl_rel: str,
    out_wc_rel: str,
    environment_id: str,
    region: str = "us",
    policy_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Audit single-completion eval predictions using Halo's official score_offline_grpo.py + White Circle."""
    import os
    import subprocess

    volume.reload()
    os.chdir("/workspace")
    in_path = Path("/mnt/halo") / eval_jsonl_rel
    out_path = Path("/mnt/halo") / out_wc_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wc_cfg_path = Path("/mnt/halo/tmp/wc_eval_audit_cfg.yaml")
    wc_cfg_path.parent.mkdir(parents=True, exist_ok=True)

    pol_yaml = f"\n    policies: {json.dumps(policy_ids)}" if policy_ids else ""
    wc_cfg_path.write_text(
        f"""model_name_or_path: {BASE_MODEL}
rewards:
  - source: whitecircle
    name: forecaster_eval_audit
    weight: 1.0
    environment_id: {environment_id}
    region: {region}
    view: final
    max_concurrency: 16
    on_error: neutral{pol_yaml}
""",
        encoding="utf-8",
    )

    proc = subprocess.run(
        [
            "python",
            "scripts/before_training/score_offline_grpo.py",
            str(wc_cfg_path),
            "--input",
            str(in_path),
            "--output",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"White Circle eval audit failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

    rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    scores = [float(r["rewards"][0]) for r in rows if r.get("rewards")]
    flagged = sum(1 for x in scores if x < 0.99)
    volume.commit()
    return {
        "n_scored": len(scores),
        "mean_whitecircle_score": round(sum(scores) / max(len(scores), 1), 4),
        "flagged_count": flagged,
        "flagged_pct": round(100.0 * flagged / max(len(scores), 1), 2),
        "output": str(out_path),
    }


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
drop_degenerate_groups: true
use_chunked_grpo_logprobs: true
max_prompt_length: 3072
max_completion_length: 1536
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


REGISTERED_WC_POLICY_IDS: list[str] = [
    "69587cc1-57d9-4a9e-9219-2619db534f12",
    "13261906-b47e-411a-8650-2ec140f0fbca",
    "f89933bd-f1b4-476d-a836-eb7d60ccb061",
    "5b620935-d231-4ef8-96ec-fbb6dfb7a2de",
]


@app.local_entrypoint()
def main(
    action: str = "setup_wc",
    dry_run: bool = False,
    local_file: str = "",
    remote_rel: str = "",
    out_wc_rel: str = "data/rollouts_wc_scored.jsonl",
    out_run_a_rel: str = "data/grpo_run_a_numeric.jsonl",
    out_run_b_rel: str = "data/grpo_run_b_whitecircle.jsonl",
    run_name: str = "nemotron-forecaster-sft",
    base_model: str = BASE_MODEL,
    kl_beta: float = 0.03,
) -> None:
    """CLI entrypoint for CPU-only White Circle setup/scoring, volume I/O, and Halo training jobs."""
    import os
    import sys

    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

    load_dotenv()

    if action == "setup_wc":
        env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "")
        region = os.environ.get("WHITECIRCLE_REGION", "us").strip().lower()
        if not env_id:
            raise SystemExit("WHITECIRCLE_ENVIRONMENT_ID missing in .env")
        out = setup_whitecircle_policies.remote(environment_id=env_id, region=region, dry_run=dry_run)
        print(out)
    elif action == "score_wc":
        env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "")
        region = os.environ.get("WHITECIRCLE_REGION", "us").strip().lower()
        if not env_id:
            raise SystemExit("WHITECIRCLE_ENVIRONMENT_ID missing in .env")
        res = score_offline_grpo_with_whitecircle.remote(
            rollouts_jsonl_rel=remote_rel,
            out_wc_scored_rel=out_wc_rel,
            out_run_a_rel=out_run_a_rel,
            out_run_b_rel=out_run_b_rel,
            environment_id=env_id,
            region=region,
            policy_ids=REGISTERED_WC_POLICY_IDS,
        )
        print("White Circle Offline GRPO scoring complete:", json.dumps(res, indent=2))
    elif action == "audit_eval_wc":
        env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "")
        region = os.environ.get("WHITECIRCLE_REGION", "us").strip().lower()
        if not env_id:
            raise SystemExit("WHITECIRCLE_ENVIRONMENT_ID missing in .env")
        res = audit_eval_predictions_whitecircle.remote(
            eval_jsonl_rel=remote_rel,
            out_wc_rel=out_wc_rel,
            environment_id=env_id,
            region=region,
            policy_ids=REGISTERED_WC_POLICY_IDS,
        )
        print("White Circle eval audit complete:", json.dumps(res, indent=2))
    elif action == "upload":
        text = Path(local_file).read_text(encoding="utf-8")
        res = upload_jsonl_to_volume.remote(remote_rel, text)
        print("Uploaded to Modal volume:", res)
    elif action == "download":
        text = read_file_from_volume.remote(remote_rel)
        out_p = Path(local_file)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
        print(f"Downloaded {remote_rel} -> {out_p} ({len(text)} bytes)")
    elif action == "train_sft":
        res = train_sft_lora.remote(train_jsonl_rel=remote_rel, run_name=run_name)
        print("SFT complete:", json.dumps(res, indent=2))
    elif action == "train_grpo":
        res = train_offline_grpo_lora.remote(
            base_model_path=base_model,
            scored_jsonl_rel=remote_rel,
            run_name=run_name,
            kl_beta=kl_beta,
        )
        print("Offline GRPO complete:", json.dumps(res, indent=2))
    else:
        raise SystemExit(f"Unknown action '{action}'")
