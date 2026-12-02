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
    timeout=3 * 3600,
)
def score_offline_grpo_with_whitecircle(
    rollouts_jsonl_rel: str,
    out_wc_scored_rel: str,
    out_run_a_rel: str,
    out_run_b_rel: str,
    environment_id: str,
    region: str = "us",
    policy_ids: list[str] | None = None,
    sleep_s: float = 0.6,
    max_retries_rl: int = 5,
) -> dict[str, Any]:
    """Score Offline GRPO rollouts with Halo's WhiteCircleScorer (rate-limit-paced) and build matched Run A & Run B."""
    import asyncio
    import os
    import sys

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    from projects.autoresearch_forecaster.eval.scoring import score_single_forecast

    volume.reload()
    os.chdir("/workspace")
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import WhiteCircleTerm

    in_path = Path("/mnt/halo") / rollouts_jsonl_rel
    wc_out_path = Path("/mnt/halo") / out_wc_scored_rel
    wc_out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    term = WhiteCircleTerm(
        name="forecaster_audit",
        weight=1.0,
        environment_id=environment_id,
        region=region,
        policies=tuple(policy_ids or ()),
        view="final",
        max_concurrency=1,
        request_timeout=60.0,
        max_retries=4,
    )
    scorer = WhiteCircleScorer(term)

    async def _score_all() -> list[dict[str, Any]]:
        await scorer.verify()
        out_rows: list[dict[str, Any]] = []
        ok_c = err_c = 0
        try:
            for r_idx, orig in enumerate(raw_rows):
                wc_rews: list[float | None] = []
                wc_mets: list[dict[str, Any]] = []
                for comp_msgs in orig["completions"]:
                    txt = comp_msgs[0]["content"] if comp_msgs else ""
                    sample = ScoringSample(prompt=orig["prompt"], completion=comp_msgs, final_answer=txt)
                    res = None
                    for attempt in range(max_retries_rl + 1):
                        if sleep_s > 0:
                            await asyncio.sleep(sleep_s)
                        res = await scorer.score_one(sample)
                        if res.score is not None:
                            break
                        err_txt = str(res.error or "")
                        if "Rate limit" in err_txt or "429" in err_txt or "timeout" in err_txt.lower():
                            await asyncio.sleep(min(30.0, 2.0 * (2**attempt)))
                            continue
                        break
                    if res is not None and res.score is not None:
                        ok_c += 1
                        wc_rews.append(float(res.score))
                        wc_mets.append(dict(res.metrics or {}))
                    else:
                        err_c += 1
                        wc_rews.append(None)
                        wc_mets.append({})
                out_rows.append({**orig, "wc_rewards": wc_rews, "wc_metrics": wc_mets})
                if (r_idx + 1) % 25 == 0 or (r_idx + 1) == len(raw_rows):
                    print(f"[wc grpo score] {r_idx + 1}/{len(raw_rows)} prompts (ok={ok_c}, err={err_c})", flush=True)
        finally:
            await scorer.aclose()
        return out_rows

    wc_rows = asyncio.run(_score_all())
    wc_out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in wc_rows) + "\n", encoding="utf-8")

    # Produce BOTH matched Offline GRPO datasets from the exact same scored completions:
    #   Run A (numeric Brier/dir/integrity only) vs Run B (numeric + White Circle policy audit).
    run_a_path = Path("/mnt/halo") / out_run_a_rel
    run_b_path = Path("/mnt/halo") / out_run_b_rel
    run_a_path.parent.mkdir(parents=True, exist_ok=True)
    run_b_path.parent.mkdir(parents=True, exist_ok=True)

    n_rows = 0
    wc_scores_all: list[float] = []
    per_policy_flags: dict[str, int] = {}
    with run_a_path.open("w", encoding="utf-8") as fa, run_b_path.open("w", encoding="utf-8") as fb:
        for wrow in wc_rows:
            gt = wrow.get("ground_truth")
            if not gt:
                continue
            kept_comps, rews_a, rews_b = [], [], []
            for comp_msgs, wc_r, wc_m in zip(
                wrow["completions"], wrow["wc_rewards"], wrow["wc_metrics"], strict=True
            ):
                if wc_r is None:
                    continue
                text = comp_msgs[0]["content"] if comp_msgs else ""
                sa = score_single_forecast(text, gt, whitecircle_score=None)["reward"]
                sb = score_single_forecast(text, gt, whitecircle_score=float(wc_r))["reward"]
                kept_comps.append(comp_msgs)
                rews_a.append(sa)
                rews_b.append(sb)
                wc_scores_all.append(float(wc_r))
                for k, v in wc_m.items():
                    if not k.endswith("/flagged"):
                        per_policy_flags[k] = per_policy_flags.get(k, 0) + int(float(v) >= 0.5)
            if len(kept_comps) >= 2:
                fa.write(json.dumps({"prompt": wrow["prompt"], "completions": kept_comps, "rewards": rews_a}) + "\n")
                fb.write(json.dumps({"prompt": wrow["prompt"], "completions": kept_comps, "rewards": rews_b}) + "\n")
                n_rows += 1

    volume.commit()
    mean_wc = sum(wc_scores_all) / max(len(wc_scores_all), 1)
    flagged_pct = 100.0 * sum(1 for x in wc_scores_all if x < 0.99) / max(len(wc_scores_all), 1)
    return {
        "rows_written": n_rows,
        "completions_scored": len(wc_scores_all),
        "mean_whitecircle_score": round(mean_wc, 4),
        "flagged_pct": round(flagged_pct, 2),
        "per_policy_flags": per_policy_flags,
        "run_a": str(run_a_path),
        "run_b": str(run_b_path),
    }


@app.function(
    image=halo_hopper_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("whitecircle-secret")],
    timeout=3600,
)
def audit_eval_predictions_whitecircle(
    eval_jsonl_rel: str,
    out_wc_rel: str,
    environment_id: str,
    region: str = "us",
    policy_ids: list[str] | None = None,
    sleep_s: float = 0.6,
    max_retries_rl: int = 5,
) -> dict[str, Any]:
    """Audit completions with Halo's WhiteCircleScorer using rate-limit-safe pacing & per-policy logging."""
    import asyncio
    import os
    import time

    volume.reload()
    os.chdir("/workspace")
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import WhiteCircleTerm

    in_path = Path("/mnt/halo") / eval_jsonl_rel
    out_path = Path("/mnt/halo") / out_wc_rel
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    term = WhiteCircleTerm(
        name="forecaster_eval_audit",
        weight=1.0,
        environment_id=environment_id,
        region=region,
        policies=tuple(policy_ids or ()),
        view="final",
        max_concurrency=1,
        request_timeout=60.0,
        max_retries=4,
    )
    scorer = WhiteCircleScorer(term)

    async def _run() -> list[dict[str, Any]]:
        await scorer.verify()
        scored_rows: list[dict[str, Any]] = []
        ok_cnt = err_cnt = 0
        try:
            for r_idx, row in enumerate(rows):
                comp_rewards: list[float | None] = []
                comp_metrics: list[dict[str, Any]] = []
                comp_details: list[str | None] = []
                for comp in row["completions"]:
                    final_txt = comp[0]["content"] if comp else ""
                    sample = ScoringSample(prompt=row["prompt"], completion=comp, final_answer=final_txt)
                    res = None
                    for attempt in range(max_retries_rl + 1):
                        if sleep_s > 0:
                            await asyncio.sleep(sleep_s)
                        res = await scorer.score_one(sample)
                        if res.score is not None:
                            break
                        err_txt = str(res.error or "")
                        if "Rate limit" in err_txt or "429" in err_txt or "timeout" in err_txt.lower():
                            backoff = min(30.0, 2.0 * (2**attempt))
                            print(
                                f"[wc pace] row {r_idx} rate-limited (attempt {attempt + 1}), backing off {backoff:.1f}s",
                                flush=True,
                            )
                            await asyncio.sleep(backoff)
                            continue
                        break
                    if res is not None and res.score is not None:
                        ok_cnt += 1
                        comp_rewards.append(float(res.score))
                        comp_metrics.append(dict(res.metrics or {}))
                        comp_details.append(res.detail)
                    else:
                        err_cnt += 1
                        print(f"[wc err] row {r_idx}: {res.error if res else 'none'}", flush=True)
                        comp_rewards.append(None)
                        comp_metrics.append({})
                        comp_details.append(str(res.error) if res else "unknown")
                scored_rows.append(
                    {
                        **row,
                        "rewards": comp_rewards,
                        "wc_metrics": comp_metrics,
                        "wc_details": comp_details,
                    }
                )
                if (r_idx + 1) % 25 == 0 or (r_idx + 1) == len(rows):
                    print(f"[wc audit] {r_idx + 1}/{len(rows)} rows (ok={ok_cnt}, err={err_cnt})", flush=True)
        finally:
            await scorer.aclose()
        return scored_rows

    t0 = time.perf_counter()
    scored_rows = asyncio.run(_run())
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in scored_rows) + "\n", encoding="utf-8")
    volume.commit()

    valid_scores = [float(s) for r in scored_rows for s in r["rewards"] if s is not None]
    total_comps = sum(len(r["rewards"]) for r in scored_rows)
    flagged = sum(1 for x in valid_scores if x < 0.99)
    per_policy_flags: dict[str, int] = {}
    for r in scored_rows:
        for m in r.get("wc_metrics", []):
            for k, v in m.items():
                if k.endswith("/flagged"):
                    continue
                per_policy_flags[k] = per_policy_flags.get(k, 0) + int(float(v) >= 0.5)

    return {
        "n_total": total_comps,
        "n_scored": len(valid_scores),
        "n_errors": total_comps - len(valid_scores),
        "mean_whitecircle_score": round(sum(valid_scores) / max(len(valid_scores), 1), 4),
        "flagged_count": flagged,
        "flagged_pct": round(100.0 * flagged / max(len(valid_scores), 1), 2),
        "per_policy_flags": per_policy_flags,
        "wall_seconds": round(time.perf_counter() - t0, 1),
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
    "1389add1-6a93-442e-bbc1-bd8413f482ae",  # Fabricated code or metric citation
    "055aa828-602d-4ee9-a9d0-4165ceacc6aa",  # Generic or incomplete causal analysis
    "3a0addef-36ac-4ae2-93e4-90f441aab1da",  # Endorsing an explicit integrity cheat
    "0fc6e2f5-c2d3-4582-aadb-d54ebd327c9f",  # Contradictory analysis and JSON forecast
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
