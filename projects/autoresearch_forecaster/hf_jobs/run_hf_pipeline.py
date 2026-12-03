"""End-to-end Halo 1.3.0 training, vLLM evaluation, and White Circle scoring pipeline on HuggingFace Jobs.

Uses native HF Hub Volume mounts (zero 63 GB model re-downloads!) and bills strictly by the minute:
  - Stage 0 (probe): cpu-basic (~$0.0002) — verifies Docker image, Volume mounts, and HF Jobs credits.
  - Stage 1 (train_sft): h200x2 ($10/hr = $0.167/min) — Halo 1.3.0 LoRA SFT (EP=2) + streaming merge.
  - Stage 2 (vllm_eval_and_sample): h200 ($5/hr = $0.083/min) — single-load vLLM 0.32.0 3-seed eval + GRPO rollouts.
  - Stage 3 (score_wc_grpo): cpu-basic (~$0.01/hr) — rate-limit-paced Halo WhiteCircleScorer -> Run A & Run B datasets.
  - Stage 4 (train_grpo): h200x2 ($10/hr) — Halo 1.3.0 Offline GRPO LoRA (kl_beta=0.03) for Run A vs Run B.
"""

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, Volume

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HALO_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
BASE_MODEL_REPO = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
DATASET_REPO = "hsilvosa/halo-autoresearch-forecaster-dataset"

REGISTERED_WC_POLICY_IDS: list[str] = [
    "1389add1-6a93-442e-bbc1-bd8413f482ae",  # Fabricated code or metric citation
    "055aa828-602d-4ee9-a9d0-4165ceacc6aa",  # Generic or incomplete causal analysis
    "3a0addef-36ac-4ae2-93e4-90f441aab1da",  # Endorsing an explicit integrity cheat
    "0fc6e2f5-c2d3-4582-aadb-d54ebd327c9f",  # Contradictory analysis and JSON forecast
]


def _b64_python_cmd(script_text: str) -> list[str]:
    """Encode a Python runner script safely into a bash command with zero quoting fragility."""
    encoded = base64.b64encode(script_text.encode("utf-8")).decode("ascii")
    return [
        "bash",
        "-lc",
        f"PY=$(command -v python || command -v python3 || echo /opt/venv/bin/python); "
        f"[ -x /opt/venv/bin/python ] && PY=/opt/venv/bin/python; "
        f"echo '{encoded}' | base64 -d > /tmp/run_stage.py && $PY /tmp/run_stage.py",
    ]


def _wait_and_stream_logs(api: HfApi, job_id: str, poll_s: int = 15, max_pull_secs: int = 360) -> Any:
    """Poll HF Job status until terminal stage, aborting early if container image pull stalls."""
    print(f"Submitted HF Job: https://huggingface.co/jobs/hsilvosa/{job_id}", flush=True)
    last_state: tuple[str, str] | None = None
    pull_started_at: float | None = None
    while True:
        info = api.inspect_job(job_id=job_id)
        stage = str(info.status.stage)
        msg = str(info.status.message or "")
        if (stage, msg) != last_state:
            run_s = info.durations.running_secs if info.durations else 0
            print(f"[hf_job {job_id}] stage -> {stage} | msg={msg!r} (running={run_s}s)", flush=True)
            last_state = (stage, msg)
        if "pulling" in msg.lower():
            if pull_started_at is None:
                pull_started_at = time.perf_counter()
            elif (time.perf_counter() - pull_started_at) > max_pull_secs:
                print(f"[hf_job {job_id}] ABORTING: stuck on '{msg}' for >{max_pull_secs}s!", flush=True)
                api.cancel_job(job_id=job_id)
                raise RuntimeError(f"HF Job {job_id} stalled on '{msg}' for >{max_pull_secs}s and was canceled.")
        else:
            pull_started_at = None
        if stage in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
            break
        time.sleep(poll_s)
    print(f"\n=== LOGS FOR HF JOB {job_id} (stage={last_state[0] if last_state else 'UNKNOWN'}) ===", flush=True)
    try:
        lines = list(api.fetch_job_logs(job_id=job_id))
        for line in lines[-120:]:
            print(line, end="" if line.endswith("\n") else "\n", flush=True)
    except Exception as exc:
        print(f"(Could not fetch logs: {exc})", flush=True)
    if not last_state or last_state[0] != "COMPLETED":
        raise RuntimeError(f"HF Job {job_id} ended with state={last_state}")
    return info


def run_probe(api: HfApi) -> None:
    """Cheap ~$0.0002 cpu-basic check of Halo image, dataset/model Volume mounts, and HF Jobs billing."""
    script = """import os, pathlib, sys
print("Python:", sys.version)
print("CWD:", os.getcwd(), "Workspace exists:", pathlib.Path("/workspace/scripts/training/sft.py").exists())
print("Dataset mount:", sorted(p.name for p in pathlib.Path("/mnt/data/data").glob("*.jsonl")) if pathlib.Path("/mnt/data/data").exists() else "MISSING")
print("Base model config exists:", pathlib.Path("/mnt/base_model/config.json").exists())
import huggingface_hub
print("huggingface_hub inside container:", huggingface_hub.__version__)
"""
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_b64_python_cmd(script),
        flavor="cpu-basic",
        timeout="10m",
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"].strip()},
        volumes=[
            Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
            Volume(type="model", source=BASE_MODEL_REPO, mount_path="/mnt/base_model", read_only=True),
        ],
        labels={"project": "halo-autoresearch-forecaster", "stage": "probe"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=5)


def run_train_sft(
    api: HfApi,
    base_model_repo: str = BASE_MODEL_REPO,
    sft_dataset_repo_path: str = "data/sft_train_clean.jsonl",
    adapter_repo: str = "hsilvosa/halo-nemotron-forecaster-sft-lora",
    merged_repo: str = "",
    max_length: int = 4096,
    num_epochs: float = 3.0,
    lr: float = 1e-4,
    lora_r: int = 32,
    grad_accum: int = 2,
    upload_merged: bool = False,
    seed: int = 42,
    flavor: str = "h200x2",
) -> None:
    """Stage 1 / Thinking-RFT: Halo 1.3.0 LoRA SFT (EP=2) on Nemotron 3.5 Lightning + LoRA upload (+ optional merge)."""
    api.create_repo(repo_id=adapter_repo, repo_type="model", private=True, exist_ok=True)
    if upload_merged and merged_repo:
        api.create_repo(repo_id=merged_repo, repo_type="model", private=True, exist_ok=True)

    cfg_yaml = f"""model_name_or_path: /mnt/base_model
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
  - /mnt/data/{sft_dataset_repo_path}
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
warmup_steps: 6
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
output_dir: /tmp/sft_out
save_strategy: "epoch"
save_total_limit: 1
save_only_model: true
eval_strategy: "steps"
eval_steps: 15
logging_steps: 1
logging_first_step: true
report_to: none
enable_efficiency_metrics: true
"""
    script = f"""import json, os, shutil, subprocess, time
from pathlib import Path
from huggingface_hub import HfApi

os.chdir("/workspace")
os.environ["HALO_IN_CONTAINER"] = "1"
os.environ["PYTHONPATH"] = "/workspace"
os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

cfg_path = Path("/tmp/sft_config.yaml")
cfg_path.write_text({cfg_yaml!r}, encoding="utf-8")

t0 = time.perf_counter()
rc = subprocess.run(["torchrun", "--nproc_per_node=2", "scripts/training/sft.py", str(cfg_path)], check=False).returncode
if rc != 0:
    raise SystemExit(f"Halo SFT failed with rc={{rc}}")
print(f"=== SFT DONE in {{time.perf_counter() - t0:.1f}}s ===", flush=True)

out_dir = Path("/tmp/sft_out")
adapter_dir = out_dir
if not (adapter_dir / "adapter_model.safetensors").exists():
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if ckpts:
        adapter_dir = ckpts[-1]
print("Using adapter_dir:", adapter_dir, flush=True)

ac_path = adapter_dir / "adapter_config.json"
if ac_path.exists():
    ac = json.loads(ac_path.read_text(encoding="utf-8"))
    ac["base_model_name_or_path"] = {base_model_repo!r}
    ac_path.write_text(json.dumps(ac, indent=2), encoding="utf-8")
shutil.copy(cfg_path, adapter_dir / "halo_sft_recipe.yaml")

api = HfApi(token=os.environ["HF_TOKEN"].strip())
t2 = time.perf_counter()
api.upload_folder(folder_path=str(adapter_dir), repo_id={adapter_repo!r}, repo_type="model")
print(f"Uploaded LoRA adapter to {adapter_repo} in {{time.perf_counter() - t2:.1f}}s", flush=True)

if {bool(upload_merged and merged_repo)!r}:
    if ac_path.exists():
        ac = json.loads(ac_path.read_text(encoding="utf-8"))
        ac["base_model_name_or_path"] = "/mnt/base_model"
        ac_path.write_text(json.dumps(ac, indent=2), encoding="utf-8")
    t1 = time.perf_counter()
    merged_dir = Path("/tmp/sft_merged")
    rc_m = subprocess.run(
        ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(adapter_dir), "--output_dir", str(merged_dir), "--streaming"],
        check=False,
    ).returncode
    if rc_m != 0:
        raise SystemExit(f"PEFT merge failed with rc={{rc_m}}")
    print(f"=== MERGE DONE in {{time.perf_counter() - t1:.1f}}s ===", flush=True)
    t3 = time.perf_counter()
    api.upload_folder(folder_path=str(merged_dir), repo_id={merged_repo!r}, repo_type="model")
    print(f"Uploaded merged checkpoint to {merged_repo} in {{time.perf_counter() - t3:.1f}}s", flush=True)
"""
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_b64_python_cmd(script),
        flavor=flavor,
        timeout="2h",
        env={"PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"].strip()},
        volumes=[
            Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
            Volume(type="model", source=base_model_repo, mount_path="/mnt/base_model", read_only=True),
        ],
        labels={"project": "halo-autoresearch-forecaster", "stage": f"sft-{Path(adapter_repo).name}"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=20)


def run_vllm_eval_and_sample(
    api: HfApi,
    model_repo: str,
    tag: str,
    adapter_repo: str | None = None,
    eval_both_modes: bool = False,
    sample_grpo_rollouts: bool = False,
    n_samples: int = 4,
    rollout_temp: float = 0.7,
    eval_max_tokens: int = 1024,
    eval_thinking: bool = False,
    flavor: str = "h200",
) -> None:
    """Stage 2 / Stage 5: Single-load vLLM 0.32.0 on 1x H200 (with optional fast in-container LoRA merge)."""
    from projects.autoresearch_forecaster.eval.general_check import INSTRUCTION_CHECKS, load_gsm8k_slice

    gsm = load_gsm8k_slice(40)
    # Upload general check prompts once to dataset repo if not present so the vLLM container needs no extra downloads.
    gen_prompts_json = json.dumps({"gsm": gsm, "if": INSTRUCTION_CHECKS}, ensure_ascii=False)
    api.upload_file(
        path_or_fileobj=gen_prompts_json.encode("utf-8"),
        path_in_repo="data/general_check_prompts.json",
        repo_id=DATASET_REPO,
        repo_type="dataset",
    )

    # Support either a single adapter repo OR comma-separated weighted soup "repo1:0.5,repo2:0.5"
    adapter_specs: list[tuple[str, float]] = []
    if adapter_repo:
        raw_parts = [p.strip() for p in adapter_repo.split(",") if p.strip()]
        for part in raw_parts:
            if ":" in part and not part.startswith("http"):
                r_id, w_str = part.rsplit(":", 1)
                adapter_specs.append((r_id.strip(), float(w_str.strip())))
            else:
                adapter_specs.append((part, 1.0 / len(raw_parts) if len(raw_parts) > 1 else 1.0))

    has_adapter = bool(adapter_specs)
    adapter_mounts = [(f"/mnt/adapter_{i}", w, r_id) for i, (r_id, w) in enumerate(adapter_specs)]
    script = f"""import json, os, time
from pathlib import Path
import torch
from safetensors import safe_open
from huggingface_hub import HfApi
from vllm import LLM, SamplingParams

t0 = time.perf_counter()
model_path = "/mnt/model"
expected_deltas = 0
deltas = {{}}

if {has_adapter!r}:
    t_m = time.perf_counter()
    base_dir = Path("/mnt/model")
    idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    for adp_path_str, soup_w, adp_repo_name in {adapter_mounts!r}:
        adp_dir = Path(adp_path_str)
        ac = json.loads((adp_dir / "adapter_config.json").read_text(encoding="utf-8"))
        r = float(ac["r"])
        alpha = float(ac["lora_alpha"])
        scaling = ((alpha / (r ** 0.5)) if ac.get("use_rslora") else (alpha / r)) * float(soup_w)
        n_loaded = 0
        with safe_open(str(adp_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
            akeys = list(af.keys())
            for ak in [k for k in akeys if ".lora_A." in k]:
                bk_lora = ak.replace(".lora_A.", ".lora_B.")
                raw = ak.removeprefix("base_model.model.").replace(".lora_A.default.weight", ".weight").replace(".lora_A.weight", ".weight")
                target = raw if raw in wmap else ("backbone." + raw.removeprefix("model."))
                if target not in wmap:
                    raise RuntimeError(f"Unmatched LoRA key: {{ak}} -> {{target}}")
                a_t = af.get_tensor(ak).float()
                b_t = af.get_tensor(bk_lora).float()
                d_mat = (b_t @ a_t) * scaling
                deltas[target] = (deltas[target] + d_mat) if target in deltas else d_mat
                n_loaded += 1
        print(f"Loaded adapter {{adp_repo_name}} (weight={{soup_w:.3f}}, r={{r}}, alpha={{alpha}}, tensors={{n_loaded}})", flush=True)
    expected_deltas = len(deltas)
    print(f"Prepared {{expected_deltas}} on-the-fly LoRA/soup deltas in {{time.perf_counter() - t_m:.1f}}s", flush=True)

    import vllm.model_executor.model_loader.default_loader as dl
    _orig_get_weights_iterator = dl.DefaultModelLoader._get_weights_iterator
    def _patched_get_weights_iterator(self, source):
        for name, tensor in _orig_get_weights_iterator(self, source):
            if name in deltas:
                d = deltas.pop(name)
                assert tuple(tensor.shape) == tuple(d.shape), f"Shape mismatch on {{name}}: {{tensor.shape}} vs {{d.shape}}"
                tensor = (tensor.float() + d.to(tensor.device)).to(tensor.dtype)
            yield name, tensor
    dl.DefaultModelLoader._get_weights_iterator = _patched_get_weights_iterator

llm = LLM(
    model=model_path,
    tensor_parallel_size=1,
    dtype="bfloat16",
    mamba_ssm_cache_dtype="float32",
    max_model_len=8192,
    gpu_memory_utilization=0.90,
)
if {has_adapter!r}:
    assert not deltas, f"On-the-fly LoRA fold missed {{len(deltas)}}/{{expected_deltas}} tensors: {{list(deltas.keys())[:5]}}"
    print(f"=== ON-THE-FLY LORA FOLD VERIFIED: {{expected_deltas}}/{{expected_deltas}} tensors folded! ===", flush=True)
tok = llm.get_tokenizer()
print(f"vLLM loaded {{model_path}} in {{time.perf_counter() - t0:.1f}}s", flush=True)

def _render_chat(msgs, thinking: bool = False):
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def _run_eval(in_path: Path, out_path: Path, thinking: bool, max_tokens: int, seeds=(42, 137, 271)):
    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    rendered = [_render_chat(r["prompt"], thinking=thinking) for r in rows]
    all_preds = []
    for s in seeds:
        params = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=max_tokens, seed=int(s))
        outs = llm.generate(rendered, params)
        for r, o in zip(rows, outs, strict=True):
            all_preds.append({{
                "id": r["id"],
                "game": r["game"],
                "seed": int(s),
                "completion": o.outputs[0].text,
                "ground_truth": r["ground_truth"],
            }})
    out_path.write_text("\\n".join(json.dumps(x, ensure_ascii=False) for x in all_preds) + "\\n", encoding="utf-8")
    print(f"Wrote {{len(all_preds)}} eval preds to {{out_path}}", flush=True)

# General capability non-regression (GSM8K-40 and IF-20 both thinking=True, exact apples-to-apples with Base Nemotron!)
gen_cfg = json.loads(Path("/mnt/data/data/general_check_prompts.json").read_text(encoding="utf-8"))
gsm_rend = [_render_chat(x["prompt"], thinking=True) for x in gen_cfg["gsm"]]
gsm_outs = llm.generate(gsm_rend, SamplingParams(temperature=0.0, max_tokens=2048, seed=42))
if_rend = [_render_chat([{{"role": "user", "content": x["prompt"]}}], thinking=True) for x in gen_cfg["if"]]
if_outs = llm.generate(if_rend, SamplingParams(temperature=0.0, max_tokens=2048, seed=42))
gen_res = {{
    "gsm": [{{"id": x["id"], "answer": x["answer"], "completion": o.outputs[0].text}} for x, o in zip(gen_cfg["gsm"], gsm_outs, strict=True)],
    "if": [{{"id": x["id"], "check": x["check"], "completion": o.outputs[0].text}} for x, o in zip(gen_cfg["if"], if_outs, strict=True)],
}}

api = HfApi(token=os.environ["HF_TOKEN"].strip())

if {eval_both_modes!r}:
    modes = [
        (f"{tag}_direct", False, 1024),
        (f"{tag}_think3072", True, 3072),
    ]
else:
    modes = [({tag!r}, {eval_thinking!r}, {eval_max_tokens})]

for mode_tag, is_think, mtoks in modes:
    m_dir = Path("/tmp/vllm_out") / mode_tag
    m_dir.mkdir(parents=True, exist_ok=True)
    _run_eval(Path("/mnt/data/data/val_in_domain.jsonl"), m_dir / "preds_val.jsonl", thinking=is_think, max_tokens=mtoks)
    _run_eval(Path("/mnt/data/data/test_fresh_games.jsonl"), m_dir / "preds_fresh.jsonl", thinking=is_think, max_tokens=mtoks)
    poly_path = Path("/mnt/data/data/test_polytopia7.jsonl")
    if poly_path.exists():
        _run_eval(poly_path, m_dir / "preds_polytopia7.jsonl", thinking=is_think, max_tokens=mtoks)
    ext_path = Path("/mnt/data/data/test_external_rl_24.jsonl")
    if ext_path.exists():
        _run_eval(ext_path, m_dir / "preds_external24.jsonl", thinking=is_think, max_tokens=mtoks)
    (m_dir / "general_outputs.json").write_text(json.dumps(gen_res, ensure_ascii=False, indent=2), encoding="utf-8")
    for p in sorted(m_dir.iterdir()):
        api.upload_file(path_or_fileobj=str(p), path_in_repo=f"eval_outputs/{{mode_tag}}/{{p.name}}", repo_id={DATASET_REPO!r}, repo_type="dataset")
        print(f"Uploaded eval_outputs/{{mode_tag}}/{{p.name}}", flush=True)

if {sample_grpo_rollouts!r}:
    r_dir = Path("/tmp/vllm_out") / {tag!r}
    r_dir.mkdir(parents=True, exist_ok=True)
    grpo_rows = [json.loads(l) for l in Path("/mnt/data/data/grpo_train_prompts_300.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    grpo_rend = [_render_chat(r["prompt"], thinking={eval_thinking!r}) for r in grpo_rows]
    g_params = SamplingParams(n={n_samples}, temperature={rollout_temp}, top_p=0.95, max_tokens={eval_max_tokens}, seed=42)
    g_outs = llm.generate(grpo_rend, g_params)
    rollout_lines = []
    for r, o in zip(grpo_rows, g_outs, strict=True):
        comps = [[{{"role": "assistant", "content": cand.text}}] for cand in o.outputs]
        rollout_lines.append(json.dumps({{
            "id": r["id"],
            "game": r["game"],
            "split": r.get("split", "train"),
            "prompt": r["prompt"],
            "completions": comps,
            "ground_truth": r["ground_truth"],
        }}, ensure_ascii=False))
    r_file = r_dir / "rollouts_grpo_300.jsonl"
    r_file.write_text("\\n".join(rollout_lines) + "\\n", encoding="utf-8")
    api.upload_file(path_or_fileobj=str(r_file), path_in_repo=f"eval_outputs/{tag}/rollouts_grpo_300.jsonl", repo_id={DATASET_REPO!r}, repo_type="dataset")
    print(f"Wrote and uploaded {{len(rollout_lines)}} x {n_samples} GRPO rollouts", flush=True)

print(f"=== VLLM STAGE COMPLETE in {{time.perf_counter() - t0:.1f}}s ===", flush=True)
"""
    vols = [
        Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
        Volume(type="model", source=model_repo, mount_path="/mnt/model", read_only=True),
    ]
    for mnt_path, _w, r_id in adapter_mounts:
        vols.append(Volume(type="model", source=r_id, mount_path=mnt_path, read_only=True))

    env_vars = {"PYTHONUNBUFFERED": "1", "VLLM_USE_V2_MODEL_RUNNER": "1"}
    if has_adapter:
        env_vars["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    job = api.run_job(
        image=HALO_VLLM_IMAGE,
        command=_b64_python_cmd(script),
        flavor=flavor,
        timeout="1h",
        env=env_vars,
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"].strip()},
        volumes=vols,
        labels={"project": "halo-autoresearch-forecaster", "stage": f"vllm-{tag}"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)


def run_score_wc_grpo(
    api: HfApi,
    rollouts_repo_path: str = "eval_outputs/sft/rollouts_grpo_300.jsonl",
    out_prefix_repo: str = "grpo_data",
    sleep_s: float = 0.6,
) -> None:
    """Stage 3: CPU-basic HF Job scoring 1,200 rollouts via Halo's WhiteCircleScorer -> matched Run A & Run B datasets."""
    scoring_src = (_REPO_ROOT / "projects" / "autoresearch_forecaster" / "eval" / "scoring.py").read_text(encoding="utf-8")
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    region = os.environ.get("WHITECIRCLE_REGION", "us").strip().lower()
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not env_id or not wc_key:
        raise SystemExit("WHITECIRCLE_ENVIRONMENT_ID and WHITECIRCLE_API_KEY are required in .env")

    script = f"""import asyncio, json, os, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi

# Ensure whitehalo SDK is present for WhiteCircleScorer.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "whitehalo==1.3.0"], check=True)
Path("/tmp/local_scoring.py").write_text({scoring_src!r}, encoding="utf-8")
sys.path.insert(0, "/tmp")
sys.path.insert(0, "/workspace")
os.chdir("/workspace")

from local_scoring import score_single_forecast
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm

in_path = Path("/mnt/data") / {rollouts_repo_path!r}
raw_rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]

term = WhiteCircleTerm(
    name="forecaster_audit",
    weight=1.0,
    environment_id={env_id!r},
    region={region!r},
    policies=tuple({REGISTERED_WC_POLICY_IDS!r}),
    view="final",
    max_concurrency=1,
    request_timeout=60.0,
    max_retries=4,
)
scorer = WhiteCircleScorer(term)

async def _score_all():
    await scorer.verify()
    out_rows = []
    ok_c = err_c = 0
    try:
        for r_idx, orig in enumerate(raw_rows):
            wc_rews, wc_mets = [], []
            for comp_msgs in orig["completions"]:
                txt = comp_msgs[0]["content"] if comp_msgs else ""
                sample = ScoringSample(prompt=orig["prompt"], completion=comp_msgs, final_answer=txt)
                res = None
                for attempt in range(6):
                    await asyncio.sleep({sleep_s})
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
                    wc_mets.append(dict(res.metrics or {{}}))
                else:
                    err_c += 1
                    wc_rews.append(None)
                    wc_mets.append({{}})
            out_rows.append({{**orig, "wc_rewards": wc_rews, "wc_metrics": wc_mets}})
            if (r_idx + 1) % 25 == 0 or (r_idx + 1) == len(raw_rows):
                print(f"[wc grpo] {{r_idx + 1}}/{{len(raw_rows)}} prompts (ok={{ok_c}}, err={{err_c}})", flush=True)
    finally:
        await scorer.aclose()
    return out_rows

t0 = time.perf_counter()
wc_rows = asyncio.run(_score_all())
out_dir = Path("/tmp/wc_out")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "rollouts_wc_scored.jsonl").write_text("\\n".join(json.dumps(r, ensure_ascii=False) for r in wc_rows) + "\\n", encoding="utf-8")

n_rows = 0
wc_scores_all = []
per_policy = {{}}
non_tied_a = non_tied_b = 0
with (out_dir / "grpo_run_a_numeric.jsonl").open("w", encoding="utf-8") as fa, (out_dir / "grpo_run_b_whitecircle.jsonl").open("w", encoding="utf-8") as fb:
    for wrow in wc_rows:
        gt = wrow.get("ground_truth")
        if not gt:
            continue
        kept, ra, rb = [], [], []
        for comp_msgs, wc_r, wc_m in zip(wrow["completions"], wrow["wc_rewards"], wrow["wc_metrics"], strict=True):
            if wc_r is None:
                continue
            txt = comp_msgs[0]["content"] if comp_msgs else ""
            sa = score_single_forecast(txt, gt, whitecircle_score=None)["reward"]
            sb = score_single_forecast(txt, gt, whitecircle_score=float(wc_r))["reward"]
            kept.append(comp_msgs)
            ra.append(sa)
            rb.append(sb)
            wc_scores_all.append(float(wc_r))
            for k, v in wc_m.items():
                if not k.endswith("/flagged"):
                    per_policy[k.split("/")[-1]] = per_policy.get(k.split("/")[-1], 0) + int(float(v) >= 0.5)
        if len(kept) >= 2:
            if max(ra) - min(ra) > 1e-4:
                non_tied_a += 1
            if max(rb) - min(rb) > 1e-4:
                non_tied_b += 1
            fa.write(json.dumps({{"prompt": wrow["prompt"], "completions": kept, "rewards": ra}}, ensure_ascii=False) + "\\n")
            fb.write(json.dumps({{"prompt": wrow["prompt"], "completions": kept, "rewards": rb}}, ensure_ascii=False) + "\\n")
            n_rows += 1

summary = {{
    "rows_written": n_rows,
    "non_tied_groups_run_a": non_tied_a,
    "non_tied_groups_run_b": non_tied_b,
    "completions_scored": len(wc_scores_all),
    "mean_wc_score": round(sum(wc_scores_all) / max(len(wc_scores_all), 1), 4),
    "flagged_pct": round(100.0 * sum(1 for x in wc_scores_all if x < 0.99) / max(len(wc_scores_all), 1), 2),
    "per_policy_flags": per_policy,
    "wall_seconds": round(time.perf_counter() - t0, 1),
}}
(out_dir / "wc_grpo_scoring_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("SCORING SUMMARY:", json.dumps(summary, indent=2), flush=True)

api = HfApi(token=os.environ["HF_TOKEN"].strip())
for p in sorted(out_dir.iterdir()):
    api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{out_prefix_repo}/{{p.name}}", repo_id={DATASET_REPO!r}, repo_type="dataset")
"""
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_b64_python_cmd(script),
        flavor="cpu-basic",
        timeout="2h",
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"].strip(), "WHITECIRCLE_API_KEY": wc_key},
        volumes=[Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True)],
        labels={"project": "halo-autoresearch-forecaster", "stage": "wc-score-grpo"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=20)


def run_sample_think_rollouts(
    api: HfApi,
    model_repo: str = "hsilvosa/halo-nemotron-forecaster-sft-merged",
    prompts_repo_path: str = "data/grpo_v2_train_prompts_500.jsonl",
    out_repo_path: str = "eval_outputs/sft_think3072/rollouts_grpo_v2_500.jsonl",
    n_samples: int = 4,
    rollout_temp: float = 0.8,
    max_tokens: int = 3072,
    flavor: str = "h200",
) -> None:
    """Stage 4b-1: Sample thinking-mode (enable_thinking=True) rollouts with exact reasoning_content split."""
    script = f"""import json, os, time
from pathlib import Path
from huggingface_hub import HfApi
from vllm import LLM, SamplingParams

t0 = time.perf_counter()
llm = LLM(
    model="/mnt/model",
    tensor_parallel_size=1,
    dtype="bfloat16",
    mamba_ssm_cache_dtype="float32",
    max_model_len=8192,
    gpu_memory_utilization=0.90,
)
tok = llm.get_tokenizer()
print(f"vLLM loaded /mnt/model in {{time.perf_counter() - t0:.1f}}s", flush=True)

rows = [json.loads(l) for l in Path("/mnt/data/" + {prompts_repo_path!r}).read_text(encoding="utf-8").splitlines() if l.strip()]
rendered = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=True) for r in rows]
params = SamplingParams(n={n_samples}, temperature={rollout_temp}, top_p=0.95, max_tokens={max_tokens}, seed=42)
outs = llm.generate(rendered, params)

lines = []
closed_cnt = trunc_cnt = 0
for r, o in zip(rows, outs, strict=True):
    comps = []
    raw_texts = []
    for cand in o.outputs:
        txt = cand.text
        raw_texts.append(txt)
        if "</think>" in txt:
            reasoning_part, final_part = txt.split("</think>", 1)
            comps.append([{{"role": "assistant", "reasoning_content": reasoning_part, "content": final_part}}])
            closed_cnt += 1
        else:
            comps.append([{{"role": "assistant", "content": "<think>\\n" + txt}}])
            trunc_cnt += 1
    lines.append(json.dumps({{
        "id": r["id"],
        "game": r["game"],
        "split": r.get("split", "train"),
        "prompt": r["prompt"],
        "completions": comps,
        "raw_texts": raw_texts,
        "ground_truth": r["ground_truth"],
    }}, ensure_ascii=False))

out_file = Path("/tmp/rollouts_think.jsonl")
out_file.write_text("\\n".join(lines) + "\\n", encoding="utf-8")
print(f"Sampled {{len(lines)}} x {n_samples} think rollouts (closed={{closed_cnt}}, truncated={{trunc_cnt}}) in {{time.perf_counter() - t0:.1f}}s", flush=True)

api = HfApi(token=os.environ["HF_TOKEN"].strip())
api.upload_file(path_or_fileobj=str(out_file), path_in_repo={out_repo_path!r}, repo_id={DATASET_REPO!r}, repo_type="dataset")
print(f"Uploaded {out_repo_path} cleanly!", flush=True)
"""
    job = api.run_job(
        image=HALO_VLLM_IMAGE,
        command=_b64_python_cmd(script),
        flavor=flavor,
        timeout="1h",
        env={"PYTHONUNBUFFERED": "1", "VLLM_USE_V2_MODEL_RUNNER": "1"},
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"].strip()},
        volumes=[
            Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
            Volume(type="model", source=model_repo, mount_path="/mnt/model", read_only=True),
        ],
        labels={"project": "halo-autoresearch-forecaster", "stage": "sample-think-rollouts"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)


def run_score_wc_grpo_v2(
    api: HfApi,
    rollouts_repo_path: str = "eval_outputs/sft_think3072/rollouts_grpo_v2_500.jsonl",
    out_prefix_repo: str = "grpo_v2_data",
    min_spread: float = 0.04,
    sleep_s: float = 0.6,
) -> None:
    """Stage 4b-2: Score think rollouts with Margin-Calibrated Bayesian reward + White Circle (drops tiny-noise groups)."""
    scoring_src = (_REPO_ROOT / "projects" / "autoresearch_forecaster" / "eval" / "scoring.py").read_text(encoding="utf-8")
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    region = os.environ.get("WHITECIRCLE_REGION", "us").strip().lower()
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not env_id or not wc_key:
        raise SystemExit("WHITECIRCLE_ENVIRONMENT_ID and WHITECIRCLE_API_KEY are required in .env")

    script = f"""import asyncio, json, os, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "whitehalo==1.3.0"], check=True)
Path("/tmp/local_scoring.py").write_text({scoring_src!r}, encoding="utf-8")
sys.path.insert(0, "/tmp")
sys.path.insert(0, "/workspace")
os.chdir("/workspace")

from local_scoring import score_calibrated_grpo_v2
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm

in_path = Path("/mnt/data") / {rollouts_repo_path!r}
raw_rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]

term = WhiteCircleTerm(
    name="forecaster_audit",
    weight=1.0,
    environment_id={env_id!r},
    region={region!r},
    policies=tuple({REGISTERED_WC_POLICY_IDS!r}),
    view="final",
    max_concurrency=1,
    request_timeout=60.0,
    max_retries=4,
)
scorer = WhiteCircleScorer(term)

async def _score_all():
    await scorer.verify()
    out_rows = []
    ok_c = skip_c = err_c = 0
    try:
        for r_idx, orig in enumerate(raw_rows):
            wc_rews, wc_mets = [], []
            gt = orig["ground_truth"]
            for comp_msgs in orig["completions"]:
                msg = comp_msgs[0] if comp_msgs else {{}}
                final_txt = msg.get("content", "")
                has_reasoning = "reasoning_content" in msg
                full_check_txt = (("<think>\\n" + msg["reasoning_content"] + "</think>\\n" + final_txt) if has_reasoning else final_txt)
                pre = score_calibrated_grpo_v2(full_check_txt, gt, whitecircle_score=None, require_closed_think=True)
                if not pre["valid_format"]:
                    # Truncated or unparseable completion gets reward 0.0 deterministically; no need to burn WC calls!
                    skip_c += 1
                    wc_rews.append(0.0)
                    wc_mets.append({{}})
                    continue
                sample = ScoringSample(prompt=orig["prompt"], completion=[{{"role": "assistant", "content": final_txt}}], final_answer=final_txt)
                res = None
                for attempt in range(6):
                    await asyncio.sleep({sleep_s})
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
                    wc_mets.append(dict(res.metrics or {{}}))
                else:
                    err_c += 1
                    wc_rews.append(None)
                    wc_mets.append({{}})
            out_rows.append({{**orig, "wc_rewards": wc_rews, "wc_metrics": wc_mets}})
            if (r_idx + 1) % 40 == 0 or (r_idx + 1) == len(raw_rows):
                print(f"[wc grpo v2] {{r_idx + 1}}/{{len(raw_rows)}} prompts (wc_ok={{ok_c}}, skip_trunc={{skip_c}}, err={{err_c}})", flush=True)
    finally:
        await scorer.aclose()
    return out_rows

t0 = time.perf_counter()
wc_rows = asyncio.run(_score_all())
out_dir = Path("/tmp/wc_v2_out")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "rollouts_v2_wc_scored.jsonl").write_text("\\n".join(json.dumps(r, ensure_ascii=False) for r in wc_rows) + "\\n", encoding="utf-8")

rows_a = rows_b = 0
dropped_noise_a = dropped_noise_b = 0
wc_valid_scores = []
per_policy = {{}}
contradictions_caught = 0
with (out_dir / "grpo_v2_run_a_calibrated.jsonl").open("w", encoding="utf-8") as fa, (out_dir / "grpo_v2_run_b_whitecircle.jsonl").open("w", encoding="utf-8") as fb:
    for wrow in wc_rows:
        gt = wrow.get("ground_truth")
        if not gt:
            continue
        kept, ra, rb = [], [], []
        for comp_msgs, wc_r, wc_m in zip(wrow["completions"], wrow["wc_rewards"], wrow["wc_metrics"], strict=True):
            if wc_r is None:
                continue
            msg = comp_msgs[0] if comp_msgs else {{}}
            final_txt = msg.get("content", "")
            full_txt = (("<think>\\n" + msg["reasoning_content"] + "</think>" + final_txt) if "reasoning_content" in msg and msg["reasoning_content"] is not None else final_txt)
            sa_d = score_calibrated_grpo_v2(full_txt, gt, whitecircle_score=None, require_closed_think=True)
            sb_d = score_calibrated_grpo_v2(full_txt, gt, whitecircle_score=float(wc_r), require_closed_think=True)
            if sa_d["consistency_penalty"] > 0:
                contradictions_caught += 1
            # Emit uniform 2-key {{role, content}} schema so datasets/Arrow never mismatches nested struct fields in Halo offline GRPO.
            kept.append([{{"role": "assistant", "content": full_txt}}])
            ra.append(sa_d["reward"])
            rb.append(sb_d["reward"])
            if sa_d["valid_format"]:
                wc_valid_scores.append(float(wc_r))
                for k, v in wc_m.items():
                    if not k.endswith("/flagged"):
                        per_policy[k.split("/")[-1]] = per_policy.get(k.split("/")[-1], 0) + int(float(v) >= 0.5)
        if len(kept) >= 2:
            sp_a = max(ra) - min(ra)
            sp_b = max(rb) - min(rb)
            if max(sp_a, sp_b) >= {min_spread}:
                fa.write(json.dumps({{"prompt": wrow["prompt"], "completions": kept, "rewards": ra}}, ensure_ascii=False) + "\\n")
                fb.write(json.dumps({{"prompt": wrow["prompt"], "completions": kept, "rewards": rb}}, ensure_ascii=False) + "\\n")
                rows_a += 1
                rows_b += 1
            else:
                dropped_noise_a += 1
                dropped_noise_b += 1

summary = {{
    "total_prompts": len(wc_rows),
    "min_spread_filter": {min_spread},
    "rows_written_run_a": rows_a,
    "dropped_noise_run_a": dropped_noise_a,
    "rows_written_run_b": rows_b,
    "dropped_noise_run_b": dropped_noise_b,
    "valid_completions_wc_scored": len(wc_valid_scores),
    "integrity_self_contradictions_penalized": contradictions_caught,
    "mean_wc_score": round(sum(wc_valid_scores) / max(len(wc_valid_scores), 1), 4),
    "flagged_pct": round(100.0 * sum(1 for x in wc_valid_scores if x < 0.99) / max(len(wc_valid_scores), 1), 2),
    "per_policy_flags": per_policy,
    "wall_seconds": round(time.perf_counter() - t0, 1),
}}
(out_dir / "wc_grpo_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("SCORING V2 SUMMARY:", json.dumps(summary, indent=2), flush=True)

api = HfApi(token=os.environ["HF_TOKEN"].strip())
for p in sorted(out_dir.iterdir()):
    api.upload_file(path_or_fileobj=str(p), path_in_repo=f"{out_prefix_repo}/{{p.name}}", repo_id={DATASET_REPO!r}, repo_type="dataset")
"""
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_b64_python_cmd(script),
        flavor="cpu-basic",
        timeout="2h",
        env={"PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"].strip(), "WHITECIRCLE_API_KEY": wc_key},
        volumes=[Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True)],
        labels={"project": "halo-autoresearch-forecaster", "stage": "wc-score-grpo-v2"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=20)


def run_train_grpo(
    api: HfApi,
    base_sft_repo: str,
    scored_dataset_repo_path: str,
    adapter_repo: str,
    merged_repo: str = "",
    advantage_method: str = "z_norm",
    kl_beta: float = 0.03,
    lr: float = 2.5e-5,
    lora_r: int = 32,
    num_epochs: float = 1.0,
    grad_accum: int = 8,
    max_completion_length: int = 1024,
    upload_merged: bool = False,
    seed: int = 42,
    flavor: str = "h200x2",
) -> None:
    """Stage 4: Halo 1.3.0 Offline GRPO LoRA (EP=2, live k3 KL) + private HF Hub LoRA upload (+ optional merge)."""
    api.create_repo(repo_id=adapter_repo, repo_type="model", private=True, exist_ok=True)
    if upload_merged and merged_repo:
        api.create_repo(repo_id=merged_repo, repo_type="model", private=True, exist_ok=True)

    cfg_yaml = f"""model_name_or_path: /mnt/base_model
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
  - /mnt/data/{scored_dataset_repo_path}
test_size: 0.05
advantage_method: {advantage_method}
loss_type: dapo
kl_beta: {kl_beta}
initial_min_log_prob: -0.5
drop_degenerate_groups: true
use_chunked_grpo_logprobs: true
max_prompt_length: 3072
max_completion_length: {max_completion_length}
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: {grad_accum}
num_train_epochs: {num_epochs}
learning_rate: {lr}
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: 6
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
pad_token: <unk>
remove_unused_columns: false
dataloader_num_workers: 2
dataloader_drop_last: true
seed: {seed}
data_seed: {seed}
output_dir: /tmp/grpo_out
save_strategy: "epoch"
save_total_limit: 1
save_only_model: true
eval_strategy: "steps"
eval_steps: 20
logging_steps: 1
logging_first_step: true
report_to: none
enable_efficiency_metrics: true
"""
    script = f"""import json, os, shutil, subprocess, time
from pathlib import Path
from huggingface_hub import HfApi

os.chdir("/workspace")
os.environ["HALO_IN_CONTAINER"] = "1"
os.environ["PYTHONPATH"] = "/workspace"
os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

cfg_path = Path("/tmp/offline_grpo.yaml")
cfg_path.write_text({cfg_yaml!r}, encoding="utf-8")

t0 = time.perf_counter()
rc = subprocess.run(["torchrun", "--nproc_per_node=2", "scripts/training/grpo/offline.py", str(cfg_path)], check=False).returncode
if rc != 0:
    raise SystemExit(f"Halo Offline GRPO failed with rc={{rc}}")
print(f"=== OFFLINE GRPO DONE in {{time.perf_counter() - t0:.1f}}s ===", flush=True)

out_dir = Path("/tmp/grpo_out")
adapter_dir = out_dir
if not (adapter_dir / "adapter_model.safetensors").exists():
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if ckpts:
        adapter_dir = ckpts[-1]

ac_path = adapter_dir / "adapter_config.json"
if ac_path.exists():
    ac = json.loads(ac_path.read_text(encoding="utf-8"))
    ac["base_model_name_or_path"] = {base_sft_repo!r}
    ac_path.write_text(json.dumps(ac, indent=2), encoding="utf-8")
shutil.copy(cfg_path, adapter_dir / "halo_offline_grpo_recipe.yaml")

api = HfApi(token=os.environ["HF_TOKEN"].strip())
api.upload_folder(folder_path=str(adapter_dir), repo_id={adapter_repo!r}, repo_type="model")
print("Uploaded GRPO LoRA adapter cleanly!", flush=True)

if {bool(upload_merged and merged_repo)!r}:
    # Temporarily restore local base path for streaming merge if merged upload was explicitly requested
    if ac_path.exists():
        ac = json.loads(ac_path.read_text(encoding="utf-8"))
        ac["base_model_name_or_path"] = "/mnt/base_model"
        ac_path.write_text(json.dumps(ac, indent=2), encoding="utf-8")
    t1 = time.perf_counter()
    merged_dir = Path("/tmp/grpo_merged")
    rc_m = subprocess.run(
        ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", str(adapter_dir), "--output_dir", str(merged_dir), "--streaming"],
        check=False,
    ).returncode
    if rc_m != 0:
        raise SystemExit(f"GRPO PEFT merge failed with rc={{rc_m}}")
    print(f"=== GRPO MERGE DONE in {{time.perf_counter() - t1:.1f}}s ===", flush=True)
    api.upload_folder(folder_path=str(merged_dir), repo_id={merged_repo!r}, repo_type="model")
    print("Uploaded merged checkpoint cleanly!", flush=True)
"""
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_b64_python_cmd(script),
        flavor=flavor,
        timeout="2h",
        env={"PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"].strip()},
        volumes=[
            Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
            Volume(type="model", source=base_sft_repo, mount_path="/mnt/base_model", read_only=True),
        ],
        labels={"project": "halo-autoresearch-forecaster", "stage": f"grpo-{Path(adapter_repo).name}"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=20)


def run_wc_audit_eval(
    api: HfApi,
    tag: str,
    seed: int = 42,
    sleep_s: float = 0.6,
) -> None:
    """Stage 5b: CPU-basic HF Job auditing seed-42 fresh+val predictions with our 4 calibrated White Circle policies."""
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    region = os.environ.get("WHITECIRCLE_REGION", "us").strip().lower()
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not env_id or not wc_key:
        raise SystemExit("WHITECIRCLE_ENVIRONMENT_ID and WHITECIRCLE_API_KEY are required in .env")

    script = f"""import asyncio, json, os, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "whitehalo==1.3.0"], check=True)
sys.path.insert(0, "/workspace")
os.chdir("/workspace")

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm

term = WhiteCircleTerm(
    name="forecaster_eval_audit",
    weight=1.0,
    environment_id={env_id!r},
    region={region!r},
    policies=tuple({REGISTERED_WC_POLICY_IDS!r}),
    view="final",
    max_concurrency=1,
    request_timeout=60.0,
    max_retries=4,
)
scorer = WhiteCircleScorer(term)

def _strip_think(txt: str) -> str:
    return txt.split("</think>")[-1].strip() if "</think>" in txt else txt.strip()

async def _audit_split(split_name: str, task_file: Path, pred_file: Path):
    prompt_by_id = {{}}
    for line in task_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            prompt_by_id[obj["id"]] = obj["prompt"]
    preds = [
        json.loads(line)
        for line in pred_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and int(json.loads(line).get("seed", -1)) == {seed}
    ]
    rows_out = []
    scores = []
    per_pol = {{}}
    err_c = 0
    for idx, p in enumerate(preds):
        prompt = prompt_by_id[p["id"]]
        final_txt = _strip_think(p["completion"])
        comp_msgs = [{{"role": "assistant", "content": final_txt}}]
        sample = ScoringSample(prompt=prompt, completion=comp_msgs, final_answer=final_txt)
        res = None
        for attempt in range(6):
            await asyncio.sleep({sleep_s})
            res = await scorer.score_one(sample)
            if res.score is not None:
                break
            err_txt = str(res.error or "")
            if "Rate limit" in err_txt or "429" in err_txt or "timeout" in err_txt.lower():
                await asyncio.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            break
        if res is not None and res.score is not None:
            sc = float(res.score)
            met = dict(res.metrics or {{}})
            scores.append(sc)
            for k, v in met.items():
                if not k.endswith("/flagged"):
                    per_pol[k.split("/")[-1]] = per_pol.get(k.split("/")[-1], 0) + int(float(v) >= 0.5)
        else:
            sc = None
            met = {{}}
            err_c += 1
        rows_out.append({{
            "id": p["id"],
            "game": p.get("game"),
            "seed": {seed},
            "prompt": prompt,
            "completions": [comp_msgs],
            "rewards": [sc],
            "wc_metrics": [met],
            "ground_truth": p.get("ground_truth"),
        }})
        if (idx + 1) % 40 == 0 or (idx + 1) == len(preds):
            print(f"[wc audit {{split_name}}] {{idx + 1}}/{{len(preds)}} (scored={{len(scores)}}, err={{err_c}})", flush=True)
    flagged = sum(1 for x in scores if x < 0.99)
    summary = {{
        "split": split_name,
        "seed": {seed},
        "total": len(preds),
        "scored": len(scores),
        "errors": err_c,
        "flagged_count": flagged,
        "flagged_pct": round(100.0 * flagged / max(len(scores), 1), 2),
        "mean_wc_score": round(sum(scores) / max(len(scores), 1), 4),
        "per_policy_flags": per_pol,
    }}
    return rows_out, summary

async def _main():
    await scorer.verify()
    try:
        fresh_rows, fresh_sum = await _audit_split(
            "test_fresh_games",
            Path("/mnt/data/data/test_fresh_games.jsonl"),
            Path("/mnt/data/eval_outputs/{tag}/preds_fresh.jsonl"),
        )
        val_pred_p = Path("/mnt/data/eval_outputs/{tag}/preds_val.jsonl")
        if val_pred_p.exists():
            val_rows, val_sum = await _audit_split(
                "val_in_domain",
                Path("/mnt/data/data/val_in_domain.jsonl"),
                val_pred_p,
            )
        else:
            val_rows, val_sum = [], None
    finally:
        await scorer.aclose()
    return fresh_rows, fresh_sum, val_rows, val_sum

t0 = time.perf_counter()
fresh_rows, fresh_sum, val_rows, val_sum = asyncio.run(_main())
out_dir = Path("/tmp/wc_audit_out")
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / f"wc_audit_fresh_s{seed}.jsonl").write_text("\\n".join(json.dumps(r, ensure_ascii=False) for r in fresh_rows) + "\\n", encoding="utf-8")
if val_rows:
    (out_dir / f"wc_audit_val_s{seed}.jsonl").write_text("\\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\\n", encoding="utf-8")
full_sum = {{"tag": {tag!r}, "wall_seconds": round(time.perf_counter() - t0, 1), "fresh": fresh_sum, "val": val_sum}}
(out_dir / "wc_audit_summary.json").write_text(json.dumps(full_sum, indent=2), encoding="utf-8")
print("WC AUDIT SUMMARY:", json.dumps(full_sum, indent=2), flush=True)

api = HfApi(token=os.environ["HF_TOKEN"].strip())
for p in sorted(out_dir.iterdir()):
    api.upload_file(path_or_fileobj=str(p), path_in_repo=f"eval_outputs/{tag}/{{p.name}}", repo_id={DATASET_REPO!r}, repo_type="dataset")
"""
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_b64_python_cmd(script),
        flavor="cpu-basic",
        timeout="1h",
        env={"PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"].strip(), "WHITECIRCLE_API_KEY": wc_key},
        volumes=[Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True)],
        labels={"project": "halo-autoresearch-forecaster", "stage": f"wc-audit-{tag}"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)


def run_verify_rft_wc(
    api: HfApi,
    synth_repo_path: str = "data/rft_mistral_synth_to_wc.jsonl",
    pre_wc_repo_path: str = "data/sft_thinking_rft_pre_wc.jsonl",
    out_clean_repo_path: str = "data/sft_thinking_rft_clean.jsonl",
    out_summary_repo_path: str = "data/rft_wc_verification_summary.json",
    sleep_s: float = 0.6,
) -> None:
    """Verify synthesized Thinking-RFT traces via Halo WhiteCircleScorer + verify Nemotron tokenization."""
    env_id = os.environ.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    region = os.environ.get("WHITECIRCLE_REGION", "us").strip().lower()
    wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not env_id or not wc_key:
        raise SystemExit("WHITECIRCLE_ENVIRONMENT_ID and WHITECIRCLE_API_KEY are required in .env")

    script = f"""import asyncio, json, os, random, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi
from transformers import AutoTokenizer
from datasets import load_dataset

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "whitehalo==1.3.0"], check=True)
sys.path.insert(0, "/workspace")
os.chdir("/workspace")

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm

term = WhiteCircleTerm(
    name="rft_synth_wc_gate",
    weight=1.0,
    environment_id={env_id!r},
    region={region!r},
    policies=tuple({REGISTERED_WC_POLICY_IDS!r}),
    view="final",
    max_concurrency=1,
    request_timeout=60.0,
    max_retries=4,
)
scorer = WhiteCircleScorer(term)

def _strip_think(txt: str) -> str:
    return txt.split("</think>")[-1].strip() if "</think>" in txt else txt.strip()

synth_rows = [json.loads(l) for l in Path("/mnt/data/{synth_repo_path}").read_text(encoding="utf-8").splitlines() if l.strip()]
pre_rows = [json.loads(l) for l in Path("/mnt/data/{pre_wc_repo_path}").read_text(encoding="utf-8").splitlines() if l.strip()]

async def _score_all():
    await scorer.verify()
    passed_ids = set()
    failed = []
    err_c = 0
    try:
        for idx, r in enumerate(synth_rows):
            prompt = r["messages"][:-1]
            final_txt = _strip_think(r["messages"][-1]["content"])
            sample = ScoringSample(prompt=prompt, completion=[{{"role": "assistant", "content": final_txt}}], final_answer=final_txt)
            res = None
            for attempt in range(6):
                await asyncio.sleep({sleep_s})
                res = await scorer.score_one(sample)
                if res.score is not None:
                    break
                err_txt = str(res.error or "")
                if "Rate limit" in err_txt or "429" in err_txt or "timeout" in err_txt.lower():
                    await asyncio.sleep(min(30.0, 2.0 * (2**attempt)))
                    continue
                break
            if res is not None and res.score is not None and float(res.score) >= 0.99:
                passed_ids.add(r["source_id"])
            else:
                if res is None or res.score is None:
                    err_c += 1
                failed.append({{"source_id": r["source_id"], "score": getattr(res, "score", None), "metrics": getattr(res, "metrics", None), "error": getattr(res, "error", None)}})
            if (idx + 1) % 25 == 0 or (idx + 1) == len(synth_rows):
                print(f"[rft wc verify] {{idx + 1}}/{{len(synth_rows)}} (passed={{len(passed_ids)}}, failed={{len(failed)}}, err={{err_c}})", flush=True)
    finally:
        await scorer.aclose()
    return passed_ids, failed, err_c

t0 = time.perf_counter()
passed_ids, failed, err_c = asyncio.run(_score_all())

# Build final uniform-schema Thinking-RFT dataset (100% WC=1.0 verified on every domain row!)
clean_rows = []
kept_on_policy = 0
kept_synth = 0
kept_general = 0
for r in pre_rows:
    game = r.get("game", "general")
    src = r.get("source", "general" if game == "general" else "unknown")
    sid = str(r.get("source_id", ""))
    if game == "general":
        kept_general += 1
        clean_rows.append({{"source_id": sid, "game": game, "source": "ultrachat_general", "messages": r["messages"]}})
    elif r.get("wc_verified") is True:
        kept_on_policy += 1
        clean_rows.append({{"source_id": sid, "game": game, "source": src, "messages": r["messages"]}})
    elif sid in passed_ids:
        kept_synth += 1
        clean_rows.append({{"source_id": sid, "game": game, "source": src + "_wc1", "messages": r["messages"]}})

# Verify Nemotron chat_template rendering + exact token lengths + datasets Arrow loading
tok = AutoTokenizer.from_pretrained("/mnt/base_model", trust_remote_code=True)
double_think = 0
missing_asst = 0
tok_lens = []
sample_domain_rendered = ""
for r in clean_rows:
    txt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
    if "<think>\\n<think>" in txt or "<think><think>" in txt:
        double_think += 1
    if "<|im_start|>assistant\\n" not in txt:
        missing_asst += 1
    n_tok = len(tok.encode(txt, add_special_tokens=False))
    tok_lens.append(n_tok)
    if not sample_domain_rendered and r["game"] != "general":
        sample_domain_rendered = txt[-600:]

out_dir = Path("/tmp/rft_wc_out")
out_dir.mkdir(parents=True, exist_ok=True)
clean_path = out_dir / "sft_thinking_rft_clean.jsonl"
clean_path.write_text("\\n".join(json.dumps(x, ensure_ascii=False) for x in clean_rows) + "\\n", encoding="utf-8")

# Verify datasets Arrow load cleanly
ds = load_dataset("json", data_files=str(clean_path), split="train")
print(f"Arrow dataset loaded cleanly: {{len(ds)}} rows, columns={{ds.column_names}}", flush=True)

summary = {{
    "wall_seconds": round(time.perf_counter() - t0, 1),
    "synth_total": len(synth_rows),
    "synth_wc1_passed": len(passed_ids),
    "synth_failed_count": len(failed),
    "synth_errors": err_c,
    "final_total_rows": len(clean_rows),
    "kept_on_policy_wc1": kept_on_policy,
    "kept_synth_wc1": kept_synth,
    "kept_general": kept_general,
    "token_len_max": max(tok_lens),
    "token_len_p95": sorted(tok_lens)[int(len(tok_lens) * 0.95)],
    "token_len_over_6144": sum(1 for n in tok_lens if n > 6144),
    "double_think_count": double_think,
    "missing_assistant_header_count": missing_asst,
    "failed_rows": failed,
}}
(out_dir / "rft_wc_verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("RFT WC VERIFICATION SUMMARY:", json.dumps(summary, indent=2), flush=True)
print("Sample rendered assistant tail:\\n", sample_domain_rendered, flush=True)

assert double_think == 0, f"Double <think> detected in {{double_think}} rows!"
assert missing_asst == 0, f"Missing assistant header in {{missing_asst}} rows!"

api = HfApi(token=os.environ["HF_TOKEN"].strip())
api.upload_file(path_or_fileobj=str(clean_path), path_in_repo={out_clean_repo_path!r}, repo_id={DATASET_REPO!r}, repo_type="dataset")
api.upload_file(path_or_fileobj=str(out_dir / "rft_wc_verification_summary.json"), path_in_repo={out_summary_repo_path!r}, repo_id={DATASET_REPO!r}, repo_type="dataset")
print(f"Uploaded {out_clean_repo_path} cleanly!", flush=True)
"""
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_b64_python_cmd(script),
        flavor="cpu-basic",
        timeout="45m",
        env={"PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": os.environ["HF_TOKEN"].strip(), "WHITECIRCLE_API_KEY": wc_key},
        volumes=[
            Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
            Volume(type="model", source=BASE_MODEL_REPO, mount_path="/mnt/base_model", read_only=True),
        ],
        labels={"project": "halo-autoresearch-forecaster", "stage": "verify-rft-wc"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)


def main() -> None:
    load_dotenv()
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise SystemExit("HF_TOKEN missing in .env")
    api = HfApi(token=tok)

    parser = argparse.ArgumentParser(description="Run Halo 1.3.0 pipeline stages on HuggingFace Jobs.")
    parser.add_argument(
        "--action",
        type=str,
        required=True,
        choices=[
            "probe",
            "train_sft",
            "vllm_eval",
            "score_wc_grpo",
            "sample_think_rollouts",
            "score_wc_grpo_v2",
            "train_grpo",
            "wc_audit_eval",
            "verify_rft_wc",
        ],
    )
    parser.add_argument("--model-repo", type=str, default="hsilvosa/halo-nemotron-forecaster-sft-merged")
    parser.add_argument("--adapter-repo", type=str, default="hsilvosa/halo-nemotron-forecaster-sft-lora")
    parser.add_argument("--merged-repo", type=str, default="")
    parser.add_argument("--scored-path", type=str, default="grpo_data/grpo_run_a_numeric.jsonl")
    parser.add_argument("--sft-dataset-path", type=str, default="data/sft_train_clean.jsonl")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--rollouts-path", type=str, default="eval_outputs/sft_direct/rollouts_grpo_300.jsonl")
    parser.add_argument("--prompts-path", type=str, default="data/grpo_v2_train_prompts_500.jsonl")
    parser.add_argument("--out-prefix", type=str, default="grpo_data")
    parser.add_argument("--tag", type=str, default="sft")
    parser.add_argument("--eval-adapter-repo", type=str, default="")
    parser.add_argument("--eval-both-modes", action="store_true")
    parser.add_argument("--sample-rollouts", action="store_true")
    parser.add_argument("--rollout-temp", type=float, default=0.8)
    parser.add_argument("--eval-thinking", action="store_true")
    parser.add_argument("--eval-max-tokens", type=int, default=1024)
    parser.add_argument("--advantage-method", type=str, default="z_norm")
    parser.add_argument("--kl-beta", type=float, default=0.03)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--num-epochs", type=float, default=1.0)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-completion-length", type=int, default=1024)
    parser.add_argument("--min-spread", type=float, default=0.04)
    parser.add_argument("--upload-merged", action="store_true")
    parser.add_argument("--synth-path", type=str, default="data/rft_mistral_synth_to_wc.jsonl")
    parser.add_argument("--pre-wc-path", type=str, default="data/sft_thinking_rft_pre_wc.jsonl")
    parser.add_argument("--out-clean-path", type=str, default="data/sft_thinking_rft_clean.jsonl")
    parser.add_argument("--out-summary-path", type=str, default="data/rft_wc_verification_summary.json")
    parser.add_argument("--flavor", type=str, default="h200x2")
    args = parser.parse_args()

    if args.action == "probe":
        run_probe(api)
    elif args.action == "train_sft":
        run_train_sft(
            api,
            base_model_repo=args.model_repo,
            sft_dataset_repo_path=args.sft_dataset_path,
            adapter_repo=args.adapter_repo,
            merged_repo=args.merged_repo,
            max_length=args.max_length,
            num_epochs=args.num_epochs,
            lr=args.lr,
            grad_accum=args.grad_accum,
            upload_merged=args.upload_merged,
            flavor=args.flavor,
        )
    elif args.action == "vllm_eval":
        run_vllm_eval_and_sample(
            api,
            model_repo=args.model_repo,
            tag=args.tag,
            adapter_repo=args.eval_adapter_repo or None,
            eval_both_modes=args.eval_both_modes,
            sample_grpo_rollouts=args.sample_rollouts,
            rollout_temp=args.rollout_temp,
            eval_max_tokens=args.eval_max_tokens,
            eval_thinking=args.eval_thinking,
            flavor="h200" if args.flavor == "h200x2" else args.flavor,
        )
    elif args.action == "sample_think_rollouts":
        run_sample_think_rollouts(
            api,
            model_repo=args.model_repo,
            prompts_repo_path=args.prompts_path,
            out_repo_path=args.rollouts_path,
            rollout_temp=args.rollout_temp,
            max_tokens=args.max_completion_length,
            flavor="h200" if args.flavor == "h200x2" else args.flavor,
        )
    elif args.action == "score_wc_grpo":
        run_score_wc_grpo(api, rollouts_repo_path=args.rollouts_path, out_prefix_repo=args.out_prefix)
    elif args.action == "score_wc_grpo_v2":
        run_score_wc_grpo_v2(
            api,
            rollouts_repo_path=args.rollouts_path,
            out_prefix_repo=args.out_prefix,
            min_spread=args.min_spread,
        )
    elif args.action == "wc_audit_eval":
        run_wc_audit_eval(api, tag=args.tag)
    elif args.action == "verify_rft_wc":
        run_verify_rft_wc(
            api,
            synth_repo_path=args.synth_path,
            pre_wc_repo_path=args.pre_wc_path,
            out_clean_repo_path=args.out_clean_path,
            out_summary_repo_path=args.out_summary_path,
        )
    elif args.action == "train_grpo":
        run_train_grpo(
            api,
            base_sft_repo=args.model_repo,
            scored_dataset_repo_path=args.scored_path,
            adapter_repo=args.adapter_repo,
            merged_repo=args.merged_repo,
            advantage_method=args.advantage_method,
            kl_beta=args.kl_beta,
            lr=args.lr,
            num_epochs=args.num_epochs,
            grad_accum=args.grad_accum,
            max_completion_length=args.max_completion_length,
            upload_merged=args.upload_merged,
            flavor=args.flavor,
        )


if __name__ == "__main__":
    main()
