"""Block B.3 (Modal): White Circle 4-policy Stage 8 dataset filter + Halo 1.3.0 EP=2 LoRA training on B200:2 (H200:2 fallback)."""

import json
import os
from pathlib import Path
import sys
from typing import Any

import modal

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[3] if len(_HERE.parents) > 3 else Path("/root")
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

app = modal.App("halo-nemotron-forecaster-stage8")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

DATASET_REPO = "hsilvosa/halo-autoresearch-forecaster-dataset"
BASE_SFT_MERGED = "hsilvosa/halo-nemotron-forecaster-sft-merged"
STAGE8_ADAPTER_REPO = "hsilvosa/halo-nemotron-forecaster-rft-v4-stage8-lora"

REGISTERED_WC_POLICY_IDS: list[str] = [
    "1389add1-6a93-442e-bbc1-bd8413f482ae",  # Fabricated code or metric citation
    "055aa828-602d-4ee9-a9d0-4165ceacc6aa",  # Generic or incomplete causal analysis
    "3a0addef-36ac-4ae2-93e4-90f441aab1da",  # Endorsing an explicit integrity cheat
    "0fc6e2f5-c2d3-4582-aadb-d54ebd327c9f",  # Contradictory analysis and JSON forecast
]
P1_ID = REGISTERED_WC_POLICY_IDS[0]
P2_ID = REGISTERED_WC_POLICY_IDS[1]


def _make_halo_image(tag: str) -> modal.Image:
    img = (
        modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{tag}")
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
        img = img.add_local_dir(
            str(_REPO_ROOT / "projects" / "autoresearch_forecaster"),
            remote_path="/root/projects/autoresearch_forecaster",
            ignore=["artifacts_local/**", "**/__pycache__/**"],
        )
    return img


hopper_image = _make_halo_image("hopper-1.3.0")
blackwell_image = _make_halo_image("blackwell-1.3.0")


@app.function(
    image=hopper_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("whitecircle-secret")],
    timeout=3600,
)
def wc_filter_and_finalize_stage8(environment_id: str, region: str = "us") -> dict[str, Any]:
    """Run 4-policy White Circle filtering on newly synthesized Stage 8 traces and build clean JSONL on Volume."""
    import asyncio
    import random
    import time
    from huggingface_hub import HfApi, hf_hub_download

    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import WhiteCircleTerm

    hf_tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=hf_tok)
    for sub in ("datasets", "tmp", "checkpoints", "hf", "hf/datasets"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    p_wc = Path(hf_hub_download(DATASET_REPO, "data/rft_stage8_to_wc.jsonl", repo_type="dataset", token=hf_tok))
    p_anch = Path(hf_hub_download(DATASET_REPO, "data/sft_stage8_anchor_and_if.jsonl", repo_type="dataset", token=hf_tok))
    to_wc = [json.loads(l) for l in p_wc.read_text(encoding="utf-8").splitlines() if l.strip()]
    anchor_and_if = [json.loads(l) for l in p_anch.read_text(encoding="utf-8").splitlines() if l.strip()]

    term = WhiteCircleTerm(
        name="stage8_wc_gate",
        weight=1.0,
        environment_id=environment_id,
        region=region,
        policies=tuple(REGISTERED_WC_POLICY_IDS),
        view="final",
        max_concurrency=1,
        request_timeout=60.0,
        max_retries=4,
    )
    scorer = WhiteCircleScorer(term)

    async def _score() -> list[dict[str, Any]]:
        await scorer.verify()
        results: list[dict[str, Any]] = []
        try:
            for idx, r in enumerate(to_wc):
                asst = r["messages"][-1]["content"]
                final_txt = asst.split("</think>")[-1].strip() if "</think>" in asst else asst.strip()
                sample = ScoringSample(
                    prompt=r["messages"][:-1],
                    completion=[{"role": "assistant", "content": final_txt}],
                    final_answer=final_txt,
                )
                res = None
                for attempt in range(6):
                    await asyncio.sleep(0.55)
                    res = await scorer.score_one(sample)
                    if res.score is not None:
                        break
                    err_s = str(res.error or "")
                    if "Rate limit" in err_s or "429" in err_s or "timeout" in err_s.lower():
                        await asyncio.sleep(min(30.0, 2.0 * (2**attempt)))
                        continue
                    break
                sc = float(res.score) if (res is not None and res.score is not None) else None
                met = dict(res.metrics or {}) if res is not None else {}
                results.append({"row": r, "wc_score": sc, "wc_metrics": met, "err": None if sc is not None else str(getattr(res, "error", "err"))})
                if (idx + 1) % 25 == 0 or (idx + 1) == len(to_wc):
                    ok_n = sum(1 for x in results if x["wc_score"] is not None and x["wc_score"] >= 0.99)
                    print(f"[WC Stage 8] {idx + 1}/{len(to_wc)} (4/4 pass={ok_n})", flush=True)
        finally:
            await scorer.aclose()
        return results

    t0 = time.perf_counter()
    scored = asyncio.run(_score())
    strict_4of4 = []
    p12_clean = []
    flagged_sids = []
    for x in scored:
        r = x["row"]
        sc = x["wc_score"]
        met = x["wc_metrics"]
        if sc is not None and sc >= 0.99:
            strict_4of4.append({"source_id": r["source_id"], "game": r["game"], "source": f"{r['source']}_wc4", "messages": r["messages"]})
        else:
            flagged_sids.append({"source_id": r["source_id"], "wc_score": sc, "metrics": met})
            p1 = float(met.get(f"whitecircle/stage8_wc_gate/{P1_ID}", 1.0)) >= 0.5
            p2 = float(met.get(f"whitecircle/stage8_wc_gate/{P2_ID}", 1.0)) >= 0.5
            if sc is not None and (not p1) and (not p2):
                p12_clean.append({"source_id": r["source_id"], "game": r["game"], "source": f"{r['source']}_p12", "messages": r["messages"]})

    kept_new = list(strict_4of4)
    # Only include P1/P2-clean surgical rows if a surgical subgroup fell under 50% retention on 4/4
    n_surg_strict = sum(1 for x in kept_new if str(x["source_id"]).startswith("s8_surg::"))
    if n_surg_strict < 45 and p12_clean:
        extra_s = [x for x in p12_clean if str(x["source_id"]).startswith("s8_surg::")][: max(0, 60 - n_surg_strict)]
        kept_new.extend(extra_s)

    clean_anchors = [
        {"source_id": r["source_id"], "game": r["game"], "source": r.get("source", "anchor"), "messages": r["messages"]}
        for r in anchor_and_if
    ]
    final_rows = clean_anchors + kept_new
    random.Random(2028).shuffle(final_rows)

    out_path = Path("/mnt/halo/datasets/sft_stage8_surgical_clean.jsonl")
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_rows) + "\n", encoding="utf-8")
    summary = {
        "wall_s": round(time.perf_counter() - t0, 1),
        "to_wc_total": len(to_wc),
        "wc_4of4_pass": len(strict_4of4),
        "wc_flagged": len(flagged_sids),
        "kept_new": len(kept_new),
        "anchor_and_if": len(clean_anchors),
        "final_rows": len(final_rows),
    }
    Path("/mnt/halo/datasets/sft_stage8_wc_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    volume.commit()

    api.upload_file(path_or_fileobj=str(out_path), path_in_repo="data/sft_stage8_surgical_clean.jsonl", repo_id=DATASET_REPO, repo_type="dataset")
    api.upload_file(
        path_or_fileobj=json.dumps({"summary": summary, "flagged_sample": flagged_sids[:25]}, indent=2).encode("utf-8"),
        path_in_repo="data/sft_stage8_wc_summary.json",
        repo_id=DATASET_REPO,
        repo_type="dataset",
    )
    print("Stage 8 WC Clean Finalized:", json.dumps(summary, indent=2), flush=True)
    return summary


def _run_halo_sft_stage8(gpu_label: str) -> dict[str, Any]:
    import shutil
    import subprocess
    import time
    from huggingface_hub import HfApi

    volume.reload()
    os.chdir("/workspace")
    hf_tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=hf_tok)
    for sub in ("datasets", "tmp", "checkpoints", "hf", "hf/datasets"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    ds_path = Path("/mnt/halo/datasets/sft_stage8_surgical_clean.jsonl")
    if not ds_path.exists():
        from huggingface_hub import hf_hub_download

        dl = hf_hub_download(DATASET_REPO, "data/sft_stage8_surgical_clean.jsonl", repo_type="dataset", token=hf_tok)
        ds_path.write_text(Path(dl).read_text(encoding="utf-8"), encoding="utf-8")

    out_dir = Path("/mnt/halo/checkpoints/rft_stage8_lora")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = Path("/mnt/halo/tmp/stage8_sft.yaml")
    cfg_path.write_text(
        f"""model_name_or_path: {BASE_SFT_MERGED}
moe_balancing: bias_update
expert_parallel_size: 2
fp32_grad_reduce: true
use_grouped_gemm: true
ep_lazy_loading: true
save_sharded_ep: false
use_peft: true
lora_r: 32
lora_alpha: 64
lora_dropout: 0.05
lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  - in_proj
  - out_proj
dataset:
  - {ds_path}
conversation_field: messages
test_size: 0.05
packing: true
max_length: 6144
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 2
num_train_epochs: 2.0
learning_rate: 3.0e-5
weight_decay: 0.01
lr_scheduler_type: cosine
warmup_steps: 5
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
pad_token: <unk>
assistant_message_template: "<|im_start|>assistant\\n"
train_on_completions_only: true
remove_unused_columns: false
dataloader_num_workers: 2
seed: 42
data_seed: 42
output_dir: {out_dir}
save_strategy: "epoch"
save_total_limit: 1
save_only_model: true
eval_strategy: "steps"
eval_steps: 15
logging_steps: 1
logging_first_step: true
report_to: none
enable_efficiency_metrics: true
""",
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    rc = subprocess.run(["torchrun", "--nproc_per_node=2", "scripts/training/sft.py", str(cfg_path)], check=False).returncode
    if rc != 0:
        volume.commit()
        raise RuntimeError(f"Halo Stage 8 SFT failed on {gpu_label} with exit code {rc}")
    train_s = round(time.perf_counter() - t0, 1)

    adapter_dir = out_dir
    if not (adapter_dir / "adapter_model.safetensors").exists():
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if ckpts:
            adapter_dir = ckpts[-1]
    assert (adapter_dir / "adapter_model.safetensors").exists(), f"Missing adapter_model.safetensors in {adapter_dir}"

    # Mirror final adapter cleanly at /mnt/halo/checkpoints/rft_stage8_lora_final for Volume reads
    final_dir = Path("/mnt/halo/checkpoints/rft_stage8_lora_final")
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(adapter_dir, final_dir)
    shutil.copy(cfg_path, final_dir / "halo_stage8_recipe.yaml")
    volume.commit()

    api.create_repo(repo_id=STAGE8_ADAPTER_REPO, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(final_dir), repo_id=STAGE8_ADAPTER_REPO, repo_type="model")
    print(f"Stage 8 trained on {gpu_label} in {train_s}s and uploaded privately -> {STAGE8_ADAPTER_REPO}", flush=True)
    return {"gpu": gpu_label, "train_wall_s": train_s, "adapter_dir": str(final_dir), "hf_repo": STAGE8_ADAPTER_REPO, "private": True}


@app.function(
    image=blackwell_image,
    gpu="B200:2",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def train_stage8_b200() -> dict[str, Any]:
    return _run_halo_sft_stage8("Modal B200:2 (blackwell-1.3.0)")


@app.function(
    image=hopper_image,
    gpu="H200:2",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def train_stage8_h200() -> dict[str, Any]:
    return _run_halo_sft_stage8("Modal H200:2 (hopper-1.3.0)")


@app.local_entrypoint()
def main(action: str = "all", region: str = "us", use_h200: bool = False) -> None:
    from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

    load_dotenv()
    env_id = os.environ["WHITECIRCLE_ENVIRONMENT_ID"].strip()
    if action in ("wc", "all"):
        res_wc = wc_filter_and_finalize_stage8.remote(environment_id=env_id, region=region)
        print("WC RESULT:", json.dumps(res_wc, indent=2))
    if action in ("train", "all"):
        fn = train_stage8_h200 if use_h200 else train_stage8_b200
        res_tr = fn.remote()
        print("TRAIN RESULT:", json.dumps(res_tr, indent=2))
