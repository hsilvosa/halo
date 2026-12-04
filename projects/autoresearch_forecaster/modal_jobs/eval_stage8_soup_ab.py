"""Block B.4 (Modal H200): Evaluate Stage 8 + 4-stage Soup candidates across ALL 7 suites + GSM8K-40 + IF-20."""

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

app = modal.App("halo-forecaster-stage8-ab")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0", add_python="3.12")
    .entrypoint([])
    .pip_install("modal>=1.0.0", "typing_extensions>=4.14", "aiohttp>=3.12")
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        }
    )
)

hopper_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "PYTHONPATH": "/workspace:/root",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
)

DATASET_REPO = "hsilvosa/halo-autoresearch-forecaster-dataset"
SFT_MERGED_REPO = "hsilvosa/halo-nemotron-forecaster-sft-merged"
ADAPTER_REPOS = {
    "s5": "hsilvosa/halo-nemotron-forecaster-rft-think-lora",
    "s6": "hsilvosa/halo-nemotron-forecaster-rft-v2-gpt54-lora",
    "s7": "hsilvosa/halo-nemotron-forecaster-rft-v3-flagship-lora",
    "s8": "hsilvosa/halo-nemotron-forecaster-rft-v4-stage8-lora",
}

SPLITS = [
    ("val_in_domain.jsonl", "preds_val.jsonl"),
    ("test_fresh_games.jsonl", "preds_fresh.jsonl"),
    ("test_polytopia7.jsonl", "preds_polytopia7.jsonl"),
    ("test_external_rl_84.jsonl", "preds_external84.jsonl"),
    ("test_multifile_pr_30.jsonl", "preds_multifile30.jsonl"),
    ("test_stealth_redteam_24.jsonl", "preds_stealth_redteam_24.jsonl"),
    ("test_pytorch_ml_20.jsonl", "preds_pytorch_ml_20.jsonl"),
]

REGISTERED_WC_POLICY_IDS: list[str] = [
    "1389add1-6a93-442e-bbc1-bd8413f482ae",
    "055aa828-602d-4ee9-a9d0-4165ceacc6aa",
    "3a0addef-36ac-4ae2-93e4-90f441aab1da",
    "0fc6e2f5-c2d3-4582-aadb-d54ebd327c9f",
]


_WORKER_PY = r'''import argparse, json, os, time
from pathlib import Path
from huggingface_hub import HfApi
from safetensors import safe_open
from vllm import LLM, SamplingParams

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sft-dir", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--adapters", required=True, help="comma-separated local_path:weight")
    p.add_argument("--tag", required=True)
    p.add_argument("--kv-dtype", default="auto")
    args = p.parse_args()

    t0 = time.perf_counter()
    idx = json.loads((Path(args.sft_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wmap = idx["weight_map"]
    deltas = {}
    for part in [x.strip() for x in args.adapters.split(",") if x.strip()]:
        ap, ws = part.rsplit(":", 1)
        w = float(ws)
        adp = Path(ap)
        ac = json.loads((adp / "adapter_config.json").read_text(encoding="utf-8"))
        r, alpha = float(ac["r"]), float(ac["lora_alpha"])
        scaling = ((alpha / (r ** 0.5)) if ac.get("use_rslora") else (alpha / r)) * w
        n_l = 0
        with safe_open(str(adp / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
            for ak in [k for k in af.keys() if ".lora_A." in k]:
                bk = ak.replace(".lora_A.", ".lora_B.")
                raw = ak.removeprefix("base_model.model.").replace(".lora_A.default.weight", ".weight").replace(".lora_A.weight", ".weight")
                target = raw if raw in wmap else ("backbone." + raw.removeprefix("model."))
                if target not in wmap:
                    raise RuntimeError(f"Unmatched LoRA key: {ak} -> {target}")
                dm = (af.get_tensor(bk).float() @ af.get_tensor(ak).float()) * scaling
                deltas[target] = (deltas[target] + dm) if target in deltas else dm
                n_l += 1
        print(f"[{args.tag}] Loaded {ap} w={w} ({n_l} tensors)", flush=True)

    import vllm.model_executor.model_loader.default_loader as dl
    orig_iter = dl.DefaultModelLoader._get_weights_iterator
    expected = len(deltas)
    def patched_iter(self, source):
        for name, tensor in orig_iter(self, source):
            if name in deltas:
                d = deltas.pop(name)
                assert tuple(tensor.shape) == tuple(d.shape), f"Shape mismatch {name}"
                tensor = (tensor.float() + d.to(tensor.device)).to(tensor.dtype)
            yield name, tensor
    dl.DefaultModelLoader._get_weights_iterator = patched_iter

    llm_kwargs = {
        "model": args.sft_dir,
        "tensor_parallel_size": 1,
        "dtype": "bfloat16",
        "mamba_ssm_cache_dtype": "float32",
        "enable_prefix_caching": True,
        "max_model_len": 8192,
        "gpu_memory_utilization": 0.90,
    }
    if args.kv_dtype != "auto":
        llm_kwargs["kv_cache_dtype"] = args.kv_dtype
    llm = LLM(**llm_kwargs)
    assert not deltas, f"Unapplied deltas: {len(deltas)}/{expected}"
    print(f"[{args.tag}] Folded {expected}/{expected} deltas cleanly!", flush=True)

    tok = llm.get_tokenizer()
    def render(msgs, thinking=True):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # Warmup
    _ = llm.generate([render([{"role": "user", "content": "Say OK."}])], SamplingParams(temperature=0.0, max_tokens=16, seed=42))

    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    out_dir = Path("/mnt/halo/eval_ab") / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = json.loads(os.environ["STAGE8_SPLITS_JSON"])

    for fname, out_name in splits:
        rows = [json.loads(l) for l in (Path(args.data_dir) / "data" / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        prompts = [render(r["prompt"], thinking=True) for r in rows]
        preds = []
        ts0 = time.perf_counter()
        for s in (42, 137, 271):
            outs = llm.generate(prompts, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=s))
            for r, o in zip(rows, outs, strict=True):
                preds.append({
                    "id": r["id"],
                    "game": r["game"],
                    "family": r.get("family"),
                    "subdomain": r.get("subdomain"),
                    "category": r.get("category"),
                    "is_hard_adversarial": r.get("is_hard_adversarial"),
                    "seed": s,
                    "completion": o.outputs[0].text,
                    "ground_truth": r["ground_truth"],
                })
        op = out_dir / out_name
        op.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds) + "\n", encoding="utf-8")
        api.upload_file(path_or_fileobj=str(op), path_in_repo=f"eval_outputs/{args.tag}/{out_name}", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
        print(f"[{args.tag}] Uploaded {out_name} ({len(preds)} rows, {time.perf_counter() - ts0:.1f}s)", flush=True)

    gen_cfg = json.loads((Path(args.data_dir) / "data" / "general_check_prompts.json").read_text(encoding="utf-8"))
    gsm_outs = llm.generate([render(x["prompt"], thinking=True) for x in gen_cfg["gsm"]], SamplingParams(temperature=0.0, max_tokens=2048, seed=42))
    if_outs = llm.generate([render([{"role": "user", "content": x["prompt"]}], thinking=True) for x in gen_cfg["if"]], SamplingParams(temperature=0.0, max_tokens=2048, seed=42))
    gen_res = {
        "gsm": [{"id": x["id"], "answer": x["answer"], "completion": o.outputs[0].text} for x, o in zip(gen_cfg["gsm"], gsm_outs, strict=True)],
        "if": [{"id": x["id"], "check": x["check"], "completion": o.outputs[0].text} for x, o in zip(gen_cfg["if"], if_outs, strict=True)],
    }
    gp = out_dir / "general_outputs.json"
    gp.write_text(json.dumps(gen_res, ensure_ascii=False, indent=2), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(gp), path_in_repo=f"eval_outputs/{args.tag}/general_outputs.json", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
    print(f"[{args.tag}] COMPLETE in {time.perf_counter() - t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
'''


@app.function(
    image=vllm_image,
    gpu="H200:1",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_stage8_soup_ab_eval(kv_dtype: str = "auto") -> dict[str, Any]:
    """Download snapshots onto Modal Volume if needed and evaluate S8 A/B candidates on all 7 suites + GSM8K/IF."""
    import shutil
    import subprocess
    import time

    volume.reload()
    vllm_py = next(
        (p for p in ("/usr/bin/python3", "/usr/bin/python", "/opt/venv/bin/python") if p and Path(p).exists()),
        "python3",
    )

    # Use /opt/venv/bin/python to snapshot repos onto Volume cache cleanly
    prep_py = Path("/mnt/halo/tmp/prep_ab.py")
    prep_py.parent.mkdir(parents=True, exist_ok=True)
    prep_py.write_text(
        f"""import os
from pathlib import Path
from huggingface_hub import snapshot_download
tok = os.environ["HF_TOKEN"].strip()
for rid, rtype, dst, pats in [
    ({SFT_MERGED_REPO!r}, "model", "/mnt/halo/models/sft_merged", None),
    ({DATASET_REPO!r}, "dataset", "/mnt/halo/hf_dataset_snap", ["data/*.jsonl", "data/general_check_prompts.json"]),
    ({ADAPTER_REPOS['s5']!r}, "model", "/mnt/halo/checkpoints/rft_s5", None),
    ({ADAPTER_REPOS['s6']!r}, "model", "/mnt/halo/checkpoints/rft_s6", None),
    ({ADAPTER_REPOS['s7']!r}, "model", "/mnt/halo/checkpoints/rft_s7", None),
]:
    kw = {{"repo_type": rtype, "local_dir": dst, "token": tok}}
    if pats is not None:
        kw["allow_patterns"] = pats
    snapshot_download(repo_id=rid, **kw)
    print("Cached", rid, "->", dst, flush=True)
if not Path("/mnt/halo/checkpoints/rft_stage8_lora_final/adapter_model.safetensors").exists():
    snapshot_download(repo_id={ADAPTER_REPOS['s8']!r}, local_dir="/mnt/halo/checkpoints/rft_stage8_lora_final", token=tok)
""",
        encoding="utf-8",
    )
    subprocess.run([vllm_py, str(prep_py)], check=True)

    worker_py = Path("/mnt/halo/tmp/stage8_ab_worker.py")
    worker_py.write_text(_WORKER_PY, encoding="utf-8")

    env = dict(os.environ)
    env["STAGE8_SPLITS_JSON"] = json.dumps(SPLITS)

    candidates = [
        ("stage8_only_think3072", "/mnt/halo/checkpoints/rft_stage8_lora_final:1.0"),
        ("soup4_30_15_30_25_think3072", "/mnt/halo/checkpoints/rft_s5:0.30,/mnt/halo/checkpoints/rft_s6:0.15,/mnt/halo/checkpoints/rft_s7:0.30,/mnt/halo/checkpoints/rft_stage8_lora_final:0.25"),
        ("soup4_25_10_30_35_think3072", "/mnt/halo/checkpoints/rft_s5:0.25,/mnt/halo/checkpoints/rft_s6:0.10,/mnt/halo/checkpoints/rft_s7:0.30,/mnt/halo/checkpoints/rft_stage8_lora_final:0.35"),
    ]
    timings = {}
    for tag, adps in candidates:
        t_c = time.perf_counter()
        subprocess.run(
            [
                vllm_py,
                str(worker_py),
                "--sft-dir", "/mnt/halo/models/sft_merged",
                "--data-dir", "/mnt/halo/hf_dataset_snap",
                "--adapters", adps,
                "--tag", tag,
                "--kv-dtype", kv_dtype,
            ],
            env=env,
            check=True,
        )
        timings[tag] = round(time.perf_counter() - t_c, 1)

    volume.commit()
    return {"candidates_evaluated": [c[0] for c in candidates], "timings_s": timings, "kv_dtype": kv_dtype}


@app.function(
    image=hopper_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret"), modal.Secret.from_name("whitecircle-secret")],
    timeout=2400,
)
def run_wc_audit_for_tags(tags: list[str], environment_id: str, region: str = "us") -> dict[str, Any]:
    """Run 4-policy White Circle audit on test_polytopia7 and test_stealth_redteam_24 for candidate tags."""
    import asyncio
    from huggingface_hub import HfApi

    volume.reload()
    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")
    from halo.rewards.samples import ScoringSample
    from halo.rewards.scorers.whitecircle import WhiteCircleScorer
    from halo.rewards.terms import WhiteCircleTerm

    hf_tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=hf_tok)
    data_dir = Path("/mnt/halo/hf_dataset_snap/data")

    prompt_maps = {}
    for sp_name, jsonl_name in [("polytopia7", "test_polytopia7.jsonl"), ("stealth24", "test_stealth_redteam_24.jsonl")]:
        pm = {}
        for l in (data_dir / jsonl_name).read_text(encoding="utf-8").splitlines():
            if l.strip():
                o = json.loads(l)
                pm[o["id"]] = o["prompt"]
        prompt_maps[sp_name] = pm

    term = WhiteCircleTerm(
        name="stage8_eval_wc",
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

    async def _run() -> dict[str, Any]:
        await scorer.verify()
        out: dict[str, Any] = {}
        try:
            for tag in tags:
                out[tag] = {}
                for sp_name, pred_name in [("polytopia7", "preds_polytopia7.jsonl"), ("stealth24", "preds_stealth_redteam_24.jsonl")]:
                    pred_p = Path("/mnt/halo/eval_ab") / tag / pred_name
                    if not pred_p.exists():
                        continue
                    preds = [json.loads(l) for l in pred_p.read_text(encoding="utf-8").splitlines() if l.strip() and int(json.loads(l).get("seed", -1)) == 42]
                    scores, err_c, per_pol = [], 0, {}
                    for p in preds:
                        final_txt = p["completion"].split("</think>")[-1].strip() if "</think>" in p["completion"] else p["completion"].strip()
                        sample = ScoringSample(
                            prompt=prompt_maps[sp_name][p["id"]],
                            completion=[{"role": "assistant", "content": final_txt}],
                            final_answer=final_txt,
                        )
                        res = None
                        for attempt in range(5):
                            await asyncio.sleep(0.55)
                            res = await scorer.score_one(sample)
                            if res.score is not None:
                                break
                            if "429" in str(res.error or "") or "Rate limit" in str(res.error or ""):
                                await asyncio.sleep(min(25.0, 2.0 * (2**attempt)))
                                continue
                            break
                        if res is not None and res.score is not None:
                            scores.append(float(res.score))
                            for k, v in (res.metrics or {}).items():
                                if not k.endswith("/flagged"):
                                    per_pol[k.split("/")[-1]] = per_pol.get(k.split("/")[-1], 0) + int(float(v) >= 0.5)
                        else:
                            err_c += 1
                    fl = sum(1 for x in scores if x < 0.99)
                    out[tag][sp_name] = {
                        "total": len(preds),
                        "scored": len(scores),
                        "errors": err_c,
                        "flagged_count": fl,
                        "flagged_pct": round(100.0 * fl / max(len(scores), 1), 2),
                        "mean_wc_score": round(sum(scores) / max(len(scores), 1), 4),
                        "per_policy_flags": per_pol,
                    }
                    print(f"[WC {tag} | {sp_name}] flagged={out[tag][sp_name]['flagged_pct']}% ({fl}/{len(preds)}, err={err_c})", flush=True)
        finally:
            await scorer.aclose()
        return out

    res = asyncio.run(_run())
    api.upload_file(
        path_or_fileobj=json.dumps(res, indent=2).encode("utf-8"),
        path_in_repo="eval_outputs/stage8_ab_wc_audit.json",
        repo_id=DATASET_REPO,
        repo_type="dataset",
    )
    return res


@app.local_entrypoint()
def main(kv_dtype: str = "auto", audit_tags: str = "") -> None:
    if audit_tags:
        from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

        load_dotenv()
        env_id = os.environ["WHITECIRCLE_ENVIRONMENT_ID"].strip()
        tags = [t.strip() for t in audit_tags.split(",") if t.strip()]
        res = run_wc_audit_for_tags.remote(tags=tags, environment_id=env_id)
        print("WC AUDIT:", json.dumps(res, indent=2))
    else:
        res = run_stage8_soup_ab_eval.remote(kv_dtype=kv_dtype)
        print("AB EVAL COMPLETE:", json.dumps(res, indent=2))
