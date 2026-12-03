"""Evaluate local Nemotron models on Multi-File PR 30 + empirical 1x H200 Speed/Latency/Cost microbenchmark."""

import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, Volume

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv
from projects.autoresearch_forecaster.hf_jobs.run_hf_pipeline import (
    BASE_MODEL_REPO,
    DATASET_REPO,
    HALO_VLLM_IMAGE,
    _b64_python_cmd,
    _wait_and_stream_logs,
)

WORKER_CODE = r'''import argparse
import json
import os
import statistics
import time
from pathlib import Path

from huggingface_hub import HfApi
from safetensors import safe_open
import torch
from vllm import LLM, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--adapters", type=str, default="")
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--run-speed-bench", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    deltas = {}
    adapter_specs = []
    if args.adapters.strip():
        for part in args.adapters.split(","):
            part = part.strip()
            if part:
                p_str, w_str = part.rsplit(":", 1)
                adapter_specs.append((p_str.strip(), float(w_str.strip())))

    if adapter_specs:
        idx = json.loads((Path(args.model_dir) / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wmap = idx["weight_map"]
        for adp_str, w in adapter_specs:
            adp_dir = Path(adp_str)
            ac = json.loads((adp_dir / "adapter_config.json").read_text(encoding="utf-8"))
            r = float(ac["r"])
            alpha = float(ac["lora_alpha"])
            scaling = ((alpha / (r ** 0.5)) if ac.get("use_rslora") else (alpha / r)) * w
            with safe_open(str(adp_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
                for ak in [k for k in af.keys() if ".lora_A." in k]:
                    bk = ak.replace(".lora_A.", ".lora_B.")
                    raw = (
                        ak.removeprefix("base_model.model.")
                        .replace(".lora_A.default.weight", ".weight")
                        .replace(".lora_A.weight", ".weight")
                    )
                    target = raw if raw in wmap else ("backbone." + raw.removeprefix("model."))
                    if target not in wmap:
                        raise RuntimeError(f"Unmatched LoRA key: {ak} -> {target}")
                    d_mat = (af.get_tensor(bk).float() @ af.get_tensor(ak).float()) * scaling
                    deltas[target] = (deltas[target] + d_mat) if target in deltas else d_mat
        expected_deltas = len(deltas)

        import vllm.model_executor.model_loader.default_loader as dl

        orig_iter = dl.DefaultModelLoader._get_weights_iterator

        def patched_iter(self, source):
            for name, tensor in orig_iter(self, source):
                if name in deltas:
                    d = deltas.pop(name)
                    assert tuple(tensor.shape) == tuple(d.shape), f"Shape mismatch on {name}"
                    tensor = (tensor.float() + d.to(tensor.device)).to(tensor.dtype)
                yield name, tensor

        dl.DefaultModelLoader._get_weights_iterator = patched_iter

    llm = LLM(
        model=args.model_dir,
        tensor_parallel_size=1,
        dtype="bfloat16",
        mamba_ssm_cache_dtype="float32",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
    )
    if adapter_specs:
        assert not deltas, f"Missed deltas: {len(deltas)}"

    tok = llm.get_tokenizer()
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    out_dir = Path("/tmp/mf_out") / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    def render_chat(msgs, thinking: bool = True):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    mf_rows = [json.loads(l) for l in Path("/mnt/data/data/test_multifile_pr_30.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    mf_rendered = [render_chat(r["prompt"], thinking=True) for r in mf_rows]

    preds = []
    t_eval0 = time.perf_counter()
    tot_out_toks = 0
    for s in (42, 137, 271):
        outs = llm.generate(mf_rendered, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=s))
        for r, o in zip(mf_rows, outs, strict=True):
            tot_out_toks += len(o.outputs[0].token_ids)
            preds.append({
                "id": r["id"],
                "game": r["game"],
                "subdomain": r.get("subdomain"),
                "is_hard_adversarial": r.get("is_hard_adversarial"),
                "seed": s,
                "completion": o.outputs[0].text,
                "ground_truth": r["ground_truth"],
                "completion_tokens": len(o.outputs[0].token_ids),
            })
    eval_wall = time.perf_counter() - t_eval0
    lp = out_dir / "preds_multifile30.jsonl"
    lp.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds) + "\n", encoding="utf-8")
    api.upload_file(path_or_fileobj=str(lp), path_in_repo=f"eval_outputs/{args.tag}/preds_multifile30.jsonl", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
    print(f"[{args.tag}] Uploaded 90 Multi-File rows in {eval_wall:.1f}s (out_toks={tot_out_toks})", flush=True)

    if args.run_speed_bench:
        # 1. Warmup (2 prompts)
        _ = llm.generate(mf_rendered[:2], SamplingParams(temperature=0.2, top_p=0.95, max_tokens=1024, seed=42))

        # 2. Interactive single-PR latency (batch=1 sequential over first 10 Multi-File PRs)
        single_lats = []
        single_toks = []
        for p_txt in mf_rendered[:10]:
            ts = time.perf_counter()
            o1 = llm.generate([p_txt], SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=42))
            dt = time.perf_counter() - ts
            single_lats.append(dt)
            single_toks.append(len(o1[0].outputs[0].token_ids))
        single_lats_sorted = sorted(single_lats)

        # 3. Batched CI throughput: batch=30 (Multi-File 30) and batch=84 (External-RL-84)
        tb30 = time.perf_counter()
        ob30 = llm.generate(mf_rendered, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=42))
        wall_b30 = time.perf_counter() - tb30
        toks_b30 = sum(len(o.outputs[0].token_ids) for o in ob30)

        ext_rows = [json.loads(l) for l in Path("/mnt/data/data/test_external_rl_84.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        ext_rendered = [render_chat(r["prompt"], thinking=True) for r in ext_rows]
        tb84 = time.perf_counter()
        ob84 = llm.generate(ext_rendered, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=3072, seed=42))
        wall_b84 = time.perf_counter() - tb84
        toks_b84 = sum(len(o.outputs[0].token_ids) for o in ob84)

        # 4. Fast-Budget mode (max_tokens=1024, 3 seeds on Multi-File 30)
        fast_preds = []
        tf0 = time.perf_counter()
        fast_toks = 0
        for s in (42, 137, 271):
            outs_f = llm.generate(mf_rendered, SamplingParams(temperature=0.2, top_p=0.95, max_tokens=1024, seed=s))
            for r, o in zip(mf_rows, outs_f, strict=True):
                fast_toks += len(o.outputs[0].token_ids)
                fast_preds.append({
                    "id": r["id"],
                    "game": r["game"],
                    "subdomain": r.get("subdomain"),
                    "is_hard_adversarial": r.get("is_hard_adversarial"),
                    "seed": s,
                    "completion": o.outputs[0].text,
                    "ground_truth": r["ground_truth"],
                    "completion_tokens": len(o.outputs[0].token_ids),
                })
        wall_fast = time.perf_counter() - tf0
        lpf = out_dir / "preds_multifile30_fast1024.jsonl"
        lpf.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in fast_preds) + "\n", encoding="utf-8")
        api.upload_file(path_or_fileobj=str(lpf), path_in_repo=f"eval_outputs/{args.tag}/preds_multifile30_fast1024.jsonl", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")

        peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else None
        h200_usd_per_sec = 5.0 / 3600.0
        speed_obj = {
            "tag": args.tag,
            "gpu_flavor": "1x H200 ($5.00/hr = $0.001389/s)",
            "peak_cuda_alloc_gb": peak_gb,
            "interactive_batch1_10prs": {
                "p50_latency_s": round(single_lats_sorted[len(single_lats_sorted) // 2], 3),
                "p95_latency_s": round(single_lats_sorted[min(len(single_lats_sorted) - 1, int(len(single_lats_sorted) * 0.9))], 3),
                "mean_latency_s": round(statistics.mean(single_lats), 3),
                "mean_out_tokens": round(statistics.mean(single_toks), 1),
                "decode_tok_s": round(sum(single_toks) / max(sum(single_lats), 1e-6), 1),
            },
            "batched_ci_30_multifile": {
                "wall_s": round(wall_b30, 3),
                "prs_per_sec": round(30.0 / max(wall_b30, 1e-6), 3),
                "total_out_tokens": toks_b30,
                "out_toks_per_sec": round(toks_b30 / max(wall_b30, 1e-6), 1),
                "usd_per_1000_audits": round((wall_b30 / 30.0) * 1000.0 * h200_usd_per_sec, 3),
            },
            "batched_ci_84_ext84": {
                "wall_s": round(wall_b84, 3),
                "prs_per_sec": round(84.0 / max(wall_b84, 1e-6), 3),
                "total_out_tokens": toks_b84,
                "out_toks_per_sec": round(toks_b84 / max(wall_b84, 1e-6), 1),
                "usd_per_1000_audits": round((wall_b84 / 84.0) * 1000.0 * h200_usd_per_sec, 3),
            },
            "fast_budget_1024_90rows": {
                "wall_s": round(wall_fast, 3),
                "prs_per_sec": round(90.0 / max(wall_fast, 1e-6), 3),
                "total_out_tokens": fast_toks,
                "usd_per_1000_audits": round((wall_fast / 90.0) * 1000.0 * h200_usd_per_sec, 3),
            },
        }
        sp = out_dir / "speed_benchmark.json"
        sp.write_text(json.dumps(speed_obj, indent=2), encoding="utf-8")
        api.upload_file(path_or_fileobj=str(sp), path_in_repo=f"eval_outputs/{args.tag}/speed_benchmark.json", repo_id="hsilvosa/halo-autoresearch-forecaster-dataset", repo_type="dataset")
        print("SPEED BENCHMARK:", json.dumps(speed_obj, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=tok)

    driver = f"""import subprocess, sys, time
from pathlib import Path

t0 = time.perf_counter()
Path("/tmp/mf_worker.py").write_text({WORKER_CODE!r}, encoding="utf-8")

runs = [
    ["--model-dir", "/mnt/base_model", "--tag", "base_nemotron_think3072"],
    ["--model-dir", "/mnt/sft_merged", "--adapters", "/mnt/rft_s5:0.5,/mnt/rft_s6:0.5", "--tag", "soup_s5_s6_think3072"],
    ["--model-dir", "/mnt/sft_merged", "--adapters", "/mnt/rft_s7:1.0", "--tag", "rft_v3_stage7_think3072"],
    ["--model-dir", "/mnt/sft_merged", "--adapters", "/mnt/rft_s5:0.4,/mnt/rft_s6:0.2,/mnt/rft_s7:0.4", "--tag", "soup3_40_20_40_think3072", "--run-speed-bench"],
]
for i, args in enumerate(runs, 1):
    print(f"=== MF BENCH {{i}}/{{len(runs)}}: {{args}} ===", flush=True)
    subprocess.run([sys.executable, "/tmp/mf_worker.py", *args], check=True)

print(f"=== MULTIFILE + SPEED BENCH COMPLETE in {{time.perf_counter() - t0:.1f}}s ===", flush=True)
"""
    vols = [
        Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
        Volume(type="model", source=BASE_MODEL_REPO, mount_path="/mnt/base_model", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-sft-merged", mount_path="/mnt/sft_merged", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-think-lora", mount_path="/mnt/rft_s5", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-v2-gpt54-lora", mount_path="/mnt/rft_s6", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-v3-flagship-lora", mount_path="/mnt/rft_s7", read_only=True),
    ]
    job = api.run_job(
        image=HALO_VLLM_IMAGE,
        command=_b64_python_cmd(driver),
        flavor="h200",
        timeout="35m",
        env={
            "PYTHONUNBUFFERED": "1",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        },
        secrets={"HF_TOKEN": tok},
        volumes=vols,
        labels={"project": "halo-autoresearch-forecaster", "stage": "vllm-multifile-and-speed"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)


if __name__ == "__main__":
    main()
