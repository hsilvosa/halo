"""Batched 3-seed vLLM 0.32.0 evaluation on test_polytopia7.jsonl across Base, Stage 5, and Stage 6 Nemotron 3.5."""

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

EVAL_ONE_WORKER = r'''import argparse
import json
import os
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi
from safetensors import safe_open
from vllm import LLM, SamplingParams


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--adapter-dir", type=str, default="")
    parser.add_argument("--modes", type=str, required=True, help="comma-separated tag:think_0_1:max_tokens")
    args = parser.parse_args()

    poly_path = Path("/mnt/data/data/test_polytopia7.jsonl")
    assert poly_path.exists(), f"Missing {poly_path}"
    rows = [json.loads(l) for l in poly_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(rows)} tasks from {poly_path}", flush=True)

    t0 = time.perf_counter()
    deltas = {}
    expected_deltas = 0
    if args.adapter_dir:
        t_m = time.perf_counter()
        base_dir = Path(args.model_dir)
        idx = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        wmap = idx["weight_map"]
        adp_dir = Path(args.adapter_dir)
        ac = json.loads((adp_dir / "adapter_config.json").read_text(encoding="utf-8"))
        r = float(ac["r"])
        alpha = float(ac["lora_alpha"])
        scaling = (alpha / (r ** 0.5)) if ac.get("use_rslora") else (alpha / r)
        n_loaded = 0
        with safe_open(str(adp_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
            akeys = list(af.keys())
            for ak in [k for k in akeys if ".lora_A." in k]:
                bk = ak.replace(".lora_A.", ".lora_B.")
                raw = (
                    ak.removeprefix("base_model.model.")
                    .replace(".lora_A.default.weight", ".weight")
                    .replace(".lora_A.weight", ".weight")
                )
                target = raw if raw in wmap else ("backbone." + raw.removeprefix("model."))
                if target not in wmap:
                    raise RuntimeError(f"Unmatched LoRA key: {ak} -> {target}")
                a_t = af.get_tensor(ak).float()
                b_t = af.get_tensor(bk).float()
                deltas[target] = (b_t @ a_t) * scaling
                n_loaded += 1
        expected_deltas = len(deltas)
        print(f"Prepared {expected_deltas} deltas from {adp_dir} in {time.perf_counter() - t_m:.1f}s", flush=True)

        import vllm.model_executor.model_loader.default_loader as dl

        orig_get_weights_iterator = dl.DefaultModelLoader._get_weights_iterator

        def patched_get_weights_iterator(self, source):
            for name, tensor in orig_get_weights_iterator(self, source):
                if name in deltas:
                    d = deltas.pop(name)
                    assert tuple(tensor.shape) == tuple(d.shape), f"Shape mismatch {name}: {tensor.shape} vs {d.shape}"
                    tensor = (tensor.float() + d.to(tensor.device)).to(tensor.dtype)
                yield name, tensor

        dl.DefaultModelLoader._get_weights_iterator = patched_get_weights_iterator

    llm = LLM(
        model=args.model_dir,
        tensor_parallel_size=1,
        dtype="bfloat16",
        mamba_ssm_cache_dtype="float32",
        max_model_len=8192,
        gpu_memory_utilization=0.90,
    )
    if args.adapter_dir:
        assert not deltas, f"Missed {len(deltas)}/{expected_deltas} deltas: {list(deltas.keys())[:5]}"
        print(f"Verified all {expected_deltas}/{expected_deltas} LoRA tensors folded cleanly!", flush=True)

    tok = llm.get_tokenizer()
    print(f"vLLM loaded {args.model_dir} in {time.perf_counter() - t0:.1f}s", flush=True)

    def render_chat(msgs, thinking: bool):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    out_root = Path("/tmp/poly_vllm_out")
    out_root.mkdir(parents=True, exist_ok=True)

    for spec in [s.strip() for s in args.modes.split(",") if s.strip()]:
        mode_tag, think_flag, max_tok_str = spec.split(":")
        thinking = think_flag == "1"
        max_tokens = int(max_tok_str)
        rendered = [render_chat(r["prompt"], thinking=thinking) for r in rows]
        all_preds = []
        for s in (42, 137, 271):
            params = SamplingParams(temperature=0.2, top_p=0.95, max_tokens=max_tokens, seed=int(s))
            outs = llm.generate(rendered, params)
            for r, o in zip(rows, outs, strict=True):
                all_preds.append({
                    "id": r["id"],
                    "game": r["game"],
                    "seed": int(s),
                    "completion": o.outputs[0].text,
                    "ground_truth": r["ground_truth"],
                })
        out_path = out_root / f"{mode_tag}_preds_polytopia7.jsonl"
        out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_preds) + "\n", encoding="utf-8")
        repo_path = f"eval_outputs/{mode_tag}/preds_polytopia7.jsonl"
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=repo_path,
            repo_id="hsilvosa/halo-autoresearch-forecaster-dataset",
            repo_type="dataset",
        )
        print(f"Uploaded {len(all_preds)} rows -> {repo_path} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    load_dotenv()
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise SystemExit("HF_TOKEN missing in .env")
    api = HfApi(token=tok)

    driver = f"""import os, subprocess, sys, time
from pathlib import Path

t0 = time.perf_counter()
Path("/tmp/eval_one_model.py").write_text({EVAL_ONE_WORKER!r}, encoding="utf-8")

runs = [
    ["--model-dir", "/mnt/base_model", "--modes", "base_nemotron_direct:0:1024,base_nemotron_think3072:1:3072"],
    ["--model-dir", "/mnt/sft_merged", "--adapter-dir", "/mnt/rft_s5", "--modes", "rft_think3072:1:3072"],
    ["--model-dir", "/mnt/sft_merged", "--adapter-dir", "/mnt/rft_s6", "--modes", "rft_v2_gpt54_think3072:1:3072"],
]
for i, args in enumerate(runs, 1):
    print(f"=== SUBPROCESS {{i}}/{{len(runs)}}: {{args}} ===", flush=True)
    subprocess.run([sys.executable, "/tmp/eval_one_model.py", *args], check=True)

print(f"=== ALL POLYTOPIA VLLM EVALS COMPLETE in {{time.perf_counter() - t0:.1f}}s ===", flush=True)
"""

    vols = [
        Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True),
        Volume(type="model", source=BASE_MODEL_REPO, mount_path="/mnt/base_model", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-sft-merged", mount_path="/mnt/sft_merged", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-think-lora", mount_path="/mnt/rft_s5", read_only=True),
        Volume(type="model", source="hsilvosa/halo-nemotron-forecaster-rft-v2-gpt54-lora", mount_path="/mnt/rft_s6", read_only=True),
    ]
    job = api.run_job(
        image=HALO_VLLM_IMAGE,
        command=_b64_python_cmd(driver),
        flavor="h200",
        timeout="45m",
        env={
            "PYTHONUNBUFFERED": "1",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        },
        secrets={"HF_TOKEN": tok},
        volumes=vols,
        labels={"project": "halo-autoresearch-forecaster", "stage": "vllm-polytopia7-all"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)


if __name__ == "__main__":
    main()
