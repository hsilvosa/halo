"""Batched vLLM 0.32.0 inference on Modal (1x H200) for Offline GRPO rollouts and 3-seed eval."""

import json
from pathlib import Path
from typing import Any

import modal

app = modal.App("halo-nemotron-vllm-sampler")

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0", add_python="3.12")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
            "VLLM_USE_V2_MODEL_RUNNER": "1",
        }
    )
)

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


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
    max_tokens: int = 1536,
    seed: int = 42,
) -> dict[str, Any]:
    """Run fast batched offline vLLM generation on 1x H200 (141 GB) via the container's vLLM Python."""
    import shutil
    import subprocess

    volume.reload()
    # Locate the image's native Python that has vllm installed.
    vllm_py = next(
        (p for p in ("/opt/venv/bin/python", "/usr/bin/python3", shutil.which("python3"), "python") if p and Path(p).exists()),
        "python3",
    )

    helper = Path("/mnt/halo/tmp/run_vllm_batch_helper.py")
    helper.parent.mkdir(parents=True, exist_ok=True)
    helper.write_text(
        """import json, sys
from pathlib import Path
from vllm import LLM, SamplingParams

cfg = json.loads(sys.argv[1])
rows = [json.loads(l) for l in Path(cfg["in_path"]).read_text(encoding="utf-8").splitlines() if l.strip()]
llm = LLM(
    model=cfg["model_path"],
    tensor_parallel_size=1,
    dtype="bfloat16",
    mamba_ssm_cache_dtype="float32",
    max_model_len=8192,
    gpu_memory_utilization=0.90,
)
tok = llm.get_tokenizer()
rendered = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in rows]
params = SamplingParams(
    n=cfg["n_samples"],
    temperature=cfg["temperature"],
    top_p=cfg["top_p"],
    max_tokens=cfg["max_tokens"],
    seed=cfg["seed"],
)
outputs = llm.generate(rendered, params)
out_path = Path(cfg["out_path"])
out_path.parent.mkdir(parents=True, exist_ok=True)
with out_path.open("w", encoding="utf-8") as fh:
    for row, out in zip(rows, outputs, strict=True):
        comps = [[{"role": "assistant", "content": o.text}] for o in out.outputs]
        fh.write(json.dumps({
            "id": row.get("id"),
            "game": row.get("game"),
            "split": row.get("split"),
            "prompt": row["prompt"],
            "completions": comps,
            "ground_truth": row.get("ground_truth"),
        }) + "\\n")
print(f"Wrote {len(rows)} rows x {cfg['n_samples']} completions to {out_path}")
""",
        encoding="utf-8",
    )

    payload = json.dumps(
        {
            "model_path": model_path,
            "in_path": f"/mnt/halo/{prompts_jsonl_rel}",
            "out_path": f"/mnt/halo/{output_jsonl_rel}",
            "n_samples": n_samples,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": seed,
        }
    )
    proc = subprocess.run([vllm_py, str(helper), payload], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"vLLM batch sampling failed with exit code {proc.returncode}")
    volume.commit()
    return {"output": f"/mnt/halo/{output_jsonl_rel}", "n_samples": n_samples}


@app.local_entrypoint()
def main(
    model_path: str,
    prompts_rel: str,
    output_rel: str,
    n_samples: int = 6,
    temperature: float = 0.7,
    max_tokens: int = 1536,
    seed: int = 42,
) -> None:
    res = sample_vllm_batch.remote(
        model_path=model_path,
        prompts_jsonl_rel=prompts_rel,
        output_jsonl_rel=output_rel,
        n_samples=n_samples,
        temperature=temperature,
        max_tokens=max_tokens,
        seed=seed,
    )
    print(json.dumps(res, indent=2))
