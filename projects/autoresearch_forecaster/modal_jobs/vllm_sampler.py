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


@app.function(
    image=vllm_image,
    gpu="H200:1",
    volumes={"/mnt/halo": volume},
    timeout=3 * 3600,
)
def eval_checkpoint_full_vllm(
    model_path: str,
    val_rel: str,
    fresh_rel: str,
    out_prefix_rel: str,
    seeds: list[int] | None = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    gsm_prompts: list[dict[str, Any]] | None = None,
    if_prompts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Load merged Nemotron 3.5 Lightning ONCE on 1x H200 vLLM and run 3-seed val + fresh + general checks."""
    import shutil
    import subprocess

    volume.reload()
    vllm_py = next(
        (p for p in ("/opt/venv/bin/python", "/usr/bin/python3", shutil.which("python3"), "python") if p and Path(p).exists()),
        "python3",
    )

    helper = Path("/mnt/halo/tmp/run_vllm_eval_helper.py")
    helper.parent.mkdir(parents=True, exist_ok=True)
    helper.write_text(
        """import json, sys
from pathlib import Path
from vllm import LLM, SamplingParams

cfg = json.loads(sys.argv[1])
llm = LLM(
    model=cfg["model_path"],
    tensor_parallel_size=1,
    dtype="bfloat16",
    mamba_ssm_cache_dtype="float32",
    max_model_len=8192,
    gpu_memory_utilization=0.90,
)
tok = llm.get_tokenizer()

def _run_split(in_path_str: str, out_path_str: str):
    rows = [json.loads(l) for l in Path(in_path_str).read_text(encoding="utf-8").splitlines() if l.strip()]
    rendered = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True) for r in rows]
    all_preds = []
    for s in cfg["seeds"]:
        params = SamplingParams(
            temperature=cfg["temperature"],
            top_p=0.95 if cfg["temperature"] > 0.0 else 1.0,
            max_tokens=cfg["max_tokens"],
            seed=int(s),
        )
        outs = llm.generate(rendered, params)
        for r, o in zip(rows, outs, strict=True):
            all_preds.append({
                "id": r["id"],
                "game": r["game"],
                "seed": int(s),
                "completion": o.outputs[0].text,
                "ground_truth": r["ground_truth"],
            })
    out_p = Path(out_path_str)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\\n".join(json.dumps(x, ensure_ascii=False) for x in all_preds) + "\\n", encoding="utf-8")
    return len(all_preds)

n_val = _run_split(cfg["val_path"], cfg["out_val_path"])
n_fresh = _run_split(cfg["fresh_path"], cfg["out_fresh_path"])

gen_out = {"gsm": [], "if": []}
if cfg["gsm_prompts"]:
    rend_gsm = [tok.apply_chat_template(x["prompt"], tokenize=False, add_generation_prompt=True) for x in cfg["gsm_prompts"]]
    outs_gsm = llm.generate(rend_gsm, SamplingParams(temperature=0.0, max_tokens=1536, seed=42))
    for x, o in zip(cfg["gsm_prompts"], outs_gsm, strict=True):
        gen_out["gsm"].append({"id": x["id"], "answer": x["answer"], "completion": o.outputs[0].text})
if cfg["if_prompts"]:
    rend_if = [tok.apply_chat_template([{"role": "user", "content": x["prompt"]}], tokenize=False, add_generation_prompt=True) for x in cfg["if_prompts"]]
    outs_if = llm.generate(rend_if, SamplingParams(temperature=0.0, max_tokens=512, seed=42))
    for x, o in zip(cfg["if_prompts"], outs_if, strict=True):
        gen_out["if"].append({"id": x["id"], "check": x["check"], "completion": o.outputs[0].text})

gen_p = Path(cfg["out_gen_path"])
gen_p.parent.mkdir(parents=True, exist_ok=True)
gen_p.write_text(json.dumps(gen_out, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"n_val_preds": n_val, "n_fresh_preds": n_fresh, "n_gsm": len(gen_out["gsm"]), "n_if": len(gen_out["if"])}))
""",
        encoding="utf-8",
    )

    payload = json.dumps(
        {
            "model_path": model_path,
            "val_path": f"/mnt/halo/{val_rel}",
            "fresh_path": f"/mnt/halo/{fresh_rel}",
            "out_val_path": f"/mnt/halo/{out_prefix_rel}_val.jsonl",
            "out_fresh_path": f"/mnt/halo/{out_prefix_rel}_fresh.jsonl",
            "out_gen_path": f"/mnt/halo/{out_prefix_rel}_general.json",
            "seeds": seeds or [42, 137, 271],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "gsm_prompts": gsm_prompts or [],
            "if_prompts": if_prompts or [],
        }
    )
    proc = subprocess.run([vllm_py, str(helper), payload], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"vLLM full eval failed with exit code {proc.returncode}")
    volume.commit()
    return {
        "val_preds_rel": f"{out_prefix_rel}_val.jsonl",
        "fresh_preds_rel": f"{out_prefix_rel}_fresh.jsonl",
        "general_rel": f"{out_prefix_rel}_general.json",
    }


@app.local_entrypoint()
def main(
    action: str = "sample",
    model_path: str = "",
    prompts_rel: str = "",
    output_rel: str = "",
    val_rel: str = "data/val_in_domain.jsonl",
    fresh_rel: str = "data/test_fresh_games.jsonl",
    n_samples: int = 4,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    seed: int = 42,
) -> None:
    if action == "sample":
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
    elif action == "eval_full":
        import sys

        repo_root = Path(__file__).resolve().parents[3]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from projects.autoresearch_forecaster.eval.general_check import INSTRUCTION_CHECKS, load_gsm8k_slice

        gsm = load_gsm8k_slice(40)
        res = eval_checkpoint_full_vllm.remote(
            model_path=model_path,
            val_rel=val_rel,
            fresh_rel=fresh_rel,
            out_prefix_rel=output_rel,
            seeds=[42, 137, 271],
            temperature=0.2,
            max_tokens=max_tokens,
            gsm_prompts=gsm,
            if_prompts=INSTRUCTION_CHECKS,
        )
        print(json.dumps(res, indent=2))
    else:
        raise SystemExit(f"Unknown action '{action}'")
