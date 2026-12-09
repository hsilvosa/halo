"""Modal runner for RewindCast 3-seed evaluation + GSM8K/Format-IF on Halo 1.3.1 (1x H200)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal

app = modal.App("halo-rewindcast-eval")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

eval_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
    .entrypoint([])
    .run_commands(
        f"ln -sf $(command -v python3) /usr/local/bin/python && python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'"
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        "projects/rewindcast",
        "/workspace/projects/rewindcast",
        ignore=["data_cache", "data_cache/**", "artifacts", "artifacts/**", "**/__pycache__", ".pytest_cache"],
    )
)


@app.function(
    image=eval_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_eval(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    tag: str = "baseline-inkling2-mini",
    adapter: str | None = None,
    eval_file: str = "/workspace/projects/rewindcast/data/v1/test.jsonl",
    seeds: str = "42,43,44",
    reasoning_effort: float = 0.2,
    max_new_tokens: int = 1024,
    batch_size: int = 16,
    max_items: int = 0,
    run_general: bool = True,
) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    volume.reload()
    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")

    for sub in ("hf", "hf/datasets", "tmp", "evals/rewindcast"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)

    from halo.models.families.inkling2 import apply_inkling2_patches
    from projects.rewindcast.core.schema import build_forecast_messages, extract_answer_text
    from projects.rewindcast.core.verifier import aggregate_scores, score_row
    from projects.rewindcast.eval.eval_rewindcast import _flatten, _generate_batch_hf, _render_inkling_prompt
    from projects.rewindcast.eval.general_check import FORMAT_IF_CHECKS, score_gsm8k, verify_format_if

    apply_inkling2_patches()

    rows = [json.loads(l) for l in Path(eval_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_items > 0:
        rows = rows[:max_items]

    tok_src = adapter if adapter and (Path(adapter) / "tokenizer_config.json").exists() else model_id
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    t0 = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model.eval()
    load_s = round(time.perf_counter() - t0, 2)
    print(f"Loaded {model_id} (adapter={adapter}) in {load_s}s", flush=True)

    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    prompts = [_render_inkling_prompt(tokenizer, build_forecast_messages(r), reasoning_effort) for r in rows]

    per_seed: list[dict[str, Any]] = []
    seed0_preds: list[dict[str, Any]] = []
    t_eval = time.perf_counter()
    for i, seed in enumerate(seed_list):
        outs, lats = _generate_batch_hf(
            model,
            tokenizer,
            prompts,
            seed=seed,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            batch_size=batch_size,
        )
        row_scores = [score_row(out, r) for out, r in zip(outs, rows)]
        summary = aggregate_scores(row_scores)
        summary["seed"] = seed
        lats_sorted = sorted(lats)
        summary["latency_p50_ms"] = round(lats_sorted[len(lats_sorted) // 2], 2) if lats_sorted else 0.0
        per_seed.append(summary)
        if i == 0:
            seed0_preds = [
                {
                    "id": r["id"],
                    "question": r["question"],
                    "as_of_date": r["as_of_date"],
                    "closed_date": r["closed_date"],
                    "domain": r["domain"],
                    "outcome": r["outcome"],
                    "p_market_as_of": r.get("p_market_as_of"),
                    "prediction": out,
                    "score": sc,
                }
                for r, out, sc in zip(rows, outs, row_scores)
            ]

    import statistics

    flats = [_flatten(s) for s in per_seed]
    keys = sorted(flats[0].keys()) if flats else []
    mean_m = {k: round(statistics.mean(f[k] for f in flats), 6) for k in keys}
    std_m = {k: round(statistics.stdev(f[k] for f in flats), 6) if len(flats) > 1 else 0.0 for k in keys}

    general_out: dict[str, Any] = {}
    if run_general:
        # Format-IF 20
        if_prompts = [
            _render_inkling_prompt(tokenizer, [{"role": "user", "content": item["prompt"]}], 0.1)
            for item in FORMAT_IF_CHECKS
        ]
        if_outs, _ = _generate_batch_hf(model, tokenizer, if_prompts, seed=42, max_new_tokens=256, temperature=0.0, batch_size=20)
        if_pass = sum(verify_format_if(item["check"], extract_answer_text(o)) for item, o in zip(FORMAT_IF_CHECKS, if_outs))
        # GSM8K 40
        gsm = load_dataset("openai/gsm8k", "main", split="test[:40]")
        gsm_prompts = [
            _render_inkling_prompt(
                tokenizer,
                [{"role": "user", "content": f"Solve step by step and end with `#### <number>`.\n\n{ex['question']}"}],
                0.2,
            )
            for ex in gsm
        ]
        gsm_outs, _ = _generate_batch_hf(model, tokenizer, gsm_prompts, seed=42, max_new_tokens=768, temperature=0.0, batch_size=16)
        gsm_pass = sum(score_gsm8k(extract_answer_text(o), ex["answer"]) for ex, o in zip(gsm, gsm_outs))
        general_out = {
            "format_if_20": round(if_pass / len(FORMAT_IF_CHECKS), 4),
            "gsm8k_40": round(gsm_pass / len(gsm), 4),
        }

    out_dir = Path("/mnt/halo/evals/rewindcast") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "seed0_preds.jsonl"
    with preds_path.open("w", encoding="utf-8") as fh:
        for p in seed0_preds:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    report = {
        "tag": tag,
        "model": model_id,
        "adapter": adapter,
        "hardware": "H200",
        "n_rows": len(rows),
        "seeds": seed_list,
        "reasoning_effort": reasoning_effort,
        "load_seconds": load_s,
        "eval_seconds": round(time.perf_counter() - t_eval, 2),
        "mean": mean_m,
        "std": std_m,
        "per_seed": per_seed,
        "general": general_out,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return {"report": report, "seed0_predictions": seed0_preds}


@app.local_entrypoint()
def main(
    model: str = "thinkingmachines/Inkling-2-Mini",
    tag: str = "baseline-inkling2-mini",
    adapter: str = "",
    seeds: str = "42,43,44",
    reasoning_effort: float = 0.2,
    max_new_tokens: int = 1024,
    batch_size: int = 16,
    max_items: int = 0,
    run_general: bool = True,
) -> None:
    res = run_eval.remote(
        model_id=model,
        tag=tag,
        adapter=adapter or None,
        seeds=seeds,
        reasoning_effort=reasoning_effort,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        max_items=max_items,
        run_general=run_general,
    )
    art_dir = Path("projects/rewindcast/artifacts")
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / f"{tag}_eval.json").write_text(json.dumps(res["report"], indent=2) + "\n", encoding="utf-8")
    cache_dir = Path("projects/rewindcast/data_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / f"{tag}_seed0_preds.jsonl").open("w", encoding="utf-8") as fh:
        for p in res["seed0_predictions"]:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps(res["report"], indent=2))
