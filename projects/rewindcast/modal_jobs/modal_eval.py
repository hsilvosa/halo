"""Modal parallel runner for RewindCast 3-seed evaluation + GSM8K/Format-IF on Halo 1.3.1 (H200)."""

from __future__ import annotations

import json
import os
import statistics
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
def run_one_shard(
    seed: int,
    shard_idx: int,
    num_shards: int,
    model_id: str,
    adapter: str | None,
    eval_file: str,
    reasoning_effort: float,
    max_new_tokens: int,
    batch_size: int,
    max_items: int,
    run_general: bool,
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
    from projects.rewindcast.core.verifier import score_row
    from projects.rewindcast.eval.eval_rewindcast import _generate_batch_hf, _render_inkling_prompt
    from projects.rewindcast.eval.general_check import FORMAT_IF_CHECKS, score_gsm8k, verify_format_if

    apply_inkling2_patches()

    all_rows = [json.loads(l) for l in Path(eval_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_items > 0:
        all_rows = all_rows[:max_items]
    rows = [r for idx, r in enumerate(all_rows) if idx % num_shards == shard_idx]
    row_indices = [idx for idx in range(len(all_rows)) if idx % num_shards == shard_idx]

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
    print(f"[seed={seed} shard={shard_idx}/{num_shards}] Loaded {model_id} in {load_s}s ({len(rows)} rows)", flush=True)

    prompts = [_render_inkling_prompt(tokenizer, build_forecast_messages(r), reasoning_effort) for r in rows]
    t_eval = time.perf_counter()
    outs, lats = _generate_batch_hf(
        model,
        tokenizer,
        prompts,
        seed=seed + shard_idx * 1000,
        max_new_tokens=max_new_tokens,
        temperature=0.2,
        batch_size=batch_size,
    )
    row_scores = [score_row(out, r) for out, r in zip(outs, rows)]
    eval_s = round(time.perf_counter() - t_eval, 2)

    preds = [
        {
            "orig_idx": orig_idx,
            "id": r["id"],
            "question": r["question"],
            "as_of_date": r["as_of_date"],
            "closed_date": r["closed_date"],
            "domain": r["domain"],
            "outcome": r["outcome"],
            "p_market_as_of": r.get("p_market_as_of"),
            "prediction": out,
            "latency_ms": lat,
            "score": sc,
        }
        for orig_idx, r, out, lat, sc in zip(row_indices, rows, outs, lats, row_scores)
    ]

    general_out: dict[str, Any] = {}
    if run_general:
        if_prompts = [
            _render_inkling_prompt(tokenizer, [{"role": "user", "content": item["prompt"]}], 0.1)
            for item in FORMAT_IF_CHECKS
        ]
        if_outs, _ = _generate_batch_hf(model, tokenizer, if_prompts, seed=42, max_new_tokens=256, temperature=0.0, batch_size=20)
        if_pass = sum(verify_format_if(item["check"], extract_answer_text(o)) for item, o in zip(FORMAT_IF_CHECKS, if_outs))
        gsm = load_dataset("openai/gsm8k", "main", split="test[:40]")
        gsm_prompts = [
            _render_inkling_prompt(
                tokenizer,
                [{"role": "user", "content": f"Solve step by step and end with `#### <number>`.\n\n{ex['question']}"}],
                0.2,
            )
            for ex in gsm
        ]
        gsm_outs, _ = _generate_batch_hf(model, tokenizer, gsm_prompts, seed=42, max_new_tokens=512, temperature=0.0, batch_size=20)
        gsm_pass = sum(score_gsm8k(extract_answer_text(o), ex["answer"]) for ex, o in zip(gsm, gsm_outs))
        general_out = {
            "format_if_20": round(if_pass / len(FORMAT_IF_CHECKS), 4),
            "gsm8k_40": round(gsm_pass / len(gsm), 4),
        }

    return {
        "seed": seed,
        "shard_idx": shard_idx,
        "load_seconds": load_s,
        "eval_seconds": eval_s,
        "predictions": preds,
        "general": general_out,
    }


@app.local_entrypoint()
def main(
    model: str = "thinkingmachines/Inkling-2-Mini",
    tag: str = "baseline-inkling2-mini",
    adapter: str = "",
    seeds: str = "42,43,44",
    reasoning_effort: float = 0.2,
    max_new_tokens: int = 768,
    batch_size: int = 24,
    num_shards: int = 2,
    max_items: int = 0,
    run_general: bool = True,
    data_version: str = "v1",
) -> None:
    import math
    from projects.rewindcast.core.verifier import aggregate_scores

    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    eval_file = f"/workspace/projects/rewindcast/data/{data_version}/test.jsonl"

    handles = []
    for s_idx, s in enumerate(seed_list):
        for sh in range(num_shards):
            handles.append(
                run_one_shard.spawn(
                    seed=s,
                    shard_idx=sh,
                    num_shards=num_shards,
                    model_id=model,
                    adapter=adapter or None,
                    eval_file=eval_file,
                    reasoning_effort=reasoning_effort,
                    max_new_tokens=max_new_tokens,
                    batch_size=batch_size,
                    max_items=max_items,
                    run_general=(run_general and s_idx == 0 and sh == 0),
                )
            )
    shard_results = [h.get() for h in handles]

    by_seed: dict[int, list[dict[str, Any]]] = {s: [] for s in seed_list}
    general_out: dict[str, Any] = {}
    max_eval_s = 0.0
    load_s = shard_results[0]["load_seconds"] if shard_results else 0.0
    for sr in shard_results:
        by_seed[sr["seed"]].extend(sr["predictions"])
        max_eval_s = max(max_eval_s, float(sr["eval_seconds"]))
        if sr["general"]:
            general_out = sr["general"]

    per_seed: list[dict[str, Any]] = []
    ordered_by_seed: list[list[dict[str, Any]]] = []
    for s in seed_list:
        preds = sorted(by_seed[s], key=lambda p: p["orig_idx"])
        ordered_by_seed.append(preds)
        summary = aggregate_scores([p["score"] for p in preds])
        summary["seed"] = s
        lats = sorted(float(p["latency_ms"]) for p in preds)
        summary["latency_p50_ms"] = round(lats[len(lats) // 2], 2) if lats else 0.0
        per_seed.append(summary)

    seed0_preds = [{k: v for k, v in p.items() if k not in ("orig_idx", "latency_ms")} for p in ordered_by_seed[0]]

    def _flat(d: dict[str, Any]) -> dict[str, float]:
        return {k: float(v) for k, v in d.items() if k != "n" and isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(float(v))}

    flats = [_flat(s) for s in per_seed]
    keys = sorted(flats[0].keys()) if flats else []
    mean_m = {k: round(statistics.mean(f[k] for f in flats), 6) for k in keys}
    std_m = {k: round(statistics.stdev(f[k] for f in flats), 6) if len(flats) > 1 else 0.0 for k in keys}

    n_items = len(seed0_preds)
    if len(ordered_by_seed) >= 2 and n_items > 0:
        cons_briers = []
        cons_dir_ok = 0
        for idx in range(n_items):
            y = int(ordered_by_seed[0][idx]["outcome"])
            ps = [float(op[idx]["score"]["probability"]) for op in ordered_by_seed]
            p_bar = sum(ps) / len(ps)
            cons_briers.append((p_bar - y) ** 2)
            if (p_bar >= 0.5 and y == 1) or (p_bar < 0.5 and y == 0):
                cons_dir_ok += 1
        c_brier = sum(cons_briers) / n_items
        consensus = {
            "brier_score": round(c_brier, 6),
            "brier_skill_vs_naive": round(1.0 - c_brier / 0.25, 6),
            "direction_accuracy": round(cons_dir_ok / n_items, 6),
        }
    else:
        consensus = {}

    report = {
        "tag": tag,
        "model": model,
        "adapter": adapter or None,
        "hardware": "H200",
        "n_rows": n_items,
        "seeds": seed_list,
        "reasoning_effort": reasoning_effort,
        "max_new_tokens": max_new_tokens,
        "load_seconds": load_s,
        "eval_seconds_max_shard": max_eval_s,
        "mean": mean_m,
        "std": std_m,
        "consensus_n3": consensus,
        "per_seed": per_seed,
        "general": general_out,
    }

    art_dir = Path("projects/rewindcast/artifacts")
    art_dir.mkdir(parents=True, exist_ok=True)
    (art_dir / f"{tag}_eval.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    cache_dir = Path("projects/rewindcast/data_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / f"{tag}_seed0_preds.jsonl").open("w", encoding="utf-8") as fh:
        for p in seed0_preds:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2))
