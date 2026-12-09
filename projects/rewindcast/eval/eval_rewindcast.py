"""Reproducible multi-seed evaluator for RewindCast on thinkingmachines/Inkling-2-Mini.

Runs directly inside Halo 1.3.1 (hopper-1.3.1 / blackwell-1.3.1) using transformers
with Halo's Inkling-2 patches, or against an OpenAI-compatible endpoint (--api-base).
Supports base models, merged checkpoints, and PEFT LoRA adapters (--adapter).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.rewindcast.core.schema import build_forecast_messages
from projects.rewindcast.core.verifier import aggregate_scores, score_row


def _load_rows(eval_data: str, hf_file: str = "test.jsonl") -> list[dict[str, Any]]:
    p = Path(eval_data)
    if not p.exists():
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        p = Path(hf_hub_download(repo_id=eval_data, filename=hf_file, repo_type="dataset"))
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _render_inkling_prompt(tokenizer: Any, messages: list[dict[str, str]], reasoning_effort: float) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _generate_batch_hf(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    seed: int,
    max_new_tokens: int,
    temperature: float,
    batch_size: int,
) -> tuple[list[str], list[float]]:
    import torch  # noqa: PLC0415

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Length-sort prompts to cut left-padding overhead and enable large batch sizes cleanly
    order = sorted(range(len(prompts)), key=lambda idx: len(prompts[idx]))
    outputs: list[str] = [""] * len(prompts)
    latencies_ms: list[float] = [0.0] * len(prompts)
    eos_ids = [
        tid
        for tid in (tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|content_model_end_sampling|>"))
        if isinstance(tid, int) and tid >= 0
    ]
    eos_ids = list(dict.fromkeys(eos_ids)) or None

    start = 0
    while start < len(order):
        # Dynamically cap batch size on long prompts so eager attention prefill never OOMs on H200
        longest_char = len(prompts[order[min(len(order) - 1, start + batch_size - 1)]])
        eff_bs = min(batch_size, 12 if longest_char > 10500 else (16 if longest_char > 8500 else batch_size))
        idxs = order[start : start + eff_bs]
        start += len(idxs)
        chunk = [prompts[i] for i in idxs]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(model.device)
        in_len = enc["input_ids"].shape[1]
        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                temperature=max(temperature, 1e-4) if temperature > 0.0 else None,
                top_p=0.95 if temperature > 0.0 else None,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        elapsed_s = time.perf_counter() - t0
        per_item_ms = (elapsed_s * 1000.0) / max(1, len(chunk))
        for i, seq in zip(idxs, gen):
            outputs[i] = tokenizer.decode(seq[in_len:], skip_special_tokens=False)
            latencies_ms[i] = per_item_ms
        del enc, gen
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"  seed={seed}: generated {start}/{len(prompts)} "
            f"(batch={len(chunk)}, in_len={in_len}, {elapsed_s:.1f}s)",
            flush=True,
        )
    return outputs, latencies_ms


def _chat_completion(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    seed: int,
    reasoning_effort: float,
) -> tuple[str, float]:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"reasoning_effort": reasoning_effort},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            msg = (raw.get("choices") or [{}])[0].get("message") or {}
            content = msg.get("content") or ""
            return content, (time.perf_counter() - t0) * 1000.0
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            time.sleep(1.5 * (attempt + 1))
    return "", 0.0


def _flatten(d: dict[str, Any]) -> dict[str, float]:
    return {k: float(v) for k, v in d.items() if k != "n" and isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(float(v))}


def evaluate_hf(
    model_id: str,
    eval_data: str,
    seeds: list[int],
    *,
    adapter: str | None = None,
    hf_file: str = "test.jsonl",
    max_items: int = 0,
    reasoning_effort: float = 0.2,
    max_new_tokens: int = 1024,
    temperature: float = 0.2,
    batch_size: int = 8,
) -> dict[str, Any]:
    import torch  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

    # Apply Halo's Inkling-2 attention/conv patches if inside Halo image
    try:
        from halo.models.families.inkling2 import apply_inkling2_patches  # noqa: PLC0415

        apply_inkling2_patches()
    except Exception:
        pass

    rows = _load_rows(eval_data, hf_file=hf_file)
    if max_items > 0:
        rows = rows[:max_items]

    tok_src = adapter if adapter and (Path(adapter) / "tokenizer_config.json").exists() else model_id
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"

    t_load = time.perf_counter()
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    if adapter:
        from peft import PeftModel  # noqa: PLC0415

        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()
    model.eval()
    load_s = round(time.perf_counter() - t_load, 2)
    print(f"Loaded {model_id} (adapter={adapter}) in {load_s}s", flush=True)

    prompts = [_render_inkling_prompt(tokenizer, build_forecast_messages(r), reasoning_effort) for r in rows]

    per_seed: list[dict[str, Any]] = []
    seed0_preds: list[dict[str, Any]] = []
    t_eval = time.perf_counter()
    for i, seed in enumerate(seeds):
        outs, lats = _generate_batch_hf(
            model,
            tokenizer,
            prompts,
            seed=seed,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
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

    flats = [_flatten(s) for s in per_seed]
    keys = sorted(flats[0].keys()) if flats else []
    mean_m = {k: round(statistics.mean(f[k] for f in flats), 6) for k in keys}
    std_m = {k: round(statistics.stdev(f[k] for f in flats), 6) if len(flats) > 1 else 0.0 for k in keys}

    return {
        "model": model_id,
        "adapter": adapter,
        "eval_data": str(eval_data),
        "hf_file": hf_file,
        "n_rows": len(rows),
        "seeds": seeds,
        "reasoning_effort": reasoning_effort,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        "load_seconds": load_s,
        "eval_seconds": round(time.perf_counter() - t_eval, 2),
        "mean": mean_m,
        "std": std_m,
        "per_seed": per_seed,
        "seed0_predictions": seed0_preds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RewindCast multi-seed evaluator for Inkling-2-Mini.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--hf-file", default="test.jsonl")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--reasoning-effort", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--save-predictions", type=Path, default=None)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    report = evaluate_hf(
        model_id=args.model,
        eval_data=args.eval_data,
        seeds=seeds,
        adapter=args.adapter,
        hf_file=args.hf_file,
        max_items=args.max_items,
        reasoning_effort=args.reasoning_effort,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        batch_size=args.batch_size,
    )
    preds = report.pop("seed0_predictions", [])
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.save_predictions:
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.save_predictions.open("w", encoding="utf-8") as fh:
            for p in preds:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
