"""Reproducible multi-seed offline evaluator for LiveClaim (Modes 1 & 2).

Uses Python standard library only so it runs inside any Halo container with zero extra installs.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from projects.liveclaim.core.schema import build_triage_messages, build_verify_messages
from projects.liveclaim.core.verifier import aggregate_scores, score_row


def _load_eval_rows(eval_data: str, hf_file: str = "test_eval.jsonl") -> list[dict[str, Any]]:
    path = Path(eval_data)
    if not path.exists():
        # Optional HF Hub fallback if a dataset repo ID is passed
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        downloaded = hf_hub_download(repo_id=eval_data, filename=hf_file, repo_type="dataset")
        path = Path(downloaded)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _row_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    if row["mode"] == "live_triage":
        return build_triage_messages(
            row["event_date"], row["event_title"], row["context_turns"], row["target_turn"]
        )
    return build_verify_messages(
        row["event_date"],
        row["event_title"],
        row["transcript_excerpt"],
        row["atomic_claim"],
        row["sources"],
    )


def _chat_completion(
    api_base: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    seed: int,
    enable_thinking: bool,
    timeout_s: float = 120.0,
) -> tuple[str, float]:
    url = api_base.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    last_err: Exception | None = None
    for attempt in range(3):
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            latency_ms = (time.perf_counter() - t0) * 1000.0
            content = ((raw.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            return content, latency_ms
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Inference request failed after retries: {last_err}")


def _eval_one_seed(
    rows: list[dict[str, Any]],
    api_base: str,
    model: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    enable_thinking: bool,
    concurrency: int,
) -> dict[str, Any]:
    results_by_idx: dict[int, tuple[dict[str, Any], float, str]] = {}

    def _run_idx(idx: int, row: dict[str, Any]) -> tuple[int, dict[str, Any], float, str]:
        msgs = _row_messages(row)
        req_seed = seed * 10000 + idx
        pred_text, lat_ms = _chat_completion(
            api_base=api_base,
            model=model,
            messages=msgs,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=req_seed,
            enable_thinking=enable_thinking,
        )
        sc = score_row(pred_text, row)
        return idx, sc, lat_ms, pred_text

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_run_idx, idx, row) for idx, row in enumerate(rows)]
        for fut in as_completed(futs):
            idx, sc, lat_ms, pred_text = fut.result()
            results_by_idx[idx] = (sc, lat_ms, pred_text)

    ordered_scores = [results_by_idx[i][0] for i in range(len(rows))]
    latencies = sorted(results_by_idx[i][1] for i in range(len(rows)))
    predictions = [
        {
            "id": rows[i]["id"],
            "mode": rows[i]["mode"],
            "strict_pass": results_by_idx[i][0]["strict_pass"],
            "reward": results_by_idx[i][0]["reward"],
            "prediction": results_by_idx[i][2],
        }
        for i in range(len(rows))
    ]
    summary = aggregate_scores(ordered_scores)
    summary["seed"] = seed
    summary["latency_p50_ms"] = round(latencies[len(latencies) // 2], 2) if latencies else 0.0
    summary["latency_p95_ms"] = (
        round(latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 2)
        if latencies
        else 0.0
    )
    return {"summary": summary, "predictions": predictions, "row_scores": ordered_scores}


def _flatten_numeric_metrics(d: dict[str, Any], prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        if k in ("seed", "n", "n_total"):
            continue
        p = f"{prefix}.{k}" if prefix else k
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(v):
            out[p] = float(v)
        elif isinstance(v, dict):
            out.update(_flatten_numeric_metrics(v, p))
    return out


def evaluate_liveclaim(
    api_base: str,
    model: str,
    eval_data: str,
    seeds: list[int],
    temperature: float = 0.2,
    max_tokens: int = 1024,
    enable_thinking: bool = False,
    concurrency: int = 16,
    hf_file: str = "test_eval.jsonl",
) -> dict[str, Any]:
    rows = _load_eval_rows(eval_data, hf_file=hf_file)
    per_seed_summaries: list[dict[str, Any]] = []
    first_seed_preds: list[dict[str, Any]] = []
    first_seed_scores: list[dict[str, Any]] = []

    for i, seed in enumerate(seeds):
        res = _eval_one_seed(
            rows=rows,
            api_base=api_base,
            model=model,
            seed=seed,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            concurrency=concurrency,
        )
        per_seed_summaries.append(res["summary"])
        if i == 0:
            first_seed_preds = res["predictions"]
            first_seed_scores = res["row_scores"]

    flat_per_seed = [_flatten_numeric_metrics(s) for s in per_seed_summaries]
    keys = sorted(flat_per_seed[0].keys()) if flat_per_seed else []
    mean_metrics: dict[str, float] = {}
    std_metrics: dict[str, float] = {}
    for k in keys:
        vals = [f[k] for f in flat_per_seed]
        mean_metrics[k] = round(statistics.mean(vals), 6)
        std_metrics[k] = round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0

    return {
        "model": model,
        "eval_data": str(eval_data),
        "n_rows": len(rows),
        "seeds": seeds,
        "temperature": temperature,
        "enable_thinking": enable_thinking,
        "mean": mean_metrics,
        "std": std_metrics,
        "per_seed": per_seed_summaries,
        "seed0_predictions": first_seed_preds,
        "seed0_row_scores": first_seed_scores,
    }


def _wait_for_vllm_server(proc: subprocess.Popen, port: int, log_path: Path, timeout_s: int = 600) -> None:
    deadline = time.time() + timeout_s
    health_url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(3)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
    raise TimeoutError(f"vLLM failed to become healthy within {timeout_s}s:\n{tail}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-seed deterministic LiveClaim evaluation.")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--hf-file", default="test_eval.jsonl")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--spawn-vllm", action="store_true", help="Launch a local vLLM server for --model automatically.")
    parser.add_argument("--vllm-port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--save-predictions", type=Path, default=None)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    api_base = args.api_base
    vllm_proc: subprocess.Popen | None = None
    vllm_log_fh = None
    if args.spawn_vllm:
        api_base = f"http://127.0.0.1:{args.vllm_port}/v1"
        vllm_log_path = Path(tempfile.gettempdir()) / f"liveclaim_vllm_{args.vllm_port}.log"
        cmd = [
            "vllm",
            "serve",
            args.model,
            "--port",
            str(args.vllm_port),
            "--dtype",
            "auto",
            "--max-model-len",
            str(args.max_model_len),
            "--enable-prefix-caching",
            "--moe-backend",
            "triton",
            "--reasoning-parser",
            "gemma4",
            "--served-model-name",
            args.model,
        ]
        vllm_log_fh = vllm_log_path.open("w", encoding="utf-8")
        vllm_proc = subprocess.Popen(cmd, stdout=vllm_log_fh, stderr=subprocess.STDOUT)
        try:
            _wait_for_vllm_server(vllm_proc, args.vllm_port, vllm_log_path)
        except Exception:
            vllm_proc.terminate()
            vllm_log_fh.close()
            raise

    try:
        report = evaluate_liveclaim(
            api_base=api_base,
            model=args.model,
            eval_data=args.eval_data,
            seeds=seeds,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            enable_thinking=args.enable_thinking,
            concurrency=args.concurrency,
            hf_file=args.hf_file,
        )
    finally:
        if vllm_proc is not None:
            vllm_proc.terminate()
            try:
                vllm_proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                vllm_proc.kill()
        if vllm_log_fh is not None:
            vllm_log_fh.close()
    preds = report.pop("seed0_predictions", [])
    row_scores = report.pop("seed0_row_scores", [])

    print(json.dumps(report, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.save_predictions is not None:
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.save_predictions.open("w", encoding="utf-8") as fh:
            for p, sc in zip(preds, row_scores):
                fh.write(json.dumps({**p, "score": sc}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
