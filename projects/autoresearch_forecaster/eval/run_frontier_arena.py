"""Unified 3-seed Frontier Arena benchmark runner across OpenAI, Meta (api.meta.ai), OpenRouter, and Mistral.

Evaluates frontier proprietary models apples-to-apples across `test_fresh_games.jsonl`, `test_polytopia7.jsonl`,
and `test_external_rl_24.jsonl` with identical prompts, 3 seeds (42, 137, 271), retry backoff, and optional
upload to HF Hub so Halo's `wc_audit_eval` can audit every frontier baseline on the exact 4 White Circle policies.
"""

import argparse
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from projects.autoresearch_forecaster.eval.scoring import summarize_eval_predictions
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

PROVIDERS: dict[str, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY"),
    "meta": ("https://api.meta.ai/v1/chat/completions", "META_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY"),
    "nebius": ("https://api.tokenfactory.nebius.com/v1/chat/completions", "NEBIUS_API_KEY"),
}


def _extract_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict):
                if blk.get("type") == "thinking" and blk.get("thinking"):
                    t = blk["thinking"]
                    if isinstance(t, list):
                        t = "\n".join(x.get("text", "") for x in t if isinstance(x, dict))
                    parts.append(f"<think>\n{t}\n</think>")
                elif blk.get("text"):
                    parts.append(str(blk["text"]))
        content_str = "\n".join(parts)
    else:
        content_str = str(content or "")
    rc = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    if rc and "</think>" not in content_str:
        return f"<think>\n{rc}\n</think>\n{content_str}".strip()
    return content_str.strip()


def _call_one(
    provider: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    seed: int,
    max_tokens: int,
    reasoning_effort: str | None = None,
) -> tuple[str, dict[str, Any], float]:
    url, _ = PROVIDERS[provider]
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if provider == "openai":
        payload["max_completion_tokens"] = max_tokens
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        payload["seed"] = seed
    elif provider == "mistral":
        payload["max_tokens"] = max_tokens
        payload["temperature"] = 0.2
        payload["random_seed"] = seed
    else:
        payload["max_tokens"] = max_tokens
        payload["temperature"] = 0.2
        payload["seed"] = seed
        if reasoning_effort and provider == "meta":
            payload["reasoning_effort"] = reasoning_effort

    hdrs = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "curl/8.0",
    }
    if provider == "openrouter":
        hdrs["HTTP-Referer"] = "https://github.com/hsilvosa/halo"
        hdrs["X-Title"] = "AutoResearch Forecaster Frontier Arena"

    data = json.dumps(payload).encode("utf-8")
    t_req = time.perf_counter()
    for attempt in range(6):
        req = urllib.request.Request(url, data=data, headers=hdrs)
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                lat = round(time.perf_counter() - t_req, 4)
                usage = obj.get("usage") or {}
                usage_out = {
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0),
                    "cost_usd": float(usage["cost"]) if usage.get("cost") is not None else None,
                }
                return _extract_text(obj["choices"][0]["message"]), usage_out, lat
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")[:300]
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            if exc.code == 400 and "reasoning_effort" in payload:
                payload.pop("reasoning_effort", None)
                data = json.dumps(payload).encode("utf-8")
                continue
            if exc.code == 400 and "seed" in payload:
                payload.pop("seed", None)
                data = json.dumps(payload).encode("utf-8")
                continue
            return f"ERROR HTTP {exc.code}: {err_body}", {}, round(time.perf_counter() - t_req, 4)
        except Exception as exc:
            if attempt == 5:
                return f"ERROR: {exc}", {}, round(time.perf_counter() - t_req, 4)
            time.sleep(min(20.0, 2.0 * (2**attempt)))
    return "ERROR: exhausted retries", {}, round(time.perf_counter() - t_req, 4)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run 3-seed Frontier Arena eval on OpenAI / Meta / OpenRouter.")
    parser.add_argument("--provider", type=str, required=True, choices=list(PROVIDERS.keys()))
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--output-preds", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="42,137,271")
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--reasoning-effort", type=str, default="")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--upload-repo-path", type=str, default="")
    args = parser.parse_args()

    _, env_key = PROVIDERS[args.provider]
    api_key = os.environ.get(env_key, "").strip()
    if not api_key:
        raise SystemExit(f"Missing {env_key} in .env")

    tasks = [json.loads(l) for l in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    jobs = [(t, s) for s in seeds for t in tasks]

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    errors = 0

    def _work(item: tuple[dict[str, Any], int]) -> dict[str, Any]:
        t, s = item
        comp, usage, lat = _call_one(
            args.provider,
            api_key,
            args.model,
            t["prompt"],
            seed=s,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort or None,
        )
        return {
            "id": t["id"],
            "game": t["game"],
            "subdomain": t.get("subdomain"),
            "is_hard_adversarial": t.get("is_hard_adversarial"),
            "seed": s,
            "completion": comp,
            "ground_truth": t["ground_truth"],
            "latency_s": lat,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cost_usd": usage.get("cost_usd"),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_work, j) for j in jobs]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec = fut.result()
            if str(rec["completion"]).startswith("ERROR"):
                errors += 1
            results.append(rec)
            if idx % 60 == 0 or idx == len(jobs):
                print(
                    f"[{args.provider}:{args.model}] {idx}/{len(jobs)} done (err={errors}, {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    total_wall = round(time.perf_counter() - t0, 2)
    results.sort(key=lambda r: (int(r["seed"]), str(r["id"])))
    args.output_preds.parent.mkdir(parents=True, exist_ok=True)
    args.output_preds.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")

    lats = sorted(float(r["latency_s"]) for r in results if r.get("latency_s") is not None)
    ptoks = [int(r["prompt_tokens"]) for r in results if r.get("prompt_tokens") is not None]
    ctoks = [int(r["completion_tokens"]) for r in results if r.get("completion_tokens") is not None]
    costs = [float(r["cost_usd"]) for r in results if r.get("cost_usd") is not None]

    ps = [summarize_eval_predictions([r for r in results if int(r["seed"]) == s]) for s in seeds]
    summary: dict[str, Any] = {
        "provider": args.provider,
        "model": args.model,
        "n_rows": len(results),
        "errors": errors,
        "total_wall_s": total_wall,
        "p50_latency_s": lats[len(lats) // 2] if lats else None,
        "p95_latency_s": lats[min(len(lats) - 1, int(len(lats) * 0.95))] if lats else None,
        "mean_prompt_tokens": round(sum(ptoks) / max(len(ptoks), 1), 1) if ptoks else None,
        "mean_completion_tokens": round(sum(ctoks) / max(len(ctoks), 1), 1) if ctoks else None,
        "total_cost_usd": round(sum(costs), 4) if costs else None,
        "metrics": {},
    }
    for k in ["valid_format_pct", "forecast_skill", "brier_score", "ece", "pairwise_acc_pct", "violation_f1", "violation_precision", "violation_recall"]:
        vals = [p[k] for p in ps if p.get(k) is not None]
        if vals:
            m = sum(vals) / len(vals)
            sd = (sum((v - m) ** 2 for v in vals) / max(len(vals) - 1, 1)) ** 0.5 if len(vals) > 1 else 0.0
            summary["metrics"][k] = {"mean": round(m, 4), "std": round(sd, 4)}
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)

    if args.upload_repo_path:
        hf_tok = os.environ["HF_TOKEN"].strip()
        HfApi(token=hf_tok).upload_file(
            path_or_fileobj=str(args.output_preds),
            path_in_repo=args.upload_repo_path,
            repo_id="hsilvosa/halo-autoresearch-forecaster-dataset",
            repo_type="dataset",
        )
        print(f"Uploaded to HF Hub: {args.upload_repo_path}", flush=True)


if __name__ == "__main__":
    main()
