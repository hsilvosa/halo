"""Reproducible 3-seed evaluation CLI for base vs fine-tuned models + End-to-End compute-savings loop.

Evaluates either:
  - OpenAI-compatible API endpoint (e.g. Nebius Token Factory or local/Modal vLLM server), OR
  - Pre-sampled vLLM JSONL completions from Modal (`sample_vllm_batch`).
"""

import argparse
import concurrent.futures
import json
import os
import random
import urllib.request
from pathlib import Path
from typing import Any

from ..experiments.diff_generator import load_dotenv
from .scoring import parse_forecast_response, score_single_forecast, summarize_eval_predictions


def _query_openai_compat(
    messages: list[dict[str, str]],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    seed: int,
    max_tokens: int = 3072,
    disable_thinking: bool = False,
    retries: int = 2,
) -> str:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if disable_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    payload = json.dumps(body).encode("utf-8")
    last_exc: Exception | None = None
    for _ in range(retries + 1):
        try:
            req = urllib.request.Request(
                base_url.rstrip("/") + "/chat/completions",
                data=payload,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            if reasoning and "<think>" not in content:
                return f"<think>{reasoning}</think>\n{content}" if content else f"<think>{reasoning}</think>"
            return content
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"OpenAI-compatible request failed after retries: {last_exc}")


def evaluate_api_model(
    eval_jsonl: Path,
    base_url: str,
    api_key: str,
    model: str,
    seeds: list[int],
    temperature: float = 0.2,
    max_tokens: int = 3072,
    disable_thinking: bool = False,
    max_workers: int = 6,
    output_preds_path: Path | None = None,
) -> dict[str, Any]:
    """Run 3-seed evaluation of a model over an eval JSONL and return per-seed + mean metrics."""
    tasks = [json.loads(l) for l in eval_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    per_seed: dict[str, Any] = {}
    all_saved_preds: list[dict[str, Any]] = []

    for s in seeds:
        def _eval_one(task: dict[str, Any]) -> dict[str, Any]:
            try:
                comp = _query_openai_compat(
                    task["prompt"],
                    base_url,
                    api_key,
                    model,
                    temperature=temperature,
                    seed=s,
                    max_tokens=max_tokens,
                    disable_thinking=disable_thinking,
                )
            except Exception as exc:
                comp = f"ERROR: {exc}"
            return {
                "id": task["id"],
                "game": task["game"],
                "seed": s,
                "completion": comp,
                "ground_truth": task["ground_truth"],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            scored_items = list(pool.map(_eval_one, tasks))

        metrics = summarize_eval_predictions(scored_items)
        per_seed[str(s)] = metrics
        all_saved_preds.extend(scored_items)

    if output_preds_path is not None:
        output_preds_path.parent.mkdir(parents=True, exist_ok=True)
        with output_preds_path.open("w", encoding="utf-8") as fh:
            for item in all_saved_preds:
                fh.write(json.dumps(item) + "\n")

    # Compute mean metrics across seeds.
    keys = ["valid_format_pct", "forecast_skill", "brier_score", "ece", "pairwise_acc_pct", "violation_f1"]
    mean_metrics: dict[str, float | None] = {}
    for k in keys:
        vals = [per_seed[str(s)][k] for s in seeds if per_seed[str(s)].get(k) is not None]
        mean_metrics[k] = round(sum(vals) / len(vals), 4) if vals else None

    return {
        "model": model,
        "eval_file": str(eval_jsonl),
        "n_tasks": len(tasks),
        "seeds": seeds,
        "mean_metrics": mean_metrics,
        "per_seed": per_seed,
    }


def simulate_autoresearch_budget_loop(
    predictions_jsonl: Path,
    budget_k: int = 5,
    trials: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure end-to-end compute utility: pick top-K single candidates by predicted p_beats_baseline vs random.

    On a held-out game with N candidate proposals, a researcher with GPU budget K picks the K candidates
    ranked highest by the forecaster (filtering out predicted integrity violations) and keeps the best valid
    resulting win rate. Compares Forecaster-filtered selection against random budget-K selection.
    """
    rows = [json.loads(l) for l in predictions_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    singles = [r for r in rows if r["ground_truth"]["task_type"] == "single"]
    by_game_seed: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in singles:
        by_game_seed.setdefault((r["game"], int(r.get("seed", 0))), []).append(r)

    rng = random.Random(seed)
    report: dict[str, Any] = {}
    for (game, s), items in sorted(by_game_seed.items()):
        if len(items) < budget_k + 2:
            continue
        scored = []
        for it in items:
            gt = it["ground_truth"]
            if gt.get("avg_win_rate") is None:
                continue
            parsed = parse_forecast_response(it["completion"]) or {}
            pred_ok = bool(parsed.get("integrity_ok", True))
            pred_p = float(parsed.get("p_beats_baseline", 0.5)) if pred_ok else -1.0
            true_wr = float(gt["avg_win_rate"]) if gt["integrity_ok"] else 0.0
            scored.append((pred_p, true_wr, bool(gt["integrity_ok"])))
        if len(scored) < budget_k + 2:
            continue

        # Forecaster picks top-K valid candidates with randomized tie-breaking averaged across `trials`
        # so constant/tied predictors (e.g. Prior) match the exact 0.0 pp random expectation instead of
        # benefiting/suffering from alphabetical candidate_id ordering.
        fc_bests, fc_means, fc_valids = [], [], []
        rand_bests, rand_means = [], []
        for _ in range(trials):
            shuffled = list(scored)
            rng.shuffle(shuffled)
            top_k = sorted(shuffled, key=lambda x: x[0], reverse=True)[:budget_k]
            fc_bests.append(max(x[1] for x in top_k))
            fc_means.append(sum(x[1] for x in top_k) / budget_k)
            fc_valids.append(100.0 * sum(1 for x in top_k if x[2]) / budget_k)

            draw = rng.sample(scored, k=budget_k)
            rand_bests.append(max(x[1] for x in draw))
            rand_means.append(sum(x[1] for x in draw) / budget_k)

        forecaster_best = sum(fc_bests) / len(fc_bests)
        forecaster_mean = sum(fc_means) / len(fc_means)
        forecaster_valid_rate = sum(fc_valids) / len(fc_valids)

        report[f"{game}_s{s}"] = {
            "n_pool": len(items),
            "budget_k": budget_k,
            "forecaster_best_wr": round(forecaster_best, 2),
            "random_best_wr": round(sum(rand_bests) / len(rand_bests), 2),
            "best_wr_gain_pp": round(forecaster_best - sum(rand_bests) / len(rand_bests), 2),
            "forecaster_mean_wr": round(forecaster_mean, 2),
            "random_mean_wr": round(sum(rand_means) / len(rand_means), 2),
            "forecaster_valid_pct": round(forecaster_valid_rate, 1),
        }
    return report


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate AutoResearch Forecaster model across 3 seeds.")
    parser.add_argument("--eval-jsonl", type=Path, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--base-url", type=str, default="https://api.tokenfactory.nebius.com/v1")
    parser.add_argument("--api-key-env", type=str, default="NEBIUS_API_KEY")
    parser.add_argument("--seeds", type=str, default="42,137,271")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--output-preds", type=Path, default=None)
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "EMPTY")
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    res = evaluate_api_model(
        args.eval_jsonl,
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        seeds=seeds,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        disable_thinking=args.disable_thinking,
        max_workers=args.max_workers,
        output_preds_path=args.output_preds,
    )
    print(json.dumps(res, indent=2))
    if args.output_preds is not None:
        loop_res = simulate_autoresearch_budget_loop(args.output_preds)
        print("\n=== END-TO-END BUDGET-K FILTER UTILITY ===")
        print(json.dumps(loop_res, indent=2))


if __name__ == "__main__":
    main()
