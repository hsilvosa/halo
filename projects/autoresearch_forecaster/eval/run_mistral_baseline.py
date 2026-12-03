"""Evaluate frontier Mistral models (e.g., Mistral Large 4 / Magistral) as zero-shot reference baselines."""

import argparse
import concurrent.futures
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from projects.autoresearch_forecaster.eval.scoring import summarize_eval_predictions
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv


def _extract_mistral_text(message: dict[str, Any]) -> str:
    """Flatten Mistral chat message (supports both structured thinking blocks and plain string content)."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        think_parts: list[str] = []
        text_parts: list[str] = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "thinking":
                for sub in blk.get("thinking") or []:
                    if isinstance(sub, dict) and sub.get("text"):
                        think_parts.append(str(sub["text"]))
            elif btype == "text" and blk.get("text"):
                text_parts.append(str(blk["text"]))
        if think_parts:
            return "<think>\n" + "\n".join(think_parts) + "\n</think>\n" + "\n".join(text_parts)
        return "\n".join(text_parts)
    return ""


def _call_mistral_one(
    api_key: str,
    model: str,
    prompt: list[dict[str, str]],
    seed: int,
    max_tokens: int,
    temperature: float,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "random_seed": seed,
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(6):
        req = urllib.request.Request(
            "https://api.mistral.ai/v1/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                return _extract_mistral_text(obj["choices"][0]["message"])
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            raise RuntimeError(f"Mistral HTTP {exc.code}: {body}") from exc
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(20.0, 2.0 * (2**attempt)))
    return ""


def run_split(
    api_key: str,
    model: str,
    tasks_path: Path,
    out_path: Path,
    seeds: list[int],
    max_tokens: int = 3072,
    temperature: float = 0.2,
    workers: int = 8,
) -> dict[str, Any]:
    rows = [json.loads(l) for l in tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    jobs = [(r, s) for s in seeds for r in rows]
    results: list[dict[str, Any] | None] = [None] * len(jobs)
    t0 = time.perf_counter()
    done = 0

    def _work(idx: int) -> tuple[int, dict[str, Any]]:
        r, s = jobs[idx]
        txt = _call_mistral_one(api_key, model, r["prompt"], seed=s, max_tokens=max_tokens, temperature=temperature)
        return idx, {
            "id": r["id"],
            "game": r["game"],
            "seed": s,
            "completion": txt,
            "ground_truth": r["ground_truth"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, i) for i in range(len(jobs))]
        for fut in concurrent.futures.as_completed(futs):
            idx, rec = fut.result()
            results[idx] = rec
            done += 1
            if done % 40 == 0 or done == len(jobs):
                print(f"[{model} {tasks_path.stem}] {done}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    final_rows = [r for r in results if r is not None]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in final_rows) + "\n", encoding="utf-8")
    summary = summarize_eval_predictions(final_rows)
    print(f"SUMMARY [{model} | {tasks_path.stem}]:", json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    load_dotenv()
    api_key = os.environ.get("MISTRAL_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("MISTRAL_API_KEY missing in .env")

    parser = argparse.ArgumentParser(description="Evaluate Mistral frontier models on AutoResearch Forecaster splits.")
    parser.add_argument("--model", type=str, default="mistral-large-latest")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    run_split(api_key, args.model, args.tasks, args.out, seeds=seeds, max_tokens=args.max_tokens, workers=args.workers)


if __name__ == "__main__":
    main()
