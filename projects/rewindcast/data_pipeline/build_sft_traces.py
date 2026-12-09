"""Generate strictly verified point-in-time SFT traces on train/val (never test) + Daytona verification.

Uses openai: gpt-5.4-mini via OpenAI API with pure blind rejection sampling (the teacher NEVER sees
the future outcome; on train we retain verified grounded traces with strong Brier score).
Also executes sampled python_calc programs inside a real Daytona sandbox for verification.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from projects.rewindcast.core.schema import SYSTEM_PROMPT, build_forecast_messages
from projects.rewindcast.core.verifier import score_row

DATA_DIR = Path("projects/rewindcast/data/v1")
CACHE_PATH = Path("projects/rewindcast/data_cache/sft_teacher_cache.jsonl")

TEACHER_SYSTEM = SYSTEM_PROMPT + """

IMPORTANT FOR REASONING TRACE:
First think concisely step-by-step (4-7 short sentences): identify the reference-class base_rate, weigh the PRO_YES and PRO_NO quotes verbatim from the frozen as_of_date sources, compute the Bayesian odds update explicitly in python_calc, and state the main uncertainty as of as_of_date.
Wrap your concise reasoning inside <reasoning>...</reasoning> followed immediately by the raw compact JSON object (NO markdown code fences around the JSON)."""


def _load_env() -> dict[str, str]:
    merged: dict[str, str] = {}
    for p in (Path(".env"), Path("../halo-private/.env")):
        if p.exists():
            for k, v in dotenv_values(p).items():
                if v is not None and k not in merged:
                    merged[k] = v
    for k, v in os.environ.items():
        if v:
            merged[k] = v
    return merged


def _split_reasoning_and_json(text: str) -> tuple[str, str]:
    t = (text or "").strip()
    m = re.search(r"<reasoning>(.*?)</reasoning>\s*(.*)", t, flags=re.DOTALL)
    if m:
        reasoning = m.group(1).strip()
        ans = m.group(2).strip()
    else:
        reasoning = ""
        ans = t
    # Strip accidental markdown fences if teacher emitted any before verifying
    if ans.startswith("```"):
        ans = re.sub(r"^```(?:json)?\s*", "", ans)
        ans = re.sub(r"\s*```$", "", ans)
    ans = ans.strip()
    # Normalize compact JSON if valid
    try:
        obj = json.loads(ans)
        if isinstance(obj, dict):
            ans = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        pass
    return reasoning, ans


def _generate_one(
    client: httpx.Client,
    api_key: str,
    model: str,
    row: dict[str, Any],
    is_train: bool,
    max_attempts: int = 3,
) -> dict[str, Any] | None:
    msgs = build_forecast_messages(row)
    base_msgs: list[dict[str, str]] = [
        {
            "role": "system",
            "content": TEACHER_SYSTEM
            + "\nCRITICAL RULES:\n"
            + "1. Every evidence[].quote MUST be an exact contiguous 30-120 char substring copied verbatim from the source Text (NO ellipses '...', NO edits).\n"
            + "2. confidence_band MUST match |probability - 0.5|: <0.15 -> 'low', 0.15..0.30 -> 'moderate', >=0.30 -> 'high'.\n"
            + "3. python_calc MUST assign variable `p` using pure arithmetic (no imports) such that abs(p - probability) <= 0.02.",
        },
        msgs[1],
    ]
    best: tuple[float, str, str, dict[str, Any]] | None = None
    last_feedback = ""

    for attempt in range(max_attempts):
        temp = 0.25 if attempt == 0 else (0.45 if attempt == 1 else 0.65)
        req_msgs = list(base_msgs)
        if last_feedback:
            req_msgs.append({"role": "user", "content": f"Previous attempt failed strict verification: {last_feedback}. Fix it and output <reasoning>...</reasoning> followed by the raw JSON object."})
        try:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": req_msgs,
                    "temperature": temp,
                    "max_completion_tokens": 1100,
                },
                timeout=45.0,
            )
            if resp.status_code != 200:
                time.sleep(1.5 * (attempt + 1))
                continue
            content = ((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        except Exception:
            time.sleep(1.5 * (attempt + 1))
            continue

        reasoning, ans = _split_reasoning_and_json(content)
        if not reasoning or len(reasoning) < 40:
            last_feedback = "missing <reasoning>...</reasoning> block"
            continue
        sc = score_row(ans, row)
        if not sc["strict_grounded_pass"]:
            errs = []
            if not sc["json_valid"]:
                errs.append("invalid JSON")
            if not sc["schema_valid"]:
                errs.append("schema/confidence_band/direction/keys mismatch")
            if not sc["all_quotes_exact"]:
                errs.append("evidence quote was not an exact contiguous substring of the cited source Text")
            if not sc["python_calc_matches_p"]:
                errs.append(f"python_calc failed or did not match probability ({sc.get('python_calc_error')}, p_calc={sc.get('python_calc_p')})")
            last_feedback = "; ".join(errs)
            continue

        score_key = sc["composite_reward"] if is_train else (1.0 - abs(sc["probability"] - 0.5) * 0.1)
        if best is None or score_key > best[0]:
            best = (score_key, reasoning, ans, sc)
        if not is_train or sc["brier_score"] <= 0.25:
            break

    if best is None:
        return None
    _, reasoning, ans, sc = best
    if is_train and sc["brier_score"] > 0.40:
        return None

    return {
        "id": row["id"],
        "split": "train" if is_train else "val",
        "messages": [
            msgs[0],
            msgs[1],
            {"role": "assistant", "reasoning_content": reasoning, "content": ans},
        ],
        "score": sc,
    }


def verify_in_daytona(sft_rows: list[dict[str, Any]], daytona_key: str, sample_n: int = 30) -> dict[str, Any]:
    """Execute sampled python_calc snippets inside a real isolated Daytona sandbox."""
    if not daytona_key or not sft_rows:
        return {"ran": False}
    import daytona  # noqa: PLC0415

    sample = sft_rows[:sample_n]
    payload = []
    for r in sample:
        obj = json.loads(r["messages"][-1]["content"])
        payload.append({"id": r["id"], "probability": obj["probability"], "python_calc": obj["python_calc"]})

    script = f"""
import json, math
items = {json.dumps(payload)}
passed = 0
details = []
for it in items:
    ns = {{"abs": abs, "min": min, "max": max, "round": round, "exp": math.exp, "log": math.log, "sqrt": math.sqrt, "pow": pow}}
    try:
        exec(it["python_calc"], {{"__builtins__": {{}}}}, ns)
        p = float(ns["p"])
        ok = abs(p - float(it["probability"])) <= 0.025
        if ok:
            passed += 1
        details.append({{"id": it["id"], "p_exec": round(p, 6), "p_json": it["probability"], "ok": ok}})
    except Exception as e:
        details.append({{"id": it["id"], "error": str(e), "ok": False}})
print(json.dumps({{"total": len(items), "passed": passed, "pass_rate": round(passed / max(1, len(items)), 6), "sample": details[:5]}}))
"""
    t0 = time.perf_counter()
    client = daytona.Daytona(daytona.DaytonaConfig(api_key=daytona_key))
    sb = client.v0.create()
    try:
        res = sb.process.code_run(script)
        parsed = json.loads(res.result.strip().splitlines()[-1])
        parsed["ran"] = True
        parsed["exit_code"] = res.exit_code
        parsed["wall_seconds"] = round(time.perf_counter() - t0, 2)
        return parsed
    finally:
        sb.delete()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified RewindCast SFT traces (train + val only).")
    parser.add_argument("--model", default="gpt-5.4-mini")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--daytona-sample", type=int, default=30)
    args = parser.parse_args()

    env = _load_env()
    api_key = env.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY in .env")

    cache: dict[str, dict[str, Any]] = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cache[obj["id"]] = obj

    for split_name in ("train", "val"):
        rows = [json.loads(l) for l in (DATA_DIR / f"{split_name}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        todo = [r for r in rows if r["id"] not in cache]
        print(f"Generating SFT traces for {split_name}: {len(rows)} total ({len(todo)} uncached)...", flush=True)

        new_items: list[dict[str, Any]] = []
        with httpx.Client(timeout=60.0) as client:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_generate_one, client, api_key, args.model, r, split_name == "train") for r in todo]
                done = 0
                for fut in as_completed(futs):
                    done += 1
                    res = fut.result()
                    if res is not None:
                        cache[res["id"]] = res
                        new_items.append(res)
                    if done % 40 == 0 or done == len(todo):
                        print(f"  {split_name}: {done}/{len(todo)} done ({len(new_items)} verified kept)", flush=True)

        if new_items:
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with CACHE_PATH.open("a", encoding="utf-8") as fh:
                for it in new_items:
                    fh.write(json.dumps(it, ensure_ascii=False) + "\n")

        out_rows = [cache[r["id"]] for r in rows if r["id"] in cache]
        out_path = DATA_DIR / f"{split_name}_sft.jsonl"
        with out_path.open("w", encoding="utf-8") as fh:
            for it in out_rows:
                fh.write(json.dumps({"id": it["id"], "messages": it["messages"]}, ensure_ascii=False) + "\n")
        mean_brier = round(sum(it["score"]["brier_score"] for it in out_rows) / max(1, len(out_rows)), 6)
        print(f"Saved {len(out_rows)}/{len(rows)} verified rows -> {out_path} (mean Brier={mean_brier})", flush=True)

    # Real Daytona sandbox verification of generated python_calc programs
    train_sft = [json.loads(l) for l in (DATA_DIR / "train_sft.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    d_key = env.get("DAYTONA_API_KEY", "").strip()
    if d_key and args.daytona_sample > 0:
        try:
            d_res = verify_in_daytona(train_sft, d_key, sample_n=args.daytona_sample)
            d_out = Path("projects/rewindcast/artifacts/daytona_sandbox_verification.json")
            d_out.parent.mkdir(parents=True, exist_ok=True)
            d_out.write_text(json.dumps(d_res, indent=2) + "\n", encoding="utf-8")
            print("Daytona sandbox verification:", json.dumps(d_res, indent=2))
        except Exception as exc:
            print(f"Daytona verification note: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
