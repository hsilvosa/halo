"""Generate high-signal calc-first calibrated SFT v3 traces on RewindCast v2 (train/val only, never test).

Uses frontier `openai: gpt-5.4` STRICTLY BLIND (seeing only as_of_date frozen dual-query sources,
never future outcomes or market prices), with incremental JSONL caching.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any

import httpx
from dotenv import dotenv_values

from projects.rewindcast.core.schema import SYSTEM_PROMPT, build_forecast_messages
from projects.rewindcast.core.verifier import expected_confidence_band, score_row

DATA_DIR = Path("projects/rewindcast/data/v2")
CACHE_PATH = Path("projects/rewindcast/data_cache/sft_v3_gpt54_cache.jsonl")

V3_TEACHER_SYSTEM = (
    SYSTEM_PROMPT
    + """

CALC-FIRST SUPERFORECASTING PROTOCOL:
Think concisely in 5 structured lines inside <reasoning>...</reasoning> BEFORE emitting the compact JSON:
1. Base rate: anchor on a realistic reference-class base_rate for this domain and resolution horizon.
2. Evidence: select 2 to 4 verbatim contiguous quotes (30-110 chars each, zero edits/ellipses) from the frozen as_of_date sources with PRO_YES / PRO_NO / CONTEXT stances; pay special attention to polls, official schedules, analyst forecasts, and concrete pre-cutoff constraints.
3. Exact math: compute `p` with simple exact additive arithmetic (`base = X; pro_yes = Y; pro_no = Z; p = round(base + pro_yes - pro_no, 4)`). Use the full calibrated range `[0.15, 0.85]` when frozen evidence clearly favors one outcome, and stay near `[0.35, 0.65]` when evidence is mixed or indirect. Avoid extreme `< 0.12` or `> 0.88` overconfidence unless resolution is virtually locked in.
4. Band check: compute `|p - 0.5|` explicitly -> `< 0.15` (0.36..0.64) = `"low"`, `0.15 <= |p - 0.5| < 0.30` (0.21..0.35 or 0.65..0.79) = `"moderate"`, `>= 0.30` (<=0.20 or >=0.80) = `"high"`.
5. Risk: name the primary unresolved risk as of as_of_date.

Output `<reasoning>...</reasoning>` immediately followed by the raw compact JSON object (NO markdown fences).
CRITICAL: `python_calc` MUST use the EXACT same simple additive formula computed in step 3 (`base = ...; pro_yes = ...; pro_no = ...; p = round(base + pro_yes - pro_no, 4)`) so `abs(p - probability) <= 0.005`."""
)


def _load_openai_key() -> str:
    k = os.environ.get("OPENAI_API_KEY", "").strip()
    if k:
        return k
    for p in (Path(".env"), Path("../halo-private/.env")):
        if p.exists():
            vals = dotenv_values(p)
            if vals.get("OPENAI_API_KEY"):
                return str(vals["OPENAI_API_KEY"]).strip()
    raise RuntimeError("Missing OPENAI_API_KEY")


def _split_reasoning_and_json(text: str) -> tuple[str, str]:
    t = (text or "").strip()
    m = re.search(r"<reasoning>(.*?)</reasoning>\s*(.*)", t, flags=re.DOTALL)
    if m:
        reasoning = m.group(1).strip()
        ans = m.group(2).strip()
    else:
        reasoning = ""
        ans = t
    if ans.startswith("```"):
        ans = re.sub(r"^```(?:json)?\s*", "", ans)
        ans = re.sub(r"\s*```$", "", ans)
    ans = ans.strip()
    try:
        obj = json.loads(ans)
        if isinstance(obj, dict):
            ans = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        pass
    return reasoning, ans


def _generate_one(
    client: httpx.Client, api_key: str, row: dict[str, Any], model: str
) -> tuple[dict[str, Any] | None, str]:
    msgs = build_forecast_messages(row)
    base_msgs = [
        {"role": "system", "content": V3_TEACHER_SYSTEM},
        msgs[1],
    ]
    last_fb = ""
    last_err = "failed"

    for attempt in range(3):
        req_msgs = list(base_msgs)
        if last_fb:
            req_msgs.append(
                {
                    "role": "user",
                    "content": f"Fix these verification issues: {last_fb}. Output <reasoning>...</reasoning> followed by raw compact JSON.",
                }
            )
        try:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": req_msgs,
                    "temperature": 0.25 if attempt == 0 else 0.45,
                    "max_completion_tokens": 1100,
                },
                timeout=60.0,
            )
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = f"http_{resp.status_code}"
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code != 200:
                last_err = f"http_{resp.status_code}"
                break
            raw = ((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        except Exception as exc:
            last_err = f"exc_{type(exc).__name__}"
            time.sleep(1.5)
            continue

        reasoning, ans = _split_reasoning_and_json(raw)
        if not reasoning or len(reasoning) < 40:
            last_fb = "missing <reasoning>...</reasoning>"
            last_err = "no_reasoning"
            continue
        sc = score_row(ans, row)
        if sc["strict_grounded_pass"] and 0.12 <= sc["probability"] <= 0.88:
            return {
                "id": row["id"],
                "messages": msgs + [{"role": "assistant", "reasoning_content": reasoning, "content": ans}],
                "score": sc,
            }, "ok"

        errs = []
        if not sc["json_valid"]:
            errs.append("invalid JSON")
        if not sc["schema_valid"]:
            errs.append(f"confidence_band must be '{expected_confidence_band(sc['probability'])}' for p={sc['probability']}")
        if not sc["all_quotes_exact"]:
            errs.append("every evidence quote must be a byte-exact >=20-char substring from source Text")
        if not sc["python_calc_matches_p"]:
            errs.append(
                f"use exact additive arithmetic `base=...; pro_yes=...; pro_no=...; p=round(base+pro_yes-pro_no, 4)` so p={sc['probability']} (got {sc['python_calc_p']})"
            )
        if not (0.12 <= sc["probability"] <= 0.88):
            errs.append(f"probability={sc['probability']} too extreme; keep inside [0.15, 0.85]")
        last_fb = "; ".join(errs)
        last_err = errs[0][:50] if errs else "unknown"

    return None, last_err


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-5.4")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    t0 = time.perf_counter()
    api_key = _load_openai_key()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)

    cached: dict[str, dict[str, Any]] = {}
    if CACHE_PATH.exists():
        for l in CACHE_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                obj = json.loads(l)
                cached[obj["id"]] = obj
    print(f"Loaded {len(cached)} cached traces from {CACHE_PATH}", flush=True)

    write_lock = Lock()
    summary: dict[str, Any] = {"model": args.model, "splits": {}}

    with httpx.Client() as client, CACHE_PATH.open("a", encoding="utf-8") as cache_fh:
        for sp in ("train", "val"):
            rows = [json.loads(l) for l in (DATA_DIR / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            reasons = Counter()
            all_ok: list[dict[str, Any]] = []
            todo: list[dict[str, Any]] = []

            for r in rows:
                if r["id"] in cached:
                    rec = cached[r["id"]]
                    all_ok.append(rec)
                    reasons["cached_ok"] += 1
                else:
                    todo.append(r)

            print(f"[{sp}] total={len(rows)}, cached={len(all_ok)}, generating={len(todo)} via {args.model}...", flush=True)
            done = 0
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(_generate_one, client, api_key, r, args.model): r for r in todo}
                for fut in as_completed(futs):
                    done += 1
                    rec, status = fut.result()
                    reasons[status] += 1
                    if rec is not None:
                        all_ok.append(rec)
                        with write_lock:
                            cache_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            cache_fh.flush()
                    if done % 100 == 0 or done == len(todo):
                        print(f"  [{sp}] progress: {done}/{len(todo)} (total ok={len(all_ok)})", flush=True)

            # On val keep ALL strictly verified blind traces; on train drop severe wrong-side outliers (brier > 0.42)
            kept = [rec for rec in all_ok if rec["score"]["brier_score"] <= 0.42] if sp == "train" else all_ok

            out_path = DATA_DIR / f"{sp}_sft_v3.jsonl"
            with out_path.open("w", encoding="utf-8") as fh:
                for rec in kept:
                    fh.write(json.dumps({"id": rec["id"], "messages": rec["messages"]}, ensure_ascii=False) + "\n")

            n = max(1, len(kept))
            probs = [r["score"]["probability"] for r in kept]
            briers = [r["score"]["brier_score"] for r in kept]
            ys = [r["score"]["outcome"] for r in kept]
            pos = [p for p, y in zip(probs, ys) if y == 1]
            neg = [p for p, y in zip(probs, ys) if y == 0]
            auc = sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg) / max(1, len(pos) * len(neg))
            dacc = sum(1 for r in kept if r["score"]["direction_correct"]) / n
            st = {
                "source_rows": len(rows),
                "strict_blind_ok": len(all_ok),
                "kept_rows": len(kept),
                "mean_brier": round(sum(briers) / n, 4),
                "roc_auc": round(auc, 4),
                "yes_rate": round(sum(ys) / n, 4),
                "mean_p": round(sum(probs) / n, 4),
                "mean_conf": round(sum(abs(p - 0.5) for p in probs) / n, 4),
                "extreme": sum(1 for p in probs if p < 0.15 or p > 0.85),
                "dir_acc": round(dacc, 4),
                "status_counts": dict(reasons.most_common(8)),
            }
            summary["splits"][sp] = st
            print(f"[{sp}_sft_v3] {json.dumps(st, indent=2)}", flush=True)

    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    Path("projects/rewindcast/artifacts/sft_v3_data_stats.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
