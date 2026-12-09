"""Generate calc-first, calibrated point-in-time SFT v2 traces on train/val (never test).

Key fixes over v1 (diagnosed from v1 SFT ablation):
1. Calc-first reasoning: compute exact additive probability update (`base + pro_yes - pro_no`)
   and verify `confidence_band` thresholds (`|p - 0.5| < 0.15 -> low`, `0.15..0.30 -> moderate`,
   `>= 0.30 -> high`) INSIDE `<reasoning>` BEFORE emitting JSON.
2. Eliminate rejection-sampling survivorship overconfidence: moderate probabilities inside
   [0.24, 0.76] given unresolved pre-cutoff uncertainty, keep balanced YES/NO coverage, and
   avoid aggressive Brier filtering that teaches extreme guesses.
3. Strictly blind: teacher (`gpt-5.4-mini`) sees ONLY `as_of_date` frozen Linkup Rewind sources,
   never future outcomes or prediction-market prices.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from projects.rewindcast.core.schema import SYSTEM_PROMPT, build_forecast_messages
from projects.rewindcast.core.verifier import expected_confidence_band, score_row

DATA_DIR = Path("projects/rewindcast/data/v1")

V2_TEACHER_SYSTEM = (
    SYSTEM_PROMPT
    + """

CALC-FIRST REASONING & CALIBRATION PROTOCOL:
Think concisely in 5 short structured lines inside <reasoning>...</reasoning> BEFORE emitting the compact JSON:
1. Base rate: state a grounded reference-class base_rate (typically 0.35..0.60 when uncertain).
2. Evidence: pick 2 to 4 verbatim contiguous quotes (30-110 chars each, zero edits/ellipses) from the frozen as_of_date sources with PRO_YES / PRO_NO / CONTEXT stances.
3. Exact math: compute `p` with simple exact additive arithmetic (`base = X; pro_yes = Y; pro_no = Z; p = round(base + pro_yes - pro_no, 4)`), keeping `p` moderated inside [0.24, 0.76] because real-world pre-cutoff events retain substantial residual uncertainty unless resolution is already virtually locked in.
4. Band check: compute `|p - 0.5|` explicitly -> `< 0.15` (0.36..0.64) = `"low"`, `0.15 <= |p - 0.5| < 0.30` (0.21..0.35 or 0.65..0.79) = `"moderate"`, `>= 0.30` = `"high"`.
5. Risk: name the key unresolved factor as of as_of_date.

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
    client: httpx.Client, api_key: str, row: dict[str, Any], model: str = "gpt-5.4-mini"
) -> tuple[dict[str, Any] | None, str]:
    msgs = build_forecast_messages(row)
    base_msgs = [
        {"role": "system", "content": V2_TEACHER_SYSTEM},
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
                timeout=45.0,
            )
            if resp.status_code != 200:
                last_err = f"http_{resp.status_code}"
                time.sleep(1.0 * (attempt + 1))
                continue
            raw = ((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        except Exception as exc:
            last_err = f"exc_{type(exc).__name__}"
            time.sleep(1.0)
            continue

        reasoning, ans = _split_reasoning_and_json(raw)
        if not reasoning or len(reasoning) < 40:
            last_fb = "missing <reasoning>...</reasoning>"
            last_err = "no_reasoning"
            continue
        sc = score_row(ans, row)
        if sc["strict_grounded_pass"] and abs(sc["probability"] - 0.5) <= 0.26:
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
                f"use simple additive arithmetic `base=...; pro_yes=...; pro_no=...; p=round(base+pro_yes-pro_no, 4)` so p={sc['probability']} (got {sc['python_calc_p']})"
            )
        if abs(sc["probability"] - 0.5) > 0.26:
            errs.append(f"probability={sc['probability']} too extreme; moderate inside [0.24, 0.76]")
        last_fb = "; ".join(errs)
        last_err = errs[0][:50] if errs else "unknown"

    return None, last_err


def main() -> None:
    t0 = time.perf_counter()
    api_key = _load_openai_key()
    summary: dict[str, Any] = {"splits": {}}

    with httpx.Client() as client:
        for sp in ("train", "val"):
            rows = [json.loads(l) for l in (DATA_DIR / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            reasons = Counter()
            all_ok: list[dict[str, Any]] = []

            with ThreadPoolExecutor(max_workers=24) as pool:
                futs = {pool.submit(_generate_one, client, api_key, r): r for r in rows}
                for fut in as_completed(futs):
                    rec, status = fut.result()
                    reasons[status] += 1
                    if rec is not None:
                        all_ok.append(rec)

            # Keep ALL strictly verified blind traces on val, and on train drop only severe wrong-side outliers (brier > 0.44)
            # This eliminates v1's survivorship overconfidence while keeping mild directional calibration signal!
            if sp == "train":
                kept = [rec for rec in all_ok if rec["score"]["brier_score"] <= 0.44]
            else:
                kept = all_ok

            out_path = DATA_DIR / f"{sp}_sft_v2.jsonl"
            with out_path.open("w", encoding="utf-8") as fh:
                for rec in kept:
                    fh.write(json.dumps({"id": rec["id"], "messages": rec["messages"]}, ensure_ascii=False) + "\n")

            n = max(1, len(kept))
            probs = [r["score"]["probability"] for r in kept]
            briers = [r["score"]["brier_score"] for r in kept]
            ys = [r["score"]["outcome"] for r in kept]
            dacc = sum(1 for r in kept if r["score"]["direction_correct"]) / n
            st = {
                "source_rows": len(rows),
                "strict_blind_ok": len(all_ok),
                "kept_rows": len(kept),
                "mean_brier": round(sum(briers) / n, 4),
                "yes_rate": round(sum(ys) / n, 4),
                "mean_p": round(sum(probs) / n, 4),
                "mean_conf": round(sum(abs(p - 0.5) for p in probs) / n, 4),
                "extreme": sum(1 for p in probs if p < 0.15 or p > 0.85),
                "dir_acc": round(dacc, 4),
                "status_counts": dict(reasons.most_common(8)),
            }
            summary["splits"][sp] = st
            print(f"[{sp}_sft_v2] {json.dumps(st, indent=2)}")

    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    Path("projects/rewindcast/artifacts/sft_v2_data_stats.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
