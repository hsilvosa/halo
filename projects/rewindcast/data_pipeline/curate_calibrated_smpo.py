"""Curate outcome-calibrated, anti-overconfidence SMPO pairs strictly on train/val.

1. Keeps clean on-policy/teacher pairs where chosen is strictly grounded,
   well-calibrated (|p - 0.5| <= 0.25), and accurate (brier <= 0.32).
2. For remaining train/val pairs where the real on-policy SFT rejected rollout was
   overconfident or broke schema/python_calc, queries gpt-5.4-mini STRICTLY BLIND
   (seeing only the as_of_date frozen sources, never outcome or market price) with
   a conservative calibration instruction + <reasoning>...</reasoning> trace.
3. Saves projects/rewindcast/data/v1/smpo_{train,val}.jsonl and artifacts/smpo_curated_stats.json.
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

CALIBRATED_TEACHER_SYSTEM = (
    SYSTEM_PROMPT
    + """

IMPORTANT FOR REASONING TRACE & CALIBRATION:
First think concisely step-by-step (4-6 short sentences): identify the reference-class base_rate, weigh the PRO_YES and PRO_NO quotes verbatim from the frozen as_of_date sources, compute the Bayesian odds update explicitly in python_calc, and state the main uncertainty as of as_of_date.
Wrap your concise reasoning inside <reasoning>...</reasoning> followed immediately by the raw compact JSON object (NO markdown code fences).

CRITICAL CALIBRATION & VERIFICATION RULES:
1. Real-world events queried days/weeks before resolution carry substantial unresolved uncertainty. Keep probability moderated inside [0.24, 0.76] (avoid extreme <0.20 or >0.80 overconfidence unless resolution is already virtually locked in).
2. Every evidence[].quote MUST be an exact contiguous 30-120 char substring copied verbatim from the source Text (NO ellipses '...', NO edits).
3. confidence_band MUST match |probability - 0.5|: <0.15 -> 'low' (0.36..0.64), 0.15..0.30 -> 'moderate' (0.21..0.35 or 0.65..0.79), >=0.30 -> 'high'.
4. python_calc MUST assign variable `p` using pure arithmetic (no imports) such that abs(p - probability) <= 0.01."""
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


def _extract_question(prompt_msgs: list[dict[str, str]]) -> str:
    u = prompt_msgs[-1]["content"]
    for ln in u.splitlines():
        if ln.startswith("Question: "):
            return ln[len("Question: ") :].strip()
    raise ValueError("Question line not found in prompt")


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


def _blind_calibrated_draw(
    client: httpx.Client, api_key: str, row: dict[str, Any], model: str = "gpt-5.4-mini"
) -> tuple[str, str, dict[str, Any], str]:
    msgs = build_forecast_messages(row)
    base_msgs = [
        {"role": "system", "content": CALIBRATED_TEACHER_SYSTEM},
        msgs[1],
    ]
    last_fb = ""
    last_err = "no_valid_draw"

    for attempt in range(3):
        req_msgs = list(base_msgs)
        if last_fb:
            req_msgs.append(
                {
                    "role": "user",
                    "content": f"Previous attempt failed: {last_fb}. Fix and output <reasoning>...</reasoning> followed by compact JSON.",
                }
            )
        try:
            resp = client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": req_msgs,
                    "temperature": 0.30 if attempt == 0 else 0.50,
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
        if not reasoning or len(reasoning) < 30:
            last_fb = "missing <reasoning>...</reasoning>"
            last_err = "no_reasoning"
            continue
        sc = score_row(ans, row)
        if sc["strict_grounded_pass"] and abs(sc["probability"] - 0.5) <= 0.26:
            return reasoning, ans, sc, "ok"

        errs = []
        if not sc["json_valid"]:
            errs.append("invalid JSON")
        if not sc["schema_valid"]:
            errs.append(f"confidence_band must be {expected_confidence_band(sc['probability'])} for p={sc['probability']}")
        if not sc["all_quotes_exact"]:
            errs.append("quotes must be byte-exact >=20-char verbatim substrings from source Text")
        if not sc["python_calc_matches_p"]:
            errs.append(f"python_calc p={sc['python_calc_p']} must match probability={sc['probability']} within 0.01")
        if abs(sc["probability"] - 0.5) > 0.26:
            errs.append(f"probability={sc['probability']} too extreme; moderate inside [0.24, 0.76]")
        last_fb = "; ".join(errs)
        last_err = errs[0] if errs else "unknown"

    return "", "", {}, last_err


def main() -> None:
    t0 = time.perf_counter()
    api_key = _load_openai_key()
    curated_stats: dict[str, Any] = {"splits": {}}

    with httpx.Client() as client:
        for sp in ("train", "val"):
            meta = {
                r["question"].strip(): r
                for r in [json.loads(l) for l in Path(f"projects/rewindcast/data/v1/{sp}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            }
            raw_path = Path(f"projects/rewindcast/data/v1/smpo_{sp}.jsonl")
            backup_path = Path(f"projects/rewindcast/data_cache/smpo_{sp}_raw_onpolicy.jsonl")
            raw_pairs = [json.loads(l) for l in backup_path.read_text(encoding="utf-8").splitlines() if l.strip()]

            kept_pairs: list[dict[str, Any]] = []
            needs_recal: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
            n_direct = 0

            for pair in raw_pairs:
                row = meta[_extract_question(pair["prompt"])]
                sc_c = score_row(pair["chosen"][-1]["content"], row)
                sc_r = score_row(pair["rejected"][-1]["content"], row)
                if (
                    sc_c["strict_grounded_pass"]
                    and sc_c["brier_score"] <= 0.32
                    and abs(sc_c["probability"] - 0.5) <= 0.25
                    and (sc_c["composite_reward"] - sc_r["composite_reward"]) >= 0.08
                ):
                    kept_pairs.append(pair)
                    n_direct += 1
                else:
                    needs_recal.append((pair, row, sc_r))

            print(f"[{sp}] Direct clean pairs: {n_direct}/{len(raw_pairs)}; blind recalibration candidates: {len(needs_recal)}")
            n_recal = 0
            reasons = Counter()

            with ThreadPoolExecutor(max_workers=16) as pool:
                fut_map = {
                    pool.submit(_blind_calibrated_draw, client, api_key, row): (pair, row, sc_r)
                    for pair, row, sc_r in needs_recal
                }
                for fut in as_completed(fut_map):
                    pair, row, sc_r = fut_map[fut]
                    th, content, sc_new, status = fut.result()
                    if status != "ok":
                        reasons[status] += 1
                        continue
                    gap = sc_new["composite_reward"] - sc_r["composite_reward"]
                    if sc_new["brier_score"] <= 0.36 and (
                        (gap >= 0.08 and sc_new["brier_score"] <= sc_r["brier_score"] + 0.03)
                        or (sc_r["brier_score"] - sc_new["brier_score"] >= 0.08)
                    ):
                        kept_pairs.append(
                            {
                                "prompt": pair["prompt"],
                                "chosen": [{"role": "assistant", "reasoning_content": th, "content": content}],
                                "rejected": pair["rejected"],
                            }
                        )
                        n_recal += 1
                        reasons["accepted"] += 1
                    else:
                        reasons["filtered_brier_or_gap"] += 1

            c_sc, r_sc = [], []
            for pair in kept_pairs:
                row = meta[_extract_question(pair["prompt"])]
                c_sc.append(score_row(pair["chosen"][-1]["content"], row))
                r_sc.append(score_row(pair["rejected"][-1]["content"], row))

            def _agg(arr: list[dict[str, Any]]) -> dict[str, Any]:
                n = max(1, len(arr))
                return {
                    "n": len(arr),
                    "brier": round(sum(s["brier_score"] for s in arr) / n, 4),
                    "strict": round(sum(s["strict_grounded_pass"] for s in arr) / n, 4),
                    "mean_p": round(sum(s["probability"] for s in arr) / n, 4),
                    "mean_conf": round(sum(abs(s["probability"] - 0.5) for s in arr) / n, 4),
                    "extreme": sum(1 for s in arr if s["probability"] < 0.15 or s["probability"] > 0.85),
                    "dir_acc": round(sum(s["direction_correct"] for s in arr) / n, 4),
                }

            with raw_path.open("w", encoding="utf-8") as fh:
                for item in kept_pairs:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")

            curated_stats["splits"][sp] = {
                "raw_pairs": len(raw_pairs),
                "curated_pairs": len(kept_pairs),
                "direct_on_policy_or_sft": n_direct,
                "blind_calibrated_replacements": n_recal,
                "recal_reasons": dict(reasons),
                "chosen": _agg(c_sc),
                "rejected": _agg(r_sc),
            }
            print(f"[{sp}] CURATED: {json.dumps(curated_stats['splits'][sp], indent=2)}")

    curated_stats["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    Path("projects/rewindcast/artifacts/smpo_curated_stats.json").write_text(
        json.dumps(curated_stats, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
