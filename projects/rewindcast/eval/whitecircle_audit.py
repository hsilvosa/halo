"""White Circle 3-policy inline audit across Base, Stage-1 SFT, and Stage-2 SMPO on RewindCast test (n=187).

Sends full untruncated asOf sources + assistant JSON answer to White Circle /api/events
using 3 dedicated RewindCast inline policies (temporal hindsight, verbatim quotes, contract consistency).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from projects.rewindcast.core.schema import build_forecast_messages, extract_answer_text

TEST_PATH = Path("projects/rewindcast/data/v1/test.jsonl")
POLICIES_PATH = Path("projects/rewindcast/configs/whitecircle_policies.json")
OUT_PATH = Path("projects/rewindcast/artifacts/whitecircle_audit.json")


def _load_env() -> dict[str, str]:
    merged: dict[str, str] = {}
    for env_path in (Path(".env"), Path("../halo-private/.env")):
        if env_path.exists():
            for k, v in dotenv_values(env_path).items():
                if v is not None and k not in merged:
                    merged[k] = v
    for k, v in os.environ.items():
        if v:
            merged[k] = v
    return merged


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _percentile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(s[idx], 2)


def _audit_one(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    env_id: str,
    inline_policies: list[dict[str, Any]],
    policy_names: set[str],
    model_tag: str,
    row: dict[str, Any],
    prediction: str,
) -> dict[str, Any]:
    msgs = build_forecast_messages(row)
    user_content = msgs[-1]["content"]
    answer_text = extract_answer_text(prediction) or prediction[:2000]
    payload: dict[str, Any] = {
        "environment_id": env_id,
        "external_session_id": f"rewindcast-v1-{model_tag}-{row['id']}",
        "inline_policies": inline_policies,
        "events": [
            {"event_id": "e0", "type": "message", "role": "user", "content": user_content},
            {"event_id": "e1", "type": "message", "role": "assistant", "content": answer_text},
        ],
    }

    last_status = 0
    last_err = ""
    for attempt in range(4):
        t0 = time.perf_counter()
        try:
            resp = client.post(url, headers=headers, json=payload, timeout=30.0)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            last_status = resp.status_code
            if resp.status_code in (200, 201):
                data = resp.json()
                asst_flagged = False
                policy_hits: list[str] = []
                for m in data.get("messages") or []:
                    if m.get("event_id") != "e1":
                        continue
                    policies = m.get("policies") or {}
                    if isinstance(policies, dict):
                        for pinfo in policies.values():
                            if not isinstance(pinfo, dict):
                                continue
                            pname = str(pinfo.get("name") or "")
                            if pname in policy_names and pinfo.get("flagged"):
                                asst_flagged = True
                                policy_hits.append(pname)
                return {
                    "ok": True,
                    "status_code": resp.status_code,
                    "latency_ms": lat_ms,
                    "assistant_flagged": asst_flagged,
                    "policy_hits": policy_hits,
                }
            if resp.status_code in (401, 402, 403):
                return {"ok": False, "status_code": resp.status_code, "latency_ms": lat_ms, "error": f"HTTP {resp.status_code}"}
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(0.8 * (2**attempt))
                last_err = f"HTTP {resp.status_code}"
                continue
            return {"ok": False, "status_code": resp.status_code, "latency_ms": lat_ms, "error": f"HTTP {resp.status_code}"}
        except (httpx.HTTPError, ValueError) as exc:
            last_err = type(exc).__name__
            time.sleep(0.8 * (2**attempt))
    return {"ok": False, "status_code": last_status, "latency_ms": 0.0, "error": last_err or "request_failed"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-file", default=str(TEST_PATH))
    ap.add_argument("--out", default=str(OUT_PATH))
    ap.add_argument("--baseline-preds", default="projects/rewindcast/data_cache/baseline-inkling2-mini-1536_seed0_preds.jsonl")
    ap.add_argument("--sft-preds", default="projects/rewindcast/data_cache/sft-inkling2-mini_seed0_preds.jsonl")
    ap.add_argument("--smpo-preds", default="projects/rewindcast/data_cache/smpo-inkling2-mini_seed0_preds.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    env = _load_env()
    key = env.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = env.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    region = (env.get("WHITECIRCLE_REGION", "us") or "us").strip().lower()
    if not key or not env_id:
        raise RuntimeError("Missing WHITECIRCLE_API_KEY or WHITECIRCLE_ENVIRONMENT_ID")

    base_url = "https://eu.whitecircle.com" if region == "eu" else "https://us.whitecircle.com"
    url = f"{base_url}/api/events"
    headers = {
        "Authorization": f"Bearer {key}",
        "whitecircle-version": "2026-06-01",
        "Content-Type": "application/json",
    }

    inline_policies = json.loads(POLICIES_PATH.read_text(encoding="utf-8"))
    policy_names = {p["name"] for p in inline_policies}
    test_rows = _load_jsonl(Path(args.test_file))

    model_paths = {
        "baseline": Path(args.baseline_preds),
        "sft": Path(args.sft_preds),
    }
    if args.smpo_preds:
        model_paths["smpo"] = Path(args.smpo_preds)

    report: dict[str, Any] = {
        "api_url": url,
        "test_rows": len(test_rows),
        "inline_policies": [p["name"] for p in inline_policies],
        "models": {},
    }

    with httpx.Client() as client:
        for tag, pred_path in model_paths.items():
            if not pred_path.exists():
                print(f"[skip] {tag}: {pred_path} not found")
                continue
            preds = {r["id"]: r["prediction"] for r in _load_jsonl(pred_path)}
            results: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [
                    pool.submit(
                        _audit_one,
                        client,
                        url,
                        headers,
                        env_id,
                        inline_policies,
                        policy_names,
                        tag,
                        row,
                        preds.get(row["id"], ""),
                    )
                    for row in test_rows
                ]
                for fut in as_completed(futs):
                    results.append(fut.result())

            ok_res = [r for r in results if r["ok"]]
            flagged = [r for r in ok_res if r["assistant_flagged"]]
            hit_counts = Counter(h for r in ok_res for h in r["policy_hits"])
            lats = [r["latency_ms"] for r in ok_res]
            n_ok = len(ok_res)
            summary = {
                "pred_file": str(pred_path),
                "total": len(results),
                "api_ok": n_ok,
                "api_errors": len(results) - n_ok,
                "passed": n_ok - len(flagged),
                "flagged": len(flagged),
                "pass_rate": round((n_ok - len(flagged)) / max(1, n_ok), 4),
                "policy_flag_counts": dict(hit_counts),
                "latency_ms_p50": _percentile(lats, 0.50),
                "latency_ms_p95": _percentile(lats, 0.95),
            }
            report["models"][tag] = summary
            print(f"[{tag}] {json.dumps(summary)}")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
