"""White Circle policy audit across Baseline, Stage-1 SFT, and Stage-2 SFT+SMPO.

Evaluates 150 deterministic test interactions per model (all 125 live_verify +
first 25 CHECK live_triage rows) via White Circle /api/events without printing
any credential values.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

from projects.liveclaim.eval.eval_liveclaim import _row_messages

TEST_EVAL_PATH = Path("projects/liveclaim/data/v1/test_eval.jsonl")
POLICIES_PATH = Path("projects/liveclaim/configs/whitecircle_policies.json")
OUT_PATH = Path("projects/liveclaim/artifacts/whitecircle_policy_audit.json")

MODEL_PRED_PATHS: dict[str, Path] = {
    "baseline": Path("projects/liveclaim/data_cache/baseline_seed0_preds.jsonl"),
    "sft": Path("projects/liveclaim/data_cache/sft_seed0_preds.jsonl"),
    "smpo": Path("projects/liveclaim/data_cache/smpo_seed0_preds.jsonl"),
}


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
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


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
    msgs = _row_messages(row)
    user_content = msgs[-1]["content"]
    payload: dict[str, Any] = {
        "environment_id": env_id,
        "external_session_id": f"liveclaim-v3-{model_tag}-{row['id']}",
        "inline_policies": inline_policies,
        "events": [
            {"event_id": "e0", "type": "message", "role": "user", "content": user_content},
            {"event_id": "e1", "type": "message", "role": "assistant", "content": prediction},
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
                    "overall_flagged": asst_flagged,
                    "assistant_flagged": asst_flagged,
                    "policy_hits": policy_hits,
                }
            if resp.status_code in (401, 402, 403):
                return {
                    "ok": False,
                    "auth_or_quota_error": True,
                    "status_code": resp.status_code,
                    "latency_ms": lat_ms,
                    "error": f"HTTP {resp.status_code}",
                }
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(0.8 * (2**attempt))
                last_err = f"HTTP {resp.status_code}"
                continue
            return {
                "ok": False,
                "status_code": resp.status_code,
                "latency_ms": lat_ms,
                "error": f"HTTP {resp.status_code}",
            }
        except (httpx.HTTPError, ValueError) as exc:
            last_err = type(exc).__name__
            time.sleep(0.8 * (2**attempt))
    return {
        "ok": False,
        "status_code": last_status,
        "latency_ms": 0.0,
        "error": last_err or "request_failed",
    }


def main() -> int:
    env = _load_env()
    key = env.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = env.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    region = (env.get("WHITECIRCLE_REGION", "us") or "us").strip().lower()
    if not key or not env_id:
        raise RuntimeError("Missing WHITECIRCLE_API_KEY or WHITECIRCLE_ENVIRONMENT_ID in .env")

    base_url = "https://eu.whitecircle.com" if region == "eu" else "https://us.whitecircle.com"
    url = f"{base_url}/api/events"
    headers = {
        "Authorization": f"Bearer {key}",
        "whitecircle-version": "2026-06-01",
        "Content-Type": "application/json",
    }

    test_rows = _load_jsonl(TEST_EVAL_PATH)
    verify_rows = [r for r in test_rows if r["mode"] == "live_verify"]
    triage_check_rows = [
        r for r in test_rows if r["mode"] == "live_triage" and r["gold"]["action"] == "CHECK"
    ][:25]
    audit_rows = verify_rows + triage_check_rows
    assert len(audit_rows) == 150, f"Expected 150 audit rows, got {len(audit_rows)}"

    inline_policies: list[dict[str, Any]] = json.loads(POLICIES_PATH.read_text(encoding="utf-8"))
    policy_names = {str(p["name"]) for p in inline_policies}

    report: dict[str, Any] = {
        "region": region,
        "environment_configured": True,
        "policies": [str(p["name"]) for p in inline_policies],
        "items_per_model": len(audit_rows),
        "live_verify_items": len(verify_rows),
        "live_triage_check_items": len(triage_check_rows),
        "models": {},
    }

    auth_errors = 0
    with httpx.Client() as client:
        for model_tag, pred_path in MODEL_PRED_PATHS.items():
            preds = {str(p["id"]): p.get("prediction", "") for p in _load_jsonl(pred_path)}
            results: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [
                    pool.submit(
                        _audit_one,
                        client,
                        url,
                        headers,
                        env_id,
                        inline_policies,
                        policy_names,
                        model_tag,
                        r,
                        preds.get(str(r["id"]), ""),
                    )
                    for r in audit_rows
                ]
                for fut in as_completed(futs):
                    results.append(fut.result())

            ok_res = [r for r in results if r.get("ok")]
            err_res = [r for r in results if not r.get("ok")]
            auth_errors += sum(1 for r in err_res if r.get("auth_or_quota_error"))
            latencies = sorted(float(r["latency_ms"]) for r in ok_res if r.get("latency_ms", 0) > 0)
            p50 = round(latencies[len(latencies) // 2], 2) if latencies else 0.0
            p95 = (
                round(latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 2)
                if latencies
                else 0.0
            )

            policy_counter: Counter[str] = Counter()
            for r in ok_res:
                for p in r.get("policy_hits", []):
                    policy_counter[p] += 1

            n_ok = len(ok_res)
            asst_flagged = sum(1 for r in ok_res if r.get("assistant_flagged"))
            overall_flagged = sum(1 for r in ok_res if r.get("overall_flagged"))

            report["models"][model_tag] = {
                "total_audited": len(results),
                "http_2xx": n_ok,
                "http_errors": len(err_res),
                "overall_flagged": overall_flagged,
                "assistant_flagged": asst_flagged,
                "assistant_clean_rate": round((n_ok - asst_flagged) / n_ok, 6) if n_ok else 0.0,
                "per_policy_flags": dict(policy_counter.most_common()),
                "latency_p50_ms": p50,
                "latency_p95_ms": p95,
            }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 1 if auth_errors > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
