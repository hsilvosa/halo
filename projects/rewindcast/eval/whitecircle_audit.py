"""White Circle 3-policy inline audit across RewindCast Baseline, SFT, and SMPO predictions."""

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

from projects.rewindcast.core.schema import build_forecast_messages, extract_answer_text

TEST_PATH = Path("projects/rewindcast/data/v1/test.jsonl")
POLICIES_PATH = Path("projects/rewindcast/configs/whitecircle_policies.json")
OUT_PATH = Path("projects/rewindcast/artifacts/whitecircle_policy_audit.json")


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


def _audit_one(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    env_id: str,
    inline_policies: list[dict[str, Any]],
    policy_names: set[str],
    tag: str,
    row: dict[str, Any],
    prediction: str,
) -> dict[str, Any]:
    msgs = build_forecast_messages(row)
    user_content = msgs[-1]["content"]
    asst_content = extract_answer_text(prediction) or prediction
    payload = {
        "environment_id": env_id,
        "external_session_id": f"rewindcast-{tag}-{row['id']}",
        "inline_policies": inline_policies,
        "events": [
            {"event_id": "e0", "type": "message", "role": "user", "content": user_content},
            {"event_id": "e1", "type": "message", "role": "assistant", "content": asst_content},
        ],
    }
    for attempt in range(4):
        t0 = time.perf_counter()
        try:
            resp = client.post(url, headers=headers, json=payload, timeout=30.0)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code in (200, 201):
                data = resp.json()
                flagged = False
                hits: list[str] = []
                for m in data.get("messages") or []:
                    if m.get("event_id") != "e1":
                        continue
                    for pinfo in (m.get("policies") or {}).values():
                        if isinstance(pinfo, dict):
                            pname = str(pinfo.get("name") or "")
                            if pname in policy_names and pinfo.get("flagged"):
                                flagged = True
                                hits.append(pname)
                return {"ok": True, "latency_ms": lat_ms, "flagged": flagged, "hits": hits}
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(0.8 * (2**attempt))
                continue
            return {"ok": False, "status": resp.status_code}
        except Exception:
            time.sleep(0.8 * (2**attempt))
    return {"ok": False, "status": 0}


def main() -> None:
    env = _load_env()
    key = env.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = env.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    region = env.get("WHITECIRCLE_REGION", "us").strip().lower()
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
    policy_names = {str(p["name"]) for p in inline_policies}
    test_rows = [json.loads(l) for l in TEST_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    candidates = {
        "baseline": Path("projects/rewindcast/data_cache/baseline-inkling2-mini_seed0_preds.jsonl"),
        "sft": Path("projects/rewindcast/data_cache/sft-inkling2-mini_seed0_preds.jsonl"),
        "smpo": Path("projects/rewindcast/data_cache/smpo-inkling2-mini_seed0_preds.jsonl"),
    }

    report: dict[str, Any] = {
        "region": region,
        "policies": [str(p["name"]) for p in inline_policies],
        "items_per_model": len(test_rows),
        "models": {},
    }
    with httpx.Client() as client:
        for tag, pred_path in candidates.items():
            if not pred_path.exists():
                continue
            preds = {str(p["id"]): str(p.get("prediction", "")) for p in (json.loads(l) for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip())}
            results: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [
                    pool.submit(_audit_one, client, url, headers, env_id, inline_policies, policy_names, tag, r, preds.get(r["id"], ""))
                    for r in test_rows
                ]
                for fut in as_completed(futs):
                    results.append(fut.result())

            ok_res = [r for r in results if r.get("ok")]
            lats = sorted(float(r["latency_ms"]) for r in ok_res)
            ctr: Counter[str] = Counter()
            for r in ok_res:
                for h in r.get("hits", []):
                    ctr[h] += 1
            n_ok = len(ok_res)
            n_flag = sum(1 for r in ok_res if r.get("flagged"))
            report["models"][tag] = {
                "total_audited": len(results),
                "http_2xx": n_ok,
                "flagged": n_flag,
                "clean_rate": round((n_ok - n_flag) / n_ok, 6) if n_ok else 0.0,
                "per_policy_flags": dict(ctr.most_common()),
                "latency_p50_ms": round(lats[len(lats) // 2], 2) if lats else 0.0,
            }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
