"""Minimal read/connectivity smoke test for Firecrawl, Tavily, OpenRouter, and White Circle.

Loads .env from the repository root without printing any secret values.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
from dotenv import dotenv_values


def _load_env() -> dict[str, str]:
    repo_root = Path(__file__).resolve().parents[2]
    env_path = repo_root / ".env"
    merged: dict[str, str] = {}
    if env_path.exists():
        for k, v in dotenv_values(env_path).items():
            if v is not None:
                merged[k] = v
    for k, v in os.environ.items():
        if v:
            merged[k] = v
    return merged


def check_firecrawl(env: dict[str, str]) -> dict:
    key = env.get("FIRECRAWL_API_KEY", "").strip()
    if not key:
        return {"ok": False, "error": "FIRECRAWL_API_KEY missing"}
    resp = httpx.post(
        "https://api.firecrawl.dev/v1/scrape",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"url": "https://example.com", "formats": ["markdown"]},
        timeout=30.0,
    )
    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
    md = (data.get("data") or {}).get("markdown", "")
    return {
        "ok": resp.status_code == 200 and bool(md),
        "status_code": resp.status_code,
        "markdown_chars": len(md),
    }


def check_tavily(env: dict[str, str]) -> dict:
    key = env.get("TAVILY_API_KEY", "").strip()
    if not key:
        return {"ok": False, "error": "TAVILY_API_KEY missing"}
    resp = httpx.post(
        "https://api.tavily.com/search",
        headers={"Content-Type": "application/json"},
        json={
            "api_key": key,
            "query": "Federal Reserve interest rate 2025",
            "max_results": 2,
            "search_depth": "basic",
        },
        timeout=30.0,
    )
    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
    results = data.get("results") or []
    return {
        "ok": resp.status_code == 200 and len(results) > 0,
        "status_code": resp.status_code,
        "result_count": len(results),
    }


def check_openrouter(env: dict[str, str]) -> dict:
    key = env.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        return {"ok": False, "error": "OPENROUTER_API_KEY missing"}
    resp = httpx.get(
        "https://openrouter.ai/api/v1/key",
        headers={"Authorization": f"Bearer {key}"},
        timeout=20.0,
    )
    data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
    info = data.get("data") or {}
    remaining = info.get("limit_remaining")
    return {
        "ok": resp.status_code == 200 and (remaining is None or float(remaining) > 0),
        "status_code": resp.status_code,
        "limit_remaining_usd": round(float(remaining), 4) if remaining is not None else None,
    }


def check_whitecircle(env: dict[str, str]) -> dict:
    key = env.get("WHITECIRCLE_API_KEY", "").strip()
    env_id = env.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    region = (env.get("WHITECIRCLE_REGION", "us") or "us").strip().lower()
    if not key:
        return {"ok": False, "error": "WHITECIRCLE_API_KEY missing"}
    base_url = "https://eu.whitecircle.com" if region == "eu" else "https://us.whitecircle.com"
    headers = {
        "Authorization": f"Bearer {key}",
        "whitecircle-version": "2026-06-01",
        "Content-Type": "application/json",
    }
    if env_id:
        resp = httpx.post(
            f"{base_url}/api/events",
            headers=headers,
            json={
                "environment_id": env_id,
                "external_session_id": "liveclaim-smoke-001",
                "events": [
                    {"event_id": "e0", "type": "message", "role": "user", "content": "State one public fact."},
                    {"event_id": "e1", "type": "message", "role": "assistant", "content": "Water boils at 100 C at sea level."},
                ],
            },
            timeout=20.0,
        )
        return {
            "ok": resp.status_code in (200, 201),
            "status_code": resp.status_code,
            "region": region,
            "has_environment_id": True,
        }
    resp = httpx.get(f"{base_url}/api/policies", headers=headers, timeout=20.0)
    return {
        "ok": resp.status_code == 200,
        "status_code": resp.status_code,
        "region": region,
        "has_environment_id": False,
    }


def main() -> int:
    env = _load_env()
    report = {
        "firecrawl": check_firecrawl(env),
        "tavily": check_tavily(env),
        "openrouter": check_openrouter(env),
        "whitecircle": check_whitecircle(env),
    }
    print(json.dumps(report, indent=2))
    all_ok = all(item.get("ok") for item in report.values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
