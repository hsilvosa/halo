"""Pure-stdlib HTTP clients for vLLM, Tavily, Firecrawl, and White Circle."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from projects.liveclaim.data_pipeline.sanitize_v1_and_rebuild_sft import clean_ws


def load_dotenv(env_path: Path = Path(".env")) -> dict[str, str]:
    """Load key=value pairs from .env merged with non-empty process environment vars."""
    merged: dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            merged[k.strip()] = v.strip().strip('"').strip("'")
    for k, v in os.environ.items():
        if v:
            merged[k] = v
    return merged


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout_s: float = 45.0,
) -> tuple[int, dict[str, Any], float]:
    """Send a JSON POST request and return (http_status, parsed_body, latency_ms)."""
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else {}), (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            data = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            data = {"error": raw[:300]}
        return exc.code, data, (time.perf_counter() - t0) * 1000.0
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 0, {"error": str(exc)[:300]}, (time.perf_counter() - t0) * 1000.0


def call_vllm_chat(
    vllm_base: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    seed: int = 42,
) -> tuple[str, float]:
    """Query an OpenAI-compatible vLLM chat endpoint with Gemma-4 thinking disabled."""
    url = vllm_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    status, data, lat_ms = post_json(
        url,
        payload,
        headers={"Authorization": "Bearer EMPTY"},
        timeout_s=120.0,
    )
    if status != 200:
        raise RuntimeError(f"vLLM endpoint returned HTTP {status}: {data}")
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return content, lat_ms


def tavily_search(
    query: str,
    tavily_key: str,
    max_results: int = 4,
    *,
    search_depth: str = "advanced",
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
    """Run a Tavily web search with optional domain allow/deny lists and causal end_date."""
    payload: dict[str, Any] = {
        "api_key": tavily_key,
        "query": query,
        "max_results": max_results,
        "search_depth": search_depth,
    }
    if include_domains:
        payload["include_domains"] = include_domains
    if exclude_domains:
        payload["exclude_domains"] = exclude_domains
    if end_date:
        payload["end_date"] = end_date
    status, data, _ = post_json("https://api.tavily.com/search", payload, timeout_s=25.0)
    if status != 200:
        return []
    return list(data.get("results") or [])


def firecrawl_scrape(url: str, firecrawl_key: str) -> tuple[str, str]:
    """Scrape clean main-content markdown and publishedTime via Firecrawl /v1/scrape."""
    status, data, _ = post_json(
        "https://api.firecrawl.dev/v1/scrape",
        {"url": url, "formats": ["markdown"], "onlyMainContent": True},
        headers={"Authorization": f"Bearer {firecrawl_key}"},
        timeout_s=15.0,
    )
    if status != 200:
        return "", ""
    inner = data.get("data") or {}
    md = clean_ws(inner.get("markdown") or "")
    meta = inner.get("metadata") or {}
    pub_date = str(meta.get("publishedTime") or meta.get("dc.date") or "unknown")
    return md, pub_date


def whitecircle_check(
    user_content: str,
    assistant_content: str,
    session_id: str,
    wc_key: str,
    wc_env_id: str,
    wc_region: str = "us",
) -> tuple[bool | None, list[str], float]:
    """Run an inline White Circle policy compliance check on a verification payload."""
    base_url = "https://eu.whitecircle.com" if wc_region.strip().lower() == "eu" else "https://us.whitecircle.com"
    status, data, lat_ms = post_json(
        f"{base_url}/api/events",
        {
            "environment_id": wc_env_id,
            "external_session_id": session_id,
            "events": [
                {"event_id": "e0", "type": "message", "role": "user", "content": user_content[:4000]},
                {"event_id": "e1", "type": "message", "role": "assistant", "content": assistant_content},
            ],
        },
        headers={"Authorization": f"Bearer {wc_key}", "whitecircle-version": "2026-06-01"},
        timeout_s=25.0,
    )
    if status not in (200, 201):
        return None, [], lat_ms
    flagged = False
    policy_hits: list[str] = []
    for m in data.get("messages") or []:
        if m.get("event_id") == "e1":
            flagged = bool(m.get("flagged", False))
        policies = m.get("policies") or {}
        if isinstance(policies, dict):
            for pinfo in policies.values():
                if isinstance(pinfo, dict) and pinfo.get("flagged"):
                    policy_hits.append(str(pinfo.get("name") or "policy"))
    return flagged, policy_hits, lat_ms
