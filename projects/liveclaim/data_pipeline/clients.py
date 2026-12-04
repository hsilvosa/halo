"""Cached HTTP clients for Firecrawl, Tavily, and OpenRouter.

All API keys are read from .env / environment variables and never logged or printed.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values

DEFAULT_PRIMARY_TEACHER = "google/gemini-3-flash-preview"
DEFAULT_VERIFY_TEACHER = "openai/gpt-4.1-mini"

_PAYWALL_MARKERS = (
    "subscribe to continue reading",
    "sign in to read",
    "create a free account to continue",
    "already a subscriber",
    "enable javascript and cookies to continue",
    "just a moment...",
    "checking your browser before accessing",
    "access denied",
    "403 forbidden",
)


def load_env_secrets() -> dict[str, str]:
    """Load environment variables from repo-root .env merged with os.environ."""
    repo_root = Path(__file__).resolve().parents[3]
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


def normalize_url(url: str) -> str:
    """Normalize URL for cache keys and strict train/test disjointness checks."""
    u = url.strip().split("#", 1)[0]
    if u.endswith("/") and u.count("/") > 3:
        u = u.rstrip("/")
    return u.lower()


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class FirecrawlClient:
    """Disk-cached Firecrawl /v1/scrape client."""

    def __init__(self, cache_dir: Path, api_key: str | None = None) -> None:
        env = load_env_secrets()
        self.api_key = (api_key or env.get("FIRECRAWL_API_KEY", "")).strip()
        if not self.api_key:
            raise RuntimeError("FIRECRAWL_API_KEY is missing")
        self.cache_dir = cache_dir / "firecrawl"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_calls = 0
        self.cache_hits = 0

    def scrape(self, url: str, min_chars: int = 400) -> dict[str, Any] | None:
        norm = normalize_url(url)
        cache_path = self.cache_dir / f"{_sha256_hex(norm)}.json"
        if cache_path.exists():
            self.cache_hits += 1
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if not cached.get("ok"):
                return None
            if len(cached.get("markdown", "")) < min_chars:
                return None
            return cached

        payload = {"url": url, "formats": ["markdown"], "onlyMainContent": True}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        data: dict[str, Any] | None = None
        for attempt in range(4):
            self.api_calls += 1
            try:
                resp = httpx.post(
                    "https://api.firecrawl.dev/v1/scrape",
                    headers=headers,
                    json=payload,
                    timeout=45.0,
                )
            except httpx.HTTPError:
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code == 200:
                data = resp.json()
                break
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            # Client error (400/401/403/404) - cache negative result to avoid re-billing
            cache_path.write_text(
                json.dumps({"ok": False, "url": url, "status_code": resp.status_code}),
                encoding="utf-8",
            )
            return None

        if not data:
            return None

        inner = data.get("data") or {}
        markdown = (inner.get("markdown") or "").strip()
        meta = inner.get("metadata") or {}
        lower_head = markdown[:2000].lower()
        blocked = any(marker in lower_head for marker in _PAYWALL_MARKERS)
        if len(markdown) < min_chars or blocked:
            cache_path.write_text(
                json.dumps(
                    {
                        "ok": False,
                        "url": url,
                        "reason": "blocked_or_too_short",
                        "chars": len(markdown),
                    }
                ),
                encoding="utf-8",
            )
            return None

        record = {
            "ok": True,
            "url": url,
            "normalized_url": norm,
            "title": (meta.get("title") or "").strip(),
            "published_date": meta.get("publishedTime") or meta.get("dcDate") or None,
            "markdown": markdown,
        }
        cache_path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        return record


class TavilyClient:
    """Disk-cached Tavily /search client."""

    def __init__(self, cache_dir: Path, api_key: str | None = None) -> None:
        env = load_env_secrets()
        self.api_key = (api_key or env.get("TAVILY_API_KEY", "")).strip()
        if not self.api_key:
            raise RuntimeError("TAVILY_API_KEY is missing")
        self.cache_dir = cache_dir / "tavily"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.api_calls = 0
        self.cache_hits = 0

    def search(
        self,
        query: str,
        max_results: int = 5,
        exclude_domains: list[str] | None = None,
        include_domains: list[str] | None = None,
        search_depth: str = "basic",
    ) -> list[dict[str, Any]]:
        key_obj = {
            "q": query.strip(),
            "n": max_results,
            "ex": sorted(exclude_domains or []),
            "inc": sorted(include_domains or []),
            "d": search_depth,
        }
        cache_path = self.cache_dir / f"{_sha256_hex(json.dumps(key_obj, sort_keys=True))}.json"
        if cache_path.exists():
            self.cache_hits += 1
            return json.loads(cache_path.read_text(encoding="utf-8")).get("results", [])

        payload: dict[str, Any] = {
            "api_key": self.api_key,
            "query": query.strip(),
            "max_results": max_results,
            "search_depth": search_depth,
        }
        if exclude_domains:
            payload["exclude_domains"] = exclude_domains
        if include_domains:
            payload["include_domains"] = include_domains

        for attempt in range(4):
            self.api_calls += 1
            try:
                resp = httpx.post(
                    "https://api.tavily.com/search",
                    headers={"Content-Type": "application/json"},
                    json=payload,
                    timeout=30.0,
                )
            except httpx.HTTPError:
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code == 200:
                results = resp.json().get("results") or []
                cache_path.write_text(
                    json.dumps({"query": query, "results": results}, ensure_ascii=False),
                    encoding="utf-8",
                )
                return results
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            break
        return []


class OpenRouterClient:
    """OpenRouter chat JSON client with optional disk cache, retry, and usage/cost tracking."""

    def __init__(self, api_key: str | None = None, cache_dir: Path | None = None) -> None:
        env = load_env_secrets()
        self.api_key = (api_key or env.get("OPENROUTER_API_KEY", "")).strip()
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is missing")
        self.cache_dir = (cache_dir / "openrouter") if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.calls = 0
        self.cache_hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_cost_usd = 0.0
        self.calls_by_model: dict[str, int] = {}

    def _strip_fences(self, text: str) -> str:
        s = text.strip()
        if s.startswith("```"):
            lines = s.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            s = "\n".join(lines).strip()
        return s

    def chat_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 1600,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        cache_path: Path | None = None
        if self.cache_dir is not None and temperature == 0.0:
            key_blob = json.dumps(
                {"model": model, "messages": messages, "max_tokens": max_tokens},
                sort_keys=True,
                ensure_ascii=False,
            )
            cache_path = self.cache_dir / f"{_sha256_hex(key_blob)}.json"
            if cache_path.exists():
                self.cache_hits += 1
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                return cached.get("parsed"), cached.get("usage") or {}

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        for attempt in range(4):
            self.calls += 1
            self.calls_by_model[model] = self.calls_by_model.get(model, 0) + 1
            try:
                resp = httpx.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=60.0,
                )
            except httpx.HTTPError:
                time.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code == 200:
                body = resp.json()
                usage = body.get("usage") or {}
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                cost = usage.get("cost")
                if cost is not None:
                    self.total_cost_usd += float(cost)
                content = (
                    (body.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                )
                cleaned = self._strip_fences(content)
                parsed_obj: dict[str, Any] | None = None
                try:
                    parsed = json.loads(cleaned)
                    if isinstance(parsed, dict):
                        parsed_obj = parsed
                except json.JSONDecodeError:
                    start = cleaned.find("{")
                    end = cleaned.rfind("}")
                    if start != -1 and end > start:
                        try:
                            parsed = json.loads(cleaned[start : end + 1])
                            if isinstance(parsed, dict):
                                parsed_obj = parsed
                        except json.JSONDecodeError:
                            pass
                if cache_path is not None and parsed_obj is not None:
                    cache_path.write_text(
                        json.dumps({"parsed": parsed_obj, "usage": usage}, ensure_ascii=False),
                        encoding="utf-8",
                    )
                return parsed_obj, usage
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            return None, {"status_code": resp.status_code, "error": resp.text[:300]}
        return None, {"error": "max_retries_exceeded"}

    def stats(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "calls_by_model": self.calls_by_model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reported_cost_usd": round(self.total_cost_usd, 6),
        }
