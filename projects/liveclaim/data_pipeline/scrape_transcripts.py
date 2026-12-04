"""Discover and scrape real public spoken transcripts via Tavily + Firecrawl."""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from projects.liveclaim.data_pipeline.clients import (
    FirecrawlClient,
    TavilyClient,
    normalize_url,
)
from projects.liveclaim.data_pipeline.sources_catalog import (
    BLOCKED_DOMAINS,
    EVENT_SEEDS,
    EventSeed,
    pilot_subset,
)

# Patterns for real transcript turns in Markdown
_BOLD_SPEAKER_INLINE_RE = re.compile(
    r"^\*\*([A-Za-z0-9 .'\-()]{2,55}?)(?:\s*[\[(](\d{1,2}:\d{2}(?::\d{2})?)[\])])?\s*:\*\*\s*(.*)$"
)
_BOLD_SPEAKER_AFTER_RE = re.compile(
    r"^\*\*([A-Za-z0-9 .'\-()]{2,55}?)\*\*(?:\s*[*_\[(]*(\d{1,2}:\d{2}(?::\d{2})?)[*_\])]*)*\s*:?\s*(.*)$"
)
_HEADING_SPEAKER_RE = re.compile(
    r"^#{2,4}\s+([A-Za-z0-9 .'\-]{2,55}?)(?:\s*[\[(](\d{1,2}:\d{2}(?::\d{2})?)[\])])?\s*$"
)
_ALLCAPS_SPEAKER_RE = re.compile(
    r"^((?:CHAIR|GOVERNOR|PRESIDENT|DR\.|MR\.|MS\.|MRS\.|SEN\.|REP\.|MODERATOR|HOST|ANALYST|OPERATOR|"
    r"[A-Z][A-Z .'\-]{2,40}))[\.:]\s+(.+)$"
)
_TS_SPEAKER_RE = re.compile(
    r"^[\[(](\d{1,2}:\d{2}(?::\d{2})?)[\])]\s*([A-Za-z][A-Za-z0-9 .'\-]{1,45}?):\s+(.+)$"
)
_PLAIN_SPEAKER_RE = re.compile(
    r"^([A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,3}):\s+(.+)$"
)
_QA_RE = re.compile(r"^(Q|A|Question|Answer)\s*:\s+(.+)$", re.IGNORECASE)

_NAV_NOISE_PREFIXES = (
    "share",
    "subscribe",
    "skip to",
    "table of contents",
    "related articles",
    "read more",
    "image source",
    "copyright",
    "motley fool",
    "disclosure",
)

_OFFICIAL_PDF_DOMAINS = (
    "federalreserve.gov",
    "ecb.europa.eu",
    "imf.org",
    "bankofengland.co.uk",
    "bankofcanada.ca",
    "rba.gov.au",
    "who.int",
    "iaea.org",
    "unfccc.int",
    "senate.gov",
    "nasa.gov",
    "cdc.gov",
    "nih.gov",
    "energy.gov",
    "eia.gov",
    "state.gov",
)

_INDEX_URL_SUBSTRINGS = (
    "/sitemap",
    "/2024-speeches",
    "/2025-speeches",
    "/blog/transcripts/",
    "/tag/",
    "/category/",
)


def _clean_markdown_line(line: str) -> str:
    line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
    return line.strip()


def _synthetic_ts(idx: int) -> str:
    secs = idx * 25
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs:
        return f"{hrs:02d}:{mins:02d}:{rem:02d}"
    return f"{mins:02d}:{rem:02d}"


def _is_valid_speaker_name(name: str) -> bool:
    low = name.lower().strip()
    if not name or len(name) > 55:
        return False
    if any(bad in low for bad in ("http", "www.", "transcript", "keynote", "copyright", "image")):
        return False
    return True


def parse_transcript_turns(markdown: str) -> list[dict[str, str]]:
    """Parse real Firecrawl transcript Markdown into structured speaker turns."""
    turns: list[dict[str, str]] = []
    cur_speaker: str | None = None
    cur_ts: str | None = None
    cur_parts: list[str] = []

    def _flush() -> None:
        nonlocal cur_speaker, cur_ts, cur_parts
        if cur_speaker and cur_parts:
            text = " ".join(p for p in cur_parts if p).strip()
            text = re.sub(r"\s+", " ", text)
            low = text.lower()
            if (
                len(text) >= 25
                and not any(low.startswith(p) for p in _NAV_NOISE_PREFIXES)
                and "cookie" not in low[:120]
            ):
                turns.append(
                    {
                        "timestamp": cur_ts or _synthetic_ts(len(turns)),
                        "speaker": cur_speaker.strip(),
                        "text": text,
                    }
                )
        cur_speaker = None
        cur_ts = None
        cur_parts = []

    for raw_line in markdown.splitlines():
        line = _clean_markdown_line(raw_line)
        if not line:
            continue
        if line.startswith(("![", "---", "***", "|")):
            continue

        matched = False
        for pattern, kind in (
            (_TS_SPEAKER_RE, "ts_spk"),
            (_BOLD_SPEAKER_INLINE_RE, "bold_inline"),
            (_BOLD_SPEAKER_AFTER_RE, "bold_after"),
            (_HEADING_SPEAKER_RE, "heading"),
            (_ALLCAPS_SPEAKER_RE, "allcaps"),
            (_QA_RE, "qa"),
            (_PLAIN_SPEAKER_RE, "plain"),
        ):
            m = pattern.match(line)
            if not m:
                continue
            if kind == "ts_spk":
                ts, spk, body = m.group(1), m.group(2), m.group(3)
            elif kind == "bold_inline":
                spk, ts, body = m.group(1), m.group(2), m.group(3)
            elif kind == "bold_after":
                spk, ts, body = m.group(1), m.group(2), m.group(3)
            elif kind == "heading":
                spk, ts, body = m.group(1), m.group(2), ""
            elif kind in ("allcaps", "qa", "plain"):
                spk, ts, body = m.group(1), None, m.group(2)
            else:
                continue

            if not _is_valid_speaker_name(spk):
                continue
            _flush()
            cur_speaker = spk.title() if spk.isupper() and len(spk) > 3 else spk
            cur_ts = ts
            if body:
                cur_parts.append(body)
            matched = True
            break

        if not matched and cur_speaker is not None:
            if line.startswith("#"):
                _flush()
            else:
                cur_parts.append(line)

    _flush()
    return [t for t in turns if len(t["text"]) >= 30]


def _url_allowed(url: str) -> bool:
    low = url.lower()
    if any(idx in low for idx in _INDEX_URL_SUBSTRINGS):
        return False
    if low.endswith(".pdf"):
        dom = urlparse(low).netloc.lstrip("www.")
        return any(dom == d or dom.endswith(f".{d}") for d in _OFFICIAL_PDF_DOMAINS)
    return True


def _relevance_score(seed: EventSeed, url: str, title: str) -> int:
    blob = f"{url} {title}".lower()
    tokens = [
        t
        for t in re.findall(r"[a-z0-9]+", seed.event_title.lower())
        if len(t) >= 4 and t not in ("with", "from", "call", "transcript", "interview", "podcast", "press", "briefing")
    ]
    score = sum(2 if t in url.lower() else (1 if t in blob else 0) for t in tokens)
    if "transcript" in blob:
        score += 2
    if url.lower().endswith(".pdf"):
        score -= 1  # prefer HTML when equally relevant
    return score


def _pick_best_candidate_urls(seed: EventSeed, tavily: TavilyClient) -> list[str]:
    scored: list[tuple[int, str]] = []
    seen: set[str] = set()
    if seed.direct_url:
        scored.append((100, seed.direct_url))
        seen.add(normalize_url(seed.direct_url))

    results = tavily.search(
        seed.discovery_query,
        max_results=6,
        exclude_domains=BLOCKED_DOMAINS,
        search_depth="basic",
    )
    for res in results:
        u = (res.get("url") or "").strip()
        if not u or not _url_allowed(u):
            continue
        nu = normalize_url(u)
        if nu in seen:
            continue
        seen.add(nu)
        scored.append((_relevance_score(seed, u, res.get("title") or ""), u))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [u for _, u in scored]


def _scrape_one_seed(
    seed: EventSeed,
    cache_dir: Path,
    tavily: TavilyClient,
    firecrawl: FirecrawlClient,
    min_turns: int,
    overwrite: bool,
) -> tuple[bool, dict[str, Any]]:
    out_dir = cache_dir / "transcripts" / seed.split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{seed.event_id}.json"

    if out_path.exists() and not overwrite:
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        if len(existing.get("turns", [])) >= min_turns:
            return True, {
                "event_id": seed.event_id,
                "split": seed.split,
                "turns": len(existing["turns"]),
                "url": existing["source_url"],
                "cached": True,
            }

    candidates = _pick_best_candidate_urls(seed, tavily)
    best_doc: dict[str, Any] | None = None
    best_turns: list[dict[str, str]] = []

    for url in candidates[:4]:
        scraped = firecrawl.scrape(url, min_chars=1200)
        if not scraped:
            continue
        turns = parse_transcript_turns(scraped["markdown"])
        if len(turns) > len(best_turns):
            best_turns = turns
            best_doc = scraped
        if len(best_turns) >= max(min_turns, 18):
            break

    if best_doc and len(best_turns) >= min_turns:
        record = {
            "event_id": seed.event_id,
            "split": seed.split,
            "vertical": seed.vertical,
            "event_title": seed.event_title,
            "event_date": seed.event_date,
            "source_url": best_doc["url"],
            "normalized_url": normalize_url(best_doc["url"]),
            "page_title": best_doc.get("title") or seed.event_title,
            "turns": best_turns,
        }
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return True, {
            "event_id": seed.event_id,
            "split": seed.split,
            "turns": len(best_turns),
            "url": best_doc["url"],
            "cached": False,
        }

    return False, {
        "event_id": seed.event_id,
        "split": seed.split,
        "candidates_tried": candidates[:4],
        "best_turn_count": len(best_turns),
    }


def scrape_seeds(
    seeds: list[EventSeed],
    cache_dir: Path,
    min_turns: int = 6,
    overwrite: bool = False,
    max_workers: int = 5,
) -> dict[str, Any]:
    tavily = TavilyClient(cache_dir)
    firecrawl = FirecrawlClient(cache_dir)

    summary: dict[str, Any] = {
        "requested": len(seeds),
        "succeeded": 0,
        "failed": [],
        "events": [],
    }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(_scrape_one_seed, s, cache_dir, tavily, firecrawl, min_turns, overwrite)
            for s in seeds
        ]
        for fut in as_completed(futs):
            ok, info = fut.result()
            if ok:
                summary["succeeded"] += 1
                summary["events"].append(info)
            else:
                summary["failed"].append(info)

    summary["events"].sort(key=lambda x: (x["split"], x["event_id"]))
    summary["failed"].sort(key=lambda x: (x["split"], x["event_id"]))
    summary["api_usage"] = {
        "tavily_api_calls": tavily.api_calls,
        "tavily_cache_hits": tavily.cache_hits,
        "firecrawl_api_calls": firecrawl.api_calls,
        "firecrawl_cache_hits": firecrawl.cache_hits,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape real spoken transcripts via Tavily + Firecrawl.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true", help="Scrape the 8-event pilot subset")
    group.add_argument("--full", action="store_true", help="Scrape all cataloged event seeds")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data_cache",
    )
    parser.add_argument("--min-turns", type=int, default=6)
    parser.add_argument("--max-workers", type=int, default=5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    seeds = pilot_subset() if args.pilot else EVENT_SEEDS
    report = scrape_seeds(
        seeds,
        args.cache_dir,
        min_turns=args.min_turns,
        overwrite=args.overwrite,
        max_workers=args.max_workers,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
