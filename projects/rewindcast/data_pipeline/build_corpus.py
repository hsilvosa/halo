"""Build the RewindCast causal point-in-time forecasting corpus using Polymarket + Linkup Rewind."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from dotenv import dotenv_values

OUT_DIR = Path("projects/rewindcast/data/v1")
CACHE_DIR = Path("projects/rewindcast/data_cache/rewind")

# Filter out noisy sports betting lines, 5-min crypto candles, weather/tweet-count spam
JUNK_PATTERNS = re.compile(
    r"("
    r"\bvs\.?\b|o/u\s+\d|spread:|moneyline|set\s+winner|game\s+\d|map\s+\d|"
    r"up or down|5:00am|5:30am|15m|1h\s+candle|minute|hourly|"
    r"tweets?|posts?\s+on\s+x|truth\s+social\s+posts|say\s+\"|"
    r"highest\s+temperature|lowest\s+temperature|rainfall|snowfall|"
    r"\bnba\b|\bnfl\b|\bmlb\b|\bnhl\b|\bncaa\b|\bmls\b|\bwnba\b|\bufc\b|\batp\b|\bwta\b|"
    r"\bf1\b|grand\s+prix|premier\s+league|champions\s+league|la\s+liga|serie\s+a|bundesliga|"
    r"ligue\s+1|europa\s+league|world\s+cup\s+qualifier|super\s+bowl\s+mvp|stanley\s+cup|"
    r"cs2|dota|valorant|league\s+of\s+legends|\bm15\b|\bw15\b|\bm25\b|\bw35\b|"
    r"win\s+on\s+202\d-\d\d-\d\d|beat\s+.+\s+on\s+202\d|score\s+a\s+goal|touchdown|rebounds|assists|strikeouts|"
    r"close\s+above\s+\$|fdv\s+above|market\s+cap\s+above|airdrop\s+by|token\s+launch"
    r")",
    re.IGNORECASE,
)

DOMAIN_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("macro_fed", re.compile(r"\b(fed|fomc|interest\s+rate|cpi|inflation|recession|gdp|unemployment|payroll|treasury|ecb|boe|boj|tariff)\b", re.I)),
    ("tech_ai", re.compile(r"\b(openai|anthropic|google|gemini|gpt|claude|meta|nvidia|apple|microsoft|tesla|spacex|starship|ai\s+model|llm|xai|grok|deepseek|tiktok|semiconductor)\b", re.I)),
    ("finance_markets", re.compile(r"\b(earnings|ipo|s&p|nasdaq|bitcoin|btc|ethereum|eth|gold|oil|stock|acquisition|merger|bankruptcy|sec|etf|microstrategy|berkshire)\b", re.I)),
    ("geopolitics", re.compile(r"\b(ukraine|russia|china|taiwan|israel|iran|gaza|nato|ceasefire|treaty|sanction|un\s+|middle\s+east|venezuela|north\s+korea)\b", re.I)),
    ("policy_elections", re.compile(r"\b(election|president|senate|house|congress|prime\s+minister|parliament|governor|mayor|nominee|nominate|cabinet|supreme\s+court|bill|shutdown|impeach|trump|biden)\b", re.I)),
    ("science_culture", re.compile(r"\b(oscar|academy\s+award|grammy|nobel|fda|vaccine|who|climate|nasa|moon|mars|movie|box\s+office|google.*searched|time\s+person)\b", re.I)),
]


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


def _classify_domain(text: str) -> str:
    for name, pat in DOMAIN_RULES:
        if pat.search(text):
            return name
    return "general"


def _root_domain(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower().split(":")[0]
        parts = host.split(".")
        return ".".join(parts[-2:]) if len(parts) >= 2 else host
    except Exception:
        return ""


def _parse_iso_ts(raw: str | None) -> float | None:
    if not raw:
        return None
    s = str(raw).strip().replace("Z", "+00:00")
    # Handle space separator like "2026-09-16 18:10:00+00"
    s = s.replace(" ", "T")
    if re.search(r"[+-]\d\d$", s):
        s += ":00"
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        try:
            return datetime.strptime(s[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            return None


def _ts_to_ymd(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


def _clean_text(text: str, max_len: int = 1200) -> str:
    t = re.sub(r"\s+", " ", text or "").strip()
    return t[:max_len].rstrip()


def _sanitize_criteria(desc: str) -> str:
    t = re.sub(r"\s+", " ", desc or "").strip()
    return t[:550].rstrip()


def fetch_candidate_markets(target_raw: int = 2500) -> list[dict[str, Any]]:
    """Fetch high-volume resolved binary markets across 2024–2026 from Polymarket Gamma API."""
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_events: set[str] = set()

    # Query several chronological windows so we have rich coverage from 2024 through Dec 2026
    windows = [
        ("2024-01-01T00:00:00Z", "2024-10-01T00:00:00Z", 1200),
        ("2024-10-01T00:00:00Z", "2025-04-01T00:00:00Z", 1500),
        ("2025-04-01T00:00:00Z", "2025-10-01T00:00:00Z", 1500),
        ("2025-10-01T00:00:00Z", "2026-04-01T00:00:00Z", 1500),
        ("2026-04-01T00:00:00Z", "2026-09-01T00:00:00Z", 1500),
        ("2026-09-01T00:00:00Z", "2026-12-09T00:00:00Z", 1500),
    ]

    with httpx.Client(timeout=25.0, follow_redirects=True) as client:
        for start_iso, end_iso, limit_win in windows:
            offset = 0
            fetched_win = 0
            while fetched_win < limit_win and len(candidates) < target_raw:
                params = {
                    "closed": "true",
                    "limit": 100,
                    "offset": offset,
                    "order": "volumeNum",
                    "ascending": "false",
                    "volume_num_min": 15000,
                    "end_date_min": start_iso,
                    "end_date_max": end_iso,
                }
                try:
                    resp = client.get("https://gamma-api.polymarket.com/markets", params=params)
                    if resp.status_code != 200:
                        break
                    batch = resp.json()
                except Exception:
                    break
                if not batch:
                    break
                offset += len(batch)
                fetched_win += len(batch)

                for m in batch:
                    mid = str(m.get("id") or "")
                    if not mid or mid in seen_ids:
                        continue
                    q = str(m.get("question") or "").strip()
                    if len(q) < 20 or JUNK_PATTERNS.search(q):
                        continue

                    # Parse binary outcomes & unambiguous resolution
                    outcomes = m.get("outcomes")
                    if isinstance(outcomes, str):
                        try:
                            outcomes = json.loads(outcomes)
                        except Exception:
                            outcomes = []
                    prices = m.get("outcomePrices")
                    if isinstance(prices, str):
                        try:
                            prices = json.loads(prices)
                        except Exception:
                            prices = []
                    if outcomes != ["Yes", "No"] or len(prices) != 2:
                        continue
                    try:
                        p0, p1 = float(prices[0]), float(prices[1])
                    except ValueError:
                        continue
                    if p0 >= 0.99 and p1 <= 0.01:
                        outcome = 1
                    elif p0 <= 0.01 and p1 >= 0.99:
                        outcome = 0
                    else:
                        continue

                    tids = m.get("clobTokenIds")
                    if isinstance(tids, str):
                        try:
                            tids = json.loads(tids)
                        except Exception:
                            tids = []
                    if not tids or not isinstance(tids, list):
                        continue

                    closed_ts = _parse_iso_ts(m.get("closedTime") or m.get("endDate"))
                    created_ts = _parse_iso_ts(m.get("createdAt"))
                    if not closed_ts or not created_ts:
                        continue
                    if closed_ts - created_ts < 10 * 86400:
                        continue
                    # Enforce max 1 market per Polymarket event (no correlated multi-bucket leakage)
                    events = m.get("events") or []
                    ev_id = str(events[0].get("id")) if events and isinstance(events[0], dict) and events[0].get("id") else str(m.get("groupItemTitle") or m.get("slug") or mid)
                    if ev_id in seen_events:
                        continue

                    seen_ids.add(mid)
                    seen_events.add(ev_id)
                    candidates.append(
                        {
                            "market_id": mid,
                            "event_id": ev_id,
                            "slug": str(m.get("slug") or ""),
                            "question": q,
                            "resolution_criteria": _sanitize_criteria(str(m.get("description") or "")),
                            "domain": _classify_domain(q + " " + str(m.get("description") or "")),
                            "outcome": outcome,
                            "yes_token_id": str(tids[0]),
                            "volume_usd": round(float(m.get("volumeNum") or 0.0), 2),
                            "created_ts": created_ts,
                            "closed_ts": closed_ts,
                            "closed_date": _ts_to_ymd(closed_ts),
                            "expected_close_date": _ts_to_ymd(_parse_iso_ts(m.get("endDate")) or closed_ts),
                        }
                    )
            print(f"Window {start_iso[:10]}..{end_iso[:10]} -> cumulative clean candidates: {len(candidates)}", flush=True)
    return candidates


def select_uncertain_as_of(client: httpx.Client, cand: dict[str, Any]) -> dict[str, Any] | None:
    """Query CLOB daily price history and pick an as_of_date 7-45 days pre-close with p in [0.15, 0.85]."""
    tid = cand["yes_token_id"]
    try:
        r = client.get(
            "https://clob.polymarket.com/prices-history",
            params={"market": tid, "interval": "all", "fidelity": 1440},
            timeout=15.0,
        )
        if r.status_code != 200:
            return None
        hist = r.json().get("history") or []
    except Exception:
        return None
    if len(hist) < 5:
        return None

    closed_ts = cand["closed_ts"]
    best: tuple[float, float, float] | None = None  # (score_dist, ts, p)
    for pt in hist:
        ts = float(pt.get("t", 0))
        p = float(pt.get("p", -1))
        days_before = (closed_ts - ts) / 86400.0
        if 7.0 <= days_before <= 45.0 and 0.15 <= p <= 0.85:
            # Prefer ~14 days before close and genuine uncertainty
            dist = abs(days_before - 14.0) + 15.0 * abs(p - 0.5)
            if best is None or dist < best[0]:
                best = (dist, ts, p)

    if best is None:
        # Relax slightly to 4-60 days and 0.12..0.88
        for pt in hist:
            ts = float(pt.get("t", 0))
            p = float(pt.get("p", -1))
            days_before = (closed_ts - ts) / 86400.0
            if 4.0 <= days_before <= 60.0 and 0.12 <= p <= 0.88:
                dist = abs(days_before - 14.0) + 15.0 * abs(p - 0.5)
                if best is None or dist < best[0]:
                    best = (dist, ts, p)

    if best is None:
        return None

    _, as_of_ts, p_mkt = best
    as_of_date = _ts_to_ymd(as_of_ts)
    if as_of_date >= cand["closed_date"]:
        return None
    out = dict(cand)
    out["as_of_ts"] = as_of_ts
    out["as_of_date"] = as_of_date
    out["days_before_close"] = round((closed_ts - as_of_ts) / 86400.0, 1)
    out["p_market_as_of"] = round(p_mkt, 4)
    return out


def fetch_rewind_sources(
    client: httpx.Client,
    api_key: str,
    item: dict[str, Any],
    max_sources: int = 5,
) -> list[dict[str, Any]]:
    """Fetch point-in-time frozen web sources as of item['as_of_date'] via Linkup Rewind."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(f"{item['market_id']}|{item['as_of_date']}".encode()).hexdigest()[:16]
    cache_path = CACHE_DIR / f"{cache_key}.json"

    raw_results: list[dict[str, Any]] = []
    if cache_path.exists():
        raw_results = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        q_clean = re.sub(r"[?\"']", "", item["question"]).strip()
        for attempt in range(3):
            try:
                resp = client.post(
                    "https://api.linkup.so/v1/rewind/search",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "q": q_clean,
                        "asOf": item["as_of_date"],
                        "depth": "standard",
                        "outputType": "searchResults",
                    },
                    timeout=25.0,
                )
                if resp.status_code == 200:
                    raw_results = resp.json().get("results") or []
                    cache_path.write_text(json.dumps(raw_results, ensure_ascii=False), encoding="utf-8")
                    break
                if resp.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.2 * (attempt + 1))
                    continue
                break
            except Exception:
                time.sleep(1.2 * (attempt + 1))

    sources: list[dict[str, Any]] = []
    seen_domains: set[str] = set()
    blocked_domains = {"polymarket.com", "kalshi.com", "metaculus.com", "predictit.org", "manifold.markets"}
    for res in raw_results:
        url = str(res.get("url") or "").strip()
        dom = _root_domain(url)
        if not dom or dom in blocked_domains or dom in seen_domains:
            continue
        title = _clean_text(str(res.get("name") or ""), 200)
        text = _clean_text(str(res.get("content") or ""), 1200)
        if len(text) < 120:
            continue
        if "polymarket" in text.lower() or "kalshi" in text.lower():
            continue
        seen_domains.add(dom)
        sources.append(
            {
                "source_id": f"S{len(sources) + 1}",
                "title": title,
                "url": url,
                "domain": dom,
                "text": text,
            }
        )
        if len(sources) >= max_sources:
            break
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RewindCast causal forecasting dataset.")
    parser.add_argument("--target-total", type=int, default=750, help="Target total verified rows across train/val/test.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    env = _load_env()
    rewind_key = env.get("LINKUP_REWIND_API_KEY", "").strip()
    if not rewind_key:
        raise RuntimeError("Missing LINKUP_REWIND_API_KEY in .env")

    print("1. Fetching high-volume resolved Polymarket markets (2024–2026)...", flush=True)
    raw_cands = fetch_candidate_markets(target_raw=max(2400, args.target_total * 4))
    print(f"   Fetched {len(raw_cands)} deduplicated candidate markets.", flush=True)

    print("2. Filtering to uncertain pre-resolution asOf timestamps via CLOB price history...", flush=True)
    uncertain: list[dict[str, Any]] = []
    with httpx.Client(timeout=20.0) as client:
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(select_uncertain_as_of, client, c) for c in raw_cands]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    uncertain.append(res)

    # Sort chronologically by closed_ts and cap balanced pool before hitting Linkup Rewind
    uncertain.sort(key=lambda x: (x["closed_ts"], x["as_of_ts"]))
    print(f"   Found {len(uncertain)} uncertain markets with valid CLOB asOf prices.", flush=True)

    # Sample evenly across chronological timeline if we have more than needed (keeping all late-2026 candidates)
    max_to_enrich = int(args.target_total * 1.35)
    if len(uncertain) > max_to_enrich:
        step = len(uncertain) / max_to_enrich
        uncertain = [uncertain[int(i * step)] for i in range(max_to_enrich)]

    print(f"3. Enriching {len(uncertain)} markets with Linkup Rewind frozen asOf sources...", flush=True)
    enriched: list[dict[str, Any]] = []
    with httpx.Client(timeout=30.0) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            fut_map = {pool.submit(fetch_rewind_sources, client, rewind_key, it): it for it in uncertain}
            done = 0
            for fut in as_completed(fut_map):
                done += 1
                it = fut_map[fut]
                srcs = fut.result()
                if len(srcs) >= 3:
                    row = {
                        "id": f"rc_{it['market_id']}",
                        "market_id": it["market_id"],
                        "event_id": it["event_id"],
                        "slug": it["slug"],
                        "question": it["question"],
                        "resolution_criteria": it["resolution_criteria"],
                        "domain": it["domain"],
                        "as_of_date": it["as_of_date"],
                        "expected_close_date": it["expected_close_date"],
                        "closed_date": it["closed_date"],
                        "days_before_close": it["days_before_close"],
                        "volume_usd": it["volume_usd"],
                        "p_market_as_of": it["p_market_as_of"],
                        "outcome": it["outcome"],
                        "sources": srcs,
                    }
                    enriched.append(row)
                if done % 50 == 0 or done == len(uncertain):
                    print(f"   Linkup Rewind progress: {done}/{len(uncertain)} -> {len(enriched)} valid rows", flush=True)

    # Strict chronological sort by closed_date, as_of_date
    enriched.sort(key=lambda x: (x["closed_date"], x["as_of_date"], x["id"]))
    if len(enriched) > args.target_total:
        # Keep most recent test rows intact and trim proportionally from earlier if needed
        keep_recent = min(220, int(args.target_total * 0.28))
        earlier = enriched[:-keep_recent]
        recent = enriched[-keep_recent:]
        need_earlier = args.target_total - len(recent)
        if len(earlier) > need_earlier:
            step = len(earlier) / need_earlier
            earlier = [earlier[int(i * step)] for i in range(need_earlier)]
        enriched = earlier + recent

    n = len(enriched)
    n_test = max(160, min(200, int(n * 0.24)))
    n_val = max(80, min(100, int(n * 0.12)))
    n_train = n - n_val - n_test

    train_rows = enriched[:n_train]
    val_rows = enriched[n_train : n_train + n_val]
    test_rows = enriched[n_train + n_val :]

    # Strictly drop any val/test row whose as_of_date overlaps train's max closed_date?
    # Note: closed_date is strictly non-decreasing across train -> val -> test; also check URL/event disjointness.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        p = OUT_DIR / f"{split_name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _split_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        yes_n = sum(r["outcome"] for r in rows)
        mkt_brier = sum((r["p_market_as_of"] - r["outcome"]) ** 2 for r in rows) / len(rows)
        domains: dict[str, int] = {}
        for r in rows:
            domains[r["domain"]] = domains.get(r["domain"], 0) + 1
        return {
            "n": len(rows),
            "yes_rate": round(yes_n / len(rows), 4),
            "as_of_min": min(r["as_of_date"] for r in rows),
            "as_of_max": max(r["as_of_date"] for r in rows),
            "closed_min": min(r["closed_date"] for r in rows),
            "closed_max": max(r["closed_date"] for r in rows),
            "market_crowd_brier": round(mkt_brier, 6),
            "mean_sources": round(sum(len(r["sources"]) for r in rows) / len(rows), 2),
            "domains": dict(sorted(domains.items(), key=lambda kv: -kv[1])),
        }

    stats = {
        "total_rows": n,
        "splits": {
            "train": _split_stats(train_rows),
            "val": _split_stats(val_rows),
            "test": _split_stats(test_rows),
        },
    }
    stats_path = Path("projects/rewindcast/artifacts/v1_dataset_stats.json")
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print("\n=== RewindCast v1 Corpus Summary ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
