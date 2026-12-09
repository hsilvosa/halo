"""Build RewindCast v2 scaled causal point-in-time forecasting corpus (2,000+ markets).

Key upgrades over v1:
1. 3x scale (~1,800-2,200 markets across 2023-2026) with strict chronological splits
   (test strictly 2026, max 1 market per event, zero cross-split 5-gram near-duplicates).
2. Natural point-in-time sampling: picks trading day closest to ~10 days before close
   (within 5-30 days, p_market in [0.12, 0.88]) WITHOUT artificially hunting for p=0.50
   maximum-entropy coin-flip days.
3. Dual-query Linkup Rewind (asOf = as_of_date) retrieval + lexical relevance re-ranking:
   Query 1 (news/facts) + Query 2 (domain-specific polls/analyst consensus/status),
   strictly excluding all prediction-market & betting domains.
"""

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

OUT_DIR = Path("projects/rewindcast/data/v2")
CACHE_Q1 = Path("projects/rewindcast/data_cache/rewind")
CACHE_Q2 = Path("projects/rewindcast/data_cache/rewind_q2")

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
    r"close\s+above\s+\$|fdv\s+above|market\s+cap\s+above|airdrop\s+by|token\s+launch|"
    r"win\s+the\s+202\d.*open\?|gold\s+medal\s+in\s+men|gold\s+medal\s+in\s+women"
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

BLOCKED_DOMAINS = {
    "polymarket.com",
    "kalshi.com",
    "metaculus.com",
    "predictit.org",
    "manifold.markets",
    "oddschecker.com",
    "betfair.com",
    "draftkings.com",
    "fanduel.com",
    "bovada.lv",
    "betonline.ag",
    "electionbettingodds.com",
    "polydata.org",
    "polymarketanalytics.com",
}

BLOCKED_TERMS = ("polymarket", "kalshi", "metaculus", "predictit", "manifold markets")

STOPWORDS = {
    "will", "the", "be", "in", "of", "to", "a", "an", "on", "by", "for", "at", "from", "or", "and",
    "is", "are", "was", "were", "has", "have", "had", "before", "after", "more", "than", "less",
    "above", "below", "between", "during", "over", "under", "into", "next", "new", "first", "win",
    "get", "make", "take", "become", "this", "that", "its", "their", "2023", "2024", "2025", "2026",
}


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
    s = str(raw).strip().replace("Z", "+00:00").replace(" ", "T")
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


def _tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) >= 3 and w not in STOPWORDS]


def _fivegrams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    if len(toks) < 5:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + 5]) for i in range(len(toks) - 4)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def fetch_candidate_markets(target_raw: int = 5500) -> list[dict[str, Any]]:
    """Fetch high-volume resolved binary markets across 2023-2026 from Polymarket Gamma API."""
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_events: set[str] = set()

    windows = [
        ("2023-03-01T00:00:00Z", "2024-01-01T00:00:00Z", 2500),
        ("2024-01-01T00:00:00Z", "2024-07-01T00:00:00Z", 3000),
        ("2024-07-01T00:00:00Z", "2025-01-01T00:00:00Z", 3500),
        ("2025-01-01T00:00:00Z", "2025-07-01T00:00:00Z", 3500),
        ("2025-07-01T00:00:00Z", "2026-01-01T00:00:00Z", 3500),
        ("2026-01-01T00:00:00Z", "2026-06-01T00:00:00Z", 2500),
        ("2026-06-01T00:00:00Z", "2026-12-09T00:00:00Z", 2500),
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
                    "volume_num_min": 5000,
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
                    if closed_ts - created_ts < 8 * 86400:
                        continue
                    events = m.get("events") or []
                    ev_id = (
                        str(events[0].get("id"))
                        if events and isinstance(events[0], dict) and events[0].get("id")
                        else str(m.get("groupItemTitle") or m.get("slug") or mid)
                    )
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
                            "resolution_criteria": _clean_text(str(m.get("description") or ""), 550),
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


def select_natural_as_of(client: httpx.Client, cand: dict[str, Any]) -> dict[str, Any] | None:
    """Pick a natural pre-resolution trading day (~10 days before close, p in [0.12, 0.88]).

    Unlike v1, does NOT penalize distance from 0.50 (which artificially biased v1 toward coin-flip days).
    """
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
    best: tuple[float, float, float] | None = None
    for lo_d, hi_d in ((5.0, 30.0), (4.0, 48.0)):
        for pt in hist:
            ts = float(pt.get("t", 0))
            p = float(pt.get("p", -1))
            days_before = (closed_ts - ts) / 86400.0
            if lo_d <= days_before <= hi_d and 0.12 <= p <= 0.88:
                dist = abs(days_before - 10.0)
                if best is None or dist < best[0]:
                    best = (dist, ts, p)
        if best is not None:
            break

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


def _secondary_query(q_clean: str, domain: str) -> str:
    if domain == "policy_elections":
        return f"{q_clean} polling survey forecast analysis"
    if domain in ("macro_fed", "finance_markets"):
        return f"{q_clean} economist analyst consensus forecast"
    if domain == "geopolitics":
        return f"{q_clean} diplomatic intelligence assessment status"
    return f"{q_clean} latest update status outlook"


def _query_rewind(client: httpx.Client, api_key: str, query: str, as_of: str, cache_path: Path) -> list[dict[str, Any]]:
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    for attempt in range(3):
        try:
            resp = client.post(
                "https://api.linkup.so/v1/rewind/search",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "q": query,
                    "asOf": as_of,
                    "depth": "standard",
                    "outputType": "searchResults",
                },
                timeout=25.0,
            )
            if resp.status_code == 200:
                res = resp.json().get("results") or []
                cache_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
                return res
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * (attempt + 1))
                continue
            break
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return []


def fetch_dual_rewind_sources(
    client: httpx.Client,
    api_key: str,
    item: dict[str, Any],
    max_sources: int = 5,
) -> list[dict[str, Any]]:
    """Fetch point-in-time sources via dual Linkup Rewind queries and re-rank by question relevance."""
    CACHE_Q1.mkdir(parents=True, exist_ok=True)
    CACHE_Q2.mkdir(parents=True, exist_ok=True)

    q_clean = re.sub(r"[?\"']", "", item["question"]).strip()
    q2 = _secondary_query(q_clean, item["domain"])

    k1 = hashlib.sha256(f"{item['market_id']}|{item['as_of_date']}".encode()).hexdigest()[:16]
    k2 = hashlib.sha256(f"{item['market_id']}|{item['as_of_date']}|q2".encode()).hexdigest()[:16]

    res1 = _query_rewind(client, api_key, q_clean, item["as_of_date"], CACHE_Q1 / f"{k1}.json")
    res2 = _query_rewind(client, api_key, q2, item["as_of_date"], CACHE_Q2 / f"{k2}.json")

    q_toks = set(_tokenize(q_clean))
    scored_cands: list[tuple[float, str, dict[str, Any]]] = []
    seen_urls: set[str] = set()

    for rank_idx, (src_tag, res) in enumerate([("q1", r) for r in res1] + [("q2", r) for r in res2]):
        url = str(res.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        dom = _root_domain(url)
        if not dom or dom in BLOCKED_DOMAINS:
            continue
        title = _clean_text(str(res.get("name") or ""), 200)
        text = _clean_text(str(res.get("content") or ""), 1200)
        if len(text) < 140:
            continue
        low = (title + " " + text).lower()
        if any(bt in low for bt in BLOCKED_TERMS):
            continue
        seen_urls.add(url)

        title_toks = set(_tokenize(title))
        body_toks = set(_tokenize(text))
        t_ov = len(q_toks & title_toks) / max(1, len(q_toks))
        b_ov = len(q_toks & body_toks) / max(1, len(q_toks))
        len_bonus = min(1.0, len(text) / 800.0) * 0.15
        q1_bonus = 0.05 if src_tag == "q1" else 0.0
        rel_score = 0.55 * t_ov + 0.35 * b_ov + len_bonus + q1_bonus - 0.005 * (rank_idx % 10)
        scored_cands.append((rel_score, dom, {"title": title, "url": url, "domain": dom, "text": text}))

    scored_cands.sort(key=lambda x: x[0], reverse=True)
    sources: list[dict[str, Any]] = []
    seen_domains: set[str] = set()
    for _, dom, s_obj in scored_cands:
        if dom in seen_domains:
            continue
        seen_domains.add(dom)
        sources.append({"source_id": f"S{len(sources) + 1}", **s_obj})
        if len(sources) >= max_sources:
            break
    return sources


def main() -> None:
    parser = argparse.ArgumentParser(description="Build RewindCast v2 scaled dual-query dataset.")
    parser.add_argument("--target-total", type=int, default=2300)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()

    t0 = time.perf_counter()
    env = _load_env()
    rewind_key = env.get("LINKUP_REWIND_API_KEY", "").strip()
    if not rewind_key:
        raise RuntimeError("Missing LINKUP_REWIND_API_KEY")

    print("1. Fetching resolved Polymarket markets (2023-2026)...", flush=True)
    raw_cands = fetch_candidate_markets(target_raw=max(5500, args.target_total * 3))
    print(f"   Fetched {len(raw_cands)} deduplicated candidate markets.", flush=True)

    print("2. Filtering to natural pre-resolution asOf timestamps via CLOB daily history...", flush=True)
    uncertain: list[dict[str, Any]] = []
    with httpx.Client(timeout=20.0) as client:
        with ThreadPoolExecutor(max_workers=20) as pool:
            futs = [pool.submit(select_natural_as_of, client, c) for c in raw_cands]
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    uncertain.append(res)

    uncertain.sort(key=lambda x: (x["closed_ts"], x["as_of_ts"]))
    print(f"   Found {len(uncertain)} markets with valid natural asOf prices.", flush=True)

    # Cap if more than target * 1.15 while keeping ALL 2026 markets
    m_2026 = [x for x in uncertain if x["closed_date"] >= "2026-01-15"]
    m_pre = [x for x in uncertain if x["closed_date"] < "2026-01-15"]
    max_pre = max(1800, int(args.target_total * 1.15) - len(m_2026))
    if len(m_pre) > max_pre:
        step = len(m_pre) / max_pre
        m_pre = [m_pre[int(i * step)] for i in range(max_pre)]
    if len(m_2026) > 320:
        step = len(m_2026) / 320
        m_2026 = [m_2026[int(i * step)] for i in range(320)]
    pool_rows = m_pre + m_2026
    print(f"   Enriching {len(pool_rows)} markets ({len(m_pre)} pre-2026 + {len(m_2026)} 2026) with dual-query Linkup Rewind...", flush=True)

    enriched: list[dict[str, Any]] = []
    with httpx.Client(timeout=30.0) as client:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            fut_map = {pool.submit(fetch_dual_rewind_sources, client, rewind_key, it): it for it in pool_rows}
            done = 0
            for fut in as_completed(fut_map):
                done += 1
                it = fut_map[fut]
                srcs = fut.result()
                if len(srcs) >= 3:
                    enriched.append(
                        {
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
                    )
                if done % 100 == 0 or done == len(pool_rows):
                    print(f"   Linkup Rewind v2 progress: {done}/{len(pool_rows)} -> {len(enriched)} valid rows", flush=True)

    enriched.sort(key=lambda x: (x["closed_date"], x["as_of_date"], x["id"]))

    # Strict chronological split: test = strictly 2026 (closed >= 2026-02-01), val = late 2025..Jan 2026 (~180), train = rest
    test_rows = [r for r in enriched if r["closed_date"] >= "2026-02-01"]
    if len(test_rows) > 250:
        step = len(test_rows) / 250
        test_rows = [test_rows[int(i * step)] for i in range(250)]
    pre_test = [r for r in enriched if r["closed_date"] < "2026-02-01"]

    # Remove any pre_test row whose question duplicates or has 5-gram Jaccard >= 0.50 vs test_rows
    test_qs = {r["question"].strip().lower() for r in test_rows}
    test_5g = [_fivegrams(r["question"]) for r in test_rows]
    clean_pre: list[dict[str, Any]] = []
    dropped_dup = 0
    for r in pre_test:
        ql = r["question"].strip().lower()
        if ql in test_qs:
            dropped_dup += 1
            continue
        fg = _fivegrams(r["question"])
        if any(_jaccard(fg, tg) >= 0.50 for tg in test_5g):
            dropped_dup += 1
            continue
        clean_pre.append(r)

    n_val = min(180, max(120, int(len(clean_pre) * 0.09)))
    val_rows = clean_pre[-n_val:]
    train_rows = clean_pre[:-n_val]
    # Enforce strict closed_date separation between train and val
    min_val_closed = val_rows[0]["closed_date"]
    train_rows = [r for r in train_rows if r["closed_date"] < min_val_closed]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        p = OUT_DIR / f"{split_name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _split_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        if not rows:
            return {"n": 0}
        ys = [r["outcome"] for r in rows]
        pms = [r["p_market_as_of"] for r in rows]
        pos = [p for p, y in zip(pms, ys) if y == 1]
        neg = [p for p, y in zip(pms, ys) if y == 0]
        auc = sum((1.0 if a > b else 0.5 if a == b else 0.0) for a in pos for b in neg) / max(1, len(pos) * len(neg))
        domains: dict[str, int] = {}
        for r in rows:
            domains[r["domain"]] = domains.get(r["domain"], 0) + 1
        return {
            "n": len(rows),
            "yes_rate": round(sum(ys) / len(rows), 4),
            "as_of_min": min(r["as_of_date"] for r in rows),
            "as_of_max": max(r["as_of_date"] for r in rows),
            "closed_min": min(r["closed_date"] for r in rows),
            "closed_max": max(r["closed_date"] for r in rows),
            "market_crowd_brier": round(sum((p - y) ** 2 for p, y in zip(pms, ys)) / len(rows), 6),
            "market_crowd_auc": round(auc, 4),
            "mean_sources": round(sum(len(r["sources"]) for r in rows) / len(rows), 2),
            "domains": dict(sorted(domains.items(), key=lambda kv: -kv[1])),
        }

    stats = {
        "version": "v2_dual_query",
        "total_rows": len(train_rows) + len(val_rows) + len(test_rows),
        "dropped_near_dups_vs_test": dropped_dup,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "splits": {
            "train": _split_stats(train_rows),
            "val": _split_stats(val_rows),
            "test": _split_stats(test_rows),
        },
    }
    Path("projects/rewindcast/artifacts/v2_dataset_stats.json").write_text(
        json.dumps(stats, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== RewindCast v2 Corpus Summary ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
