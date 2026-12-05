"""Real-time spoken claim triage and byte-exact live fact verification pipeline.

Uses Python standard library only so it runs cleanly inside Modal vLLM images
and on local workstations without extra package dependencies.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import http.server
import json
import mimetypes
import os
import re
import shutil
import socketserver
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from projects.liveclaim.data_pipeline.sanitize_v1_and_rebuild_sft import clean_ws
from projects.liveclaim.schema import (
    build_triage_messages,
    build_verify_messages,
    parse_json_output,
    validate_triage_payload,
    validate_verify_payload,
)
from projects.liveclaim.verifier import is_byte_exact_substring

DEFAULT_TRACE_PATH = Path("projects/liveclaim/artifacts/live_demo_trace.json")
DEFAULT_VIDEO_TRACE_PATH = Path("projects/liveclaim/artifacts/video_demo_trace.json")
DEMO_UI_PATH = Path("projects/liveclaim/demo_ui.html")
WHISPER_EXTENSIONS = {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm", ".ogg"}

BLOCKED_DOMAINS: list[str] = [
    "youtube.com",
    "youtu.be",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "x.com",
    "twitter.com",
    "reddit.com",
    "quora.com",
    "pinterest.com",
    "voicetube.com",
    "yahoo.com",
    "aol.com",
    "msn.com",
    "medium.com",
]

PRIMARY_DATA_DOMAINS: list[str] = [
    "bls.gov",
    "bea.gov",
    "federalreserve.gov",
    "fred.stlouisfed.org",
    "fbi.gov",
    "defense.gov",
    "sigar.mil",
    "cdc.gov",
    "cms.gov",
    "medicaid.gov",
    "census.gov",
    "cbo.gov",
    "congress.gov",
    "sec.gov",
    "eia.gov",
    "ustr.gov",
    "who.int",
    "imf.org",
    "worldbank.org",
    "oecd.org",
    "ec.europa.eu",
    "eurostat.ec.europa.eu",
    "ecb.europa.eu",
    "ine.es",
    "bde.es",
    "seg-social.es",
    "sepe.es",
    "hacienda.gob.es",
    "agenciatributaria.es",
    "airef.es",
    "poderjudicial.es",
    "ree.es",
    "boe.es",
    "congreso.es",
    "mivau.gob.es",
    "interior.gob.es",
    "planderecuperacion.gob.es",
]

WIRE_AND_RESEARCH_DOMAINS: list[str] = [
    "reuters.com",
    "apnews.com",
    "efe.com",
    "europapress.es",
    "bbc.com",
    "kff.org",
    "pewresearch.org",
    "brookings.edu",
    "taxfoundation.org",
    "crfb.org",
    "funcas.es",
    "pbs.org",
    "npr.org",
    "rtve.es",
    "cnbc.com",
    "wsj.com",
    "ft.com",
    "economist.com",
    "nytimes.com",
    "washingtonpost.com",
    "elpais.com",
    "elmundo.es",
    "abc.es",
    "lavanguardia.com",
    "newtral.es",
    "maldita.es",
    "chequeado.com",
]

AUTHORITATIVE_DOMAINS: list[str] = PRIMARY_DATA_DOMAINS + WIRE_AND_RESEARCH_DOMAINS


def _load_dotenv(env_path: Path = Path(".env")) -> dict[str, str]:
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


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout_s: float = 45.0,
) -> tuple[int, dict[str, Any], float]:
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


def _call_vllm_chat(
    vllm_base: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    seed: int = 42,
) -> tuple[str, float]:
    url = vllm_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    status, data, lat_ms = _post_json(
        url,
        payload,
        headers={"Authorization": "Bearer EMPTY"},
        timeout_s=120.0,
    )
    if status != 200:
        raise RuntimeError(f"vLLM endpoint returned HTTP {status}: {data}")
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return content, lat_ms


def _url_matches_domain(url: str, domains: list[str] | set[str]) -> bool:
    host = (urllib.parse.urlparse(url).netloc or "").lower().split(":", 1)[0]
    if host.startswith("www."):
        host = host[4:]
    return any(host == d or host.endswith(f".{d}") for d in domains)


def _tavily_search(
    query: str,
    tavily_key: str,
    max_results: int = 4,
    *,
    search_depth: str = "advanced",
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    end_date: str | None = None,
) -> list[dict[str, Any]]:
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
    status, data, _ = _post_json(
        "https://api.tavily.com/search",
        payload,
        timeout_s=25.0,
    )
    if status != 200:
        return []
    return list(data.get("results") or [])


def _firecrawl_scrape(url: str, firecrawl_key: str) -> tuple[str, str]:
    status, data, _ = _post_json(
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


def _whitecircle_check(
    user_content: str,
    assistant_content: str,
    session_id: str,
    wc_key: str,
    wc_env_id: str,
    wc_region: str = "us",
) -> tuple[bool | None, list[str], float]:
    base_url = "https://eu.whitecircle.com" if wc_region.strip().lower() == "eu" else "https://us.whitecircle.com"
    status, data, lat_ms = _post_json(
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


def _root_domain(url: str) -> str:
    host = (urllib.parse.urlparse(url).netloc or "").lower().split(":", 1)[0]
    if host.startswith("www."):
        host = host[4:]
    # Collapse common news subdomains (jp.reuters.com -> reuters.com, files.kff.org -> kff.org)
    # while keeping multi-part institutional hosts distinct (fred.stlouisfed.org, eurostat.ec.europa.eu)
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] not in {"co", "gob", "gov", "ac", "org", "ec"} and parts[-1] not in {"uk", "au", "jp"}:
        if ".".join(parts[-2:]) not in {"stlouisfed.org", "europa.eu"}:
            return ".".join(parts[-2:])
    return host


_ATTRIBUTION_RE = re.compile(
    r"^(?:[A-ZÁÉÍÓÚÑ][\w.\-']+(?:\s+[A-ZÁÉÍÓÚÑ][\w.\-']+){0,4})\s+"
    r"(?:claims?|says?|said|argues?|argued|asserts?|asserted|alleges?|alleged|states?|stated|contends?|contended"
    r"|afirma|afirmó|dice|dijo|asegura|aseguró|sostiene|sostuvo)\s+"
    r"(?:(?:that|que)\s+)?",
)
_PRONOUN_START_RE = re.compile(r"^(?:he|she|they|his|her|their|i|we|our|my|él|ella|su|sus)\b", re.IGNORECASE)


def _strip_speaker_attribution(claim: str) -> str:
    """Strip leading 'Speaker claims (that)...' wrappers so Mode 2 checks the proposition itself."""
    txt = clean_ws(claim)
    m = _ATTRIBUTION_RE.match(txt)
    if not m:
        return txt
    rest = txt[m.end() :].strip()
    if not rest or _PRONOUN_START_RE.match(rest):
        return txt
    return rest[0].upper() + rest[1:]


def _extract_relevant_excerpt(text: str, query_text: str, max_chars: int = 2500) -> str:
    """Select a verbatim max_chars slice centered on the highest query-token match window."""
    if len(text) <= max_chars:
        return text
    raw_tokens = {tok.lower() for tok in re.findall(r"[A-Za-zÀ-ÿ0-9]{3,}", query_text)}
    stopwords = {"that", "this", "with", "from", "have", "were", "been", "their", "about", "what", "which", "said", "para", "como", "sobre", "entre"}
    tokens = [t for t in raw_tokens if t not in stopwords]
    if not tokens:
        return text[:max_chars]

    best_start = 0
    best_score = -1.0
    step = 400
    last_start = max(0, len(text) - max_chars)
    starts = list(range(0, last_start + 1, step))
    if last_start not in starts:
        starts.append(last_start)

    for start in starts:
        win = text[start : start + max_chars].lower()
        score = 0.0
        for tok in tokens:
            if tok in win:
                score += 2.0 if tok.isdigit() else 1.0
        if score > best_score:
            best_score = score
            best_start = start
    return text[best_start : best_start + max_chars]


_FUTURE_PLEDGE_RE = re.compile(
    r"\b(?:goal is to|aims? to|plans? to|intends? to|promises? to|pledges? to|wants? to|proposes? to|"
    r"characterizes\b.*\bas\b|by 203[0-9]|en 203[0-9]|"
    r"nuestra apuesta|nuestro objetivo|mi compromiso|voy a|vamos a|queremos|pretendemos|prometemos|aspiraci[oó]n)\b",
    re.IGNORECASE,
)

_ES_CUE_RE = re.compile(
    r"[áéíóúñ¿¡]|\b(?:millones|viviendas|euros|impuestos|españa|gobierno|paro|salarios|electricidad|ferroviario|violadores|ley)\b",
    re.IGNORECASE,
)

_ES_STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "en", "con", "por", "para",
    "que", "se", "su", "sus", "este", "esta", "estos", "estas", "más", "mas", "han", "hemos", "ha",
    "hay", "son", "fue", "es", "al", "lo", "como", "pero", "si", "no", "usted", "señor", "hoy",
}


_POST_DEBATE_RECAP_RE = re.compile(
    r"cara[\s_-]+a[\s_-]+(?:cara|dara)"
    r"|debate[\s_-]+(?:electoral|s[aá]nchez|feij[oó]o|presidencial)"
    r"|verificaci[oó]n[\s_-]+(?:en[\s_-]+directo|cara|del[\s_-]+debate)"
    r"|verificaciones[\s_-]+del[\s_-]+(?:cara|debate)"
    r"|mentiras[\s_-]+y[\s_-]+medias[\s_-]+verdades[\s_-]+del[\s_-]+debate"
    r"|harris[\s_-]+trump[\s_-]+(?:presidential[\s_-]+)?debate"
    r"|livecoverage/harris-trump"
    r"|fact[\s_-]?check(?:ing)?[\s_-]+(?:the[\s_-]+)?(?:harris|trump|presidential|.*debate)"
    r"|despite[\s_-]+(?:harris|trump)['’]?s[\s_-]+debate",
    re.IGNORECASE,
)
_ISO_DATE_SEP_RE = re.compile(r"(?<!\d)(20(?:0\d|1\d|2\d|3[0-5]))[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])(?!\d)")
_ISO_DATE_COMPACT_RE = re.compile(r"(?<!\d)(20(?:0\d|1\d|2\d|3[0-5]))(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?:\d{6})?(?!\d)")
_JUDICIAL_SI_ES_SI_RE = re.compile(
    r"(?:poderjudicial|cgpj|solo s[ií] es s[ií]|ley del s[ií] es s[ií]|excarcelacion|rebajas de pena|reducciones de pena)",
    re.IGNORECASE,
)
_QUERY_RECAP_WORDS_RE = re.compile(
    r"\b(?:debate|cara a cara|fact[\s-]?check(?:ed|s|ing)?|debunked|claim)\b",
    re.IGNORECASE,
)


def _extract_iso_date(text: str) -> str:
    """Extract a valid YYYY-MM-DD date from metadata or URL path, or return empty string."""
    s = (text or "").strip()
    if not s or s.lower() == "unknown":
        return ""
    for pat in (_ISO_DATE_SEP_RE, _ISO_DATE_COMPACT_RE):
        m = pat.search(s)
        if m:
            try:
                return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).isoformat()
            except ValueError:
                continue
    return ""


def _causal_cutoff_date(event_date: str, *, allow_same_day: bool = False) -> str:
    """Compute strict pre-event YYYY-MM-DD cutoff (day before broadcast unless allow_same_day)."""
    iso = _extract_iso_date(event_date)
    if not iso:
        return ""
    d = dt.date.fromisoformat(iso)
    if not allow_same_day:
        d = d - dt.timedelta(days=1)
    return d.isoformat()


def _is_post_event_or_recap(
    url: str,
    title: str,
    event_date: str,
    published_date: str = "",
    *,
    allow_same_day_official: bool = False,
) -> bool:
    """Reject post-broadcast sources and post-debate recap/fact-check articles."""
    if _POST_DEBATE_RECAP_RE.search(f"{url} {title}"):
        return True
    if event_date:
        same_day_ok = allow_same_day_official and _url_matches_domain(url, PRIMARY_DATA_DOMAINS)
        cutoff = _causal_cutoff_date(event_date, allow_same_day=same_day_ok)
        if cutoff:
            for candidate in (_extract_iso_date(published_date), _extract_iso_date(url)):
                if candidate and candidate > cutoff:
                    return True
    return False


def _is_future_pledge_or_goal(claim_text: str, speaker_quote: str = "") -> bool:
    """Filter out future promises, aspirations, and subjective characterizations."""
    return bool(_FUTURE_PLEDGE_RE.search(claim_text) or _FUTURE_PLEDGE_RE.search(speaker_quote))


def _is_spanish_text(text: str) -> bool:
    return bool(_ES_CUE_RE.search(text or ""))


def _is_stale_for_event(url: str, title: str, event_date: str, claim_text: str = "") -> bool:
    """Reject outdated multi-year-old URLs/titles (e.g., 2021-2023 articles on a 2026 claim)."""
    m_ev = re.match(r"^(20\d{2})", (event_date or "").strip())
    if not m_ev:
        return False
    ev_year = int(m_ev.group(1))
    if ev_year < 2025:
        return False
    if _JUDICIAL_SI_ES_SI_RE.search(claim_text or "") and _JUDICIAL_SI_ES_SI_RE.search(f"{url} {title}"):
        return False
    years = [int(y) for y in re.findall(r"\b(20(?:1\d|2[0-9]))\b", f"{url} {title}")]
    if not years:
        return False
    newest = max(years)
    if newest <= ev_year - 2 and str(newest) not in (claim_text or ""):
        return True
    return False


def _build_retrieval_queries(
    claim_text: str,
    speaker_quote: str,
    speaker: str,
    model_queries: list[str],
    event_date: str,
) -> list[str]:
    """Build native pre-event statistical/official queries without debate-recap leakage."""
    m_ev = re.match(r"^(20\d{2})", (event_date or "").strip())
    ev_year = m_ev.group(1) if m_ev else ""
    out: list[str] = []

    if _is_spanish_text(speaker_quote):
        toks = [
            tok
            for tok in re.findall(r"[A-Za-zÁÉÍÓÚÑáéíóúñ0-9,.%]+", speaker_quote or "")
            if len(tok) >= 2 and tok.lower() not in _ES_STOPWORDS
        ]
        native_parts = toks[:11] + ([ev_year] if ev_year else [])
        native_q = clean_ws(_QUERY_RECAP_WORDS_RE.sub("", " ".join(native_parts)))
        if native_q:
            out.append(native_q)

    surname = (speaker or "").strip().split()[-1] if (speaker or "").strip() else ""
    surname_re = re.compile(rf"\b{re.escape(surname)}\b", re.IGNORECASE) if len(surname) >= 4 else None

    for q in model_queries:
        qc = _QUERY_RECAP_WORDS_RE.sub("", q or "")
        if surname_re and _is_spanish_text(f"{speaker_quote} {qc}"):
            qc = surname_re.sub("", qc)
        qc = clean_ws(qc)
        if not qc:
            continue
        if ev_year and not re.search(r"\b20\d{2}\b", qc):
            qc = f"{qc} {ev_year}"
        if qc not in out:
            out.append(qc)
    return out or ([clean_ws(_QUERY_RECAP_WORDS_RE.sub("", claim_text))] if claim_text else [])


def _retrieve_claim_sources(
    queries: list[str],
    tavily_key: str,
    firecrawl_key: str,
    *,
    claim_text: str = "",
    event_date: str = "",
    allow_same_day_official: bool = False,
    max_urls: int = 4,
    max_chars_per_source: int = 2500,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_domains: set[str] = set()
    tier1_end_date = _causal_cutoff_date(event_date, allow_same_day=allow_same_day_official) or None
    general_end_date = _causal_cutoff_date(event_date, allow_same_day=False) or None

    def _collect(rows: list[dict[str, Any]], cap: int = max_urls) -> None:
        for res in rows:
            if len(candidates) >= cap:
                break
            url = (res.get("url") or "").strip()
            title = (res.get("title") or "").strip()
            rdom = _root_domain(url)
            if not url or not rdom or url in seen_urls or rdom in seen_domains:
                continue
            if _url_matches_domain(url, BLOCKED_DOMAINS):
                continue
            if _is_post_event_or_recap(
                url,
                title,
                event_date,
                str(res.get("published_date") or ""),
                allow_same_day_official=allow_same_day_official,
            ):
                continue
            if event_date and _is_stale_for_event(url, title, event_date, claim_text):
                continue
            seen_urls.add(url)
            seen_domains.add(rdom)
            candidates.append(res)

    # Tier 1: Official statistical, government, and institutional data (up to 2 distinct domains)
    for q in queries[:2]:
        _collect(
            _tavily_search(
                q,
                tavily_key,
                max_results=4,
                search_depth="advanced",
                include_domains=PRIMARY_DATA_DOMAINS,
                end_date=tier1_end_date,
            ),
            cap=min(2, max_urls),
        )
        if len(candidates) >= min(2, max_urls):
            break

    # Tier 2: Wire services & non-partisan research centers (fill remaining slots, max 1 URL per domain)
    for q in queries[:2]:
        if len(candidates) >= max_urls:
            break
        _collect(
            _tavily_search(
                q,
                tavily_key,
                max_results=6,
                search_depth="advanced",
                include_domains=WIRE_AND_RESEARCH_DOMAINS,
                end_date=general_end_date,
            ),
            cap=max_urls,
        )

    # Tier 3: Broad non-social fallback only if fewer than 2 distinct domains found
    if len(candidates) < 2 and queries:
        _collect(
            _tavily_search(
                queries[0],
                tavily_key,
                max_results=5,
                search_depth="advanced",
                exclude_domains=BLOCKED_DOMAINS,
                end_date=general_end_date,
            ),
            cap=max_urls,
        )

    focus_query = f"{claim_text} {' '.join(queries[:2])}".strip()
    sources: list[dict[str, Any]] = []
    for res in candidates:
        url = (res.get("url") or "").strip()
        title = clean_ws(res.get("title") or url)
        md, pub_date = ("", "unknown")
        backend = "tavily_snippet"
        if firecrawl_key:
            md, pub_date = _firecrawl_scrape(url, firecrawl_key)
            if md:
                backend = "firecrawl"
        if _is_post_event_or_recap(
            url,
            title,
            event_date,
            pub_date,
            allow_same_day_official=allow_same_day_official,
        ):
            continue
        if not md:
            md = clean_ws(res.get("content") or "")
        if not md:
            continue
        excerpt = _extract_relevant_excerpt(md, focus_query, max_chars=max_chars_per_source)
        sources.append(
            {
                "source_id": f"S{len(sources) + 1}",
                "title": title,
                "url": url,
                "published_date": pub_date or "unknown",
                "content": excerpt,
                "retrieval_backend": backend,
            }
        )
    return sources


def run_turn_pipeline(
    turn: dict[str, Any],
    context_turns: list[dict[str, Any]],
    event_title: str,
    event_date: str,
    vllm_base: str,
    model_name: str,
    tavily_key: str,
    firecrawl_key: str,
    wc_key: str = "",
    wc_env_id: str = "",
    wc_region: str = "us",
    allow_same_day_official: bool = False,
) -> dict[str, Any]:
    """Run Mode 1 triage -> live Tavily+Firecrawl retrieval -> Mode 2 verification -> WC check."""
    t_start = time.perf_counter()
    triage_msgs = build_triage_messages(event_date, event_title, context_turns, turn)
    triage_raw, triage_ms = _call_vllm_chat(vllm_base, model_name, triage_msgs)
    triage_obj, triage_parse_err = parse_json_output(triage_raw)
    triage_errors = (
        [triage_parse_err or "invalid json"]
        if triage_obj is None
        else validate_triage_payload(triage_obj)
    )

    action = triage_obj.get("action") if (triage_obj and not triage_errors) else "PARSE_ERROR"
    claims = (
        list(triage_obj.get("claims") or [])
        if (triage_obj and not triage_errors and action == "CHECK")
        else []
    )

    base_result: dict[str, Any] = {
        "turn": turn,
        "triage": triage_obj or {"raw": triage_raw, "errors": triage_errors},
        "triage_valid": len(triage_errors) == 0,
        "action": action,
        "verifications": [],
        "triage_ms": round(triage_ms, 2),
        "retrieval_ms": 0.0,
        "verify_ms": 0.0,
        "whitecircle_ms": 0.0,
        "whitecircle_flagged": None,
        "total_ms": 0.0,
    }

    if action != "CHECK" or not claims:
        base_result["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
        return base_result

    retrieval_ms_total = 0.0
    verify_ms_total = 0.0
    wc_ms_total = 0.0
    any_wc_flagged: bool | None = None
    verifications: list[dict[str, Any]] = []
    filtered_pledges: list[str] = []

    for c_idx, claim_obj in enumerate(claims[:4]):
        raw_claim = str(claim_obj.get("atomic_claim") or "")
        speaker_quote = str(claim_obj.get("speaker_quote") or turn.get("text", ""))
        norm_claim = _strip_speaker_attribution(raw_claim)
        if _is_future_pledge_or_goal(norm_claim, speaker_quote):
            filtered_pledges.append(norm_claim)
            continue
        if norm_claim != raw_claim:
            claim_obj = {**claim_obj, "raw_atomic_claim": raw_claim, "atomic_claim": norm_claim}
        raw_queries = list(claim_obj.get("search_queries") or [norm_claim])
        queries = _build_retrieval_queries(
            norm_claim,
            speaker_quote,
            str(claim_obj.get("speaker") or turn.get("speaker") or ""),
            raw_queries,
            event_date,
        )
        t_ret0 = time.perf_counter()
        sources = _retrieve_claim_sources(
            queries,
            tavily_key,
            firecrawl_key,
            claim_text=norm_claim,
            event_date=event_date,
            allow_same_day_official=allow_same_day_official,
        )
        ret_ms = (time.perf_counter() - t_ret0) * 1000.0
        retrieval_ms_total += ret_ms

        source_map = {s["source_id"]: s["content"] for s in sources}
        verify_msgs = build_verify_messages(
            event_date,
            event_title,
            speaker_quote,
            norm_claim,
            sources,
        )
        verify_raw, v_ms = _call_vllm_chat(vllm_base, model_name, verify_msgs, seed=42 + c_idx)
        verify_ms_total += v_ms

        verify_obj, v_parse_err = parse_json_output(verify_raw)
        v_errors = (
            [v_parse_err or "invalid json"]
            if verify_obj is None
            else validate_verify_payload(verify_obj, set(source_map.keys()))
        )

        evidence_list = (
            verify_obj.get("evidence")
            if (verify_obj and isinstance(verify_obj.get("evidence"), list))
            else []
        )
        verified_quotes = 0
        annotated_evidence: list[dict[str, Any]] = []
        for ev in evidence_list:
            if not isinstance(ev, dict):
                continue
            sid = ev.get("source_id", "")
            quote = ev.get("quote", "")
            exact = sid in source_map and is_byte_exact_substring(quote, source_map[sid])
            if exact:
                verified_quotes += 1
            annotated_evidence.append({**ev, "byte_exact": exact})

        total_quotes = len(annotated_evidence)
        all_byte_exact = (
            (verified_quotes == total_quotes)
            if total_quotes > 0
            else bool(verify_obj and verify_obj.get("verdict") == "UNVERIFIABLE")
        )

        wc_flagged: bool | None = None
        wc_policies: list[str] = []
        if wc_key and wc_env_id:
            session_id = f"liveclaim-demo-{turn.get('timestamp', '0000')}-{c_idx}"
            wc_flagged, wc_policies, w_ms = _whitecircle_check(
                verify_msgs[-1]["content"],
                verify_raw,
                session_id,
                wc_key,
                wc_env_id,
                wc_region=wc_region,
            )
            wc_ms_total += w_ms
            if wc_flagged is not None:
                any_wc_flagged = bool(any_wc_flagged) or wc_flagged

        verifications.append(
            {
                "claim": claim_obj,
                "retrieved_sources": [
                    {
                        "source_id": s["source_id"],
                        "title": s["title"],
                        "url": s["url"],
                        "published_date": s["published_date"],
                        "retrieval_backend": s["retrieval_backend"],
                    }
                    for s in sources
                ],
                "verification": verify_obj or {"raw": verify_raw},
                "verify_valid": len(v_errors) == 0,
                "verify_errors": v_errors,
                "annotated_evidence": annotated_evidence,
                "all_quotes_byte_exact": all_byte_exact,
                "verified_quote_count": verified_quotes,
                "total_quote_count": total_quotes,
                "whitecircle_flagged": wc_flagged,
                "whitecircle_policies": wc_policies,
                "retrieval_ms": round(ret_ms, 2),
                "verify_ms": round(v_ms, 2),
            }
        )

    base_result.update(
        {
            "verifications": verifications,
            "filtered_pledges": filtered_pledges,
            "retrieval_ms": round(retrieval_ms_total, 2),
            "verify_ms": round(verify_ms_total, 2),
            "whitecircle_ms": round(wc_ms_total, 2),
            "whitecircle_flagged": any_wc_flagged,
            "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }
    )
    return base_result


def _load_turns_input(path: Path) -> tuple[str, str, list[dict[str, Any]]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        turns = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        return path.stem, "2025-01-01", turns
    turns = []
    for i, raw in enumerate(text.splitlines()):
        raw = raw.strip()
        if not raw:
            continue
        if ":" in raw:
            spk, body = raw.split(":", 1)
            turns.append({"timestamp": f"00:{i:02d}", "speaker": spk.strip(), "text": body.strip()})
        else:
            turns.append({"timestamp": f"00:{i:02d}", "speaker": "Speaker", "text": raw})
    return path.stem, "2025-01-01", turns


def replay_trace_cli(trace_path: Path, speed: float = 0.0) -> None:
    """Replay a recorded LiveClaim broadcast trace in the terminal."""
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    print(f"=== LiveClaim Replay: {data.get('event_title')} ({data.get('event_date')}) | model={data.get('model')} ===")
    for item in data.get("turns", []):
        turn = item["turn"]
        print(f"\n[{turn.get('timestamp', '00:00')}] {turn.get('speaker', 'Speaker')}: {turn.get('text', '')}")
        print(f"  Triage: {item.get('action')} ({item.get('triage_ms')} ms)")
        for v in item.get("verifications", []):
            vf = v.get("verification") or {}
            urls = [s.get("url") for s in v.get("retrieved_sources", [])]
            print(
                f"  Claim: {v['claim'].get('atomic_claim')}\n"
                f"    Verdict: {vf.get('verdict')} ({vf.get('temporal_status')}) | "
                f"byte_exact={v.get('all_quotes_byte_exact')} ({v.get('verified_quote_count')}/{v.get('total_quote_count')}) | "
                f"WC_flagged={v.get('whitecircle_flagged')}\n"
                f"    Sources: {urls}\n"
                f"    Latency: retrieval={v.get('retrieval_ms')} ms, verify={v.get('verify_ms')} ms"
            )
            if vf.get("concise_correction"):
                print(f"    Correction: {vf['concise_correction']}")
        if speed > 0:
            time.sleep(speed)


def _infer_audio_content_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    explicit = {
        ".mp3": "audio/mpeg",
        ".mp4": "video/mp4",
        ".mpeg": "video/mpeg",
        ".mpga": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".wav": "audio/wav",
        ".webm": "audio/webm",
        ".ogg": "audio/ogg",
    }
    if ext in explicit:
        return explicit[ext]
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def _format_mm_ss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def _build_whisper_multipart_body(
    audio_bytes: bytes,
    filename: str,
    *,
    model: str = "whisper-1",
    response_format: str = "verbose_json",
    language: str | None = None,
    boundary: str | None = None,
) -> tuple[bytes, str]:
    b = boundary or f"----LiveClaimBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []
    fields: list[tuple[str, str]] = [("model", model), ("response_format", response_format)]
    if language:
        fields.append(("language", language))
    for key, val in fields:
        parts.append(
            (
                f"--{b}\r\n"
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
                f"{val}\r\n"
            ).encode("utf-8")
        )
    safe_name = os.path.basename(filename) or "audio.webm"
    ctype = _infer_audio_content_type(safe_name)
    parts.append(
        (
            f"--{b}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode("utf-8")
        + audio_bytes
        + f"\r\n--{b}--\r\n".encode("utf-8")
    )
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def transcribe_audio_whisper(
    audio_bytes: bytes,
    filename: str,
    openai_key: str,
    *,
    language: str | None = None,
    model: str = "whisper-1",
    timeout_s: float = 90.0,
) -> tuple[dict[str, Any], float]:
    """Transcribe audio/video bytes with OpenAI Whisper verbose_json."""
    if not openai_key:
        raise ValueError("OPENAI_API_KEY is required for Whisper audio transcription.")
    body, content_type = _build_whisper_multipart_body(
        audio_bytes,
        filename,
        model=model,
        response_format="verbose_json",
        language=language,
    )
    req = urllib.request.Request(
        "https://api.openai.com/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {openai_key}",
            "Content-Type": content_type,
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status != 200:
                raise RuntimeError(f"OpenAI Whisper returned HTTP {resp.status}: {raw[:300]}")
            return json.loads(raw) if raw.strip() else {}, lat_ms
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        raise RuntimeError(f"OpenAI Whisper HTTP {exc.code}: {raw[:300]}") from exc


def group_whisper_segments_to_turns(
    segments: list[dict[str, Any]],
    *,
    speaker: str = "Speaker",
    max_turn_s: float = 18.0,
    gap_s: float = 2.0,
    offset_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Group Whisper timestamped segments into contiguous spoken turns."""
    turns: list[dict[str, Any]] = []
    cur_start: float | None = None
    cur_end: float = 0.0
    cur_texts: list[str] = []

    def _flush() -> None:
        nonlocal cur_start, cur_end, cur_texts
        joined = clean_ws(" ".join(cur_texts))
        if cur_start is not None and joined:
            abs_start = round(cur_start + offset_s, 2)
            abs_end = round(max(abs_start + 0.2, cur_end + offset_s), 2)
            turns.append(
                {
                    "timestamp": _format_mm_ss(abs_start),
                    "start_s": abs_start,
                    "end_s": abs_end,
                    "speaker": speaker,
                    "text": joined,
                }
            )
        cur_start = None
        cur_end = 0.0
        cur_texts = []

    for seg in segments:
        txt = clean_ws(str(seg.get("text") or ""))
        if not txt:
            continue
        s0 = float(seg.get("start") or 0.0)
        s1 = float(seg.get("end") or max(s0 + 1.0, s0))
        if cur_start is None:
            cur_start = s0
            cur_end = s1
            cur_texts = [txt]
            continue
        gap = s0 - cur_end
        if gap >= gap_s or (s1 - cur_start) >= max_turn_s:
            _flush()
            cur_start = s0
            cur_end = s1
            cur_texts = [txt]
        else:
            cur_end = max(cur_end, s1)
            cur_texts.append(txt)
    _flush()
    return turns


def prepare_audio_for_whisper(media_path: Path, max_bytes: int = 24 * 1024 * 1024) -> tuple[bytes, str]:
    """Read supported media or transcode to compact mono MP3 via ffmpeg."""
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")
    ext = media_path.suffix.lower()
    if ext in WHISPER_EXTENSIONS and media_path.stat().st_size <= max_bytes:
        return media_path.read_bytes(), media_path.name

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"Media '{media_path.name}' exceeds 24 MB or uses unsupported format '{ext}', and ffmpeg is not on PATH."
        )
    with tempfile.TemporaryDirectory() as tmpdir:
        out_mp3 = Path(tmpdir) / f"{media_path.stem}.mp3"
        cmd = [ffmpeg_bin, "-y", "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", str(out_mp3)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_mp3.exists():
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr[-300:]}")
        data = out_mp3.read_bytes()
        if len(data) > max_bytes:
            raise RuntimeError(f"Transcoded audio still exceeds {max_bytes} bytes ({len(data)} bytes).")
        return data, out_mp3.name


def process_transcribed_audio(
    audio_bytes: bytes,
    filename: str,
    *,
    speaker: str = "Speaker",
    event_title: str = "Live Audio Stream",
    event_date: str = "2025-03-19",
    language: str | None = None,
    offset_s: float = 0.0,
    context_turns: list[dict[str, Any]] | None = None,
    env: dict[str, str] | None = None,
    api_base: str = "",
    model_name: str = "liveclaim-smpo",
) -> dict[str, Any]:
    """Transcribe audio with OpenAI Whisper and optionally run LiveClaim verification."""
    cfg = env if env is not None else _load_dotenv()
    openai_key = cfg.get("OPENAI_API_KEY", "").strip()
    whisper_data, whisper_ms = transcribe_audio_whisper(
        audio_bytes,
        filename,
        openai_key,
        language=language,
    )
    segments = list(whisper_data.get("segments") or [])
    transcript = clean_ws(str(whisper_data.get("text") or ""))
    turns = group_whisper_segments_to_turns(segments, speaker=speaker, offset_s=offset_s)
    if not turns and transcript:
        dur = float(whisper_data.get("duration") or 5.0)
        turns = [
            {
                "timestamp": _format_mm_ss(offset_s),
                "start_s": round(offset_s, 2),
                "end_s": round(offset_s + max(1.0, dur), 2),
                "speaker": speaker,
                "text": transcript,
            }
        ]

    payload: dict[str, Any] = {
        "mode": "transcribed_only",
        "whisper_ms": round(whisper_ms, 2),
        "transcript": transcript,
        "language": str(whisper_data.get("language") or language or "en"),
        "turns": turns,
        "results": [],
    }
    tavily_key = cfg.get("TAVILY_API_KEY", "").strip()
    if api_base and tavily_key and turns:
        ctx = list(context_turns or [])
        results: list[dict[str, Any]] = []
        for t in turns:
            res = run_turn_pipeline(
                turn=t,
                context_turns=ctx[-3:],
                event_title=event_title,
                event_date=event_date,
                vllm_base=api_base,
                model_name=model_name,
                tavily_key=tavily_key,
                firecrawl_key=cfg.get("FIRECRAWL_API_KEY", "").strip(),
                wc_key=cfg.get("WHITECIRCLE_API_KEY", "").strip(),
                wc_env_id=cfg.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip(),
                wc_region=cfg.get("WHITECIRCLE_REGION", "us").strip() or "us",
            )
            results.append(res)
            ctx.append(t)
        payload["mode"] = "live_verified"
        payload["results"] = results
    elif not api_base:
        payload["note"] = (
            "Whisper transcription succeeded; launch with --live-api-base http://<vllm-host>:8000/v1 "
            "to run live LiveClaim triage and verification."
        )
    elif not tavily_key:
        payload["note"] = "Whisper transcription succeeded; TAVILY_API_KEY missing for live retrieval."
    return payload


def serve_ui(
    trace_path: Path,
    port: int = 8765,
    *,
    video_trace_path: Path = DEFAULT_VIDEO_TRACE_PATH,
    api_base: str = "",
    model_name: str = "liveclaim-smpo",
) -> None:
    """Serve live broadcast chyron playback and Whisper mic UI locally via Python stdlib."""
    env = _load_dotenv()

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = DEMO_UI_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/writeup.html":
                writeup_html_path = DEMO_UI_PATH.parent / "space" / "writeup.html"
                body = writeup_html_path.read_bytes() if writeup_html_path.exists() else b"<h1>Writeup not found</h1>"
                self.send_response(200 if writeup_html_path.exists() else 404)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/api/video-trace", "/video_demo_trace.json"):
                if video_trace_path.exists():
                    body = video_trace_path.read_bytes()
                elif trace_path.exists():
                    body = trace_path.read_bytes()
                else:
                    body = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/trace":
                body = trace_path.read_bytes() if trace_path.exists() else b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/status":
                self._send_json(
                    200,
                    {
                        "has_video_trace": video_trace_path.exists(),
                        "has_openai_key": bool(env.get("OPENAI_API_KEY", "").strip()),
                        "has_vllm": bool(api_base),
                        "model": model_name,
                    },
                )
            else:
                self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/api/transcribe-and-check":
                self.send_error(404)
                return
            try:
                clen = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header."})
                return
            if clen <= 0 or clen > 36 * 1024 * 1024:
                self._send_json(400, {"error": "Payload must be between 1 byte and 36 MB."})
                return
            try:
                raw_body = self.rfile.read(clen)
                req_json = json.loads(raw_body.decode("utf-8"))
                audio_b64 = str(req_json.get("audio_b64") or "")
                if "," in audio_b64 and audio_b64.startswith("data:"):
                    audio_b64 = audio_b64.split(",", 1)[1]
                audio_bytes = base64.b64decode(audio_b64, validate=True)
                if not audio_bytes or len(audio_bytes) > 25 * 1024 * 1024:
                    self._send_json(400, {"error": "Decoded audio must be 1 byte .. 25 MB."})
                    return
                res = process_transcribed_audio(
                    audio_bytes,
                    str(req_json.get("filename") or "mic_chunk.webm"),
                    speaker=str(req_json.get("speaker") or "Live Speaker"),
                    event_title=str(req_json.get("event_title") or "Live Broadcast Stream"),
                    event_date=str(req_json.get("event_date") or "2025-03-19"),
                    language=(str(req_json["language"]).strip() or None) if req_json.get("language") else None,
                    offset_s=float(req_json.get("offset_s") or 0.0),
                    context_turns=list(req_json.get("context_turns") or []),
                    env=env,
                    api_base=api_base,
                    model_name=model_name,
                )
                self._send_json(200, res)
            except Exception as exc:  # noqa: BLE001
                self._send_json(502, {"error": str(exc)[:300]})

        def log_message(self, format: str, *args: Any) -> None:
            return

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), Handler) as httpd:
        print(f"LiveClaim Chyron UI running at http://127.0.0.1:{port} (Ctrl+C to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped LiveClaim UI.")


def main() -> None:
    parser = argparse.ArgumentParser(description="LiveClaim real-time streaming fact-checker.")
    parser.add_argument("--replay-trace", type=Path, default=None)
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--transcript", type=Path, default=None)
    parser.add_argument("--media", type=Path, default=None, help="Audio/video file (.mp4/.mp3/.wav/.webm) for Whisper ASR")
    parser.add_argument("--language", default=None, help="Optional ISO-639-1 language code for Whisper")
    parser.add_argument("--speaker", default="Speaker", help="Speaker label for --media transcription")
    parser.add_argument("--event-title", default=None, help="Override broadcast title for --media")
    parser.add_argument("--event-date", default="2025-03-19", help="Broadcast date YYYY-MM-DD for --media")
    parser.add_argument("--transcribe-only", action="store_true", help="Only run Whisper transcription on --media")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--live-api-base", default="", help="Optional vLLM /v1 endpoint attached to --serve-ui mic/media checks")
    parser.add_argument("--model", default="liveclaim-smpo")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--serve-ui", action="store_true")
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE_PATH)
    parser.add_argument("--video-trace", type=Path, default=DEFAULT_VIDEO_TRACE_PATH)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.serve_ui:
        serve_ui(
            args.trace,
            port=args.port,
            video_trace_path=args.video_trace,
            api_base=args.live_api_base.strip(),
            model_name=args.model,
        )
        return

    if args.replay_trace is not None:
        replay_trace_cli(args.replay_trace, speed=args.speed)
        return

    if args.media is not None:
        env = _load_dotenv()
        audio_bytes, filename = prepare_audio_for_whisper(args.media)
        title = args.event_title or args.media.stem
        out_payload = process_transcribed_audio(
            audio_bytes,
            filename,
            speaker=args.speaker,
            event_title=title,
            event_date=args.event_date,
            language=args.language,
            env=env,
            api_base="" if args.transcribe_only else args.api_base,
            model_name=args.model,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            json.dumps(
                {
                    "mode": out_payload["mode"],
                    "whisper_ms": out_payload["whisper_ms"],
                    "turns": len(out_payload["turns"]),
                    "results": len(out_payload["results"]),
                },
                indent=2,
            )
        )
        return

    if args.transcript is not None:
        env = _load_dotenv()
        title, date, turns = _load_turns_input(args.transcript)
        ctx: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        for t in turns:
            res = run_turn_pipeline(
                turn=t,
                context_turns=ctx[-4:],
                event_title=title,
                event_date=date,
                vllm_base=args.api_base,
                model_name=args.model,
                tavily_key=env.get("TAVILY_API_KEY", ""),
                firecrawl_key=env.get("FIRECRAWL_API_KEY", ""),
                wc_key=env.get("WHITECIRCLE_API_KEY", ""),
                wc_env_id=env.get("WHITECIRCLE_ENVIRONMENT_ID", ""),
                wc_region=env.get("WHITECIRCLE_REGION", "us"),
            )
            results.append(res)
            ctx.append(t)
        payload = {"event_title": title, "event_date": date, "model": args.model, "turns": results}
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"turns": len(results)}, indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
