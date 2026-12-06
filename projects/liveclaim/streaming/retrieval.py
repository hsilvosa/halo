"""Tiered authoritative source retrieval with domain caps, freshness, and causal gating."""

from __future__ import annotations

import datetime as dt
import re
import urllib.parse
from typing import Any, Callable

from projects.liveclaim.data_pipeline.sanitize_v1_and_rebuild_sft import clean_ws
from projects.liveclaim.streaming.clients import firecrawl_scrape, tavily_search
from projects.liveclaim.streaming.config import (
    BLOCKED_DOMAINS,
    PRIMARY_DATA_DOMAINS,
    WIRE_AND_RESEARCH_DOMAINS,
)

_ATTRIBUTION_RE = re.compile(
    r"^(?:[A-ZÁÉÍÓÚÑ][\w.\-']+(?:\s+[A-ZÁÉÍÓÚÑ][\w.\-']+){0,4})\s+"
    r"(?:claims?|says?|said|argues?|argued|asserts?|asserted|alleges?|alleged|states?|stated|contends?|contended"
    r"|afirma|afirmó|dice|dijo|asegura|aseguró|sostiene|sostuvo)\s+"
    r"(?:(?:that|que)\s+)?",
)
_PRONOUN_START_RE = re.compile(r"^(?:he|she|they|his|her|their|i|we|our|my|él|ella|su|sus)\b", re.IGNORECASE)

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
_ISO_DATE_SEP_RE = re.compile(
    r"(?<!\d)(20(?:0\d|1\d|2\d|3[0-5]))[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])(?!\d)"
)
_ISO_DATE_COMPACT_RE = re.compile(
    r"(?<!\d)(20(?:0\d|1\d|2\d|3[0-5]))(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?:\d{6})?(?!\d)"
)
_JUDICIAL_SI_ES_SI_RE = re.compile(
    r"(?:poderjudicial|cgpj|solo s[ií] es s[ií]|ley del s[ií] es s[ií]|excarcelacion|rebajas de pena|reducciones de pena)",
    re.IGNORECASE,
)
_QUERY_RECAP_WORDS_RE = re.compile(
    r"\b(?:debate|cara a cara|fact[\s-]?check(?:ed|s|ing)?|debunked|claim)\b",
    re.IGNORECASE,
)


def url_matches_domain(url: str, domains: list[str] | set[str]) -> bool:
    host = (urllib.parse.urlparse(url).netloc or "").lower().split(":", 1)[0]
    if host.startswith("www."):
        host = host[4:]
    return any(host == d or host.endswith(f".{d}") for d in domains)


def root_domain(url: str) -> str:
    """Collapse generic news subdomains while keeping distinct institutional hosts."""
    host = (urllib.parse.urlparse(url).netloc or "").lower().split(":", 1)[0]
    if host.startswith("www."):
        host = host[4:]
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] not in {"co", "gob", "gov", "ac", "org", "ec"} and parts[-1] not in {"uk", "au", "jp"}:
        if ".".join(parts[-2:]) not in {"stlouisfed.org", "europa.eu"}:
            return ".".join(parts[-2:])
    return host


def strip_speaker_attribution(claim: str) -> str:
    """Strip leading 'Speaker claims (that)...' wrappers so Mode 2 checks the proposition itself."""
    txt = clean_ws(claim)
    m = _ATTRIBUTION_RE.match(txt)
    if not m:
        return txt
    rest = txt[m.end() :].strip()
    if not rest or _PRONOUN_START_RE.match(rest):
        return txt
    return rest[0].upper() + rest[1:]


def extract_relevant_excerpt(text: str, query_text: str, max_chars: int = 2500) -> str:
    """Select a verbatim max_chars slice centered on the highest query-token match window."""
    if len(text) <= max_chars:
        return text
    raw_tokens = {tok.lower() for tok in re.findall(r"[A-Za-zÀ-ÿ0-9]{3,}", query_text)}
    stopwords = {
        "that", "this", "with", "from", "have", "were", "been", "their", "about",
        "what", "which", "said", "para", "como", "sobre", "entre",
    }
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


def extract_iso_date(text: str) -> str:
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


def causal_cutoff_date(event_date: str, *, allow_same_day: bool = False) -> str:
    """Compute strict pre-event YYYY-MM-DD cutoff (day before broadcast unless allow_same_day)."""
    iso = extract_iso_date(event_date)
    if not iso:
        return ""
    d = dt.date.fromisoformat(iso)
    if not allow_same_day:
        d = d - dt.timedelta(days=1)
    return d.isoformat()


def is_post_event_or_recap(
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
        same_day_ok = allow_same_day_official and url_matches_domain(url, PRIMARY_DATA_DOMAINS)
        cutoff = causal_cutoff_date(event_date, allow_same_day=same_day_ok)
        if cutoff:
            for candidate in (extract_iso_date(published_date), extract_iso_date(url)):
                if candidate and candidate > cutoff:
                    return True
    return False


def is_future_pledge_or_goal(claim_text: str, speaker_quote: str = "") -> bool:
    """Filter out future promises, aspirations, and subjective characterizations."""
    return bool(_FUTURE_PLEDGE_RE.search(claim_text) or _FUTURE_PLEDGE_RE.search(speaker_quote))


def is_spanish_text(text: str) -> bool:
    return bool(_ES_CUE_RE.search(text or ""))


def is_stale_for_event(url: str, title: str, event_date: str, claim_text: str = "") -> bool:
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


def build_retrieval_queries(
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

    if is_spanish_text(speaker_quote):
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
        if surname_re and is_spanish_text(f"{speaker_quote} {qc}"):
            qc = surname_re.sub("", qc)
        qc = clean_ws(qc)
        if not qc:
            continue
        if ev_year and not re.search(r"\b20\d{2}\b", qc):
            qc = f"{qc} {ev_year}"
        if qc not in out:
            out.append(qc)
    return out or ([clean_ws(_QUERY_RECAP_WORDS_RE.sub("", claim_text))] if claim_text else [])


def retrieve_claim_sources(
    queries: list[str],
    tavily_key: str,
    firecrawl_key: str,
    *,
    claim_text: str = "",
    event_date: str = "",
    allow_same_day_official: bool = False,
    max_urls: int = 4,
    max_chars_per_source: int = 2500,
    search_fn: Callable[..., list[dict[str, Any]]] | None = None,
    scrape_fn: Callable[[str, str], tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Run 3-tier authoritative retrieval enforcing <=1 URL per root domain and causal gating."""
    do_search = search_fn or tavily_search
    do_scrape = scrape_fn or firecrawl_scrape

    candidates: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_domains: set[str] = set()
    tier1_end_date = causal_cutoff_date(event_date, allow_same_day=allow_same_day_official) or None
    general_end_date = causal_cutoff_date(event_date, allow_same_day=False) or None

    def _collect(rows: list[dict[str, Any]], cap: int = max_urls) -> None:
        for res in rows:
            if len(candidates) >= cap:
                break
            url = (res.get("url") or "").strip()
            title = (res.get("title") or "").strip()
            rdom = root_domain(url)
            if not url or not rdom or url in seen_urls or rdom in seen_domains:
                continue
            if url_matches_domain(url, BLOCKED_DOMAINS):
                continue
            if is_post_event_or_recap(
                url,
                title,
                event_date,
                str(res.get("published_date") or ""),
                allow_same_day_official=allow_same_day_official,
            ):
                continue
            if event_date and is_stale_for_event(url, title, event_date, claim_text):
                continue
            seen_urls.add(url)
            seen_domains.add(rdom)
            candidates.append(res)

    # Tier 1: Official statistical, government, and institutional data (up to 2 distinct domains)
    for q in queries[:2]:
        _collect(
            do_search(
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

    # Tier 2: Wire services & non-partisan research centers (fill remaining slots)
    for q in queries[:2]:
        if len(candidates) >= max_urls:
            break
        _collect(
            do_search(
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
            do_search(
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
            md, pub_date = do_scrape(url, firecrawl_key)
            if md:
                backend = "firecrawl"
        if is_post_event_or_recap(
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
        excerpt = extract_relevant_excerpt(md, focus_query, max_chars=max_chars_per_source)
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
