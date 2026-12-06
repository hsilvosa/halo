"""Build grounded, verifier-gated LiveClaim datasets (Modes 1 & 2) from scraped transcripts."""

from __future__ import annotations

import argparse
import json
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from projects.liveclaim.data_pipeline.clients import (
    DEFAULT_PRIMARY_TEACHER,
    DEFAULT_VERIFY_TEACHER,
    FirecrawlClient,
    OpenRouterClient,
    TavilyClient,
    normalize_url,
)
from projects.liveclaim.data_pipeline.sources_catalog import BLOCKED_DOMAINS
from projects.liveclaim.core.schema import build_triage_messages, build_verify_messages
from projects.liveclaim.core.verifier import score_triage_row, score_verify_row

_DIGIT_OR_FACT_RE = re.compile(
    r"(\b\d+(?:\.\d+)?%|\$\d+|\b\d{4}\b|\bbillion\b|\bmillion\b|\btrillion\b|\bgigawatt|\bpercent\b|\brate\b|\brevenue\b|\bgrew\b|\bcut\b|\bincrease)",
    re.IGNORECASE,
)


def _domain_of(url: str) -> str:
    return urlparse(url).netloc.lower().lstrip("www.")


def _align_exact_substring(quote: str, text: str) -> str | None:
    """Recover an exact contiguous substring of text matching quote if punctuation/quotes drifted."""
    if not isinstance(quote, str) or not quote.strip():
        return None
    if quote in text:
        return quote
    stripped = quote.strip().strip("\"'“”‘’.")
    if len(stripped) >= 12 and stripped in text:
        return stripped

    def _norm(s: str) -> str:
        return (
            s.replace("’", "'")
            .replace("‘", "'")
            .replace("“", '"')
            .replace("”", '"')
            .replace("—", "-")
            .replace("–", "-")
        )

    nq = _norm(stripped)
    nt = _norm(text)
    idx = nt.find(nq)
    if idx != -1 and len(nq) >= 12:
        return text[idx : idx + len(nq)]

    tokens = [re.escape(tok) for tok in stripped.split() if tok]
    if len(tokens) >= 4:
        pat = re.compile(r"\s+".join(tokens), re.IGNORECASE)
        m = pat.search(text)
        if m and (m.end() - m.start()) >= 12:
            return text[m.start() : m.end()]
    return None


def extract_relevant_excerpt(
    markdown: str, query_terms: list[str], max_chars: int = 2400
) -> str:
    """Select the highest-scoring contiguous window of scraped Markdown without rewriting text."""
    clean = markdown.strip()
    if len(clean) <= max_chars:
        return clean

    terms = [t.lower() for t in query_terms if len(t) >= 3]
    step = 500
    best_score = -1
    best_start = 0
    for start in range(0, max(1, len(clean) - max_chars + 1), step):
        window = clean[start : start + max_chars].lower()
        score = sum(window.count(term) for term in terms)
        if score > best_score:
            best_score = score
            best_start = start

    snippet = clean[best_start : best_start + max_chars]
    if best_start > 0 and "\n" in snippet[:200]:
        snippet = snippet[snippet.find("\n") + 1 :]
    if len(snippet) > 400 and "\n" in snippet[-200:]:
        snippet = snippet[: snippet.rfind("\n")]
    return snippet.strip()


def _select_triage_windows(
    turns: list[dict[str, str]], max_windows: int, rng: random.Random
) -> list[tuple[list[dict[str, str]], dict[str, str]]]:
    factual_indices: list[int] = []
    other_indices: list[int] = []
    for idx, turn in enumerate(turns):
        if len(turn["text"]) < 45 or len(turn["text"]) > 1500:
            continue
        if _DIGIT_OR_FACT_RE.search(turn["text"]):
            factual_indices.append(idx)
        else:
            other_indices.append(idx)

    rng.shuffle(factual_indices)
    rng.shuffle(other_indices)
    half = max(2, max_windows // 2)
    chosen = factual_indices[:half] + other_indices[: max_windows - len(factual_indices[:half])]
    if len(chosen) < max_windows:
        rem = [i for i in factual_indices[half:] + other_indices[half:] if i not in chosen]
        chosen.extend(rem[: max_windows - len(chosen)])
    chosen.sort()

    return [(turns[max(0, idx - 3) : idx], turns[idx]) for idx in chosen]


def _teacher_triage(
    or_client: OpenRouterClient,
    model: str,
    event: dict[str, Any],
    ctx: list[dict[str, str]],
    target: dict[str, str],
) -> dict[str, Any] | None:
    msgs = build_triage_messages(
        event["event_date"], event["event_title"], ctx, target
    )
    obj, _ = or_client.chat_json(model, msgs, temperature=0.0, max_tokens=2200)
    if obj is None:
        return None
    if obj.get("action") == "CHECK" and isinstance(obj.get("claims"), list):
        for cl in obj["claims"]:
            if isinstance(cl, dict) and isinstance(cl.get("speaker_quote"), str):
                aligned = _align_exact_substring(cl["speaker_quote"], target["text"])
                if aligned:
                    cl["speaker_quote"] = aligned
    return obj


def _align_verify_quotes(
    obj: dict[str, Any], sources: list[dict[str, Any]]
) -> dict[str, Any]:
    src_map = {s["source_id"]: s["content"] for s in sources}
    if isinstance(obj.get("evidence"), list):
        for ev in obj["evidence"]:
            if not isinstance(ev, dict):
                continue
            sid = ev.get("source_id")
            q = ev.get("quote")
            if sid in src_map and isinstance(q, str):
                aligned = _align_exact_substring(q, src_map[sid])
                if aligned:
                    ev["quote"] = aligned
    return obj


def _teacher_verify(
    or_client: OpenRouterClient,
    model: str,
    event_date: str,
    event_title: str,
    transcript_excerpt: str,
    atomic_claim: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any] | None:
    msgs = build_verify_messages(
        event_date, event_title, transcript_excerpt, atomic_claim, sources
    )
    obj, _ = or_client.chat_json(model, msgs, temperature=0.0, max_tokens=2200)
    if obj is None:
        return None
    return _align_verify_quotes(obj, sources)


def _propose_supported_anchor(
    or_client: OpenRouterClient,
    model: str,
    event_title: str,
    event_date: str,
    sources: list[dict[str, Any]],
) -> dict[str, str] | None:
    """Create a realistic spoken factual claim grounded directly in one of the scraped sources."""
    src_text = "\n\n".join(
        f"[{s['source_id']}] ({s.get('published_date') or 'unknown'}) {s['title']}\n{s['content'][:1600]}"
        for s in sources
    )
    prompt = (
        "Read the retrieved web sources below and write ONE realistic, concrete spoken factual "
        "claim (a specific number, date, policy action, or metric) that a speaker in an "
        "interview/briefing could state, which is CLEARLY SUPPORTED by verbatim evidence in "
        "at least one source and NOT contradicted by any other source.\n"
        'Output JSON ONLY: {"atomic_claim":"...", "transcript_excerpt":"..."}\n\n'
        f"Event: {event_title} ({event_date})\n\nSources:\n{src_text}"
    )
    obj, _ = or_client.chat_json(
        model, [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=300
    )
    if obj and isinstance(obj.get("atomic_claim"), str) and obj["atomic_claim"].strip():
        return obj
    return None


def _propose_refuted_variant(
    or_client: OpenRouterClient,
    model: str,
    atomic_claim: str,
    event_date: str,
    sources: list[dict[str, Any]],
    prefer_outdated: bool = False,
) -> dict[str, str] | None:
    """Ask teacher to create a realistic spoken misstatement or outdated claim contradicted by sources."""
    src_text = "\n\n".join(
        f"[{s['source_id']}] ({s.get('published_date') or 'unknown'}) {s['title']}\n{s['content'][:1600]}"
        for s in sources
    )
    mode_hint = (
        "Prefer an OUTDATED_CLAIM: e.g., citing a superseded/older figure, rate, or record as if it were still current at Event Date."
        if prefer_outdated
        else "Prefer a CURRENT misstatement: e.g., wrong percentage, swapped quantity, inverted direction, or overstated figure."
    )
    prompt = (
        "Given the real verified claim and retrieved web sources below, write ONE realistic "
        "spoken factual misstatement that a speaker could say in an interview/debate, which is "
        "CLEARLY REFUTED by a verbatim quote in the sources. "
        f"{mode_hint}\n"
        "Output JSON ONLY:\n"
        '{"variant_claim":"...", "variant_transcript_excerpt":"..."}\n\n'
        f"Event Date: {event_date}\n"
        f"Original Claim: {atomic_claim}\n\n"
        f"Sources:\n{src_text}"
    )
    obj, _ = or_client.chat_json(
        model, [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=350
    )
    if obj and isinstance(obj.get("variant_claim"), str) and obj["variant_claim"].strip():
        return obj
    return None


def _propose_conflicting_claim(
    or_client: OpenRouterClient,
    model: str,
    event_title: str,
    event_date: str,
    sources: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Mine genuine multi-source disagreement across distinct Firecrawl sources."""
    if len(sources) < 2:
        return None
    src_text = "\n\n".join(
        f"[{s['source_id']}] ({s.get('published_date') or 'unknown'}) {s['title']}\n{s['content'][:1600]}"
        for s in sources
    )
    prompt = (
        "Inspect ALL sources S1..Sk below carefully. Look for a real discrepancy across TWO "
        "DISTINCT sources (e.g. different reported statistics, estimates, forecasts, time-window "
        "definitions, or conflicting analytical conclusions on the same fact/entity).\n"
        "If such a discrepancy exists, write ONE concise, unambiguous spoken claim that ONE "
        "source clearly SUPPORTS and ANOTHER DISTINCT source clearly REFUTES (with explicit numbers "
        "or facts from those sources).\n"
        'Output JSON ONLY:\n{"has_conflict": true|false, "atomic_claim": "...", "transcript_excerpt": "..."}\n\n'
        f"Event: {event_title} ({event_date})\n\nSources:\n{src_text}"
    )
    obj, _ = or_client.chat_json(
        model, [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=350
    )
    if (
        obj
        and obj.get("has_conflict") is True
        and isinstance(obj.get("atomic_claim"), str)
        and obj["atomic_claim"].strip()
    ):
        return obj
    return None


def _propose_unverifiable_variant(
    or_client: OpenRouterClient,
    model: str,
    atomic_claim: str,
    sources: list[dict[str, Any]],
) -> str | None:
    """Ask teacher for a specific, plausible sub-claim NOT covered by the remaining sources."""
    src_text = "\n\n".join(
        f"[{s['source_id']}] {s['title']}\n{s['content'][:1200]}" for s in sources
    )
    prompt = (
        "Given the remaining distractor/partial sources below, write ONE plausible specific "
        "spoken claim on the same general entity/topic whose key number, sub-metric, or date "
        "is NOT verified and NOT refuted anywhere in these sources.\n"
        'Output JSON ONLY: {"unverifiable_claim": "..."}\n\n'
        f"Original Claim Topic: {atomic_claim}\n\nSources:\n{src_text}"
    )
    obj, _ = or_client.chat_json(
        model, [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=250
    )
    if obj and isinstance(obj.get("unverifiable_claim"), str) and obj["unverifiable_claim"].strip():
        return obj["unverifiable_claim"].strip()
    return None


def _build_evidence_bundle(
    claim_queries: list[str],
    atomic_claim: str,
    transcript_norm_url: str,
    tavily: TavilyClient,
    firecrawl: FirecrawlClient,
    forbidden_urls: set[str],
    max_sources: int = 4,
) -> list[dict[str, Any]]:
    candidate_urls: list[tuple[str, str]] = []
    seen_norm: set[str] = set()
    queries = list(claim_queries[:2])
    if atomic_claim not in queries:
        queries.append(atomic_claim)

    for q in queries[:2]:
        results = tavily.search(
            q, max_results=6, exclude_domains=BLOCKED_DOMAINS, search_depth="basic"
        )
        for r in results:
            url = (r.get("url") or "").strip()
            if not url or url.lower().endswith(".pdf"):
                continue
            norm = normalize_url(url)
            if norm == transcript_norm_url or norm in forbidden_urls or norm in seen_norm:
                continue
            seen_norm.add(norm)
            candidate_urls.append((url, r.get("title") or ""))

    query_terms = re.findall(r"[A-Za-z0-9]{3,}", atomic_claim)
    sources: list[dict[str, Any]] = []
    used_domains: set[str] = set()

    for url, tav_title in candidate_urls:
        dom = _domain_of(url)
        if dom in used_domains and len(candidate_urls) > max_sources:
            continue
        scraped = firecrawl.scrape(url, min_chars=500)
        if not scraped:
            continue
        excerpt = extract_relevant_excerpt(scraped["markdown"], query_terms, max_chars=2100)
        if len(excerpt) < 250:
            continue
        used_domains.add(dom)
        sources.append(
            {
                "source_id": f"S{len(sources) + 1}",
                "title": scraped.get("title") or tav_title or dom,
                "url": scraped["url"],
                "normalized_url": scraped["normalized_url"],
                "published_date": scraped.get("published_date"),
                "content": excerpt,
            }
        )
        if len(sources) >= max_sources:
            break

    if len(sources) < 2:
        already = {s["normalized_url"] for s in sources}
        for url, tav_title in candidate_urls:
            if normalize_url(url) in already:
                continue
            scraped = firecrawl.scrape(url, min_chars=500)
            if not scraped:
                continue
            excerpt = extract_relevant_excerpt(scraped["markdown"], query_terms, max_chars=2100)
            if len(excerpt) < 250:
                continue
            sources.append(
                {
                    "source_id": f"S{len(sources) + 1}",
                    "title": scraped.get("title") or tav_title,
                    "url": scraped["url"],
                    "normalized_url": scraped["normalized_url"],
                    "published_date": scraped.get("published_date"),
                    "content": excerpt,
                }
            )
            if len(sources) >= max_sources:
                break

    return sources


def _consensus_ok(
    split: str,
    mode: str,
    gold: dict[str, Any],
    or_client: OpenRouterClient,
    verify_teacher: str,
    consensus_stats: dict[str, int],
    lock: threading.Lock,
    **kwargs: Any,
) -> bool:
    if split != "test":
        return True
    if mode == "live_triage":
        with lock:
            consensus_stats["triage_checked"] += 1
        sec = _teacher_triage(
            or_client,
            verify_teacher,
            kwargs["event"],
            kwargs["ctx"],
            kwargs["target"],
        )
        ok = bool(sec and sec.get("action") == gold.get("action"))
        if ok:
            with lock:
                consensus_stats["triage_agreed"] += 1
        return ok

    with lock:
        consensus_stats["verify_checked"] += 1
    sec = _teacher_verify(
        or_client,
        verify_teacher,
        kwargs["event_date"],
        kwargs["event_title"],
        kwargs["transcript_excerpt"],
        kwargs["atomic_claim"],
        kwargs["sources"],
    )
    ok = bool(sec and sec.get("verdict") == gold.get("verdict"))
    if ok:
        with lock:
            consensus_stats["verify_agreed"] += 1
    return ok


def _process_one_event(
    ev_file: Path,
    split: str,
    tavily: TavilyClient,
    firecrawl: FirecrawlClient,
    or_client: OpenRouterClient,
    primary_teacher: str,
    verify_teacher: str,
    max_triage_per_event: int,
    max_claims_per_event: int,
    forbidden_urls: set[str],
    consensus_stats: dict[str, int],
    lock: threading.Lock,
    seed: int,
) -> tuple[list[dict[str, Any]], set[str]]:
    event = json.loads(ev_file.read_text(encoding="utf-8"))
    event_id = event["event_id"]
    rng = random.Random(f"{seed}:{event_id}")
    windows = _select_triage_windows(event["turns"], max_triage_per_event, rng)

    triage_checks: list[dict[str, Any]] = []
    triage_skips: list[dict[str, Any]] = []

    for w_idx, (ctx, target) in enumerate(windows):
        gold_t = _teacher_triage(or_client, primary_teacher, event, ctx, target)
        if not gold_t:
            continue
        ex = {
            "id": f"{split}_{event_id}_tr_{w_idx:02d}",
            "mode": "live_triage",
            "split": split,
            "vertical": event["vertical"],
            "event_id": event_id,
            "event_date": event["event_date"],
            "event_title": event["event_title"],
            "context_turns": ctx,
            "target_turn": target,
            "gold": gold_t,
        }
        sc = score_triage_row(json.dumps(gold_t), ex)
        if not sc["strict_pass"] or sc["reward"] < 0.99:
            continue
        if not _consensus_ok(
            split,
            "live_triage",
            gold_t,
            or_client,
            verify_teacher,
            consensus_stats,
            lock,
            event=event,
            ctx=ctx,
            target=target,
        ):
            continue
        if gold_t["action"] == "CHECK":
            triage_checks.append(ex)
        else:
            triage_skips.append(ex)

    event_rows: list[dict[str, Any]] = triage_checks + triage_skips
    used_urls: set[str] = set()

    # Stage 2: Mode 2 verification bundles with balanced verdict generation
    natural_unverifiable = 0
    verify_idx = 0
    conflicting_added = 0

    for c_idx, triage_ex in enumerate(triage_checks[:max_claims_per_event]):
        claim_obj = triage_ex["gold"]["claims"][0]
        atomic_claim = claim_obj["atomic_claim"]
        transcript_excerpt = claim_obj["speaker_quote"]
        queries = claim_obj["search_queries"]

        sources = _build_evidence_bundle(
            queries,
            atomic_claim,
            event["normalized_url"],
            tavily,
            firecrawl,
            forbidden_urls=forbidden_urls,
            max_sources=4,
        )
        if len(sources) < 2:
            continue

        for s in sources:
            used_urls.add(s["normalized_url"])

        # 2a. Natural verification
        gold_v = _teacher_verify(
            or_client,
            primary_teacher,
            event["event_date"],
            event["event_title"],
            transcript_excerpt,
            atomic_claim,
            sources,
        )
        supported_claim_for_refute: str | None = None
        if gold_v:
            nat_verdict = gold_v.get("verdict")
            vex = {
                "id": f"{split}_{event_id}_vf_{verify_idx:02d}_nat",
                "mode": "live_verify",
                "split": split,
                "vertical": event["vertical"],
                "event_id": event_id,
                "event_date": event["event_date"],
                "event_title": event["event_title"],
                "transcript_excerpt": transcript_excerpt,
                "atomic_claim": atomic_claim,
                "sources": sources,
                "gold": gold_v,
            }
            sc_v = score_verify_row(json.dumps(gold_v), vex)
            allow_nat = nat_verdict != "UNVERIFIABLE" or natural_unverifiable < 2
            if sc_v["strict_pass_with_temporal"] and sc_v["reward"] >= 0.99 and allow_nat:
                if _consensus_ok(
                    split,
                    "live_verify",
                    gold_v,
                    or_client,
                    verify_teacher,
                    consensus_stats,
                    lock,
                    event_date=event["event_date"],
                    event_title=event["event_title"],
                    transcript_excerpt=transcript_excerpt,
                    atomic_claim=atomic_claim,
                    sources=sources,
                ):
                    event_rows.append(vex)
                    verify_idx += 1
                    if nat_verdict == "UNVERIFIABLE":
                        natural_unverifiable += 1
                    elif nat_verdict == "SUPPORTED":
                        supported_claim_for_refute = atomic_claim
                    elif nat_verdict == "CONFLICTING":
                        conflicting_added += 1

        # 2b. Grounded SUPPORTED anchor when natural spoken claim wasn't directly covered
        if supported_claim_for_refute is None:
            anc = _propose_supported_anchor(
                or_client, primary_teacher, event["event_title"], event["event_date"], sources
            )
            if anc:
                a_claim = anc["atomic_claim"].strip()
                a_exc = (anc.get("transcript_excerpt") or a_claim).strip()
                gold_sup = _teacher_verify(
                    or_client,
                    primary_teacher,
                    event["event_date"],
                    event["event_title"],
                    a_exc,
                    a_claim,
                    sources,
                )
                if gold_sup and gold_sup.get("verdict") == "SUPPORTED":
                    sex = {
                        "id": f"{split}_{event_id}_vf_{verify_idx:02d}_sup",
                        "mode": "live_verify",
                        "split": split,
                        "vertical": event["vertical"],
                        "event_id": event_id,
                        "event_date": event["event_date"],
                        "event_title": event["event_title"],
                        "transcript_excerpt": a_exc,
                        "atomic_claim": a_claim,
                        "sources": sources,
                        "gold": gold_sup,
                    }
                    sc_s = score_verify_row(json.dumps(gold_sup), sex)
                    if sc_s["strict_pass_with_temporal"] and sc_s["reward"] >= 0.99:
                        if _consensus_ok(
                            split,
                            "live_verify",
                            gold_sup,
                            or_client,
                            verify_teacher,
                            consensus_stats,
                            lock,
                            event_date=event["event_date"],
                            event_title=event["event_title"],
                            transcript_excerpt=a_exc,
                            atomic_claim=a_claim,
                            sources=sources,
                        ):
                            event_rows.append(sex)
                            verify_idx += 1
                            supported_claim_for_refute = a_claim

        # 2c. Grounded REFUTED / OUTDATED_CLAIM variant
        if supported_claim_for_refute:
            prefer_outdated = (c_idx % 2 == 1)
            var = _propose_refuted_variant(
                or_client,
                primary_teacher,
                supported_claim_for_refute,
                event["event_date"],
                sources,
                prefer_outdated=prefer_outdated,
            )
            if var:
                v_claim = var["variant_claim"].strip()
                v_exc = (var.get("variant_transcript_excerpt") or v_claim).strip()
                gold_ref = _teacher_verify(
                    or_client,
                    primary_teacher,
                    event["event_date"],
                    event["event_title"],
                    v_exc,
                    v_claim,
                    sources,
                )
                if gold_ref and gold_ref.get("verdict") == "REFUTED":
                    rex = {
                        "id": f"{split}_{event_id}_vf_{verify_idx:02d}_ref",
                        "mode": "live_verify",
                        "split": split,
                        "vertical": event["vertical"],
                        "event_id": event_id,
                        "event_date": event["event_date"],
                        "event_title": event["event_title"],
                        "transcript_excerpt": v_exc,
                        "atomic_claim": v_claim,
                        "sources": sources,
                        "gold": gold_ref,
                    }
                    sc_r = score_verify_row(json.dumps(gold_ref), rex)
                    if sc_r["strict_pass_with_temporal"] and sc_r["reward"] >= 0.99:
                        if _consensus_ok(
                            split,
                            "live_verify",
                            gold_ref,
                            or_client,
                            verify_teacher,
                            consensus_stats,
                            lock,
                            event_date=event["event_date"],
                            event_title=event["event_title"],
                            transcript_excerpt=v_exc,
                            atomic_claim=v_claim,
                            sources=sources,
                        ):
                            event_rows.append(rex)
                            verify_idx += 1

        # 2d. Genuine Multi-Source CONFLICTING mining
        if len(sources) >= 2 and conflicting_added < 8:
            c_prop = _propose_conflicting_claim(
                or_client, primary_teacher, event["event_title"], event["event_date"], sources
            )
            if c_prop:
                c_claim = c_prop["atomic_claim"].strip()
                c_exc = (c_prop.get("transcript_excerpt") or c_claim).strip()
                gold_c = _teacher_verify(
                    or_client,
                    primary_teacher,
                    event["event_date"],
                    event["event_title"],
                    c_exc,
                    c_claim,
                    sources,
                )
                if gold_c and gold_c.get("verdict") == "CONFLICTING":
                    cex = {
                        "id": f"{split}_{event_id}_vf_{verify_idx:02d}_cnf",
                        "mode": "live_verify",
                        "split": split,
                        "vertical": event["vertical"],
                        "event_id": event_id,
                        "event_date": event["event_date"],
                        "event_title": event["event_title"],
                        "transcript_excerpt": c_exc,
                        "atomic_claim": c_claim,
                        "sources": sources,
                        "gold": gold_c,
                    }
                    sc_c = score_verify_row(json.dumps(gold_c), cex)
                    if sc_c["strict_pass_with_temporal"] and sc_c["reward"] >= 0.99:
                        if _consensus_ok(
                            split,
                            "live_verify",
                            gold_c,
                            or_client,
                            verify_teacher,
                            consensus_stats,
                            lock,
                            event_date=event["event_date"],
                            event_title=event["event_title"],
                            transcript_excerpt=c_exc,
                            atomic_claim=c_claim,
                            sources=sources,
                        ):
                            event_rows.append(cex)
                            verify_idx += 1
                            conflicting_added += 1

        # 2e. Hard-negative UNVERIFIABLE (every other claim so UNVERIFIABLE matches SUPPORTED/REFUTED)
        if len(sources) >= 3 and (c_idx % 2 == 0):
            cited = set((gold_v or {}).get("supporting_source_ids", [])) | set(
                (gold_v or {}).get("refuting_source_ids", [])
            )
            kept = [s for s in sources if s["source_id"] not in cited]
            if len(kept) < 2:
                kept = sources[:2]
            remaining = [dict(s, source_id=f"S{i + 1}") for i, s in enumerate(kept)]
            unv_claim = _propose_unverifiable_variant(
                or_client, primary_teacher, atomic_claim, remaining
            )
            if unv_claim:
                gold_u = _teacher_verify(
                    or_client,
                    primary_teacher,
                    event["event_date"],
                    event["event_title"],
                    unv_claim,
                    unv_claim,
                    remaining,
                )
                if gold_u and gold_u.get("verdict") == "UNVERIFIABLE":
                    uex = {
                        "id": f"{split}_{event_id}_vf_{verify_idx:02d}_unv",
                        "mode": "live_verify",
                        "split": split,
                        "vertical": event["vertical"],
                        "event_id": event_id,
                        "event_date": event["event_date"],
                        "event_title": event["event_title"],
                        "transcript_excerpt": unv_claim,
                        "atomic_claim": unv_claim,
                        "sources": remaining,
                        "gold": gold_u,
                    }
                    sc_u = score_verify_row(json.dumps(gold_u), uex)
                    if sc_u["strict_pass_with_temporal"] and sc_u["reward"] >= 0.99:
                        if _consensus_ok(
                            split,
                            "live_verify",
                            gold_u,
                            or_client,
                            verify_teacher,
                            consensus_stats,
                            lock,
                            event_date=event["event_date"],
                            event_title=event["event_title"],
                            transcript_excerpt=unv_claim,
                            atomic_claim=unv_claim,
                            sources=remaining,
                        ):
                            event_rows.append(uex)
                            verify_idx += 1

    return event_rows, used_urls


def _rebalance_split(rows: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Keep CHECK/SKIP balanced (<=1.25x ratio) and cap oversized verify classes."""
    rng = random.Random(seed)
    triage = [r for r in rows if r["mode"] == "live_triage"]
    verify = [r for r in rows if r["mode"] == "live_verify"]

    checks = [r for r in triage if r["gold"]["action"] == "CHECK"]
    skips = [r for r in triage if r["gold"]["action"] == "SKIP"]
    if checks and skips:
        min_len = min(len(checks), len(skips))
        cap = int(min_len * 1.25) + 1
        if len(checks) > cap:
            rng.shuffle(checks)
            checks = checks[:cap]
        if len(skips) > cap:
            rng.shuffle(skips)
            skips = skips[:cap]
    triage_bal = checks + skips

    # Cap any verify verdict at 2x the smallest non-zero non-CONFLICTING class (avoid extreme skew)
    by_verdict: dict[str, list[dict[str, Any]]] = {}
    for r in verify:
        by_verdict.setdefault(r["gold"]["verdict"], []).append(r)
    core_counts = [
        len(by_verdict.get(v, []))
        for v in ("SUPPORTED", "REFUTED", "UNVERIFIABLE")
        if by_verdict.get(v)
    ]
    verify_bal: list[dict[str, Any]] = []
    if core_counts:
        v_cap = max(int(min(core_counts) * 1.6) + 2, 30)
        for v, items in by_verdict.items():
            if v != "CONFLICTING" and len(items) > v_cap:
                rng.shuffle(items)
                items = items[:v_cap]
            verify_bal.extend(items)
    else:
        verify_bal = verify

    combined = triage_bal + verify_bal
    combined.sort(key=lambda r: r["id"])
    return combined


def build_dataset(
    cache_dir: Path,
    out_dir: Path,
    stats_path: Path,
    primary_teacher: str,
    verify_teacher: str,
    max_triage_by_split: dict[str, int],
    max_claims_by_split: dict[str, int],
    max_workers: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    tavily = TavilyClient(cache_dir)
    firecrawl = FirecrawlClient(cache_dir)
    or_client = OpenRouterClient(cache_dir=cache_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    test_urls: set[str] = set()
    split_rows: dict[str, list[dict[str, Any]]] = {"test": [], "val": [], "train": []}
    consensus_stats = {
        "triage_checked": 0,
        "triage_agreed": 0,
        "verify_checked": 0,
        "verify_agreed": 0,
    }
    lock = threading.Lock()

    # CRITICAL: process test FIRST completely so test_urls is finalized before val and train!
    for split in ("test", "val", "train"):
        t_dir = cache_dir / "transcripts" / split
        if not t_dir.exists():
            continue
        event_files = sorted(t_dir.glob("*.json"))
        forbidden = set() if split == "test" else set(test_urls)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(
                    _process_one_event,
                    ev_file,
                    split,
                    tavily,
                    firecrawl,
                    or_client,
                    primary_teacher,
                    verify_teacher,
                    max_triage_by_split[split],
                    max_claims_by_split[split],
                    forbidden,
                    consensus_stats,
                    lock,
                    seed,
                )
                for ev_file in event_files
            ]
            for fut in as_completed(futs):
                ev_rows, ev_urls = fut.result()
                split_rows[split].extend(ev_rows)
                if split == "test":
                    test_urls.update(ev_urls)
                eid = ev_rows[0]["event_id"] if ev_rows else "empty"
                print(
                    f"[{split}] {eid}: +{len(ev_rows)} rows "
                    f"(llm_calls={or_client.calls}, cache_hits={or_client.cache_hits}, "
                    f"errors={or_client.errors}, cost=${or_client.total_cost_usd:.3f})",
                    flush=True,
                )

        split_rows[split] = _rebalance_split(split_rows[split], seed=seed)

    summary: dict[str, Any] = {
        "primary_teacher": primary_teacher,
        "verify_teacher": verify_teacher,
        "test_consensus": consensus_stats,
        "splits": {},
        "api_usage": {
            "tavily_api_calls": tavily.api_calls,
            "tavily_cache_hits": tavily.cache_hits,
            "firecrawl_api_calls": firecrawl.api_calls,
            "firecrawl_cache_hits": firecrawl.cache_hits,
            "openrouter": or_client.stats(),
        },
    }

    for split in ("train", "val", "test"):
        rows = split_rows[split]
        eval_path = out_dir / f"{split}_eval.jsonl"
        with eval_path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        if split in ("train", "val"):
            sft_path = out_dir / f"{split}_sft.jsonl"
            with sft_path.open("w", encoding="utf-8") as fh:
                for r in rows:
                    if r["mode"] == "live_triage":
                        msgs = build_triage_messages(
                            r["event_date"],
                            r["event_title"],
                            r["context_turns"],
                            r["target_turn"],
                        )
                    else:
                        msgs = build_verify_messages(
                            r["event_date"],
                            r["event_title"],
                            r["transcript_excerpt"],
                            r["atomic_claim"],
                            r["sources"],
                        )
                    msgs.append({"role": "assistant", "content": json.dumps(r["gold"], ensure_ascii=False)})
                    fh.write(
                        json.dumps({"id": r["id"], "mode": r["mode"], "messages": msgs}, ensure_ascii=False)
                        + "\n"
                    )

        triage_actions = Counter(
            r["gold"]["action"] for r in rows if r["mode"] == "live_triage"
        )
        verdicts = Counter(
            r["gold"]["verdict"] for r in rows if r["mode"] == "live_verify"
        )
        temporals = Counter(
            r["gold"]["temporal_status"] for r in rows if r["mode"] == "live_verify"
        )
        summary["splits"][split] = {
            "total_rows": len(rows),
            "live_triage": dict(triage_actions),
            "live_verify": dict(verdicts),
            "temporal_status": dict(temporals),
        }

    stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LiveClaim dataset splits with deterministic verification.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true", help="Build pilot dataset into data/pilot")
    group.add_argument("--full", action="store_true", help="Build full dataset into data/v1")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data_cache",
    )
    parser.add_argument("--primary-teacher", default=DEFAULT_PRIMARY_TEACHER)
    parser.add_argument("--verify-teacher", default=DEFAULT_VERIFY_TEACHER)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tag = "pilot" if args.pilot else "v1"
    base_dir = Path(__file__).resolve().parents[1]
    out_dir = base_dir / "data" / tag
    stats_path = base_dir / "artifacts" / f"{tag}_dataset_stats.json"

    if args.pilot:
        max_triage = {"train": 6, "val": 6, "test": 6}
        max_claims = {"train": 3, "val": 3, "test": 3}
    else:
        max_triage = {"train": 24, "val": 18, "test": 18}
        max_claims = {"train": 10, "val": 8, "test": 9}

    summary = build_dataset(
        cache_dir=args.cache_dir,
        out_dir=out_dir,
        stats_path=stats_path,
        primary_teacher=args.primary_teacher,
        verify_teacher=args.verify_teacher,
        max_triage_by_split=max_triage,
        max_claims_by_split=max_claims,
        max_workers=args.max_workers,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
