"""Build grounded, verifier-gated LiveClaim datasets (Modes 1 & 2) from scraped transcripts."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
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
from projects.liveclaim.schema import (
    SKIP_REASONS,
    build_triage_messages,
    build_verify_messages,
)
from projects.liveclaim.verifier import score_triage_row, score_verify_row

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
    # Normalize smart quotes/dashes and whitespace on both sides to find span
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
    # Fallback: collapse whitespace in regex over original text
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
    step = 600
    best_score = -1
    best_start = 0
    for start in range(0, max(1, len(clean) - max_chars + 1), step):
        window = clean[start : start + max_chars].lower()
        score = sum(window.count(term) for term in terms)
        if score > best_score:
            best_score = score
            best_start = start

    snippet = clean[best_start : best_start + max_chars]
    # Trim cleanly on line boundary without breaking internal substrings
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
        if len(turn["text"]) < 45 or len(turn["text"]) > 1400:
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

    windows: list[tuple[list[dict[str, str]], dict[str, str]]] = []
    for idx in chosen:
        ctx = turns[max(0, idx - 3) : idx]
        windows.append((ctx, turns[idx]))
    return windows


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
    obj, _ = or_client.chat_json(model, msgs, temperature=0.0, max_tokens=900)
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
    obj, _ = or_client.chat_json(model, msgs, temperature=0.0, max_tokens=1100)
    if obj is None:
        return None
    return _align_verify_quotes(obj, sources)


def _propose_refuted_variant(
    or_client: OpenRouterClient,
    model: str,
    atomic_claim: str,
    event_date: str,
    sources: list[dict[str, Any]],
) -> dict[str, str] | None:
    """Ask teacher to create a realistic spoken misstatement or outdated claim contradicted by sources."""
    src_text = "\n\n".join(
        f"[{s['source_id']}] ({s.get('published_date') or 'unknown'}) {s['title']}\n{s['content'][:1600]}"
        for s in sources
    )
    prompt = (
        "Given the real verified claim and retrieved web sources below, write ONE realistic "
        "spoken factual misstatement or outdated-figure variant that a speaker could say in "
        "an interview/debate, which is CLEARLY REFUTED by a verbatim quote in the sources "
        "(e.g., wrong number/percentage/year, inverted direction, or citing a superseded older "
        "figure as current).\n"
        "Output JSON ONLY:\n"
        '{"variant_claim":"...", "variant_transcript_excerpt":"...", "expected_temporal_status":"CURRENT"|"OUTDATED_CLAIM"}\n\n'
        f"Event Date: {event_date}\n"
        f"Original Claim: {atomic_claim}\n\n"
        f"Sources:\n{src_text}"
    )
    obj, _ = or_client.chat_json(
        model, [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=400
    )
    if obj and isinstance(obj.get("variant_claim"), str) and obj["variant_claim"].strip():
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
    max_sources: int = 3,
) -> list[dict[str, Any]]:
    candidate_urls: list[tuple[str, str]] = []
    seen_norm: set[str] = set()
    queries = list(claim_queries[:2])
    if atomic_claim not in queries:
        queries.append(atomic_claim)

    for q in queries[:2]:
        results = tavily.search(
            q, max_results=5, exclude_domains=BLOCKED_DOMAINS, search_depth="basic"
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

    # First pass: prefer distinct domains for multi-source diversity
    for url, tav_title in candidate_urls:
        dom = _domain_of(url)
        if dom in used_domains and len(candidate_urls) > max_sources:
            continue
        scraped = firecrawl.scrape(url, min_chars=500)
        if not scraped:
            continue
        excerpt = extract_relevant_excerpt(scraped["markdown"], query_terms, max_chars=2200)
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

    # Second pass if fewer than 2 sources found
    if len(sources) < 2:
        already = {s["normalized_url"] for s in sources}
        for url, tav_title in candidate_urls:
            if normalize_url(url) in already:
                continue
            scraped = firecrawl.scrape(url, min_chars=500)
            if not scraped:
                continue
            excerpt = extract_relevant_excerpt(scraped["markdown"], query_terms, max_chars=2200)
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


def build_dataset(
    cache_dir: Path,
    out_dir: Path,
    stats_path: Path,
    primary_teacher: str,
    verify_teacher: str,
    max_triage_per_event: int = 8,
    max_claims_per_event: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    tavily = TavilyClient(cache_dir)
    firecrawl = FirecrawlClient(cache_dir)
    or_client = OpenRouterClient(cache_dir=cache_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    # CRITICAL: process test FIRST so test_urls is strictly excluded from val and train!
    test_urls: set[str] = set()
    split_rows: dict[str, list[dict[str, Any]]] = {"test": [], "val": [], "train": []}
    consensus_stats: dict[str, Any] = {
        "triage_checked": 0,
        "triage_agreed": 0,
        "verify_checked": 0,
        "verify_agreed": 0,
    }

    for split in ("test", "val", "train"):
        t_dir = cache_dir / "transcripts" / split
        if not t_dir.exists():
            continue
        event_files = sorted(t_dir.glob("*.json"))
        for ev_file in event_files:
            event = json.loads(ev_file.read_text(encoding="utf-8"))
            event_id = event["event_id"]
            windows = _select_triage_windows(event["turns"], max_triage_per_event, rng)

            triage_checks: list[tuple[dict[str, str], dict[str, Any]]] = []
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

                if split == "test":
                    consensus_stats["triage_checked"] += 1
                    second_t = _teacher_triage(or_client, verify_teacher, event, ctx, target)
                    if not second_t or second_t.get("action") != gold_t.get("action"):
                        continue
                    consensus_stats["triage_agreed"] += 1

                if gold_t["action"] == "CHECK":
                    triage_checks.append((target, ex))
                else:
                    triage_skips.append(ex)

            # Balance CHECK vs SKIP per event
            for _, ex in triage_checks:
                split_rows[split].append(ex)
            for ex in triage_skips:
                split_rows[split].append(ex)

            # Stage 2: Mode 2 verification bundles for verified CHECK claims
            verify_count = 0
            for _, triage_ex in triage_checks:
                if verify_count >= max_claims_per_event:
                    break
                claim_obj = triage_ex["gold"]["claims"][0]
                atomic_claim = claim_obj["atomic_claim"]
                transcript_excerpt = claim_obj["speaker_quote"]
                queries = claim_obj["search_queries"]

                forbidden = set() if split == "test" else test_urls
                sources = _build_evidence_bundle(
                    queries,
                    atomic_claim,
                    event["normalized_url"],
                    tavily,
                    firecrawl,
                    forbidden_urls=forbidden,
                    max_sources=3,
                )
                if len(sources) < 2:
                    continue

                if split == "test":
                    for s in sources:
                        test_urls.add(s["normalized_url"])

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
                if gold_v:
                    vex = {
                        "id": f"{split}_{event_id}_vf_{verify_count:02d}_nat",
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
                    if sc_v["strict_pass_with_temporal"] and sc_v["reward"] >= 0.99:
                        keep = True
                        if split == "test":
                            consensus_stats["verify_checked"] += 1
                            sec_v = _teacher_verify(
                                or_client,
                                verify_teacher,
                                event["event_date"],
                                event["event_title"],
                                transcript_excerpt,
                                atomic_claim,
                                sources,
                            )
                            if not sec_v or sec_v.get("verdict") != gold_v.get("verdict"):
                                keep = False
                            else:
                                consensus_stats["verify_agreed"] += 1
                        if keep:
                            split_rows[split].append(vex)
                            verify_count += 1

                # 2b. Grounded REFUTED / OUTDATED_CLAIM variant over the SAME real Firecrawl bundle
                if gold_v and gold_v.get("verdict") == "SUPPORTED" and verify_count < max_claims_per_event + 2:
                    var = _propose_refuted_variant(
                        or_client, primary_teacher, atomic_claim, event["event_date"], sources
                    )
                    if var:
                        v_claim = var["variant_claim"]
                        v_excerpt = var.get("variant_transcript_excerpt") or v_claim
                        gold_ref = _teacher_verify(
                            or_client,
                            primary_teacher,
                            event["event_date"],
                            event["event_title"],
                            v_excerpt,
                            v_claim,
                            sources,
                        )
                        if gold_ref and gold_ref.get("verdict") == "REFUTED":
                            rex = {
                                "id": f"{split}_{event_id}_vf_{verify_count:02d}_ref",
                                "mode": "live_verify",
                                "split": split,
                                "vertical": event["vertical"],
                                "event_id": event_id,
                                "event_date": event["event_date"],
                                "event_title": event["event_title"],
                                "transcript_excerpt": v_excerpt,
                                "atomic_claim": v_claim,
                                "sources": sources,
                                "gold": gold_ref,
                            }
                            sc_r = score_verify_row(json.dumps(gold_ref), rex)
                            if sc_r["strict_pass_with_temporal"] and sc_r["reward"] >= 0.99:
                                keep = True
                                if split == "test":
                                    consensus_stats["verify_checked"] += 1
                                    sec_r = _teacher_verify(
                                        or_client,
                                        verify_teacher,
                                        event["event_date"],
                                        event["event_title"],
                                        v_excerpt,
                                        v_claim,
                                        sources,
                                    )
                                    if not sec_r or sec_r.get("verdict") != "REFUTED":
                                        keep = False
                                    else:
                                        consensus_stats["verify_agreed"] += 1
                                if keep:
                                    split_rows[split].append(rex)
                                    verify_count += 1

                # 2c. Grounded UNVERIFIABLE negative (drop supporting/refuting sources or ask uncovered sub-metric)
                if gold_v and len(sources) >= 3 and verify_count < max_claims_per_event + 3:
                    cited = set(gold_v.get("supporting_source_ids", [])) | set(
                        gold_v.get("refuting_source_ids", [])
                    )
                    remaining = [
                        dict(s, source_id=f"S{i+1}")
                        for i, s in enumerate(
                            [s for s in sources if s["source_id"] not in cited] or sources[:2]
                        )
                    ]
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
                                "id": f"{split}_{event_id}_vf_{verify_count:02d}_unv",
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
                                keep = True
                                if split == "test":
                                    consensus_stats["verify_checked"] += 1
                                    sec_u = _teacher_verify(
                                        or_client,
                                        verify_teacher,
                                        event["event_date"],
                                        event["event_title"],
                                        unv_claim,
                                        unv_claim,
                                        remaining,
                                    )
                                    if not sec_u or sec_u.get("verdict") != "UNVERIFIABLE":
                                        keep = False
                                    else:
                                        consensus_stats["verify_agreed"] += 1
                                if keep:
                                    split_rows[split].append(uex)
                                    verify_count += 1

    # Write eval & SFT JSONLs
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
                    fh.write(json.dumps({"id": r["id"], "mode": r["mode"], "messages": msgs}, ensure_ascii=False) + "\n")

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
    parser.add_argument("--max-triage-per-event", type=int, default=8)
    parser.add_argument("--max-claims-per-event", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    tag = "pilot" if args.pilot else "v1"
    base_dir = Path(__file__).resolve().parents[1]
    out_dir = base_dir / "data" / tag
    stats_path = base_dir / "artifacts" / f"{tag}_dataset_stats.json"

    summary = build_dataset(
        cache_dir=args.cache_dir,
        out_dir=out_dir,
        stats_path=stats_path,
        primary_teacher=args.primary_teacher,
        verify_teacher=args.verify_teacher,
        max_triage_per_event=args.max_triage_per_event if not args.pilot else 6,
        max_claims_per_event=args.max_claims_per_event if not args.pilot else 3,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
