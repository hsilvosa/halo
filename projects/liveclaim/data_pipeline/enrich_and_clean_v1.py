"""Zero-Firecrawl enrichment and boilerplate deduplication for LiveClaim v1.

Reuses the already-scraped Firecrawl source bundles in data/v1/ without calling
Firecrawl or Tavily APIs. Removes operator/footer boilerplate, enforces strict
8-gram Jaccard < 0.45 between test and train/val, mines multi-source CONFLICTING
bundles within each split's event source pool, and enriches OUTDATED_CLAIM rows.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from projects.liveclaim.eval.audit_dataset import _jaccard, _ngrams, _prompt_char_length, _row_claim_texts
from projects.liveclaim.data_pipeline.build_dataset import (
    _propose_conflicting_claim,
    _teacher_verify,
)
from projects.liveclaim.data_pipeline.clients import (
    DEFAULT_PRIMARY_TEACHER,
    DEFAULT_VERIFY_TEACHER,
    OpenRouterClient,
    normalize_url,
)
from projects.liveclaim.core.schema import build_triage_messages, build_verify_messages
from projects.liveclaim.core.verifier import score_verify_row

_BOILERPLATE_SUBSTRINGS = (
    "good day, and welcome to",
    "thank you for standing by",
    "listen-only mode",
    "turn the conference over",
    "concludes today's conference",
    "transcripts are machine and human generated",
    "all lines have been placed on mute",
    "operator instructions",
    "please stand by",
    "a reminder, this conference is being recorded",
    "would like to turn the call over",
    "forward-looking statements",
    "may contain forward-looking",
)

_TEMPORAL_CUE_RE = re.compile(
    r"(\b202[0-6]\b|\bQ[1-4]\b|prior year|previous|formerly|revised|earlier|last year|fiscal)",
    re.IGNORECASE,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _is_boilerplate_triage(row: dict[str, Any]) -> bool:
    if row["mode"] != "live_triage":
        return False
    txt = (row["target_turn"].get("text") or "").lower()
    return any(b in txt for b in _BOILERPLATE_SUBSTRINGS)


def _dedup_and_filter_splits(
    splits: dict[str, list[dict[str, Any]]],
    max_tokens_est: int = 4800,
    jaccard_thresh: float = 0.45,
) -> dict[str, list[dict[str, Any]]]:
    cleaned: dict[str, list[dict[str, Any]]] = {}
    for sp, rows in splits.items():
        kept: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for r in rows:
            if r["id"] in seen_ids:
                continue
            if _is_boilerplate_triage(r):
                continue
            if int(_prompt_char_length(r) / 3.8) > max_tokens_est:
                continue
            seen_ids.add(r["id"])
            kept.append(r)
        cleaned[sp] = kept

    # Deduplicate any test<->train or test<->val 8-gram collisions
    test_grams = [
        (r["id"], _ngrams(txt, 8))
        for r in cleaned["test"]
        for txt in _row_claim_texts(r)
        if txt.strip()
    ]
    for sp in ("train", "val"):
        filtered: list[dict[str, Any]] = []
        for r in cleaned[sp]:
            collide = False
            for txt in _row_claim_texts(r):
                if not txt.strip():
                    continue
                g = _ngrams(txt, 8)
                for _, tg in test_grams:
                    if _jaccard(g, tg) >= jaccard_thresh:
                        collide = True
                        break
                if collide:
                    break
            if not collide:
                filtered.append(r)
        cleaned[sp] = filtered

    # Also drop duplicate claims within same split
    for sp in ("test", "val", "train"):
        deduped: list[dict[str, Any]] = []
        seen_claim_keys: set[str] = set()
        for r in cleaned[sp]:
            if r["mode"] == "live_verify":
                key = re.sub(r"\W+", " ", r["atomic_claim"].lower()).strip()
            else:
                key = re.sub(r"\W+", " ", r["target_turn"]["text"].lower()).strip()[:140]
            if key in seen_claim_keys:
                continue
            seen_claim_keys.add(key)
            deduped.append(r)
        cleaned[sp] = deduped

    return cleaned


def _collect_event_source_pools(
    rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    pools: dict[str, dict[str, dict[str, Any]]] = {}
    meta: dict[str, dict[str, str]] = {}
    for r in rows:
        if r["mode"] != "live_verify":
            continue
        eid = r["event_id"]
        meta[eid] = {
            "event_date": r["event_date"],
            "event_title": r["event_title"],
            "vertical": r["vertical"],
        }
        pool = pools.setdefault(eid, {})
        for s in r.get("sources", []):
            nu = normalize_url(s["url"])
            if nu not in pool:
                pool[nu] = {
                    "title": s.get("title", ""),
                    "url": s["url"],
                    "normalized_url": nu,
                    "published_date": s.get("published_date"),
                    "content": s["content"],
                }
    out: dict[str, list[dict[str, Any]]] = {}
    for eid, d in pools.items():
        items = list(d.values())
        for it in items:
            it["_meta"] = meta[eid]
        out[eid] = items
    return out


def _make_diverse_bundles(
    pool_items: list[dict[str, Any]], max_bundles: int, rng: random.Random
) -> list[list[dict[str, Any]]]:
    if len(pool_items) < 2:
        return []
    bundles: list[list[dict[str, Any]]] = []
    # Sort to expose distinct domains and published dates
    items = list(pool_items)
    rng.shuffle(items)
    if len(items) <= 4:
        bundles.append(
            [
                {
                    "source_id": f"S{i + 1}",
                    "title": s["title"],
                    "url": s["url"],
                    "normalized_url": s["normalized_url"],
                    "published_date": s["published_date"],
                    "content": s["content"],
                }
                for i, s in enumerate(items)
            ]
        )
        return bundles

    seen_sets: set[tuple[str, ...]] = set()
    for start in range(min(max_bundles * 2, len(items) * 2)):
        chosen: list[dict[str, Any]] = []
        used_doms: set[str] = set()
        rotated = items[start % len(items) :] + items[: start % len(items)]
        # Prefer diverse domains first
        for s in rotated:
            dom = urlparse(s["url"]).netloc.lower().lstrip("www.")
            if dom not in used_doms:
                chosen.append(s)
                used_doms.add(dom)
            if len(chosen) == 4:
                break
        if len(chosen) < 4:
            for s in rotated:
                if s not in chosen:
                    chosen.append(s)
                if len(chosen) == 4:
                    break
        sig = tuple(sorted(s["normalized_url"] for s in chosen))
        if sig in seen_sets or len(chosen) < 2:
            continue
        seen_sets.add(sig)
        bundles.append(
            [
                {
                    "source_id": f"S{i + 1}",
                    "title": s["title"],
                    "url": s["url"],
                    "normalized_url": s["normalized_url"],
                    "published_date": s["published_date"],
                    "content": s["content"],
                }
                for i, s in enumerate(chosen)
            ]
        )
        if len(bundles) >= max_bundles:
            break
    return bundles


def _propose_outdated_claim_only(
    or_client: OpenRouterClient,
    model: str,
    event_date: str,
    event_title: str,
    atomic_claim: str,
    sources: list[dict[str, Any]],
) -> dict[str, str] | None:
    src_text = "\n\n".join(
        f"[{s['source_id']}] ({s.get('published_date') or 'unknown'}) {s['title']}\n{s['content'][:1600]}"
        for s in sources
    )
    prompt = (
        "Write ONE realistic spoken claim that a speaker in an interview/briefing on Event Date "
        "could state as CURRENT, which actually cites an OLDER, SUPERSEDED, or PRIOR-PERIOD "
        "number/status (clearly contradicted by a newer/current verbatim quote in the sources).\n"
        "Avoid mentioning the word 'currently' artificially if natural phrasing already implies present tense; "
        "make sure the claim specifies the entity/metric clearly so a verifier marks it "
        'verdict="REFUTED" and temporal_status="OUTDATED_CLAIM".\n'
        'Output JSON ONLY: {"variant_claim":"...", "variant_transcript_excerpt":"..."}\n\n'
        f"Event: {event_title} (Event Date: {event_date})\n"
        f"Seed Topic: {atomic_claim}\n\nSources:\n{src_text}"
    )
    obj, _ = or_client.chat_json(
        model, [{"role": "user", "content": prompt}], temperature=0.2, max_tokens=400
    )
    if obj and isinstance(obj.get("variant_claim"), str) and obj["variant_claim"].strip():
        return obj
    return None


def enrich_split(
    split: str,
    rows: list[dict[str, Any]],
    or_client: OpenRouterClient,
    primary_teacher: str,
    verify_teacher: str,
    conflict_target: int,
    outdated_target: int,
    max_workers: int = 8,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(f"enrich:{seed}:{split}")
    existing_conflicts = sum(
        1 for r in rows if r["mode"] == "live_verify" and r["gold"]["verdict"] == "CONFLICTING"
    )
    existing_outdated = sum(
        1
        for r in rows
        if r["mode"] == "live_verify" and r["gold"]["temporal_status"] == "OUTDATED_CLAIM"
    )

    pools = _collect_event_source_pools(rows)
    tasks_conflict: list[tuple[str, dict[str, str], int, list[dict[str, Any]]]] = []
    max_bundles_per_event = 10 if split == "test" else 8
    for eid, items in sorted(pools.items()):
        meta = items[0]["_meta"]
        bundles = _make_diverse_bundles(items, max_bundles=max_bundles_per_event, rng=rng)
        for b_idx, b in enumerate(bundles):
            tasks_conflict.append((eid, meta, b_idx, b))
    rng.shuffle(tasks_conflict)

    new_conflicts: list[dict[str, Any]] = []
    needed_c = max(0, conflict_target - existing_conflicts)

    def _run_conflict(item: tuple[str, dict[str, str], int, list[dict[str, Any]]]) -> dict[str, Any] | None:
        eid, meta, b_idx, bundle = item
        prop = _propose_conflicting_claim(
            or_client, primary_teacher, meta["event_title"], meta["event_date"], bundle
        )
        if not prop:
            return None
        claim = prop["atomic_claim"].strip()
        exc = (prop.get("transcript_excerpt") or claim).strip()
        gold_c = _teacher_verify(
            or_client,
            primary_teacher,
            meta["event_date"],
            meta["event_title"],
            exc,
            claim,
            bundle,
        )
        if not gold_c or gold_c.get("verdict") != "CONFLICTING":
            return None
        row = {
            "id": f"{split}_{eid}_enr_cnf_{b_idx:02d}",
            "mode": "live_verify",
            "split": split,
            "vertical": meta["vertical"],
            "event_id": eid,
            "event_date": meta["event_date"],
            "event_title": meta["event_title"],
            "transcript_excerpt": exc,
            "atomic_claim": claim,
            "sources": bundle,
            "gold": gold_c,
        }
        sc = score_verify_row(json.dumps(gold_c), row)
        if not sc["strict_pass_with_temporal"] or sc["reward"] < 0.99:
            return None
        if split == "test":
            sec = _teacher_verify(
                or_client,
                verify_teacher,
                meta["event_date"],
                meta["event_title"],
                exc,
                claim,
                bundle,
            )
            if not sec or sec.get("verdict") != "CONFLICTING":
                return None
        return row

    if needed_c > 0 and tasks_conflict:
        # Process in waves so we stop early once target is reached
        wave_size = max_workers * 3
        for start in range(0, len(tasks_conflict), wave_size):
            if len(new_conflicts) >= needed_c:
                break
            batch = tasks_conflict[start : start + wave_size]
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_run_conflict, t) for t in batch]
                for fut in as_completed(futs):
                    res = fut.result()
                    if res is not None:
                        new_conflicts.append(res)
            print(
                f"[{split}] conflict wave: +{len(new_conflicts)}/{needed_c} "
                f"(calls={or_client.calls}, errors={or_client.errors})",
                flush=True,
            )

    # Enrich OUTDATED_CLAIM rows
    needed_o = max(0, outdated_target - existing_outdated)
    sup_candidates = [
        r
        for r in rows
        if r["mode"] == "live_verify"
        and r["gold"]["verdict"] == "SUPPORTED"
        and any(_TEMPORAL_CUE_RE.search(s["content"]) for s in r["sources"])
    ]
    rng.shuffle(sup_candidates)
    new_outdated: list[dict[str, Any]] = []

    def _run_outdated(idx_row: tuple[int, dict[str, Any]]) -> dict[str, Any] | None:
        idx, base_r = idx_row
        prop = _propose_outdated_claim_only(
            or_client,
            primary_teacher,
            base_r["event_date"],
            base_r["event_title"],
            base_r["atomic_claim"],
            base_r["sources"],
        )
        if not prop:
            return None
        claim = prop["variant_claim"].strip()
        exc = (prop.get("variant_transcript_excerpt") or claim).strip()
        gold_o = _teacher_verify(
            or_client,
            primary_teacher,
            base_r["event_date"],
            base_r["event_title"],
            exc,
            claim,
            base_r["sources"],
        )
        if (
            not gold_o
            or gold_o.get("verdict") != "REFUTED"
            or gold_o.get("temporal_status") != "OUTDATED_CLAIM"
        ):
            return None
        row = {
            "id": f"{split}_{base_r['event_id']}_enr_out_{idx:02d}",
            "mode": "live_verify",
            "split": split,
            "vertical": base_r["vertical"],
            "event_id": base_r["event_id"],
            "event_date": base_r["event_date"],
            "event_title": base_r["event_title"],
            "transcript_excerpt": exc,
            "atomic_claim": claim,
            "sources": base_r["sources"],
            "gold": gold_o,
        }
        sc = score_verify_row(json.dumps(gold_o), row)
        if not sc["strict_pass_with_temporal"] or sc["reward"] < 0.99:
            return None
        if split == "test":
            sec = _teacher_verify(
                or_client,
                verify_teacher,
                base_r["event_date"],
                base_r["event_title"],
                exc,
                claim,
                base_r["sources"],
            )
            if not sec or sec.get("verdict") != "REFUTED":
                return None
        return row

    if needed_o > 0 and sup_candidates:
        cands = list(enumerate(sup_candidates[: needed_o * 3]))
        wave_size = max_workers * 3
        for start in range(0, len(cands), wave_size):
            if len(new_outdated) >= needed_o:
                break
            batch = cands[start : start + wave_size]
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_run_outdated, t) for t in batch]
                for fut in as_completed(futs):
                    res = fut.result()
                    if res is not None:
                        new_outdated.append(res)
            print(
                f"[{split}] outdated wave: +{len(new_outdated)}/{needed_o} "
                f"(calls={or_client.calls}, errors={or_client.errors})",
                flush=True,
            )

    return rows + new_conflicts[:needed_c] + new_outdated[:needed_o]


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean boilerplate and enrich CONFLICTING/OUTDATED_CLAIM in data/v1.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "v1",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data_cache",
    )
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "v1_dataset_stats.json",
    )
    parser.add_argument("--primary-teacher", default=DEFAULT_PRIMARY_TEACHER)
    parser.add_argument("--verify-teacher", default=DEFAULT_VERIFY_TEACHER)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    splits = {sp: _load_jsonl(args.data_dir / f"{sp}_eval.jsonl") for sp in ("test", "val", "train")}
    splits = _dedup_and_filter_splits(splits)

    or_client = OpenRouterClient(cache_dir=args.cache_dir)
    targets = {
        "test": (30, 16),
        "val": (20, 12),
        "train": (110, 55),
    }

    for sp in ("test", "val", "train"):
        c_tgt, o_tgt = targets[sp]
        splits[sp] = enrich_split(
            split=sp,
            rows=splits[sp],
            or_client=or_client,
            primary_teacher=args.primary_teacher,
            verify_teacher=args.verify_teacher,
            conflict_target=c_tgt,
            outdated_target=o_tgt,
            max_workers=args.max_workers,
            seed=args.seed,
        )

    # Final cross-split dedup pass after enrichment
    splits = _dedup_and_filter_splits(splits)

    summary: dict[str, Any] = {
        "primary_teacher": args.primary_teacher,
        "verify_teacher": args.verify_teacher,
        "splits": {},
        "enrichment_llm_usage": or_client.stats(),
    }

    for sp in ("train", "val", "test"):
        rows = sorted(splits[sp], key=lambda r: r["id"])
        with (args.data_dir / f"{sp}_eval.jsonl").open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

        if sp in ("train", "val"):
            with (args.data_dir / f"{sp}_sft.jsonl").open("w", encoding="utf-8") as fh:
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
                    msgs.append(
                        {"role": "assistant", "content": json.dumps(r["gold"], ensure_ascii=False)}
                    )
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
        summary["splits"][sp] = {
            "total_rows": len(rows),
            "live_triage": dict(triage_actions),
            "live_verify": dict(verdicts),
            "temporal_status": dict(temporals),
        }

    args.stats_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
