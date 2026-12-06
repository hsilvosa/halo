"""Core Mode-1 triage -> retrieval -> Mode-2 verify -> White Circle turn pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from projects.liveclaim.core.schema import (
    build_triage_messages,
    build_verify_messages,
    parse_json_output,
    validate_triage_payload,
    validate_verify_payload,
)
from projects.liveclaim.core.verifier import is_byte_exact_substring
from projects.liveclaim.data_pipeline.sanitize_v1_and_rebuild_sft import clean_ws
from projects.liveclaim.streaming.clients import call_vllm_chat, load_dotenv, whitecircle_check
from projects.liveclaim.streaming.retrieval import (
    build_retrieval_queries,
    is_future_pledge_or_goal,
    retrieve_claim_sources,
    strip_speaker_attribution,
)
from projects.liveclaim.streaming.whisper_asr import (
    format_mm_ss,
    group_whisper_segments_to_turns,
    transcribe_audio_whisper,
)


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
    *,
    chat_fn: Callable[..., tuple[str, float]] | None = None,
    retrieve_fn: Callable[..., list[dict[str, Any]]] | None = None,
    wc_fn: Callable[..., tuple[bool | None, list[str], float]] | None = None,
) -> dict[str, Any]:
    """Run Mode 1 triage -> live Tavily+Firecrawl retrieval -> Mode 2 verification -> WC check."""
    do_chat = chat_fn or call_vllm_chat
    do_retrieve = retrieve_fn or retrieve_claim_sources
    do_wc = wc_fn or whitecircle_check

    t_start = time.perf_counter()
    triage_msgs = build_triage_messages(event_date, event_title, context_turns, turn)
    triage_raw, triage_ms = do_chat(vllm_base, model_name, triage_msgs)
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
        norm_claim = strip_speaker_attribution(raw_claim)
        if is_future_pledge_or_goal(norm_claim, speaker_quote):
            filtered_pledges.append(norm_claim)
            continue
        if norm_claim != raw_claim:
            claim_obj = {**claim_obj, "raw_atomic_claim": raw_claim, "atomic_claim": norm_claim}
        raw_queries = list(claim_obj.get("search_queries") or [norm_claim])
        queries = build_retrieval_queries(
            norm_claim,
            speaker_quote,
            str(claim_obj.get("speaker") or turn.get("speaker") or ""),
            raw_queries,
            event_date,
        )
        t_ret0 = time.perf_counter()
        sources = do_retrieve(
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
        verify_raw, v_ms = do_chat(vllm_base, model_name, verify_msgs, seed=42 + c_idx)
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
            wc_flagged, wc_policies, w_ms = do_wc(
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


def load_turns_input(path: Path) -> tuple[str, str, list[dict[str, Any]]]:
    """Load spoken turns from a .jsonl file or colon-delimited transcript text file."""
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
    transcribe_fn: Callable[..., tuple[dict[str, Any], float]] | None = None,
    pipeline_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Transcribe audio with OpenAI Whisper and optionally run LiveClaim verification."""
    do_transcribe = transcribe_fn or transcribe_audio_whisper
    do_pipeline = pipeline_fn or run_turn_pipeline

    cfg = env if env is not None else load_dotenv()
    openai_key = cfg.get("OPENAI_API_KEY", "").strip()
    whisper_data, whisper_ms = do_transcribe(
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
                "timestamp": format_mm_ss(offset_s),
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
            res = do_pipeline(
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
