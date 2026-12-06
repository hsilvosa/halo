"""Real-time spoken claim triage and byte-exact live fact verification entrypoint.

Thin backward-compatible facade and CLI over `projects.liveclaim.streaming`:
  - `streaming/config.py`      — default paths and tiered domain lists
  - `streaming/clients.py`     — pure-stdlib HTTP clients (vLLM, Tavily, Firecrawl, White Circle)
  - `streaming/retrieval.py`   — domain dedup, freshness, causal anti-leakage cutoff, query hygiene
  - `streaming/whisper_asr.py` — OpenAI Whisper multipart ASR, turn grouping, ffmpeg prep
  - `streaming/pipeline.py`    — Mode-1 triage -> retrieval -> Mode-2 verify -> White Circle orchestration
  - `streaming/server.py`      — local HTTP UI, design gallery, writeup, and Whisper API server
"""

from __future__ import annotations

import argparse
import json
import urllib.request  # Kept at module scope for backward-compatible monkeypatching
from pathlib import Path
from typing import Any

from projects.liveclaim.streaming import clients as _clients
from projects.liveclaim.streaming import pipeline as _pipeline
from projects.liveclaim.streaming import retrieval as _retrieval
from projects.liveclaim.streaming import server as _server
from projects.liveclaim.streaming import whisper_asr as _whisper
from projects.liveclaim.streaming.config import (
    AUTHORITATIVE_DOMAINS,
    BLOCKED_DOMAINS,
    DEFAULT_TRACE_PATH,
    DEFAULT_VIDEO_TRACE_PATH,
    DEMO_UI_PATH,
    PRIMARY_DATA_DOMAINS,
    SPACE_DIR,
    WEB_DIR,
    WHISPER_EXTENSIONS,
    WIRE_AND_RESEARCH_DOMAINS,
)

# Client helpers (exposed for tests and scripts)
_load_dotenv = _clients.load_dotenv
_post_json = _clients.post_json
_call_vllm_chat = _clients.call_vllm_chat
_tavily_search = _clients.tavily_search
_firecrawl_scrape = _clients.firecrawl_scrape
_whitecircle_check = _clients.whitecircle_check

# Retrieval helpers (exposed for tests and scripts)
_url_matches_domain = _retrieval.url_matches_domain
_root_domain = _retrieval.root_domain
_strip_speaker_attribution = _retrieval.strip_speaker_attribution
_extract_relevant_excerpt = _retrieval.extract_relevant_excerpt
_extract_iso_date = _retrieval.extract_iso_date
_causal_cutoff_date = _retrieval.causal_cutoff_date
_is_post_event_or_recap = _retrieval.is_post_event_or_recap
_is_future_pledge_or_goal = _retrieval.is_future_pledge_or_goal
_is_spanish_text = _retrieval.is_spanish_text
_is_stale_for_event = _retrieval.is_stale_for_event
_build_retrieval_queries = _retrieval.build_retrieval_queries

# Whisper helpers
_infer_audio_content_type = _whisper.infer_audio_content_type
_format_mm_ss = _whisper.format_mm_ss
_build_whisper_multipart_body = _whisper.build_whisper_multipart_body
group_whisper_segments_to_turns = _whisper.group_whisper_segments_to_turns
prepare_audio_for_whisper = _whisper.prepare_audio_for_whisper

# Pipeline / UI helpers
_load_turns_input = _pipeline.load_turns_input
replay_trace_cli = _pipeline.replay_trace_cli
serve_ui = _server.serve_ui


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
    return _retrieval.retrieve_claim_sources(
        queries,
        tavily_key,
        firecrawl_key,
        claim_text=claim_text,
        event_date=event_date,
        allow_same_day_official=allow_same_day_official,
        max_urls=max_urls,
        max_chars_per_source=max_chars_per_source,
        search_fn=_tavily_search,
        scrape_fn=_firecrawl_scrape,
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
) -> dict[str, Any]:
    return _pipeline.run_turn_pipeline(
        turn=turn,
        context_turns=context_turns,
        event_title=event_title,
        event_date=event_date,
        vllm_base=vllm_base,
        model_name=model_name,
        tavily_key=tavily_key,
        firecrawl_key=firecrawl_key,
        wc_key=wc_key,
        wc_env_id=wc_env_id,
        wc_region=wc_region,
        allow_same_day_official=allow_same_day_official,
        chat_fn=_call_vllm_chat,
        retrieve_fn=_retrieve_claim_sources,
        wc_fn=_whitecircle_check,
    )


def transcribe_audio_whisper(
    audio_bytes: bytes,
    filename: str,
    openai_key: str,
    *,
    language: str | None = None,
    model: str = "whisper-1",
    timeout_s: float = 90.0,
) -> tuple[dict[str, Any], float]:
    return _whisper.transcribe_audio_whisper(
        audio_bytes,
        filename,
        openai_key,
        language=language,
        model=model,
        timeout_s=timeout_s,
        urlopen_fn=urllib.request.urlopen,
    )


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
    return _pipeline.process_transcribed_audio(
        audio_bytes,
        filename,
        speaker=speaker,
        event_title=event_title,
        event_date=event_date,
        language=language,
        offset_s=offset_s,
        context_turns=context_turns,
        env=env,
        api_base=api_base,
        model_name=model_name,
        transcribe_fn=transcribe_audio_whisper,
        pipeline_fn=run_turn_pipeline,
    )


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


__all__ = [
    "AUTHORITATIVE_DOMAINS",
    "BLOCKED_DOMAINS",
    "DEFAULT_TRACE_PATH",
    "DEFAULT_VIDEO_TRACE_PATH",
    "DEMO_UI_PATH",
    "PRIMARY_DATA_DOMAINS",
    "SPACE_DIR",
    "WEB_DIR",
    "WHISPER_EXTENSIONS",
    "WIRE_AND_RESEARCH_DOMAINS",
    "group_whisper_segments_to_turns",
    "main",
    "prepare_audio_for_whisper",
    "process_transcribed_audio",
    "replay_trace_cli",
    "run_turn_pipeline",
    "serve_ui",
    "transcribe_audio_whisper",
]

if __name__ == "__main__":
    main()
