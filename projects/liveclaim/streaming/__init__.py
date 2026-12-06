"""LiveClaim real-time streaming fact-checking package."""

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
from projects.liveclaim.streaming.pipeline import (
    load_turns_input,
    process_transcribed_audio,
    replay_trace_cli,
    run_turn_pipeline,
)
from projects.liveclaim.streaming.retrieval import (
    build_retrieval_queries,
    causal_cutoff_date,
    extract_iso_date,
    extract_relevant_excerpt,
    is_future_pledge_or_goal,
    is_post_event_or_recap,
    is_spanish_text,
    is_stale_for_event,
    retrieve_claim_sources,
    root_domain,
    strip_speaker_attribution,
    url_matches_domain,
)
from projects.liveclaim.streaming.server import serve_ui
from projects.liveclaim.streaming.whisper_asr import (
    group_whisper_segments_to_turns,
    prepare_audio_for_whisper,
    transcribe_audio_whisper,
)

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
    "build_retrieval_queries",
    "causal_cutoff_date",
    "extract_iso_date",
    "extract_relevant_excerpt",
    "group_whisper_segments_to_turns",
    "is_future_pledge_or_goal",
    "is_post_event_or_recap",
    "is_spanish_text",
    "is_stale_for_event",
    "load_turns_input",
    "prepare_audio_for_whisper",
    "process_transcribed_audio",
    "replay_trace_cli",
    "retrieve_claim_sources",
    "root_domain",
    "run_turn_pipeline",
    "serve_ui",
    "strip_speaker_attribution",
    "transcribe_audio_whisper",
    "url_matches_domain",
]
