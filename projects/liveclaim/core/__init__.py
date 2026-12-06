"""Core LiveClaim strict-JSON schema and deterministic verifier."""

from projects.liveclaim.core.schema import (
    build_triage_messages,
    build_verify_messages,
    parse_json_output,
    validate_triage_payload,
    validate_verify_payload,
)
from projects.liveclaim.core.verifier import (
    aggregate_scores,
    is_byte_exact_substring,
    score_row,
    score_triage_row,
    score_verify_row,
)

__all__ = [
    "aggregate_scores",
    "build_triage_messages",
    "build_verify_messages",
    "is_byte_exact_substring",
    "parse_json_output",
    "score_row",
    "score_triage_row",
    "score_verify_row",
    "validate_triage_payload",
    "validate_verify_payload",
]
