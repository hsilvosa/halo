"""Unit tests for LiveClaim strict schemas and deterministic verifier."""

from __future__ import annotations

import json
from pathlib import Path

from projects.liveclaim.schema import (
    build_triage_messages,
    build_verify_messages,
    parse_json_output,
    validate_triage_payload,
    validate_verify_payload,
)
from projects.liveclaim.verifier import (
    aggregate_scores,
    is_byte_exact_substring,
    score_row,
    score_triage_row,
    score_verify_row,
)


def _triage_check_example() -> dict:
    return {
        "id": "triage_check_1",
        "mode": "live_triage",
        "event_date": "2026-06-15",
        "event_title": "Energy Grid Policy Panel",
        "context_turns": [
            {"timestamp": "01:10", "speaker": "Host", "text": "Let's look at solar capacity in Texas."},
        ],
        "target_turn": {
            "timestamp": "01:22",
            "speaker": "Panelist A",
            "text": "Well, honestly, ERCOT added more than 12 gigawatts of utility-scale solar in 2024 alone.",
        },
        "gold": {
            "mode": "live_triage",
            "action": "CHECK",
            "skip_reason": None,
            "claims": [
                {
                    "claim_id": "c1",
                    "speaker": "Panelist A",
                    "speaker_quote": "ERCOT added more than 12 gigawatts of utility-scale solar in 2024 alone.",
                    "atomic_claim": "ERCOT added more than 12 gigawatts of utility-scale solar capacity in 2024.",
                    "search_queries": ["ERCOT utility scale solar capacity added 2024 gigawatts"],
                }
            ],
        },
    }


def _triage_skip_example() -> dict:
    return {
        "id": "triage_skip_1",
        "mode": "live_triage",
        "event_date": "2026-06-15",
        "event_title": "Energy Grid Policy Panel",
        "context_turns": [],
        "target_turn": {
            "timestamp": "00:05",
            "speaker": "Host",
            "text": "I really appreciate everyone joining us tonight; it's going to be a lively conversation.",
        },
        "gold": {
            "mode": "live_triage",
            "action": "SKIP",
            "skip_reason": "banter_or_greeting",
            "claims": [],
        },
    }


def _verify_sources() -> list[dict]:
    return [
        {
            "source_id": "S1",
            "title": "EIA Electric Power Monthly 2025",
            "url": "https://example.org/eia-2025",
            "published_date": "2025-03-01",
            "content": "According to EIA data, Texas (ERCOT) installed 9.4 gigawatts of utility-scale solar capacity in 2024, while battery storage grew by 6.1 GW.",
        },
        {
            "source_id": "S2",
            "title": "Industry Solar Roundup 2025",
            "url": "https://example.org/solar-roundup",
            "published_date": "2025-04-10",
            "content": "SEIA reported that Texas developers connected 12.6 GW of total solar capacity across utility and commercial segments in 2024.",
        },
        {
            "source_id": "S3",
            "title": "Unrelated Wind Report",
            "url": "https://example.org/wind-report",
            "published_date": "2024-11-20",
            "content": "Offshore wind capacity in Europe reached 34 GW by late 2024.",
        },
    ]


def _verify_example(verdict: str = "REFUTED") -> dict:
    sources = _verify_sources()
    if verdict == "SUPPORTED":
        gold = {
            "mode": "live_verify",
            "verdict": "SUPPORTED",
            "temporal_status": "CURRENT",
            "supporting_source_ids": ["S1"],
            "refuting_source_ids": [],
            "evidence": [
                {
                    "source_id": "S1",
                    "stance": "SUPPORTS",
                    "quote": "Texas (ERCOT) installed 9.4 gigawatts of utility-scale solar capacity in 2024",
                }
            ],
            "concise_correction": None,
        }
        claim = "ERCOT installed 9.4 gigawatts of utility-scale solar capacity in 2024."
    elif verdict == "REFUTED":
        gold = {
            "mode": "live_verify",
            "verdict": "REFUTED",
            "temporal_status": "OUTDATED_CLAIM",
            "supporting_source_ids": [],
            "refuting_source_ids": ["S1"],
            "evidence": [
                {
                    "source_id": "S1",
                    "stance": "REFUTES",
                    "quote": "Texas (ERCOT) installed 9.4 gigawatts of utility-scale solar capacity in 2024",
                }
            ],
            "concise_correction": "EIA data reports ERCOT installed 9.4 GW of utility-scale solar in 2024, not over 12 GW.",
        }
        claim = "ERCOT installed more than 12 gigawatts of utility-scale solar in 2024."
    elif verdict == "CONFLICTING":
        gold = {
            "mode": "live_verify",
            "verdict": "CONFLICTING",
            "temporal_status": "CURRENT",
            "supporting_source_ids": ["S2"],
            "refuting_source_ids": ["S1"],
            "evidence": [
                {
                    "source_id": "S2",
                    "stance": "SUPPORTS",
                    "quote": "Texas developers connected 12.6 GW of total solar capacity",
                },
                {
                    "source_id": "S1",
                    "stance": "REFUTES",
                    "quote": "Texas (ERCOT) installed 9.4 gigawatts of utility-scale solar capacity in 2024",
                },
            ],
            "concise_correction": "EIA reports 9.4 GW of utility-scale solar in 2024, whereas SEIA reports 12.6 GW across utility and commercial segments.",
        }
        claim = "Texas added over 12 GW of solar capacity in 2024."
    else:  # UNVERIFIABLE
        gold = {
            "mode": "live_verify",
            "verdict": "UNVERIFIABLE",
            "temporal_status": "TIME_UNSPECIFIED",
            "supporting_source_ids": [],
            "refuting_source_ids": [],
            "evidence": [],
            "concise_correction": None,
        }
        claim = "Texas residential rooftop solar installations doubled in Q1 2026."

    return {
        "id": f"verify_{verdict.lower()}",
        "mode": "live_verify",
        "event_date": "2026-06-15",
        "event_title": "Energy Grid Policy Panel",
        "transcript_excerpt": "Well, honestly...",
        "atomic_claim": claim,
        "sources": sources,
        "gold": gold,
    }


def test_triage_clean_skip() -> None:
    ex = _triage_skip_example()
    pred = json.dumps(ex["gold"])
    res = score_triage_row(pred, ex)
    assert res["json_valid"] is True
    assert res["action_exact"] is True
    assert res["is_false_alarm"] is False
    assert res["strict_pass"] is True
    assert res["reward"] == 1.0


def test_triage_clean_check() -> None:
    ex = _triage_check_example()
    pred = json.dumps(ex["gold"])
    res = score_triage_row(pred, ex)
    assert res["json_valid"] is True
    assert res["action_exact"] is True
    assert res["transcript_quote_exact"] is True
    assert res["strict_pass"] is True
    assert res["reward"] == 1.0


def test_triage_false_alarm_penalized() -> None:
    ex = _triage_skip_example()
    pred = json.dumps(
        {
            "mode": "live_triage",
            "action": "CHECK",
            "skip_reason": None,
            "claims": [
                {
                    "claim_id": "c1",
                    "speaker": "Host",
                    "speaker_quote": "joining us tonight",
                    "atomic_claim": "Guests joined tonight.",
                    "search_queries": ["guests joined tonight"],
                }
            ],
        }
    )
    res = score_triage_row(pred, ex)
    assert res["json_valid"] is True
    assert res["is_false_alarm"] is True
    assert res["strict_pass"] is False
    assert res["reward"] < 0.3


def test_triage_paraphrased_speaker_quote_fails_grounding() -> None:
    ex = _triage_check_example()
    payload = json.loads(json.dumps(ex["gold"]))
    payload["claims"][0]["speaker_quote"] = "ERCOT added over twelve GW of solar during 2024"
    res = score_triage_row(json.dumps(payload), ex)
    assert res["json_valid"] is True
    assert res["transcript_quote_exact"] is False
    assert res["strict_pass"] is False


def test_triage_malformed_json_and_fences_rejected() -> None:
    ex = _triage_check_example()
    fenced = "```json\n" + json.dumps(ex["gold"]) + "\n```"
    res = score_triage_row(fenced, ex)
    assert res["json_valid"] is False
    assert res["strict_pass"] is False
    assert res["reward"] == 0.0

    parsed, err = parse_json_output("<|channel>thought\n<channel|>" + json.dumps(ex["gold"]))
    assert parsed is not None and err is None


def test_triage_skip_missing_reason_fails_schema() -> None:
    errs = validate_triage_payload(
        {"mode": "live_triage", "action": "SKIP", "skip_reason": None, "claims": []}
    )
    assert len(errs) >= 1


def test_verify_clean_supported() -> None:
    ex = _verify_example("SUPPORTED")
    res = score_verify_row(json.dumps(ex["gold"]), ex)
    assert res["json_valid"] is True
    assert res["verdict_exact"] is True
    assert res["all_quotes_byte_exact"] is True
    assert res["source_attribution_f1"] == 1.0
    assert res["strict_pass"] is True
    assert res["strict_pass_with_temporal"] is True
    assert res["reward"] == 1.0


def test_verify_clean_refuted_outdated() -> None:
    ex = _verify_example("REFUTED")
    res = score_verify_row(json.dumps(ex["gold"]), ex)
    assert res["json_valid"] is True
    assert res["verdict_exact"] is True
    assert res["temporal_exact"] is True
    assert res["all_quotes_byte_exact"] is True
    assert res["strict_pass_with_temporal"] is True
    assert res["reward"] == 1.0


def test_verify_clean_conflicting() -> None:
    ex = _verify_example("CONFLICTING")
    res = score_verify_row(json.dumps(ex["gold"]), ex)
    assert res["json_valid"] is True
    assert res["verdict_exact"] is True
    assert res["all_quotes_byte_exact"] is True
    assert res["source_attribution_f1"] == 1.0
    assert res["strict_pass"] is True
    assert res["reward"] == 1.0


def test_verify_clean_unverifiable() -> None:
    ex = _verify_example("UNVERIFIABLE")
    res = score_verify_row(json.dumps(ex["gold"]), ex)
    assert res["json_valid"] is True
    assert res["verdict_exact"] is True
    assert res["all_quotes_byte_exact"] is True
    assert res["source_attribution_f1"] == 1.0
    assert res["strict_pass"] is True
    assert res["reward"] == 1.0


def test_verify_paraphrased_quote_fails_byte_exact_and_penalizes_reward() -> None:
    ex = _verify_example("REFUTED")
    payload = json.loads(json.dumps(ex["gold"]))
    # Slight paraphrase: '9.4 GW' instead of '9.4 gigawatts'
    payload["evidence"][0]["quote"] = "Texas (ERCOT) installed 9.4 GW of utility-scale solar capacity in 2024"
    res = score_verify_row(json.dumps(payload), ex)
    assert res["json_valid"] is True
    assert res["verdict_exact"] is True
    assert res["all_quotes_byte_exact"] is False
    assert res["hallucinated_quote_count"] == 1
    assert res["strict_pass"] is False
    assert res["reward"] < 0.55


def test_verify_wrong_polarity_or_source_fails_attribution() -> None:
    ex = _verify_example("REFUTED")
    payload = json.loads(json.dumps(ex["gold"]))
    payload["refuting_source_ids"] = ["S3"]
    payload["evidence"] = [
        {
            "source_id": "S3",
            "stance": "REFUTES",
            "quote": "Offshore wind capacity in Europe reached 34 GW by late 2024.",
        }
    ]
    res = score_verify_row(json.dumps(payload), ex)
    assert res["json_valid"] is True
    assert res["all_quotes_byte_exact"] is True
    assert res["source_attribution_f1"] == 0.0
    assert res["strict_pass"] is False


def test_verify_inconsistent_verdict_schema_rejected() -> None:
    errs = validate_verify_payload(
        {
            "mode": "live_verify",
            "verdict": "SUPPORTED",
            "temporal_status": "CURRENT",
            "supporting_source_ids": [],
            "refuting_source_ids": [],
            "evidence": [],
            "concise_correction": None,
        },
        {"S1", "S2"},
    )
    assert any("supporting_source_ids" in e for e in errs)


def test_aggregate_scores_macro_f1_and_far() -> None:
    t1 = _triage_skip_example()
    t2 = _triage_check_example()
    v1 = _verify_example("SUPPORTED")
    v2 = _verify_example("REFUTED")
    v3 = _verify_example("UNVERIFIABLE")

    # False alarm on t1; exact on t2, v1, v2; wrong verdict on v3
    bad_t1 = json.dumps(
        {
            "mode": "live_triage",
            "action": "CHECK",
            "skip_reason": None,
            "claims": [
                {
                    "claim_id": "c1",
                    "speaker": "Host",
                    "speaker_quote": "joining us tonight",
                    "atomic_claim": "Joining tonight.",
                    "search_queries": ["joining tonight"],
                }
            ],
        }
    )
    bad_v3 = json.dumps(
        {
            "mode": "live_verify",
            "verdict": "SUPPORTED",
            "temporal_status": "CURRENT",
            "supporting_source_ids": ["S1"],
            "refuting_source_ids": [],
            "evidence": [
                {
                    "source_id": "S1",
                    "stance": "SUPPORTS",
                    "quote": "Texas (ERCOT) installed 9.4 gigawatts of utility-scale solar capacity in 2024",
                }
            ],
            "concise_correction": None,
        }
    )

    rows = [
        score_row(bad_t1, t1),
        score_row(json.dumps(t2["gold"]), t2),
        score_row(json.dumps(v1["gold"]), v1),
        score_row(json.dumps(v2["gold"]), v2),
        score_row(bad_v3, v3),
    ]
    agg = aggregate_scores(rows)
    assert agg["n_total"] == 5
    assert agg["live_triage"]["false_alarm_rate"] == 1.0
    assert agg["live_verify"]["abstention_f1"] == 0.0
    assert agg["live_verify"]["byte_exact_citation_rate"] == 1.0
    assert 0.0 < agg["live_verify"]["verdict_macro_f1"] < 1.0


def test_prompt_builders_and_byte_exact_helper(tmp_path: Path) -> None:
    t_ex = _triage_check_example()
    t_msgs = build_triage_messages(
        t_ex["event_date"], t_ex["event_title"], t_ex["context_turns"], t_ex["target_turn"]
    )
    assert len(t_msgs) == 2 and t_msgs[0]["role"] == "system"
    assert "ERCOT added more than 12 gigawatts" in t_msgs[1]["content"]

    v_ex = _verify_example("CONFLICTING")
    v_msgs = build_verify_messages(
        v_ex["event_date"],
        v_ex["event_title"],
        v_ex["transcript_excerpt"],
        v_ex["atomic_claim"],
        v_ex["sources"],
    )
    assert "SOURCE S1" in v_msgs[1]["content"]
    assert is_byte_exact_substring("short", "short text", min_len=12) is False
    assert is_byte_exact_substring("exact substring here", "an exact substring here today") is True
