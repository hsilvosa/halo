"""Unit tests for RewindCast deterministic verifier and schema contract."""

from __future__ import annotations

import json

from projects.rewindcast.core.schema import build_forecast_messages, extract_answer_text
from projects.rewindcast.core.verifier import aggregate_scores, safe_eval_python_calc, score_row

SAMPLE_ROW = {
    "id": "rc_test_001",
    "question": "Will the Federal Reserve hold rates steady at its September 2026 meeting?",
    "resolution_criteria": "Resolves YES if the FOMC target range is unchanged.",
    "as_of_date": "2026-09-01",
    "expected_close_date": "2026-09-16",
    "domain": "macro_fed",
    "outcome": 1,
    "p_market_as_of": 0.62,
    "sources": [
        {
            "source_id": "S1",
            "title": "Fed officials signal patience ahead of September meeting",
            "url": "https://example.com/fed-sep",
            "text": "Several Federal Reserve governors stated inflation progress has stalled near 2.8 percent and signaled a pause in rate cuts.",
        },
        {
            "source_id": "S2",
            "title": "Labor market cools modestly in August",
            "url": "https://example.com/jobs-aug",
            "text": "Nonfarm payrolls slowed to 118,000 in August while unemployment held steady at 4.2 percent.",
        },
    ],
}


def test_perfect_grounded_forecast():
    out = json.dumps(
        {
            "base_rate": 0.50,
            "probability": 0.68,
            "direction": "YES",
            "confidence_band": "moderate",
            "evidence": [
                {
                    "source_id": "S1",
                    "stance": "PRO_YES",
                    "quote": "inflation progress has stalled near 2.8 percent and signaled a pause in rate cuts.",
                },
                {
                    "source_id": "S2",
                    "stance": "PRO_NO",
                    "quote": "Nonfarm payrolls slowed to 118,000 in August",
                },
            ],
            "python_calc": "base = 0.50; odds = (base / (1 - base)) * 2.125; p = round(odds / (1 + odds), 4)",
            "key_drivers": ["Stalled disinflation near 2.8%", "Stable 4.2% unemployment avoids emergency cut"],
            "uncertainty_note": "A sharp downside surprise in the final CPI print before September 16 could still trigger a 25 bps cut.",
        }
    )
    sc = score_row(out, SAMPLE_ROW)
    assert sc["json_valid"]
    assert sc["schema_valid"]
    assert sc["all_quotes_exact"]
    assert sc["python_calc_matches_p"]
    assert sc["strict_grounded_pass"]
    assert sc["direction_correct"]
    assert abs(sc["brier_score"] - (0.68 - 1.0) ** 2) < 1e-5


def test_inkling_special_tokens_extraction():
    raw = "<|message_model|><|content_thinking|>Let me analyze.<|end_message|><|message_model|><|content_text|>{\"a\": 1}<|end_message|><|content_model_end_sampling|>"
    assert extract_answer_text(raw) == '{"a": 1}'


def test_python_calc_blocks_unsafe_code():
    ok, _, err = safe_eval_python_calc("__import__('os').system('echo hi'); p = 0.5")
    assert not ok
    assert "disallowed" in err


def test_fabricated_quote_fails_strict():
    out = json.dumps(
        {
            "base_rate": 0.50,
            "probability": 0.68,
            "direction": "YES",
            "confidence_band": "moderate",
            "evidence": [
                {
                    "source_id": "S1",
                    "stance": "PRO_YES",
                    "quote": "Federal Reserve already voted unanimously to keep rates unchanged today.",
                }
            ],
            "python_calc": "p = 0.68",
            "key_drivers": ["Hawkish tone", "Sticky CPI"],
            "uncertainty_note": "Final data release remains pending.",
        }
    )
    sc = score_row(out, SAMPLE_ROW)
    assert sc["json_valid"]
    assert sc["schema_valid"]
    assert not sc["all_quotes_exact"]
    assert not sc["strict_grounded_pass"]


def test_messages_and_aggregate():
    msgs = build_forecast_messages(SAMPLE_ROW)
    assert len(msgs) == 2
    assert "2026-09-01" in msgs[1]["content"]
    agg = aggregate_scores([score_row("not json", SAMPLE_ROW)])
    assert agg["brier_score"] == 0.25
    assert agg["strict_grounded_pass_rate"] == 0.0
