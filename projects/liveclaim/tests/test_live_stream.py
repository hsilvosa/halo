"""Unit tests for the LiveClaim real-time streaming pipeline."""

from __future__ import annotations

import json

import pytest

from projects.liveclaim import live_stream


def test_skip_turn_short_circuits_retrieval(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"tavily": 0, "firecrawl": 0}

    def fake_vllm(vllm_base, model_name, messages, **kwargs):
        return (
            json.dumps(
                {
                    "mode": "live_triage",
                    "action": "SKIP",
                    "skip_reason": "banter_or_greeting",
                    "claims": [],
                }
            ),
            12.5,
        )

    def fail_retrieve(*args, **kwargs):
        calls["tavily"] += 1
        return []

    monkeypatch.setattr(live_stream, "_call_vllm_chat", fake_vllm)
    monkeypatch.setattr(live_stream, "_retrieve_claim_sources", fail_retrieve)

    res = live_stream.run_turn_pipeline(
        turn={"timestamp": "00:01", "speaker": "Host", "text": "Welcome back everyone."},
        context_turns=[],
        event_title="Test Show",
        event_date="2025-01-10",
        vllm_base="http://127.0.0.1:8000/v1",
        model_name="liveclaim-smpo",
        tavily_key="tvly-test",
        firecrawl_key="fc-test",
    )
    assert res["action"] == "SKIP"
    assert res["triage_valid"] is True
    assert res["verifications"] == []
    assert calls["tavily"] == 0


def test_check_turn_verifies_byte_exact_quote_and_whitecircle(monkeypatch: pytest.MonkeyPatch) -> None:
    exact_quote = "Data center revenue reached $3.86 billion in Q4 2024, up 69% year over year."
    source_text = f"In its quarterly filing, AMD reported that {exact_quote} Gross margin expanded."
    turn_text = "In Q4 2024 our data center revenue grew 69% year over year to $3.86 billion."

    responses = [
        json.dumps(
            {
                "mode": "live_triage",
                "action": "CHECK",
                "skip_reason": None,
                "claims": [
                    {
                        "claim_id": "c1",
                        "speaker": "CEO",
                        "speaker_quote": "data center revenue grew 69% year over year to $3.86 billion.",
                        "atomic_claim": "AMD Q4 2024 data center revenue was $3.86 billion (+69% YoY).",
                        "search_queries": ["AMD Q4 2024 data center revenue $3.86 billion"],
                    }
                ],
            }
        ),
        json.dumps(
            {
                "mode": "live_verify",
                "verdict": "SUPPORTED",
                "temporal_status": "CURRENT",
                "supporting_source_ids": ["S1"],
                "refuting_source_ids": [],
                "evidence": [{"source_id": "S1", "stance": "SUPPORTS", "quote": exact_quote}],
                "concise_correction": None,
            }
        ),
    ]

    def fake_vllm(vllm_base, model_name, messages, **kwargs):
        return responses.pop(0), 25.0

    def fake_retrieve(queries, tavily_key, firecrawl_key, **kwargs):
        return [
            {
                "source_id": "S1",
                "title": "AMD Q4 Press Release",
                "url": "https://example.com/amd-q4",
                "published_date": "2025-02-04",
                "content": source_text,
                "retrieval_backend": "firecrawl",
            }
        ]

    def fake_wc(user_content, assistant_content, session_id, wc_key, wc_env_id, wc_region="us"):
        return False, [], 15.0

    monkeypatch.setattr(live_stream, "_call_vllm_chat", fake_vllm)
    monkeypatch.setattr(live_stream, "_retrieve_claim_sources", fake_retrieve)
    monkeypatch.setattr(live_stream, "_whitecircle_check", fake_wc)

    res = live_stream.run_turn_pipeline(
        turn={"timestamp": "01:12", "speaker": "CEO", "text": turn_text},
        context_turns=[],
        event_title="AMD Earnings",
        event_date="2025-02-04",
        vllm_base="http://127.0.0.1:8000/v1",
        model_name="liveclaim-smpo",
        tavily_key="tvly-test",
        firecrawl_key="fc-test",
        wc_key="wc-test",
        wc_env_id="env-test",
    )
    assert res["action"] == "CHECK"
    assert len(res["verifications"]) == 1
    v = res["verifications"][0]
    assert v["verify_valid"] is True
    assert v["all_quotes_byte_exact"] is True
    assert v["verified_quote_count"] == 1
    assert v["whitecircle_flagged"] is False


def test_paraphrased_quote_caught_by_deterministic_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    source_text = "Official BEA release states real GDP increased at an annual rate of 2.3 percent."
    paraphrased = "Official BEA release says real GDP grew at a 2.3% annual pace."

    responses = [
        json.dumps(
            {
                "mode": "live_triage",
                "action": "CHECK",
                "skip_reason": None,
                "claims": [
                    {
                        "claim_id": "c1",
                        "speaker": "Panelist",
                        "speaker_quote": "real GDP grew 2.3 percent",
                        "atomic_claim": "US real GDP grew 2.3 percent annualized.",
                        "search_queries": ["BEA real GDP 2.3 percent"],
                    }
                ],
            }
        ),
        json.dumps(
            {
                "mode": "live_verify",
                "verdict": "SUPPORTED",
                "temporal_status": "CURRENT",
                "supporting_source_ids": ["S1"],
                "refuting_source_ids": [],
                "evidence": [{"source_id": "S1", "stance": "SUPPORTS", "quote": paraphrased}],
                "concise_correction": None,
            }
        ),
    ]

    monkeypatch.setattr(live_stream, "_call_vllm_chat", lambda *a, **kw: (responses.pop(0), 10.0))
    monkeypatch.setattr(
        live_stream,
        "_retrieve_claim_sources",
        lambda *a, **kw: [
            {
                "source_id": "S1",
                "title": "BEA GDP",
                "url": "https://example.com/bea",
                "published_date": "2025-01-30",
                "content": source_text,
                "retrieval_backend": "firecrawl",
            }
        ],
    )

    res = live_stream.run_turn_pipeline(
        turn={"timestamp": "02:00", "speaker": "Panelist", "text": "Last quarter real GDP grew 2.3 percent."},
        context_turns=[],
        event_title="Macro Panel",
        event_date="2025-02-01",
        vllm_base="http://127.0.0.1:8000/v1",
        model_name="liveclaim-smpo",
        tavily_key="tvly-test",
        firecrawl_key="fc-test",
    )
    v = res["verifications"][0]
    assert v["all_quotes_byte_exact"] is False
    assert v["verified_quote_count"] == 0
    assert v["total_quote_count"] == 1
