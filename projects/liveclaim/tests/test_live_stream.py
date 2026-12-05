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


def test_group_whisper_segments_splits_on_gap_and_duration() -> None:
    segments = [
        {"start": 0.0, "end": 4.0, "text": "Good afternoon everyone."},
        {"start": 4.4, "end": 9.0, "text": "Our Q4 GDP grew 2.3 percent."},
        {"start": 12.5, "end": 16.0, "text": "Unemployment stayed at 4.1 percent."},
        {"start": 16.5, "end": 32.0, "text": "Core PCE rose 2.8 percent over twelve months."},
    ]
    turns = live_stream.group_whisper_segments_to_turns(
        segments,
        speaker="Chair Powell",
        max_turn_s=15.0,
        gap_s=2.0,
        offset_s=10.0,
    )
    assert len(turns) == 3
    assert turns[0]["timestamp"] == "00:10"
    assert turns[0]["start_s"] == 10.0
    assert turns[0]["end_s"] == 19.0
    assert turns[0]["speaker"] == "Chair Powell"
    assert "Good afternoon everyone. Our Q4 GDP grew 2.3 percent." == turns[0]["text"]
    assert turns[1]["start_s"] == 22.5
    assert turns[2]["start_s"] == 26.5


def test_transcribe_audio_whisper_builds_multipart_and_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeResp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps(
                {
                    "text": "GDP rose 2.3 percent.",
                    "language": "english",
                    "duration": 4.2,
                    "segments": [{"start": 0.0, "end": 4.2, "text": "GDP rose 2.3 percent."}],
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout=90.0):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["ctype"] = req.get_header("Content-type")
        captured["body"] = req.data
        return FakeResp()

    monkeypatch.setattr(live_stream.urllib.request, "urlopen", fake_urlopen)
    data, lat_ms = live_stream.transcribe_audio_whisper(b"RIFFWAVE", "clip.wav", "test_openai_token", language="en")
    assert captured["url"] == "https://api.openai.com/v1/audio/transcriptions"
    assert captured["auth"] == "Bearer test_openai_token"
    assert str(captured["ctype"]).startswith("multipart/form-data; boundary=")
    body_bytes = bytes(captured["body"])  # type: ignore[arg-type]
    assert b'name="model"\r\n\r\nwhisper-1' in body_bytes
    assert b'filename="clip.wav"' in body_bytes
    assert b"RIFFWAVE" in body_bytes
    assert data["text"] == "GDP rose 2.3 percent."
    assert lat_ms >= 0.0


def test_process_transcribed_audio_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        live_stream,
        "transcribe_audio_whisper",
        lambda *a, **kw: (
            {
                "text": "Today rates stayed at 4.25 to 4.5 percent.",
                "language": "en",
                "duration": 3.5,
                "segments": [{"start": 1.0, "end": 4.5, "text": "Today rates stayed at 4.25 to 4.5 percent."}],
            },
            140.0,
        ),
    )

    out_only = live_stream.process_transcribed_audio(
        b"AUDIO",
        "mic.webm",
        env={"OPENAI_API_KEY": "test_openai_token"},
        api_base="",
    )
    assert out_only["mode"] == "transcribed_only"
    assert len(out_only["turns"]) == 1
    assert out_only["results"] == []

    monkeypatch.setattr(
        live_stream,
        "run_turn_pipeline",
        lambda **kw: {"turn": kw["turn"], "action": "CHECK", "verifications": [], "triage_ms": 50.0},
    )
    out_live = live_stream.process_transcribed_audio(
        b"AUDIO",
        "mic.webm",
        env={"OPENAI_API_KEY": "test_openai_token", "TAVILY_API_KEY": "test_tavily_token"},
        api_base="http://127.0.0.1:8000/v1",
    )
    assert out_live["mode"] == "live_verified"
    assert len(out_live["results"]) == 1
    assert out_live["results"][0]["action"] == "CHECK"


def test_retrieve_claim_sources_prioritizes_authoritative_and_blocks_social(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_tavily(query, key, max_results=4, **kwargs):
        calls.append({"query": query, **kwargs})
        if kwargs.get("include_domains") == live_stream.PRIMARY_DATA_DOMAINS:
            return [
                {"url": "https://www.youtube.com/watch?v=junk123", "title": "YouTube Clip", "content": "video"},
                {"url": "https://www.bls.gov/news.release/empsit.htm", "title": "BLS Release 1", "content": "BLS A"},
                {"url": "https://www.bls.gov/cps/tables.htm", "title": "BLS Duplicate Domain", "content": "BLS B"},
                {"url": "https://www.fbi.gov/news/press-releases/crime", "title": "FBI Crime", "content": "FBI A"},
            ]
        return [
            {"url": "https://www.facebook.com/post/99", "title": "Facebook Post", "content": "social"},
            {"url": "https://www.reuters.com/world/us/crime-1", "title": "Reuters 1", "content": "Reuters A"},
            {"url": "https://jp.reuters.com/world/us/crime-2", "title": "Reuters Subdomain Dup", "content": "Reuters B"},
            {"url": "https://apnews.com/article/xyz", "title": "AP News", "content": "AP A"},
        ]

    monkeypatch.setattr(live_stream, "_tavily_search", fake_tavily)
    monkeypatch.setattr(live_stream, "_firecrawl_scrape", lambda url, key: (f"Scraped body from {url}", "2024-09-11"))

    sources = live_stream._retrieve_claim_sources(["test query"], "test_tavily", "test_firecrawl")
    assert len(sources) == 4
    root_domains = [live_stream._root_domain(s["url"]) for s in sources]
    assert root_domains == ["bls.gov", "fbi.gov", "reuters.com", "apnews.com"]
    assert len(set(root_domains)) == len(root_domains)
    assert calls[0]["include_domains"] == live_stream.PRIMARY_DATA_DOMAINS
    assert calls[1]["include_domains"] == live_stream.WIRE_AND_RESEARCH_DOMAINS


def test_strip_speaker_attribution_and_relevant_excerpt() -> None:
    assert (
        live_stream._strip_speaker_attribution(
            "Trump claims the FBI's crime data excluded the worst cities."
        )
        == "The FBI's crime data excluded the worst cities."
    )
    assert (
        live_stream._strip_speaker_attribution(
            "Donald Trump says that 818,000 jobs turned out to be a fraud."
        )
        == "818,000 jobs turned out to be a fraud."
    )
    assert (
        live_stream._strip_speaker_attribution(
            "Sánchez afirma que España es la economía que más crece."
        )
        == "España es la economía que más crece."
    )
    # Keep first-person / personal statements intact when remaining clause starts with pronoun
    assert (
        live_stream._strip_speaker_attribution(
            "Robert F. Kennedy Jr. says he is on Medicare Advantage."
        )
        == "Robert F. Kennedy Jr. says he is on Medicare Advantage."
    )

    long_md = ("Intro text about debate night. " * 200) + (
        "In fact, the FBI's 2023 and 2024 Uniform Crime Reporting data shows violent crime fell 4.5% nationwide."
    ) + (" Closing remarks. " * 200)
    win = live_stream._extract_relevant_excerpt(long_md, "FBI violent crime data 2024 fell", max_chars=500)
    assert len(win) == 500
    assert "Uniform Crime Reporting data shows violent crime fell 4.5%" in win


def test_pledge_freshness_and_spanish_query_filters() -> None:
    assert live_stream._is_future_pledge_or_goal(
        "The government's goal is to increase the pension reserve fund to 50 billion euros by 2030.",
        "nuestra apuesta es llevarla en 2030 a 50.000 millones",
    )
    assert not live_stream._is_future_pledge_or_goal(
        "The pension reserve fund was 5 billion euros in 2018 and is 20 billion euros today.",
        "en 2018 estaba en 5.000 millones y hoy está en 20.000 millones",
    )

    assert live_stream._is_stale_for_event(
        "https://www.oecd.org/en/publications/2023/oecd-economic-surveys-spain-2023.html",
        "OECD Economic Surveys: Spain 2023",
        "2026-11-19",
        "Spain's average net salary lost 3.8% purchasing power.",
    )
    assert not live_stream._is_stale_for_event(
        "https://www.ine.es/dyngs/Prensa/2026/salarios.htm",
        "Encuesta Anual de Estructura Salarial 2026",
        "2026-11-19",
        "Spain's average net salary lost 3.8% purchasing power.",
    )

    qs = live_stream._build_retrieval_queries(
        "The government released 1,400 rapists under the consent law.",
        "Usted ha excarcelado a 1.400 violadores por su disparate de la ley del sí es sí.",
        "Alberto Núñez Feijóo",
        ["Feijóo debate fact check 1400 rapists released Spain yes means yes law"],
        "2026-11-19",
    )
    assert "Feijóo" not in qs[0]
    assert "debate" not in " ".join(qs).lower()
    assert "fact check" not in " ".join(qs).lower()
    assert "1.400" in qs[0] and "2026" in qs[0]


def test_causal_anti_leakage_blocks_post_event_and_debate_recaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert live_stream._extract_iso_date("2026-11-19T23:17:20+01:00") == "2026-11-19"
    assert live_stream._extract_iso_date("https://www.abc.es/espana/20260102200841-nt.html") == "2026-01-02"
    assert live_stream._causal_cutoff_date("2026-11-19", allow_same_day=False) == "2026-11-18"
    assert live_stream._causal_cutoff_date("2025-03-19", allow_same_day=True) == "2025-03-19"

    # Rejects post-debate fact-check recap even on same day
    assert live_stream._is_post_event_or_recap(
        "https://elpais.com/espana/elecciones-generales/2026-11-19/mentiras-y-medias-verdades-del-debate-cara-a-cara.html",
        "Mentiras y medias verdades del debate cara a cara",
        "2026-11-19",
        "2026-11-19T23:17:20+01:00",
    )
    # Rejects post-event FOMC release coverage (9 days later)
    assert live_stream._is_post_event_or_recap(
        "https://www.cnbc.com/2025/03/28/pce-inflation-february-2025-.html",
        "PCE inflation February 2025",
        "2025-03-19",
        "2025-03-28T12:33:18+0000",
        allow_same_day_official=True,
    )
    # Allows same-day Fed press release when allow_same_day_official=True
    assert not live_stream._is_post_event_or_recap(
        "https://www.federalreserve.gov/newsevents/pressreleases/monetary20250319a.htm",
        "Federal Reserve issues FOMC statement",
        "2025-03-19",
        "2025-03-19T18:00:00Z",
        allow_same_day_official=True,
    )
    # Allows 2023 CGPJ official judicial report for Ley del solo sí es sí
    assert not live_stream._is_stale_for_event(
        "https://www.poderjudicial.es/cgpj/es/Poder-Judicial/los-tribunales-126-excarcelaciones",
        "El CGPJ registra 126 excarcelaciones por la ley del solo sí es sí",
        "2026-11-19",
        "Under the Ley del sí es sí law, 1,400 rapists were released.",
    )

    seen_end_dates: list[str | None] = []

    def fake_tavily(query, key, max_results=4, **kwargs):
        seen_end_dates.append(kwargs.get("end_date"))
        if kwargs.get("include_domains") == live_stream.PRIMARY_DATA_DOMAINS:
            return [
                {"url": "https://www.ine.es/prensa/vivienda_20260910.htm", "title": "Estadística de Vivienda 2026", "content": "ok"},
                {"url": "https://www.bde.es/f/webbe/post_event_20261120.pdf", "title": "Post debate note", "content": "late"},
            ]
        return [
            {"url": "https://elpais.com/espana/2026-11-19/cara-a-cara-verificaciones.html", "title": "Verificaciones del cara a cara", "content": "recap"},
            {"url": "https://elpais.com/economia/2026-09-15/viviendas-espana.html", "title": "España finaliza 719.602 viviendas", "content": "pre-event"},
        ]

    # Second official URL looks clean by URL/title until Firecrawl returns post-event publishedTime
    def fake_scrape(url, key):
        if "post_event" in url:
            return "Post event text", "2026-11-20T10:00:00Z"
        return f"Valid pre-event content for {url}", "2026-09-15T09:00:00Z"

    monkeypatch.setattr(live_stream, "_tavily_search", fake_tavily)
    monkeypatch.setattr(live_stream, "_firecrawl_scrape", fake_scrape)

    srcs = live_stream._retrieve_claim_sources(
        ["España viviendas construidas 2026"],
        "tvly",
        "fc",
        claim_text="719,602 homes built",
        event_date="2026-11-19",
        allow_same_day_official=False,
    )
    assert all(ed == "2026-11-18" for ed in seen_end_dates)
    assert [s["url"] for s in srcs] == [
        "https://www.ine.es/prensa/vivienda_20260910.htm",
        "https://elpais.com/economia/2026-09-15/viviendas-espana.html",
    ]
    assert [s["source_id"] for s in srcs] == ["S1", "S2"]


def test_video_demo_trace_structure_and_timestamps() -> None:
    from pathlib import Path
    from urllib.parse import urlparse

    trace_path = Path("projects/liveclaim/artifacts/video_demo_trace.json")
    assert trace_path.exists()
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    clips = data.get("clips") or []
    assert len(clips) == 3
    assert [c.get("clip_id") for c in clips] == [
        "es_debate_29n_2026",
        "abc_debate_balanced_2024",
        "fomc_powell_2025_03_19",
    ]

    refuted_by_clip: dict[str, int] = {}
    for clip in clips:
        cid = clip.get("clip_id", "")
        refuted_by_clip[cid] = 0
        assert clip.get("youtube_id")
        turns = clip.get("turns") or []
        assert len(turns) >= 6
        actions = {t.get("action") for t in turns}
        assert "CHECK" in actions
        assert "SKIP" in actions
        prev_start = -1.0
        for item in turns:
            t = item["turn"]
            assert float(t["start_s"]) < float(t["end_s"])
            assert float(t["start_s"]) >= prev_start
            prev_start = float(t["start_s"])
            if cid == "es_debate_29n_2026":
                assert str(t.get("text_en") or "").strip(), f"Missing text_en in {t['timestamp']}"
            for v in item.get("verifications") or []:
                assert "all_quotes_byte_exact" in v
                assert "whitecircle_flagged" in v
                srcs = v.get("retrieved_sources") or []
                doms = [live_stream._root_domain(s.get("url", "")) for s in srcs]
                assert len(doms) == len(set(doms)), f"Duplicate root domains in {doms}"
                assert "lamoncloa.gob.es" not in doms
                for src in srcs:
                    url = src.get("url", "")
                    assert url.startswith("http")
                    host = urlparse(url).netloc.lower()
                    assert not any(b in host for b in live_stream.BLOCKED_DOMAINS), f"Blocked domain leaked: {url}"
                vf = v.get("verification") or {}
                if cid == "es_debate_29n_2026" and vf.get("verdict") != "UNVERIFIABLE":
                    assert str((v.get("claim") or {}).get("speaker_quote_en") or "").strip()
                if vf.get("verdict") == "REFUTED":
                    refuted_by_clip[cid] += 1
                    assert vf.get("concise_correction")
    assert refuted_by_clip["es_debate_29n_2026"] >= 2
    assert refuted_by_clip["abc_debate_balanced_2024"] >= 2
