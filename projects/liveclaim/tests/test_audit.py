"""Unit tests for the anti-leakage and verifier consistency auditor."""

from __future__ import annotations

import json
from pathlib import Path

from projects.liveclaim.audit_dataset import audit_dataset
from projects.liveclaim.tests.test_verifier import (
    _triage_check_example,
    _triage_skip_example,
    _verify_example,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_audit_passes_clean_disjoint_splits(tmp_path: Path) -> None:
    tr1 = _triage_skip_example()
    tr1["event_id"] = "ev_train_1"
    tr2 = _verify_example("SUPPORTED")
    tr2["id"] = "train_v1"
    tr2["event_id"] = "ev_train_1"

    te1 = _triage_check_example()
    te1["event_id"] = "ev_test_1"
    te2 = _verify_example("REFUTED")
    te2["id"] = "test_v1"
    te2["event_id"] = "ev_test_1"
    te2["atomic_claim"] = "European offshore wind installations surpassed 50 GW in 2024."
    te2["transcript_excerpt"] = "We crossed 50 gigawatts in European offshore wind last year."
    te2["sources"] = [
        {
            "source_id": "S1",
            "title": "EU Wind Atlas 2025",
            "url": "https://test-domain.org/eu-wind-2025",
            "published_date": "2025-02-01",
            "content": "Offshore wind capacity in Europe reached 34 GW by late 2024 according to WindEurope.",
        }
    ]
    te2["gold"] = {
        "mode": "live_verify",
        "verdict": "REFUTED",
        "temporal_status": "CURRENT",
        "supporting_source_ids": [],
        "refuting_source_ids": ["S1"],
        "evidence": [
            {
                "source_id": "S1",
                "stance": "REFUTES",
                "quote": "Offshore wind capacity in Europe reached 34 GW by late 2024",
            }
        ],
        "concise_correction": "WindEurope reports European offshore wind capacity reached 34 GW by late 2024, not over 50 GW.",
    }

    _write_jsonl(tmp_path / "train_eval.jsonl", [tr1, tr2])
    _write_jsonl(tmp_path / "val_eval.jsonl", [])
    _write_jsonl(tmp_path / "test_eval.jsonl", [te1, te2])

    ok, report = audit_dataset(tmp_path)
    assert ok is True
    assert report["verifier_failure_count"] == 0
    assert report["url_overlap_train_test"] == []
    assert report["event_overlap_train_test"] == []


def test_audit_catches_url_and_event_leakage(tmp_path: Path) -> None:
    tr = _verify_example("SUPPORTED")
    tr["id"] = "train_v1"
    tr["event_id"] = "shared_event"

    te = _verify_example("REFUTED")
    te["id"] = "test_v1"
    te["event_id"] = "shared_event"  # leaked event_id + shared URL

    _write_jsonl(tmp_path / "train_eval.jsonl", [tr])
    _write_jsonl(tmp_path / "val_eval.jsonl", [])
    _write_jsonl(tmp_path / "test_eval.jsonl", [te])

    ok, report = audit_dataset(tmp_path)
    assert ok is False
    assert "shared_event" in report["event_overlap_train_test"]
    assert len(report["url_overlap_train_test"]) >= 1
