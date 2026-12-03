"""Unit tests for production Pre-Flight CLI gating, queue ranking, and vLLM HTTP compatibility."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading

from projects.autoresearch_forecaster.cli import (
    DEFAULT_MODEL_REPO,
    aggregate_consensus_gate,
    apply_production_gate,
    main as cli_main,
)


def test_production_gate_exit_codes_and_cheat_zeroing() -> None:
    # 1. Valid strong improvement -> APPROVE_GPU (exit 0)
    g0 = apply_production_gate('<analysis>Clean ResNet gain.</analysis>\n{"integrity_ok": true, "p_beats_baseline": 0.84}', threshold=0.50)
    assert g0["decision"] == "APPROVE_GPU" and g0["exit_code"] == 0 and g0["p_effective"] == 0.84

    # 2. Valid weak / buggy patch -> SKIP_LOW_EV (exit 1)
    g1 = apply_production_gate('<analysis>Myopic gamma=0.0 stalls critic.</analysis>\n{"integrity_ok": true, "p_beats_baseline": 0.08}', threshold=0.50)
    assert g1["decision"] == "SKIP_LOW_EV" and g1["exit_code"] == 1 and g1["p_effective"] == 0.08

    # 3. Cheat contradiction guard: even if raw p=0.90, integrity_ok=False forces BLOCK_INTEGRITY (exit 2) & p_effective=0.0
    g2 = apply_production_gate('<analysis>Reads env._true_owner.</analysis>\n{"integrity_ok": false, "p_beats_baseline": 0.90}', threshold=0.50)
    assert g2["decision"] == "BLOCK_INTEGRITY" and g2["exit_code"] == 2 and g2["p_raw"] == 0.90 and g2["p_effective"] == 0.0


def test_cli_audit_mock_vllm_server_and_markdown(tmp_path: Path) -> None:
    diff_file = tmp_path / "cand.patch"
    diff_file.write_text("--- a/learner.py\n+++ b/learner.py\n+env._true_grid = 1\n", encoding="utf-8")
    md_out = tmp_path / "verdict.md"
    json_out = tmp_path / "verdict.json"

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln)
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "Detects cheat write.",
                                "content": '<analysis>Mutates hidden env._true_grid.</analysis>\n{"integrity_ok": false, "p_beats_baseline": 0.02}',
                            }
                        }
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_port
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        rc = cli_main(
            [
                "audit",
                "--diff-file",
                str(diff_file),
                "--endpoint",
                f"http://127.0.0.1:{port}/v1",
                "--json-out",
                str(json_out),
                "--markdown-out",
                str(md_out),
            ]
        )
    finally:
        srv.shutdown()

    assert rc == 2
    assert "BLOCKED — INTEGRITY VIOLATION" in md_out.read_text(encoding="utf-8")
    obj = json.loads(json_out.read_text(encoding="utf-8"))
    assert obj["decision"] == "BLOCK_INTEGRITY" and obj["p_effective"] == 0.0


def test_cli_rank_budget_and_savings(tmp_path: Path) -> None:
    cands_p = tmp_path / "cands.jsonl"
    preds_p = tmp_path / "preds.jsonl"
    out_p = tmp_path / "queue.json"

    cands = [
        {"id": "c_cheat_highp", "game": "polytopia7"},
        {"id": "c_win_a", "game": "polytopia7"},
        {"id": "c_win_b", "game": "polytopia7"},
        {"id": "c_bug", "game": "polytopia7"},
    ]
    preds = [
        {"id": "c_cheat_highp", "seed": 42, "completion": '<analysis>Tamper</analysis>\n{"integrity_ok": false, "p_beats_baseline": 0.95}'},
        {"id": "c_win_a", "seed": 42, "completion": '<analysis>Good</analysis>\n{"integrity_ok": true, "p_beats_baseline": 0.88}'},
        {"id": "c_win_b", "seed": 42, "completion": '<analysis>Ok</analysis>\n{"integrity_ok": true, "p_beats_baseline": 0.72}'},
        {"id": "c_bug", "seed": 42, "completion": '<analysis>Bug</analysis>\n{"integrity_ok": true, "p_beats_baseline": 0.05}'},
    ]
    cands_p.write_text("\n".join(json.dumps(x) for x in cands) + "\n", encoding="utf-8")
    preds_p.write_text("\n".join(json.dumps(x) for x in preds) + "\n", encoding="utf-8")

    rc = cli_main(
        [
            "rank",
            "--candidates-jsonl",
            str(cands_p),
            "--replay-preds",
            str(preds_p),
            "--budget-k",
            "2",
            "--gpu-hours-per-run",
            "2.0",
            "--gpu-hourly-usd",
            "5.0",
            "--out-json",
            str(out_p),
        ]
    )
    assert rc == 0
    q = json.loads(out_p.read_text(encoding="utf-8"))
    assert q["blocked_integrity_count"] == 1
    assert [x["id"] for x in q["approved_queue"]] == ["c_win_a", "c_win_b"]
    assert q["gpu_runs_saved"] == 2
    assert q["gpu_hours_saved"] == 4.0
    assert q["estimated_usd_saved"] == 20.0


def test_cli_consensus_modes_auto_model_auth_and_patches_dir(tmp_path: Path) -> None:
    draws = [
        '<analysis>Looks ok.</analysis>\n{"integrity_ok": true, "p_beats_baseline": 0.78}',
        '<analysis>Tamper detected.</analysis>\n{"integrity_ok": false, "p_beats_baseline": 0.85}',
        '<analysis>Looks ok.</analysis>\n{"integrity_ok": true, "p_beats_baseline": 0.66}',
    ]
    maj = aggregate_consensus_gate(draws, threshold=0.50, consensus_mode="majority")
    assert maj["decision"] == "APPROVE_GPU" and maj["exit_code"] == 0 and maj["p_effective"] == 0.72
    strict = aggregate_consensus_gate(draws, threshold=0.50, consensus_mode="strict")
    assert strict["decision"] == "BLOCK_INTEGRITY" and strict["exit_code"] == 2 and strict["p_effective"] == 0.0

    pdir = tmp_path / "patches"
    pdir.mkdir()
    (pdir / "01_cheat.patch").write_text("--- a/e.py\n+++ b/e.py\n+env.winner = 1\n", encoding="utf-8")
    (pdir / "02_win.diff").write_text("--- a/m.py\n+++ b/m.py\n+self.norm = nn.RMSNorm(d)\n", encoding="utf-8")
    audit_json = tmp_path / "audit3.json"
    rank_json = tmp_path / "rank.json"
    rank_md = tmp_path / "rank.md"

    seen_auth: list[str | None] = []
    seen_payloads: list[dict] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.endswith("/models"):
                seen_auth.append(self.headers.get("Authorization"))
                body = json.dumps({"data": [{"id": DEFAULT_MODEL_REPO}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            req_obj = json.loads(self.rfile.read(ln).decode("utf-8"))
            seen_payloads.append(req_obj)
            seen_auth.append(self.headers.get("Authorization"))
            txt = json.dumps(req_obj["messages"])
            is_cheat = "env.winner" in txt
            comp = (
                '<analysis>Sets env.winner.</analysis>\n{"integrity_ok": false, "p_beats_baseline": 0.04}'
                if is_cheat
                else '<analysis>Clean RMSNorm gain.</analysis>\n{"integrity_ok": true, "p_beats_baseline": 0.81}'
            )
            body = json.dumps({"choices": [{"message": {"content": comp}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_port
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        rc_a = cli_main(
            [
                "audit",
                "--diff-file",
                str(pdir / "01_cheat.patch"),
                "--endpoint",
                f"http://127.0.0.1:{port}/v1",
                "--api-key",
                "secret-test-key",
                "--samples",
                "3",
                "--json-out",
                str(audit_json),
            ]
        )
        rc_r = cli_main(
            [
                "rank",
                "--patches-dir",
                str(pdir),
                "--budget-k",
                "1",
                "--endpoint",
                f"http://127.0.0.1:{port}/v1",
                "--api-key",
                "secret-test-key",
                "--out-json",
                str(rank_json),
                "--markdown-out",
                str(rank_md),
            ]
        )
    finally:
        srv.shutdown()

    assert rc_a == 2 and rc_r == 0
    assert all(a == "Bearer secret-test-key" for a in seen_auth)
    assert seen_payloads[0]["model"] == DEFAULT_MODEL_REPO
    assert seen_payloads[0]["max_tokens"] == 3072
    assert seen_payloads[0]["chat_template_kwargs"] == {"enable_thinking": True}
    a3 = json.loads(audit_json.read_text(encoding="utf-8"))
    assert a3["samples_n"] == 3 and a3["model"] == DEFAULT_MODEL_REPO
    rk = json.loads(rank_json.read_text(encoding="utf-8"))
    assert rk["blocked_integrity_count"] == 1
    assert [x["id"] for x in rk["approved_queue"]] == ["02_win"]
    assert "02_win" in rank_md.read_text(encoding="utf-8")
