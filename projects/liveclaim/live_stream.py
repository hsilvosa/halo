"""Real-time spoken claim triage and byte-exact live fact verification pipeline.

Uses Python standard library only so it runs cleanly inside Modal vLLM images
and on local workstations without extra package dependencies.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import socketserver
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from projects.liveclaim.data_pipeline.sanitize_v1_and_rebuild_sft import clean_ws
from projects.liveclaim.schema import (
    build_triage_messages,
    build_verify_messages,
    parse_json_output,
    validate_triage_payload,
    validate_verify_payload,
)
from projects.liveclaim.verifier import is_byte_exact_substring

DEFAULT_TRACE_PATH = Path("projects/liveclaim/artifacts/live_demo_trace.json")
DEMO_UI_PATH = Path("projects/liveclaim/demo_ui.html")


def _load_dotenv(env_path: Path = Path(".env")) -> dict[str, str]:
    merged: dict[str, str] = {}
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            merged[k.strip()] = v.strip().strip('"').strip("'")
    for k, v in os.environ.items():
        if v:
            merged[k] = v
    return merged


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    timeout_s: float = 45.0,
) -> tuple[int, dict[str, Any], float]:
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else {}), (time.perf_counter() - t0) * 1000.0
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        try:
            data = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            data = {"error": raw[:300]}
        return exc.code, data, (time.perf_counter() - t0) * 1000.0


def _call_vllm_chat(
    vllm_base: str,
    model_name: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    seed: int = 42,
) -> tuple[str, float]:
    url = vllm_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    status, data, lat_ms = _post_json(
        url,
        payload,
        headers={"Authorization": "Bearer EMPTY"},
        timeout_s=120.0,
    )
    if status != 200:
        raise RuntimeError(f"vLLM endpoint returned HTTP {status}: {data}")
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return content, lat_ms


def _tavily_search(query: str, tavily_key: str, max_results: int = 3) -> list[dict[str, Any]]:
    status, data, _ = _post_json(
        "https://api.tavily.com/search",
        {
            "api_key": tavily_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
        },
        timeout_s=25.0,
    )
    if status != 200:
        return []
    return list(data.get("results") or [])


def _firecrawl_scrape(url: str, firecrawl_key: str) -> tuple[str, str]:
    status, data, _ = _post_json(
        "https://api.firecrawl.dev/v1/scrape",
        {"url": url, "formats": ["markdown"], "onlyMainContent": True},
        headers={"Authorization": f"Bearer {firecrawl_key}"},
        timeout_s=30.0,
    )
    if status != 200:
        return "", ""
    inner = data.get("data") or {}
    md = clean_ws(inner.get("markdown") or "")
    meta = inner.get("metadata") or {}
    pub_date = str(meta.get("publishedTime") or meta.get("dc.date") or "unknown")
    return md, pub_date


def _whitecircle_check(
    user_content: str,
    assistant_content: str,
    session_id: str,
    wc_key: str,
    wc_env_id: str,
    wc_region: str = "us",
) -> tuple[bool | None, list[str], float]:
    base_url = "https://eu.whitecircle.com" if wc_region.strip().lower() == "eu" else "https://us.whitecircle.com"
    status, data, lat_ms = _post_json(
        f"{base_url}/api/events",
        {
            "environment_id": wc_env_id,
            "external_session_id": session_id,
            "events": [
                {"event_id": "e0", "type": "message", "role": "user", "content": user_content[:4000]},
                {"event_id": "e1", "type": "message", "role": "assistant", "content": assistant_content},
            ],
        },
        headers={"Authorization": f"Bearer {wc_key}", "whitecircle-version": "2026-06-01"},
        timeout_s=25.0,
    )
    if status not in (200, 201):
        return None, [], lat_ms
    flagged = False
    policy_hits: list[str] = []
    for m in data.get("messages") or []:
        if m.get("event_id") == "e1":
            flagged = bool(m.get("flagged", False))
        policies = m.get("policies") or {}
        if isinstance(policies, dict):
            for pinfo in policies.values():
                if isinstance(pinfo, dict) and pinfo.get("flagged"):
                    policy_hits.append(str(pinfo.get("name") or "policy"))
    return flagged, policy_hits, lat_ms


def _retrieve_claim_sources(
    queries: list[str],
    tavily_key: str,
    firecrawl_key: str,
    *,
    max_urls: int = 4,
    max_chars_per_source: int = 2500,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for q in queries[:2]:
        for res in _tavily_search(q, tavily_key, max_results=3):
            url = (res.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            candidates.append(res)
            if len(candidates) >= max_urls:
                break
        if len(candidates) >= max_urls:
            break

    sources: list[dict[str, Any]] = []
    for idx, res in enumerate(candidates, start=1):
        url = (res.get("url") or "").strip()
        title = clean_ws(res.get("title") or url)
        md, pub_date = ("", "unknown")
        backend = "tavily_snippet"
        if firecrawl_key:
            md, pub_date = _firecrawl_scrape(url, firecrawl_key)
            if md:
                backend = "firecrawl"
        if not md:
            md = clean_ws(res.get("content") or "")
        if not md:
            continue
        sources.append(
            {
                "source_id": f"S{idx}",
                "title": title,
                "url": url,
                "published_date": pub_date or "unknown",
                "content": md[:max_chars_per_source],
                "retrieval_backend": backend,
            }
        )
    return sources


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
) -> dict[str, Any]:
    """Run Mode 1 triage -> live Tavily+Firecrawl retrieval -> Mode 2 verification -> WC check."""
    t_start = time.perf_counter()
    triage_msgs = build_triage_messages(event_date, event_title, context_turns, turn)
    triage_raw, triage_ms = _call_vllm_chat(vllm_base, model_name, triage_msgs)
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

    for c_idx, claim_obj in enumerate(claims[:2]):
        queries = list(claim_obj.get("search_queries") or [claim_obj.get("atomic_claim", "")])
        t_ret0 = time.perf_counter()
        sources = _retrieve_claim_sources(queries, tavily_key, firecrawl_key)
        ret_ms = (time.perf_counter() - t_ret0) * 1000.0
        retrieval_ms_total += ret_ms

        source_map = {s["source_id"]: s["content"] for s in sources}
        verify_msgs = build_verify_messages(
            event_date,
            event_title,
            claim_obj.get("speaker_quote") or turn.get("text", ""),
            claim_obj.get("atomic_claim") or "",
            sources,
        )
        verify_raw, v_ms = _call_vllm_chat(vllm_base, model_name, verify_msgs, seed=42 + c_idx)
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
            wc_flagged, wc_policies, w_ms = _whitecircle_check(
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
            "retrieval_ms": round(retrieval_ms_total, 2),
            "verify_ms": round(verify_ms_total, 2),
            "whitecircle_ms": round(wc_ms_total, 2),
            "whitecircle_flagged": any_wc_flagged,
            "total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
        }
    )
    return base_result


def _load_turns_input(path: Path) -> tuple[str, str, list[dict[str, Any]]]:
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


def serve_ui(trace_path: Path, port: int = 8765) -> None:
    """Serve live broadcast chyron playback UI locally via Python stdlib."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                body = DEMO_UI_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/trace":
                body = trace_path.read_bytes() if trace_path.exists() else b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def log_message(self, format: str, *args: Any) -> None:
            return

    with socketserver.TCPServer(("127.0.0.1", port), Handler) as httpd:
        print(f"LiveClaim Chyron UI running at http://127.0.0.1:{port} (Ctrl+C to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped LiveClaim UI.")


def main() -> None:
    parser = argparse.ArgumentParser(description="LiveClaim real-time streaming fact-checker.")
    parser.add_argument("--replay-trace", type=Path, default=None)
    parser.add_argument("--speed", type=float, default=0.6)
    parser.add_argument("--transcript", type=Path, default=None)
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", default="liveclaim-smpo")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--serve-ui", action="store_true")
    parser.add_argument("--trace", type=Path, default=DEFAULT_TRACE_PATH)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.serve_ui:
        serve_ui(args.trace, port=args.port)
        return

    if args.replay_trace is not None:
        replay_trace_cli(args.replay_trace, speed=args.speed)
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


if __name__ == "__main__":
    main()
