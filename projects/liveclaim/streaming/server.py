"""Pure-stdlib local HTTP server for LiveClaim UI, design gallery, and Whisper API."""

from __future__ import annotations

import base64
import http.server
import json
import mimetypes
import socketserver
import urllib.parse
from pathlib import Path
from typing import Any

from projects.liveclaim.streaming.clients import load_dotenv
from projects.liveclaim.streaming.config import DEFAULT_VIDEO_TRACE_PATH, DEMO_UI_PATH, SPACE_DIR, WEB_DIR
from projects.liveclaim.streaming.pipeline import process_transcribed_audio

_MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
}


def _safe_child(base_dir: Path, rel: str) -> Path | None:
    """Resolve rel strictly inside base_dir, rejecting path traversal attempts."""
    decoded = urllib.parse.unquote(rel).replace("\\", "/")
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / decoded.lstrip("/")).resolve()
    if candidate == base_resolved or base_resolved in candidate.parents:
        return candidate
    return None


def serve_ui(
    trace_path: Path,
    port: int = 8765,
    *,
    video_trace_path: Path = DEFAULT_VIDEO_TRACE_PATH,
    api_base: str = "",
    model_name: str = "liveclaim-smpo",
    demo_ui_path: Path = DEMO_UI_PATH,
    web_dir: Path = WEB_DIR,
    space_dir: Path = SPACE_DIR,
) -> None:
    """Serve live broadcast chyron playback, theme gallery, writeup, and Whisper API locally."""
    env = load_dotenv()

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send_bytes(self, status_code: int, body: bytes, content_type: str) -> None:
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, file_path: Path) -> None:
            if not file_path.is_file():
                self.send_error(404)
                return
            ext = file_path.suffix.lower()
            ctype = _MIME_OVERRIDES.get(ext) or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            self._send_bytes(200, file_path.read_bytes(), ctype)

        def _send_json(self, status_code: int, obj: Any) -> None:
            self._send_bytes(status_code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send_file(demo_ui_path)
            elif path == "/writeup.html":
                self._send_file(space_dir / "writeup.html")
            elif path in ("/gallery", "/gallery/", "/gallery.html"):
                self._send_file(web_dir / "gallery.html")
            elif path.startswith("/themes/"):
                rel = path[len("/themes/"):]
                if rel and not rel.endswith(".html") and "." not in rel:
                    rel = f"{rel}.html"
                target = _safe_child(web_dir / "themes", rel)
                if target is None:
                    self.send_error(403)
                    return
                self._send_file(target)
            elif path.startswith("/web/"):
                target = _safe_child(web_dir, path[len("/web/"):])
                if target is None:
                    self.send_error(403)
                    return
                self._send_file(target)
            elif path in ("/api/video-trace", "/video_demo_trace.json"):
                if video_trace_path.exists():
                    body = video_trace_path.read_bytes()
                elif trace_path.exists():
                    body = trace_path.read_bytes()
                else:
                    body = b"{}"
                self._send_bytes(200, body, "application/json; charset=utf-8")
            elif path == "/api/trace":
                body = trace_path.read_bytes() if trace_path.exists() else b"{}"
                self._send_bytes(200, body, "application/json; charset=utf-8")
            elif path == "/api/themes":
                themes_dir = web_dir / "themes"
                items = sorted(p.name for p in themes_dir.glob("*.html")) if themes_dir.is_dir() else []
                self._send_json(200, {"themes": items, "count": len(items)})
            elif path == "/api/status":
                self._send_json(
                    200,
                    {
                        "has_video_trace": video_trace_path.exists(),
                        "has_openai_key": bool(env.get("OPENAI_API_KEY", "").strip()),
                        "has_vllm": bool(api_base),
                        "model": model_name,
                    },
                )
            else:
                self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/api/transcribe-and-check":
                self.send_error(404)
                return
            try:
                clen = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length header."})
                return
            if clen <= 0 or clen > 36 * 1024 * 1024:
                self._send_json(400, {"error": "Payload must be between 1 byte and 36 MB."})
                return
            try:
                raw_body = self.rfile.read(clen)
                req_json = json.loads(raw_body.decode("utf-8"))
                audio_b64 = str(req_json.get("audio_b64") or "")
                if "," in audio_b64 and audio_b64.startswith("data:"):
                    audio_b64 = audio_b64.split(",", 1)[1]
                audio_bytes = base64.b64decode(audio_b64, validate=True)
                if not audio_bytes or len(audio_bytes) > 25 * 1024 * 1024:
                    self._send_json(400, {"error": "Decoded audio must be 1 byte .. 25 MB."})
                    return
                res = process_transcribed_audio(
                    audio_bytes,
                    str(req_json.get("filename") or "mic_chunk.webm"),
                    speaker=str(req_json.get("speaker") or "Live Speaker"),
                    event_title=str(req_json.get("event_title") or "Live Broadcast Stream"),
                    event_date=str(req_json.get("event_date") or "2025-03-19"),
                    language=(str(req_json["language"]).strip() or None) if req_json.get("language") else None,
                    offset_s=float(req_json.get("offset_s") or 0.0),
                    context_turns=list(req_json.get("context_turns") or []),
                    env=env,
                    api_base=api_base,
                    model_name=model_name,
                )
                self._send_json(200, res)
            except Exception as exc:  # noqa: BLE001
                self._send_json(502, {"error": str(exc)[:300]})

        def log_message(self, format: str, *args: Any) -> None:
            return

    class _ThreadedServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with _ThreadedServer(("127.0.0.1", port), Handler) as httpd:
        print(f"LiveClaim UI running at http://127.0.0.1:{port} (gallery: http://127.0.0.1:{port}/gallery — Ctrl+C to stop)")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped LiveClaim UI.")
