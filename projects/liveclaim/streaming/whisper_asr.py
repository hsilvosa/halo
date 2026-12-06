"""OpenAI Whisper ASR client, segment grouping, and optional ffmpeg audio prep."""

from __future__ import annotations

import json
import mimetypes
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from projects.liveclaim.data_pipeline.sanitize_v1_and_rebuild_sft import clean_ws
from projects.liveclaim.streaming.config import WHISPER_EXTENSIONS


def infer_audio_content_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    explicit = {
        ".mp3": "audio/mpeg",
        ".mp4": "video/mp4",
        ".mpeg": "video/mpeg",
        ".mpga": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".wav": "audio/wav",
        ".webm": "audio/webm",
        ".ogg": "audio/ogg",
    }
    if ext in explicit:
        return explicit[ext]
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def format_mm_ss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def build_whisper_multipart_body(
    audio_bytes: bytes,
    filename: str,
    *,
    model: str = "whisper-1",
    response_format: str = "verbose_json",
    language: str | None = None,
    boundary: str | None = None,
) -> tuple[bytes, str]:
    b = boundary or f"----LiveClaimBoundary{uuid.uuid4().hex}"
    parts: list[bytes] = []
    fields: list[tuple[str, str]] = [("model", model), ("response_format", response_format)]
    if language:
        fields.append(("language", language))
    for key, val in fields:
        parts.append(
            (
                f"--{b}\r\n"
                f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
                f"{val}\r\n"
            ).encode("utf-8")
        )
    safe_name = os.path.basename(filename) or "audio.webm"
    ctype = infer_audio_content_type(safe_name)
    parts.append(
        (
            f"--{b}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{safe_name}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode("utf-8")
        + audio_bytes
        + f"\r\n--{b}--\r\n".encode("utf-8")
    )
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def transcribe_audio_whisper(
    audio_bytes: bytes,
    filename: str,
    openai_key: str,
    *,
    language: str | None = None,
    model: str = "whisper-1",
    timeout_s: float = 90.0,
    urlopen_fn: Callable[..., Any] | None = None,
) -> tuple[dict[str, Any], float]:
    """Transcribe audio/video bytes with OpenAI Whisper verbose_json."""
    if not openai_key:
        raise ValueError("OPENAI_API_KEY is required for Whisper audio transcription.")
    body, content_type = build_whisper_multipart_body(
        audio_bytes,
        filename,
        model=model,
        response_format="verbose_json",
        language=language,
    )
    req = urllib.request.Request(
        "https://api.openai.com/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {openai_key}",
            "Content-Type": content_type,
        },
        method="POST",
    )
    opener = urlopen_fn or urllib.request.urlopen
    t0 = time.perf_counter()
    try:
        with opener(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            lat_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status != 200:
                raise RuntimeError(f"OpenAI Whisper returned HTTP {resp.status}: {raw[:300]}")
            return json.loads(raw) if raw.strip() else {}, lat_ms
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        raise RuntimeError(f"OpenAI Whisper HTTP {exc.code}: {raw[:300]}") from exc


def group_whisper_segments_to_turns(
    segments: list[dict[str, Any]],
    *,
    speaker: str = "Speaker",
    max_turn_s: float = 18.0,
    gap_s: float = 2.0,
    offset_s: float = 0.0,
) -> list[dict[str, Any]]:
    """Group Whisper timestamped segments into contiguous spoken turns."""
    turns: list[dict[str, Any]] = []
    cur_start: float | None = None
    cur_end: float = 0.0
    cur_texts: list[str] = []

    def _flush() -> None:
        nonlocal cur_start, cur_end, cur_texts
        joined = clean_ws(" ".join(cur_texts))
        if cur_start is not None and joined:
            abs_start = round(cur_start + offset_s, 2)
            abs_end = round(max(abs_start + 0.2, cur_end + offset_s), 2)
            turns.append(
                {
                    "timestamp": format_mm_ss(abs_start),
                    "start_s": abs_start,
                    "end_s": abs_end,
                    "speaker": speaker,
                    "text": joined,
                }
            )
        cur_start = None
        cur_end = 0.0
        cur_texts = []

    for seg in segments:
        txt = clean_ws(str(seg.get("text") or ""))
        if not txt:
            continue
        s0 = float(seg.get("start") or 0.0)
        s1 = float(seg.get("end") or max(s0 + 1.0, s0))
        if cur_start is None:
            cur_start = s0
            cur_end = s1
            cur_texts = [txt]
            continue
        gap = s0 - cur_end
        if gap >= gap_s or (s1 - cur_start) >= max_turn_s:
            _flush()
            cur_start = s0
            cur_end = s1
            cur_texts = [txt]
        else:
            cur_end = max(cur_end, s1)
            cur_texts.append(txt)
    _flush()
    return turns


def prepare_audio_for_whisper(media_path: Path, max_bytes: int = 24 * 1024 * 1024) -> tuple[bytes, str]:
    """Read supported media or transcode to compact mono MP3 via ffmpeg."""
    if not media_path.exists():
        raise FileNotFoundError(f"Media file not found: {media_path}")
    ext = media_path.suffix.lower()
    if ext in WHISPER_EXTENSIONS and media_path.stat().st_size <= max_bytes:
        return media_path.read_bytes(), media_path.name

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"Media '{media_path.name}' exceeds 24 MB or uses unsupported format '{ext}', and ffmpeg is not on PATH."
        )
    with tempfile.TemporaryDirectory() as tmpdir:
        out_mp3 = Path(tmpdir) / f"{media_path.stem}.mp3"
        cmd = [ffmpeg_bin, "-y", "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "48k", str(out_mp3)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not out_mp3.exists():
            raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr[-300:]}")
        data = out_mp3.read_bytes()
        if len(data) > max_bytes:
            raise RuntimeError(f"Transcoded audio still exceeds {max_bytes} bytes ({len(data)} bytes).")
        return data, out_mp3.name
