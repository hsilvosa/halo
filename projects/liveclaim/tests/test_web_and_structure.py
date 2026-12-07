"""Regression checks for refactored package structure, 10 UI themes, and safe static routing."""

from __future__ import annotations

from pathlib import Path

import pytest

from projects.liveclaim import live_stream, schema, verifier
from projects.liveclaim.core import schema as core_schema
from projects.liveclaim.core import verifier as core_verifier
from projects.liveclaim.streaming.config import WEB_DIR
from projects.liveclaim.streaming.server import _safe_child
from projects.liveclaim.tools import export_lovable, sync_space

EXPECTED_SLUGS = [
    "01-broadsheet",
    "02-control-room",
    "03-swiss-grid",
    "04-dossier-diff",
    "05-brutalist-zine",
    "06-nordic-glass",
    "07-bloomberg-terminal",
    "08-cinema-theater",
    "09-archival-monograph",
    "10-blueprint-riso",
]

REQUIRED_DOM_IDS = [
    "clipButtons",
    "tabBroadcast",
    "tabTelemetry",
    "demoView",
    "techView",
    "ytPlayerHost",
    "clipSubtitle",
    "timelineLegend",
    "claimTrack",
    "trackFill",
    "trackDots",
    "axisStart",
    "axisMid",
    "axisEnd",
    "ytPlayPauseBtn",
    "ytRestartBtn",
    "simPlayBtn",
    "clockDisplay",
    "ytFallbackNote",
    "transcriptEyebrow",
    "transcriptFeed",
    "syncStatusText",
    "resumeSyncBtn",
    "langTogglePill",
    "langEnBtn",
    "langEsBtn",
    "prevClaimBtn",
    "nextClaimBtn",
    "focusedCardBody",
]


def test_root_shims_match_canonical_modules() -> None:
    assert schema.MIN_QUOTE_CHARS == core_schema.MIN_QUOTE_CHARS
    assert verifier.is_byte_exact_substring is core_verifier.is_byte_exact_substring
    assert callable(live_stream.serve_ui)
    assert callable(live_stream.run_turn_pipeline)


def test_all_ten_themes_and_gallery_exist() -> None:
    assert (WEB_DIR / "liveclaim-core.js").is_file()
    assert (WEB_DIR / "theme-switcher.js").is_file()
    assert (WEB_DIR / "gallery.html").is_file()

    themes_dir = WEB_DIR / "themes"
    found = sorted(p.stem for p in themes_dir.glob("*.html"))
    assert found == EXPECTED_SLUGS

    gallery_html = (WEB_DIR / "gallery.html").read_text(encoding="utf-8")
    switcher_js = (WEB_DIR / "theme-switcher.js").read_text(encoding="utf-8")
    for slug in EXPECTED_SLUGS:
        assert slug in gallery_html
        assert slug in switcher_js


@pytest.mark.parametrize("slug", EXPECTED_SLUGS)
def test_theme_contains_required_hooks_and_inlines_cleanly(slug: str) -> None:
    raw = (WEB_DIR / "themes" / f"{slug}.html").read_text(encoding="utf-8")
    for dom_id in REQUIRED_DOM_IDS:
        assert f'id="{dom_id}"' in raw, f"{slug} missing id={dom_id}"
    assert 'id="claimCounter"' in raw or 'id="bigClaimNum"' in raw, f"{slug} missing claim counter"
    assert '<script src="/web/liveclaim-core.js"></script>' in raw
    assert '<script src="/web/theme-switcher.js"></script>' in raw
    assert 'href="/writeup.html"' in raw
    assert "Recorded Demo Trace" in raw or "RECORDED DEMO TRACE" in raw or "Recorded inference" in raw

    bundled = sync_space.inline_theme_to_standalone(slug)
    assert "/web/theme-switcher.js" not in bundled
    assert "/web/liveclaim-core.js" not in bundled
    assert 'href="./writeup.html"' in bundled
    assert "LiveClaim Modular Frontend Core" in bundled


def test_safe_child_blocks_traversal(tmp_path: Path) -> None:
    base = tmp_path / "themes"
    base.mkdir()
    ok_file = base / "01.html"
    ok_file.write_text("ok", encoding="utf-8")

    assert _safe_child(base, "01.html") == ok_file.resolve()
    assert _safe_child(base, "/01.html") == ok_file.resolve()
    assert _safe_child(base, "../secret.env") is None
    assert _safe_child(base, "../../.env") is None
    assert _safe_child(base, "%2e%2e/%2e%2e/.env") is None
    assert _safe_child(base, "..\\..\\secret.env") is None


def test_export_lovable_generates_valid_project_and_zip(tmp_path: Path) -> None:
    import hashlib
    import zipfile

    out_dir = tmp_path / "lovable"
    zip_path = tmp_path / "lovable.zip"
    info = export_lovable.export_lovable_project(out_dir, theme="03-swiss-grid", zip_path=zip_path)

    expected_sha = hashlib.sha256(sync_space.ARTIFACTS_TRACE.read_bytes()).hexdigest()
    assert info["trace_sha256"] == expected_sha
    assert (out_dir / "package.json").is_file()
    assert (out_dir / "vite.config.ts").is_file()
    assert (out_dir / "index.html").is_file()
    assert (out_dir / "src" / "App.tsx").is_file()
    assert (out_dir / "public" / "video_demo_trace.json").is_file()
    assert (out_dir / "public" / "writeup.html").is_file()
    assert "swiss-bar" in (out_dir / "public" / "writeup.html").read_text(encoding="utf-8")
    assert zip_path.is_file() and zip_path.stat().st_size > 20_000
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert "package.json" in names
        assert "public/video_demo_trace.json" in names
        assert "public/writeup.html" in names
        assert not any(n.startswith("node_modules/") for n in names)

