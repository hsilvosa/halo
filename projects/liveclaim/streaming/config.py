"""Configuration constants, paths, and domain tiers for LiveClaim streaming."""

from __future__ import annotations

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACE_PATH = Path("projects/liveclaim/artifacts/live_demo_trace.json")
DEFAULT_VIDEO_TRACE_PATH = Path("projects/liveclaim/artifacts/video_demo_trace.json")
DEMO_UI_PATH = Path("projects/liveclaim/demo_ui.html")
SPACE_DIR = Path("projects/liveclaim/space")
WEB_DIR = Path("projects/liveclaim/web")

WHISPER_EXTENSIONS: set[str] = {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm", ".ogg"}

BLOCKED_DOMAINS: list[str] = [
    "youtube.com",
    "youtu.be",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "x.com",
    "twitter.com",
    "reddit.com",
    "quora.com",
    "pinterest.com",
    "voicetube.com",
    "yahoo.com",
    "aol.com",
    "msn.com",
    "medium.com",
]

PRIMARY_DATA_DOMAINS: list[str] = [
    "bls.gov",
    "bea.gov",
    "federalreserve.gov",
    "fred.stlouisfed.org",
    "fbi.gov",
    "defense.gov",
    "sigar.mil",
    "cdc.gov",
    "cms.gov",
    "medicaid.gov",
    "census.gov",
    "cbo.gov",
    "congress.gov",
    "sec.gov",
    "eia.gov",
    "ustr.gov",
    "who.int",
    "imf.org",
    "worldbank.org",
    "oecd.org",
    "ec.europa.eu",
    "eurostat.ec.europa.eu",
    "ecb.europa.eu",
    "ine.es",
    "bde.es",
    "seg-social.es",
    "sepe.es",
    "hacienda.gob.es",
    "agenciatributaria.es",
    "airef.es",
    "poderjudicial.es",
    "ree.es",
    "boe.es",
    "congreso.es",
    "mivau.gob.es",
    "interior.gob.es",
    "planderecuperacion.gob.es",
]

WIRE_AND_RESEARCH_DOMAINS: list[str] = [
    "reuters.com",
    "apnews.com",
    "efe.com",
    "europapress.es",
    "bbc.com",
    "kff.org",
    "pewresearch.org",
    "brookings.edu",
    "taxfoundation.org",
    "crfb.org",
    "funcas.es",
    "pbs.org",
    "npr.org",
    "rtve.es",
    "cnbc.com",
    "wsj.com",
    "ft.com",
    "economist.com",
    "nytimes.com",
    "washingtonpost.com",
    "elpais.com",
    "elmundo.es",
    "abc.es",
    "lavanguardia.com",
    "newtral.es",
    "maldita.es",
    "chequeado.com",
]

AUTHORITATIVE_DOMAINS: list[str] = PRIMARY_DATA_DOMAINS + WIRE_AND_RESEARCH_DOMAINS
