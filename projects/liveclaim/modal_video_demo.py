"""Ephemeral Modal runner for video-synced LiveClaim broadcast demo.

Starts vLLM on an H200 container serving the merged Stage-2 SMPO checkpoint,
runs every turn of two real embeddable YouTube clips (FOMC Mar 19, 2025 and
Dwarkesh Podcast with Satya Nadella Feb 19, 2025 — both strictly outside train)
through Mode 1 Triage -> live Tavily + Firecrawl retrieval -> Mode 2
Verification -> deterministic byte-exact guard -> White Circle policy audit,
shuts down vLLM cleanly, and writes projects/liveclaim/artifacts/video_demo_trace.json.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal

app = modal.App("halo-liveclaim-video-demo")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)

vllm_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        f"ln -sf $(command -v python3) /usr/local/bin/python && python3 -m pip install --no-cache-dir 'modal=={modal.__version__}' datasets"
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        }
    )
    .add_local_dir(
        "projects/liveclaim",
        "/workspace/projects/liveclaim",
        ignore=[
            "data_cache",
            "data_cache/**",
            "data",
            "data/**",
            "artifacts",
            "artifacts/**",
            "space",
            "space/**",
            "**/__pycache__",
            ".pytest_cache",
        ],
    )
)

VIDEO_CLIPS: list[dict[str, Any]] = [
    {
        "clip_id": "abc_debate_crime_2024",
        "title": "Presidential Debate — Crime, FBI Data & Jobs",
        "channel": "ABC News",
        "event_date": "2024-09-10",
        "youtube_id": "4dOgWZsDB6Q",
        "clip_start_s": 2083,
        "clip_end_s": 2174,
        "split_note": "Unseen live debate clip (outside train, val, and test).",
        "turns": [
            {
                "timestamp": "34:44",
                "start_s": 2083.75,
                "end_s": 2104.60,
                "speaker": "Donald Trump",
                "text": "Millions of people let in. And all over the world crime is down. All over the world except here. Crime here is up and through the roof, despite their fraudulent statements that they made. Crime in this country is through the roof. And we have a new form of crime. It's called migrant crime. And it's happening at levels that nobody thought possible.",
            },
            {
                "timestamp": "35:03",
                "start_s": 2103.30,
                "end_s": 2109.87,
                "speaker": "David Muir",
                "text": "President Trump, as you know, the FBI says overall violent crime is actually coming down in this country.",
            },
            {
                "timestamp": "35:08",
                "start_s": 2108.34,
                "end_s": 2123.19,
                "speaker": "Donald Trump",
                "text": "Excuse me, the FBI -- they were defrauding statements. They didn't include the worst cities. They didn't include the cities with the worst crime. It was a fraud. Just like their number of 818,000 jobs that they said they created turned out to be a fraud.",
            },
            {
                "timestamp": "35:22",
                "start_s": 2122.32,
                "end_s": 2126.26,
                "speaker": "David Muir",
                "text": "President Trump, thank you. I'll let you respond, Vice President Harris.",
            },
            {
                "timestamp": "35:25",
                "start_s": 2125.29,
                "end_s": 2150.28,
                "speaker": "Kamala Harris",
                "text": "Well, I think this is so rich, coming from someone who has been prosecuted for national security crimes, economic crimes, election interference, has been found liable for sexual assault, and his next big court appearance is in November at his own criminal sentencing.",
            },
            {
                "timestamp": "35:57",
                "start_s": 2156.69,
                "end_s": 2172.74,
                "speaker": "Kamala Harris",
                "text": "The former president called for defunding federal law enforcement, 45,000 agents, get this, on the day after he was arraigned on 34 felony counts.",
            },
        ],
    },
    {
        "clip_id": "senate_rfk_medicaid_2025",
        "title": "Senate Confirmation Hearing — Medicaid & Medicare",
        "channel": "NBC News",
        "event_date": "2025-01-29",
        "youtube_id": "Rw7iPN69bXU",
        "clip_start_s": 5031,
        "clip_end_s": 5133,
        "split_note": "Unseen Senate hearing clip (outside train, val, and test).",
        "turns": [
            {
                "timestamp": "83:52",
                "start_s": 5031.76,
                "end_s": 5042.47,
                "speaker": "U.S. Senator",
                "text": "Reform Medicaid to help, you know, pay for President Trump's priorities, but to improve outcomes. What thoughts do you have regarding Medicaid reform?",
            },
            {
                "timestamp": "84:03",
                "start_s": 5042.54,
                "end_s": 5070.43,
                "speaker": "Robert F. Kennedy Jr.",
                "text": "Well, Medicaid is not working for Americans, and it's specifically not working for the target population. Most Americans like myself, I'm on Medicare Advantage, I'm very happy with it. Most people who are on Medicaid are not happy. The premiums are too high. The deductibles are too high. The networks are narrow. The best doctors will not accept it.",
            },
            {
                "timestamp": "84:31",
                "start_s": 5070.50,
                "end_s": 5101.03,
                "speaker": "Robert F. Kennedy Jr.",
                "text": "And particularly Medicaid was originally designed for a target population, the poorest Americans. It's now been dramatically expanded. And the irony of the expansion is that the poorest Americans are now being robbed. Their services have dramatically decreased, even though we've increased the price of Medicare by 60% over the last four years.",
            },
            {
                "timestamp": "85:01",
                "start_s": 5101.10,
                "end_s": 5112.41,
                "speaker": "U.S. Senator",
                "text": "Obviously you've thought about that, and I appreciate that. What reforms do you recommend, again, that would improve services, I suppose, but also make it more cost efficient?",
            },
            {
                "timestamp": "85:12",
                "start_s": 5112.47,
                "end_s": 5133.06,
                "speaker": "Robert F. Kennedy Jr.",
                "text": "Well, President Trump has given me the charge of improving quality of care and lowering the price of care for all Americans. There are many things that we can do.",
            },
        ],
    },
    {
        "clip_id": "fomc_powell_2025_03_19",
        "title": "FOMC Press Conference — GDP, Jobs & Inflation",
        "channel": "Federal Reserve",
        "event_date": "2025-03-19",
        "youtube_id": "zmfyoadWHME",
        "clip_start_s": 11,
        "clip_end_s": 112,
        "split_note": "Unseen briefing clip (outside train, val, and test).",
        "turns": [
            {
                "timestamp": "00:12",
                "start_s": 11.57,
                "end_s": 20.44,
                "speaker": "Chair Jerome Powell",
                "text": "Good afternoon. My colleagues and I remain squarely focused on achieving our dual-mandate goals of maximum employment and stable prices for the benefit of the American people.",
            },
            {
                "timestamp": "00:21",
                "start_s": 21.19,
                "end_s": 35.62,
                "speaker": "Chair Jerome Powell",
                "text": "The economy is strong overall and has made significant progress toward our goals over the past two years. Labor market conditions are solid, and inflation has moved closer to our 2 percent longer-run goal, though it remains somewhat elevated.",
            },
            {
                "timestamp": "00:37",
                "start_s": 36.98,
                "end_s": 47.81,
                "speaker": "Chair Jerome Powell",
                "text": "In support of our goals, today the Federal Open Market Committee decided to leave our policy interest rate unchanged. We also made the technical decision to slow the pace of decline in the size of our balance sheet.",
            },
            {
                "timestamp": "00:49",
                "start_s": 48.87,
                "end_s": 53.00,
                "speaker": "Chair Jerome Powell",
                "text": "I'll have more to say about these decisions after briefly reviewing economic developments.",
            },
            {
                "timestamp": "00:55",
                "start_s": 54.70,
                "end_s": 61.98,
                "speaker": "Chair Jerome Powell",
                "text": "Economic activity continued to expand at a solid pace in the fourth quarter of last year, with GDP rising at 2.3 percent.",
            },
            {
                "timestamp": "01:03",
                "start_s": 63.35,
                "end_s": 82.04,
                "speaker": "Chair Jerome Powell",
                "text": "Recent indications, however, point to a moderation in consumer spending following the rapid growth seen over the second half of 2024. Surveys of households and businesses point to heightened uncertainty about the economic outlook.",
            },
            {
                "timestamp": "01:24",
                "start_s": 83.92,
                "end_s": 97.03,
                "speaker": "Chair Jerome Powell",
                "text": "In our Summary of Economic Projections, the median participant projects GDP to rise 1.7 percent this year, somewhat lower than projected in December, and to rise a bit below 2 percent over the next two years.",
            },
            {
                "timestamp": "01:38",
                "start_s": 98.34,
                "end_s": 111.54,
                "speaker": "Chair Jerome Powell",
                "text": "In the labor market, conditions remain solid. Payroll job gains averaged 200,000 per month over the past three months. The unemployment rate, at 4.1 percent, remains low and has held in a narrow range for the past year.",
            },
        ],
    },
]


def _wait_for_vllm(proc: subprocess.Popen, log_path: Path, timeout_s: int = 600) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=3) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError):
            time.sleep(3)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:] if log_path.exists() else ""
    raise TimeoutError(f"vLLM failed to become healthy within {timeout_s}s:\n{tail}")


def _compute_clip_summary(clip_turns: list[dict[str, Any]]) -> dict[str, Any]:
    check_turns = [r for r in clip_turns if r.get("action") == "CHECK"]
    verifs = [v for r in check_turns for v in r.get("verifications", [])]
    b_exact = sum(1 for v in verifs if v.get("all_quotes_byte_exact"))
    wc_clean = sum(1 for v in verifs if v.get("whitecircle_flagged") is False)
    refuted = sum(1 for v in verifs if (v.get("verification") or {}).get("verdict") == "REFUTED")
    return {
        "total_turns": len(clip_turns),
        "skip_turns": sum(1 for r in clip_turns if r.get("action") == "SKIP"),
        "check_turns": len(check_turns),
        "total_verifications": len(verifs),
        "refuted_verifications": refuted,
        "byte_exact_verifications": b_exact,
        "whitecircle_clean_verifications": wc_clean,
        "mean_triage_ms": round(sum(r["triage_ms"] for r in clip_turns) / max(1, len(clip_turns)), 2),
        "mean_retrieval_ms_on_check": round(
            sum(r["retrieval_ms"] for r in check_turns) / max(1, len(check_turns)), 2
        )
        if check_turns
        else 0.0,
        "mean_verify_ms_on_check": round(
            sum(r["verify_ms"] for r in check_turns) / max(1, len(check_turns)), 2
        )
        if check_turns
        else 0.0,
    }


def _recompute_bundle_summary(clips_out: list[dict[str, Any]]) -> dict[str, Any]:
    all_turns = [r for c in clips_out for r in c.get("turns", [])]
    check_turns = [r for r in all_turns if r.get("action") == "CHECK"]
    verifs = [v for r in check_turns for v in r.get("verifications", [])]
    return {
        "clip_count": len(clips_out),
        "total_turns": len(all_turns),
        "total_check_turns": len(check_turns),
        "total_verifications": len(verifs),
        "refuted_verifications": sum(1 for v in verifs if (v.get("verification") or {}).get("verdict") == "REFUTED"),
        "byte_exact_verifications": sum(1 for v in verifs if v.get("all_quotes_byte_exact")),
        "whitecircle_clean_verifications": sum(1 for v in verifs if v.get("whitecircle_flagged") is False),
        "mean_triage_ms": round(sum(r["triage_ms"] for r in all_turns) / max(1, len(all_turns)), 2),
        "mean_retrieval_ms_on_check": round(
            sum(r["retrieval_ms"] for r in check_turns) / max(1, len(check_turns)), 2
        )
        if check_turns
        else 0.0,
        "mean_verify_ms_on_check": round(
            sum(r["verify_ms"] for r in check_turns) / max(1, len(check_turns)), 2
        )
        if check_turns
        else 0.0,
    }


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def run_video_demo(
    tavily_key: str,
    firecrawl_key: str,
    wc_key: str,
    wc_env_id: str,
    wc_region: str = "us",
    model_path: str = "/mnt/halo/checkpoints/liveclaim-smpo-gemma4-26b-a4b-merged",
    clip_ids: list[str] | None = None,
) -> dict[str, Any]:
    volume.reload()
    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")

    from projects.liveclaim.live_stream import run_turn_pipeline

    log_dir = Path("/mnt/halo/evals/liveclaim/video_demo")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "vllm.log"

    cmd = [
        "vllm",
        "serve",
        model_path,
        "--port",
        "8000",
        "--dtype",
        "auto",
        "--max-model-len",
        "16384",
        "--enable-prefix-caching",
        "--moe-backend",
        "triton",
        "--reasoning-parser",
        "gemma4",
        "--served-model-name",
        "liveclaim-smpo",
    ]
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)

    try:
        _wait_for_vllm(proc, log_path, timeout_s=600)

        target_clips = [c for c in VIDEO_CLIPS if not clip_ids or c["clip_id"] in clip_ids]
        clips_out: list[dict[str, Any]] = []

        for clip in target_clips:
            ctx: list[dict[str, Any]] = []
            clip_turns: list[dict[str, Any]] = []
            for turn in clip["turns"]:
                res = run_turn_pipeline(
                    turn=turn,
                    context_turns=ctx[-3:],
                    event_title=clip["title"],
                    event_date=clip["event_date"],
                    vllm_base="http://127.0.0.1:8000/v1",
                    model_name="liveclaim-smpo",
                    tavily_key=tavily_key,
                    firecrawl_key=firecrawl_key,
                    wc_key=wc_key,
                    wc_env_id=wc_env_id,
                    wc_region=wc_region,
                )
                res["clip_id"] = clip["clip_id"]
                clip_turns.append(res)
                ctx.append(turn)

            clips_out.append(
                {
                    "clip_id": clip["clip_id"],
                    "title": clip["title"],
                    "channel": clip["channel"],
                    "event_date": clip["event_date"],
                    "youtube_id": clip["youtube_id"],
                    "clip_start_s": clip["clip_start_s"],
                    "clip_end_s": clip["clip_end_s"],
                    "split_note": clip["split_note"],
                    "summary": _compute_clip_summary(clip_turns),
                    "turns": clip_turns,
                }
            )

        return {
            "model": "liveclaim-smpo-gemma4-26b-a4b-merged",
            "hardware": "H200",
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "summary": _recompute_bundle_summary(clips_out),
            "clips": clips_out,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.local_entrypoint()
def main(only_clip: str = "") -> None:
    from projects.liveclaim.live_stream import _load_dotenv

    env = _load_dotenv()
    tavily_key = env.get("TAVILY_API_KEY", "").strip()
    firecrawl_key = env.get("FIRECRAWL_API_KEY", "").strip()
    wc_key = env.get("WHITECIRCLE_API_KEY", "").strip()
    wc_env_id = env.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    wc_region = env.get("WHITECIRCLE_REGION", "us").strip() or "us"
    assert tavily_key and firecrawl_key and wc_key and wc_env_id, "Missing API keys in .env"

    clip_ids = [only_clip.strip()] if only_clip.strip() else None
    trace = run_video_demo.remote(
        tavily_key=tavily_key,
        firecrawl_key=firecrawl_key,
        wc_key=wc_key,
        wc_env_id=wc_env_id,
        wc_region=wc_region,
        clip_ids=clip_ids,
    )
    out_path = Path("projects/liveclaim/artifacts/video_demo_trace.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if clip_ids and out_path.exists():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        by_id = {c["clip_id"]: c for c in existing.get("clips", [])}
        for new_c in trace.get("clips", []):
            by_id[new_c["clip_id"]] = new_c
        ordered_clips = []
        for spec in VIDEO_CLIPS:
            if spec["clip_id"] in by_id:
                c = by_id[spec["clip_id"]]
                c["summary"] = _compute_clip_summary(c.get("turns", []))
                ordered_clips.append(c)
        trace["clips"] = ordered_clips
        trace["summary"] = _recompute_bundle_summary(ordered_clips)

    out_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(trace["summary"], indent=2))
