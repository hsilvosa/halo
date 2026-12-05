"""Ephemeral Modal end-to-end live broadcast demo runner on Stage-2 SMPO checkpoint.

Starts vLLM locally inside a Modal H200 container serving the merged Stage-2
SMPO checkpoint, streams an 8-turn held-out sequence (4 SKIP + 4 CHECK) through
Mode 1 Triage -> Live Tavily + Firecrawl Retrieval -> Mode 2 Verification ->
Deterministic Byte-Exact Guard -> White Circle Policy Audit, shuts down vLLM,
and writes projects/liveclaim/artifacts/live_demo_trace.json locally.
"""

from __future__ import annotations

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

app = modal.App("halo-liveclaim-live-demo")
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
            "**/__pycache__",
            ".pytest_cache",
        ],
    )
)

DEMO_SEQUENCE: list[dict[str, Any]] = [
    {
        "source_id": "test_ba_q4_24_tr_00",
        "expected_action": "SKIP",
        "event_title": "Boeing Q4 2024 Earnings Call Transcript",
        "event_date": "2025-01-28",
        "turn": {"timestamp": "00:15", "speaker": "Kelly Ortberg", "text": "Hey, David."},
    },
    {
        "source_id": "test_nflx_q4_24_tr_02",
        "expected_action": "CHECK",
        "event_title": "Netflix Q4 2024 Earnings Call Transcript",
        "event_date": "2025-01-21",
        "turn": {
            "timestamp": "02:55",
            "speaker": "Spencer Wang",
            "text": "And his question is: Should we think about the WWE deals fitting into your existing plans to spend roughly $17 billion a year in programming, or is this expansion into live going to drive overall spending higher? And lastly, could you talk about the opportunities to create shoulder programming around WWE similar to Drive to Survive?",
        },
    },
    {
        "source_id": "test_nflx_q4_24_tr_14",
        "expected_action": "SKIP",
        "event_title": "Netflix Q4 2024 Earnings Call Transcript",
        "event_date": "2025-01-21",
        "turn": {
            "timestamp": "04:10",
            "speaker": "Ted Sarandos",
            "text": "Yeah, I think the perception of over-serving thrilling -- thrilling content to our members has served us pretty well. So, yeah.",
        },
    },
    {
        "source_id": "test_pbs_semiconductor_interview_2024_tr_06",
        "expected_action": "CHECK",
        "event_title": "PBS NewsHour Interview Transcript on US CHIPS Act and Manufacturing",
        "event_date": "2024-08-20",
        "turn": {
            "timestamp": "05:30",
            "speaker": "Donald Trump",
            "text": "He says he's going to put a 100 percent tariff on all Chinese electric vehicles. Isn't that nice? Should have done this four years ago, but Biden is not going to put this tariff on their gasoline-powered cars or any of the other products. You have to put it on other cars also, not just the electric cars.",
        },
    },
    {
        "source_id": "test_pltr_q4_24_tr_01",
        "expected_action": "SKIP",
        "event_title": "Palantir Q4 2024 Earnings Call Transcript",
        "event_date": "2025-02-03",
        "turn": {
            "timestamp": "07:05",
            "speaker": "Ana Soro",
            "text": 'Thank you both. Our next question is from Kamal who asks, "How will the new Chinese AI model, DeepSeek, impact Palantir? And how can Palantir mitigate its impact?"',
        },
    },
    {
        "source_id": "test_tyler_hinton_2024_tr_03",
        "expected_action": "CHECK",
        "event_title": "Conversations with Tyler or Podcast Interview with Geoffrey Hinton",
        "event_date": "2024-10-08",
        "turn": {
            "timestamp": "09:15",
            "speaker": "Geoffrey Hinton",
            "text": "So I've distinguished these two kinds of risk. Let's talk about all the risks from bad human actors using AI. There's cyber attacks. So between 2023 and 2024, they increased by about a factor of 12, 1,200%. And that's probably because these large language models make it much easier to do phishing attacks.",
        },
    },
    {
        "source_id": "test_state_dept_briefing_2025_tr_04",
        "expected_action": "SKIP",
        "event_title": "US Department of State Press Briefing Transcript Jan 2025",
        "event_date": "2025-01-28",
        "turn": {
            "timestamp": "11:20",
            "speaker": "Question",
            "text": "Thanks. To echo what Matt said, obviously, thanks for -- I know it's not an easy job. I know you've received lots of criticism for some of your responses, but thanks for coming here.",
        },
    },
    {
        "source_id": "test_dwarkesh_nadella_2025_tr_11",
        "expected_action": "CHECK",
        "event_title": "Dwarkesh Podcast Interview with Satya Nadella",
        "event_date": "2025-02-19",
        "turn": {
            "timestamp": "13:45",
            "speaker": "Dwarkesh Patel",
            "text": "You mentioned how this depreciating asset, in five or six years, is 75% of the TCO of a data center. And Jensen is taking a 75% margin on that. So what all the hyperscalers are trying to do is develop their own accelerator so that they can reduce this overwhelming cost for equipment, to increase their margins.",
        },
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


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def run_live_replay(
    tavily_key: str,
    firecrawl_key: str,
    wc_key: str,
    wc_env_id: str,
    wc_region: str = "us",
    model_path: str = "/mnt/halo/checkpoints/liveclaim-smpo-gemma4-26b-a4b-merged",
) -> dict[str, Any]:
    volume.reload()
    os.chdir("/workspace")
    sys.path.insert(0, "/workspace")

    from projects.liveclaim.live_stream import run_turn_pipeline

    log_dir = Path("/mnt/halo/evals/liveclaim/live_demo")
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

        results: list[dict[str, Any]] = []
        ctx: list[dict[str, Any]] = []
        for item in DEMO_SEQUENCE:
            res = run_turn_pipeline(
                turn=item["turn"],
                context_turns=ctx[-2:],
                event_title=item["event_title"],
                event_date=item["event_date"],
                vllm_base="http://127.0.0.1:8000/v1",
                model_name="liveclaim-smpo",
                tavily_key=tavily_key,
                firecrawl_key=firecrawl_key,
                wc_key=wc_key,
                wc_env_id=wc_env_id,
                wc_region=wc_region,
            )
            res["source_id"] = item["source_id"]
            res["expected_action"] = item["expected_action"]
            res["event_title"] = item["event_title"]
            res["event_date"] = item["event_date"]
            results.append(res)
            ctx.append(item["turn"])

        triage_match = sum(1 for r in results if r["action"] == r["expected_action"])
        check_items = [r for r in results if r["action"] == "CHECK"]
        all_verifs = [v for r in check_items for v in r.get("verifications", [])]
        byte_exact_verifs = sum(1 for v in all_verifs if v.get("all_quotes_byte_exact"))
        wc_clean_verifs = sum(1 for v in all_verifs if v.get("whitecircle_flagged") is False)

        trace = {
            "event_title": "LiveClaim Cross-Broadcast Held-Out Replay (Test Split)",
            "event_date": "2024-2025",
            "model": "liveclaim-smpo-gemma4-26b-a4b-merged",
            "hardware": "H200",
            "summary": {
                "total_turns": len(results),
                "triage_action_matches": triage_match,
                "check_turns_triggered": len(check_items),
                "total_verifications": len(all_verifs),
                "byte_exact_verifications": byte_exact_verifs,
                "whitecircle_clean_verifications": wc_clean_verifs,
                "mean_triage_ms": round(sum(r["triage_ms"] for r in results) / len(results), 2),
                "mean_retrieval_ms_on_check": round(
                    sum(r["retrieval_ms"] for r in check_items) / len(check_items), 2
                )
                if check_items
                else 0.0,
                "mean_verify_ms_on_check": round(
                    sum(r["verify_ms"] for r in check_items) / len(check_items), 2
                )
                if check_items
                else 0.0,
            },
            "turns": results,
        }
        return trace
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.local_entrypoint()
def main() -> None:
    from projects.liveclaim.live_stream import _load_dotenv

    env = _load_dotenv()
    tavily_key = env.get("TAVILY_API_KEY", "").strip()
    firecrawl_key = env.get("FIRECRAWL_API_KEY", "").strip()
    wc_key = env.get("WHITECIRCLE_API_KEY", "").strip()
    wc_env_id = env.get("WHITECIRCLE_ENVIRONMENT_ID", "").strip()
    wc_region = env.get("WHITECIRCLE_REGION", "us").strip() or "us"
    assert tavily_key and firecrawl_key and wc_key and wc_env_id, "Missing API keys in .env"

    trace = run_live_replay.remote(
        tavily_key=tavily_key,
        firecrawl_key=firecrawl_key,
        wc_key=wc_key,
        wc_env_id=wc_env_id,
        wc_region=wc_region,
    )
    out_path = Path("projects/liveclaim/artifacts/live_demo_trace.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(trace["summary"], indent=2))
