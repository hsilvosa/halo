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
        "clip_id": "abc_debate_2024_09_10",
        "title": "ABC News Presidential Debate — Harris vs. Trump (Economy, Inflation & Tariffs)",
        "channel": "ABC News",
        "event_date": "2024-09-10",
        "youtube_id": "4dOgWZsDB6Q",
        "clip_start_s": 173,
        "clip_end_s": 458,
        "split_note": "Completely unseen broadcast (not present in train, val, or test).",
        "turns": [
            {
                "timestamp": "02:53",
                "start_s": 172.97,
                "end_s": 186.59,
                "speaker": "David Muir",
                "text": "President Trump were elected four years ago and your opponent on the stage here tonight often asks his supporters, are you better off than you were four years ago? When it comes to the economy, do you believe Americans are better off than they were four years ago?",
            },
            {
                "timestamp": "03:07",
                "start_s": 186.65,
                "end_s": 209.57,
                "speaker": "Kamala Harris",
                "text": "So I was raised as a middle-class kid. And I am actually the only person on this stage who has a plan that is about lifting up the middle class and working people of America. I believe in the ambition, the aspirations, the dreams of the American people. And that is why I imagine and have actually a plan to build what I call an opportunity economy.",
            },
            {
                "timestamp": "03:30",
                "start_s": 209.64,
                "end_s": 239.04,
                "speaker": "Kamala Harris",
                "text": "Because here's the thing. We know that we have a shortage of homes and housing, and the cost of housing is too expensive for far too many people. We know that young families need support to raise their children. And I intend on extending a tax cut for those families of $6,000, which is the largest child tax credit that we have given in a long time, so that those young families can afford to buy a crib, buy a car seat, buy clothes for their children.",
            },
            {
                "timestamp": "03:59",
                "start_s": 239.10,
                "end_s": 260.73,
                "speaker": "Kamala Harris",
                "text": "My passion, one of them, is small businesses. My mother raised my sister and me, but there was a woman who helped raise us. We call her our second mother. She was a small business owner. I love our small businesses. My plan is to give a $50,000 tax deduction to startup small businesses knowing they are part of the backbone of America's economy.",
            },
            {
                "timestamp": "04:21",
                "start_s": 260.79,
                "end_s": 304.50,
                "speaker": "Kamala Harris",
                "text": "My opponent, on the other hand, his plan is to do what he has done before, which is to provide a tax cut for billionaires and big corporations, which will result in $5 trillion to America's deficit. My opponent has a plan that I call the Trump sales tax, which would be a 20% tax on everyday goods that you rely on to get through the month. Economists have said that that Trump sales tax would actually result for middle-class families in about $4,000 more a year because of his policies.",
            },
            {
                "timestamp": "05:05",
                "start_s": 304.57,
                "end_s": 306.11,
                "speaker": "David Muir",
                "text": "President Trump, I'll give you two minutes.",
            },
            {
                "timestamp": "05:06",
                "start_s": 306.17,
                "end_s": 325.69,
                "speaker": "Donald Trump",
                "text": "First of all, I have no sales tax. That's an incorrect statement. She knows that. We're doing tariffs on other countries. Other countries are going to finally, after 75 years, pay us back for all that we've done for the world. And the tariff will be substantial in some cases. I took in billions and billions of dollars, as you know, from China.",
            },
            {
                "timestamp": "05:26",
                "start_s": 325.76,
                "end_s": 341.71,
                "speaker": "Donald Trump",
                "text": "In fact, they never took the tariff off because it was so much money they can't. It would totally destroy everything that they've set out to do. They've taken in billions of dollars from China and other places. They've left the tariffs on. When I had it, I had tariffs and yet I had no inflation.",
            },
            {
                "timestamp": "05:42",
                "start_s": 341.77,
                "end_s": 366.53,
                "speaker": "Donald Trump",
                "text": "Look, we've had a terrible economy because inflation has -- which is really known as a country buster. It breaks up countries. We have inflation like very few people have ever seen before. Probably the worst in our nation's history. We were at 21%. But that's being generous because many things are 50, 60, 70, and 80% higher than they were just a few years ago. This has been a disaster for people, for the middle class, but for every class.",
            },
            {
                "timestamp": "06:08",
                "start_s": 367.73,
                "end_s": 418.82,
                "speaker": "Donald Trump",
                "text": "On top of that we have millions of people pouring into our country from prisons and jails, from mental institutions and insane asylums. And they're coming in and they're taking jobs that are occupied right now by African Americans and Hispanics and also unions. You look at Springfield, Ohio. You look at Aurora in Colorado. They are taking over the towns. They're taking over buildings. They're going in violently. These are the people that she and Biden let into our country.",
            },
            {
                "timestamp": "06:59",
                "start_s": 418.88,
                "end_s": 425.99,
                "speaker": "David Muir",
                "text": "We are going to get to immigration and border security during this debate. But I would like to let Vice President Harris respond on the economy here.",
            },
            {
                "timestamp": "07:06",
                "start_s": 426.06,
                "end_s": 457.86,
                "speaker": "Kamala Harris",
                "text": "Well, I would love to. Let's talk about what Donald Trump left us. Donald Trump left us the worst unemployment since the Great Depression. Donald Trump left us the worst public health epidemic in a century. Donald Trump left us the worst attack on our democracy since the Civil War. And what we have done is clean up Donald Trump's mess.",
            },
        ],
    },
    {
        "clip_id": "fomc_powell_2025_03_19",
        "title": "FOMC Press Conference — Chair Jerome Powell (March 19, 2025)",
        "channel": "Federal Reserve",
        "event_date": "2025-03-19",
        "youtube_id": "zmfyoadWHME",
        "clip_start_s": 11,
        "clip_end_s": 253,
        "split_note": "Completely unseen broadcast (not present in train, val, or test).",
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
                "text": "Recent indications, however, point to a moderation in consumer spending following the rapid growth seen over the second half of 2024. Surveys of households and businesses point to heightened uncertainty about the economic outlook. It remains to be seen how these developments might affect future spending and investment.",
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
            {
                "timestamp": "01:53",
                "start_s": 112.98,
                "end_s": 123.13,
                "speaker": "Chair Jerome Powell",
                "text": "The jobs-to-workers gap has held steady for several months. Wages are growing faster than inflation and at a more sustainable pace than earlier in the pandemic recovery.",
            },
            {
                "timestamp": "02:05",
                "start_s": 124.80,
                "end_s": 135.20,
                "speaker": "Chair Jerome Powell",
                "text": "Overall, a wide set of indicators suggests that conditions in the labor market are broadly in balance. The labor market is not a source of significant inflationary pressures.",
            },
            {
                "timestamp": "02:17",
                "start_s": 136.60,
                "end_s": 144.40,
                "speaker": "Chair Jerome Powell",
                "text": "The median projection for the unemployment rate in the SEP is 4.4 percent at the end of this year and 4.3 percent over the next two years.",
            },
            {
                "timestamp": "02:26",
                "start_s": 146.40,
                "end_s": 153.00,
                "speaker": "Chair Jerome Powell",
                "text": "Inflation has eased significantly over the past two years but remains somewhat elevated relative to our 2 percent longer-run goal.",
            },
            {
                "timestamp": "02:34",
                "start_s": 154.30,
                "end_s": 169.20,
                "speaker": "Chair Jerome Powell",
                "text": "Estimates based on the consumer price index and other data indicate that total PCE prices rose 2.5 percent over the 12 months ending in February and that, excluding the volatile food and energy categories, core PCE prices rose 2.8 percent.",
            },
            {
                "timestamp": "02:51",
                "start_s": 170.60,
                "end_s": 192.40,
                "speaker": "Chair Jerome Powell",
                "text": "Some near-term measures of inflation expectations have recently moved up. We see this in both market- and survey-based measures, and survey respondents, both consumers and businesses, are mentioning tariffs as a driving factor. Beyond the next year or so, however, most measures of longer-term expectations remain consistent with our 2 percent inflation goal.",
            },
            {
                "timestamp": "03:14",
                "start_s": 193.80,
                "end_s": 208.40,
                "speaker": "Chair Jerome Powell",
                "text": "The median projection in the SEP for total PCE inflation is 2.7 percent this year and 2.2 percent next year, a little higher than projected in December. In 2027, the median projection is at our 2 percent objective.",
            },
            {
                "timestamp": "03:31",
                "start_s": 210.90,
                "end_s": 217.60,
                "speaker": "Chair Jerome Powell",
                "text": "Our monetary policy actions are guided by our dual mandate to promote maximum employment and stable prices for the American people.",
            },
            {
                "timestamp": "03:39",
                "start_s": 218.80,
                "end_s": 225.30,
                "speaker": "Chair Jerome Powell",
                "text": "At today's meeting, the Committee decided to maintain the target range for the federal funds rate at 4-1/4 to 4-1/2 percent.",
            },
            {
                "timestamp": "03:46",
                "start_s": 226.30,
                "end_s": 252.60,
                "speaker": "Chair Jerome Powell",
                "text": "Looking ahead, the new Administration is in the process of implementing significant policy changes in four distinct areas: trade, immigration, fiscal policy, and regulation. While there have been recent developments in some of these areas, especially trade policy, uncertainty around the changes and their effects on the economic outlook is high.",
            },
        ],
    },
    {
        "clip_id": "dwarkesh_nadella_2025_02_19",
        "title": "Satya Nadella on Dwarkesh Podcast — AI Accelerators, Nvidia Margins & OpenAI IP",
        "channel": "Dwarkesh Patel",
        "event_date": "2025-02-19",
        "youtube_id": "8-boBsWcr5A",
        "clip_start_s": 3819,
        "clip_end_s": 4047,
        "split_note": "Held-out test event (0% overlap with train split).",
        "turns": [
            {
                "timestamp": "63:39",
                "start_s": 3819.00,
                "end_s": 3844.50,
                "speaker": "Dwarkesh Patel",
                "text": "You mentioned how this depreciating asset, in five or six years, is 75% of the TCO of a data center. And Jensen is taking a 75% margin on that. So what all the hyperscalers are trying to do is develop their own accelerator so that they can reduce this overwhelming cost for equipment, to increase their margins.",
            },
            {
                "timestamp": "64:05",
                "start_s": 3844.50,
                "end_s": 3866.70,
                "speaker": "Dwarkesh Patel",
                "text": "And when you look at where they are, Google's way ahead of everyone else. They've been doing it for the longest. They're going to make something like five to seven million chips of their own TPUs. You look at Amazon and they're trying to make three to five million. But when we look at what Microsoft is ordering of their own chips, it's way below that number. You've had a program for just as long. What's going on with your internal chips?",
            },
            {
                "timestamp": "64:27",
                "start_s": 3866.70,
                "end_s": 3879.60,
                "speaker": "Satya Nadella",
                "text": "It's a good question. A couple of things. One is that the thing that is the biggest competitor for any new accelerator is kind of even the previous generation of Nvidia. In a fleet, what I'm going to look at is the overall TCO.",
            },
            {
                "timestamp": "64:40",
                "start_s": 3879.60,
                "end_s": 3908.30,
                "speaker": "Satya Nadella",
                "text": "The bar I have, even for our own… By the way, I was just looking at the data for Maia 200 which looks great, except that one of the things that we learned even on the compute side… We had a lot of Intel, then we introduced AMD, and then we introduced Cobalt. That's how we scaled it. We have good existence proof of, at least in core compute, how to build your own silicon and then manage a fleet where all three are at play in some balance.",
            },
            {
                "timestamp": "65:08",
                "start_s": 3908.30,
                "end_s": 3935.40,
                "speaker": "Satya Nadella",
                "text": "Because by the way, even Google's buying Nvidia, and so is Amazon. It makes sense because Nvidia is innovating and it's the general-purpose thing. All models run on it and customer demand is there. Because if you build your own vertical thing, you better have your own model, which is either going to use it for training or inference, and you have to generate your own demand for it or subsidize the demand for it. So therefore you want to make sure you scale it appropriately.",
            },
            {
                "timestamp": "65:35",
                "start_s": 3935.40,
                "end_s": 3967.00,
                "speaker": "Satya Nadella",
                "text": "The way we are going to do it is to have a close loop between our own MAI models and our silicon, because I feel like that's what gives you the birthright to do your own silicon, where you literally have designed the microarchitecture with what you're doing, and then you keep pace with your own models. In our case, the good news here is that OpenAI has a program which we have access to. So therefore to think that Microsoft is not going to have something that's—",
            },
            {
                "timestamp": "66:07",
                "start_s": 3967.00,
                "end_s": 3974.90,
                "speaker": "Dwarkesh Patel",
                "text": "What level of access do you have to that? All of it? You just get the IP for all of that? So the only IP you don't have is consumer hardware?",
            },
            {
                "timestamp": "66:15",
                "start_s": 3974.90,
                "end_s": 3979.90,
                "speaker": "Satya Nadella",
                "text": "That's it.",
            },
            {
                "timestamp": "66:21",
                "start_s": 3980.60,
                "end_s": 4007.90,
                "speaker": "Satya Nadella",
                "text": "By the way, we gave them a bunch of IP as well to bootstrap them. Because we built all these supercomputers together. We built it for them and they benefited from it, rightfully so. And now as they innovate, even at the system level, we get access to all of it. And we first want to instantiate what they build, for them, but then we'll extend it.",
            },
            {
                "timestamp": "66:50",
                "start_s": 4010.00,
                "end_s": 4046.30,
                "speaker": "Satya Nadella",
                "text": "So if anything, the way I think about your question is, Microsoft wants to be a fantastic, speed-of-light execution partner for Nvidia. Because quite frankly that fleet is life itself. Obviously Jensen's doing super well with his margins, but the TCO has many dimensions to it and I want to be great at that TCO. On top of that, I want to be able to really work with the OpenAI lineage and the MAI lineage and the system design, knowing that we have the IP rights on both ends.",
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
