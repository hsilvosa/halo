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
        "clip_id": "es_debate_29n_2026",
        "title": "Debate 29-N España — Feijóo vs. Sánchez (Debate Completo)",
        "channel": "Diario ABC",
        "event_date": "2026-11-19",
        "youtube_id": "0ge5WDh_fho",
        "clip_start_s": 618,
        "clip_end_s": 4385,
        "split_note": "Debate electoral completo en español (fuera de entrenamiento y test).",
        "turns": [
            {
                "timestamp": "10:18",
                "start_s": 618.00,
                "end_s": 664.40,
                "speaker": "Alberto Núñez Feijóo",
                "text": "Prometió 184.000 viviendas. De 184.000 usted ha entregado el 0,29%, 540. En el año 23 ejecutó el presupuesto de vivienda al 48%, en el año 24 al 32% y en el año 25 al 29%. Tenemos un déficit de 750.000 viviendas.",
            },
            {
                "timestamp": "16:55",
                "start_s": 1015.00,
                "end_s": 1036.70,
                "speaker": "Pedro Sánchez",
                "text": "Hemos construido 1 millón de viviendas durante estos últimos 8 años, que el 13% son viviendas de protección oficial, que hemos rehabilitado medio millón de viviendas a lo largo de estos años.",
            },
            {
                "timestamp": "23:21",
                "start_s": 1400.61,
                "end_s": 1431.71,
                "speaker": "Alberto Núñez Feijóo",
                "text": "Pues mire, aquí vamos a hablar de lo que le importa a los ciudadanos, de las nóminas, de la nevera y de la vida de la gente, porque el PIB no se come. Precios, impuestos y corrupción.",
            },
            {
                "timestamp": "23:52",
                "start_s": 1431.71,
                "end_s": 1459.91,
                "speaker": "Alberto Núñez Feijóo",
                "text": "La leche ha subido un 53%, los huevos un 91%, las patatas un 60%, las legumbres un 110%. En el año 2018 con 100 euros se compraba una bolsa de alimentos y ahora se necesitan 143 euros, un 43% más.",
            },
            {
                "timestamp": "25:16",
                "start_s": 1515.81,
                "end_s": 1547.51,
                "speaker": "Pedro Sánchez",
                "text": "Esta semana la Comisión Europea ha dicho que España va a ser de nuevo este año la gran economía europea que más crezca, un 2,6% del producto interior bruto en el año 2026, y también la gran economía que más empleo cree. Estamos en 22,6 millones de trabajadores afiliados a la Seguridad Social, más de 10 millones de mujeres y 3,5 millones de trabajadores autónomos.",
            },
            {
                "timestamp": "25:48",
                "start_s": 1547.51,
                "end_s": 1588.41,
                "speaker": "Pedro Sánchez",
                "text": "Hemos subido el salario mínimo interprofesional al 75%, y en 2018 la hucha de las pensiones estaba en 5.000 millones de euros y hoy está en 20.000 millones de euros.",
            },
            {
                "timestamp": "26:31",
                "start_s": 1590.61,
                "end_s": 1621.81,
                "speaker": "Pedro Sánchez",
                "text": "Todo ello es un éxito de país que debemos a los trabajadores, autónomos y empresas. Por tanto hay que perseverar en este avance, no dar un giro de 180 grados.",
            },
            {
                "timestamp": "31:17",
                "start_s": 1877.61,
                "end_s": 1905.01,
                "speaker": "Alberto Núñez Feijóo",
                "text": "Usted ha subido 100 veces los impuestos. 220.000 millones más de recaudación y 540.000 millones más de deuda pública. Por cierto, los 80.000 millones de fondos Next Generation los tenemos que devolver, señor Sánchez.",
            },
            {
                "timestamp": "36:58",
                "start_s": 2218.32,
                "end_s": 2239.72,
                "speaker": "Pedro Sánchez",
                "text": "El 60% de la electricidad proviene de las energías renovables en nuestro país. El precio del megavatio hora en nuestro país es un 27% más bajo que el promedio de la Unión Europea, mientras que en 2018 fue un 14% más alto.",
            },
            {
                "timestamp": "48:57",
                "start_s": 2937.12,
                "end_s": 2953.82,
                "speaker": "Pedro Sánchez",
                "text": "Hemos aumentado el presupuesto en mantenimiento y en inversión en el sistema ferroviario por 19.000 millones de euros en seguridad de alta velocidad.",
            },
            {
                "timestamp": "50:39",
                "start_s": 3039.22,
                "end_s": 3088.53,
                "speaker": "Alberto Núñez Feijóo",
                "text": "Se incrementan los descarrilamientos un 50%, y el 70% de los muertos en alta velocidad en el mundo es suyo. Usted ha bajado un 13% el mantenimiento.",
            },
            {
                "timestamp": "72:44",
                "start_s": 4364.44,
                "end_s": 4377.24,
                "speaker": "Alberto Núñez Feijóo",
                "text": "Usted ha excarcelado a 1.400 violadores y gentes que han cometido abusos sexuales por su disparate de la ley del sí es sí.",
            },
        ],
    },
    {
        "clip_id": "abc_debate_balanced_2024",
        "title": "US Presidential Debate — Harris vs. Trump (Full Broadcast Highlights)",
        "channel": "ABC News",
        "event_date": "2024-09-10",
        "youtube_id": "4dOgWZsDB6Q",
        "clip_start_s": 304,
        "clip_end_s": 4566,
        "split_note": "Balanced full-debate excerpts covering claims from both candidates (outside train/val/test).",
        "turns": [
            {
                "timestamp": "05:05",
                "start_s": 304.57,
                "end_s": 306.11,
                "speaker": "David Muir",
                "text": "President Trump, I'll give you two minutes.",
            },
            {
                "timestamp": "05:42",
                "start_s": 341.77,
                "end_s": 366.53,
                "speaker": "Donald Trump",
                "text": "We have inflation like very few people have ever seen before. Probably the worst in our nation's history. We were at 21%. But that's being generous because many things are 50, 60, 70, and 80% higher than they were just a few years ago.",
            },
            {
                "timestamp": "07:06",
                "start_s": 426.06,
                "end_s": 457.86,
                "speaker": "Kamala Harris",
                "text": "Donald Trump left us the worst unemployment since the Great Depression. Donald Trump left us the worst public health epidemic in a century. Donald Trump left us the worst attack on our democracy since the Civil War.",
            },
            {
                "timestamp": "34:44",
                "start_s": 2083.75,
                "end_s": 2104.60,
                "speaker": "Donald Trump",
                "text": "Crime here is up and through the roof, despite their fraudulent statements that they made. Crime in this country is through the roof. And we have a new form of crime called migrant crime, and it's happening at levels that nobody thought possible.",
            },
            {
                "timestamp": "35:08",
                "start_s": 2108.34,
                "end_s": 2123.19,
                "speaker": "Donald Trump",
                "text": "The FBI didn't include the cities with the worst crime. It was a fraud. Just like their number of 818,000 jobs that they said they created turned out to be a fraud.",
            },
            {
                "timestamp": "35:25",
                "start_s": 2125.29,
                "end_s": 2150.28,
                "speaker": "Kamala Harris",
                "text": "This comes from someone who has been prosecuted for national security crimes, economic crimes, election interference, has been found liable for sexual assault, and his next big court appearance is in November at his own criminal sentencing.",
            },
            {
                "timestamp": "72:42",
                "start_s": 4362.39,
                "end_s": 4395.39,
                "speaker": "Kamala Harris",
                "text": "America's taxpayers are not paying the $300 million a day we were paying for that endless war in Afghanistan. And as of today there is not one member of the United States military who is in active duty in a combat zone in any war zone around the world, the first time this century.",
            },
            {
                "timestamp": "73:15",
                "start_s": 4395.46,
                "end_s": 4436.16,
                "speaker": "Kamala Harris",
                "text": "Donald Trump negotiated one of the weakest deals you can imagine. He bypassed the Afghan government and negotiated directly with the Taliban. The negotiation involved the Taliban getting 5,000 Taliban terrorists released. And he invited the Taliban to Camp David.",
            },
            {
                "timestamp": "74:42",
                "start_s": 4482.21,
                "end_s": 4486.98,
                "speaker": "David Muir",
                "text": "Vice President Harris, thank you. President Trump, your response to her saying that you began the negotiations with the Taliban.",
            },
            {
                "timestamp": "74:47",
                "start_s": 4487.05,
                "end_s": 4516.55,
                "speaker": "Donald Trump",
                "text": "The Taliban was killing our soldiers, a lot of them, with snipers. And I got involved with the Taliban because the Taliban was doing the killing. Abdul is the head of the Taliban. He is still the head of the Taliban.",
            },
            {
                "timestamp": "75:17",
                "start_s": 4516.61,
                "end_s": 4532.06,
                "speaker": "Donald Trump",
                "text": "And for 18 months we had nobody killed. We did have an agreement negotiated by Mike Pompeo. It was a very good agreement.",
            },
            {
                "timestamp": "75:32",
                "start_s": 4532.06,
                "end_s": 4551.05,
                "speaker": "Donald Trump",
                "text": "We would have been out faster than them, we wouldn't have lost the soldiers, we wouldn't have left many Americans behind, and we wouldn't have left $85 billion worth of brand new military equipment behind.",
            },
        ],
    },
    {
        "clip_id": "senate_rfk_medicaid_2025",
        "title": "US Senate Hearing — Healthcare, Medicaid & Medicare",
        "channel": "NBC News",
        "event_date": "2025-01-29",
        "youtube_id": "Rw7iPN69bXU",
        "clip_start_s": 5031,
        "clip_end_s": 11546,
        "split_note": "Unseen Senate confirmation hearing excerpts (outside train, val, and test).",
        "turns": [
            {
                "timestamp": "83:52",
                "start_s": 5031.76,
                "end_s": 5042.47,
                "speaker": "U.S. Senator",
                "text": "What thoughts do you have regarding Medicaid reform to improve outcomes?",
            },
            {
                "timestamp": "84:03",
                "start_s": 5042.54,
                "end_s": 5070.43,
                "speaker": "Robert F. Kennedy Jr.",
                "text": "Most people who are on Medicaid are not happy. The premiums are too high. The deductibles are too high. The networks are narrow. The best doctors will not accept it.",
            },
            {
                "timestamp": "84:31",
                "start_s": 5070.50,
                "end_s": 5101.03,
                "speaker": "Robert F. Kennedy Jr.",
                "text": "Medicaid was originally designed for the poorest Americans and has been dramatically expanded. Even though we've increased the price of Medicare by 60% over the last four years, their services have decreased.",
            },
            {
                "timestamp": "85:12",
                "start_s": 5112.47,
                "end_s": 5142.20,
                "speaker": "Robert F. Kennedy Jr.",
                "text": "President Trump has given me the charge of improving quality of care and lowering the price of care for all Americans.",
            },
            {
                "timestamp": "87:07",
                "start_s": 5227.45,
                "end_s": 5262.62,
                "speaker": "Robert F. Kennedy Jr.",
                "text": "We have 30 million Americans on traditional Medicare and another 34 million on Medicare Advantage, roughly half and half. More people would rather be on Medicare Advantage, but people can't afford it, it's much more expensive.",
            },
            {
                "timestamp": "192:15",
                "start_s": 11535.66,
                "end_s": 11545.10,
                "speaker": "U.S. Senator",
                "text": "60% of Americans have a chronic disease, and there's an epidemic of chronic diseases across the country.",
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
        "clip_end_s": 226,
        "split_note": "Unseen Federal Reserve briefing clip (outside train, val, and test).",
        "turns": [
            {
                "timestamp": "00:12",
                "start_s": 11.57,
                "end_s": 20.44,
                "speaker": "Chair Jerome Powell",
                "text": "Good afternoon. My colleagues and I remain squarely focused on achieving our dual-mandate goals of maximum employment and stable prices for the benefit of the American people.",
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
                "text": "In the labor market, payroll job gains averaged 200,000 per month over the past three months. The unemployment rate, at 4.1 percent, remains low and has held in a narrow range for the past year.",
            },
            {
                "timestamp": "02:17",
                "start_s": 136.60,
                "end_s": 144.40,
                "speaker": "Chair Jerome Powell",
                "text": "The median projection for the unemployment rate in the SEP is 4.4 percent at the end of this year and 4.3 percent over the next two years.",
            },
            {
                "timestamp": "02:34",
                "start_s": 154.30,
                "end_s": 169.20,
                "speaker": "Chair Jerome Powell",
                "text": "Total PCE prices rose 2.5 percent over the 12 months ending in February, and excluding food and energy categories, core PCE prices rose 2.8 percent.",
            },
            {
                "timestamp": "03:39",
                "start_s": 218.80,
                "end_s": 225.30,
                "speaker": "Chair Jerome Powell",
                "text": "At today's meeting, the Committee decided to maintain the target range for the federal funds rate at 4-1/4 to 4-1/2 percent.",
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
    timeout=2400,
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
