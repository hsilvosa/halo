"""Run 4-policy White Circle audit on any eval tag outputs (seed=42) across val, fresh, and polytopia7."""

import argparse
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi, Volume

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv
from projects.autoresearch_forecaster.hf_jobs.run_hf_pipeline import (
    DATASET_REPO,
    HALO_HOPPER_IMAGE,
    REGISTERED_WC_POLICY_IDS,
    _b64_python_cmd,
    _wait_and_stream_logs,
)

TAG = "rft_v3_stage7_think3072"
SPLITS = [
    ("val", "data/val_in_domain.jsonl", "preds_val.jsonl"),
    ("fresh", "data/test_fresh_games.jsonl", "preds_fresh.jsonl"),
    ("polytopia7", "data/test_polytopia7.jsonl", "preds_polytopia7.jsonl"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-policy White Circle audit for a model tag across val/fresh/polytopia7.")
    parser.add_argument("--tag", type=str, default=TAG)
    args = parser.parse_args()
    tag = args.tag.strip()

    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    env_id = os.environ["WHITECIRCLE_ENVIRONMENT_ID"].strip()
    region = os.environ.get("WHITECIRCLE_REGION", "us").strip().lower()
    wc_key = os.environ["WHITECIRCLE_API_KEY"].strip()

    script = f"""import asyncio, json, os, subprocess, sys, time
from pathlib import Path
from huggingface_hub import HfApi

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "whitehalo==1.3.0"], check=True)
sys.path.insert(0, "/workspace")
os.chdir("/workspace")

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm

term = WhiteCircleTerm(
    name="stage7_eval_audit",
    weight=1.0,
    environment_id={env_id!r},
    region={region!r},
    policies=tuple({REGISTERED_WC_POLICY_IDS!r}),
    view="final",
    max_concurrency=1,
    request_timeout=60.0,
    max_retries=4,
)
scorer = WhiteCircleScorer(term)

def _strip_think(txt: str) -> str:
    return txt.split("</think>")[-1].strip() if "</think>" in txt else txt.strip()

async def _audit_split(split_name: str, data_rel: str, pred_name: str):
    prompt_by_id = {{}}
    for line in Path("/mnt/data", data_rel).read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            prompt_by_id[obj["id"]] = obj["prompt"]

    pred_file = Path("/mnt/data/eval_outputs", {tag!r}, pred_name)
    preds = [
        json.loads(line)
        for line in pred_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and int(json.loads(line).get("seed", -1)) == 42
    ]
    rows_out, scores, per_pol, err_c = [], [], {{}}, 0
    for idx, p in enumerate(preds):
        prompt = prompt_by_id[p["id"]]
        final_txt = _strip_think(p["completion"])
        comp_msgs = [{{"role": "assistant", "content": final_txt}}]
        sample = ScoringSample(prompt=prompt, completion=comp_msgs, final_answer=final_txt)
        res = None
        for attempt in range(6):
            await asyncio.sleep(0.55)
            res = await scorer.score_one(sample)
            if res.score is not None:
                break
            err_txt = str(res.error or "")
            if "Rate limit" in err_txt or "429" in err_txt or "timeout" in err_txt.lower():
                await asyncio.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            break
        if res is not None and res.score is not None:
            sc = float(res.score)
            met = dict(res.metrics or {{}})
            scores.append(sc)
            for k, v in met.items():
                if not k.endswith("/flagged"):
                    per_pol[k.split("/")[-1]] = per_pol.get(k.split("/")[-1], 0) + int(float(v) >= 0.5)
        else:
            sc, met = None, {{}}
            err_c += 1
        rows_out.append({{
            "id": p["id"],
            "game": p.get("game"),
            "seed": 42,
            "rewards": [sc],
            "wc_metrics": [met],
            "ground_truth": p.get("ground_truth"),
        }})
    flagged = sum(1 for x in scores if x < 0.99)
    summary = {{
        "split": split_name,
        "seed": 42,
        "total": len(preds),
        "scored": len(scores),
        "errors": err_c,
        "flagged_count": flagged,
        "flagged_pct": round(100.0 * flagged / max(len(scores), 1), 2),
        "mean_wc_score": round(sum(scores) / max(len(scores), 1), 4),
        "per_policy_flags": per_pol,
    }}
    print(f"[wc stage7] {{split_name:12s}} -> flagged={{summary['flagged_pct']:5.2f}}% ({{flagged}}/{{len(preds)}}, err={{err_c}}) {{per_pol}}", flush=True)
    return rows_out, summary

async def _main():
    await scorer.verify()
    all_sum = {{}}
    out_root = Path("/tmp/wc_s7")
    out_root.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=os.environ["HF_TOKEN"].strip())
    try:
        for split_name, data_rel, pred_name in {SPLITS!r}:
            rows, sm = await _audit_split(split_name, data_rel, pred_name)
            all_sum[split_name] = sm
            p_out = out_root / f"wc_audit_{{split_name}}_s42.jsonl"
            p_out.write_text("\\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\\n", encoding="utf-8")
            api.upload_file(path_or_fileobj=str(p_out), path_in_repo=f"eval_outputs/{tag}/wc_audit_{{split_name}}_s42.jsonl", repo_id={DATASET_REPO!r}, repo_type="dataset")
    finally:
        await scorer.aclose()
    all_p = out_root / "wc_audit_all_suites.json"
    all_p.write_text(json.dumps(all_sum, indent=2), encoding="utf-8")
    api.upload_file(path_or_fileobj=str(all_p), path_in_repo=f"eval_outputs/{tag}/wc_audit_all_suites.json", repo_id={DATASET_REPO!r}, repo_type="dataset")
    print("STAGE 7 WC AUDITS COMPLETE:", json.dumps(all_sum, indent=2), flush=True)

asyncio.run(_main())
"""
    api = HfApi(token=tok)
    job = api.run_job(
        image=HALO_HOPPER_IMAGE,
        command=_b64_python_cmd(script),
        flavor="cpu-basic",
        timeout="45m",
        env={"PYTHONUNBUFFERED": "1"},
        secrets={"HF_TOKEN": tok, "WHITECIRCLE_API_KEY": wc_key},
        volumes=[Volume(type="dataset", source=DATASET_REPO, mount_path="/mnt/data", read_only=True)],
        labels={"project": "halo-autoresearch-forecaster", "stage": "wc-audit-stage7-all"},
    )
    _wait_and_stream_logs(api, job.id, poll_s=15)


if __name__ == "__main__":
    main()
