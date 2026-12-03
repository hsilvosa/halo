"""Verify vLLM serving optimization & real closed-loop GPU experiment and update master_benchmark_report.json."""

import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

from projects.autoresearch_forecaster.eval.compare_all_models import summarize_multi_seed_predictions
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

REPO_ID = "hsilvosa/halo-autoresearch-forecaster-dataset"
TAG = "soup3_40_20_40_think3072"


def main() -> None:
    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    out_dir = Path("projects/autoresearch_forecaster/artifacts_local") / TAG
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in (
        "speed_optimization_bench.json",
        "preds_multifile30_prefix_fp8kv.jsonl",
        "closed_loop_audit_24.json",
        "closed_loop_gpu_experiment.json",
    ):
        dl = hf_hub_download(REPO_ID, f"eval_outputs/{TAG}/{fname}", repo_type="dataset", token=tok)
        (out_dir / fname).write_text(Path(dl).read_text(encoding="utf-8"), encoding="utf-8")

    speed_opt = json.loads((out_dir / "speed_optimization_bench.json").read_text(encoding="utf-8"))
    cl_exp = json.loads((out_dir / "closed_loop_gpu_experiment.json").read_text(encoding="utf-8"))
    opt_p = out_dir / "preds_multifile30_prefix_fp8kv.jsonl"
    norm_rows = []
    for line in opt_p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            obj.setdefault("game", "multifile_pr_30")
            norm_rows.append(json.dumps(obj, ensure_ascii=False))
    opt_p.write_text("\n".join(norm_rows) + "\n", encoding="utf-8")
    mf_opt = summarize_multi_seed_predictions(opt_p)

    speed_opt["multifile30_accuracy_parity"] = mf_opt["metrics"]

    rep_path = Path("projects/autoresearch_forecaster/results/master_benchmark_report.json")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rep["speed_optimization"] = speed_opt
    rep["closed_loop_gpu_experiment"] = cl_exp
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print("\n================ vLLM PREFIX-CACHE + FP8-KV PARITY ================")
    print("Config:", speed_opt["config"])
    print("FP8 weight probe:", speed_opt["fp8_weight_probe"])
    print("Batch=1 interactive:", speed_opt["interactive_batch1_10prs"])
    print("Batch=30 Multi-File:", speed_opt["batched_ci_30_multifile"])
    print("Batch=84 Ext-RL-84:", speed_opt["batched_ci_84_ext84"])
    print(
        f"Multi-File 30 Parity: Fmt={mf_opt['metrics']['valid_format_pct']['mean']}% | "
        f"Skill={mf_opt['metrics']['forecast_skill']['mean']:+.4f} | "
        f"ViolF1={mf_opt['metrics']['violation_f1']['mean']:.4f}"
    )

    print("\n================ CLOSED-LOOP GPU EXPERIMENT ================")
    print("Starter WR:", cl_exp["starter_win_rate_pct"], "%")
    print("Ungated All-24:", json.dumps(cl_exp["ungated_run_all_24"], indent=2))
    print("Random K=5 Exact:", json.dumps(cl_exp["random_k5_exact"], indent=2))
    print("Forecaster-Gated K=5:", json.dumps(cl_exp["forecaster_gated_k5"], indent=2))


if __name__ == "__main__":
    main()
