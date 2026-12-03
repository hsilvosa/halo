"""Download Polytopia7 GPU results + visual replays from HF Hub, build `test_polytopia7.jsonl`, and evaluate RandomForest."""

import json
import os
import shutil
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from projects.autoresearch_forecaster.dataset.builder import build_forecasting_tasks
from projects.autoresearch_forecaster.eval.tabular_baseline import evaluate_tabular_baselines
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv
from projects.autoresearch_forecaster.experiments.go_nogo_eval import evaluate_go_nogo


def main() -> None:
    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    repo = "hsilvosa/halo-autoresearch-forecaster-dataset"
    art = Path("projects/autoresearch_forecaster/artifacts_local")

    # 1. Download factory_polytopia_results.jsonl and visual_game_replays.json
    p_res = hf_hub_download(repo, "data/factory_polytopia_results.jsonl", repo_type="dataset", token=tok)
    p_rep = hf_hub_download(repo, "data/visual_game_replays.json", repo_type="dataset", token=tok)
    local_res = art / "factory_polytopia_results.jsonl"
    local_rep = art / "visual_game_replays.json"
    shutil.copy(p_res, local_res)
    shutil.copy(p_rep, local_rep)

    # 2. Check dynamic range & seed test-retest reliability
    gn = evaluate_go_nogo(local_res)
    print("=== POLYTOPIA7 GO/NO-GO QUALITY CHECK ===")
    print(json.dumps(gn, indent=2))

    # 3. Build test_polytopia7.jsonl using exact held-out builder
    splits = build_forecasting_tasks([local_res], max_pairs_per_eval_game=40, seed=42)
    rows = splits["test_fresh_games"]
    out_p = art / "splits" / "test_polytopia7.jsonl"
    out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    n_s = sum(1 for r in rows if r["ground_truth"]["task_type"] == "single")
    n_p = sum(1 for r in rows if r["ground_truth"]["task_type"] == "pairwise")
    print(f"Built {out_p}: {len(rows)} tasks (single={n_s}, pairwise={n_p})")

    # 4. Upload test_polytopia7.jsonl to HF Hub
    HfApi(token=tok).upload_file(
        path_or_fileobj=str(out_p),
        path_in_repo="data/test_polytopia7.jsonl",
        repo_id=repo,
        repo_type="dataset",
    )
    print("Uploaded data/test_polytopia7.jsonl to HF Hub!")

    # 5. Evaluate Prior / Ridge / RandomForest (fit strictly on 4 TRAIN games) on test_polytopia7.jsonl!
    tab = evaluate_tabular_baselines(
        records_paths=[
            art / "factory_train_results.jsonl",
            art / "factory_fresh_results.jsonl",
            local_res,
        ],
        train_tasks_jsonl=art / "splits" / "train_tasks.jsonl",
        eval_jsonls=[out_p],
        output_dir=art / "tabular_eval",
    )
    print("=== TABULAR BASELINES ON POLYTOPIA7 (FIT ON 4 TRAIN GAMES ONLY) ===")
    print(json.dumps(tab, indent=2))


if __name__ == "__main__":
    main()
