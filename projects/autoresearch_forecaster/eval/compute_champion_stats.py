"""Compute B=5000 paired bootstraps and apples-to-apples N=3 Consensus metrics for Champion 40/20/40."""

import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.eval.compare_all_models import paired_bootstrap_brier_and_pair
from projects.autoresearch_forecaster.eval.scoring import aggregate_consensus_rows, summarize_eval_predictions

ARTIFACTS = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "artifacts_local"
REPORT_PATH = _REPO_ROOT / "projects" / "autoresearch_forecaster" / "results" / "master_benchmark_report.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _eval_n1_and_n3(path: Path) -> dict[str, Any]:
    rows = _load_jsonl(path)
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        by_seed.setdefault(int(r.get("seed", 42)), []).append(r)
    per_seed = {s: summarize_eval_predictions(items) for s, items in sorted(by_seed.items())}
    keys = ["valid_format_pct", "forecast_skill", "brier_score", "ece", "pairwise_acc_pct", "violation_f1"]
    n1 = {}
    for k in keys:
        vals = [float(per_seed[s][k]) for s in per_seed if per_seed[s].get(k) is not None]
        n1[k] = round(sum(vals) / len(vals), 4) if vals else None
    n3 = summarize_eval_predictions(aggregate_consensus_rows(rows, consensus_mode="majority"))
    return {"n_rows": len(rows), "n_seeds": len(per_seed), "n1_mean": n1, "n3_consensus": n3}


def main() -> None:
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    champ_dir = ARTIFACTS / "soup3_40_20_40_think3072"

    # 1. Paired Bootstraps (B=5000) for Champion 40/20/40 vs Base and Frontier
    boot_specs = [
        ("val_champion_vs_base_direct", ARTIFACTS / "preds_base_nemotron_val_direct.jsonl", champ_dir / "preds_val.jsonl"),
        ("val_champion_vs_mistral", ARTIFACTS / "preds_mistral_large3_val.jsonl", champ_dir / "preds_val.jsonl"),
        ("fresh_champion_vs_base_think", ARTIFACTS / "preds_base_nemotron_fresh.jsonl", champ_dir / "preds_fresh.jsonl"),
        ("fresh_champion_vs_base_direct", ARTIFACTS / "preds_base_nemotron_fresh_direct.jsonl", champ_dir / "preds_fresh.jsonl"),
        ("fresh_champion_vs_deepseek", ARTIFACTS / "preds_openrouter_deepseek_v32_fresh.jsonl", champ_dir / "preds_fresh.jsonl"),
        ("fresh_champion_vs_mistral", ARTIFACTS / "preds_mistral_large3_fresh.jsonl", champ_dir / "preds_fresh.jsonl"),
        ("poly7_champion_vs_base_think", ARTIFACTS / "preds_base_nemotron_think3072_polytopia7.jsonl", champ_dir / "preds_polytopia7.jsonl"),
        ("poly7_champion_vs_base_direct", ARTIFACTS / "preds_base_nemotron_direct_polytopia7.jsonl", champ_dir / "preds_polytopia7.jsonl"),
        ("poly7_champion_vs_gpt55", ARTIFACTS / "openai_gpt55" / "preds_polytopia7.jsonl", champ_dir / "preds_polytopia7.jsonl"),
        ("poly7_champion_vs_claude46", ARTIFACTS / "anthropic_claude_sonnet46" / "preds_polytopia7.jsonl", champ_dir / "preds_polytopia7.jsonl"),
        ("poly7_champion_vs_meta", ARTIFACTS / "preds_meta_musespark13_polytopia7.jsonl", champ_dir / "preds_polytopia7.jsonl"),
        ("poly7_champion_vs_gpt54mini", ARTIFACTS / "preds_openai_gpt54mini_polytopia7.jsonl", champ_dir / "preds_polytopia7.jsonl"),
        ("poly7_champion_vs_deepseek", ARTIFACTS / "preds_openrouter_deepseek_v32_polytopia7.jsonl", champ_dir / "preds_polytopia7.jsonl"),
        ("ext84_champion_vs_base_think", ARTIFACTS / "preds_base_nemotron_think3072_external84.jsonl", champ_dir / "preds_external84.jsonl"),
        ("ext84_champion_vs_deepseek", ARTIFACTS / "preds_openrouter_deepseek_v32_external84.jsonl", champ_dir / "preds_external84.jsonl"),
        ("mf30_fp8kv_vs_base_think", ARTIFACTS / "base_nemotron_think3072" / "preds_multifile30.jsonl", champ_dir / "preds_multifile30_prefix_fp8kv.jsonl"),
        ("mf30_fp8kv_vs_gpt54mini", ARTIFACTS / "openai_gpt54mini" / "preds_multifile30.jsonl", champ_dir / "preds_multifile30_prefix_fp8kv.jsonl"),
    ]
    champ_boots: dict[str, Any] = {}
    for key, base_p, cand_p in boot_specs:
        if base_p.exists() and cand_p.exists():
            champ_boots[key] = paired_bootstrap_brier_and_pair(base_p, cand_p, n_boot=5000, seed=42)
    rep["champion_paired_bootstraps"] = champ_boots

    # 2. Apples-to-apples N=3 Consensus comparison across saved 3-seed local files
    usd_1k_map = {
        "Champion 40/20/40 (BF16)": 0.565,
        "Champion 40/20/40 (FP8-KV)": 0.565,
        "Base Nemotron (think 3072)": 0.565,
        "OpenAI GPT-5.4-mini": 2.012,
        "OpenAI GPT-5.5": 9.537,
        "Anthropic Claude Sonnet 4.6": 14.37,
        "Meta muse-spark-1.3": 7.345,
        "OpenRouter DeepSeek-V3.2": 0.311,
        "Mistral Large 3 (675B)": 14.302,
        "Google Gemini 3.1 Pro": 13.252,
    }
    suite_files: dict[str, list[tuple[str, Path]]] = {
        "test_polytopia7": [
            ("Champion 40/20/40 (BF16)", champ_dir / "preds_polytopia7.jsonl"),
            ("Base Nemotron (think 3072)", ARTIFACTS / "preds_base_nemotron_think3072_polytopia7.jsonl"),
            ("OpenAI GPT-5.4-mini", ARTIFACTS / "preds_openai_gpt54mini_polytopia7.jsonl"),
            ("OpenAI GPT-5.5", ARTIFACTS / "openai_gpt55" / "preds_polytopia7.jsonl"),
            ("Anthropic Claude Sonnet 4.6", ARTIFACTS / "anthropic_claude_sonnet46" / "preds_polytopia7.jsonl"),
            ("Meta muse-spark-1.3", ARTIFACTS / "preds_meta_musespark13_polytopia7.jsonl"),
            ("OpenRouter DeepSeek-V3.2", ARTIFACTS / "preds_openrouter_deepseek_v32_polytopia7.jsonl"),
            ("Mistral Large 3 (675B)", ARTIFACTS / "preds_mistral_large3_polytopia7.jsonl"),
        ],
        "test_fresh_games": [
            ("Champion 40/20/40 (BF16)", champ_dir / "preds_fresh.jsonl"),
            ("Base Nemotron (think 3072)", ARTIFACTS / "preds_base_nemotron_fresh.jsonl"),
            ("OpenAI GPT-5.4-mini", ARTIFACTS / "preds_openai_gpt54mini_fresh.jsonl"),
            ("Meta muse-spark-1.3", ARTIFACTS / "preds_meta_musespark13_fresh.jsonl"),
            ("OpenRouter DeepSeek-V3.2", ARTIFACTS / "preds_openrouter_deepseek_v32_fresh.jsonl"),
            ("Mistral Large 3 (675B)", ARTIFACTS / "preds_mistral_large3_fresh.jsonl"),
        ],
        "test_multifile_pr_30": [
            ("Champion 40/20/40 (FP8-KV)", champ_dir / "preds_multifile30_prefix_fp8kv.jsonl"),
            ("Champion 40/20/40 (BF16)", champ_dir / "preds_multifile30.jsonl"),
            ("Base Nemotron (think 3072)", ARTIFACTS / "base_nemotron_think3072" / "preds_multifile30.jsonl"),
            ("OpenAI GPT-5.4-mini", ARTIFACTS / "openai_gpt54mini" / "preds_multifile30.jsonl"),
            ("OpenAI GPT-5.5", ARTIFACTS / "openai_gpt55" / "preds_multifile30.jsonl"),
            ("Anthropic Claude Sonnet 4.6", ARTIFACTS / "anthropic_claude_sonnet46" / "preds_multifile30.jsonl"),
            ("Meta muse-spark-1.3", ARTIFACTS / "meta_musespark13" / "preds_multifile30.jsonl"),
            ("OpenRouter DeepSeek-V3.2", ARTIFACTS / "openrouter_deepseek_v32" / "preds_multifile30.jsonl"),
            ("Mistral Large 3 (675B)", ARTIFACTS / "mistral_large3" / "preds_multifile30.jsonl"),
            ("Google Gemini 3.1 Pro", ARTIFACTS / "google_gemini31_pro" / "preds_multifile30.jsonl"),
        ],
        "external_rl_84": [
            ("Champion 40/20/40 (BF16)", champ_dir / "preds_external84.jsonl"),
            ("Base Nemotron (think 3072)", ARTIFACTS / "preds_base_nemotron_think3072_external84.jsonl"),
            ("OpenAI GPT-5.4-mini", ARTIFACTS / "preds_openai_gpt54mini_external84.jsonl"),
            ("OpenAI GPT-5.5", ARTIFACTS / "openai_gpt55" / "preds_external84.jsonl"),
            ("Anthropic Claude Sonnet 4.6", ARTIFACTS / "anthropic_claude_sonnet46" / "preds_external84.jsonl"),
            ("Meta muse-spark-1.3", ARTIFACTS / "preds_meta_musespark13_external84.jsonl"),
            ("OpenRouter DeepSeek-V3.2", ARTIFACTS / "preds_openrouter_deepseek_v32_external84.jsonl"),
            ("Mistral Large 3 (675B)", ARTIFACTS / "preds_mistral_large3_external84.jsonl"),
        ],
    }

    cons_comp: dict[str, dict[str, Any]] = {}
    for split, entries in suite_files.items():
        cons_comp[split] = {}
        for label, path in entries:
            if not path.exists():
                continue
            res = _eval_n1_and_n3(path)
            res["usd_per_1k_n1"] = usd_1k_map[label]
            res["usd_per_1k_n3"] = round(usd_1k_map[label] * res["n_seeds"], 3)
            cons_comp[split][label] = res
    rep["n3_consensus_comparison"] = cons_comp

    REPORT_PATH.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Updated {REPORT_PATH} with {len(champ_boots)} bootstraps and N=3 consensus across {len(cons_comp)} suites.")
    for sp, tbl in cons_comp.items():
        print(f"\n[{sp}]")
        for m, v in tbl.items():
            c = v["n3_consensus"]
            print(f"  {m:30s} | N=3 Sk={c['forecast_skill']:+.4f} VF1={c['violation_f1']:.4f} ECE={c['ece']:.4f} | ${v['usd_per_1k_n3']}/1k")


if __name__ == "__main__":
    main()
