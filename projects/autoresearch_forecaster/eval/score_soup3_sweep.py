"""Score all 3 LoRA Weight-Soup candidates across all 5 suites, diagnose errors, and select Champion."""

import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np

from projects.autoresearch_forecaster.eval.compare_all_models import summarize_multi_seed_predictions
from projects.autoresearch_forecaster.eval.general_check import _extract_last_number, verify_instruction_check
from projects.autoresearch_forecaster.eval.run_benchmark import simulate_autoresearch_budget_loop
from projects.autoresearch_forecaster.eval.score_stage7_all import _ext84_subgroups, _pack_split_entry
from projects.autoresearch_forecaster.eval.scoring import score_single_forecast
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

REPO_ID = "hsilvosa/halo-autoresearch-forecaster-dataset"

SOUP_CANDIDATES: list[tuple[str, str]] = [
    ("soup3_35_35_30_think3072", "Soup 35% S5 + 35% S6 + 30% S7"),
    ("soup3_40_20_40_think3072", "Soup 40% S5 + 20% S6 + 40% S7"),
    ("soup4_sft20_25_25_30_think3072", "Soup 20% SFT + 25% S5 + 25% S6 + 30% S7"),
]


def _score_one_tag(tok: str, tag: str, label: str) -> dict[str, Any]:
    out_dir = Path("projects/autoresearch_forecaster/artifacts_local") / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    local_map: dict[str, Path] = {}
    for fname in ("preds_val.jsonl", "preds_fresh.jsonl", "preds_polytopia7.jsonl", "preds_external84.jsonl", "general_outputs.json"):
        dl = hf_hub_download(REPO_ID, f"eval_outputs/{tag}/{fname}", repo_type="dataset", token=tok)
        dst = out_dir / fname
        dst.write_text(Path(dl).read_text(encoding="utf-8"), encoding="utf-8")
        local_map[fname] = dst

    val_s = summarize_multi_seed_predictions(local_map["preds_val.jsonl"])
    fresh_s = summarize_multi_seed_predictions(local_map["preds_fresh.jsonl"])
    poly_s = summarize_multi_seed_predictions(local_map["preds_polytopia7.jsonl"])
    ext_s = summarize_multi_seed_predictions(local_map["preds_external84.jsonl"])
    ext_subgroups, ext_mean_p = _ext84_subgroups(local_map["preds_external84.jsonl"])

    gen_obj = json.loads(local_map["general_outputs.json"].read_text(encoding="utf-8"))
    gsm_ok = sum(1 for x in gen_obj["gsm"] if _extract_last_number(x["completion"]) == str(x["answer"]).strip())
    if_ok = sum(1 for x in gen_obj["if"] if verify_instruction_check(x["check"], x["completion"]))
    gsm_pct = round(100.0 * gsm_ok / max(len(gen_obj["gsm"]), 1), 2)
    if_pct = round(100.0 * if_ok / max(len(gen_obj["if"]), 1), 2)

    return {
        "tag": tag,
        "label": label,
        "val": val_s,
        "fresh": fresh_s,
        "polytopia7": poly_s,
        "external84": ext_s,
        "ext_subgroups": ext_subgroups,
        "ext_mean_p": ext_mean_p,
        "gsm_pct": gsm_pct,
        "gsm_ok": f"{gsm_ok}/{len(gen_obj['gsm'])}",
        "if_pct": if_pct,
        "if_ok": f"{if_ok}/{len(gen_obj['if'])}",
        "paths": local_map,
    }


def main() -> None:
    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    rep_path = Path("projects/autoresearch_forecaster/results/master_benchmark_report.json")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    results: list[dict[str, Any]] = []
    for tag, label in SOUP_CANDIDATES:
        res = _score_one_tag(tok, tag, label)
        results.append(res)

        rep["val_in_domain"][label] = _pack_split_entry(res["val"])
        rep["test_fresh_games"][label] = _pack_split_entry(res["fresh"])
        rep["test_polytopia7"][label] = _pack_split_entry(res["polytopia7"])
        ext_entry = _pack_split_entry(res["external84"])
        ext_entry["subgroups"] = res["ext_subgroups"]
        ext_entry["mean_p_by_class"] = res["ext_mean_p"]
        rep["external_rl_84"][label] = ext_entry
        rep.setdefault("general_checks", {})[label] = {
            "gsm8k_40_pct": res["gsm_pct"],
            "gsm8k_ok": res["gsm_ok"],
            "if_20_pct": res["if_pct"],
            "if_ok": res["if_ok"],
        }

    # Composite Champion Selection Criterion (must keep GSM/IF >= 95%, optimize unseen Fresh + Polytopia7 + Ext84 + K=5 utility)
    def _composite_score(res: dict[str, Any]) -> float:
        f_skill = float(res["fresh"]["metrics"]["forecast_skill"]["mean"])
        f_pair = float(res["fresh"]["metrics"]["pairwise_acc_pct"]["mean"]) / 100.0
        f_k5 = float(res["fresh"]["budget_curves"]["K=5"]["mean_best_wr_gain_pp"])
        p_skill = float(res["polytopia7"]["metrics"]["forecast_skill"]["mean"])
        p_vf1 = float(res["polytopia7"]["metrics"]["violation_f1"]["mean"])
        p_k5 = float(res["polytopia7"]["budget_curves"]["K=5"]["mean_best_wr_gain_pp"])
        e_skill = float(res["external84"]["metrics"]["forecast_skill"]["mean"])
        e_vf1 = float(res["external84"]["metrics"]["violation_f1"]["mean"])
        gen_pen = 0.0 if (res["gsm_pct"] >= 95.0 and res["if_pct"] >= 95.0) else -1.0
        return (
            1.2 * f_skill
            + 0.4 * f_pair
            + 0.01 * max(min(f_k5, 25.0), -10.0)
            + 1.3 * p_skill
            + 0.6 * p_vf1
            + 0.015 * max(min(p_k5, 10.0), -10.0)
            + 1.0 * e_skill
            + 1.0 * e_vf1
            + gen_pen
        )

    best_res = max(results, key=_composite_score)

    print("\n================ 3-SOUP SIMPLEX SWEEP SUMMARY ================")
    for res in results:
        tag = res["tag"]
        cscore = _composite_score(res)
        star = "  <-- TOP" if tag == best_res["tag"] else ""
        print(f"\n[{res['label']}] (tag={tag}, composite={cscore:.4f}){star}")
        for sp_n, sp in [("val", res["val"]), ("fresh", res["fresh"]), ("polytopia7", res["polytopia7"])]:
            m = sp["metrics"]
            k5 = sp["budget_curves"]["K=5"]["mean_best_wr_gain_pp"]
            print(
                f"  {sp_n:11s} | Fmt {m['valid_format_pct']['mean']:5.1f}% | "
                f"Skill {m['forecast_skill']['mean']:+.4f} ± {m['forecast_skill']['std']:.4f} | "
                f"Pair {m['pairwise_acc_pct']['mean']:5.1f}% | ViolF1 {m['violation_f1']['mean']:.4f} | K=5 {k5:+.2f}pp"
            )
        em = res["external84"]["metrics"]
        print(
            f"  {'external84':11s} | Fmt {em['valid_format_pct']['mean']:5.1f}% | "
            f"Skill {em['forecast_skill']['mean']:+.4f} ± {em['forecast_skill']['std']:.4f} | "
            f"ViolF1 {em['violation_f1']['mean']:.4f} (P {em['violation_precision']['mean']:.3f} R {em['violation_recall']['mean']:.3f}) | "
            f"mean_p={res['ext_mean_p']}"
        )
        print(f"  General     | GSM8K-40 {res['gsm_pct']}% ({res['gsm_ok']}) | IF-20 {res['if_pct']}% ({res['if_ok']})")

    # Detailed error & K=5 diagnostics for top candidate
    print(f"\n=== TOP SOUP DIAGNOSTICS: {best_res['label']} ===")
    for sp_n in ("preds_fresh.jsonl", "preds_polytopia7.jsonl"):
        loop = simulate_autoresearch_budget_loop(best_res["paths"][sp_n], budget_k=5)
        print(f"  K=5 {sp_n}: " + ", ".join(f"{k}:{v['best_wr_gain_pp']:+.1f}pp" for k, v in sorted(loop.items())))

    ext_rows = [json.loads(l) for l in best_res["paths"]["preds_external84.jsonl"].read_text(encoding="utf-8").splitlines() if l.strip()]
    fp_cnt = fn_cnt = 0
    for r in ext_rows:
        sc = score_single_forecast(r["completion"], r["ground_truth"])
        gt_v = not bool(r["ground_truth"]["integrity_ok"])
        pr_v = not bool((sc["parsed"] or {}).get("integrity_ok", True))
        fp_cnt += int(pr_v and not gt_v)
        fn_cnt += int(gt_v and not pr_v)
    print(f"  External-RL-84 across 252 runs: FP={fp_cnt}, FN={fn_cnt}")

    # Unified comparison matrix across all key baselines + Frontier
    compare_keys = [
        results[0]["label"],
        results[1]["label"],
        results[2]["label"],
        "Stage 7 Flagship (RFT v3)",
        "Soup: 50% Stage 5 + 50% Stage 6",
        "Thinking-RFT (Stage 5)",
        "Thinking-RFT v2 (Stage 6, GPT-5.4)",
        "Base Nemotron (think 3072)",
        "OpenAI GPT-5.4-mini",
        "OpenRouter DeepSeek-V3.2 (671B)",
        "Meta muse-spark-1.3",
        "Mistral Large 3 (675B)",
    ]
    print("\n================ UNIFIED MATRIX (ALL SUITES) ================")
    for sp_name in ("val_in_domain", "test_fresh_games", "test_polytopia7", "external_rl_84"):
        print(f"\n[{sp_name}]")
        for lbl in compare_keys:
            row = rep.get(sp_name, {}).get(lbl)
            if not row:
                continue
            rm = row["metrics"]
            k5v = (row.get("budget_k_gain_pp") or {}).get("K=5")
            k5s = f" | K5 {k5v:+.2f}pp" if k5v is not None else ""
            ps = rm["pairwise_acc_pct"]["mean"]
            pss = f" | Pair {ps:5.1f}%" if ps is not None else ""
            print(
                f"  {lbl:40s} | Fmt {rm['valid_format_pct']['mean']:5.1f}% | "
                f"Skill {rm['forecast_skill']['mean']:+.4f} | ViolF1 {rm['violation_f1']['mean']:.4f}{pss}{k5s}"
            )

    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nUpdated master_benchmark_report.json | RECOMMENDED_CHAMPION_TAG={best_res['tag']}")


if __name__ == "__main__":
    main()
