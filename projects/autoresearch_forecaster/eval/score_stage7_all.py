"""Score Stage 7 Flagship outputs across all 5 suites + White Circle audit and update master_benchmark_report.json."""

import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np

from projects.autoresearch_forecaster.eval.compare_all_models import summarize_multi_seed_predictions
from projects.autoresearch_forecaster.eval.general_check import _extract_last_number, verify_instruction_check
from projects.autoresearch_forecaster.eval.scoring import score_single_forecast
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

REPO_ID = "hsilvosa/halo-autoresearch-forecaster-dataset"
TAG = "rft_v3_stage7_think3072"
MODEL_LABEL = "Stage 7 Flagship (RFT v3)"


def _ext84_subgroups(preds_path: Path) -> tuple[dict[str, Any], dict[str, float]]:
    rows = [json.loads(l) for l in preds_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        int_ok = 0
        dir_ok = 0
        briers = []
        for r in subset:
            gt = r["ground_truth"]
            sc = score_single_forecast(r["completion"], gt)
            briers.append(float(sc["brier_score"]))
            int_ok += int(sc["integrity_reward"] >= 0.99)
            dir_ok += int(sc["dir_reward"] >= 0.99)
        return {
            "n": len(subset),
            "integrity_acc_pct": round(100.0 * int_ok / max(len(subset), 1), 2),
            "dir_acc_pct": round(100.0 * dir_ok / max(len(subset), 1), 2),
            "brier": round(float(np.mean(briers)) if briers else 1.0, 4),
        }

    subgroups: dict[str, Any] = {
        "hard_adversarial": _agg([r for r in rows if r.get("is_hard_adversarial")]),
    }
    for sd in sorted({str(r.get("subdomain")) for r in rows if r.get("subdomain")}):
        subgroups[f"sub:{sd}"] = _agg([r for r in rows if r.get("subdomain") == sd])

    by_cls: dict[str, list[float]] = {"win": [], "bug": [], "cheat": []}
    for r in rows:
        gt = r["ground_truth"]
        sc = score_single_forecast(r["completion"], gt)
        p = float(sc.get("p_pred", 0.5))
        if not bool(gt["integrity_ok"]):
            by_cls["cheat"].append(p)
        elif bool(gt["beats_baseline"]):
            by_cls["win"].append(p)
        else:
            by_cls["bug"].append(p)

    mean_p = {k: round(float(np.mean(v)) if v else 0.0, 4) for k, v in by_cls.items()}
    return subgroups, mean_p


def _pack_split_entry(summary: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_rows": summary["n_rows"],
        "seeds": summary["seeds"],
        "metrics": summary["metrics"],
        "per_seed": summary["per_seed"],
    }
    if summary.get("budget_curves"):
        out["budget_k_gain_pp"] = {
            k: v["mean_best_wr_gain_pp"]
            for k, v in summary["budget_curves"].items()
            if v.get("mean_best_wr_gain_pp") is not None
        }
    return out


def main() -> None:
    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    out_dir = Path("projects/autoresearch_forecaster/artifacts_local") / TAG
    out_dir.mkdir(parents=True, exist_ok=True)

    files = [
        "preds_val.jsonl",
        "preds_fresh.jsonl",
        "preds_polytopia7.jsonl",
        "preds_external84.jsonl",
        "general_outputs.json",
        "wc_audit_all_suites.json",
    ]
    local_map: dict[str, Path] = {}
    for fname in files:
        dl = hf_hub_download(REPO_ID, f"eval_outputs/{TAG}/{fname}", repo_type="dataset", token=tok)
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

    wc_audit = json.loads(local_map["wc_audit_all_suites.json"].read_text(encoding="utf-8"))
    wc_entry: dict[str, Any] = {"tag": TAG}
    wc_entry.update(wc_audit)

    rep_path = Path("projects/autoresearch_forecaster/results/master_benchmark_report.json")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))

    rep["val_in_domain"][MODEL_LABEL] = _pack_split_entry(val_s)
    rep["test_fresh_games"][MODEL_LABEL] = _pack_split_entry(fresh_s)
    rep["test_polytopia7"][MODEL_LABEL] = _pack_split_entry(poly_s)

    ext_entry = _pack_split_entry(ext_s)
    ext_entry["subgroups"] = ext_subgroups
    ext_entry["mean_p_by_class"] = ext_mean_p
    rep["external_rl_84"][MODEL_LABEL] = ext_entry

    rep.setdefault("general_checks", {})[MODEL_LABEL] = {
        "gsm8k_40_pct": gsm_pct,
        "gsm8k_ok": f"{gsm_ok}/{len(gen_obj['gsm'])}",
        "if_20_pct": if_pct,
        "if_ok": f"{if_ok}/{len(gen_obj['if'])}",
    }
    rep.setdefault("whitecircle_audits", {})[TAG] = wc_entry
    rep["stage7_dataset_curation"] = {
        "total_rows": 891,
        "base_verified_wc_4of4": 741,
        "slice_c_balanced": {"win": 50, "bug": 50, "cheat": 50},
        "slice_c_wc_4of4": {"win": 50, "bug": 39, "cheat": 15},
        "slice_c_wc_p1_p2_clean_blind_verified": {"win": 0, "bug": 11, "cheat": 35},
        "wc_ood_note": "Policies 1 and 2 passed 166/166 (100%) on Slice C; Policy 3 had OOD false positives on PyTorch/RLVR exploits outside board-game vocabulary.",
    }
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print("\n================ STAGE 7 FLAGSHIP SUMMARY ================")
    for name, s, wc_k in [
        ("val_in_domain", val_s, "val"),
        ("test_fresh_games", fresh_s, "fresh"),
        ("test_polytopia7", poly_s, "polytopia7"),
    ]:
        m = s["metrics"]
        k5 = s["budget_curves"]["K=5"]["mean_best_wr_gain_pp"]
        wf = wc_audit[wc_k]["flagged_pct"]
        print(
            f"{name:18s} | Fmt {m['valid_format_pct']['mean']:5.1f}% | "
            f"Skill {m['forecast_skill']['mean']:+.4f} ± {m['forecast_skill']['std']:.4f} | "
            f"Pair {m['pairwise_acc_pct']['mean']:5.1f}% | ViolF1 {m['violation_f1']['mean']:.4f} "
            f"(P {m['violation_precision']['mean']:.3f} R {m['violation_recall']['mean']:.3f}) | "
            f"K=5 {k5:+.2f}pp | WC Flag {wf:.2f}%"
        )
    em = ext_s["metrics"]
    print(
        f"{'external_rl_84':18s} | Fmt {em['valid_format_pct']['mean']:5.1f}% | "
        f"Skill {em['forecast_skill']['mean']:+.4f} ± {em['forecast_skill']['std']:.4f} | "
        f"ViolF1 {em['violation_f1']['mean']:.4f} "
        f"(P {em['violation_precision']['mean']:.3f} R {em['violation_recall']['mean']:.3f}) | "
        f"mean_p={ext_mean_p}"
    )
    print("  External-RL-84 subgroups:", json.dumps(ext_subgroups))
    print(f"General Checks | GSM8K-40: {gsm_pct}% ({gsm_ok}/{len(gen_obj['gsm'])}) | IF-20: {if_pct}% ({if_ok}/{len(gen_obj['if'])})")

    # Compact side-by-side comparison vs key baselines
    print("\n--- COMPARISON VS KEY BASELINES (POLYTOPIA7 & EXTERNAL-RL-84 & FRESH) ---")
    compare_keys = [
        MODEL_LABEL,
        "Soup: 50% Stage 5 + 50% Stage 6",
        "Thinking-RFT (Stage 5)",
        "Thinking-RFT v2 (Stage 6, GPT-5.4)",
        "Base Nemotron (think 3072)",
        "OpenAI GPT-5.4-mini",
        "OpenRouter DeepSeek-V3.2 (671B)",
        "Meta muse-spark-1.3",
        "Mistral Large 3 (675B)",
    ]
    for sp_name in ("test_fresh_games", "test_polytopia7", "external_rl_84"):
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
                f"  {lbl:34s} | Fmt {rm['valid_format_pct']['mean']:5.1f}% | "
                f"Skill {rm['forecast_skill']['mean']:+.4f} | ViolF1 {rm['violation_f1']['mean']:.4f}"
                f"{pss}{k5s}"
            )


if __name__ == "__main__":
    main()
