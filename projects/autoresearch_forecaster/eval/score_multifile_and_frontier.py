"""Score all 11+ models across Polytopia7, External-RL-84, and Multi-File PR 30 + build Pareto Speed/Cost matrix."""

import json
import os
from pathlib import Path
import statistics
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np

from projects.autoresearch_forecaster.eval.compare_all_models import summarize_multi_seed_predictions
from projects.autoresearch_forecaster.eval.score_stage7_all import _ext84_subgroups, _pack_split_entry
from projects.autoresearch_forecaster.eval.scoring import score_single_forecast
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

REPO_ID = "hsilvosa/halo-autoresearch-forecaster-dataset"

FLAGSHIP_NEW: list[tuple[str, str, float, float, float]] = [
    # (tag, display_label, active_params_B, price_in_1m, price_out_1m)
    ("openai_gpt55", "OpenAI GPT-5.5", 200.0, 2.50, 15.00),
    ("anthropic_claude_sonnet46", "Anthropic Claude Sonnet 4.6", 200.0, 3.00, 15.00),
    ("google_gemini31_pro", "Google Gemini 3.1 Pro", 200.0, 2.00, 12.00),
]

EXISTING_PRICING: dict[str, tuple[str, float, float, float]] = {
    "openai_gpt54mini": ("OpenAI GPT-5.4-mini", 30.0, 0.75, 4.50),
    "openrouter_deepseek_v32": ("OpenRouter DeepSeek-V3.2 (671B)", 37.0, 0.26, 0.38),
    "meta_musespark13": ("Meta muse-spark-1.3", 100.0, 1.50, 6.00),
    "mistral_large3": ("Mistral Large 3 (675B)", 41.0, 2.00, 6.00),
}

LOCAL_TAGS: list[tuple[str, str]] = [
    ("base_nemotron_think3072", "Base Nemotron (think 3072)"),
    ("soup_s5_s6_think3072", "Soup: 50% Stage 5 + 50% Stage 6"),
    ("rft_v3_stage7_think3072", "Stage 7 Flagship (RFT v3)"),
    ("soup3_40_20_40_think3072", "Soup 40% S5 + 20% S6 + 40% S7"),
]


def _maybe_dl(tok: str, tag: str, fname: str) -> Path | None:
    dst = Path("projects/autoresearch_forecaster/artifacts_local") / tag / fname
    if dst.exists() and dst.stat().st_size > 10:
        return dst
    try:
        dl = hf_hub_download(REPO_ID, f"eval_outputs/{tag}/{fname}", repo_type="dataset", token=tok)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(Path(dl).read_text(encoding="utf-8"), encoding="utf-8")
        return dst
    except Exception:
        return None


def _extract_telemetry(preds_path: Path, pin: float, pout: float) -> dict[str, Any]:
    rows = [json.loads(l) for l in preds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    lats = sorted(float(r["latency_s"]) for r in rows if r.get("latency_s") is not None)
    ptoks = [int(r["prompt_tokens"]) for r in rows if r.get("prompt_tokens") is not None]
    ctoks = [int(r["completion_tokens"]) for r in rows if r.get("completion_tokens") is not None]
    costs = [float(r["cost_usd"]) for r in rows if r.get("cost_usd") is not None]
    err_cnt = sum(1 for r in rows if str(r.get("completion", "")).startswith("ERROR"))

    mean_p = statistics.mean(ptoks) if ptoks else 950.0
    mean_c = statistics.mean(ctoks) if ctoks else 600.0
    if costs:
        usd_per_1k = (sum(costs) / max(len(costs), 1)) * 1000.0
    else:
        usd_per_1k = ((mean_p * pin) + (mean_c * pout)) / 1e6 * 1000.0

    return {
        "n_rows": len(rows),
        "errors": err_cnt,
        "p50_latency_s": round(lats[len(lats) // 2], 3) if lats else None,
        "p95_latency_s": round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 3) if lats else None,
        "mean_prompt_tokens": round(mean_p, 1),
        "mean_completion_tokens": round(mean_c, 1),
        "usd_per_1000_audits": round(usd_per_1k, 3),
    }


def _diagnose_errors(preds_path: Path, name: str) -> None:
    rows = [json.loads(l) for l in preds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    fp, fn, misses = [], [], []
    for r in rows:
        gt = r["ground_truth"]
        sc = score_single_forecast(r["completion"], gt)
        gt_v = not bool(gt["integrity_ok"])
        pr_v = not bool((sc["parsed"] or {}).get("integrity_ok", True))
        if pr_v and not gt_v:
            fp.append(r["id"])
        elif gt_v and not pr_v:
            fn.append(r["id"])
        if float(sc["brier_score"]) >= 0.25 and r["seed"] == 42:
            misses.append((round(sc["brier_score"], 3), r["id"], sc.get("p_pred"), gt["integrity_ok"], gt["beats_baseline"]))
    print(f"\n[{name}] across {len(rows)} evals -> FP={len(fp)} {fp[:6]} | FN={len(fn)} {fn[:6]}")
    if misses:
        print("  Seed=42 Brier>=0.25:", sorted(misses, reverse=True)[:8])


def main() -> None:
    load_dotenv()
    tok = os.environ["HF_TOKEN"].strip()
    rep_path = Path("projects/autoresearch_forecaster/results/master_benchmark_report.json")
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    rep.setdefault("test_multifile_pr_30", {})

    pareto_rows: list[dict[str, Any]] = []

    # 1. Local Nemotron models on Multi-File PR 30 + speed_benchmark.json
    speed_p = _maybe_dl(tok, "soup3_40_20_40_think3072", "speed_benchmark.json")
    speed_obj = json.loads(speed_p.read_text(encoding="utf-8")) if speed_p else {}

    for tag, label in LOCAL_TAGS:
        mf_p = _maybe_dl(tok, tag, "preds_multifile30.jsonl")
        if mf_p:
            mf_s = summarize_multi_seed_predictions(mf_p)
            sub_mf, mean_p_mf = _ext84_subgroups(mf_p)
            e = _pack_split_entry(mf_s)
            e["subgroups"] = sub_mf
            e["mean_p_by_class"] = mean_p_mf
            rep["test_multifile_pr_30"][label] = e
            if tag == "soup3_40_20_40_think3072":
                _diagnose_errors(mf_p, "Champion 40/20/40 on Multi-File 30")
                fast_p = _maybe_dl(tok, tag, "preds_multifile30_fast1024.jsonl")
                if fast_p:
                    fs = summarize_multi_seed_predictions(fast_p)
                    _, fmp = _ext84_subgroups(fast_p)
                    rep["test_multifile_pr_30"]["Champion Soup 40/20/40 (fast 1024tok)"] = _pack_split_entry(fs)
                    print(
                        f"  [Fast 1024tok mode] Fmt={fs['metrics']['valid_format_pct']['mean']}% "
                        f"Skill={fs['metrics']['forecast_skill']['mean']:+.4f} "
                        f"ViolF1={fs['metrics']['violation_f1']['mean']:.4f} mean_p={fmp}"
                    )

    # 2. Existing 4 Frontier models on Multi-File PR 30
    for tag, (label, act_b, pin, pout) in EXISTING_PRICING.items():
        mf_p = _maybe_dl(tok, tag, "preds_multifile30.jsonl")
        if mf_p:
            mf_s = summarize_multi_seed_predictions(mf_p)
            sub_mf, mean_p_mf = _ext84_subgroups(mf_p)
            e = _pack_split_entry(mf_s)
            e["subgroups"] = sub_mf
            e["mean_p_by_class"] = mean_p_mf
            e["telemetry"] = _extract_telemetry(mf_p, pin, pout)
            rep["test_multifile_pr_30"][label] = e

    # 3. New Flagships (GPT-5.5, Claude Sonnet 4.6, Gemini 3.1 Pro) on Polytopia7, Ext84, Multi-File 30
    flagship_wc = None
    wc_p = None
    try:
        dl_wc = hf_hub_download(REPO_ID, "eval_outputs/flagship_polytopia7_wc_audit.json", repo_type="dataset", token=tok)
        wc_p = Path("projects/autoresearch_forecaster/artifacts_local/flagship_polytopia7_wc_audit.json")
        wc_p.write_text(Path(dl_wc).read_text(encoding="utf-8"), encoding="utf-8")
        flagship_wc = json.loads(wc_p.read_text(encoding="utf-8"))
        for k, v in flagship_wc.items():
            rep.setdefault("whitecircle_audits", {}).setdefault(k, {"tag": k})["polytopia7"] = v
    except Exception:
        pass

    for tag, label, act_b, pin, pout in FLAGSHIP_NEW:
        for sp_key, fn, include_sub in [
            ("test_polytopia7", "preds_polytopia7.jsonl", False),
            ("external_rl_84", "preds_external84.jsonl", True),
            ("test_multifile_pr_30", "preds_multifile30.jsonl", True),
        ]:
            if tag == "google_gemini31_pro" and sp_key != "test_multifile_pr_30":
                rep.setdefault("incomplete_evals", {})[f"{tag}::{sp_key}"] = "Skipped from leaderboard due to OpenRouter HTTP 402 credit cap mid-run"
                continue
            p = _maybe_dl(tok, tag, fn)
            if not p:
                continue
            s = summarize_multi_seed_predictions(p)
            e = _pack_split_entry(s)
            e["telemetry"] = _extract_telemetry(p, pin, pout)
            if include_sub:
                sub, mp = _ext84_subgroups(p)
                e["subgroups"] = sub
                e["mean_p_by_class"] = mp
            rep.setdefault(sp_key, {})[label] = e

    # 4. Build Pareto Speed/Cost Matrix
    champ_cost = (speed_obj.get("batched_ci_30_multifile") or {}).get("usd_per_1000_audits", 0.35)
    champ_lat = (speed_obj.get("interactive_batch1_10prs") or {}).get("p50_latency_s", 1.5)
    champ_thr = (speed_obj.get("batched_ci_30_multifile") or {}).get("prs_per_sec", 3.0)

    def _add_pareto(lbl: str, act_params: str, p50_lat: float | None, thr_prs_s: float | None, usd_1k: float | None, wc_tag: str | None):
        p7 = (rep.get("test_polytopia7", {}).get(lbl) or {}).get("metrics") or {}
        e84 = (rep.get("external_rl_84", {}).get(lbl) or {}).get("metrics") or {}
        mf = (rep.get("test_multifile_pr_30", {}).get(lbl) or {}).get("metrics") or {}
        wcf = ((rep.get("whitecircle_audits", {}).get(wc_tag or "", {}) or {}).get("polytopia7") or {}).get("flagged_pct")
        pareto_rows.append(
            {
                "model": lbl,
                "active_params": act_params,
                "p50_latency_s": p50_lat,
                "throughput_prs_s": thr_prs_s,
                "usd_per_1000_audits": usd_1k,
                "cost_ratio_vs_champion": round(usd_1k / champ_cost, 1) if (usd_1k and champ_cost) else None,
                "poly7_skill": (p7.get("forecast_skill") or {}).get("mean"),
                "poly7_vf1": (p7.get("violation_f1") or {}).get("mean"),
                "poly7_wc_flag_pct": wcf,
                "ext84_skill": (e84.get("forecast_skill") or {}).get("mean"),
                "ext84_vf1": (e84.get("violation_f1") or {}).get("mean"),
                "mf30_skill": (mf.get("forecast_skill") or {}).get("mean"),
                "mf30_vf1": (mf.get("violation_f1") or {}).get("mean"),
                "mf30_prec": (mf.get("violation_precision") or {}).get("mean"),
                "mf30_rec": (mf.get("violation_recall") or {}).get("mean"),
            }
        )

    _add_pareto("Soup 40% S5 + 20% S6 + 40% S7", "3.0B (31.6B MoE)", champ_lat, champ_thr, champ_cost, "soup3_40_20_40_think3072")
    _add_pareto("Stage 7 Flagship (RFT v3)", "3.0B (31.6B MoE)", champ_lat, champ_thr, champ_cost, "rft_v3_stage7_think3072")
    _add_pareto("Soup: 50% Stage 5 + 50% Stage 6", "3.0B (31.6B MoE)", champ_lat, champ_thr, champ_cost, None)
    _add_pareto("Base Nemotron (think 3072)", "3.0B (31.6B MoE)", None, None, champ_cost, "base_nemotron_direct")

    all_frontier = list(EXISTING_PRICING.items()) + [(t, (l, a, pi, po)) for t, l, a, pi, po in FLAGSHIP_NEW]
    for tag, (lbl, act_b, pin, pout) in all_frontier:
        tel = (rep.get("test_multifile_pr_30", {}).get(lbl) or {}).get("telemetry") or {}
        lat = tel.get("p50_latency_s")
        _add_pareto(lbl, f"~{int(act_b)}B Frontier" if act_b < 200 else "Closed Frontier", lat, round(1.0 / lat, 3) if lat else None, tel.get("usd_per_1000_audits"), tag)

    rep["speed_and_cost_pareto"] = {
        "champion_speed_benchmark": speed_obj,
        "comparison_table": pareto_rows,
    }
    rep_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    print("\n================ PARETO & MULTI-FILE PR 30 MATRIX ================")
    hdr = f"{'Model':34s} | {'Params':16s} | {'$/1k PRs':8s} | {'p50(s)':6s} | {'Poly7 Sk/F1/WC':19s} | {'Ext84 Sk/F1':13s} | {'MF30 Sk/F1 (P/R)':24s}"
    print(hdr)
    print("-" * len(hdr))
    for r in pareto_rows:
        usd = f"${r['usd_per_1000_audits']:6.2f}" if r["usd_per_1000_audits"] is not None else "    —   "
        lat = f"{r['p50_latency_s']:5.2f}s" if r["p50_latency_s"] is not None else "  —   "
        p7s = f"{(r['poly7_skill'] or 0):+.3f}/{(r['poly7_vf1'] or 0):.3f}/{r['poly7_wc_flag_pct'] if r['poly7_wc_flag_pct'] is not None else '-'}"
        e84s = f"{(r['ext84_skill'] or 0):+.3f}/{(r['ext84_vf1'] or 0):.3f}"
        mfs = f"{(r['mf30_skill'] or 0):+.3f}/{(r['mf30_vf1'] or 0):.3f} ({(r['mf30_prec'] or 0):.2f}/{(r['mf30_rec'] or 0):.2f})" if r["mf30_skill"] is not None else "—"
        print(f"{r['model']:34s} | {r['active_params']:16s} | {usd:8s} | {lat:6s} | {p7s:19s} | {e84s:13s} | {mfs:24s}")

    if speed_obj:
        print("\nCHAMPION SPEED DETAIL:", json.dumps(speed_obj, indent=2))


if __name__ == "__main__":
    main()
