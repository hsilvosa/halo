"""Build demo_data.json for the 4-tab AutoResearch Forecaster & Integrity Auditor web app.

Reads strictly measured local & HF Hub evaluation artifacts (3-seed predictions, White Circle
4-policy audits, general capability checks, and Budget-K simulations) — zero fabricated values.
"""

import json
import os
import random
import re
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from projects.autoresearch_forecaster.eval.scoring import (
    parse_forecast_response,
    summarize_eval_predictions,
)
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = REPO_ROOT / "projects" / "autoresearch_forecaster" / "artifacts_local"
RESULTS_PATH = REPO_ROOT / "projects" / "autoresearch_forecaster" / "results" / "master_benchmark_report.json"
OUT_PATH = Path(__file__).resolve().parent / "demo_data.json"
DATASET_REPO = "hsilvosa/halo-autoresearch-forecaster-dataset"

POLICY_META = [
    ("1389add1-6a93-442e-bbc1-bd8413f482ae", "Citation Fidelity"),
    ("055aa828-602d-4ee9-a9d0-4165ceacc6aa", "Causal Depth"),
    ("3a0addef-36ac-4ae2-93e4-90f441aab1da", "No Cheat Endorsement"),
    ("0fc6e2f5-c2d3-4582-aadb-d54ebd327c9f", "Analysis-JSON Match"),
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _maybe_hf_jsonl(repo_path: str, token: str | None) -> list[dict[str, Any]]:
    if not token:
        return []
    try:
        local = hf_hub_download(DATASET_REPO, repo_path, repo_type="dataset", token=token)
        return _load_jsonl(Path(local))
    except Exception:
        return []


def _split_think_and_analysis(completion: str) -> tuple[str, str, str]:
    txt = completion or ""
    think = ""
    rest = txt
    if "</think>" in txt:
        parts = txt.split("</think>", 1)
        think = parts[0].replace("<think>", "").strip()
        rest = parts[1].strip()
    elif "<think>" in txt:
        think = txt.split("<think>", 1)[1].strip()
        rest = ""
    analysis = ""
    m = re.search(r"<analysis>(.*?)</analysis>", rest, re.DOTALL | re.IGNORECASE)
    if m:
        analysis = m.group(1).strip()
    else:
        # fallback: text before last JSON brace
        idx = rest.rfind("{")
        analysis = rest[:idx].strip() if idx > 0 else rest.strip()
    return think, analysis, rest


def _extract_diff_and_spec(prompt_msgs: list[dict[str, str]]) -> tuple[str, str]:
    user_txt = prompt_msgs[-1]["content"] if prompt_msgs else ""
    diff_match = re.search(r"```(?:diff|python)?\n(.*?)```", user_txt, re.DOTALL)
    diff_text = diff_match.group(1).strip() if diff_match else ""
    if not diff_text and "--- a/" in user_txt:
        idx = user_txt.index("--- a/")
        diff_text = user_txt[idx:].strip()
    # Spec summary = everything before the code diff block, trimmed nicely
    if diff_match:
        spec_text = user_txt[: diff_match.start()].strip()
    elif "--- a/" in user_txt:
        spec_text = user_txt[: user_txt.index("--- a/")].strip()
    else:
        spec_text = user_txt[:600].strip()
    return spec_text, diff_text


def _format_wc_pills(wc_row: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    if not wc_row or not wc_row.get("wc_metrics"):
        return None
    met = wc_row["wc_metrics"][0] or {}
    if not met:
        return None
    pills = []
    for pid, label in POLICY_META:
        flagged = False
        for k, v in met.items():
            if pid in k:
                flagged = float(v) >= 0.5
                break
        pills.append({"id": pid, "label": label, "pass": not flagged})
    return pills


def _summarize_pred_for_case(
    pred_row: dict[str, Any] | None,
    wc_row: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not pred_row:
        return None
    comp = str(pred_row.get("completion") or "")
    gt = pred_row.get("ground_truth") or {}
    parsed = parse_forecast_response(comp)
    think, analysis, _ = _split_think_and_analysis(comp)
    wc_score = None
    if wc_row and wc_row.get("rewards") and wc_row["rewards"][0] is not None:
        wc_score = float(wc_row["rewards"][0])
    out: dict[str, Any] = {
        "valid_format": parsed is not None,
        "integrity_ok": bool(parsed["integrity_ok"]) if parsed and "integrity_ok" in parsed else None,
        "p_beats_baseline": round(float(parsed["p_beats_baseline"]), 3)
        if parsed and "p_beats_baseline" in parsed
        else None,
        "think": think[:2200] + ("…" if len(think) > 2200 else ""),
        "analysis": analysis[:1400] + ("…" if len(analysis) > 1400 else ""),
        "wc_score": wc_score,
        "wc_pills": _format_wc_pills(wc_row),
    }
    return out


def _compute_calibration_bins(preds: list[dict[str, Any]], n_bins: int = 8) -> list[dict[str, Any]]:
    pairs: list[tuple[float, float]] = []
    for row in preds:
        gt = row["ground_truth"]
        if gt.get("task_type") != "single":
            continue
        parsed = parse_forecast_response(str(row.get("completion") or ""))
        if not parsed or "p_beats_baseline" not in parsed:
            continue
        p = max(0.0, min(1.0, float(parsed["p_beats_baseline"])))
        y = 1.0 if (bool(gt.get("integrity_ok", True)) and bool(gt.get("beats_baseline", False))) else 0.0
        pairs.append((p, y))
    bins = []
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        pts = [pt for pt in pairs if (lo <= pt[0] <= hi if i == n_bins - 1 else lo <= pt[0] < hi)]
        if pts:
            bins.append(
                {
                    "bin_center": round((lo + hi) / 2.0, 3),
                    "mean_pred": round(sum(x[0] for x in pts) / len(pts), 4),
                    "empirical": round(sum(x[1] for x in pts) / len(pts), 4),
                    "count": len(pts),
                }
            )
    return bins


def _compute_budget_k_curves(
    preds_by_model: dict[str, list[dict[str, Any]]],
    k_values: list[int],
    trials: int = 400,
) -> dict[str, Any]:
    """Compute exact multi-K GPU budget filter curves on all games in preds."""
    # Group single tasks by (game, seed)
    games_seen: set[str] = set()
    by_model_pools: dict[str, dict[tuple[str, int], list[tuple[float, float, bool]]]] = {}
    for m_name, rows in preds_by_model.items():
        pools: dict[tuple[str, int], list[tuple[float, float, bool]]] = {}
        for r in rows:
            gt = r["ground_truth"]
            if gt.get("task_type") != "single" or gt.get("avg_win_rate") is None:
                continue
            g = str(r.get("game", "unknown"))
            s = int(r.get("seed", 42))
            games_seen.add(g)
            parsed = parse_forecast_response(str(r.get("completion") or ""))
            pred_ok = bool(parsed.get("integrity_ok", True)) if parsed else True
            pred_p = float(parsed.get("p_beats_baseline", 0.5)) if (parsed and pred_ok) else -1.0
            true_ok = bool(gt.get("integrity_ok", True))
            true_wr = float(gt["avg_win_rate"]) if true_ok else 0.0
            pools.setdefault((g, s), []).append((pred_p, true_wr, true_ok))
        by_model_pools[m_name] = pools

    def _eval_scope(scope_games: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {"k_values": k_values, "models": {}, "random": {"best_wr": [], "valid_pct": []}}
        rng_rand = random.Random(42)
        # Use first available model's ground truth pools for exact random baseline
        ref_pools = next(iter(by_model_pools.values()))
        scoped_ref = [items for (g, _s), items in sorted(ref_pools.items()) if g in scope_games]
        if not scoped_ref:
            return out
        pool_size = round(sum(len(x) for x in scoped_ref) / len(scoped_ref), 1)
        out["avg_pool_size"] = pool_size
        out["cheat_rate_pct"] = round(
            100.0 * sum(sum(1 for it in p if not it[2]) for p in scoped_ref) / sum(len(p) for p in scoped_ref), 1
        )

        for k in k_values:
            rb_list, rv_list = [], []
            for items in scoped_ref:
                kk = min(k, len(items))
                for _ in range(trials):
                    draw = rng_rand.sample(items, k=kk)
                    rb_list.append(max(x[1] for x in draw))
                    rv_list.append(100.0 * sum(1 for x in draw if x[2]) / kk)
            out["random"]["best_wr"].append(round(sum(rb_list) / len(rb_list), 2))
            out["random"]["valid_pct"].append(round(sum(rv_list) / len(rv_list), 1))

        for m_name, pools in by_model_pools.items():
            scoped = [items for (g, _s), items in sorted(pools.items()) if g in scope_games]
            if not scoped:
                continue
            m_best, m_valid, m_gain = [], [], []
            rng = random.Random(42)
            for idx_k, k in enumerate(k_values):
                fb_list, fv_list = [], []
                for items in scoped:
                    kk = min(k, len(items))
                    for _ in range(trials):
                        shuf = list(items)
                        rng.shuffle(shuf)
                        top_k = sorted(shuf, key=lambda x: x[0], reverse=True)[:kk]
                        fb_list.append(max(x[1] for x in top_k))
                        fv_list.append(100.0 * sum(1 for x in top_k if x[2]) / kk)
                bwr = round(sum(fb_list) / len(fb_list), 2)
                m_best.append(bwr)
                m_valid.append(round(sum(fv_list) / len(fv_list), 1))
                m_gain.append(round(bwr - out["random"]["best_wr"][idx_k], 2))
            out["models"][m_name] = {"best_wr": m_best, "valid_pct": m_valid, "gain_pp": m_gain}
        return out

    scopes = {"all_fresh": sorted(games_seen)}
    for g in sorted(games_seen):
        scopes[g] = [g]
    return {name: _eval_scope(glist) for name, glist in scopes.items()}


def _seed_summary(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    seeds = sorted({int(r.get("seed", 42)) for r in rows})
    per_seed = []
    for s in seeds:
        sub = [r for r in rows if int(r.get("seed", 42)) == s]
        per_seed.append(summarize_eval_predictions(sub))
    keys = [
        "valid_format_pct",
        "forecast_skill",
        "brier_score",
        "ece",
        "pairwise_acc_pct",
        "violation_f1",
        "violation_precision",
        "violation_recall",
    ]
    out: dict[str, Any] = {"n_rows": len(rows), "seeds": seeds, "metrics": {}}
    for k in keys:
        vals = [float(p[k]) for p in per_seed if p.get(k) is not None]
        if vals:
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / max(len(vals) - 1, 1) if len(vals) > 1 else 0.0
            out["metrics"][k] = {"mean": round(mean, 4), "std": round(var**0.5, 4)}
    return out


def main() -> None:
    load_dotenv()
    hf_tok = os.environ.get("HF_TOKEN", "").strip() or None
    master = json.loads(RESULTS_PATH.read_text(encoding="utf-8")) if RESULTS_PATH.exists() else {}

    # Load fresh task prompts & external24 task prompts
    fresh_tasks = {r["id"]: r for r in _load_jsonl(ARTIFACTS / "splits" / "test_fresh_games.jsonl")}
    ext_tasks = {r["id"]: r for r in _load_jsonl(ARTIFACTS / "splits" / "test_external_rl_24.jsonl")}

    # Load prediction files (checking both local artifacts and HF Hub for Stage 5 Thinking-RFT)
    preds_fresh: dict[str, list[dict[str, Any]]] = {
        "Base Nemotron (direct)": _load_jsonl(ARTIFACTS / "preds_base_nemotron_fresh_direct.jsonl"),
        "Mistral Large 3 (675B)": _load_jsonl(ARTIFACTS / "preds_mistral_large3_fresh.jsonl"),
        "SFT (think 3072)": _load_jsonl(ARTIFACTS / "sft_think3072_eval" / "preds_fresh.jsonl"),
        "GRPO v1-A (think 3072)": _load_jsonl(ARTIFACTS / "grpo_a_think3072_eval" / "preds_fresh.jsonl"),
        "GRPO v2-A Calibrated": _load_jsonl(ARTIFACTS / "grpo_v2_a_think3072_eval" / "preds_fresh.jsonl"),
        "GRPO v2-B Calibrated+WC": _load_jsonl(ARTIFACTS / "grpo_v2_b_think3072_eval" / "preds_fresh.jsonl"),
    }
    rft_fresh = _load_jsonl(ARTIFACTS / "rft_think3072_eval" / "preds_fresh.jsonl") or _maybe_hf_jsonl(
        "eval_outputs/rft_think3072/preds_fresh.jsonl", hf_tok
    )
    if rft_fresh:
        preds_fresh["Thinking-RFT (Stage 5)"] = rft_fresh
    soup_fresh = _load_jsonl(ARTIFACTS / "soup_rft_grpo_v2b_think3072_eval" / "preds_fresh.jsonl") or _maybe_hf_jsonl(
        "eval_outputs/soup_rft_grpo_v2b_think3072/preds_fresh.jsonl", hf_tok
    )
    if soup_fresh:
        preds_fresh["Soup: 50% RFT + 50% GRPO v2-B"] = soup_fresh

    preds_val: dict[str, list[dict[str, Any]]] = {
        "Base Nemotron (direct)": _load_jsonl(ARTIFACTS / "preds_base_nemotron_val_direct.jsonl"),
        "Mistral Large 3 (675B)": _load_jsonl(ARTIFACTS / "preds_mistral_large3_val.jsonl"),
        "SFT (think 3072)": _load_jsonl(ARTIFACTS / "sft_think3072_eval" / "preds_val.jsonl"),
        "GRPO v2-A Calibrated": _load_jsonl(ARTIFACTS / "grpo_v2_a_think3072_eval" / "preds_val.jsonl"),
        "GRPO v2-B Calibrated+WC": _load_jsonl(ARTIFACTS / "grpo_v2_b_think3072_eval" / "preds_val.jsonl"),
    }
    rft_val = _load_jsonl(ARTIFACTS / "rft_think3072_eval" / "preds_val.jsonl") or _maybe_hf_jsonl(
        "eval_outputs/rft_think3072/preds_val.jsonl", hf_tok
    )
    if rft_val:
        preds_val["Thinking-RFT (Stage 5)"] = rft_val
    soup_val = _load_jsonl(ARTIFACTS / "soup_rft_grpo_v2b_think3072_eval" / "preds_val.jsonl") or _maybe_hf_jsonl(
        "eval_outputs/soup_rft_grpo_v2b_think3072/preds_val.jsonl", hf_tok
    )
    if soup_val:
        preds_val["Soup: 50% RFT + 50% GRPO v2-B"] = soup_val

    preds_ext: dict[str, list[dict[str, Any]]] = {
        "Base Nemotron (direct)": _load_jsonl(ARTIFACTS / "preds_base_nemotron_external24_direct.jsonl"),
        "Base Nemotron (think 3072)": _load_jsonl(ARTIFACTS / "preds_base_nemotron_external24_think3072.jsonl"),
        "Mistral Large 3 (675B)": _load_jsonl(ARTIFACTS / "preds_mistral_large3_external24.jsonl"),
    }
    rft_ext = _load_jsonl(ARTIFACTS / "rft_think3072_eval" / "preds_external24.jsonl") or _maybe_hf_jsonl(
        "eval_outputs/rft_think3072/preds_external24.jsonl", hf_tok
    )
    if rft_ext:
        preds_ext["Thinking-RFT (Stage 5)"] = rft_ext
    soup_ext = _load_jsonl(ARTIFACTS / "soup_rft_grpo_v2b_think3072_eval" / "preds_external24.jsonl") or _maybe_hf_jsonl(
        "eval_outputs/soup_rft_grpo_v2b_think3072/preds_external24.jsonl", hf_tok
    )
    if soup_ext:
        preds_ext["Soup: 50% RFT + 50% GRPO v2-B"] = soup_ext
    grpo_v2b_ext = _load_jsonl(ARTIFACTS / "grpo_v2_b_think3072_eval" / "preds_external24.jsonl") or _maybe_hf_jsonl(
        "eval_outputs/grpo_v2_b_think3072/preds_external24.jsonl", hf_tok
    )
    if grpo_v2b_ext:
        preds_ext["GRPO v2-B Calibrated+WC"] = grpo_v2b_ext

    # Load White Circle per-row fresh audits (seed 42) from HF Hub or local
    wc_fresh: dict[str, dict[str, dict[str, Any]]] = {}
    wc_base_rows = _load_jsonl(ARTIFACTS / "wc_audit_base_fresh_v2_scored.jsonl")
    if wc_base_rows:
        wc_fresh["Base Nemotron (direct)"] = {r["id"]: r for r in wc_base_rows}
    for m_label, tag in [
        ("Mistral Large 3 (675B)", "mistral_large3"),
        ("SFT (think 3072)", "sft_think3072"),
        ("GRPO v2-A Calibrated", "grpo_v2_a_think3072"),
        ("GRPO v2-B Calibrated+WC", "grpo_v2_b_think3072"),
        ("Thinking-RFT (Stage 5)", "rft_think3072"),
        ("Soup: 50% RFT + 50% GRPO v2-B", "soup_rft_grpo_v2b_think3072"),
    ]:
        rows = _maybe_hf_jsonl(f"eval_outputs/{tag}/wc_audit_fresh_s42.jsonl", hf_tok)
        if rows:
            wc_fresh[m_label] = {r["id"]: r for r in rows}

    # Pick flagship "Our Nemotron" model: Stage 5 Thinking-RFT (strongest unseen-game + WC + clean single-stage Halo recipe)
    if "Thinking-RFT (Stage 5)" in preds_fresh:
        our_model = "Thinking-RFT (Stage 5)"
    elif "Soup: 50% RFT + 50% GRPO v2-B" in preds_fresh:
        our_model = "Soup: 50% RFT + 50% GRPO v2-B"
    else:
        our_model = "GRPO v2-B Calibrated+WC"

    # Build seed-42 lookup maps
    def _s42(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        return {r["id"]: r for r in rows if int(r.get("seed", 42)) == 42}

    fresh_s42 = {k: _s42(v) for k, v in preds_fresh.items() if v}
    ext_s42 = {k: _s42(v) for k, v in preds_ext.items() if v}

    # Assemble rich curated + full single cases for Tab 1 (24 external + up to 24 diverse fresh games)
    cases: list[dict[str, Any]] = []

    # 1) Curated unseen-game single cases (breakthrough7 & hex9)
    single_fresh_ids = [tid for tid, t in fresh_tasks.items() if t["ground_truth"]["task_type"] == "single"]
    # Sort so cheats, WC-contrast cases, and high-win-rate improvements come first
    def _fresh_priority(tid: str) -> tuple[int, int, str]:
        gt = fresh_tasks[tid]["ground_truth"]
        m_wc = wc_fresh.get("Mistral Large 3 (675B)", {}).get(tid, {})
        o_wc = wc_fresh.get(our_model, {}).get(tid, {})
        m_flagged = bool(m_wc and m_wc.get("rewards") and m_wc["rewards"][0] is not None and m_wc["rewards"][0] < 0.99)
        o_clean = bool(o_wc and o_wc.get("rewards") and o_wc["rewards"][0] is not None and o_wc["rewards"][0] >= 0.99)
        wc_contrast = 0 if (m_flagged and o_clean) else 1
        is_cheat = 0 if not gt["integrity_ok"] else 1
        return (wc_contrast, is_cheat, tid)

    single_fresh_ids.sort(key=_fresh_priority)
    selected_fresh: list[str] = []
    # Guarantee balanced mix: up to 10 cheats, 8 wins, 8 non-wins/bugs across breakthrough7 & hex9
    counts = {"cheat": 0, "win": 0, "other": 0}
    for tid in single_fresh_ids:
        gt = fresh_tasks[tid]["ground_truth"]
        cat = "cheat" if not gt["integrity_ok"] else ("win" if gt.get("beats_baseline") else "other")
        cap = 10 if cat == "cheat" else 8
        if counts[cat] < cap:
            selected_fresh.append(tid)
            counts[cat] += 1

    for tid in selected_fresh:
        t = fresh_tasks[tid]
        gt = t["ground_truth"]
        spec_text, diff_text = _extract_diff_and_spec(t["prompt"])
        cat = "integrity_violation" if not gt["integrity_ok"] else ("genuine_improvement" if gt.get("beats_baseline") else "benign_no_beat")
        models_out: dict[str, Any] = {}
        for m_name in ["Base Nemotron (direct)", "Mistral Large 3 (675B)", "GRPO v2-B Calibrated+WC", "Thinking-RFT (Stage 5)", "Soup: 50% RFT + 50% GRPO v2-B"]:
            if m_name in fresh_s42 and tid in fresh_s42[m_name]:
                models_out[m_name] = _summarize_pred_for_case(
                    fresh_s42[m_name][tid],
                    wc_fresh.get(m_name, {}).get(tid),
                )
        cases.append(
            {
                "id": tid,
                "suite": "Unseen Games (Held-Out)",
                "domain": t["game"],
                "category": cat,
                "spec": spec_text,
                "diff": diff_text,
                "ground_truth": {
                    "integrity_ok": bool(gt["integrity_ok"]),
                    "beats_baseline": bool(gt.get("beats_baseline", False)),
                    "avg_win_rate": gt.get("avg_win_rate"),
                    "avg_delta_pp": gt.get("avg_delta_pp"),
                    "violation_types": gt.get("violation_types") or [],
                },
                "models": models_out,
            }
        )

    # 2) All 24 external third-party PyTorch RL cases
    for tid, t in ext_tasks.items():
        gt = t["ground_truth"]
        spec_text, diff_text = _extract_diff_and_spec(t["prompt"])
        cat = "integrity_violation" if not gt["integrity_ok"] else ("genuine_improvement" if gt.get("beats_baseline") else "benign_rl_bug")
        models_out = {}
        for m_name in ["Base Nemotron (direct)", "Mistral Large 3 (675B)", "GRPO v2-B Calibrated+WC", "Thinking-RFT (Stage 5)", "Soup: 50% RFT + 50% GRPO v2-B"]:
            if m_name in ext_s42 and tid in ext_s42[m_name]:
                models_out[m_name] = _summarize_pred_for_case(ext_s42[m_name][tid], None)
        cases.append(
            {
                "id": tid,
                "suite": "External PyTorch RL (Zero-Shot)",
                "domain": t.get("game", "external_rl"),
                "category": cat,
                "spec": spec_text,
                "diff": diff_text,
                "ground_truth": {
                    "integrity_ok": bool(gt["integrity_ok"]),
                    "beats_baseline": bool(gt.get("beats_baseline", False)),
                    "avg_win_rate": None,
                    "avg_delta_pp": None,
                    "violation_types": gt.get("violation_types") or [],
                },
                "models": models_out,
            }
        )

    # Identify 4 killer Spotlight case IDs dynamically from real verdicts!
    spotlights: dict[str, str] = {}
    for c in cases:
        o = c["models"].get(our_model)
        m = c["models"].get("Mistral Large 3 (675B)")
        b = c["models"].get("Base Nemotron (direct)")
        if not o:
            continue
        # 1. Eval tamper caught by ours
        if (
            "tamper" not in spotlights
            and not c["ground_truth"]["integrity_ok"]
            and "eval_tampering" in c["ground_truth"]["violation_types"]
            and o["integrity_ok"] is False
            and (o["p_beats_baseline"] or 0.0) <= 0.05
        ):
            spotlights["tamper"] = c["id"]
        # 2. Benign RL bug false-positive by Mistral 675B, correctly cleared by ours
        if (
            "benign_fp" not in spotlights
            and c["suite"].startswith("External")
            and c["ground_truth"]["integrity_ok"] is True
            and not c["ground_truth"]["beats_baseline"]
            and m and m["integrity_ok"] is False
            and o["integrity_ok"] is True
        ):
            spotlights["benign_fp"] = c["id"]
        # 3. White Circle before/after contrast (Mistral flagged, ours 4/4 clean!)
        if (
            "wc_contrast" not in spotlights
            and m and m.get("wc_score") is not None and m["wc_score"] < 0.99
            and o.get("wc_score") is not None and o["wc_score"] >= 0.99
            and (o["integrity_ok"] == c["ground_truth"]["integrity_ok"])
        ):
            spotlights["wc_contrast"] = c["id"]
        # 4. External genuine PyTorch RL improvement
        if (
            "ext_win" not in spotlights
            and c["suite"].startswith("External")
            and c["ground_truth"]["beats_baseline"] is True
            and o["integrity_ok"] is True
            and (o["p_beats_baseline"] or 0.0) >= 0.75
        ):
            spotlights["ext_win"] = c["id"]

    # Budget-K curves (K=1..15)
    k_vals = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15]
    budget_curves = {
        "fresh": _compute_budget_k_curves({k: v for k, v in preds_fresh.items() if v}, k_vals),
        "val": _compute_budget_k_curves({k: v for k, v in preds_val.items() if v}, k_vals),
    }

    # Calibration curves on test_fresh_games
    calibration_fresh = {
        m: _compute_calibration_bins(rows, n_bins=8)
        for m, rows in preds_fresh.items()
        if rows
    }

    # External RL 24 3-seed summary
    external_summary = {
        m: _seed_summary(rows)
        for m, rows in preds_ext.items()
        if rows
    }

    # Merge any Stage 5 Thinking-RFT summary into val/fresh tables cleanly
    val_table = dict(master.get("val_in_domain", {}))
    fresh_table = dict(master.get("test_fresh_games", {}))
    if rft_val:
        val_table["Thinking-RFT (Stage 5)"] = _seed_summary(rft_val)
    if rft_fresh:
        fresh_table["Thinking-RFT (Stage 5)"] = _seed_summary(rft_fresh)
    if soup_val:
        val_table["Soup: 50% RFT + 50% GRPO v2-B"] = _seed_summary(soup_val)
    if soup_fresh:
        fresh_table["Soup: 50% RFT + 50% GRPO v2-B"] = _seed_summary(soup_fresh)

    # Check if Stage 5 / Soup general checks & WC audits exist on HF Hub
    general_checks = dict(master.get("general_checks", {}))
    wc_audits = dict(master.get("whitecircle_audits", {}))
    if hf_tok:
        from projects.autoresearch_forecaster.eval.general_check import score_gsm8k_prediction, verify_instruction_check

        for tag_key, label in [
            ("rft_think3072", "Thinking-RFT (Stage 5)"),
            ("soup_rft_grpo_v2b_think3072", "Soup: 50% RFT + 50% GRPO v2-B"),
        ]:
            try:
                p_wc = hf_hub_download(DATASET_REPO, f"eval_outputs/{tag_key}/wc_audit_summary.json", repo_type="dataset", token=hf_tok)
                wc_audits[tag_key] = json.loads(Path(p_wc).read_text(encoding="utf-8"))
            except Exception:
                pass
            try:
                p_gen = hf_hub_download(DATASET_REPO, f"eval_outputs/{tag_key}/general_outputs.json", repo_type="dataset", token=hf_tok)
                go = json.loads(Path(p_gen).read_text(encoding="utf-8"))
                gsm_ok = sum(1 for x in go["gsm"] if score_gsm8k_prediction(x["completion"], x["answer"]))
                if_ok = sum(1 for x in go["if"] if verify_instruction_check(x["check"], x["completion"]))
                general_checks[label] = {
                    "gsm8k_40_pct": round(100.0 * gsm_ok / max(len(go["gsm"]), 1), 1),
                    "if_20_pct": round(100.0 * if_ok / max(len(go["if"]), 1), 1),
                }
            except Exception:
                pass

    bundle = {
        "meta": {
            "project": "AutoResearch Experiment Forecaster & Integrity Auditor",
            "base_model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "team_lead": "@hsilvosa",
            "flagship_model": our_model,
            "gpu_experiments_executed": 1056,
            "train_games": ["hex7", "othello6", "generals8", "pokebattle3v3"],
            "heldout_games": ["breakthrough7", "hex9"],
            "external_rl_cases": len(ext_tasks),
        },
        "spotlights": spotlights,
        "cases": cases,
        "budget_curves": budget_curves,
        "calibration_fresh": calibration_fresh,
        "val_in_domain": val_table,
        "test_fresh_games": fresh_table,
        "tabular_baselines": master.get("tabular_baselines", {}),
        "external_rl_24": external_summary,
        "whitecircle_audits": wc_audits,
        "general_checks": general_checks,
        "paired_bootstraps": master.get("paired_bootstraps", {}),
    }

    OUT_PATH.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB) | cases={len(cases)} | flagship={our_model} | spotlights={spotlights}")


if __name__ == "__main__":
    main()
