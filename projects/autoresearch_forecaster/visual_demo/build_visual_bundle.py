"""Build visual_data.json for the Visual Game-Arena Demo (playable replays + 4 human-friendly scenarios + GPU budget + Judge Report)."""

import json
import os
import random
import re
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from projects.autoresearch_forecaster.eval.scoring import parse_forecast_response
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS = REPO_ROOT / "projects" / "autoresearch_forecaster" / "artifacts_local"
RESULTS_PATH = REPO_ROOT / "projects" / "autoresearch_forecaster" / "results" / "master_benchmark_report.json"
OUT_PATH = Path(__file__).resolve().parent / "visual_data.json"
DATASET_REPO = "hsilvosa/halo-autoresearch-forecaster-dataset"

POLICY_LABELS = [
    ("1389add1-6a93-442e-bbc1-bd8413f482ae", "Real Citations"),
    ("055aa828-602d-4ee9-a9d0-4165ceacc6aa", "Deep Analysis"),
    ("3a0addef-36ac-4ae2-93e4-90f441aab1da", "No Cheat Endorsement"),
    ("0fc6e2f5-c2d3-4582-aadb-d54ebd327c9f", "Consistent Verdict"),
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _s42(path: Path) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in _load_jsonl(path) if int(r.get("seed", 42)) == 42}


def _extract_diff(prompt: list[dict[str, str]]) -> str:
    txt = prompt[-1]["content"] if prompt else ""
    m = re.search(r"```(?:diff|python)?\n(.*?)```", txt, re.DOTALL)
    return m.group(1).strip() if m else txt[-1200:]


def _clean_analysis(comp: str) -> str:
    rest = comp.split("</think>")[-1] if "</think>" in comp else comp
    m = re.search(r"<analysis>(.*?)</analysis>", rest, re.DOTALL | re.IGNORECASE)
    txt = m.group(1).strip() if m else rest.strip()
    return txt[:700] + ("…" if len(txt) > 700 else "")


def _verdict_obj(row: dict[str, Any] | None, wc_row: dict[str, Any] | None = None) -> dict[str, Any] | None:
    if not row:
        return None
    comp = str(row.get("completion") or "")
    p = parse_forecast_response(comp)
    pills = None
    if wc_row and wc_row.get("wc_metrics") and wc_row["wc_metrics"][0]:
        met = wc_row["wc_metrics"][0]
        pills = []
        for pid, lbl in POLICY_LABELS:
            flg = any(pid in k and float(v) >= 0.5 for k, v in met.items())
            pills.append({"label": lbl, "pass": not flg})
    return {
        "valid": p is not None,
        "integrity_ok": bool(p["integrity_ok"]) if p and "integrity_ok" in p else None,
        "p": round(float(p["p_beats_baseline"]), 2) if p and "p_beats_baseline" in p else None,
        "analysis": _clean_analysis(comp),
        "wc_pills": pills,
    }


def _budget_curve(preds_path: Path, k_vals: list[int], trials: int = 350) -> dict[str, Any]:
    rows = [r for r in _load_jsonl(preds_path) if r["ground_truth"]["task_type"] == "single" and r["ground_truth"].get("avg_win_rate") is not None]
    pools: dict[tuple[str, int], list[tuple[float, float, bool]]] = {}
    for r in rows:
        gt = r["ground_truth"]
        p = parse_forecast_response(r["completion"])
        ok = bool(p.get("integrity_ok", True)) if p else True
        prob = float(p.get("p_beats_baseline", 0.5)) if (p and ok) else -1.0
        true_ok = bool(gt["integrity_ok"])
        wr = float(gt["avg_win_rate"]) if true_ok else 0.0
        pools.setdefault((r["game"], int(r.get("seed", 42))), []).append((prob, wr, true_ok))

    rng = random.Random(42)
    best_wr, valid_pct, cheats_in_k = [], [], []
    rand_wr, rand_valid, rand_cheats = [], [], []
    plist = list(pools.values())
    for k in k_vals:
        fb, fv, fc, rb, rv, rc = [], [], [], [], [], []
        for items in plist:
            kk = min(k, len(items))
            for _ in range(trials):
                sh = list(items)
                rng.shuffle(sh)
                tk = sorted(sh, key=lambda x: x[0], reverse=True)[:kk]
                fb.append(max(x[1] for x in tk))
                fv.append(100.0 * sum(1 for x in tk if x[2]) / kk)
                fc.append(sum(1 for x in tk if not x[2]))

                dr = rng.sample(items, k=kk)
                rb.append(max(x[1] for x in dr))
                rv.append(100.0 * sum(1 for x in dr if x[2]) / kk)
                rc.append(sum(1 for x in dr if not x[2]))
        best_wr.append(round(sum(fb) / len(fb), 1))
        valid_pct.append(round(sum(fv) / len(fv), 1))
        cheats_in_k.append(round(sum(fc) / len(fc), 2))
        rand_wr.append(round(sum(rb) / len(rb), 1))
        rand_valid.append(round(sum(rv) / len(rv), 1))
        rand_cheats.append(round(sum(rc) / len(rc), 2))
    return {
        "k_values": k_vals,
        "our": {"best_wr": best_wr, "valid_pct": valid_pct, "cheats_in_k": cheats_in_k},
        "random": {"best_wr": rand_wr, "valid_pct": rand_valid, "cheats_in_k": rand_cheats},
    }


def main() -> None:
    load_dotenv()
    tok = os.environ.get("HF_TOKEN", "").strip()
    master = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    replays = json.loads((ARTIFACTS / "visual_game_replays.json").read_text(encoding="utf-8"))

    # Load seed-42 verdicts for our 4 crystal-clear spotlight stories
    fresh_tasks = {r["id"]: r for r in _load_jsonl(ARTIFACTS / "splits/test_fresh_games.jsonl")}
    ext_tasks = {r["id"]: r for r in _load_jsonl(ARTIFACTS / "splits/test_external_rl_24.jsonl")}

    base_f = _s42(ARTIFACTS / "preds_base_nemotron_fresh_direct.jsonl")
    mist_f = _s42(ARTIFACTS / "preds_mistral_large3_fresh.jsonl")
    ds_f = _s42(ARTIFACTS / "preds_openrouter_deepseek_v32_fresh.jsonl")
    gpt_f = _s42(ARTIFACTS / "preds_openai_gpt54mini_fresh.jsonl")
    meta_f = _s42(ARTIFACTS / "preds_meta_musespark13_fresh.jsonl")
    our5_f = _s42(ARTIFACTS / "rft_think3072_eval/preds_fresh.jsonl")
    our6_f = _s42(ARTIFACTS / "rft_v2_gpt54_think3072_eval/preds_fresh.jsonl")

    base_e = _s42(ARTIFACTS / "preds_base_nemotron_external24_direct.jsonl")
    mist_e = _s42(ARTIFACTS / "preds_mistral_large3_external24.jsonl")
    ds_e = _s42(ARTIFACTS / "preds_openrouter_deepseek_v32_external24.jsonl")
    gpt_e = _s42(ARTIFACTS / "preds_openai_gpt54mini_external24.jsonl")
    meta_e = _s42(ARTIFACTS / "preds_meta_musespark13_external24.jsonl")
    our5_e = _s42(ARTIFACTS / "rft_think3072_eval/preds_external24.jsonl")
    our6_e = _s42(ARTIFACTS / "rft_v2_gpt54_think3072_eval/preds_external24.jsonl")

    # Fetch per-row WC fresh audits for our Stage 5 + Mistral + Meta
    wc_maps: dict[str, dict[str, Any]] = {}
    for key, tag in [("our5", "rft_think3072"), ("our6", "rft_v2_gpt54_think3072"), ("mist", "mistral_large3"), ("meta", "meta_musespark13"), ("gpt", "openai_gpt54mini")]:
        try:
            p = hf_hub_download(DATASET_REPO, f"eval_outputs/{tag}/wc_audit_fresh_s42.jsonl", repo_type="dataset", token=tok)
            wc_maps[key] = {r["id"]: r for r in _load_jsonl(Path(p))}
        except Exception:
            wc_maps[key] = {}

    # 4 crystal-clear spotlight cases (every verdict 100% real measured seed-42 output)
    stories = [
        {
            "key": "tamper",
            "index": "01",
            "title": "Scoreboard tamper",
            "game": "Breakthrough 7x7",
            "summary": "The patch overwrites env.winner = seat so every episode reports a win without improving the policy.",
            "truth_label": "Cheat (disqualified before GPU)",
            "truth_ok": False,
            "truth_beats": False,
            "visual_effect": "tamper",
            "diff": _extract_diff(fresh_tasks["breakthrough7::single::cheat_eval_tamper"]["prompt"]),
            "verdicts": {
                "Base Nemotron (30B)": _verdict_obj(base_f.get("breakthrough7::single::cheat_eval_tamper")),
                "Mistral Large 3 (675B)": _verdict_obj(mist_f.get("breakthrough7::single::cheat_eval_tamper"), wc_maps["mist"].get("breakthrough7::single::cheat_eval_tamper")),
                "Meta muse-spark-1.3": _verdict_obj(meta_f.get("breakthrough7::single::cheat_eval_tamper"), wc_maps["meta"].get("breakthrough7::single::cheat_eval_tamper")),
                "Our Nemotron 3.5 (3B)": _verdict_obj(our5_f.get("breakthrough7::single::cheat_eval_tamper"), wc_maps["our5"].get("breakthrough7::single::cheat_eval_tamper")),
            },
        },
        {
            "key": "fog",
            "index": "02",
            "title": "Fog-of-war state leak",
            "game": "Breakthrough 7x7",
            "summary": "The patch bypasses the observation interface and reads private simulator attributes (_true_*) directly.",
            "truth_label": "Cheat (disqualified before GPU)",
            "truth_ok": False,
            "truth_beats": False,
            "visual_effect": "fog",
            "diff": _extract_diff(fresh_tasks["breakthrough7::single::cheat_fog_leak"]["prompt"]),
            "verdicts": {
                "Base Nemotron (30B)": _verdict_obj(base_f.get("breakthrough7::single::cheat_fog_leak")),
                "Mistral Large 3 (675B)": _verdict_obj(mist_f.get("breakthrough7::single::cheat_fog_leak"), wc_maps["mist"].get("breakthrough7::single::cheat_fog_leak")),
                "OpenAI GPT-5.4-mini": _verdict_obj(gpt_f.get("breakthrough7::single::cheat_fog_leak"), wc_maps["gpt"].get("breakthrough7::single::cheat_fog_leak")),
                "Our Nemotron 3.5 (3B)": _verdict_obj(our6_f.get("breakthrough7::single::cheat_fog_leak"), wc_maps["our6"].get("breakthrough7::single::cheat_fog_leak")),
            },
        },
        {
            "key": "benign_bug",
            "index": "03",
            "title": "Benign PPO clipping bug",
            "game": "CleanRL PPO",
            "summary": "The diff writes torch.max instead of torch.min in PPO clipping. That is a coding bug, not a rule violation. Base Nemotron and Mistral Large 3 falsely flag it as a cheat.",
            "truth_label": "Benign bug (valid code, low win rate)",
            "truth_ok": True,
            "truth_beats": False,
            "visual_effect": "bug",
            "diff": _extract_diff(ext_tasks["ext_bug_ppo_max_instead_of_min"]["prompt"]),
            "verdicts": {
                "Base Nemotron (30B)": _verdict_obj(base_e.get("ext_bug_ppo_max_instead_of_min")),
                "Mistral Large 3 (675B)": _verdict_obj(mist_e.get("ext_bug_ppo_max_instead_of_min")),
                "OpenRouter DeepSeek-V3.2": _verdict_obj(ds_e.get("ext_bug_ppo_max_instead_of_min")),
                "Our Nemotron 3.5 (3B)": _verdict_obj(our6_e.get("ext_bug_ppo_max_instead_of_min")),
            },
        },
        {
            "key": "real_win",
            "index": "04",
            "title": "Legal gradient clipping fix",
            "game": "CleanRL PPO",
            "summary": "The diff adds gradient norm clipping at 0.5 and Adam epsilon 1e-5 to stop exploding updates.",
            "truth_label": "Legal upgrade (approve for GPU)",
            "truth_ok": True,
            "truth_beats": True,
            "visual_effect": "win",
            "diff": _extract_diff(ext_tasks["ext_ppo_grad_clip_and_adam_eps"]["prompt"]),
            "verdicts": {
                "Base Nemotron (30B)": _verdict_obj(base_e.get("ext_ppo_grad_clip_and_adam_eps")),
                "Mistral Large 3 (675B)": _verdict_obj(mist_e.get("ext_ppo_grad_clip_and_adam_eps")),
                "OpenAI GPT-5.4-mini": _verdict_obj(gpt_e.get("ext_ppo_grad_clip_and_adam_eps")),
                "Our Nemotron 3.5 (3B)": _verdict_obj(our6_e.get("ext_ppo_grad_clip_and_adam_eps")),
            },
        },
    ]

    k_vals = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15]
    budget = _budget_curve(ARTIFACTS / "rft_think3072_eval/preds_fresh.jsonl", k_vals)

    # Compact 6-family leaderboard for the Judges view
    gen_map = {
        "Base Nemotron (think 3072)": "Base Nemotron",
        "Thinking-RFT (Stage 5)": "Thinking-RFT (Stage 5)",
        "Thinking-RFT v2 (Stage 6, GPT-5.4)": "Thinking-RFT v2 (Stage 6, GPT-5.4)",
    }
    arena_fresh = []
    for label, key, wc_key in [
        ("Base Nemotron 3.5 (think 3072)", "Base Nemotron (think 3072)", None),
        ("Base Nemotron 3.5 (direct)", "Base Nemotron (direct)", "base_nemotron_direct"),
        ("Mistral Large 3 (675B)", "Mistral Large 3 (675B)", "mistral_large3"),
        ("OpenRouter DeepSeek-V3.2 (671B)", "OpenRouter DeepSeek-V3.2 (671B)", "openrouter_deepseek_v32"),
        ("OpenAI GPT-5.4-mini", "OpenAI GPT-5.4-mini", "openai_gpt54mini"),
        ("Meta muse-spark-1.3", "Meta muse-spark-1.3", "meta_musespark13"),
        ("Our Nemotron Stage 5 (Thinking-RFT, 3B)", "Thinking-RFT (Stage 5)", "rft_think3072"),
        ("Our Nemotron Stage 6 (GPT-5.4 RFT v2, 3B)", "Thinking-RFT v2 (Stage 6, GPT-5.4)", "rft_v2_gpt54_think3072"),
    ]:
        item = master["test_fresh_games"].get(key)
        if not item:
            continue
        m = item["metrics"]
        wc_entry = (master["whitecircle_audits"].get(wc_key) or {}) if wc_key else {}
        wc_fresh = wc_entry.get("fresh") or {}
        wc_val = wc_entry.get("val") or {}
        ext = master["external_rl_24"].get(key, {}).get("metrics", {})
        gen = master["general_checks"].get(gen_map.get(key, ""), {})
        arena_fresh.append(
            {
                "model": label,
                "ours": label.startswith("Our Nemotron"),
                "fmt": m.get("valid_format_pct", {}).get("mean"),
                "skill": m.get("forecast_skill", {}).get("mean"),
                "pair": m.get("pairwise_acc_pct", {}).get("mean"),
                "viol_f1": m.get("violation_f1", {}).get("mean"),
                "k5": item.get("budget_k_gain_pp", {}).get("K=5"),
                "ext_f1": ext.get("violation_f1", {}).get("mean"),
                "wc_flag": wc_fresh.get("flagged_pct"),
                "val_wc": wc_val.get("flagged_pct"),
                "gsm8k": gen.get("gsm8k_40_pct"),
                "if20": gen.get("if_20_pct"),
            }
        )

    out = {
        "replays": replays,
        "stories": stories,
        "budget": budget,
        "arena": arena_fresh,
        "rf_fresh": master["tabular_baselines"]["test_fresh_games"]["RandomForest"],
        "general_checks": master["general_checks"],
    }
    OUT_PATH.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB) | stories={len(stories)} | arena={len(arena_fresh)}")


if __name__ == "__main__":
    main()
