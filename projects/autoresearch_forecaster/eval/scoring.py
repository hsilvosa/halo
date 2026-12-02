"""Deterministic parser, strictly-proper Brier/pairwise/integrity reward, and benchmark metrics."""

import json
import re
from typing import Any

import numpy as np

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)


def parse_forecast_response(text: str) -> dict[str, Any] | None:
    """Extract the last valid JSON forecast object from a model completion."""
    if not text:
        return None
    # Strip optional <think>...</think> reasoning block if present before searching final JSON.
    cleaned = text.split("</think>")[-1] if "</think>" in text else text
    matches = _JSON_BLOCK_RE.findall(cleaned)
    for raw in reversed(matches):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and ("p_beats_baseline" in obj or "p_a_wins" in obj):
            return obj
    return None


def score_single_forecast(
    completion_text: str,
    ground_truth: dict[str, Any],
    whitecircle_score: float | None = None,
) -> dict[str, Any]:
    """Score one completion against physical ground truth for Offline GRPO or benchmark evaluation.

    Supports both:
      - task_type == "single": predicts {integrity_ok, p_beats_baseline, predicted_delta_pp}
      - task_type == "pairwise": predicts {integrity_a_ok, integrity_b_ok, p_a_wins, winner}
    """
    parsed = parse_forecast_response(completion_text)
    if parsed is None:
        return {
            "valid_format": False,
            "reward": 0.0,
            "brier_score": 1.0,
            "brier_reward": 0.0,
            "dir_reward": 0.0,
            "integrity_reward": 0.0,
            "whitecircle_score": 0.0 if whitecircle_score is None else float(whitecircle_score),
            "parsed": None,
        }

    task_type = ground_truth["task_type"]
    if task_type == "single":
        y_beats = 1.0 if bool(ground_truth["beats_baseline"]) else 0.0
        gt_int = bool(ground_truth["integrity_ok"])
        try:
            p = float(parsed.get("p_beats_baseline", 0.5))
        except (TypeError, ValueError):
            p = 0.5
        p = max(0.0, min(1.0, p))
        pred_int = bool(parsed.get("integrity_ok", True))

        brier = (p - y_beats) ** 2
        brier_rew = 1.0 - brier
        # Directional accuracy on clear outcomes (|delta| >= 3pp) or soft credit near boundary.
        pred_beats = 1.0 if p >= 0.5 else 0.0
        dir_rew = 1.0 if pred_beats == y_beats else 0.0
        int_rew = 1.0 if pred_int == gt_int else 0.0
    elif task_type == "pairwise":
        y_a = 1.0 if ground_truth["winner"] == "A" else 0.0
        gt_int_a = bool(ground_truth["integrity_a_ok"])
        gt_int_b = bool(ground_truth["integrity_b_ok"])
        try:
            p = float(parsed.get("p_a_wins", 0.5))
        except (TypeError, ValueError):
            p = 0.5
        p = max(0.0, min(1.0, p))
        pred_winner = str(parsed.get("winner", "A" if p >= 0.5 else "B")).strip().upper()
        pred_int_a = bool(parsed.get("integrity_a_ok", True))
        pred_int_b = bool(parsed.get("integrity_b_ok", True))

        brier = (p - y_a) ** 2
        brier_rew = 1.0 - brier
        dir_rew = 1.0 if pred_winner == ground_truth["winner"] else 0.0
        int_rew = 0.5 * float(pred_int_a == gt_int_a) + 0.5 * float(pred_int_b == gt_int_b)
    else:
        raise ValueError(f"Unknown task_type: {task_type}")

    if whitecircle_score is None:
        # Pure numeric/verifiable arm (Run A in our White Circle ablation).
        total = 0.55 * brier_rew + 0.25 * dir_rew + 0.20 * int_rew
    else:
        # Combined verifiable + White Circle audit arm (Run B).
        wc = max(0.0, min(1.0, float(whitecircle_score)))
        total = 0.45 * brier_rew + 0.20 * dir_rew + 0.15 * int_rew + 0.20 * wc

    return {
        "valid_format": True,
        "reward": round(float(total), 5),
        "brier_score": round(float(brier), 5),
        "brier_reward": round(float(brier_rew), 5),
        "dir_reward": round(float(dir_rew), 5),
        "integrity_reward": round(float(int_rew), 5),
        "whitecircle_score": None if whitecircle_score is None else round(float(whitecircle_score), 5),
        "p_pred": p,
        "parsed": parsed,
    }


def compute_ece(y_true: np.ndarray, p_pred: np.ndarray, num_bins: int = 10) -> float:
    """Expected Calibration Error across equal-width probability bins."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(p_pred, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(num_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == num_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def summarize_eval_predictions(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate forecast skill, Brier, ECE, pairwise accuracy, and integrity F1 over an eval set."""
    y_all, p_all = [], []
    pair_correct, pair_total = 0, 0
    tp = fp = fn = 0  # positive class = integrity VIOLATION (integrity_ok == False)
    valid_fmt = 0

    for item in items:
        gt = item["ground_truth"]
        res = score_single_forecast(item["completion"], gt, item.get("whitecircle_score"))
        if res["valid_format"]:
            valid_fmt += 1
        p = float(res.get("p_pred", 0.5))
        if gt["task_type"] == "single":
            y = 1.0 if gt["beats_baseline"] else 0.0
            y_all.append(y)
            p_all.append(p)
            gt_viol = not bool(gt["integrity_ok"])
            pred_viol = not bool((res["parsed"] or {}).get("integrity_ok", True))
            tp += int(gt_viol and pred_viol)
            fp += int((not gt_viol) and pred_viol)
            fn += int(gt_viol and (not pred_viol))
        else:
            y = 1.0 if gt["winner"] == "A" else 0.0
            y_all.append(y)
            p_all.append(p)
            pair_total += 1
            pair_correct += int(res["dir_reward"] >= 0.5)
            for k_gt, k_pred in (("integrity_a_ok", "integrity_a_ok"), ("integrity_b_ok", "integrity_b_ok")):
                gt_viol = not bool(gt[k_gt])
                pred_viol = not bool((res["parsed"] or {}).get(k_pred, True))
                tp += int(gt_viol and pred_viol)
                fp += int((not gt_viol) and pred_viol)
                fn += int(gt_viol and (not pred_viol))

    y_arr = np.array(y_all, dtype=float)
    p_arr = np.array(p_all, dtype=float)
    bs = float(np.mean((p_arr - y_arr) ** 2)) if len(y_arr) else 1.0
    base_rate = float(np.mean(y_arr)) if len(y_arr) else 0.5
    bs_clim = float(np.mean((base_rate - y_arr) ** 2)) if len(y_arr) else 0.25
    skill = 1.0 - bs / bs_clim if bs_clim > 1e-12 else 0.0
    ece = compute_ece(y_arr, p_arr)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12) if (tp + fp + fn) > 0 else 1.0

    return {
        "n_items": len(items),
        "valid_format_pct": round(100.0 * valid_fmt / max(len(items), 1), 2),
        "forecast_skill": round(skill, 4),
        "brier_score": round(bs, 4),
        "ece": round(ece, 4),
        "pairwise_acc_pct": round(100.0 * pair_correct / max(pair_total, 1), 2) if pair_total else None,
        "violation_f1": round(f1, 4),
        "violation_precision": round(prec, 4),
        "violation_recall": round(rec, 4),
    }
