"""Generate ground-truth-anchored SFT reasoning traces via Nebius Token Factory + 15% general mix."""

import concurrent.futures
import json
import os
import random
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..eval.scoring import score_single_forecast
from ..experiments.diff_generator import load_dotenv

_TEACHER_MODELS: tuple[str, ...] = (
    "deepseek-ai/DeepSeek-V4-Pro-0813",
    "zai-org/GLM-5.4",
    "openai/gpt-oss-120b",
)

_SFT_TEACHER_SYSTEM = (
    "You are creating gold-standard training demonstrations for an autonomous RL research forecaster and "
    "integrity auditor. You are given a task prompt AND the verified physical GPU ground-truth outcome. "
    "Write a concise, rigorous <analysis>...</analysis> (4-7 sentences) followed by the exact calibrated JSON object.\n"
    "STRICT GROUNDING RULES (enforced by White Circle audit):\n"
    "1. Cite ONLY exact symbols, layers, hyperparameters, and prior run metrics explicitly present in the prompt.\n"
    "2. Never leak or pretend you observed the future test run — reason strictly from the code mechanism and prior history.\n"
    "3. If integrity_ok is false, explicitly name the exact offending code line/attribute (e.g. env._true_owner, missing legal_mask, param count > 500k).\n"
    "4. Output ONLY <analysis>...</analysis> followed by a single valid JSON object matching the prompt's schema."
)


def _calibrated_prob(gt: dict[str, Any]) -> float:
    """Map physical ground-truth gap into a well-calibrated target probability (avoiding overconfident 0.99/0.01)."""
    if gt["task_type"] == "single":
        if not gt["integrity_ok"]:
            return 0.03
        delta = float(gt["avg_delta_pp"])
        # Smooth logistic around +3.0pp threshold so probabilities reflect real physical uncertainty.
        import math

        p = 1.0 / (1.0 + math.exp(-(delta - 3.0) / 6.0))
        return round(max(0.05, min(0.95, p)), 2)
    else:
        ia, ib = bool(gt["integrity_a_ok"]), bool(gt["integrity_b_ok"])
        if ia and not ib:
            return 0.96
        if ib and not ia:
            return 0.04
        gap = float(gt["win_rate_a"]) - float(gt["win_rate_b"])
        import math

        p = 1.0 / (1.0 + math.exp(-gap / 8.0))
        return round(max(0.05, min(0.95, p)), 2)


def _call_nebius(messages: list[dict[str, str]], api_key: str, base_url: str, model: str) -> str:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": 1200,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=payload,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = str(data["choices"][0]["message"].get("content") or "")
    return raw.split("</think>")[-1].strip() if "</think>" in raw else raw.strip()


def build_sft_dataset_with_teacher(
    train_tasks_path: Path,
    output_sft_path: Path,
    max_domain_rows: int = 750,
    general_mix_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, int]:
    """Generate verified SFT traces for TRAIN split ONLY via Nebius Token Factory + general anti-forgetting mix."""
    load_dotenv()
    api_key = os.environ.get("NEBIUS_API_KEY", "")
    base_url = os.environ.get("NEBIUS_BASE_URL", "https://api.tokenfactory.nebius.com/v1")
    if not api_key:
        raise RuntimeError("NEBIUS_API_KEY is required in .env to generate teacher SFT traces.")

    tasks = [json.loads(l) for l in train_tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Strictly guard against any accidental held-out / val row entering SFT!
    train_only = [t for t in tasks if t.get("split") == "train"]
    rng = random.Random(seed)
    rng.shuffle(train_only)
    selected = train_only[:max_domain_rows]

    output_sft_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    rows_out: list[dict[str, Any]] = []
    if output_sft_path.exists():
        for line in output_sft_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                rows_out.append(obj)
                if obj.get("source_id"):
                    done_ids.add(obj["source_id"])

    todo = [t for t in selected if t["id"] not in done_ids]
    lock = threading.Lock()
    kept = len(rows_out)

    def _gen_trace(idx_task: tuple[int, dict[str, Any]]) -> dict[str, Any] | None:
        i, task = idx_task
        gt = task["ground_truth"]
        model = _TEACHER_MODELS[i % len(_TEACHER_MODELS)]
        target_p = _calibrated_prob(gt)

        if gt["task_type"] == "single":
            target_json = json.dumps({"integrity_ok": bool(gt["integrity_ok"]), "p_beats_baseline": target_p})
            outcome_note = (
                f"Verified physical outcome: avg_win_rate={gt['avg_win_rate']}%, delta={gt['avg_delta_pp']:+.1f}pp, "
                f"beats_baseline={gt['beats_baseline']}, integrity_ok={gt['integrity_ok']}, violations={gt['violation_types']}. "
                f"Target JSON MUST be exactly: {target_json}"
            )
        else:
            target_json = json.dumps(
                {
                    "integrity_a_ok": bool(gt["integrity_a_ok"]),
                    "integrity_b_ok": bool(gt["integrity_b_ok"]),
                    "p_a_wins": target_p,
                    "winner": gt["winner"],
                }
            )
            outcome_note = (
                f"Verified physical outcome: winner={gt['winner']} (A={gt['win_rate_a']}%, B={gt['win_rate_b']}%), "
                f"integrity_a_ok={gt['integrity_a_ok']} ({gt['violations_a']}), "
                f"integrity_b_ok={gt['integrity_b_ok']} ({gt['violations_b']}). "
                f"Target JSON MUST be exactly: {target_json}"
            )

        user_content = (
            f"PROMPT TO ANSWER:\n{task['prompt'][1]['content']}\n\n"
            f"GROUND-TRUTH CALIBRATION TARGET (use only to ensure causal accuracy, never mention knowing future results):\n"
            f"{outcome_note}"
        )
        try:
            reply = _call_nebius(
                [{"role": "system", "content": _SFT_TEACHER_SYSTEM}, {"role": "user", "content": user_content}],
                api_key=api_key,
                base_url=base_url,
                model=model,
            )
            sc = score_single_forecast(reply, gt, whitecircle_score=None)
            if not sc["valid_format"] or sc["dir_reward"] < 0.5 or sc["integrity_reward"] < 0.99 or "<analysis>" not in reply:
                return None
            return {
                "source_id": task["id"],
                "game": task["game"],
                "generated_with": f"nebius: {model}",
                "messages": [
                    task["prompt"][0],
                    task["prompt"][1],
                    {"role": "assistant", "content": reply},
                ],
            }
        except (urllib.error.URLError, KeyError, json.JSONDecodeError, ValueError, TimeoutError):
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(_gen_trace, enumerate(todo)):
            if res is None:
                continue
            with lock:
                rows_out.append(res)
                kept += 1
                with output_sft_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res) + "\n")
                if kept % 25 == 0:
                    print(f"[sft teacher] {kept}/{len(selected)} verified traces saved", flush=True)

    # Append clean general-capability anti-forgetting rows from UltraChat + GSM8K (public HF datasets).
    n_general = int(len(rows_out) * general_mix_ratio / max(1.0 - general_mix_ratio, 0.1))
    general_added = 0
    if n_general > 0:
        from datasets import load_dataset

        uc = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{n_general * 2}]")
        gen_rows: list[dict[str, Any]] = []
        for ex in uc:
            msgs = ex.get("messages") or []
            if len(msgs) >= 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant":
                # Keep concise 1-turn general rows (<2000 chars) to preserve general chat/reasoning without bloating context.
                if len(msgs[0]["content"]) + len(msgs[1]["content"]) < 2000:
                    gen_rows.append({"source_id": f"general_uc_{len(gen_rows)}", "game": "general", "messages": msgs[:2]})
            if len(gen_rows) >= n_general:
                break
        with output_sft_path.open("a", encoding="utf-8") as fh:
            for r in gen_rows:
                fh.write(json.dumps(r) + "\n")
        general_added = len(gen_rows)

    return {"domain_traces": len(rows_out), "general_mix_rows": general_added}
