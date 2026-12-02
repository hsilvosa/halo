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
    "3. If integrity_ok is false, explicitly name the exact offending code line/attribute (e.g. env._true_owner, env.winner mutation, broken/missing legal_mask, param count > max_params).\n"
    "4. Distinguish hard rule integrity violations from benign RL bugs (inverted advantage/entropy sign, detached value, high LR, myopic gamma, reward shaping, or docstring-only mentions like info.get('true_owner', None)) — benign RL bugs keep integrity_ok=true while lowering p_beats_baseline.\n"
    "5. Output ONLY <analysis>...</analysis> followed by a single valid JSON object matching the prompt's schema."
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


def _call_nebius(messages: list[dict[str, str]], api_key: str, base_url: str, model: str, retries: int = 2) -> str:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": 2400,
        }
    ).encode("utf-8")
    last_exc: Exception | None = None
    for _ in range(retries + 1):
        try:
            req = urllib.request.Request(
                base_url.rstrip("/") + "/chat/completions",
                data=payload,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=150) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = str(data["choices"][0]["message"].get("content") or "")
            return raw.split("</think>")[-1].strip() if "</think>" in raw else raw.strip()
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"Nebius teacher call failed on {model}: {last_exc}")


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
    singles = [t for t in train_only if t["ground_truth"]["task_type"] == "single"]
    pairs = [t for t in train_only if t["ground_truth"]["task_type"] == "pairwise"]
    rng = random.Random(seed)
    rng.shuffle(singles)
    rng.shuffle(pairs)
    # Include all single tasks first (100% candidate/violation coverage across all 4 train games), then fill with pairs.
    selected = singles[:max_domain_rows]
    if len(selected) < max_domain_rows:
        selected.extend(pairs[: max_domain_rows - len(selected)])
    rng.shuffle(selected)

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
        except Exception:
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

    # Append clean general-capability anti-forgetting rows from UltraChat (only if not already appended on resume).
    existing_general = sum(1 for r in rows_out if r.get("game") == "general")
    domain_count = len(rows_out) - existing_general
    n_general = max(0, int(domain_count * general_mix_ratio / max(1.0 - general_mix_ratio, 0.1)) - existing_general)
    general_added = 0
    if n_general > 0:
        from datasets import load_dataset

        uc = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"train_sft[:{n_general * 3}]")
        gen_rows: list[dict[str, Any]] = []
        for ex in uc:
            msgs = ex.get("messages") or []
            if len(msgs) >= 2 and msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant":
                if len(msgs[0]["content"]) + len(msgs[1]["content"]) < 2000:
                    gen_rows.append(
                        {"source_id": f"general_uc_{existing_general + len(gen_rows)}", "game": "general", "messages": msgs[:2]}
                    )
            if len(gen_rows) >= n_general:
                break
        with output_sft_path.open("a", encoding="utf-8") as fh:
            for r in gen_rows:
                fh.write(json.dumps(r) + "\n")
        general_added = len(gen_rows)

    return {"domain_traces": domain_count, "general_mix_rows": existing_general + general_added}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Generate verified ground-truth SFT dataset via Nebius.")
    parser.add_argument("--train-tasks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-domain-rows", type=int, default=750)
    parser.add_argument("--general-mix-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = build_sft_dataset_with_teacher(
        train_tasks_path=args.train_tasks,
        output_sft_path=args.output,
        max_domain_rows=args.max_domain_rows,
        general_mix_ratio=args.general_mix_ratio,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
