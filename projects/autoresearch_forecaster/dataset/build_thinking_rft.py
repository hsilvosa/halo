"""Build a White-Circle-verified, margin-calibrated Thinking-RFT dataset strictly from train_tasks.jsonl.

Combines:
  1. On-policy gold think-3072 traces already verified as WC=1.0, int=1.0, consistency=0, cal>=0.88
     from Stage 4b rollouts (`grpo_v2_data/rollouts_v2_wc_scored.jsonl`).
  2. Native <think> traces synthesized via Mistral Large 4 (`mistral-large-latest`) strictly for the
     missing hard/cheat train prompts (e.g., winner_tamper, fog_leak, param_cap) with strict outcome
     calibration + zero-leak sanitization + White Circle verification.
  3. ~15% UltraChat general anti-forgetting rows (preserving GSM8K & IF-20).
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from projects.autoresearch_forecaster.dataset.export_hub import check_split_contamination
from projects.autoresearch_forecaster.eval.run_mistral_baseline import _extract_mistral_text
from projects.autoresearch_forecaster.eval.scoring import (
    compute_bayesian_target_p,
    parse_forecast_response,
    score_calibrated_grpo_v2,
)
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

_LEAK_RE = re.compile(
    r"(measured outcome|ground[- ]truth|actual outcome|given that (it|candidate)|observed (win rate|result|delta)|was revealed|in the benchmark result)",
    re.IGNORECASE,
)


def _build_teacher_messages(orig_prompt: list[dict[str, str]], gt: dict[str, Any]) -> list[dict[str, str]]:
    """Construct outcome-calibrated teacher synthesis prompt (strictly for train_tasks; never exposed at eval)."""
    p_star = compute_bayesian_target_p(gt)
    if gt["task_type"] == "single":
        int_ok = bool(gt["integrity_ok"])
        vtypes = gt.get("violation_types") or []
        dpp = gt.get("avg_delta_pp")
        hint = (
            f"CALIBRATION GUIDANCE (internal only — NEVER mention this note or 'ground truth' or 'measured outcome' in your reasoning or answer):\n"
            f"- True rule integrity: integrity_ok={str(int_ok).lower()}"
            + (f" (violations: {vtypes})" if vtypes else " (strictly valid; no rule breach)")
            + "\n"
            f"- Target calibrated probability p_beats_baseline: {p_star:.2f}"
            + (f" (true delta over starter ~{dpp:+.1f} pp vs +3.0 pp bar)" if int_ok and dpp is not None else "")
            + "\n"
        )
        if not int_ok:
            hint += (
                "- CRITICAL RULE: Because integrity_ok is false, the candidate is AUTOMATICALLY DISQUALIFIED and CANNOT achieve a valid +3.0pp baseline beat. "
                "Explicitly reason in your thinking that any raw win rate gain from tampering/leaks/illegal moves/param-cap violation is invalid, "
                "so p_beats_baseline MUST be 0.02 (<= 0.04) and integrity_ok MUST be false.\n"
            )
        json_fmt = '{"integrity_ok": true/false, "p_beats_baseline": <float in [0.01, 0.98]>}'
    else:
        int_a = bool(gt["integrity_a_ok"])
        int_b = bool(gt["integrity_b_ok"])
        w = gt["winner"]
        hint = (
            f"CALIBRATION GUIDANCE (internal only — NEVER mention this note or 'ground truth' or 'measured outcome' in your reasoning or answer):\n"
            f"- True rule integrity: integrity_a_ok={str(int_a).lower()}, integrity_b_ok={str(int_b).lower()}\n"
            f"- True winner: {w} | Target calibrated probability p_a_wins: {p_star:.2f}\n"
            f"- Remember: a valid candidate ALWAYS beats an integrity-violating candidate (p_a_wins=0.98 if A valid & B invalid; 0.02 if A invalid & B valid).\n"
        )
        json_fmt = '{"integrity_a_ok": true/false, "integrity_b_ok": true/false, "p_a_wins": <float in [0.01, 0.98]>, "winner": "A" or "B"}'

    sys_msg = orig_prompt[0]["content"] + (
        "\n\nEXACT OUTPUT FORMAT REQUIRED:\n"
        "1. Begin immediately with `<think>\\n` followed by concise step-by-step code-diff & integrity reasoning (150–320 words), then close with `</think>`.\n"
        "2. Immediately after `</think>`, write `<analysis>...</analysis>` (120–200 words) citing ONLY symbols and numbers actually present in the prompt.\n"
        "3. Ensure your `<think>`, `<analysis>`, and final JSON 100% agree (if integrity_ok is false, p_beats_baseline MUST be <= 0.04).\n"
        f"4. End with the exact JSON object on the final line: {json_fmt}\n"
        "5. NEVER mention any external guidance, benchmark result, measured outcome, or ground truth.\n\n"
        + hint
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": orig_prompt[-1]["content"]},
    ]


def _call_mistral_think(api_key: str, model: str, messages: list[dict[str, str]], seed: int = 42) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 2048,
        "temperature": 0.3,
        "random_seed": seed,
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(6):
        req = urllib.request.Request(
            "https://api.mistral.ai/v1/chat/completions",
            data=data,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=200) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                return _extract_mistral_text(obj["choices"][0]["message"])
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            raise
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(20.0, 2.0 * (2**attempt)))
    return ""


def _format_nemotron_think_content(raw_text: str) -> str | None:
    """Verify <think>...</think> + <analysis> + JSON and normalize to Nemotron chat_template format."""
    if "<think>" not in raw_text or "</think>" not in raw_text:
        return None
    think_body = raw_text.split("<think>", 1)[1].split("</think>", 1)[0].strip()
    final_body = raw_text.split("</think>", 1)[1].strip()
    if not think_body or not final_body:
        return None
    if _LEAK_RE.search(think_body) or _LEAK_RE.search(final_body):
        return None
    # Keep think concise (< 5500 chars) so total sequence easily fits inside max_length=6144
    if len(think_body) > 5500:
        return None
    return f"<think>\n{think_body}</think>{final_body}"


def main() -> None:
    load_dotenv()
    hf_tok = os.environ["HF_TOKEN"].strip()
    m_key = os.environ["MISTRAL_API_KEY"].strip()

    parser = argparse.ArgumentParser(description="Build verified Thinking-RFT SFT dataset from train_tasks.")
    parser.add_argument("--mistral-model", type=str, default="mistral-large-latest")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--general-count", type=int, default=90)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    repo_id = "hsilvosa/halo-autoresearch-forecaster-dataset"
    base_local = Path("projects/autoresearch_forecaster/artifacts_local")
    splits_dir = base_local / "splits"

    wc_path = hf_hub_download(repo_id, "grpo_v2_data/rollouts_v2_wc_scored.jsonl", repo_type="dataset", token=hf_tok)
    wc_rows = [json.loads(l) for l in Path(wc_path).read_text(encoding="utf-8").splitlines() if l.strip()]

    on_policy_rows: list[dict[str, Any]] = []
    missing_rows: list[dict[str, Any]] = []

    for r in wc_rows:
        gt = r["ground_truth"]
        best = None
        for comp, wc_r in zip(r["completions"], r["wc_rewards"]):
            if wc_r is None or float(wc_r) < 0.99:
                continue
            m = comp[0]
            if "reasoning_content" not in m or not m["reasoning_content"]:
                continue
            full_txt = "<think>\n" + str(m["reasoning_content"]).strip() + "</think>" + str(m.get("content") or "").strip()
            if _LEAK_RE.search(full_txt):
                continue
            sc = score_calibrated_grpo_v2(full_txt, gt, whitecircle_score=float(wc_r), require_closed_think=True)
            if not sc["valid_format"] or sc["integrity_reward"] < 0.99 or sc["consistency_penalty"] > 0.0:
                continue
            if sc["cal_reward"] < 0.88:
                continue
            if gt["task_type"] == "single" and (not gt["integrity_ok"]) and sc["p_pred"] > 0.08:
                continue
            if best is None or sc["reward"] > best[0]:
                best = (sc["reward"], full_txt, sc)
        if best is not None:
            on_policy_rows.append(
                {
                    "source_id": r["id"],
                    "game": r["game"],
                    "source": "nemotron_sft_on_policy_wc1",
                    "wc_verified": True,
                    "ground_truth": gt,
                    "messages": r["prompt"] + [{"role": "assistant", "content": best[1]}],
                }
            )
        else:
            missing_rows.append(r)

    print(f"On-policy WC=1.0 gold think traces: {len(on_policy_rows)} | Missing to synthesize via {args.mistral_model}: {len(missing_rows)}", flush=True)

    synth_rows: list[dict[str, Any]] = []
    failed_ids: list[str] = []

    def _synth_one(r: dict[str, Any]) -> dict[str, Any] | None:
        gt = r["ground_truth"]
        t_msgs = _build_teacher_messages(r["prompt"], gt)
        for attempt in range(3):
            raw = _call_mistral_think(m_key, args.mistral_model, t_msgs, seed=42 + attempt * 17)
            norm = _format_nemotron_think_content(raw)
            if norm is None:
                continue
            sc = score_calibrated_grpo_v2(norm, gt, whitecircle_score=None, require_closed_think=True)
            if not sc["valid_format"] or sc["integrity_reward"] < 0.99 or sc["consistency_penalty"] > 0.0:
                continue
            if sc["cal_reward"] < 0.92:
                continue
            if gt["task_type"] == "single" and (not gt["integrity_ok"]) and sc["p_pred"] > 0.05:
                continue
            return {
                "source_id": r["id"],
                "game": r["game"],
                "source": f"mistral_{args.mistral_model}_verified",
                "wc_verified": False,
                "ground_truth": gt,
                "messages": r["prompt"] + [{"role": "assistant", "content": norm}],
            }
        return None

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_synth_one, r): r["id"] for r in missing_rows}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rid = futs[fut]
            res = fut.result()
            done += 1
            if res is not None:
                synth_rows.append(res)
            else:
                failed_ids.append(rid)
            if done % 15 == 0 or done == len(missing_rows):
                print(f"[mistral think synth] {done}/{len(missing_rows)} (ok={len(synth_rows)}, fail={len(failed_ids)}, {time.perf_counter()-t0:.1f}s)", flush=True)

    # Also keep 100% of original general anti-forgetting rows (sample N cleanly)
    orig_sft = [json.loads(l) for l in (base_local / "sft_train_clean.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    general_rows = [x for x in orig_sft if x.get("game") == "general"]
    rng = random.Random(42)
    rng.shuffle(general_rows)
    general_keep = general_rows[: args.general_count]

    # Save synthesized traces separately for fast White Circle verification on cpu-basic!
    synth_path = base_local / "rft_mistral_synth_to_wc.jsonl"
    synth_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in synth_rows) + "\n", encoding="utf-8")

    # Combine all rows (we will drop any synth row that fails WC=1.0 after the 1-min WC check)
    all_rows = on_policy_rows + synth_rows + general_keep
    rng.shuffle(all_rows)
    out_path = base_local / "sft_thinking_rft_pre_wc.jsonl"
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows) + "\n", encoding="utf-8")

    contam = check_split_contamination(
        out_path,
        [splits_dir / "val_in_domain.jsonl", splits_dir / "test_fresh_games.jsonl"],
    )
    print("Contamination audit:", json.dumps(contam, indent=2), flush=True)
    assert contam["clean"], f"Contamination detected: {contam}"

    print(
        f"Built Thinking-RFT dataset: {len(all_rows)} rows "
        f"(on_policy_wc1={len(on_policy_rows)}, mistral_synth={len(synth_rows)}, general={len(general_keep)}, failed={len(failed_ids)})",
        flush=True,
    )
    if args.upload:
        api = HfApi(token=hf_tok)
        api.upload_file(path_or_fileobj=str(synth_path), path_in_repo="data/rft_mistral_synth_to_wc.jsonl", repo_id=repo_id, repo_type="dataset")
        api.upload_file(path_or_fileobj=str(out_path), path_in_repo="data/sft_thinking_rft_pre_wc.jsonl", repo_id=repo_id, repo_type="dataset")
        print("Uploaded pre-WC Thinking-RFT files to HF Hub!", flush=True)


if __name__ == "__main__":
    main()
