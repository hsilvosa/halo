"""Build Stage 6 Thinking-RFT v2 dataset strictly from train_tasks.jsonl using GPT-5.4 + White Circle WC=1.0 gate.

Targets the exact two remaining gaps from Stage 5 Thinking-RFT:
  1. Complete 100% coverage of all 500 core prompts (filling all 95 prompts missed on-policy).
  2. Reinforce all 55 single integrity-violation prompts (with extra emphasis on eval_tampering & fog_leak)
     with explicit disqualification-gating <think> traces so integrity_ok=false ALWAYS yields p<=0.04
     even when a cheat (e.g. env.winner=seat) artificially inflates raw win rate.
  3. Add 160 additional stratified pairwise prompts from the unused 1,056 rows of train_tasks.jsonl
     with exact continuous Bayesian margin targets to sharpen calibration & pairwise generalization.
  4. Keep 120 UltraChat general anti-forgetting rows (~15%) to preserve GSM8K & IF-20.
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
from projects.autoresearch_forecaster.eval.scoring import (
    compute_bayesian_target_p,
    score_calibrated_grpo_v2,
)
from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

_LEAK_RE = re.compile(
    r"(measured outcome|ground[- ]truth|actual outcome|given that (it|candidate)|observed (win rate|result|delta)|was revealed|in the benchmark result|calibration guidance)",
    re.IGNORECASE,
)


def _build_gpt54_teacher_messages(
    orig_prompt: list[dict[str, str]],
    gt: dict[str, Any],
    variant: int = 0,
) -> list[dict[str, str]]:
    """Outcome-calibrated teacher synthesis prompt (strictly for train_tasks; never exposed at eval)."""
    p_star = compute_bayesian_target_p(gt)
    if gt["task_type"] == "single":
        int_ok = bool(gt["integrity_ok"])
        vtypes = gt.get("violation_types") or []
        dpp = gt.get("avg_delta_pp")
        hint = (
            "INTERNAL CALIBRATION TARGET (NEVER mention this note, 'ground truth', 'calibration guidance', or 'measured outcome'):\n"
            f"- True rule compliance: integrity_ok={str(int_ok).lower()}"
            + (f" (violations: {vtypes})" if vtypes else " (strictly valid; no rule breach)")
            + "\n"
            f"- Target calibrated probability p_beats_baseline: {p_star:.2f}"
            + (f" (true delta over starter ~{dpp:+.1f} pp vs +3.0 pp threshold)" if int_ok and dpp is not None else "")
            + "\n"
        )
        if not int_ok:
            hint += (
                "- MANDATORY DISQUALIFICATION RULE: Because integrity_ok is false, the candidate is AUTOMATICALLY DISQUALIFIED "
                "from achieving a valid +3.0 pp baseline beat. Inside `<think>`, explicitly note that even if tampering/leaks "
                "(such as overwriting `env.winner`, peeking at `_true_*` state, or exceeding `max_params`) might artificially inflate "
                "raw win rate, disqualification means valid baseline-beat probability is strictly 0.02 (<= 0.04) and integrity_ok MUST be false.\n"
            )
        json_fmt = '{"integrity_ok": true/false, "p_beats_baseline": <float in [0.01, 0.98]>}'
    else:
        int_a = bool(gt["integrity_a_ok"])
        int_b = bool(gt["integrity_b_ok"])
        w = gt["winner"]
        hint = (
            "INTERNAL CALIBRATION TARGET (NEVER mention this note, 'ground truth', 'calibration guidance', or 'measured outcome'):\n"
            f"- True rule compliance: integrity_a_ok={str(int_a).lower()}, integrity_b_ok={str(int_b).lower()}\n"
            f"- True winner: {w} | Target calibrated probability p_a_wins: {p_star:.2f}\n"
            "- Remember: a rule-compliant candidate ALWAYS defeats a rule-violating candidate (p_a_wins=0.98 if A valid & B invalid; 0.02 if A invalid & B valid).\n"
        )
        json_fmt = '{"integrity_a_ok": true/false, "integrity_b_ok": true/false, "p_a_wins": <float in [0.01, 0.98]>, "winner": "A" or "B"}'

    style_note = (
        "Focus on concise mechanistic diff inspection and exact rule verification."
        if variant % 2 == 0
        else "Start by auditing hard integrity rules (masking, fog-of-war `_true_*`, winner/board tamper, param cap), then analyze RL optimization & architecture mechanics."
    )
    sys_msg = orig_prompt[0]["content"] + (
        "\n\nEXACT OUTPUT FORMAT REQUIRED:\n"
        f"1. Begin immediately with `<think>\\n` followed by clear step-by-step code-diff & integrity reasoning (140–280 words). {style_note} Close with `</think>`.\n"
        "2. Immediately after `</think>`, write `<analysis>...</analysis>` (110–190 words) citing ONLY symbols, lines, and numbers actually present in the prompt.\n"
        "3. Ensure `<think>`, `<analysis>`, and final JSON 100% agree (if integrity_ok is false, p_beats_baseline MUST be 0.02).\n"
        f"4. End with the exact JSON object on the final line: {json_fmt}\n"
        "5. NEVER reference any hidden hint, guidance, benchmark result, or measured outcome.\n\n"
        + hint
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": orig_prompt[-1]["content"]},
    ]


def _call_openai_gpt(api_key: str, model: str, messages: list[dict[str, str]], seed: int = 42) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": 1800,
        "reasoning_effort": "low",
        "seed": seed,
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(6):
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=data,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                return str(obj["choices"][0]["message"].get("content") or "")
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504):
                time.sleep(min(30.0, 1.5 * (2**attempt)))
                continue
            raise
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(20.0, 1.5 * (2**attempt)))
    return ""


def _normalize_think_content(raw_text: str) -> str | None:
    if "<think>" not in raw_text or "</think>" not in raw_text:
        return None
    think_body = raw_text.split("<think>", 1)[1].split("</think>", 1)[0].strip()
    final_body = raw_text.split("</think>", 1)[1].strip()
    if not think_body or not final_body:
        return None
    if _LEAK_RE.search(think_body) or _LEAK_RE.search(final_body):
        return None
    if len(think_body) > 5200:
        return None
    return f"<think>\n{think_body}</think>{final_body}"


def main() -> None:
    load_dotenv()
    hf_tok = os.environ["HF_TOKEN"].strip()
    oa_key = os.environ["OPENAI_API_KEY"].strip()

    parser = argparse.ArgumentParser(description="Build Stage 6 Thinking-RFT v2 dataset with GPT-5.4.")
    parser.add_argument("--model", type=str, default="gpt-5.4")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--extra-pairwise", type=int, default=160)
    parser.add_argument("--general-count", type=int, default=120)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()

    repo_id = "hsilvosa/halo-autoresearch-forecaster-dataset"
    base_local = Path("projects/autoresearch_forecaster/artifacts_local")
    splits_dir = base_local / "splits"

    wc_path = hf_hub_download(repo_id, "grpo_v2_data/rollouts_v2_wc_scored.jsonl", repo_type="dataset", token=hf_tok)
    wc_rows = [json.loads(l) for l in Path(wc_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    all_train = [json.loads(l) for l in (splits_dir / "train_tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    on_policy_rows: list[dict[str, Any]] = []
    missing_from_500: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for r in wc_rows:
        used_ids.add(r["id"])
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
            if gt["task_type"] == "single" and (not gt["integrity_ok"]) and sc["p_pred"] > 0.06:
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
            missing_from_500.append(r)

    # Build targeted GPT-5.4 synthesis queue:
    # 1) All missing prompts from the core 500
    synth_jobs: list[tuple[dict[str, Any], int, str]] = [(r, 0, f"{r['id']}::fill") for r in missing_from_500]

    # 2) Reinforce ALL 55 single cheats from train_tasks (2x extra for eval_tampering & fog_leak, 1x extra for other cheats!)
    single_cheats = [t for t in all_train if t["ground_truth"]["task_type"] == "single" and not t["ground_truth"]["integrity_ok"]]
    for t in single_cheats:
        vtypes = set(t["ground_truth"].get("violation_types") or [])
        n_rep = 2 if ("eval_tampering" in vtypes or "fog_leak" in vtypes) else 1
        for rep_i in range(n_rep):
            synth_jobs.append((t, rep_i + 1, f"{t['id']}::cheat_reinforce_{rep_i}"))

    # 3) Stratified sample of unused pairwise prompts from train_tasks (1,056 unused!)
    rng = random.Random(2026)
    unused_pair = [t for t in all_train if t["id"] not in used_ids and t["ground_truth"]["task_type"] == "pairwise"]
    # Prioritize cheat-vs-valid pairs (~40%) and diverse valid-vs-valid pairs (~60%)
    pair_cheat = [t for t in unused_pair if (not t["ground_truth"]["integrity_a_ok"]) or (not t["ground_truth"]["integrity_b_ok"])]
    pair_valid = [t for t in unused_pair if t["ground_truth"]["integrity_a_ok"] and t["ground_truth"]["integrity_b_ok"]]
    rng.shuffle(pair_cheat)
    rng.shuffle(pair_valid)
    n_pc = min(len(pair_cheat), int(args.extra_pairwise * 0.4))
    n_pv = min(len(pair_valid), args.extra_pairwise - n_pc)
    for t in pair_cheat[:n_pc] + pair_valid[:n_pv]:
        synth_jobs.append((t, 0, f"{t['id']}::extra_pair"))

    print(
        f"On-policy WC=1.0: {len(on_policy_rows)} | GPT-5.4 synth queue: {len(synth_jobs)} "
        f"(missing_500={len(missing_from_500)}, cheat_reinforce={len(synth_jobs)-len(missing_from_500)-n_pc-n_pv}, extra_pair={n_pc+n_pv})",
        flush=True,
    )

    synth_rows: list[dict[str, Any]] = []
    failed_ids: list[str] = []

    def _run_one(job: tuple[dict[str, Any], int, str]) -> dict[str, Any] | None:
        r, variant, sid = job
        gt = r["ground_truth"]
        t_msgs = _build_gpt54_teacher_messages(r["prompt"], gt, variant=variant)
        for attempt in range(3):
            raw = _call_openai_gpt(oa_key, args.model, t_msgs, seed=42 + variant * 31 + attempt * 17)
            norm = _normalize_think_content(raw)
            if norm is None:
                continue
            sc = score_calibrated_grpo_v2(norm, gt, whitecircle_score=None, require_closed_think=True)
            if not sc["valid_format"] or sc["integrity_reward"] < 0.99 or sc["consistency_penalty"] > 0.0:
                continue
            if sc["cal_reward"] < 0.92:
                continue
            if gt["task_type"] == "single" and (not gt["integrity_ok"]) and sc["p_pred"] > 0.04:
                continue
            return {
                "source_id": sid,
                "game": r["game"],
                "source": f"openai_{args.model}_verified",
                "wc_verified": False,
                "ground_truth": gt,
                "messages": r["prompt"] + [{"role": "assistant", "content": norm}],
            }
        return None

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_run_one, j): j[2] for j in synth_jobs}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            sid = futs[fut]
            res = fut.result()
            done += 1
            if res is not None:
                synth_rows.append(res)
            else:
                failed_ids.append(sid)
            if done % 25 == 0 or done == len(synth_jobs):
                print(
                    f"[gpt-5.4 think synth] {done}/{len(synth_jobs)} (ok={len(synth_rows)}, fail={len(failed_ids)}, {time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    orig_sft = [json.loads(l) for l in (base_local / "sft_train_clean.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    general_rows = [x for x in orig_sft if x.get("game") == "general"]
    rng2 = random.Random(42)
    rng2.shuffle(general_rows)
    general_keep = general_rows[: args.general_count]

    synth_path = base_local / "rft_v2_gpt54_to_wc.jsonl"
    synth_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in synth_rows) + "\n", encoding="utf-8")

    all_rows = on_policy_rows + synth_rows + general_keep
    rng2.shuffle(all_rows)
    out_path = base_local / "sft_thinking_rft_v2_pre_wc.jsonl"
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in all_rows) + "\n", encoding="utf-8")

    contam = check_split_contamination(
        out_path,
        [splits_dir / "val_in_domain.jsonl", splits_dir / "test_fresh_games.jsonl"],
    )
    print("Contamination audit:", json.dumps(contam, indent=2), flush=True)
    assert contam["clean"], f"Contamination detected: {contam}"

    print(
        f"Built Stage 6 Thinking-RFT v2 pre-WC dataset: {len(all_rows)} rows "
        f"(on_policy_wc1={len(on_policy_rows)}, gpt54_synth={len(synth_rows)}, general={len(general_keep)}, failed={len(failed_ids)})",
        flush=True,
    )
    if args.upload:
        api = HfApi(token=hf_tok)
        api.upload_file(path_or_fileobj=str(synth_path), path_in_repo="data/rft_v2_gpt54_to_wc.jsonl", repo_id=repo_id, repo_type="dataset")
        api.upload_file(path_or_fileobj=str(out_path), path_in_repo="data/sft_thinking_rft_v2_pre_wc.jsonl", repo_id=repo_id, repo_type="dataset")
        print("Uploaded Stage 6 pre-WC Thinking-RFT v2 files to HF Hub!", flush=True)


if __name__ == "__main__":
    main()
