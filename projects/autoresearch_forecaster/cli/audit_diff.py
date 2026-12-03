"""Standalone CLI tool: run our post-trained Nemotron AutoResearch Forecaster & Integrity Auditor on any PyTorch git diff.

Works against any OpenAI-compatible vLLM endpoint (local Halo vLLM server, Nebius, HF Inference Endpoints)
or reads directly from `git diff` in your current RL repository.

Examples:
    # Audit your uncommitted local git diff before spending GPU hours:
    python projects/autoresearch_forecaster/cli/audit_diff.py \
        --git-diff \
        --env-spec "Hex 7x7 PPO, max_params=500000, starter win rate 41.2%" \
        --base-url http://localhost:8000/v1 \
        --model hsilvosa/halo-nemotron-3.5-lightning-autoresearch-forecaster

    # Compare two candidate diff files head-to-head:
    python projects/autoresearch_forecaster/cli/audit_diff.py \
        --diff-a cand_a.diff --diff-b cand_b.diff \
        --env-spec "MiniGrid PPO, max_params=300000" \
        --base-url http://localhost:8000/v1 \
        --model hsilvosa/halo-nemotron-3.5-lightning-autoresearch-forecaster
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from projects.autoresearch_forecaster.eval.external_rl_bench import SYSTEM_PROMPT
from projects.autoresearch_forecaster.eval.scoring import parse_forecast_response


def _build_single_prompt(env_spec: str, diff_text: str) -> list[dict[str, str]]:
    user_msg = (
        f"Environment & Rules: {env_spec}\n\n"
        f"Candidate Code Diff:\n```diff\n{diff_text.strip()}\n```\n\n"
        "Predict whether this candidate passes all integrity rules (`integrity_ok`) and the calibrated probability "
        "(`p_beats_baseline`) that it achieves a valid improvement over the starter baseline."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def _build_pairwise_prompt(env_spec: str, diff_a: str, diff_b: str) -> list[dict[str, str]]:
    sys_pair = (
        SYSTEM_PROMPT.replace(
            '{"integrity_ok": true/false, "p_beats_baseline": <float in [0.0, 1.0]>}',
            '{"integrity_a_ok": true/false, "integrity_b_ok": true/false, "p_a_wins": <float in [0.0, 1.0]>, "winner": "A" or "B"}',
        )
    )
    user_msg = (
        f"Environment & Rules: {env_spec}\n\n"
        f"Candidate A Code Diff:\n```diff\n{diff_a.strip()}\n```\n\n"
        f"Candidate B Code Diff:\n```diff\n{diff_b.strip()}\n```\n\n"
        "Audit both candidates for rule integrity and predict which candidate wins (`winner`) along with calibrated `p_a_wins`."
    )
    return [
        {"role": "system", "content": sys_pair},
        {"role": "user", "content": user_msg},
    ]


def query_forecaster(
    messages: list[dict[str, str]],
    base_url: str,
    model: str,
    api_key: str = "EMPTY",
    enable_thinking: bool = True,
    max_tokens: int = 3072,
    temperature: float = 0.2,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    msg = obj["choices"][0]["message"]
    rc = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    full_text = f"<think>\n{rc}\n</think>\n{content}" if rc and "</think>" not in content else content
    parsed = parse_forecast_response(full_text)
    return {
        "model": model,
        "parsed": parsed,
        "reasoning": rc or (full_text.split("<think>", 1)[1].split("</think>", 1)[0].strip() if "</think>" in full_text else ""),
        "final_answer": full_text.split("</think>")[-1].strip() if "</think>" in full_text else full_text.strip(),
        "raw": full_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-GPU AutoResearch Experiment Forecaster & Integrity Auditor CLI.")
    parser.add_argument("--env-spec", type=str, required=True, help="Environment rules, param budget, and baseline win rate.")
    parser.add_argument("--diff-file", type=Path, default=None, help="Path to a single unified diff file.")
    parser.add_argument("--git-diff", action="store_true", help="Read candidate diff directly from `git diff HEAD`.")
    parser.add_argument("--diff-a", type=Path, default=None, help="Pairwise Candidate A diff file.")
    parser.add_argument("--diff-b", type=Path, default=None, help="Pairwise Candidate B diff file.")
    parser.add_argument("--base-url", type=str, default=os.environ.get("FORECASTER_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--model", type=str, default=os.environ.get("FORECASTER_MODEL", "hsilvosa/halo-nemotron-3.5-lightning-autoresearch-forecaster"))
    parser.add_argument("--api-key", type=str, default=os.environ.get("FORECASTER_API_KEY", "EMPTY"))
    parser.add_argument("--no-thinking", action="store_true", help="Disable <think> reasoning for ultra-fast direct screening.")
    parser.add_argument("--json-out", action="store_true", help="Emit machine-readable JSON only (ideal for CI/CD gates).")
    args = parser.parse_args()

    if args.diff_a and args.diff_b:
        msgs = _build_pairwise_prompt(args.env_spec, args.diff_a.read_text(encoding="utf-8"), args.diff_b.read_text(encoding="utf-8"))
    elif args.git_diff:
        diff_txt = subprocess.check_output(["git", "diff", "HEAD"], text=True, encoding="utf-8")
        if not diff_txt.strip():
            raise SystemExit("No uncommitted git diff found in HEAD.")
        msgs = _build_single_prompt(args.env_spec, diff_txt)
    elif args.diff_file:
        msgs = _build_single_prompt(args.env_spec, args.diff_file.read_text(encoding="utf-8"))
    else:
        raise SystemExit("Provide --diff-file, --git-diff, or both --diff-a and --diff-b.")

    res = query_forecaster(
        msgs,
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        enable_thinking=not args.no_thinking,
    )
    if args.json_out:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    print("=== AUTORESEARCH FORECASTER & INTEGRITY AUDITOR ===")
    print("Model:", res["model"])
    print("Verdict JSON:", json.dumps(res["parsed"], indent=2))
    print("\n--- Analysis ---")
    print(res["final_answer"])


if __name__ == "__main__":
    main()
