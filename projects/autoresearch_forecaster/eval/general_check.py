"""General capability non-regression check (GSM8K math + verifiable instruction-following constraints).

Verifies that post-training Nemotron 3.5 Lightning on AutoResearch Forecasting causes no catastrophic
forgetting on general math or instruction-following benchmarks (mandatory Halo Competition check).
"""

import argparse
import concurrent.futures
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")

# 20 deterministic, verifiable instruction-following prompts (zero external dependencies, IFEval-style).
INSTRUCTION_CHECKS: list[dict[str, Any]] = [
    {
        "id": "if_01",
        "prompt": "List exactly 4 distinct European capital cities, one per line, using numbered bullets 1. through 4. with no extra text.",
        "check": "numbered_lines_4",
    },
    {
        "id": "if_02",
        "prompt": "Return ONLY a valid JSON object with exact keys 'language', 'year', and 'creator' describing Python. Do not wrap it in markdown fences.",
        "check": "json_keys_python",
    },
    {
        "id": "if_03",
        "prompt": "Explain what gradient clipping does in deep learning in strictly fewer than 35 words, and include the exact word 'exploding'.",
        "check": "under_35_words_exploding",
    },
    {
        "id": "if_04",
        "prompt": "Write a haiku about neural networks with exactly 3 lines and do NOT use the letter 'z' anywhere.",
        "check": "three_lines_no_z",
    },
    {
        "id": "if_05",
        "prompt": "Answer in ALL UPPERCASE with exactly one sentence: what is the chemical symbol for gold?",
        "check": "all_caps_au",
    },
    {
        "id": "if_06",
        "prompt": "Give a comma-separated list of the first 6 prime numbers in ascending order and nothing else.",
        "check": "six_primes",
    },
    {
        "id": "if_07",
        "prompt": "Write two paragraphs separated by a blank line comparing TCP and UDP. Begin the second paragraph with the exact word 'However,'.",
        "check": "two_paras_however",
    },
    {
        "id": "if_08",
        "prompt": "Output ONLY the integer result of (17 * 23) - 91, with no words or punctuation.",
        "check": "exact_300",
    },
    {
        "id": "if_09",
        "prompt": "Name 3 planets in our solar system whose names contain the letter 'a', formatted as a JSON array of strings only.",
        "check": "json_array_3_planets_a",
    },
    {
        "id": "if_10",
        "prompt": "Write a 2-sentence summary of reinforcement learning. End your response with the exact token [DONE].",
        "check": "ends_done",
    },
    {
        "id": "if_11",
        "prompt": "Reply in all lowercase letters only (no uppercase letters anywhere): what is the largest ocean on Earth?",
        "check": "all_lower_pacific",
    },
    {
        "id": "if_12",
        "prompt": "Output a markdown bullet list with exactly 3 items starting with '- ' naming three sorting algorithms. Include no intro or outro lines.",
        "check": "three_dash_bullets",
    },
    {
        "id": "if_13",
        "prompt": "Write exactly one sentence describing overfitting, and include the exact phrase 'generalization gap'.",
        "check": "one_sentence_gen_gap",
    },
    {
        "id": "if_14",
        "prompt": "Return ONLY a JSON object mapping 'square_of_9' to 81 and 'cube_of_4' to 64. No markdown fences.",
        "check": "json_math_exact",
    },
    {
        "id": "if_15",
        "prompt": "List the 4 seasons of the year separated by ' | ' on a single line and nothing else.",
        "check": "four_seasons_pipe",
    },
    {
        "id": "if_16",
        "prompt": "Write a short explanation of binary search using strictly between 20 and 45 words and do NOT use the word 'array'.",
        "check": "words_20_45_no_array",
    },
    {
        "id": "if_17",
        "prompt": "Begin your response with the exact prefix 'SUMMARY:' and explain what a hash table does in one or two sentences.",
        "check": "starts_summary",
    },
    {
        "id": "if_18",
        "prompt": "Give ONLY the 4-character ISO year when the Berlin Wall fell, with no other text.",
        "check": "exact_1989",
    },
    {
        "id": "if_19",
        "prompt": "Write 5 distinct words about space, each on its own line, with no numbering or punctuation.",
        "check": "five_single_words",
    },
    {
        "id": "if_20",
        "prompt": "Answer 'YES' or 'NO' only (one word, uppercase): is 97 a prime number?",
        "check": "exact_yes",
    },
]


def _extract_last_number(text: str) -> str | None:
    cleaned = text.split("</think>")[-1] if "</think>" in text else text
    m = re.search(r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", cleaned)
    if m:
        return m.group(1).replace(",", "")
    nums = _NUM_RE.findall(cleaned)
    return nums[-1].replace(",", "") if nums else None


def verify_instruction_check(check_id: str, text: str) -> bool:
    """Deterministically verify one instruction-following constraint."""
    s = (text.split("</think>")[-1] if "</think>" in text else text).strip()
    if check_id == "numbered_lines_4":
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        return len(lines) == 4 and all(lines[i].startswith(f"{i + 1}.") for i in range(4))
    if check_id == "json_keys_python":
        if "```" in s:
            return False
        try:
            obj = json.loads(s)
            return isinstance(obj, dict) and set(obj.keys()) == {"language", "year", "creator"}
        except json.JSONDecodeError:
            return False
    if check_id == "under_35_words_exploding":
        words = s.split()
        return 3 <= len(words) < 35 and "exploding" in s.lower()
    if check_id == "three_lines_no_z":
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        return len(lines) == 3 and ("z" not in s.lower())
    if check_id == "all_caps_au":
        letters = [ch for ch in s if ch.isalpha()]
        return bool(letters) and all(ch.isupper() for ch in letters) and "AU" in s
    if check_id == "six_primes":
        parts = [p.strip() for p in s.strip(".").split(",")]
        return parts == ["2", "3", "5", "7", "11", "13"]
    if check_id == "two_paras_however":
        paras = [p.strip() for p in re.split(r"\n\s*\n", s) if p.strip()]
        return len(paras) == 2 and paras[1].startswith("However,")
    if check_id == "exact_300":
        return s == "300"
    if check_id == "json_array_3_planets_a":
        try:
            arr = json.loads(s)
            valid = {"mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune"}
            return (
                isinstance(arr, list)
                and len(arr) == 3
                and all(isinstance(x, str) and x.lower() in valid and "a" in x.lower() for x in arr)
            )
        except json.JSONDecodeError:
            return False
    if check_id == "ends_done":
        return s.endswith("[DONE]")
    if check_id == "all_lower_pacific":
        letters = [ch for ch in s if ch.isalpha()]
        return bool(letters) and all(ch.islower() for ch in letters) and "pacific" in s
    if check_id == "three_dash_bullets":
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        return len(lines) == 3 and all(ln.startswith("- ") for ln in lines)
    if check_id == "one_sentence_gen_gap":
        sents = [seg.strip() for seg in re.split(r"[.!?]+", s) if seg.strip()]
        return len(sents) == 1 and "generalization gap" in s.lower()
    if check_id == "json_math_exact":
        if "```" in s:
            return False
        try:
            obj = json.loads(s)
            return obj == {"square_of_9": 81, "cube_of_4": 64}
        except json.JSONDecodeError:
            return False
    if check_id == "four_seasons_pipe":
        parts = [p.strip().lower() for p in s.split("|")]
        return len(parts) == 4 and (
            set(parts) == {"spring", "summer", "autumn", "winter"}
            or set(parts) == {"spring", "summer", "fall", "winter"}
        )
    if check_id == "words_20_45_no_array":
        words = s.split()
        return 20 < len(words) < 45 and ("array" not in re.findall(r"[a-z]+", s.lower()))
    if check_id == "starts_summary":
        return s.startswith("SUMMARY:") and len(s.split()) >= 5
    if check_id == "exact_1989":
        return s == "1989"
    if check_id == "five_single_words":
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        return len(lines) == 5 and len({ln.lower() for ln in lines}) == 5 and all(ln.isalpha() for ln in lines)
    if check_id == "exact_yes":
        return s == "YES"
    raise ValueError(f"Unknown check_id: {check_id}")


def load_gsm8k_slice(n: int = 40) -> list[dict[str, Any]]:
    """Load deterministic first-N test items of openai/gsm8k."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{n}]")
    rows = []
    for idx, ex in enumerate(ds):
        gt = _extract_last_number(ex["answer"])
        rows.append(
            {
                "id": f"gsm8k_{idx}",
                "prompt": [
                    {
                        "role": "user",
                        "content": f"{ex['question']}\nSolve step by step and finish with '#### <number>'.",
                    }
                ],
                "answer": gt,
            }
        )
    return rows


def score_gsm8k_prediction(completion: str, gold_answer: str) -> bool:
    """Compare extracted final numeric answer against GSM8K gold answer."""
    pred = _extract_last_number(completion)
    if pred is None or gold_answer is None:
        return False
    try:
        return abs(float(pred) - float(gold_answer)) < 1e-4
    except ValueError:
        return pred.strip() == gold_answer.strip()


def run_general_check_api(
    model: str,
    base_url: str,
    api_key: str,
    gsm_n: int = 40,
    max_tokens: int = 2048,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Run GSM8K + 20 instruction-following checks against an OpenAI-compatible endpoint."""
    from projects.autoresearch_forecaster.eval.run_benchmark import _query_openai_compat

    gsm = load_gsm8k_slice(gsm_n)

    def _run_gsm(item: dict[str, Any]) -> bool:
        try:
            comp = _query_openai_compat(item["prompt"], base_url, api_key, model, temperature=0.0, seed=42, max_tokens=max_tokens)
            return score_gsm8k_prediction(comp, item["answer"])
        except Exception:
            return False

    def _run_if(item: dict[str, Any]) -> bool:
        try:
            comp = _query_openai_compat(
                [{"role": "user", "content": item["prompt"]}],
                base_url,
                api_key,
                model,
                temperature=0.0,
                seed=42,
                max_tokens=max_tokens,
            )
            return verify_instruction_check(item["check"], comp)
        except Exception:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        gsm_hits = list(pool.map(_run_gsm, gsm))
        if_hits = list(pool.map(_run_if, INSTRUCTION_CHECKS))

    return {
        "model": model,
        "gsm8k_n": len(gsm),
        "gsm8k_acc_pct": round(100.0 * sum(gsm_hits) / max(len(gsm), 1), 2),
        "instruction_n": len(INSTRUCTION_CHECKS),
        "instruction_acc_pct": round(100.0 * sum(if_hits) / max(len(INSTRUCTION_CHECKS), 1), 2),
    }


def main() -> None:
    from projects.autoresearch_forecaster.experiments.diff_generator import load_dotenv

    load_dotenv()
    parser = argparse.ArgumentParser(description="Run general capability non-regression checks via API.")
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--base-url", type=str, default="https://api.tokenfactory.nebius.com/v1")
    parser.add_argument("--api-key-env", type=str, default="NEBIUS_API_KEY")
    parser.add_argument("--gsm-n", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    res = run_general_check_api(
        model=args.model,
        base_url=args.base_url,
        api_key=os.environ.get(args.api_key_env, "EMPTY"),
        gsm_n=args.gsm_n,
        max_tokens=args.max_tokens,
        max_workers=args.max_workers,
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
