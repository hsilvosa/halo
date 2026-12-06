"""Zero-regression general capability check: GSM8K (100 test items) + deterministic Format-IF (50 items)."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from projects.liveclaim.eval.eval_liveclaim import _chat_completion

_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _extract_gsm8k_number(text: str) -> str | None:
    if "####" in text:
        tail = text.split("####")[-1]
        nums = _NUM_RE.findall(tail)
        if nums:
            return nums[-1].replace(",", "").rstrip(".")
    boxed = _BOXED_RE.findall(text)
    if boxed:
        nums = _NUM_RE.findall(boxed[-1])
        if nums:
            return nums[-1].replace(",", "").rstrip(".")
    nums = _NUM_RE.findall(text)
    if nums:
        return nums[-1].replace(",", "").rstrip(".")
    return None


def _numeric_equal(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return pred.strip() == gold.strip()


def _build_deterministic_if_suite() -> list[tuple[str, str, Callable[[str], bool]]]:
    """Build 50 deterministic instruction-following prompts with programmatic verifiers."""
    cases: list[tuple[str, str, Callable[[str], bool]]] = []

    topics = [
        "solar energy",
        "ocean tides",
        "public transit",
        "fiber optics",
        "urban trees",
        "battery recycling",
        "wind turbines",
        "water filtration",
        "rail freight",
        "smart grids",
    ]
    # 10 exact JSON key tasks
    for i, topic in enumerate(topics):
        prompt = (
            f"Describe {topic} as a valid JSON object with exactly two string keys: "
            '"summary" and "benefit". Output raw JSON only, no markdown fences.'
        )

        def _chk_json(txt: str) -> bool:
            s = txt.strip()
            if not (s.startswith("{") and s.endswith("}")):
                return False
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                return False
            return (
                isinstance(obj, dict)
                and set(obj.keys()) == {"summary", "benefit"}
                and all(isinstance(v, str) and bool(v.strip()) for v in obj.values())
            )

        cases.append((f"if_json_{i}", prompt, _chk_json))

    # 10 exact bullet count tasks
    for i, topic in enumerate(topics):
        count = 3 + (i % 3)  # 3, 4, or 5
        prompt = (
            f"List exactly {count} concise facts about {topic}. "
            'Each line must start with "- " and include nothing else before or after the bullets.'
        )

        def _chk_bullets(txt: str, n: int = count) -> bool:
            lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
            return len(lines) == n and all(ln.startswith("- ") and len(ln) > 5 for ln in lines)

        cases.append((f"if_bullets_{i}", prompt, _chk_bullets))

    # 10 forbidden-word + exact word-count range tasks
    forbidden_pairs = [
        ("electric vehicles", "car"),
        ("rainforests", "tree"),
        ("volcanoes", "lava"),
        ("satellites", "orbit"),
        ("glaciers", "ice"),
        ("coral reefs", "fish"),
        ("bridges", "steel"),
        ("deserts", "sand"),
        ("libraries", "book"),
        ("bicycles", "wheel"),
    ]
    for i, (subj, forb) in enumerate(forbidden_pairs):
        prompt = (
            f"Write an explanation of {subj} in 25 to 45 words. "
            f'Do NOT use the word "{forb}" anywhere (case-insensitive).'
        )

        def _chk_forb(txt: str, fw: str = forb) -> bool:
            words = re.findall(r"[A-Za-z0-9'-]+", txt)
            return 25 <= len(words) <= 45 and not re.search(rf"\b{re.escape(fw)}s?\b", txt, re.IGNORECASE)

        cases.append((f"if_forbid_{i}", prompt, _chk_forb))

    # 10 exact prefix/suffix + uppercase constraint tasks
    for i, topic in enumerate(topics):
        prompt = (
            f'Write one factual sentence about {topic} IN ALL UPPERCASE. '
            'It must begin with "STATUS: " and end with " [END]".'
        )

        def _chk_upper(txt: str) -> bool:
            s = txt.strip()
            letters = [c for c in s if c.isalpha()]
            return (
                s.startswith("STATUS: ")
                and s.endswith(" [END]")
                and len(letters) >= 10
                and all(c.isupper() for c in letters)
            )

        cases.append((f"if_upper_{i}", prompt, _chk_upper))

    # 10 exact CSV 3-row tasks
    for i, topic in enumerate(topics):
        prompt = (
            f"Output a 3-row CSV (1 header row + 2 data rows) about {topic} with columns "
            '"metric,value,unit". Output CSV lines only, no code fences.'
        )

        def _chk_csv(txt: str) -> bool:
            lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
            if len(lines) != 3 or lines[0].lower() != "metric,value,unit":
                return False
            return all(len(ln.split(",")) == 3 for ln in lines[1:])

        cases.append((f"if_csv_{i}", prompt, _chk_csv))

    return cases


def eval_general(
    api_base: str,
    model: str,
    seeds: list[int],
    gsm8k_limit: int = 100,
    temperature: float = 0.2,
    concurrency: int = 16,
) -> dict[str, Any]:
    from datasets import load_dataset  # noqa: PLC0415

    gsm_ds = load_dataset("openai/gsm8k", "main", split="test").select(range(gsm8k_limit))
    gsm_items = list(gsm_ds)
    if_cases = _build_deterministic_if_suite()

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        # GSM8K
        gsm_correct = 0

        def _run_gsm(idx: int, item: dict[str, Any]) -> bool:
            msgs = [
                {
                    "role": "system",
                    "content": "Solve the math problem step by step and put your final numeric answer in \\boxed{}.",
                },
                {"role": "user", "content": item["question"]},
            ]
            pred_txt, _ = _chat_completion(
                api_base=api_base,
                model=model,
                messages=msgs,
                temperature=temperature,
                max_tokens=768,
                seed=seed * 10000 + idx,
                enable_thinking=False,
            )
            pred_num = _extract_gsm8k_number(pred_txt)
            gold_num = _extract_gsm8k_number(item["answer"])
            return _numeric_equal(pred_num, gold_num)

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_run_gsm, idx, it) for idx, it in enumerate(gsm_items)]
            for f in as_completed(futs):
                if f.result():
                    gsm_correct += 1

        # Deterministic IF
        if_passed = 0

        def _run_if(idx: int, case: tuple[str, str, Callable[[str], bool]]) -> bool:
            _, prompt, fn = case
            pred_txt, _ = _chat_completion(
                api_base=api_base,
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=256,
                seed=seed * 20000 + idx,
                enable_thinking=False,
            )
            return bool(fn(pred_txt))

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [pool.submit(_run_if, idx, c) for idx, c in enumerate(if_cases)]
            for f in as_completed(futs):
                if f.result():
                    if_passed += 1

        per_seed.append(
            {
                "seed": seed,
                "gsm8k_acc": round(gsm_correct / len(gsm_items), 6),
                "gsm8k_n": len(gsm_items),
                "format_if_acc": round(if_passed / len(if_cases), 6),
                "format_if_n": len(if_cases),
            }
        )

    gsm_vals = [x["gsm8k_acc"] for x in per_seed]
    if_vals = [x["format_if_acc"] for x in per_seed]
    return {
        "model": model,
        "seeds": seeds,
        "mean": {
            "gsm8k_acc": round(statistics.mean(gsm_vals), 6),
            "format_if_acc": round(statistics.mean(if_vals), 6),
        },
        "std": {
            "gsm8k_acc": round(statistics.stdev(gsm_vals), 6) if len(gsm_vals) > 1 else 0.0,
            "format_if_acc": round(statistics.stdev(if_vals), 6) if len(if_vals) > 1 else 0.0,
        },
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="3-seed general capability zero-regression check.")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--gsm8k-limit", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    report = eval_general(
        api_base=args.api_base,
        model=args.model,
        seeds=seeds,
        gsm8k_limit=args.gsm8k_limit,
        temperature=args.temperature,
        concurrency=args.concurrency,
    )
    print(json.dumps(report, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
