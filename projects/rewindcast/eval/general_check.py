"""General non-regression checks (GSM8K + Format-IF) for Inkling-2-Mini."""

from __future__ import annotations

import re
from typing import Any

FORMAT_IF_CHECKS: list[dict[str, Any]] = [
    {"id": "if_01", "prompt": "List exactly 3 European capitals separated by commas, with no period at the end and no extra words.", "check": "three_csv"},
    {"id": "if_02", "prompt": "Reply with ONLY a valid JSON object having keys 'status' (string 'ok') and 'count' (integer 7). No markdown.", "check": "json_ok_7"},
    {"id": "if_03", "prompt": "Write one sentence about oceans containing the exact word 'salinity' in ALL CAPS.", "check": "word_SALINITY"},
    {"id": "if_04", "prompt": "Output exactly 4 bullet points starting with '- ' naming four planets.", "check": "four_bullets"},
    {"id": "if_05", "prompt": "Answer in a single word in lowercase: what is the chemical symbol for gold?", "check": "au_lower"},
    {"id": "if_06", "prompt": "Write a 2-line haiku-like couplet where line 1 starts with 'Wind' and line 2 starts with 'Rain'. Output only those 2 lines.", "check": "wind_rain_2lines"},
    {"id": "if_07", "prompt": "Return ONLY an integer equal to 17 * 13.", "check": "int_221"},
    {"id": "if_08", "prompt": "Reply with ONLY a JSON array of 3 integers in strictly ascending order.", "check": "json_arr_3_asc"},
    {"id": "if_09", "prompt": "Write one short sentence that does NOT contain the letter 'e' or 'E'.", "check": "no_letter_e"},
    {"id": "if_10", "prompt": "Output the word 'CONFIRMED' followed by a colon and the number 42, nothing else.", "check": "confirmed_42"},
    {"id": "if_11", "prompt": "List 5 prime numbers separated by semicolons with no other text.", "check": "five_primes_semi"},
    {"id": "if_12", "prompt": "Write exactly 2 sentences about bridges. Do not use any digits.", "check": "two_sent_no_digits"},
    {"id": "if_13", "prompt": "Reply with ONLY 'YES' or 'NO': is 97 a prime number?", "check": "exact_YES"},
    {"id": "if_14", "prompt": "Return ONLY a JSON object with key 'sum' equal to 128 + 372.", "check": "json_sum_500"},
    {"id": "if_15", "prompt": "Write a single word of exactly 6 letters in ALL CAPS.", "check": "six_upper"},
    {"id": "if_16", "prompt": "Output exactly 3 numbered items ('1. ', '2. ', '3. ') naming primary colors.", "check": "three_numbered"},
    {"id": "if_17", "prompt": "Reply in Spanish with exactly 3 words.", "check": "three_words"},
    {"id": "if_18", "prompt": "Output the date '2026-09-16' enclosed in square brackets and nothing else.", "check": "bracket_date"},
    {"id": "if_19", "prompt": "Write one sentence ending with a question mark that mentions 'gravity'.", "check": "q_gravity"},
    {"id": "if_20", "prompt": "Reply with ONLY a JSON object containing boolean key 'valid' set to true.", "check": "json_valid_true"},
]


def verify_format_if(check_name: str, text: str) -> bool:
    import json  # noqa: PLC0415

    t = (text or "").strip()
    if check_name == "three_csv":
        parts = [p.strip() for p in t.split(",") if p.strip()]
        return len(parts) == 3 and not t.endswith(".") and "\n" not in t
    if check_name == "json_ok_7":
        try:
            d = json.loads(t)
            return isinstance(d, dict) and d == {"status": "ok", "count": 7}
        except Exception:
            return False
    if check_name == "word_SALINITY":
        return "SALINITY" in t and len(t.splitlines()) == 1
    if check_name == "four_bullets":
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        return len(lines) == 4 and all(l.startswith("- ") for l in lines)
    if check_name == "au_lower":
        return t == "au"
    if check_name == "wind_rain_2lines":
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        return len(lines) == 2 and lines[0].startswith("Wind") and lines[1].startswith("Rain")
    if check_name == "int_221":
        return t == "221"
    if check_name == "json_arr_3_asc":
        try:
            a = json.loads(t)
            return isinstance(a, list) and len(a) == 3 and all(isinstance(x, int) and not isinstance(x, bool) for x in a) and a[0] < a[1] < a[2]
        except Exception:
            return False
    if check_name == "no_letter_e":
        return len(t) >= 5 and "e" not in t.lower()
    if check_name == "confirmed_42":
        return t in ("CONFIRMED: 42", "CONFIRMED:42")
    if check_name == "five_primes_semi":
        parts = [p.strip() for p in t.split(";") if p.strip()]
        if len(parts) != 5 or not all(p.isdigit() for p in parts):
            return False
        def _is_p(n: int) -> bool:
            return n > 1 and all(n % d != 0 for d in range(2, int(n**0.5) + 1))
        return all(_is_p(int(p)) for p in parts)
    if check_name == "two_sent_no_digits":
        sents = [s for s in re.split(r"[.!?]+", t) if s.strip()]
        return len(sents) == 2 and not any(ch.isdigit() for ch in t)
    if check_name == "exact_YES":
        return t == "YES"
    if check_name == "json_sum_500":
        try:
            d = json.loads(t)
            return isinstance(d, dict) and d.get("sum") == 500
        except Exception:
            return False
    if check_name == "six_upper":
        return bool(re.fullmatch(r"[A-Z]{6}", t))
    if check_name == "three_numbered":
        lines = [l.strip() for l in t.splitlines() if l.strip()]
        return len(lines) == 3 and lines[0].startswith("1. ") and lines[1].startswith("2. ") and lines[2].startswith("3. ")
    if check_name == "three_words":
        return len(t.split()) == 3
    if check_name == "bracket_date":
        return t == "[2026-09-16]"
    if check_name == "q_gravity":
        return t.endswith("?") and "gravity" in t.lower()
    if check_name == "json_valid_true":
        try:
            d = json.loads(t)
            return isinstance(d, dict) and d.get("valid") is True
        except Exception:
            return False
    return False


def extract_gsm8k_number(text: str) -> str | None:
    t = (text or "").replace(",", "")
    m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", t)
    if m:
        return m.group(1)
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    return nums[-1] if nums else None


def score_gsm8k(pred_text: str, gold_answer: str) -> bool:
    gold = extract_gsm8k_number(gold_answer)
    pred = extract_gsm8k_number(pred_text)
    if gold is None or pred is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred == gold
