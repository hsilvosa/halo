"""Deterministic scorer and proper scoring rules for RewindCast."""

from __future__ import annotations

import ast
import json
import math
from typing import Any

from projects.rewindcast.core.schema import extract_answer_text

REQUIRED_KEYS = {
    "base_rate",
    "probability",
    "direction",
    "confidence_band",
    "evidence",
    "python_calc",
    "key_drivers",
    "uncertainty_note",
}
VALID_STANCES = {"PRO_YES", "PRO_NO", "CONTEXT"}
VALID_BANDS = {"low", "moderate", "high"}

_SAFE_FUNCS = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "pow": pow,
    "sum": sum,
    "len": len,
    "float": float,
    "int": int,
}

_ALLOWED_AST_NODES = (
    ast.Module,
    ast.Assign,
    ast.AugAssign,
    ast.Expr,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.BoolOp,
    ast.IfExp,
    ast.Call,
    ast.List,
    ast.Tuple,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
    ast.And,
    ast.Or,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
)


def safe_eval_python_calc(code: str) -> tuple[bool, float | None, str]:
    """Safely execute a short arithmetic python_calc snippet and return (ok, p_value, err)."""
    if not isinstance(code, str) or not code.strip() or len(code) > 600:
        return False, None, "empty_or_too_long"
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, None, f"syntax_error:{exc.msg}"

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_AST_NODES):
            return False, None, f"disallowed_ast:{type(node).__name__}"
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
                return False, None, "disallowed_call"
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) > 64:
            return False, None, "string_too_long"

    ns: dict[str, Any] = dict(_SAFE_FUNCS)
    try:
        compiled = compile(tree, "<python_calc>", "exec")
        exec(compiled, {"__builtins__": {}}, ns)  # noqa: S102
    except Exception as exc:
        return False, None, f"runtime_error:{type(exc).__name__}"

    val = ns.get("p")
    if val is None:
        # Also accept probability or prob if last expression assigned it
        for alias in ("probability", "prob", "posterior"):
            if alias in ns:
                val = ns[alias]
                break
    if val is None and tree.body and isinstance(tree.body[-1], ast.Expr):
        try:
            expr_code = compile(ast.Expression(tree.body[-1].value), "<python_calc>", "eval")
            val = eval(expr_code, {"__builtins__": {}}, ns)  # noqa: S307
        except Exception:
            val = None

    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
        return False, None, "missing_numeric_p"
    p_val = float(val)
    if not (0.0 <= p_val <= 1.0):
        return False, None, "p_out_of_range"
    return True, p_val, ""


def is_byte_exact_substring(quote: str, source_text: str, min_chars: int = 20) -> bool:
    """True iff quote is a verbatim substring of source_text with at least min_chars characters."""
    if not isinstance(quote, str) or not isinstance(source_text, str):
        return False
    q = quote.strip()
    if len(q) < min_chars:
        return False
    return q in source_text


def expected_confidence_band(p: float) -> str:
    d = abs(p - 0.5)
    if d < 0.15:
        return "low"
    if d < 0.30:
        return "moderate"
    return "high"


def score_row(raw_output: str, row: dict[str, Any]) -> dict[str, Any]:
    """Score a single model output deterministically against ground-truth outcome and asOf sources."""
    outcome = int(row["outcome"])
    p_market = row.get("p_market_as_of")
    text = extract_answer_text(raw_output)

    has_markdown_fence = "```" in text
    parsed: dict[str, Any] | None = None
    json_valid = False
    if not has_markdown_fence and text.startswith("{") and text.endswith("}"):
        try:
            obj = json.loads(text)
            if isinstance(obj, dict):
                parsed = obj
                json_valid = True
        except json.JSONDecodeError:
            json_valid = False

    if not json_valid or parsed is None:
        return {
            "json_valid": False,
            "has_markdown_fence": has_markdown_fence,
            "schema_valid": False,
            "probability": 0.5,
            "outcome": outcome,
            "p_market_as_of": p_market,
            "brier_score": 0.25,
            "log_score": round(math.log(2.0), 6),
            "direction_correct": False,
            "n_quotes": 0,
            "n_quotes_exact": 0,
            "byte_exact_citation_rate": 0.0,
            "all_quotes_exact": False,
            "python_calc_exec_ok": False,
            "python_calc_matches_p": False,
            "python_calc_p": None,
            "python_calc_error": "invalid_json",
            "strict_grounded_pass": False,
            "composite_reward": 0.0,
        }

    # Schema checks
    missing = REQUIRED_KEYS - set(parsed.keys())
    prob_raw = parsed.get("probability")
    base_raw = parsed.get("base_rate")
    prob_ok = isinstance(prob_raw, (int, float)) and not isinstance(prob_raw, bool) and 0.01 <= float(prob_raw) <= 0.99
    base_ok = isinstance(base_raw, (int, float)) and not isinstance(base_raw, bool) and 0.01 <= float(base_raw) <= 0.99

    prob = float(prob_raw) if prob_ok else 0.5
    prob = min(0.99, max(0.01, prob))
    exp_dir = "YES" if prob >= 0.5 else "NO"
    dir_ok = parsed.get("direction") == exp_dir
    band_ok = parsed.get("confidence_band") == expected_confidence_band(prob)

    drivers = parsed.get("key_drivers")
    drivers_ok = isinstance(drivers, list) and 2 <= len(drivers) <= 5 and all(isinstance(x, str) and len(x.strip()) >= 5 for x in drivers)
    unc_ok = isinstance(parsed.get("uncertainty_note"), str) and len(parsed["uncertainty_note"].strip()) >= 10

    # Evidence & byte-exact quotes against frozen asOf sources
    sources = row.get("sources") or []
    src_map: dict[str, str] = {}
    for idx, src in enumerate(sources, start=1):
        sid = str(src.get("source_id") or f"S{idx}")
        full_src = f"{src.get('title') or src.get('name') or ''}\n{src.get('text') or src.get('content') or ''}"
        src_map[sid] = full_src

    evidence = parsed.get("evidence")
    evidence_struct_ok = isinstance(evidence, list) and 1 <= len(evidence) <= 4
    n_quotes = 0
    n_exact = 0
    ev_valid_items = True
    if isinstance(evidence, list):
        for ev in evidence:
            if not isinstance(ev, dict):
                ev_valid_items = False
                continue
            sid = str(ev.get("source_id") or "")
            stance = str(ev.get("stance") or "")
            quote = str(ev.get("quote") or "")
            if sid not in src_map or stance not in VALID_STANCES or not quote.strip():
                ev_valid_items = False
            n_quotes += 1
            if sid in src_map and is_byte_exact_substring(quote, src_map[sid]):
                n_exact += 1

    citation_rate = (n_exact / n_quotes) if n_quotes > 0 else 0.0
    all_quotes_exact = n_quotes >= 1 and n_exact == n_quotes

    # Safe python_calc verification
    py_ok, py_p, py_err = safe_eval_python_calc(str(parsed.get("python_calc") or ""))
    py_matches = bool(py_ok and py_p is not None and abs(py_p - prob) <= 0.025)

    schema_valid = bool(
        not missing and prob_ok and base_ok and dir_ok and band_ok and drivers_ok and unc_ok and evidence_struct_ok and ev_valid_items
    )

    # Proper scoring rules against real post-asOf ground-truth outcome
    brier = (prob - outcome) ** 2
    log_loss = -(outcome * math.log(prob) + (1 - outcome) * math.log(1.0 - prob))
    direction_correct = (prob >= 0.5 and outcome == 1) or (prob < 0.5 and outcome == 0)

    strict_grounded_pass = bool(json_valid and schema_valid and all_quotes_exact and py_matches)

    # Composite reward in [0, 1] used strictly for train/val preference pair ranking:
    # 0.55 Brier quality + 0.20 byte-exact citations + 0.15 verified python_calc + 0.10 schema
    brier_term = max(0.0, 1.0 - 2.0 * brier)  # 1.0 at perfect, 0.5 at naive 0.5, 0.0 at brier>=0.5
    composite_reward = (
        0.55 * brier_term
        + 0.20 * citation_rate
        + 0.15 * (1.0 if py_matches else (0.4 if py_ok else 0.0))
        + 0.10 * (1.0 if schema_valid else 0.0)
    )

    return {
        "json_valid": True,
        "has_markdown_fence": False,
        "schema_valid": schema_valid,
        "probability": round(prob, 6),
        "outcome": outcome,
        "p_market_as_of": p_market,
        "brier_score": round(brier, 6),
        "log_score": round(log_loss, 6),
        "direction_correct": direction_correct,
        "n_quotes": n_quotes,
        "n_quotes_exact": n_exact,
        "byte_exact_citation_rate": round(citation_rate, 6),
        "all_quotes_exact": all_quotes_exact,
        "python_calc_exec_ok": py_ok,
        "python_calc_matches_p": py_matches,
        "python_calc_p": round(py_p, 6) if py_p is not None else None,
        "python_calc_error": py_err,
        "strict_grounded_pass": strict_grounded_pass,
        "composite_reward": round(composite_reward, 6),
    }


def compute_ece(probs: list[float], outcomes: list[int], n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error."""
    if not probs:
        return 0.0
    n = len(probs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == hi)]
        if not idxs:
            continue
        avg_p = sum(probs[i] for i in idxs) / len(idxs)
        avg_y = sum(outcomes[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_p - avg_y)
    return round(ece, 6)


def aggregate_scores(row_scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate row-level metrics into summary metrics including Brier Skill Score and ECE."""
    n = len(row_scores)
    if n == 0:
        return {"n": 0}
    mean_brier = sum(s["brier_score"] for s in row_scores) / n
    bss_naive = 1.0 - (mean_brier / 0.25)

    # Also compute market crowd baseline Brier where p_market_as_of is available
    mkt_rows = [s for s in row_scores if isinstance(s.get("p_market_as_of"), (int, float))]
    market_brier = (
        sum((float(s["p_market_as_of"]) - int(s["outcome"])) ** 2 for s in mkt_rows) / len(mkt_rows)
        if mkt_rows
        else None
    )

    probs = [float(s["probability"]) for s in row_scores]
    outcomes = [int(s["outcome"]) for s in row_scores]
    ece = compute_ece(probs, outcomes, n_bins=10)

    total_quotes = sum(int(s["n_quotes"]) for s in row_scores)
    total_exact = sum(int(s["n_quotes_exact"]) for s in row_scores)
    micro_cite = (total_exact / total_quotes) if total_quotes > 0 else 0.0

    # Headline calibrated grounded score: BSS penalizing invalid/ungrounded predictions
    strict_pass_rate = sum(1 for s in row_scores if s["strict_grounded_pass"]) / n
    grounded_brier_skill = bss_naive * strict_pass_rate

    return {
        "n": n,
        "brier_score": round(mean_brier, 6),
        "brier_skill_vs_naive": round(bss_naive, 6),
        "market_crowd_brier": round(market_brier, 6) if market_brier is not None else None,
        "log_score": round(sum(s["log_score"] for s in row_scores) / n, 6),
        "ece": ece,
        "direction_accuracy": round(sum(1 for s in row_scores if s["direction_correct"]) / n, 6),
        "json_valid_rate": round(sum(1 for s in row_scores if s["json_valid"]) / n, 6),
        "schema_valid_rate": round(sum(1 for s in row_scores if s["schema_valid"]) / n, 6),
        "byte_exact_citation_rate": round(micro_cite, 6),
        "all_quotes_exact_rate": round(sum(1 for s in row_scores if s["all_quotes_exact"]) / n, 6),
        "python_calc_valid_rate": round(sum(1 for s in row_scores if s["python_calc_matches_p"]) / n, 6),
        "strict_grounded_pass_rate": round(strict_pass_rate, 6),
        "grounded_brier_skill": round(grounded_brier_skill, 6),
        "mean_composite_reward": round(sum(s["composite_reward"] for s in row_scores) / n, 6),
    }
