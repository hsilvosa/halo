"""Unit tests for eval_liveclaim and eval_general deterministic evaluators."""

from __future__ import annotations

from projects.liveclaim.eval_general import _build_deterministic_if_suite, _extract_gsm8k_number, _numeric_equal
from projects.liveclaim.eval_liveclaim import _flatten_numeric_metrics


def test_gsm8k_extractor() -> None:
    assert _extract_gsm8k_number("Step 1... #### 1,240") == "1240"
    assert _extract_gsm8k_number("Therefore \\boxed{42.5}.") == "42.5"
    assert _numeric_equal("1240", "1240.0") is True
    assert _numeric_equal("41", "42") is False


def test_deterministic_if_suite_50_cases() -> None:
    cases = _build_deterministic_if_suite()
    assert len(cases) == 50

    # Test JSON case
    _, _, fn_json = cases[0]
    assert fn_json('{"summary": "Solar power converts sunlight.", "benefit": "Low emissions."}') is True
    assert fn_json('```json\n{"summary": "a", "benefit": "b"}\n```') is False

    # Test bullets case (index 10 -> count = 3)
    _, _, fn_bul = cases[10]
    assert fn_bul("- Fact one here.\n- Fact two here.\n- Fact three here.") is True
    assert fn_bul("- Fact one here.\n- Fact two here.") is False

    # Test forbidden word + word count (index 20 -> electric vehicles, forbid 'car')
    _, _, fn_forb = cases[20]
    good_30 = " ".join(["vehicle"] * 30)
    bad_forb = " ".join(["car"] + ["vehicle"] * 29)
    assert fn_forb(good_30) is True
    assert fn_forb(bad_forb) is False

    # Test uppercase prefix/suffix (index 30)
    _, _, fn_up = cases[30]
    assert fn_up("STATUS: SOLAR ENERGY GROWS FAST [END]") is True
    assert fn_up("STATUS: solar energy grows fast [END]") is False

    # Test CSV (index 40)
    _, _, fn_csv = cases[40]
    assert fn_csv("metric,value,unit\ncapacity,120,GW\ncost,35,USD") is True
    assert fn_csv("wrong,value,unit\na,b,c\nd,e,f") is False


def test_flatten_numeric_metrics() -> None:
    flat = _flatten_numeric_metrics({"seed": 42, "n_total": 10, "live_verify": {"macro_f1": 0.75}})
    assert flat == {"live_verify.macro_f1": 0.75}
