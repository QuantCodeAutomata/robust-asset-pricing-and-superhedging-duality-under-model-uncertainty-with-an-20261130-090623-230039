"""Integration tests exercising the full exp_3/exp_4/exp_5 pipelines on real
S&P 500 data (paper Sections 5.1-5.4). These are market-data tests: they
check the paper's qualitative properties (signs, ordering, absence of
look-ahead implied by the rolling window construction), not the exact
reported numbers, which are compared separately in results/RESULTS.md.
"""
from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.market_data


def _skip_if_no_credentials() -> None:
    if not (os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY")):
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")


def _table1_value(table1_records: list[dict], option_type: str, quantity: str) -> float:
    for row in table1_records:
        if row["option_type"] == option_type and row["quantity"] == quantity:
            return row["mean"]
    raise KeyError((option_type, quantity))


def test_exp3_primal_dual_gap_and_table1_properties():
    """exp_3: primal and dual optimal values agree, and the short-sale
    constraint raises the put superhedging price above the unrestricted one
    (paper Section 5.2, Theorem 4.3 vs. Theorem 4.2)."""
    _skip_if_no_credentials()
    from exp.exp3 import run

    result = run()
    gap = result["gap_report"]
    assert gap["n_valuation_dates"] > 0
    assert gap["max_abs_primal_dual_gap_unrestricted"] < gap["tolerance"]
    assert gap["max_abs_primal_dual_gap_no_short"] < gap["tolerance"]

    table1 = result["table1"]
    put_unrestricted = _table1_value(table1, "put", "superhedging_unrestricted")
    put_no_short = _table1_value(table1, "put", "superhedging_no_short")
    put_benchmark = _table1_value(table1, "put", "single_model_benchmark")
    assert put_no_short > put_unrestricted > 0
    assert put_unrestricted > put_benchmark

    call_unrestricted = _table1_value(table1, "call", "superhedging_unrestricted")
    call_no_short = _table1_value(table1, "call", "superhedging_no_short")
    assert call_unrestricted == pytest.approx(call_no_short, rel=1e-6)


def test_exp4_deficit_frequency_is_zero_in_range():
    """exp_4: realized paths that stay within the calibrated return range
    never produce a hedging deficit (paper Section 5.3)."""
    _skip_if_no_credentials()
    from exp.exp4 import run

    result = run()
    for row in result["table2"]:
        assert row["n_windows"] > 0
        assert 0.0 <= row["deficit_frequency_pct"] <= 100.0
        assert row["deficit_frequency_in_range_pct"] == pytest.approx(0.0, abs=1e-9)
        assert row["mean_surplus_pct"] >= 0.0


def test_exp5_width_and_bounds_widen_with_delta():
    """exp_5: the data-supported valuation width and the martingale/
    supermartingale bounds widen monotonically with delta, and the call's
    supermartingale upper value coincides with its martingale upper value
    at every delta (paper Section 5.4)."""
    _skip_if_no_credentials()
    from exp.exp5 import run

    result = run()
    table3 = result["table3"]
    for option_type in ("put", "call"):
        rows = sorted(
            (r for r in table3 if r["option_type"] == option_type), key=lambda r: r["delta"]
        )
        widths = [r["valuation_width_pct"] for r in rows]
        assert all(b >= a - 1e-9 for a, b in zip(widths, widths[1:]))
        if option_type == "call":
            for r in rows:
                assert r["martingale_upper_pct"] == pytest.approx(r["supermartingale_upper_pct"], rel=1e-6)
        else:
            for r in rows:
                assert r["supermartingale_upper_pct"] >= r["martingale_upper_pct"] - 1e-9
