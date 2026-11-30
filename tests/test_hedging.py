"""Unit tests for src/hedging.py (paper Section 5.3) on a synthetic
calibrated tree with controlled realized paths."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.calibration import DateCalibration
from src.hedging import evaluate_hedge

R = 1.0016
G = np.array([0.90, 1.0016, 1.12])
S_T = 100.0
BOUND = 1.0e4


def _calibration() -> DateCalibration:
    q60 = np.array([0.3, 0.4, 0.3])
    return DateCalibration(
        index=200,
        date=pd.Timestamp("2010-01-31"),
        S_t=S_T,
        g=G,
        R=R,
        kernels={36: q60, 60: q60, 120: q60},
        q_lower=q60,
        q_upper=q60,
    )


@pytest.mark.parametrize("option_type", ["put", "call"])
@pytest.mark.parametrize("short_sale_constrained", [False, True])
def test_evaluate_hedge_in_range_path_has_no_deficit(option_type, short_sale_constrained):
    cal = _calibration()
    # a realized path strictly inside [g_d, g_u] at both steps
    S_t1 = S_T * 1.0  # G_{t+1} = 1.0, within [0.90, 1.12]
    S_t2 = S_t1 * 1.0  # G_{t+2} = 1.0, within [0.90, 1.12]
    outcome = evaluate_hedge(cal, S_t1, S_t2, option_type, short_sale_constrained, R, BOUND)
    assert outcome.in_range
    # the superhedging strategy dominates the payoff whenever both realized
    # returns stay within the calibrated states used to build it
    assert outcome.deficit_pct <= 1e-6


def test_evaluate_hedge_out_of_range_path_can_produce_deficit():
    cal = _calibration()
    S_t1 = S_T * 0.80  # far below g_d: out of the calibrated range
    S_t2 = S_t1 * 0.80
    outcome = evaluate_hedge(cal, S_t1, S_t2, "put", False, R, BOUND)
    assert not outcome.in_range


def test_call_unrestricted_and_no_short_outcomes_coincide():
    cal = _calibration()
    S_t1, S_t2 = S_T * 1.05, S_T * 1.05 * 1.03
    u = evaluate_hedge(cal, S_t1, S_t2, "call", False, R, BOUND)
    c = evaluate_hedge(cal, S_t1, S_t2, "call", True, R, BOUND)
    assert np.isclose(u.initial_cost_pct, c.initial_cost_pct, atol=1e-6)
    assert np.isclose(u.deficit_pct, c.deficit_pct, atol=1e-6)


def test_put_no_short_initial_cost_at_least_unrestricted():
    cal = _calibration()
    S_t1, S_t2 = S_T * 0.95, S_T * 0.93
    u = evaluate_hedge(cal, S_t1, S_t2, "put", False, R, BOUND)
    c = evaluate_hedge(cal, S_t1, S_t2, "put", True, R, BOUND)
    assert c.initial_cost_pct >= u.initial_cost_pct - 1e-6
