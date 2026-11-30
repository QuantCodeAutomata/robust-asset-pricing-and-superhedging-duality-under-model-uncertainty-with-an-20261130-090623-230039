"""Unit tests for src/calibration.py (paper Section 5.1) on synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.calibration import (
    calibrate,
    calibrate_all,
    exponential_tilt,
    jeffreys_frequencies,
    state_quantiles,
    valuation_indices,
)


def _synthetic_price_series(n_months: int, seed: int = 0, drift: float = 0.004, vol: float = 0.04) -> pd.Series:
    rng = np.random.default_rng(seed)
    log_returns = rng.normal(drift, vol, size=n_months)
    levels = 100.0 * np.exp(np.cumsum(log_returns))
    dates = pd.date_range("2000-01-31", periods=n_months, freq="ME")
    return pd.Series(levels, index=dates)


def test_valuation_indices_respects_lookback_and_horizon():
    indices = valuation_indices(n_months=200, quantile_lookback=120, horizon_months=2)
    assert indices[0] == 121
    assert indices[-1] == 197
    assert len(indices) == 77


def test_state_quantiles_strictly_increasing():
    returns = np.random.default_rng(1).normal(1.005, 0.03, 500)
    g = state_quantiles(returns, 0.05, 0.50, 0.95)
    assert g[0] < g[1] < g[2]


def test_jeffreys_frequencies_sum_to_one_and_avoid_zero():
    returns = np.full(36, 1.1)  # all returns fall in the "up" interval
    p = jeffreys_frequencies(returns, thresholds=(0.9, 1.0))
    assert np.isclose(p.sum(), 1.0)
    assert np.all(p > 0.0), "Jeffreys correction must avoid exact zero probabilities"
    # all 36 observations in the up state: p_u = (36+0.5)/(36+1.5) is close to 1 but not 1
    assert p[2] > p[0] and p[2] > p[1]


def test_exponential_tilt_satisfies_martingale_condition():
    g = np.array([0.9, 1.0, 1.1])
    p = np.array([0.3, 0.4, 0.3])
    R = 1.0016  # (1.02)**(1/12)
    q = exponential_tilt(p, g, R)
    assert np.isclose(np.dot(q, g), R, atol=1e-8)
    assert np.all(q > 0.0)
    assert np.isclose(q.sum(), 1.0)


def test_exponential_tilt_requires_bracketing_states():
    g = np.array([1.01, 1.02, 1.03])
    p = np.array([0.3, 0.4, 0.3])
    R = 1.0016  # R < g_d, violates the required bracketing g_d < R < g_u
    with pytest.raises(AssertionError):
        exponential_tilt(p, g, R)


def test_calibrate_returns_three_kernels_satisfying_martingale_condition():
    prices = _synthetic_price_series(260)
    R = (1.02) ** (1.0 / 12)
    cal = calibrate(prices, t=200, R=R, windows=(36, 60, 120), quantile_lookback=120)
    assert set(cal.kernels) == {36, 60, 120}
    for L, q in cal.kernels.items():
        assert np.isclose(np.dot(q, cal.g), R, atol=1e-6), f"window {L} kernel violates E_Q[g]=R"
        assert np.all(q > 0.0)
    assert cal.g[0] < cal.g[1] < cal.g[2]
    assert np.all(cal.q_lower <= cal.q_upper)


def test_calibrate_bounds_widen_with_delta():
    prices = _synthetic_price_series(260)
    R = (1.02) ** (1.0 / 12)
    cal = calibrate(prices, t=200, R=R)
    lower0, upper0 = cal.bounds(0.0)
    lower4, upper4 = cal.bounds(0.04)
    assert np.all(lower4 <= lower0)
    assert np.all(upper4 >= upper0)
    assert np.all(lower4 >= 0.0) and np.all(upper4 <= 1.0)


def test_calibrate_all_produces_one_calibration_per_valid_date():
    prices = _synthetic_price_series(200)
    R = (1.02) ** (1.0 / 12)
    cals = calibrate_all(prices, R, windows=(36, 60, 120), quantile_lookback=120, horizon_months=2)
    expected = valuation_indices(len(prices), 120, 2)
    assert len(cals) == len(expected)
    assert [c.index for c in cals] == expected


@pytest.mark.market_data
def test_calibrate_on_real_sp500_slice_with_reduced_windows(sp500_monthly_slice):
    series, _ = sp500_monthly_slice
    assert len(series) >= 23, "need at least a reduced lookback (20) + horizon (2) + 1 history point"
    R = (1.02) ** (1.0 / 12)
    t = len(series) - 3  # leaves 2 months for the evaluation horizon
    cal = calibrate(series, t=t, R=R, windows=(6, 10, 20), quantile_lookback=20)
    assert cal.g[0] < cal.g[1] < cal.g[2]
    for q in cal.kernels.values():
        assert np.isclose(np.dot(q, cal.g), R, atol=1e-6)
