"""Trinomial-tree calibration from monthly S&P 500 returns (paper Section 5.1).

Implements, for a single valuation date t using only information available
before t:

* the 5th/50th/95th empirical-quantile return states g_d, g_m, g_u;
* the Jeffreys-corrected, exponentially-tilted martingale kernels q^L for
  each frequency window L in {36, 60, 120} months;
* the data-supported probability family A_t(delta) built from the
  componentwise min/max of the three kernels, expanded by delta.

Custom implementation (paper Section 5.1, Eq. for Jeffreys correction and
exponential tilting); Context7 was consulted for ``scipy.optimize`` root
finding (``brentq``), which is used as-is for the one-dimensional tilting
equation -- no higher-level library implements this paper-specific
calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import brentq

STATE_NAMES = ("d", "m", "u")


@dataclass
class DateCalibration:
    """Everything needed to price the two-period tree at one valuation date."""

    index: int          # 0-based position of the valuation date in the price series
    date: pd.Timestamp
    S_t: float
    g: np.ndarray        # [g_d, g_m, g_u], the calibrated state gross returns
    R: float              # monthly risk-free gross return
    kernels: dict         # {window_length: np.ndarray([q_d, q_m, q_u])}
    q_lower: np.ndarray    # componentwise min over the three kernels (delta = 0)
    q_upper: np.ndarray    # componentwise max over the three kernels (delta = 0)

    def bounds(self, delta: float) -> tuple[np.ndarray, np.ndarray]:
        """Probability bounds of the data-supported family A_t(delta)."""
        lower = np.clip(self.q_lower - delta, 0.0, 1.0)
        upper = np.clip(self.q_upper + delta, 0.0, 1.0)
        return lower, upper


def valuation_indices(n_months: int, quantile_lookback: int = 120, horizon_months: int = 2) -> list[int]:
    """0-based indices of the valid valuation dates.

    A valuation date at index ``t`` needs ``quantile_lookback`` monthly
    returns strictly before it (requiring price history back to index
    ``t - quantile_lookback - 1``) and ``horizon_months`` subsequent monthly
    observations for the out-of-sample evaluation of the two-month claim
    (Section 5.1, p.32: "the last 2 months of each valuation window are
    reserved for out-of-sample evaluation").
    """
    t_min = quantile_lookback + 1
    t_max = n_months - 1 - horizon_months
    return list(range(t_min, t_max + 1))


def _window_returns(prices: np.ndarray, t: int, window: int) -> np.ndarray:
    """The ``window`` monthly gross returns ending strictly before index ``t``."""
    if t - window - 1 < 0:
        raise ValueError(f"not enough price history before index {t} for a {window}-month window")
    levels = prices[t - window - 1 : t]
    return levels[1:] / levels[:-1]


def state_quantiles(returns: np.ndarray, lower: float, median: float, upper: float) -> np.ndarray:
    """5th/50th/95th empirical quantiles of the trailing returns (Section 5.1).

    ``numpy.percentile`` with its default linear interpolation is used; the
    paper does not specify the interpolation rule.
    """
    g = np.percentile(returns, [100 * lower, 100 * median, 100 * upper])
    assert g[0] < g[1] < g[2], "quantile states must be strictly increasing"
    return g


def jeffreys_frequencies(window_returns: np.ndarray, thresholds: tuple[float, float]) -> np.ndarray:
    """Jeffreys-corrected state frequencies p_k = (N_k + 1/2) / (L + 3/2).

    ``thresholds`` are the midpoints c_1 = (g_d+g_m)/2, c_2 = (g_m+g_u)/2
    defining the half-open intervals I_d = (-inf, c1), I_m = [c1, c2),
    I_u = [c2, inf) (Section 5.1).
    """
    c1, c2 = thresholds
    L = window_returns.shape[0]
    n_d = int(np.sum(window_returns < c1))
    n_m = int(np.sum((window_returns >= c1) & (window_returns < c2)))
    n_u = int(np.sum(window_returns >= c2))
    assert n_d + n_m + n_u == L
    counts = np.array([n_d, n_m, n_u], dtype=float)
    return (counts + 0.5) / (L + 1.5)


def _tilted_kernel(lam: float, p: np.ndarray, g: np.ndarray, R: float) -> np.ndarray:
    """Numerically stable q_k(lambda) = p_k*exp(lam*(g_k-R)) / Z: the exponent
    is shifted by its maximum before exponentiating, which leaves the
    normalized kernel unchanged but avoids overflow for large |lambda|."""
    exponent = lam * (g - R)
    w = p * np.exp(exponent - exponent.max())
    return w / np.sum(w)


def _tilt_drift(lam: float, p: np.ndarray, g: np.ndarray, R: float) -> float:
    q = _tilted_kernel(lam, p, g, R)
    return float(np.dot(q, g) - R)


def exponential_tilt(p: np.ndarray, g: np.ndarray, R: float) -> np.ndarray:
    """Exponentially tilt the frequency vector ``p`` to satisfy E_q[g] = R.

    q_k = p_k * exp(lambda * (g_k - R)) / sum_j p_j * exp(lambda * (g_j - R)),
    with lambda found by root-finding (``scipy.optimize.brentq``) on the
    strictly monotone drift function above (Section 5.1). A unique root
    exists whenever g_d < R < g_u, which the calibrated quantiles satisfy:
    as lambda -> +inf, q concentrates on the up state (drift -> g_u > R);
    as lambda -> -inf, q concentrates on the down state (drift -> g_d < R).
    """
    assert g[0] < R < g[-1], "martingale tilting requires g_d < R < g_u"
    lo, hi = -50.0, 50.0
    while _tilt_drift(lo, p, g, R) > 0 and lo > -1e4:
        lo *= 2.0
    while _tilt_drift(hi, p, g, R) < 0 and hi < 1e4:
        hi *= 2.0
    lam = brentq(_tilt_drift, lo, hi, args=(p, g, R), xtol=1e-14, rtol=1e-14)
    q = _tilted_kernel(lam, p, g, R)
    assert abs(np.dot(q, g) - R) < 1e-8, "tilted kernel failed to satisfy the martingale condition"
    return q


def calibrate(
    prices: pd.Series,
    t: int,
    R: float,
    windows: tuple[int, ...] = (36, 60, 120),
    quantile_lookback: int = 120,
) -> DateCalibration:
    """Calibrate the trinomial tree at valuation-date index ``t`` (Section 5.1)."""
    values = prices.values
    quantile_window = _window_returns(values, t, quantile_lookback)
    g = state_quantiles(quantile_window, 0.05, 0.50, 0.95)
    c1, c2 = (g[0] + g[1]) / 2.0, (g[1] + g[2]) / 2.0

    kernels: dict[int, np.ndarray] = {}
    for L in windows:
        window_returns = _window_returns(values, t, L)
        p = jeffreys_frequencies(window_returns, (c1, c2))
        kernels[L] = exponential_tilt(p, g, R)

    stacked = np.vstack(list(kernels.values()))
    return DateCalibration(
        index=t,
        date=prices.index[t],
        S_t=float(values[t]),
        g=g,
        R=R,
        kernels=kernels,
        q_lower=stacked.min(axis=0),
        q_upper=stacked.max(axis=0),
    )


def calibrate_all(
    prices: pd.Series,
    R: float,
    windows: tuple[int, ...] = (36, 60, 120),
    quantile_lookback: int = 120,
    horizon_months: int = 2,
) -> list[DateCalibration]:
    """Calibrate every valid valuation date in ``prices`` (Section 5.1)."""
    indices = valuation_indices(len(prices), quantile_lookback, horizon_months)
    return [calibrate(prices, t, R, windows, quantile_lookback) for t in indices]
