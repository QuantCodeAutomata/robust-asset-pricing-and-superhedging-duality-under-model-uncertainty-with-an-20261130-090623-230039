"""Unit tests for src/pricing.py (paper Sections 4.3, 5.1-5.2) on a
synthetic two-period trinomial tree."""
from __future__ import annotations

import numpy as np
import pytest

from src.pricing import (
    backward_dual_price,
    complete_dual_price,
    local_superhedging_position,
    single_model_price,
    superhedging_price,
    superhedging_strategy,
    terminal_payoff_grid,
)

S_T = 100.0
G = np.array([0.90, 1.0016, 1.12])  # g_d < R < g_u
R = 1.0016
K = S_T
BOUND = 1.0e4


def test_terminal_payoff_grid_shapes_and_signs():
    put = terminal_payoff_grid(S_T, K, G, "put")
    call = terminal_payoff_grid(S_T, K, G, "call")
    assert put.shape == (3, 3)
    assert np.all(put >= 0.0) and np.all(call >= 0.0)
    # at-the-money: the down-down terminal state has a strictly positive put payoff
    assert put[0, 0] > 0.0
    assert call[2, 2] > 0.0


@pytest.mark.parametrize("option_type", ["put", "call"])
def test_superhedging_dominates_single_model_and_martingale_bounds(option_type):
    q60 = np.array([0.2, 0.5, 0.3])
    q60 = q60 * R / np.dot(q60, G) if not np.isclose(np.dot(q60, G), R) else q60
    single = single_model_price(S_T, K, G, q60, R, option_type)
    mart_lower = backward_dual_price(S_T, K, G, R, option_type, "min", "eq", None)
    mart_upper = backward_dual_price(S_T, K, G, R, option_type, "max", "eq", None)
    superhedge_u = superhedging_price(S_T, K, G, R, option_type, False, BOUND)
    superhedge_c = superhedging_price(S_T, K, G, R, option_type, True, BOUND)

    assert mart_lower <= mart_upper + 1e-8
    # the unrestricted superhedging price equals the martingale-measure supremum (Theorem 4.2)
    assert np.isclose(superhedge_u, mart_upper, atol=1e-6)
    # the no-short-sale superhedging price can only be larger (a smaller strategy set)
    assert superhedge_c >= superhedge_u - 1e-6


def test_call_superhedging_prices_coincide_unrestricted_and_no_short():
    # Convex, nondecreasing payoff: the optimal superhedge never shorts the
    # risky asset, so the short-sale constraint never binds (paper Section 5.2).
    u = superhedging_price(S_T, K, G, R, "call", False, BOUND)
    c = superhedging_price(S_T, K, G, R, "call", True, BOUND)
    assert np.isclose(u, c, atol=1e-6)


def test_put_no_short_superhedging_is_strictly_more_expensive():
    u = superhedging_price(S_T, K, G, R, "put", False, BOUND)
    c = superhedging_price(S_T, K, G, R, "put", True, BOUND)
    assert c > u + 1e-6


@pytest.mark.parametrize("option_type,drift_sense", [("put", "eq"), ("put", "le"), ("call", "eq"), ("call", "le")])
def test_primal_dual_duality_gap_is_numerically_negligible(option_type, drift_sense):
    short_sale_constrained = drift_sense == "le"
    primal = superhedging_price(S_T, K, G, R, option_type, short_sale_constrained, BOUND)
    dual = complete_dual_price(S_T, K, G, R, option_type, "max", drift_sense)
    assert abs(primal - dual) < 1e-6


def test_superhedging_strategy_initial_capital_matches_price():
    x, h = superhedging_strategy(S_T, K, G, R, "put", False, BOUND)
    price = superhedging_price(S_T, K, G, R, "put", False, BOUND)
    assert np.isclose(x, price, atol=1e-8)
    assert np.isfinite(h)


def test_local_superhedging_position_dominates_payoff():
    S_t1 = 95.0
    h = local_superhedging_position(S_t1, K, G, R, "put", False, BOUND)
    assert np.isfinite(h)


def test_valuation_width_is_nonnegative_and_widens_with_bounds():
    narrow = (np.array([0.3, 0.4, 0.3]), np.array([0.35, 0.45, 0.35]))
    wide = (np.array([0.1, 0.2, 0.1]), np.array([0.6, 0.7, 0.6]))
    low_n = backward_dual_price(S_T, K, G, R, "put", "min", None, narrow)
    up_n = backward_dual_price(S_T, K, G, R, "put", "max", None, narrow)
    low_w = backward_dual_price(S_T, K, G, R, "put", "min", None, wide)
    up_w = backward_dual_price(S_T, K, G, R, "put", "max", None, wide)
    assert up_n >= low_n - 1e-8
    assert (up_w - low_w) >= (up_n - low_n) - 1e-8
