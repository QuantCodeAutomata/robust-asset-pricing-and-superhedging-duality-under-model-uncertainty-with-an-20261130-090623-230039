"""Unit tests for src/lp_tools.py on small synthetic fixtures."""
from __future__ import annotations

import numpy as np

from src.lp_tools import (
    DualConstraint,
    solve_dual_lp,
    solve_primal_lp,
    strictly_positive_martingale_measure,
    strictly_positive_supermartingale_measure,
)


def test_strictly_positive_martingale_measure_exists_for_balanced_market():
    # Two states, one security with gains (-1, 1): Q=(0.5, 0.5) is a
    # strictly positive martingale measure.
    gains = np.array([[-1.0], [1.0]])
    result = strictly_positive_martingale_measure(gains)
    assert result.success
    assert np.all(result.x > 0)
    assert np.isclose(result.x @ gains[:, 0], 0.0, atol=1e-8)


def test_strictly_positive_martingale_measure_absent_for_dominating_asset():
    # A security with gains (0, 1, 2): no strictly positive Q can give it
    # zero expectation since all values are nonnegative and not all zero.
    gains = np.array([[0.0], [1.0], [2.0]])
    result = strictly_positive_martingale_measure(gains)
    assert not result.success


def test_strictly_positive_supermartingale_measure_more_permissive_than_martingale():
    # Gains strictly negative in every state: E_Q[gain] <= 0 holds for
    # every Q, but E_Q[gain] = 0 is impossible.
    gains = np.array([[-1.0], [-1.0]])
    mart = strictly_positive_martingale_measure(gains)
    smart = strictly_positive_supermartingale_measure(gains)
    assert not mart.success
    assert smart.success
    assert np.all(smart.x > 0)
    assert smart.x @ gains[:, 0] <= 1e-8


def test_solve_primal_lp_matches_known_superhedging_price():
    # One security, two successor states with gains (-0.5, 1.0) and
    # continuation values (0, 3): superhedge with h chosen so that the two
    # constraints bind exactly (since both states are active at the
    # optimum for a scalar h), nu + h*(-0.5) >= 0 and nu + h*1.0 >= 3.
    # Solving the two equalities: nu = 1, h = 2.
    continuation_values = [0.0, 3.0]
    gains = np.array([[-0.5], [1.0]])
    result = solve_primal_lp(continuation_values, gains, short_sale_constrained=False)
    assert result.success
    assert np.isclose(result.value, 1.0, atol=1e-6)
    assert np.isclose(result.x[1], 2.0, atol=1e-6)


def test_solve_primal_lp_short_sale_constraint_raises_price_when_binding():
    # Flip the sign of the previous fixture so the unconstrained optimal
    # hedge is negative (short); the short-sale-constrained price must then
    # be at least as large as the unconstrained price.
    continuation_values = [3.0, 0.0]
    gains = np.array([[-0.5], [1.0]])
    unrestricted = solve_primal_lp(continuation_values, gains, short_sale_constrained=False)
    constrained = solve_primal_lp(continuation_values, gains, short_sale_constrained=True)
    assert unrestricted.success and constrained.success
    assert constrained.value >= unrestricted.value - 1e-8


def test_solve_dual_lp_martingale_objective_matches_primal_duality():
    # Duality check on the same one-security, two-state node as above:
    # the dual maximization of E_Q[Y] over martingale measures must equal
    # the primal superhedging price.
    continuation_values = [0.0, 3.0]
    gains = np.array([[-0.5], [1.0]])
    primal = solve_primal_lp(continuation_values, gains, short_sale_constrained=False)
    constraint = DualConstraint(coefficients=gains[:, 0], rhs=0.0, sense="eq")
    dual = solve_dual_lp(continuation_values, [constraint], objective="max")
    assert dual.success
    assert np.isclose(dual.value, primal.value, atol=1e-6)


def test_solve_dual_lp_probability_bounds_are_respected():
    continuation_values = [0.0, 1.0, 2.0]
    bounds_lo = [0.1, 0.1, 0.1]
    bounds_hi = [0.6, 0.6, 0.6]
    result = solve_dual_lp(
        continuation_values,
        constraints=[],
        objective="max",
        lower_bounds=bounds_lo,
        upper_bounds=bounds_hi,
    )
    assert result.success
    assert np.all(result.x >= np.array(bounds_lo) - 1e-9)
    assert np.all(result.x <= np.array(bounds_hi) + 1e-9)
    assert np.isclose(result.x.sum(), 1.0, atol=1e-8)
