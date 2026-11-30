"""Unit tests for src/event_tree.py (paper Section 4, Theorems 4.2/4.3)."""
from __future__ import annotations

import numpy as np
import pytest

from src.event_tree import (
    backward_superhedging_dual,
    backward_superhedging_primal,
    build_random_event_tree,
    global_dual_lp,
)


@pytest.fixture
def small_tree():
    rng = np.random.default_rng(1)
    return build_random_event_tree(rng, n_periods=2, branching=3, n_securities=1, interest_rate=0.02, spread=0.1)


def test_tree_shape(small_tree):
    assert len(small_tree.terminal_nodes()) == 3**2
    assert len(small_tree.node_time) == 1 + 3 + 9
    assert small_tree.node_time[small_tree.root] == 0


def test_bond_prices_compound_at_r(small_tree):
    assert np.allclose(small_tree.bond_prices, [(1.02) ** t for t in range(3)])


def test_discounted_price_matches_definition(small_tree):
    for n in small_tree.node_time:
        expected = small_tree.prices[n] / small_tree.bond_prices[small_tree.node_time[n]]
        assert np.allclose(small_tree.discounted_price(n), expected)


def test_equal_weight_kernel_is_one_step_martingale(small_tree):
    """By construction (src.event_tree.build_random_event_tree docstring),
    the equal-weighted kernel has zero expected one-step discounted gain at
    every nonterminal node."""
    for n, kids in small_tree.children.items():
        if not kids:
            continue
        gains = np.array([small_tree.discounted_price(c) - small_tree.discounted_price(n) for c in kids])
        assert np.allclose(gains.mean(axis=0), 0.0, atol=1e-9)


def test_primal_dual_duality_unrestricted_and_constrained(small_tree):
    payoff = {leaf: max(100.0 - float(small_tree.prices[leaf][0]), 0.0) / small_tree.bond_prices[2]
              for leaf in small_tree.terminal_nodes()}
    for short_sale_constrained in (False, True):
        Y_primal, _ = backward_superhedging_primal(small_tree, payoff, short_sale_constrained)
        Y_dual, _ = backward_superhedging_dual(small_tree, payoff, short_sale_constrained)
        for n in Y_primal:
            assert abs(Y_primal[n] - Y_dual[n]) < 1e-8
        dual_global = global_dual_lp(small_tree, payoff, short_sale_constrained)
        assert dual_global.success
        assert abs(Y_primal[small_tree.root] - dual_global.value) < 1e-8


def test_constrained_price_dominates_unrestricted(small_tree):
    payoff = {leaf: max(float(small_tree.prices[leaf][0]) - 100.0, 0.0) / small_tree.bond_prices[2]
              for leaf in small_tree.terminal_nodes()}
    Y_u, _ = backward_superhedging_primal(small_tree, payoff, False)
    Y_c, _ = backward_superhedging_primal(small_tree, payoff, True)
    assert Y_c[small_tree.root] >= Y_u[small_tree.root] - 1e-9


def test_zero_payoff_gives_zero_price(small_tree):
    payoff = {leaf: 0.0 for leaf in small_tree.terminal_nodes()}
    Y_u, _ = backward_superhedging_primal(small_tree, payoff, False)
    Y_c, _ = backward_superhedging_primal(small_tree, payoff, True)
    assert abs(Y_u[small_tree.root]) < 1e-8
    assert abs(Y_c[small_tree.root]) < 1e-8


def test_single_period_tree_reduces_to_node_lp():
    rng = np.random.default_rng(7)
    tree = build_random_event_tree(rng, n_periods=1, branching=2, n_securities=1, interest_rate=0.0, spread=0.2)
    payoff = {leaf: max(100.0 - float(tree.prices[leaf][0]), 0.0) for leaf in tree.terminal_nodes()}
    Y, strategy = backward_superhedging_primal(tree, payoff, False)
    assert set(strategy.keys()) == {tree.root}
    assert Y[tree.root] >= 0.0
