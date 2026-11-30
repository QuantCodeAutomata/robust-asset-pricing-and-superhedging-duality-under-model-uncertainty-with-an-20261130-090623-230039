"""Unit tests for src/single_period.py (exp_1, paper Section 2)."""
from __future__ import annotations

import numpy as np

from src.single_period import (
    construct_arbitrage_free_market,
    construct_dominating_asset_market,
    construct_short_sale_only_arbitrage_market,
    example_2_1,
    has_strictly_positive_martingale_measure,
    has_strictly_positive_supermartingale_measure,
    is_arbitrage_constrained,
    is_arbitrage_unrestricted,
    strong_condition_suprema,
    weak_condition_infima,
)


def test_arbitrage_free_market_has_martingale_measure_and_no_arbitrage():
    rng = np.random.default_rng(0)
    market = construct_arbitrage_free_market(rng, n_states=5, n_securities=3)
    has_mart, q = has_strictly_positive_martingale_measure(market)
    arb, _ = is_arbitrage_unrestricted(market)
    assert has_mart and q is not None and np.all(q > 0)
    assert not arb


def test_dominating_asset_market_has_arbitrage_in_both_regimes():
    market = construct_dominating_asset_market(n_states=4)
    has_mart, _ = has_strictly_positive_martingale_measure(market)
    has_smart, _ = has_strictly_positive_supermartingale_measure(market)
    arb_u, h_u = is_arbitrage_unrestricted(market)
    arb_c, h_c = is_arbitrage_constrained(market)
    assert not has_mart and not has_smart
    assert arb_u and arb_c
    assert h_u is not None and h_c is not None


def test_short_sale_only_arbitrage_market_differs_by_regime():
    # Theorem 2.1 unrestricted no-arbitrage is strictly stronger than
    # Theorem 2.2 short-sale-constrained no-arbitrage.
    market = construct_short_sale_only_arbitrage_market(n_states=2)
    has_mart, _ = has_strictly_positive_martingale_measure(market)
    has_smart, q_smart = has_strictly_positive_supermartingale_measure(market)
    arb_u, _ = is_arbitrage_unrestricted(market)
    arb_c, _ = is_arbitrage_constrained(market)
    assert not has_mart and arb_u
    assert has_smart and not arb_c
    assert q_smart @ market.gains[:, 0] <= 1e-8


def test_weak_and_strong_condition_orderings():
    gains = np.array([[-1.0], [-1.0]])
    family = [np.array([0.2, 0.8]), np.array([0.8, 0.2])]
    weak = weak_condition_infima(gains, family)
    strong = strong_condition_suprema(gains, family)
    # inf_Q E_Q <= sup_Q E_Q always.
    assert np.all(weak <= strong + 1e-12)


def test_example_2_1_weak_condition_holds_but_arbitrage_exists():
    ex = example_2_1()
    assert ex["weak_condition_holds"]
    assert ex["is_short_sale_constrained_arbitrage"]
    assert np.allclose(ex["weak_condition_infima"], [-0.5, -0.25], atol=1e-9)
    assert np.allclose(ex["terminal_gain_G_star"], [0.0, 1.0], atol=1e-9)
