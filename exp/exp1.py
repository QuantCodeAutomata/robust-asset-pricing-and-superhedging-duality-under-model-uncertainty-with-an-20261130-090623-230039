"""exp_1: Single-period no-arbitrage characterization under model
uncertainty, with and without short-sale constraints (paper Section 2).

Verifies:
* Theorem 2.1 (unrestricted no-arbitrage <=> strictly positive martingale
  measure) on constructed arbitrage-free and arbitrage markets;
* Theorem 2.2 (short-sale-constrained no-arbitrage <=> strictly positive
  supermartingale measure), including a market that is arbitrage-free only
  under short-sale prohibitions;
* Theorems 2.3/2.4 (weak necessary / strong sufficient risk-neutral
  nonlinear expectation conditions);
* Example 2.1 (p.14-16), the weak condition does not prevent arbitrage under
  short-sale prohibitions.

Run as ``python -m exp.exp1``. Writes results/exp1_single_period.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.config import EXP1_INTEREST_RATE, EXP1_STRICT_POSITIVITY_EPS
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

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "exp1_single_period.json"


def run() -> dict:
    rng = np.random.default_rng(20260101)
    report: dict = {"interest_rate": EXP1_INTEREST_RATE, "strict_positivity_eps": EXP1_STRICT_POSITIVITY_EPS}

    # --- Theorem 2.1: arbitrage-free market (unrestricted) -----------------
    free_market = construct_arbitrage_free_market(rng, n_states=4, n_securities=2)
    has_mart, q_mart = has_strictly_positive_martingale_measure(free_market)
    arb_unrestricted, _ = is_arbitrage_unrestricted(free_market)
    report["theorem_2_1_arbitrage_free_market"] = {
        "gains": free_market.gains.tolist(),
        "strictly_positive_martingale_measure_exists": has_mart,
        "martingale_measure_Q": q_mart.tolist() if q_mart is not None else None,
        "martingale_check_E_Q_gains": (q_mart @ free_market.gains).tolist() if q_mart is not None else None,
        "direct_arbitrage_check_unrestricted": arb_unrestricted,
    }
    assert has_mart and not arb_unrestricted, "arbitrage-free construction must be arbitrage-free (Theorem 2.1)"
    assert q_mart is not None and np.all(q_mart > 0)
    assert np.allclose(q_mart @ free_market.gains, 0.0, atol=1e-6)

    # --- Theorem 2.1: dominating-asset market (arbitrage both regimes) -----
    dominating_market = construct_dominating_asset_market(n_states=3)
    has_mart_dom, _ = has_strictly_positive_martingale_measure(dominating_market)
    has_smart_dom, _ = has_strictly_positive_supermartingale_measure(dominating_market)
    arb_u_dom, h_u_dom = is_arbitrage_unrestricted(dominating_market)
    arb_c_dom, h_c_dom = is_arbitrage_constrained(dominating_market)
    report["theorem_2_1_2_2_dominating_asset_market"] = {
        "gains": dominating_market.gains.tolist(),
        "strictly_positive_martingale_measure_exists": has_mart_dom,
        "strictly_positive_supermartingale_measure_exists": has_smart_dom,
        "direct_arbitrage_check_unrestricted": arb_u_dom,
        "direct_arbitrage_check_constrained": arb_c_dom,
    }
    assert not has_mart_dom and not has_smart_dom
    assert arb_u_dom and arb_c_dom

    # --- Theorem 2.1 vs 2.2: short-sale-only arbitrage market ---------------
    short_only_market = construct_short_sale_only_arbitrage_market(n_states=2)
    has_mart_so, _ = has_strictly_positive_martingale_measure(short_only_market)
    has_smart_so, q_smart_so = has_strictly_positive_supermartingale_measure(short_only_market)
    arb_u_so, h_u_so = is_arbitrage_unrestricted(short_only_market)
    arb_c_so, h_c_so = is_arbitrage_constrained(short_only_market)
    report["theorem_2_1_vs_2_2_short_sale_only_arbitrage_market"] = {
        "gains": short_only_market.gains.tolist(),
        "strictly_positive_martingale_measure_exists": has_mart_so,
        "strictly_positive_supermartingale_measure_exists": has_smart_so,
        "supermartingale_measure_Q": q_smart_so.tolist() if q_smart_so is not None else None,
        "direct_arbitrage_check_unrestricted": arb_u_so,
        "direct_arbitrage_check_constrained": arb_c_so,
    }
    assert not has_mart_so and arb_u_so, "shorting the dominated asset must be an unrestricted arbitrage"
    assert has_smart_so and not arb_c_so, "the same market must be arbitrage-free under short-sale prohibitions"

    # --- Theorems 2.3/2.4: weak (necessary) and strong (sufficient) --------
    # Weak condition on the short-sale-only-arbitrage market's natural
    # family {all strictly positive measures}; here represented by a finite
    # family spanning the simplex, satisfying the weak condition since
    # Delta S^* < 0 pointwise.
    family_weak = [np.array([0.9, 0.1]), np.array([0.1, 0.9]), np.array([0.5, 0.5])]
    weak_values = weak_condition_infima(short_only_market.gains, family_weak)
    report["theorem_2_3_weak_condition"] = {
        "market": "short-sale-only arbitrage",
        "family": [q.tolist() for q in family_weak],
        "weak_condition_infima": weak_values.tolist(),
        "weak_condition_holds": bool(np.all(weak_values <= 1e-12)),
        "no_arbitrage_constrained_holds": not arb_c_so,
    }
    assert np.all(weak_values <= 1e-12), "Theorem 2.3: NA(constrained) must imply the weak condition is satisfiable"

    # Strong condition: the family of all measures on the short-sale-only
    # market trivially satisfies sup_Q E_Q[Delta S^*] = -1 <= 0 (strong
    # condition), which by Theorem 2.4 is sufficient for NA(constrained).
    strong_values = strong_condition_suprema(short_only_market.gains, family_weak)
    report["theorem_2_4_strong_condition"] = {
        "market": "short-sale-only arbitrage",
        "family": [q.tolist() for q in family_weak],
        "strong_condition_suprema": strong_values.tolist(),
        "strong_condition_holds": bool(np.all(strong_values <= 1e-12)),
        "no_arbitrage_constrained_holds": not arb_c_so,
    }
    assert np.all(strong_values <= 1e-12) and not arb_c_so, "Theorem 2.4: the strong condition must imply NA(constrained)"

    # --- Example 2.1: weak condition does not prevent arbitrage ------------
    ex = example_2_1()
    report["example_2_1"] = {
        "gains": ex["gains"].tolist(),
        "family_Q1_Q2": [q.tolist() for q in ex["family"]],
        "weak_condition_infima": ex["weak_condition_infima"].tolist(),
        "weak_condition_holds": ex["weak_condition_holds"],
        "portfolio_h": ex["portfolio_h"].tolist(),
        "terminal_gain_G_star": ex["terminal_gain_G_star"].tolist(),
        "is_short_sale_constrained_arbitrage": ex["is_short_sale_constrained_arbitrage"],
    }
    assert ex["weak_condition_holds"], "Example 2.1: the weak condition must hold"
    assert ex["is_short_sale_constrained_arbitrage"], "Example 2.1: h1=h2=1 must be an arbitrage under short-sale prohibitions"
    assert np.allclose(ex["weak_condition_infima"], [-0.5, -0.25], atol=1e-9)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps({k: v for k, v in result.items() if k != "interest_rate"}, indent=2)[:2000])
    print(f"Saved -> {RESULTS_PATH}")
