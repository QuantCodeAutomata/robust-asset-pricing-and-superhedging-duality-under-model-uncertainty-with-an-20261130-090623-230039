"""exp_2: Multi-period superhedging duality verification via backward linear
programming on a finite event tree (paper Section 4, Theorems 4.2 and 4.3).

Builds a synthetic T-period, branching-M trinomial-style event tree, prices a
contingent claim with the backward LP algorithm (Section 4.3), and verifies
that the primal (superhedging) and dual (complete martingale/supermartingale
family) optimal values agree to numerical precision, for both the
unrestricted and the short-sale-constrained market.

Run as ``python -m exp.exp2``. Writes results/exp2_event_tree.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.config import (
    EXP2_BRANCHING,
    EXP2_INTEREST_RATE,
    EXP2_N_PERIODS,
    EXP2_N_SECURITIES,
    EXP2_PRIMAL_DUAL_TOLERANCE,
    EXP2_RETURN_SPREAD,
    EXP2_SEED,
)
from src.event_tree import (
    EventTree,
    backward_superhedging_dual,
    backward_superhedging_primal,
    build_random_event_tree,
    global_dual_lp,
)

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "exp2_event_tree.json"


def _basket_put_payoff(tree: EventTree, strike: float, weights: np.ndarray) -> dict[int, float]:
    """Contingent claim F(omega) = max(K - w . S(T, omega), 0), a basket put
    on the M risky securities, discounted by S_0(T)."""
    payoff: dict[int, float] = {}
    S0_T = tree.bond_prices[tree.n_periods]
    for leaf in tree.terminal_nodes():
        basket = float(weights @ tree.prices[leaf])
        payoff[leaf] = max(strike - basket, 0.0) / S0_T
    return payoff


def _max_abs_diff(a: dict[int, float], b: dict[int, float]) -> float:
    return max(abs(a[k] - b[k]) for k in a)


def run() -> dict:
    rng = np.random.default_rng(EXP2_SEED)
    tree = build_random_event_tree(
        rng,
        n_periods=EXP2_N_PERIODS,
        branching=EXP2_BRANCHING,
        n_securities=EXP2_N_SECURITIES,
        interest_rate=EXP2_INTEREST_RATE,
        spread=EXP2_RETURN_SPREAD,
    )
    weights = np.full(EXP2_N_SECURITIES, 1.0 / EXP2_N_SECURITIES)
    strike = float(weights @ tree.prices[tree.root])  # at-the-money basket strike
    payoff = _basket_put_payoff(tree, strike, weights)

    report: dict = {
        "n_periods": EXP2_N_PERIODS,
        "branching": EXP2_BRANCHING,
        "n_securities": EXP2_N_SECURITIES,
        "interest_rate": EXP2_INTEREST_RATE,
        "n_nodes": len(tree.node_time),
        "n_terminal_states": len(tree.terminal_nodes()),
        "strike": strike,
    }

    for regime, short_sale_constrained in (("unrestricted", False), ("short_sale_constrained", True)):
        Y_primal, strategy = backward_superhedging_primal(tree, payoff, short_sale_constrained)
        Y_dual_local, kernels = backward_superhedging_dual(tree, payoff, short_sale_constrained)
        dual_global = global_dual_lp(tree, payoff, short_sale_constrained)
        if not dual_global.success:
            raise RuntimeError(f"global dual LP failed ({regime}): {dual_global.message}")

        local_gap = _max_abs_diff(Y_primal, Y_dual_local)
        root_value_primal = Y_primal[tree.root]
        root_value_global_dual = dual_global.value
        global_gap = abs(root_value_primal - root_value_global_dual)

        report[regime] = {
            "superhedging_price_primal": root_value_primal,
            "complete_dual_value": root_value_global_dual,
            "max_node_wise_primal_vs_local_dual_gap": local_gap,
            "root_primal_vs_complete_dual_gap": global_gap,
        }
        assert local_gap < EXP2_PRIMAL_DUAL_TOLERANCE, f"{regime}: node-wise primal/dual mismatch {local_gap}"
        assert global_gap < EXP2_PRIMAL_DUAL_TOLERANCE, f"{regime}: primal/complete-dual mismatch {global_gap}"

    assert report["short_sale_constrained"]["superhedging_price_primal"] >= report["unrestricted"]["superhedging_price_primal"] - 1e-8, (
        "Theorem 4.3's constrained superhedging price must be at least the unrestricted price of Theorem 4.2 "
        "(short-sale prohibitions can only restrict the admissible hedging strategies)"
    )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(report, f, indent=2, default=str)
    return report


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
    print(f"Saved -> {RESULTS_PATH}")
