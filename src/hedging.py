"""Out-of-sample adaptive hedge evaluation along realized S&P 500 paths
(paper Section 5.3).

At each valuation date t the superhedging strategy (initial capital, stock
position) of ``src/pricing.superhedging_strategy`` is carried forward one
month to the observed ``S_{t+1}``; the stock position is updated by solving
a local one-period superhedging LP there (retaining the calibrated return
states g_{d,t}, g_{m,t}, g_{u,t}, Section 5.3), the bond position is
adjusted for self-financing, and the resulting terminal wealth at the
observed ``S_{t+2}`` is compared with the option payoff.

Custom implementation (paper Section 5.3); reuses the LP primitives of
``src/lp_tools.py`` and ``src/pricing.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.calibration import DateCalibration
from src.pricing import local_superhedging_position, superhedging_strategy


@dataclass
class HedgeOutcome:
    date: object
    S_t: float
    initial_cost_pct: float
    deficit_pct: float
    surplus_pct: float
    in_range: bool


def evaluate_hedge(
    cal: DateCalibration,
    S_t1: float,
    S_t2: float,
    option_type: str,
    short_sale_constrained: bool,
    R: float,
    position_bound: float,
) -> HedgeOutcome:
    """One rolling out-of-sample hedge evaluation window (Section 5.3)."""
    S_t, K, g = cal.S_t, cal.S_t, cal.g

    x_t, h_t = superhedging_strategy(S_t, K, g, R, option_type, short_sale_constrained, position_bound)
    h0_t = x_t - h_t * S_t  # self-financing bond position at t (S_0(t) = 1)

    h_t1 = local_superhedging_position(S_t1, K, g, R, option_type, short_sale_constrained, position_bound)

    r = R - 1.0
    V_t1 = h0_t * (1.0 + r) + h_t * S_t1          # portfolio value just before rebalancing at t+1
    h0_t1 = V_t1 - h_t1 * S_t1                     # self-financing bond position after rebalancing

    V_t2 = h0_t1 * (1.0 + r) + h_t1 * S_t2         # terminal portfolio value at t+2

    payoff = max(K - S_t2, 0.0) if option_type == "put" else max(S_t2 - K, 0.0)
    deficit = max(payoff - V_t2, 0.0)
    surplus = max(V_t2 - payoff, 0.0)

    G_t1, G_t2 = S_t1 / S_t, S_t2 / S_t1
    in_range = bool(g[0] <= G_t1 <= g[2] and g[0] <= G_t2 <= g[2])

    to_pct = 100.0 / S_t
    return HedgeOutcome(
        date=cal.date,
        S_t=S_t,
        initial_cost_pct=x_t * to_pct,
        deficit_pct=deficit * to_pct,
        surplus_pct=surplus * to_pct,
        in_range=in_range,
    )
