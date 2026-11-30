"""Single-period finite-state market under model uncertainty (paper Section 2).

Implements the market primitives and the verification routines for:

* Theorem 2.1 (unrestricted no-arbitrage <=> strictly positive martingale
  measure);
* Theorem 2.2 (short-sale-constrained no-arbitrage <=> strictly positive
  supermartingale measure);
* Definitions 2.3/2.4 and Theorems 2.3/2.4 (weak/strong risk-neutral
  nonlinear expectation conditions, necessary/sufficient for no-arbitrage
  under short-sale prohibitions);
* Example 2.1 (p.14-16), which shows that the weak condition alone does not
  prevent arbitrage under short-sale prohibitions.

Custom implementation (paper Section 2); the LP feasibility/optimization
primitives come from src/lp_tools.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from src.lp_tools import (
    STRICT_POSITIVITY_EPS,
    strictly_positive_martingale_measure,
    strictly_positive_supermartingale_measure,
)


@dataclass
class Market:
    """A single-period finite-state securities market.

    gains : array of shape (N, M), the discounted one-period gains
        Delta S_m^*(omega) = S_m^*(1; omega) - S_m^*(0) for each state
        omega (row) and risky security m (column).
    """

    gains: np.ndarray
    name: str = ""

    @property
    def n_states(self) -> int:
        return self.gains.shape[0]

    @property
    def n_securities(self) -> int:
        return self.gains.shape[1]


def has_strictly_positive_martingale_measure(market: Market, eps: float = STRICT_POSITIVITY_EPS) -> tuple[bool, np.ndarray | None]:
    """Theorem 2.1 existence test: is there Q(omega) > 0 for all omega with
    E_Q[Delta S_m^*] = 0 for every security m?"""
    result = strictly_positive_martingale_measure(market.gains, eps=eps)
    return result.success, (result.x if result.success else None)


def has_strictly_positive_supermartingale_measure(market: Market, eps: float = STRICT_POSITIVITY_EPS) -> tuple[bool, np.ndarray | None]:
    """Theorem 2.2 existence test: is there Q(omega) > 0 for all omega with
    E_Q[Delta S_m^*] <= 0 for every security m?"""
    result = strictly_positive_supermartingale_measure(market.gains, eps=eps)
    return result.success, (result.x if result.success else None)


def _arbitrage_lp(gains: np.ndarray, h_bounds: tuple[float, float]) -> tuple[bool, np.ndarray | None]:
    """Direct primal feasibility/optimization check for an arbitrage
    opportunity at zero cost: does there exist h, with h_m in ``h_bounds``,
    such that G^*(omega) = h @ Delta S^*(omega) >= 0 for every state omega
    and > 0 for at least one state?

    Implemented by maximizing sum_omega G^*(omega) subject to G^*(omega) >= 0
    for every omega; since h = 0 is always feasible with objective 0, a
    strictly positive optimal value exhibits an h with nonnegative, not
    identically zero, terminal gain, i.e. an arbitrage opportunity.
    """
    N, M = gains.shape
    column_sums = gains.sum(axis=0)
    c = -column_sums  # minimize -(sum_omega G^*(omega)) == maximize it
    A_ub = -gains  # -G @ h <= 0  <=>  G @ h >= 0
    b_ub = np.zeros(N)
    bounds = [h_bounds] * M
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return False, None
    objective = -res.fun
    arbitrage = objective > 1e-9
    return arbitrage, (res.x if arbitrage else None)


def is_arbitrage_unrestricted(market: Market, h_bound: float = 1.0e3) -> tuple[bool, np.ndarray | None]:
    """Unrestricted arbitrage check (admissible set of Theorem 2.1): h in
    R^M, bounded only for numerical purposes."""
    return _arbitrage_lp(market.gains, (-h_bound, h_bound))


def is_arbitrage_constrained(market: Market, h_bound: float = 1.0e3) -> tuple[bool, np.ndarray | None]:
    """Short-sale-constrained arbitrage check (admissible set of Theorem
    2.2): h_m >= 0 for every security m."""
    return _arbitrage_lp(market.gains, (0.0, h_bound))


def weak_condition_infima(gains: np.ndarray, family: list[np.ndarray]) -> np.ndarray:
    """Definition 2.3 (weak risk-neutral nonlinear expectation): for each
    security m, inf_{Q in family} E_Q[Delta S_m^*].

    ``family`` is a list of probability vectors (one per measure in Q),
    each of shape (N,); ``gains`` has shape (N, M).
    """
    expectations = np.array([Q @ gains for Q in family])  # shape (|family|, M)
    return expectations.min(axis=0)


def strong_condition_suprema(gains: np.ndarray, family: list[np.ndarray]) -> np.ndarray:
    """Definition 2.4 (strong risk-neutral nonlinear expectation): for each
    security m, sup_{Q in family} E_Q[Delta S_m^*]."""
    expectations = np.array([Q @ gains for Q in family])
    return expectations.max(axis=0)


def construct_arbitrage_free_market(rng: np.random.Generator, n_states: int = 4, n_securities: int = 2) -> Market:
    """Builds a market with a prescribed strictly positive martingale
    measure Q* (Theorem 2.1, sufficiency direction): draw Q* > 0 on the
    simplex and raw gains, then recenter each security's gains to have zero
    Q*-weighted mean, which makes Q* itself a strictly positive martingale
    measure and hence guarantees no-arbitrage by Theorem 2.1."""
    q_star = rng.dirichlet(np.ones(n_states))
    raw = rng.normal(size=(n_states, n_securities))
    centered = raw - q_star @ raw  # broadcast: subtract the Q*-weighted mean of each column
    return Market(gains=centered, name="arbitrage-free (unrestricted)")


def construct_dominating_asset_market(n_states: int = 3) -> Market:
    """A single security with Delta S^*(omega) >= 0 in every state and > 0
    in at least one: buying it (h >= 0) is a riskless arbitrage both with
    and without short-sale constraints, so neither Theorem 2.1's martingale
    measure nor Theorem 2.2's supermartingale measure can exist."""
    gains = np.zeros((n_states, 1))
    gains[:, 0] = np.linspace(0.0, 1.0, n_states)  # all >= 0, strictly positive in the last state
    return Market(gains=gains, name="dominating asset (arbitrage both regimes)")


def construct_short_sale_only_arbitrage_market(n_states: int = 2) -> Market:
    """A single security with Delta S^*(omega) < 0 in every state
    (deterministic underperformance relative to the risk-free bond).
    Shorting it (h < 0) is a riskless arbitrage, so Theorem 2.1's
    unrestricted martingale measure cannot exist (E_Q[Delta S^*] = -1 != 0
    for every Q). Under short-sale prohibitions (h >= 0), holding it long
    can only lose money, so there is no arbitrage from this security and
    Theorem 2.2's supermartingale measure exists trivially (any Q works,
    since E_Q[Delta S^*] = -1 <= 0). This illustrates that NA(unrestricted)
    is strictly stronger than NA(constrained)."""
    gains = -np.ones((n_states, 1))
    return Market(gains=gains, name="short-sale-only arbitrage")


def example_2_1() -> dict:
    """Reproduces Example 2.1 (p.14-16): two states, two risky securities,
    Delta S_1^* = (1, -1), Delta S_2^* = (-1, 2), and the family
    Q = {Q_1, Q_2} with Q_1 = (1/4, 3/4), Q_2 = (3/4, 1/4).

    Returns a dict with the infima of E_Q[Delta S_m^*] over the family (the
    weak condition values), the arbitrage portfolio h_1 = h_2 = 1 and its
    gain vector G^*, and whether this portfolio is a short-sale-constrained
    arbitrage opportunity.
    """
    gains = np.array([[1.0, -1.0], [-1.0, 2.0]])  # rows: omega_1, omega_2; cols: S1, S2
    Q1 = np.array([0.25, 0.75])
    Q2 = np.array([0.75, 0.25])
    family = [Q1, Q2]

    weak_inf = weak_condition_infima(gains, family)  # expect (-0.5, -0.25)
    assert np.isclose(weak_inf[0], -0.5)
    assert np.isclose(weak_inf[1], -0.25)

    h = np.array([1.0, 1.0])
    G_star = gains @ h  # G^*(omega_1), G^*(omega_2)
    is_arbitrage = bool(np.all(G_star >= -1e-12) and np.any(G_star > 1e-12))

    market = Market(gains=gains, name="Example 2.1")
    weak_holds = bool(np.all(weak_inf <= 1e-12))

    return {
        "gains": gains,
        "family": family,
        "weak_condition_infima": weak_inf,
        "weak_condition_holds": weak_holds,
        "portfolio_h": h,
        "terminal_gain_G_star": G_star,
        "is_short_sale_constrained_arbitrage": is_arbitrage,
        "market": market,
    }
