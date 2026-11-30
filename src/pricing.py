"""Two-period trinomial-tree pricing via backward linear programming
(paper Section 4.3, applied to the Section 5.1-5.2 calibrated tree).

Every valuation date gives a two-period, 3-branch-per-period tree with
terminal grid S_{t+2}^{ij} = S_t * g_i * g_j, i, j in {d, m, u}. All pricing
quantities of Sections 5.1-5.2 reduce to the same backward recursion over
this grid, with the node-wise LP of ``src/lp_tools.py`` reused at each step:

* the single-model benchmark (fixed kernel, no optimization);
* the data-supported martingale lower/upper values over N_t(A);
* the data-supported supermartingale upper value over S_t(A);
* the valuation width over the un-tilted family A_t(delta) (Section 5.4);
* the unrestricted (Theorem 4.2) and no-short (Theorem 4.3) superhedging
  prices;
* a "complete dual" cross-check of the superhedging duality, by solving the
  equivalent 9-terminal-state global LP directly (paper Section 4, the
  two-period instance of the duality verified generally in exp_2).

Custom implementation (paper Sections 4.3, 5.1-5.2); the LP solves are
``scipy.optimize.linprog`` calls wrapped by ``src/lp_tools.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.calibration import DateCalibration
from src.lp_tools import DualConstraint, LPResult, solve_dual_lp, solve_primal_lp


def terminal_payoff_grid(S_t: float, K: float, g: np.ndarray, option_type: str) -> np.ndarray:
    """Undiscounted terminal payoff F(S_{t+2}^{ij}) on the 3x3 grid."""
    S2 = S_t * np.outer(g, g)
    if option_type == "put":
        return np.maximum(K - S2, 0.0)
    if option_type == "call":
        return np.maximum(S2 - K, 0.0)
    raise ValueError(f"unknown option_type {option_type!r}")


def single_model_price(S_t: float, K: float, g: np.ndarray, q: np.ndarray, R: float, option_type: str) -> float:
    """Benchmark price under one fixed kernel ``q`` applied at both steps
    (Section 5.1: "the 60-month kernel is used as the single-model
    benchmark")."""
    F = terminal_payoff_grid(S_t, K, g, option_type) / R**2
    Y1 = F @ q  # expectation over the second-period branch j, for each first-period state i
    return float(q @ Y1)


def superhedging_price(
    S_t: float, K: float, g: np.ndarray, R: float, option_type: str,
    short_sale_constrained: bool, position_bound: float,
) -> float:
    """Backward primal LP of Theorem 4.2 (unrestricted) / 4.3 (no-short)."""
    F = terminal_payoff_grid(S_t, K, g, option_type)
    Y2 = F / R**2
    S1 = S_t * g
    Y1 = np.empty(3)
    for i in range(3):
        gains = (S1[i] * g) / R**2 - S1[i] / R
        res = solve_primal_lp(Y2[i, :], gains, short_sale_constrained, position_bound)
        if not res.success:
            raise RuntimeError(f"primal LP failed at node {i}: {res.message}")
        Y1[i] = res.value
    gains0 = S1 / R - S_t
    res0 = solve_primal_lp(Y1, gains0, short_sale_constrained, position_bound)
    if not res0.success:
        raise RuntimeError(f"primal LP failed at root: {res0.message}")
    return res0.value


def superhedging_strategy(
    S_t: float, K: float, g: np.ndarray, R: float, option_type: str,
    short_sale_constrained: bool, position_bound: float,
) -> tuple[float, float]:
    """Root-node initial capital and stock position of the superhedging
    strategy (Theorem 4.2/4.3), used as the starting point of the
    out-of-sample adaptive hedge of Section 5.3. Returns ``(x_t, h_t)``."""
    F = terminal_payoff_grid(S_t, K, g, option_type)
    Y2 = F / R**2
    S1 = S_t * g
    Y1 = np.empty(3)
    for i in range(3):
        gains = (S1[i] * g) / R**2 - S1[i] / R
        res = solve_primal_lp(Y2[i, :], gains, short_sale_constrained, position_bound)
        if not res.success:
            raise RuntimeError(f"primal LP failed at node {i}: {res.message}")
        Y1[i] = res.value
    gains0 = S1 / R - S_t
    res0 = solve_primal_lp(Y1, gains0, short_sale_constrained, position_bound)
    if not res0.success:
        raise RuntimeError(f"primal LP failed at root: {res0.message}")
    return float(res0.x[0]), float(res0.x[1])


def local_superhedging_position(
    S_t1: float, K: float, g: np.ndarray, R: float, option_type: str,
    short_sale_constrained: bool, position_bound: float,
) -> float:
    """One-period superhedging stock position from an observed price
    ``S_t1`` to the terminal successors ``S_t1 * g_j``, retaining the
    return states ``g`` calibrated at the original valuation date (Section
    5.3's adaptive extension: "the remaining one-period tree rescaled by the
    observed S_{t+1}", with g_{d,t}, g_{m,t}, g_{u,t} retained unchanged)."""
    F = np.maximum(K - S_t1 * g, 0.0) if option_type == "put" else np.maximum(S_t1 * g - K, 0.0)
    Y = F / R
    gains = (S_t1 * g) / R - S_t1
    res = solve_primal_lp(Y, gains, short_sale_constrained, position_bound)
    if not res.success:
        raise RuntimeError(f"local superhedging LP failed: {res.message}")
    return float(res.x[1])


def backward_dual_price(
    S_t: float, K: float, g: np.ndarray, R: float, option_type: str, objective: str,
    drift_sense: str | None, bounds: tuple[np.ndarray, np.ndarray] | None,
) -> float:
    """Backward dual LP: maximize/minimize E_Q[F^*] at each node.

    ``drift_sense`` is ``"eq"`` for the martingale condition q^T g = R
    (N_t(A)), ``"le"`` for the supermartingale condition q^T g <= R
    (S_t(A)), or ``None`` for no drift condition at all (the Section 5.4
    valuation width over the plain family A_t(delta)). ``bounds`` are the
    componentwise probability bounds (lower, upper); ``None`` uses the
    unconstrained probability simplex.
    """
    F = terminal_payoff_grid(S_t, K, g, option_type)
    Y2 = F / R**2
    constraints = [] if drift_sense is None else [DualConstraint(g, R, drift_sense)]
    lo, hi = (None, None) if bounds is None else bounds
    Y1 = np.empty(3)
    for i in range(3):
        res = solve_dual_lp(Y2[i, :], constraints, objective, lower_bounds=lo, upper_bounds=hi)
        if not res.success:
            raise RuntimeError(f"dual LP failed at node {i}: {res.message}")
        Y1[i] = res.value
    res0 = solve_dual_lp(Y1, constraints, objective, lower_bounds=lo, upper_bounds=hi)
    if not res0.success:
        raise RuntimeError(f"dual LP failed at root: {res0.message}")
    return res0.value


def complete_dual_price(
    S_t: float, K: float, g: np.ndarray, R: float, option_type: str,
    objective: str, drift_sense: str,
) -> float:
    """Global dual LP over the 9 terminal states (no probability bounds),
    used only to cross-check the superhedging duality of Theorems 4.2/4.3
    numerically (Section 5.2): a single measure q_ij on the terminal grid,
    with the martingale/supermartingale flow condition imposed both at the
    root (aggregated over j) and at each of the 3 first-period nodes.
    """
    F = terminal_payoff_grid(S_t, K, g, option_type)
    Y = (F / R**2).reshape(-1)  # flattened terminal values, order (i, j)
    K3 = 3
    sense = "eq" if drift_sense == "eq" else "le"

    constraints = []
    for i in range(K3):
        coeffs = np.zeros(K3 * K3)
        coeffs[i * K3 : (i + 1) * K3] = g - R  # sum_j q_ij * (g_j - R) {=,<=} 0
        constraints.append(DualConstraint(coeffs, 0.0, sense))
    root_coeffs = np.zeros(K3 * K3)
    for i in range(K3):
        root_coeffs[i * K3 : (i + 1) * K3] = g[i] - R
    constraints.append(DualConstraint(root_coeffs, 0.0, sense))

    res = solve_dual_lp(Y, constraints, objective, lower_bounds=np.zeros(K3 * K3), upper_bounds=np.ones(K3 * K3))
    if not res.success:
        raise RuntimeError(f"global dual LP failed: {res.message}")
    return res.value


@dataclass
class PricingResult:
    date: object
    S_t: float
    single_model: float
    martingale_lower: float
    martingale_upper: float
    supermartingale_upper: float
    superhedging_unrestricted: float
    superhedging_no_short: float
    complete_dual_unrestricted: float
    complete_dual_no_short: float
    width_lower: float
    width_upper: float


def price_date(cal: DateCalibration, option_type: str, delta: float, position_bound: float) -> PricingResult:
    """All Section 5.1-5.2 pricing quantities for one valuation date, as
    percentages of the contemporaneous index level ``S_t``."""
    S_t, K, g, R = cal.S_t, cal.S_t, cal.g, cal.R
    q60 = cal.kernels[60]
    lower, upper = cal.bounds(delta)

    single_model = single_model_price(S_t, K, g, q60, R, option_type)
    mart_lower = backward_dual_price(S_t, K, g, R, option_type, "min", "eq", (lower, upper))
    mart_upper = backward_dual_price(S_t, K, g, R, option_type, "max", "eq", (lower, upper))
    smart_upper = backward_dual_price(S_t, K, g, R, option_type, "max", "le", (lower, upper))
    width_lower = backward_dual_price(S_t, K, g, R, option_type, "min", None, (lower, upper))
    width_upper = backward_dual_price(S_t, K, g, R, option_type, "max", None, (lower, upper))

    superhedge_u = superhedging_price(S_t, K, g, R, option_type, False, position_bound)
    superhedge_c = superhedging_price(S_t, K, g, R, option_type, True, position_bound)
    dual_u = complete_dual_price(S_t, K, g, R, option_type, "max", "eq")
    dual_c = complete_dual_price(S_t, K, g, R, option_type, "max", "le")

    to_pct = 100.0 / S_t
    return PricingResult(
        date=cal.date,
        S_t=S_t,
        single_model=single_model * to_pct,
        martingale_lower=mart_lower * to_pct,
        martingale_upper=mart_upper * to_pct,
        supermartingale_upper=smart_upper * to_pct,
        superhedging_unrestricted=superhedge_u * to_pct,
        superhedging_no_short=superhedge_c * to_pct,
        complete_dual_unrestricted=dual_u * to_pct,
        complete_dual_no_short=dual_c * to_pct,
        width_lower=width_lower * to_pct,
        width_upper=width_upper * to_pct,
    )
