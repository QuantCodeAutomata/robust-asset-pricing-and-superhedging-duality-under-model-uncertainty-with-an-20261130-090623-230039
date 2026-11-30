"""Shared linear-programming primitives for the primal superhedging problem
and the dual (super)martingale-measure problem on a one-period node.

Every experiment (single-period market, event tree, trinomial calibration)
reduces its local, one-period step to the same two linear programs:

* the primal superhedging LP of Section 4.3 ("Step 1"): minimize the initial
  capital of a self-financing one-period position that dominates a vector of
  continuation values in every successor state;
* the dual LP of Theorems 2.1/2.2/4.2/4.3: maximize (or minimize) the expected
  continuation value over a set of probability kernels on the successor
  states, subject to a (super)martingale condition and optional probability
  bounds.

Context7 was consulted for `scipy.optimize.linprog` (SciPy is already a
required dependency; no higher-level portfolio/LP library in the approved
list offers a generic small-scale primal/dual LP pair for this bespoke
superhedging formulation, so the two solvers below are a custom
implementation of the paper's linear programs, Sections 2-4).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from scipy.optimize import linprog

Sense = Literal["eq", "le"]
Objective = Literal["max", "min"]

# Numerical tolerance used throughout to call a solved LP value "strictly
# positive" / to inflate a >= 0 bound into a strict interior bound when a
# "strictly positive measure" must be exhibited (paper Section 2, Theorems
# 2.1 and 2.2). Not a paper-specified constant: implementation choice,
# see results/RESULTS.md. Kept well above the HiGHS primal feasibility
# tolerance (~1e-8) so that solver noise never flips a feasibility verdict.
STRICT_POSITIVITY_EPS = 1e-6
_FEASIBILITY_CHECK_TOL = 1e-7
LP_METHOD = "highs"


@dataclass
class DualConstraint:
    """One linear constraint sum_k q_k * a_k {=, <=} rhs on the kernel q."""

    coefficients: np.ndarray  # shape (K,)
    rhs: float
    sense: Sense


@dataclass
class LPResult:
    value: float
    x: np.ndarray
    success: bool
    message: str


def solve_primal_lp(
    continuation_values: Sequence[float],
    gains: np.ndarray,
    short_sale_constrained: bool,
    position_bound: float = 1.0e6,
) -> LPResult:
    """Node-wise primal superhedging LP (paper Section 4.3, backward Step 1).

    Finds the minimum initial capital ``nu`` and a vector of risky-asset
    holdings ``h`` such that ``nu + h @ gains[k, :] >= continuation_values[k]``
    for every successor state ``k``. Without short-sale constraints ``h`` is
    unrestricted; under short-sale prohibitions ``h_m >= 0`` for every asset.

    Parameters
    ----------
    continuation_values : the Y_{t+1}(n') values at each successor node.
    gains : array of shape (K, M), the one-period discounted gains
        Delta S_m^*(t+1, n') = S_m^*(t+1, n') - S_m^*(t, n) for each
        successor state k and asset m.
    short_sale_constrained : if True, impose h_m >= 0 for all m.
    position_bound : finite bound used to keep the LP bounded; must be large
        enough not to bind the optimal solution (checked by the caller via
        the returned success flag and, in tests, by comparing to a tighter
        bound).

    Returns
    -------
    LPResult with ``x = [nu, h_1, ..., h_M]``.
    """
    Y = np.asarray(continuation_values, dtype=float)
    G = np.asarray(gains, dtype=float)
    if G.ndim == 1:
        G = G.reshape(-1, 1)
    K, M = G.shape
    assert Y.shape == (K,), "continuation_values must align with gains rows"

    c = np.zeros(M + 1)
    c[0] = 1.0
    # nu + h @ G[k] >= Y[k]  <=>  -nu - h @ G[k] <= -Y[k]
    A_ub = np.hstack([-np.ones((K, 1)), -G])
    b_ub = -Y
    h_bound = (0.0, position_bound) if short_sale_constrained else (-position_bound, position_bound)
    bounds = [(-position_bound, position_bound)] + [h_bound] * M

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method=LP_METHOD)
    return LPResult(value=float(res.x[0]) if res.success else np.nan, x=res.x, success=res.success, message=res.message)


def solve_dual_lp(
    continuation_values: Sequence[float],
    constraints: Sequence[DualConstraint],
    objective: Objective,
    lower_bounds: Sequence[float] | None = None,
    upper_bounds: Sequence[float] | None = None,
) -> LPResult:
    """Node-wise dual (super)martingale-kernel LP.

    Maximizes or minimizes ``sum_k q_k * continuation_values[k]`` over
    probability kernels q on the successor states (``q >= 0``,
    ``sum_k q_k = 1``), subject to additional linear equality/inequality
    constraints (the martingale condition ``E_Q[Delta S_m^*] = 0``, the
    supermartingale condition ``E_Q[Delta S_m^*] <= 0``, or, for the
    real-data calibration, the gross-return analogues ``q^T g = R`` /
    ``q^T g <= R``), and optional componentwise probability bounds
    (the data-supported family A_t(delta), paper Section 5.1).

    Returns
    -------
    LPResult with ``x = q`` and ``value`` equal to the requested
    max/min of ``sum_k q_k * continuation_values[k]`` (sign already
    corrected for the ``min`` internal LP convention).
    """
    Y = np.asarray(continuation_values, dtype=float)
    K = Y.shape[0]
    sign = -1.0 if objective == "max" else 1.0
    c = sign * Y

    A_eq = [np.ones(K)]
    b_eq = [1.0]
    A_ub: list[np.ndarray] = []
    b_ub: list[float] = []
    for con in constraints:
        a = np.asarray(con.coefficients, dtype=float)
        assert a.shape == (K,)
        if con.sense == "eq":
            A_eq.append(a)
            b_eq.append(con.rhs)
        elif con.sense == "le":
            A_ub.append(a)
            b_ub.append(con.rhs)
        else:
            raise ValueError(f"unknown sense {con.sense!r}")

    lo = np.zeros(K) if lower_bounds is None else np.asarray(lower_bounds, dtype=float)
    hi = np.ones(K) if upper_bounds is None else np.asarray(upper_bounds, dtype=float)
    bounds = list(zip(lo.tolist(), hi.tolist()))

    res = linprog(
        c,
        A_ub=np.array(A_ub) if A_ub else None,
        b_ub=np.array(b_ub) if b_ub else None,
        A_eq=np.array(A_eq),
        b_eq=np.array(b_eq),
        bounds=bounds,
        method=LP_METHOD,
    )
    value = sign * float(res.fun) if res.success else np.nan
    return LPResult(value=value, x=res.x, success=res.success, message=res.message)


def _verify_feasibility(result: LPResult, G: np.ndarray, eps: float, sense: Sense) -> LPResult:
    """Rejects an LP "success" that only holds up to solver tolerance: the
    returned kernel must be at least ``eps - tol`` in every state and must
    satisfy the (super)martingale condition within ``tol``."""
    if not result.success:
        return result
    q = result.x
    tol = _FEASIBILITY_CHECK_TOL
    if np.any(q < eps - tol):
        return LPResult(value=np.nan, x=q, success=False, message="solution violates strict positivity within tolerance")
    expectations = q @ G
    if sense == "eq" and np.any(np.abs(expectations) > tol):
        return LPResult(value=np.nan, x=q, success=False, message="solution violates martingale condition within tolerance")
    if sense == "le" and np.any(expectations > tol):
        return LPResult(value=np.nan, x=q, success=False, message="solution violates supermartingale condition within tolerance")
    return result


def strictly_positive_martingale_measure(
    gains: np.ndarray, eps: float = STRICT_POSITIVITY_EPS
) -> LPResult:
    """Existence test for Theorem 2.1: a strictly positive measure Q with
    E_Q[Delta S_m^*] = 0 for every security m (single-period, terminal
    states indexed by the rows of ``gains``, shape (N, M))."""
    G = np.asarray(gains, dtype=float)
    if G.ndim == 1:
        G = G.reshape(-1, 1)
    N, M = G.shape
    constraints = [DualConstraint(G[:, m], 0.0, "eq") for m in range(M)]
    # Feasibility LP: any bounded objective works; we minimize q_1.
    Y = np.zeros(N)
    Y[0] = 1.0
    result = solve_dual_lp(Y, constraints, "min", lower_bounds=[eps] * N, upper_bounds=[1.0] * N)
    return _verify_feasibility(result, G, eps, "eq")


def strictly_positive_supermartingale_measure(
    gains: np.ndarray, eps: float = STRICT_POSITIVITY_EPS
) -> LPResult:
    """Existence test for Theorem 2.2: a strictly positive measure Q with
    E_Q[Delta S_m^*] <= 0 for every security m."""
    G = np.asarray(gains, dtype=float)
    if G.ndim == 1:
        G = G.reshape(-1, 1)
    N, M = G.shape
    constraints = [DualConstraint(G[:, m], 0.0, "le") for m in range(M)]
    Y = np.zeros(N)
    Y[0] = 1.0
    result = solve_dual_lp(Y, constraints, "min", lower_bounds=[eps] * N, upper_bounds=[1.0] * N)
    return _verify_feasibility(result, G, eps, "le")
