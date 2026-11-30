"""Finite event tree and backward-LP superhedging duality (paper Section 4).

Implements the primitives needed by exp_2:

* a non-recombining T-period event tree with M risky securities and a
  deterministic-rate risk-free bond (Section 4.1);
* the backward linear-programming algorithm of Section 4.3 ("Step 1"-"Step
  3"), which computes the superhedging price and optimal strategy node by
  node, for both the unrestricted market (Theorem 4.2) and the short-sale
  constrained market (Theorem 4.3);
* the node-wise dual (martingale/supermartingale kernel) problem, and the
  "complete dual family" global linear program over terminal-state
  probabilities that implements the right-hand side of Theorems 4.2/4.3,
  sup_{Q in M'(Q)} E_Q[F^*] (unrestricted) and sup_{Q in M_tilde'(Q)}
  E_Q[F^*] (constrained).

Custom implementation (paper Section 4); the LP primitives come from
src/lp_tools.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.lp_tools import DualConstraint, LPResult, solve_dual_lp, solve_primal_lp


@dataclass
class EventTree:
    """A non-recombining finite event tree.

    node_time[n]: time t of node n (0 for the root, T for terminal nodes).
    children[n]: list of child node ids at time t+1 (empty iff n is terminal).
    parent[n]: parent node id, or None for the root.
    prices[n]: array of shape (M,), the undiscounted security prices
        S_m(t, n) at node n.
    bond_prices[t]: the risk-free bond price S_0(t), t = 0, ..., T.
    """

    n_periods: int
    node_time: dict[int, int]
    children: dict[int, list[int]]
    parent: dict[int, int | None]
    prices: dict[int, np.ndarray]
    bond_prices: np.ndarray
    root: int = 0

    @property
    def n_securities(self) -> int:
        return self.prices[self.root].shape[0]

    def discounted_price(self, node: int) -> np.ndarray:
        """S_m^*(t, n) = S_m(t, n) / S_0(t) (paper Section 4.1)."""
        return self.prices[node] / self.bond_prices[self.node_time[node]]

    def terminal_nodes(self) -> list[int]:
        return [n for n, c in self.children.items() if not c]

    def nonterminal_nodes_by_time(self) -> dict[int, list[int]]:
        by_time: dict[int, list[int]] = {}
        for n, t in self.node_time.items():
            if self.children[n]:
                by_time.setdefault(t, []).append(n)
        return by_time

    def descendant_leaves(self, node: int) -> list[int]:
        if not self.children[node]:
            return [node]
        leaves: list[int] = []
        for c in self.children[node]:
            leaves.extend(self.descendant_leaves(c))
        return leaves

    def path_to_root(self, node: int) -> list[int]:
        """Node ids from the root to ``node`` inclusive."""
        path = [node]
        while self.parent[path[-1]] is not None:
            path.append(self.parent[path[-1]])
        return list(reversed(path))


def build_random_event_tree(
    rng: np.random.Generator,
    n_periods: int,
    branching: int,
    n_securities: int,
    interest_rate: float,
    spread: float = 0.15,
    initial_prices: np.ndarray | None = None,
) -> EventTree:
    """Builds an arbitrage-free, non-recombining event tree.

    At every node, the ``branching`` children's one-period gross returns per
    security are a symmetric perturbation of the risk-free gross return
    ``1 + interest_rate`` whose *equal-weighted* average is exactly
    ``1 + interest_rate``. This guarantees, by construction, that the
    equal-weighted kernel is a one-step martingale kernel at every node, so
    the whole tree satisfies NA(P) by Theorem 4.2's sufficiency direction
    (Section 4.2) while every node still has genuinely random, path-dependent
    prices (perturbations differ node by node and security by security).
    """
    gross_rf = 1.0 + interest_rate
    node_time: dict[int, int] = {0: 0}
    children: dict[int, list[int]] = {}
    parent: dict[int, int | None] = {0: None}
    prices: dict[int, np.ndarray] = {0: np.asarray(initial_prices if initial_prices is not None else np.full(n_securities, 100.0), dtype=float)}
    next_id = 1

    frontier = [0]
    for t in range(n_periods):
        new_frontier = []
        for n in frontier:
            # Symmetric base offsets summing to zero across branches so the
            # equal-weighted average return is exactly gross_rf.
            base_offsets = np.linspace(-spread, spread, branching)
            kids = []
            for k in range(branching):
                node_offsets = base_offsets[k] + rng.normal(scale=spread * 0.1, size=n_securities)
                # Re-center the branch-k offsets is not possible individually;
                # instead draw per-security noise with mean removed across
                # branches after the loop (see below).
                kids.append(node_offsets)
            kids = np.array(kids)  # shape (branching, M)
            kids -= kids.mean(axis=0, keepdims=True)  # exact zero-mean noise across branches
            gross_returns = gross_rf + base_offsets[:, None] + kids  # shape (branching, M)
            assert np.allclose(gross_returns.mean(axis=0), gross_rf, atol=1e-10)
            children[n] = []
            for k in range(branching):
                child_id = next_id
                next_id += 1
                node_time[child_id] = t + 1
                parent[child_id] = n
                prices[child_id] = prices[n] * gross_returns[k]
                children[n].append(child_id)
                new_frontier.append(child_id)
        frontier = new_frontier
    for n in frontier:
        children[n] = []

    bond_prices = np.array([(1.0 + interest_rate) ** t for t in range(n_periods + 1)])
    return EventTree(
        n_periods=n_periods,
        node_time=node_time,
        children=children,
        parent=parent,
        prices=prices,
        bond_prices=bond_prices,
    )


def backward_superhedging_primal(
    tree: EventTree, discounted_payoff: dict[int, float], short_sale_constrained: bool
) -> tuple[dict[int, float], dict[int, np.ndarray]]:
    """Backward LP algorithm (Section 4.3, Steps 1-3), primal side.

    ``discounted_payoff`` maps every terminal node to F^*(omega) =
    F(omega)/S_0(T). Returns ``(Y, strategy)`` with ``Y[n]`` the node value
    (``Y[root]`` is the superhedging price Pi^+(F) or Pi_hat(F)) and
    ``strategy[n]`` the optimal ``[nu, h_1, ..., h_M]`` used to span from
    ``n`` to its children.
    """
    Y: dict[int, float] = dict(discounted_payoff)
    strategy: dict[int, np.ndarray] = {}
    by_time = tree.nonterminal_nodes_by_time()
    for t in sorted(by_time, reverse=True):
        for n in by_time[t]:
            kids = tree.children[n]
            cont_values = [Y[c] for c in kids]
            gains = np.array([tree.discounted_price(c) - tree.discounted_price(n) for c in kids])
            result = solve_primal_lp(cont_values, gains, short_sale_constrained=short_sale_constrained)
            if not result.success:
                raise RuntimeError(f"primal superhedging LP failed at node {n}: {result.message}")
            Y[n] = result.value
            strategy[n] = result.x
    return Y, strategy


def backward_superhedging_dual(
    tree: EventTree, discounted_payoff: dict[int, float], short_sale_constrained: bool
) -> tuple[dict[int, float], dict[int, np.ndarray]]:
    """Backward LP algorithm, node-wise dual side: at each node, maximizes
    the expected continuation value over local (super)martingale kernels.
    Must equal the primal ``Y`` of ``backward_superhedging_primal`` node by
    node (Section 4.3's local duality, which stacks into Theorems 4.2/4.3)."""
    Y: dict[int, float] = dict(discounted_payoff)
    kernels: dict[int, np.ndarray] = {}
    by_time = tree.nonterminal_nodes_by_time()
    sense = "le" if short_sale_constrained else "eq"
    for t in sorted(by_time, reverse=True):
        for n in by_time[t]:
            kids = tree.children[n]
            cont_values = [Y[c] for c in kids]
            gains = np.array([tree.discounted_price(c) - tree.discounted_price(n) for c in kids])
            M = gains.shape[1]
            constraints = [DualConstraint(gains[:, m], 0.0, sense) for m in range(M)]
            result = solve_dual_lp(cont_values, constraints, objective="max")
            if not result.success:
                raise RuntimeError(f"dual kernel LP failed at node {n}: {result.message}")
            Y[n] = result.value
            kernels[n] = result.x
    return Y, kernels


def global_dual_constraints(tree: EventTree) -> tuple[list[DualConstraint], list[int]]:
    """Flow constraints of the complete dual family (Section 4.3, Step 5-6):
    for every nonterminal node n, time t and security m,
    sum_{omega in Omega(n)} q_omega * [S_m^*(t+1, child(omega)) - S_m^*(t, n)]
    {=, <=} 0, where child(omega) is the unique child of n on the path to
    omega. Returns (constraints, leaves) with ``constraints`` holding the
    *unrestricted* (equality) coefficients; the caller selects "eq" or "le"
    per constraint depending on the regime being tested.
    """
    leaves = tree.terminal_nodes()
    leaf_index = {leaf: i for i, leaf in enumerate(leaves)}
    K = len(leaves)
    paths = {leaf: tree.path_to_root(leaf) for leaf in leaves}
    nonterminal = [n for n, c in tree.children.items() if c]
    M = tree.n_securities

    constraints: list[DualConstraint] = []
    for n in nonterminal:
        desc = tree.descendant_leaves(n)
        coeffs = np.zeros((M, K))
        for leaf in desc:
            path = paths[leaf]
            idx_in_path = path.index(n)
            child = path[idx_in_path + 1]
            gain = tree.discounted_price(child) - tree.discounted_price(n)
            coeffs[:, leaf_index[leaf]] = gain
        for m in range(M):
            constraints.append(DualConstraint(coeffs[m], 0.0, "eq"))
    return constraints, leaves


def global_dual_lp(
    tree: EventTree, discounted_payoff: dict[int, float], short_sale_constrained: bool
) -> LPResult:
    """Complete dual family LP (Theorems 4.2/4.3): maximizes
    sum_omega q_omega * F^*(omega) over the full martingale (or
    supermartingale) flow family on the terminal-state probabilities,
    allowing q_omega = 0 (the "closed" family; Section 4.3, Step 7 notes
    that the supremum over strictly positive measures equals the maximum
    over this closed set by the mixing argument Q^eps = (1-eps)Q + eps*Q^0).
    """
    constraints, leaves = global_dual_constraints(tree)
    if short_sale_constrained:
        constraints = [DualConstraint(c.coefficients, c.rhs, "le") for c in constraints]
    payoff_vec = [discounted_payoff[leaf] for leaf in leaves]
    return solve_dual_lp(payoff_vec, constraints, objective="max")
