"""Cardinality (``max_assets``) and minimum-position (``min_weight``) constraints.

Both are non-convex ("at most ``k`` non-zero weights, each at least ``m`` in absolute value"), so
they wrap a *convex relaxation solver* ``solve(lower, upper) -> (value, weights, payload)`` that
minimises the underlying objective for given per-asset bounds and raises
:class:`~vietquant.portfolio._qp.InfeasibleError` when the bounds admit no portfolio.

* **Exact branch-and-bound** (best-first).  A node fixes each asset to *free*, *zero*
  (``[0, 0]``), *positive* (``w ≥ m``) or *negative* (``w ≤ −m``).  The relaxation value is a
  valid lower bound when the solver is exact; a node whose relaxed solution has at most ``k``
  non-zeros and no weight in ``(0, m)`` is feasible and updates the incumbent.  Otherwise one asset
  is branched: a threshold violator into zero/positive/negative, or the smallest non-zero weight
  of an over-full solution.  The search is exact when it exhausts the tree within the node limit.
* **Heuristic**: keep the ``k`` largest relaxed weights, re-solve on that support (dropping any
  weight that lands in ``(0, m)``), then a first-improvement swap search (``i`` out, ``j`` in).
  Not proven optimal; always labelled so.

Weights below ``1e-9`` count as zero; without ``min_weight`` a held weight must be at least
``1e-6`` so that "held" is a bound the relaxation can enforce.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.portfolio._qp import InfeasibleError

_ZERO = 1e-9
_FREE, _ZEROED, _POS, _NEG = 0, 1, 2, 3

Solve = Callable[[list[float], list[float]], tuple[float, Sequence[float], Any]]


@dataclass(frozen=True)
class CardinalityResult:
    value: float
    weights: tuple[float, ...]
    payload: Any
    exact: bool
    relaxations: int
    notes: tuple[str, ...]


class _Search:
    def __init__(
        self,
        solve: Solve,
        lo: Sequence[float],
        up: Sequence[float],
        k: int,
        m: float,
    ) -> None:
        self.solve, self.lo, self.up, self.k, self.m = solve, list(lo), list(up), k, m
        self.n = len(lo)
        self.cache: dict[tuple[int, ...], tuple[float, Sequence[float], Any] | None] = {}
        self.relaxations = 0
        self.can_zero = [lo[i] <= 0.0 <= up[i] for i in range(self.n)]
        self.can_pos = [up[i] >= m for i in range(self.n)]
        self.can_neg = [lo[i] <= -m for i in range(self.n)]

    def bounds(self, state: Sequence[int]) -> tuple[list[float], list[float]]:
        lo, up = list(self.lo), list(self.up)
        for i, s in enumerate(state):
            if s == _ZEROED:
                lo[i] = up[i] = 0.0
            elif s == _POS:
                lo[i] = max(lo[i], self.m)
            elif s == _NEG:
                up[i] = min(up[i], -self.m)
        return lo, up

    def evaluate(self, state: Sequence[int]) -> tuple[float, Sequence[float], Any] | None:
        key = tuple(state)
        if key in self.cache:
            return self.cache[key]
        lo, up = self.bounds(state)
        self.relaxations += 1
        try:
            out: tuple[float, Sequence[float], Any] | None = self.solve(lo, up)
        except InfeasibleError:  # any other failure is not evidence that the node is empty
            out = None
        self.cache[key] = out
        return out

    def violators(self, w: Sequence[float], state: Sequence[int]) -> list[int]:
        return [
            i for i in range(self.n)
            if state[i] == _FREE and _ZERO < abs(w[i]) < self.m - _ZERO
        ]  # fmt: skip

    def held(self, w: Sequence[float]) -> int:
        return sum(1 for v in w if abs(v) >= _ZERO)

    def feasible(self, w: Sequence[float], state: Sequence[int]) -> bool:
        return self.held(w) <= self.k and not self.violators(w, state)

    # -- heuristic ------------------------------------------------------------------

    def solve_support(self, support: set[int]) -> tuple[float, Sequence[float], Any] | None:
        support = set(support)
        while True:
            if len(support) > self.k:
                return None
            state = [_FREE if i in support else _ZEROED for i in range(self.n)]
            if any(s == _ZEROED and not self.can_zero[i] for i, s in enumerate(state)):
                return None
            found = self.evaluate(state)
            if found is None:
                return None
            _, w, _ = found
            bad = [i for i in support if _ZERO < abs(w[i]) < self.m - _ZERO]
            if not bad:
                return found
            drop = min(bad, key=lambda i: abs(w[i]))
            if not self.can_zero[drop]:
                return None
            support.discard(drop)

    def heuristic(
        self, root_w: Sequence[float]
    ) -> tuple[float, Sequence[float], Any, set[int]] | None:
        forced = {i for i in range(self.n) if not self.can_zero[i]}
        order = sorted(range(self.n), key=lambda i: -abs(root_w[i]))
        support = set(forced)
        for i in order:
            if len(support) >= self.k:
                break
            support.add(i)
        best = self.solve_support(support)
        if best is None:
            return None
        current = support
        improved = True
        passes = 0
        while improved and passes < 3:
            improved, passes = False, passes + 1
            for i in sorted(current - forced):
                for j in range(self.n):
                    if j in current:
                        continue
                    cand_support = (current - {i}) | {j}
                    cand = self.solve_support(cand_support)
                    if cand is not None and cand[0] < best[0] - 1e-12 * (1 + abs(best[0])):
                        best, current, improved = cand, cand_support, True
                        break
                if improved:
                    break
        return best[0], best[1], best[2], current


def solve_cardinality(
    solve: Solve,
    lower: Sequence[float],
    upper: Sequence[float],
    *,
    max_assets: int | None,
    min_weight: float | None,
    method: str = "auto",
    exact_max: int = 16,
    node_limit: int = 4000,
) -> CardinalityResult:
    n = len(lower)
    k = n if max_assets is None else min(max_assets, n)
    m = max(float(min_weight or 0.0), 1e-6)
    s = _Search(solve, lower, upper, k, m)
    state0 = [_FREE] * n
    for i in range(n):
        if not s.can_zero[i]:
            if s.can_pos[i] and not s.can_neg[i]:
                state0[i] = _POS
            elif s.can_neg[i] and not s.can_pos[i]:
                state0[i] = _NEG
            elif not (s.can_pos[i] or s.can_neg[i]):
                raise InfeasibleError(f"asset {i} cannot satisfy min_weight within its bounds")
    if sum(1 for i in range(n) if not s.can_zero[i]) > k:
        raise InfeasibleError("max_assets is below the number of assets whose bounds exclude zero")
    root = s.evaluate(state0)
    if root is None:
        raise InfeasibleError("infeasible: the constraints admit no portfolio")
    value, w, payload = root
    if s.feasible(w, state0):
        return CardinalityResult(
            value, tuple(w), payload, True, s.relaxations,
            (f"cardinality: constraint not binding (relaxation holds {s.held(w)} assets)",),
        )  # fmt: skip
    mode = method
    if mode == "auto":
        mode = "exact" if n <= exact_max else "heuristic"
    inc = s.heuristic(w)
    best: tuple[float, Sequence[float], Any] | None = None if inc is None else inc[:3]
    if mode == "heuristic":
        if best is None:
            raise InfeasibleError("no feasible cardinality-constrained portfolio found")
        return CardinalityResult(
            best[0], tuple(best[1]), best[2], False, s.relaxations,
            (f"cardinality: heuristic (top-{k} support + swap search, {s.relaxations} "
             "relaxations); not proven optimal",),
        )  # fmt: skip
    counter = itertools.count()
    heap: list[tuple[float, int, list[int], Sequence[float]]] = [(value, next(counter), state0, w)]
    exhausted = True
    while heap:
        bound, _, state, wn = heapq.heappop(heap)
        if best is not None and bound >= best[0] - 1e-10 * (1 + abs(best[0])):
            continue
        if s.relaxations >= node_limit:
            exhausted = False
            break
        bad = s.violators(wn, state)
        if bad:
            var = max(bad, key=lambda i: abs(wn[i]))
        else:
            cands = [i for i in range(n) if state[i] == _FREE and abs(wn[i]) >= _ZERO]
            if not cands:
                continue
            var = min(cands, key=lambda i: abs(wn[i]))
        children = []
        if s.can_zero[var]:
            children.append(_ZEROED)
        if s.can_pos[var]:
            children.append(_POS)
        if s.can_neg[var]:
            children.append(_NEG)
        for kind in children:
            child = list(state)
            child[var] = kind
            if (
                sum(1 for v in child if v in (_POS, _NEG))
                + sum(1 for i, v in enumerate(child) if v == _FREE and not s.can_zero[i])
                > k
            ):
                continue
            found = s.evaluate(child)
            if found is None:
                continue
            cv, cw, cp = found
            if best is not None and cv >= best[0] - 1e-10 * (1 + abs(best[0])):
                continue
            if s.feasible(cw, child):
                best = (cv, cw, cp)
            else:
                heapq.heappush(heap, (cv, next(counter), child, cw))
    if best is None:
        raise InfeasibleError("no feasible cardinality-constrained portfolio found")
    if exhausted:
        note = f"cardinality: exact branch-and-bound, proven optimal ({s.relaxations} relaxations)"
    else:
        note = (
            f"cardinality: heuristic - branch-and-bound stopped at the node limit "
            f"({node_limit}); best of {s.relaxations} relaxations, not proven optimal"
        )
    return CardinalityResult(best[0], tuple(best[1]), best[2], exhausted, s.relaxations, (note,))


def clean_zero(weights: Sequence[float]) -> tuple[float, ...]:
    """Snap numerically-zero weights (``|w| < 1e-9``) to exactly 0."""
    return tuple(0.0 if abs(v) < _ZERO else float(v) for v in weights)


__all__ = ["CardinalityResult", "clean_zero", "solve_cardinality"]
