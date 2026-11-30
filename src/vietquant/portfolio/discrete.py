"""Lot-aware allocation: turn target weights into whole lots with exact ``Decimal`` cash accounting.

``discrete_allocation(weights, prices, cash, lots=100, method=..., fees=None)`` buys whole lots of
each symbol so that the money actually invested follows ``weight_i · cash`` as closely as possible
without exceeding ``cash``.  Quality is the *tracking gap* ``Σ_i |target_i − notional_i|`` (money
terms); ties are broken by the smaller leftover cash.  Methods:

* ``greedy``: buy ``floor(target / lot value)`` lots of each symbol, then keep buying the lot that
  shrinks the gap most while it is affordable.  Fast, usually optimal or one lot off.
* ``lp``: solve the continuous relaxation with the simplex solver of
  :mod:`~vietquant.portfolio.lp` (which scales the targets down when costs exceed the cash), floor
  to lots, then the same greedy repair.  Heuristic.
* ``exact``: depth-first branch-and-bound over lot counts (``0 … ceil(target / lot value)`` per
  symbol) with the bound ``Σ remaining target − affordable notional`` on the gap.  Globally
  optimal for ``(gap, leftover)`` unless the node limit is hit, in which case ``optimal=False``
  and the best incumbent is returned.

Cash accounting is exact: every notional is ``lots · lot_size · price`` in ``Decimal`` and
``spent + leftover == cash`` holds identically.  ``fees`` is ``None``, a proportional rate
(``Decimal``/``float`` fraction of the notional) or a callable ``fees(symbol, notional) -> Decimal``
(non-negative); fees are paid out of the cash, on top of the notional.  Weights must be
non-negative and sum to at most 1 (the rest is cash); short positions are not allocated.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any

__all__ = ["DiscreteResult", "discrete_allocation"]

Fees = None | int | float | str | Decimal | Callable[[str, Decimal], Decimal]


@dataclass(frozen=True)
class DiscreteResult:
    """Whole-lot allocation.  ``spent`` = notional + fees; ``spent + leftover == cash``."""

    method: str
    lots: Mapping[str, int]
    shares: Mapping[str, int]
    notional: Mapping[str, Decimal]
    fees: Mapping[str, Decimal]
    cash: Decimal
    spent: Decimal
    leftover: Decimal
    targets: Mapping[str, Decimal]
    gap: Decimal
    optimal: bool
    notes: tuple[str, ...] = field(default=())

    @property
    def tracking_gap(self) -> float:
        """``Σ|target − notional| / cash`` (fraction of the cash; 0 when ``cash`` is 0)."""
        return float(self.gap / self.cash) if self.cash else 0.0

    @property
    def weights(self) -> dict[str, float]:
        """Realised notional as a fraction of ``cash``."""
        if not self.cash:
            return {s: 0.0 for s in self.notional}
        return {s: float(v / self.cash) for s, v in self.notional.items()}


def _dec(value: Any, label: str) -> Decimal:
    try:
        out = (
            value
            if isinstance(value, Decimal)
            else Decimal(repr(float(value)) if isinstance(value, float) else str(value))
        )
    except Exception as exc:
        raise ValueError(f"{label} is not a number: {value!r}") from exc
    if not out.is_finite():
        raise ValueError(f"{label} must be finite")
    return out


class _Costs:
    def __init__(self, symbols: list[str], value: dict[str, Decimal], fees: Fees) -> None:
        self.value, self.fees = value, fees
        self.rate: Decimal | None = None
        self.func: Callable[[str, Decimal], Decimal] | None = None
        if callable(fees):
            self.func = fees
        elif fees is not None:
            self.rate = _dec(fees, "fees")
            if self.rate < 0:
                raise ValueError("fees rate must be non-negative")
        self.cache: dict[tuple[str, int], tuple[Decimal, Decimal]] = {}
        self.symbols = symbols

    def fee(self, symbol: str, notional: Decimal) -> Decimal:
        if notional == 0:
            return Decimal(0)
        if self.func is not None:
            fee = _dec(self.func(symbol, notional), "fee")
            if fee < 0:
                raise ValueError("fees must be non-negative")
            return fee
        return notional * self.rate if self.rate is not None else Decimal(0)

    def cost(self, symbol: str, k: int) -> tuple[Decimal, Decimal]:
        """``(notional, fee)`` of ``k`` lots."""
        key = (symbol, k)
        hit = self.cache.get(key)
        if hit is None:
            notional = self.value[symbol] * k
            hit = (notional, self.fee(symbol, notional))
            self.cache[key] = hit
        return hit

    def total(self, symbol: str, k: int) -> Decimal:
        n, f = self.cost(symbol, k)
        return n + f


def discrete_allocation(
    weights: Mapping[str, float | Decimal],
    prices: Mapping[str, Any],
    cash: Any,
    lots: int | Mapping[str, int] = 100,
    method: str = "greedy",
    fees: Fees = None,
    *,
    node_limit: int = 300_000,
) -> DiscreteResult:
    """Whole-lot allocation of ``cash`` to target ``weights`` (see the module docstring).

    ``prices`` are per share, ``lots`` the lot size in shares (one int for all, or per symbol; use
    ``Instrument.lot_size``).  Raises ``ValueError`` on negative or non-finite inputs, weights that
    sum above 1, missing prices or a bad method."""
    if method not in ("greedy", "lp", "exact"):
        raise ValueError("method must be 'greedy', 'lp' or 'exact'")
    budget = _dec(cash, "cash")
    if budget < 0:
        raise ValueError("cash must be non-negative")
    symbols = sorted(weights)
    w: dict[str, Decimal] = {}
    for s in symbols:
        v = _dec(weights[s], f"weight of {s}")
        if v < 0:
            raise ValueError(f"weight of {s} is negative; discrete allocation is long-only")
        w[s] = v
    if sum(w.values()) > Decimal("1.000000001"):
        raise ValueError("weights sum above 1")
    lot_size: dict[str, int] = {}
    price: dict[str, Decimal] = {}
    for s in symbols:
        if s not in prices:
            raise ValueError(f"no price for {s}")
        p = _dec(prices[s], f"price of {s}")
        if p <= 0:
            raise ValueError(f"price of {s} must be positive")
        price[s] = p
        raw = lots if isinstance(lots, int) and not isinstance(lots, bool) else lots[s]  # type: ignore[index]
        size = int(_dec(raw, f"lot size of {s}"))
        if size < 1 or _dec(raw, "lot") != size:
            raise ValueError(f"lot size of {s} must be a positive integer")
        lot_size[s] = size
    value = {s: price[s] * lot_size[s] for s in symbols}
    target = {s: w[s] * budget for s in symbols}
    costs = _Costs(symbols, value, fees)
    notes: list[str] = []
    optimal = False

    def total_cost(k: dict[str, int]) -> Decimal:
        return sum((costs.total(s, k[s]) for s in symbols), Decimal(0))

    def gap_of(k: dict[str, int]) -> Decimal:
        return sum((abs(target[s] - costs.cost(s, k[s])[0]) for s in symbols), Decimal(0))

    def repair_and_fill(k: dict[str, int]) -> dict[str, int]:
        k = dict(k)
        while total_cost(k) > budget:  # fees pushed us over: give back the most overshooting lot
            worst = max((s for s in symbols if k[s] > 0),
                        key=lambda s: costs.cost(s, k[s])[0] - target[s])  # fmt: skip
            k[worst] -= 1
        while True:
            remaining = budget - total_cost(k)
            best, best_gain = None, Decimal(0)
            for s in symbols:
                extra = costs.total(s, k[s] + 1) - costs.total(s, k[s])
                if extra > remaining:
                    continue
                now = abs(target[s] - costs.cost(s, k[s])[0])
                then = abs(target[s] - costs.cost(s, k[s] + 1)[0])
                if now - then > best_gain:
                    best, best_gain = s, now - then
            if best is None:
                return k
            k[best] += 1

    floors = {
        s: int((target[s] / value[s]).to_integral_value(rounding=ROUND_FLOOR)) for s in symbols
    }
    if method == "greedy":
        k = repair_and_fill(floors)
        notes.append("greedy: floor of each target then best-gap lots while affordable")
    elif method == "lp":
        k = repair_and_fill(_lp_floor(symbols, target, value, costs, budget, floors))
        notes.append("lp: LP relaxation, floor, greedy repair (heuristic, not proven optimal)")
    else:
        start = repair_and_fill(floors)
        k, optimal, nodes = _exact(symbols, target, value, costs, budget, start, node_limit)
        notes.append(
            "exact: branch-and-bound, "
            + ("proven optimal" if optimal else "node limit reached, best found")
            + f" ({nodes} nodes)"
        )
    notional = {s: costs.cost(s, k[s])[0] for s in symbols}
    fee_paid = {s: costs.cost(s, k[s])[1] for s in symbols}
    spent = sum(notional.values(), Decimal(0)) + sum(fee_paid.values(), Decimal(0))
    return DiscreteResult(
        method, dict(k), {s: k[s] * lot_size[s] for s in symbols}, notional, fee_paid, budget,
        spent, budget - spent, target, gap_of(k), optimal, tuple(notes),
    )  # fmt: skip


def _lp_floor(
    symbols: list[str],
    target: dict[str, Decimal],
    value: dict[str, Decimal],
    costs: _Costs,
    budget: Decimal,
    floors: dict[str, int],
) -> dict[str, int]:
    from vietquant.portfolio.lp import LPModel

    n = len(symbols)
    unit = {s: float(costs.total(s, 1) / 1) if value[s] > 0 else 1.0 for s in symbols}
    model = LPModel()
    x = model.add_vars(n)
    u = model.add_vars(n, cost=1.0)
    scale = float(budget) or 1.0
    for i, s in enumerate(symbols):
        t = float(target[s]) / scale
        v = float(value[s]) / scale
        model.add_row({u[i]: 1.0, x[i]: v}, t, math.inf)  # u ≥ t − v x
        model.add_row({u[i]: 1.0, x[i]: -v}, -t, math.inf)  # u ≥ v x − t
    model.add_row({x[i]: unit[s] / scale for i, s in enumerate(symbols)}, -math.inf, 1.0)
    res = model.solve()
    if res.status != "optimal":
        return floors
    out = {}
    for i, s in enumerate(symbols):
        out[s] = max(int(math.floor(res.x[x[i]] + 1e-9)), 0)
    return out


def _exact(
    symbols: list[str],
    target: dict[str, Decimal],
    value: dict[str, Decimal],
    costs: _Costs,
    budget: Decimal,
    start: dict[str, int],
    node_limit: int,
) -> tuple[dict[str, int], bool, int]:
    order = sorted(symbols, key=lambda s: -target[s])
    n = len(order)
    suffix = [Decimal(0)] * (n + 1)
    for i in range(n - 1, -1, -1):
        suffix[i] = suffix[i + 1] + target[order[i]]
    ceil_k = {
        s: int((target[s] / value[s]).to_integral_value(rounding=ROUND_CEILING)) for s in order
    }

    def spent_of(k: dict[str, int]) -> Decimal:
        return sum((costs.total(s, k[s]) for s in symbols), Decimal(0))

    best = dict(start)
    best_gap = sum((abs(target[s] - costs.cost(s, start[s])[0]) for s in symbols), Decimal(0))
    best_left = budget - spent_of(start)
    nodes = 0
    current: dict[str, int] = {}
    aborted = False

    def dfs(i: int, remaining: Decimal, gap: Decimal) -> None:
        nonlocal best, best_gap, best_left, nodes, aborted
        if aborted:
            return
        nodes += 1
        if nodes > node_limit:
            aborted = True
            return
        lower = max(Decimal(0), suffix[i] - remaining)
        if gap + lower > best_gap:
            return
        if i == n:
            left = remaining
            if gap < best_gap or (gap == best_gap and left < best_left):
                best, best_gap, best_left = dict(current), gap, left
            return
        s = order[i]
        cands = []
        for k in range(ceil_k[s] + 1):
            c = costs.total(s, k)
            if c > remaining:
                break
            cands.append((abs(target[s] - costs.cost(s, k)[0]), k, c))
        cands.sort()
        for g, k, c in cands:
            current[s] = k
            dfs(i + 1, remaining - c, gap + g)
        current.pop(s, None)

    dfs(0, budget, Decimal(0))
    return best, not aborted, nodes
