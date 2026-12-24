"""Margin model, margin-call check and forced-liquidation planning for the bar engine.

Definitions (``V_i = |quantity_i| * mark_i * multiplier_i``, sums over open positions):

* initial requirement ``IR = sum(initial_i * V_i)``: a fill that enlarges a position is
  rejected when the book would need more than ``max_leverage * equity``;
* maintenance requirement ``MR = sum(maintenance_i * V_i)``;
* the account is in **call** when ``equity <= MR`` and in **warning** when
  ``equity <= (1 + warn) * MR``.

``initial_i`` / ``maintenance_i`` come from :class:`MarginPolicy`: a rule-margined (futures)
symbol uses ``rules.margin`` and ``rules.margin * futures_maintenance_ratio``; every other
symbol the policy's equity ``initial`` / ``maintenance`` fractions.  For a long cash position
financed by a loan ``L`` this means the call fires at the first mark where
``(q p - L) / (q p) <= m``, i.e. ``p* = L / (q (1 - m))``.

:func:`plan_liquidation` returns the forced orders that bring the book back to
``equity >= (1 + buffer) * MR'`` assuming fills at the marks, ordered by ``order``:

* ``largest_loss``: positions with the most negative unrealized P&L first;
* ``largest_position``: the largest ``V_i`` first;
* ``pro_rata``: the same fraction of every position.

The plan pays for itself: a forced notional ``v`` lowers equity by ``liquidation_fee_rate * v`` and
the target by ``(1 + buffer) * maintenance_i * v``, so it closes the shortfall
``S = (1 + buffer) * MR - equity`` by the difference.  A position whose fee is at least that much
cannot help in part; it is closed in full, after the others, if a shortfall is left.
With ``buffer=0`` the plan goes past the call level, not just onto it.  Commissions, taxes and
slippage are not planned for.  Quantities are rounded **up** to the lot size (never above the
position).  The engine sends them as reduce-only market orders tagged
``margin_call``, so they obey VN locks, T+n settlement (the settled part is sold first), price
bands and fees, and can fail or fill partly; the check repeats at every bar.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal

from vietquant.core.domain import Side

_ZERO = Decimal(0)
_ONE = Decimal(1)
LIQUIDATION_ORDERS = ("largest_loss", "largest_position", "pro_rata")


def _fraction(value: object, name: str, *, low: Decimal, high: Decimal) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite() or not low <= value <= high:
        raise ValueError(f"{name} must be a Decimal in [{low}, {high}]")
    return value


@dataclass(frozen=True, slots=True)
class MarginPolicy:
    """Margin model plus the margin-call model (see the module docstring)."""

    initial: Decimal = _ONE
    maintenance: Decimal = Decimal("0.3")
    futures_maintenance_ratio: Decimal = _ONE
    warn: Decimal = Decimal("0.1")
    buffer: Decimal = Decimal("0.1")
    order: str = "largest_loss"
    liquidation_fee_rate: Decimal = _ZERO

    def __post_init__(self) -> None:
        _fraction(self.initial, "initial", low=Decimal("0.0001"), high=_ONE)
        _fraction(self.maintenance, "maintenance", low=_ZERO, high=_ONE)
        _fraction(self.futures_maintenance_ratio, "futures_maintenance_ratio", low=_ZERO, high=_ONE)
        _fraction(self.warn, "warn", low=_ZERO, high=Decimal(10))
        _fraction(self.buffer, "buffer", low=_ZERO, high=Decimal(10))
        _fraction(self.liquidation_fee_rate, "liquidation_fee_rate", low=_ZERO, high=_ONE)
        if self.order not in LIQUIDATION_ORDERS:
            raise ValueError(f"order must be one of {LIQUIDATION_ORDERS}")
        if self.maintenance > self.initial:
            raise ValueError("maintenance must not exceed initial")

    def rates(self, rule_margin: Decimal | None) -> tuple[Decimal, Decimal]:
        """``(initial, maintenance)`` fractions of one symbol; ``rule_margin`` is
        ``rules.margin`` (``None`` for a cash product)."""
        if rule_margin is None:
            return self.initial, self.maintenance
        return rule_margin, rule_margin * self.futures_maintenance_ratio


@dataclass(frozen=True, slots=True)
class MarginItem:
    """One open position as the margin check sees it."""

    symbol: str
    quantity: Decimal
    mark: Decimal
    multiplier: Decimal
    unrealized: Decimal
    maintenance: Decimal
    lot: Decimal = _ONE

    @property
    def value(self) -> Decimal:
        return abs(self.quantity) * self.mark * self.multiplier


@dataclass(frozen=True, slots=True)
class MarginStatus:
    equity: Decimal
    maintenance_requirement: Decimal
    state: str  # "ok" | "warning" | "call"

    @property
    def ratio(self) -> Decimal | None:
        """``equity / maintenance requirement`` (``None`` when flat)."""
        if self.maintenance_requirement == 0:
            return None
        return self.equity / self.maintenance_requirement


@dataclass(frozen=True, slots=True)
class MarginRequest:
    """A forced order the engine is about to send (strategies may amend the list)."""

    symbol: str
    side: Side
    quantity: Decimal
    reason: str = "margin call"


@dataclass(frozen=True, slots=True)
class MarginEvent:
    """One margin-state record: ``kind`` is ``warning``, ``call``, ``liquidation`` (orders
    sent), ``deficit`` (equity exhausted) or ``unmet`` (a call that sent no order)."""

    ts_ns: int
    kind: str
    equity: Decimal
    requirement: Decimal
    detail: str = ""


def assess(policy: MarginPolicy, equity: Decimal, items: Sequence[MarginItem]) -> MarginStatus:
    requirement = sum((i.maintenance * i.value for i in items), _ZERO)
    if not items:
        return MarginStatus(equity, _ZERO, "ok")
    if equity <= requirement or equity <= 0:
        return MarginStatus(equity, requirement, "call")
    if equity <= requirement * (_ONE + policy.warn):
        return MarginStatus(equity, requirement, "warning")
    return MarginStatus(equity, requirement, "ok")


def _round_up(quantity: Decimal, lot: Decimal, cap: Decimal, past: bool) -> Decimal:
    """Whole lots covering ``quantity`` (``past``: more than it), at most ``cap``."""
    rounded = (quantity / lot).to_integral_value(rounding=ROUND_CEILING) * lot
    return min(rounded + lot if past and rounded == quantity else rounded, cap)


def plan_liquidation(
    policy: MarginPolicy, equity: Decimal, items: Sequence[MarginItem]
) -> list[MarginRequest]:
    """Forced orders restoring ``equity >= (1 + buffer) * MR'`` at the marks, the liquidation fee
    included (all positions when equity is not positive)."""
    live = [i for i in items if i.quantity != 0]
    requirement = sum((i.maintenance * i.value for i in live), _ZERO)
    if not live:
        return []
    out: list[MarginRequest] = []

    def request(item: MarginItem, quantity: Decimal) -> None:
        if quantity > 0:
            side = Side.SELL if item.quantity > 0 else Side.BUY
            out.append(MarginRequest(item.symbol, side, quantity))

    if equity <= 0:
        for item in sorted(live, key=lambda i: i.symbol):
            request(item, abs(item.quantity))
        return out
    target = _ONE + policy.buffer
    shortfall = target * requirement - equity
    past = policy.buffer == 0  # equity equal to the requirement is still a call
    if shortfall < 0 or (shortfall == 0 and not past):
        return []

    def relief(item: MarginItem) -> Decimal:  # of the shortfall, per unit closed
        rate = target * item.maintenance - policy.liquidation_fee_rate
        return rate * item.mark * item.multiplier

    if policy.order == "pro_rata":
        whole = sum((relief(i) * abs(i.quantity) for i in live), _ZERO)
        fraction = min(_ONE, shortfall / whole) if whole > 0 else _ONE
        for item in sorted(live, key=lambda i: i.symbol):
            held = abs(item.quantity)
            request(item, _round_up(held * fraction, item.lot, held, past))
        return out
    if policy.order == "largest_loss":
        ranked = sorted(live, key=lambda i: (i.unrealized, i.symbol))
    else:
        ranked = sorted(live, key=lambda i: (-i.value, i.symbol))
    for item in ranked:
        per_unit = relief(item)
        if per_unit <= 0:
            continue
        quantity = _round_up(shortfall / per_unit, item.lot, abs(item.quantity), past)
        request(item, quantity)
        shortfall -= quantity * per_unit
        if shortfall < 0 or (shortfall == 0 and not past):
            return out
    for item in ranked:  # closing part of these costs more than it frees
        if item.maintenance > 0 and relief(item) <= 0:
            request(item, abs(item.quantity))
    return out
