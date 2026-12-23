"""Generic exit rules applied to every entry of any bar strategy.

:class:`ExitStrategy` wraps a strategy and, whenever a fill *increases* the absolute position
(an entry, or the part of a fill that flips the position), places protective exits for the added
quantity through the ordinary order API: a stop (``stop_loss_pct``), a take-profit limit
(``take_profit_pct``), a trailing stop (``trailing_pct``, optionally starting at
``trailing_activation_pct``) and a market time stop (``time_stop_bars``).  The exits are
reduce-only and form an OUO group, so they behave exactly like a hand-written
``ctx.stop`` / ``ctx.order(limit=...)`` / ``ctx.ouo`` sequence in ``on_fill`` and obey the same
bar semantics (gap rule, intrabar policy, settlement waits).  ``breakeven_after_pct`` moves the
stop to the entry price once the close is that far in profit.  When the position returns to
zero any exits still open are cancelled.  Percentages are fractions (``0.05`` = 5%) of the entry
fill price.

Limits: the exits follow fills, not the strategy's intent, so a strategy that scales in gets one
exit set per fill; exits are sized to the quantity added and are not re-sized when the strategy
later reduces the position by hand (they are reduce-only, so they can never flip it).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from vietquant.backtest.orders import stop_level
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Fill, Side, Trail, TrailKind

_ZERO = Decimal(0)
_ONE = Decimal(1)
_BPS = Decimal(10_000)


def _fraction(value: object, name: str, *, upper: Decimal | None) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float | str | Decimal):
        raise ValueError(f"{name} must be a number")
    try:
        out = Decimal(str(value))
    except Exception:
        raise ValueError(f"{name} must be a number") from None
    if not out.is_finite() or out <= 0 or (upper is not None and out >= upper):
        bound = "positive" if upper is None else f"in (0, {upper})"
        raise ValueError(f"{name} must be {bound}")
    return out


@dataclass(frozen=True, slots=True)
class ExitRules:
    stop_loss_pct: Decimal | None = None
    take_profit_pct: Decimal | None = None
    trailing_pct: Decimal | None = None
    trailing_activation_pct: Decimal | None = None
    time_stop_bars: int | None = None
    breakeven_after_pct: Decimal | None = None

    def __post_init__(self) -> None:
        if (
            self.stop_loss_pct is None
            and self.take_profit_pct is None
            and self.trailing_pct is None
            and self.time_stop_bars is None
        ):
            raise ValueError(
                "exits needs at least one of stop_loss_pct, take_profit_pct, trailing_pct, "
                "time_stop_bars"
            )
        if self.trailing_activation_pct is not None and self.trailing_pct is None:
            raise ValueError("trailing_activation_pct needs trailing_pct")
        if self.breakeven_after_pct is not None and self.stop_loss_pct is None:
            raise ValueError("breakeven_after_pct needs stop_loss_pct")
        bars = self.time_stop_bars
        if bars is not None and (isinstance(bars, bool) or not isinstance(bars, int) or bars < 1):
            raise ValueError("time_stop_bars must be a positive integer")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> ExitRules:
        """Parse the ``exits`` block; unknown keys and bad values raise ``ValueError``."""
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"exits has unknown keys {unknown}; allowed: {sorted(known)}")
        return cls(
            stop_loss_pct=_fraction(data.get("stop_loss_pct"), "stop_loss_pct", upper=_ONE),
            take_profit_pct=_fraction(data.get("take_profit_pct"), "take_profit_pct", upper=None),
            trailing_pct=_fraction(data.get("trailing_pct"), "trailing_pct", upper=_ONE),
            trailing_activation_pct=_fraction(
                data.get("trailing_activation_pct"), "trailing_activation_pct", upper=None
            ),
            time_stop_bars=data.get("time_stop_bars"),
            breakeven_after_pct=_fraction(
                data.get("breakeven_after_pct"), "breakeven_after_pct", upper=None
            ),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            k: None if getattr(self, k) is None else str(getattr(self, k))
            for k in self.__dataclass_fields__
            if getattr(self, k) is not None
        }


@dataclass(slots=True)
class _Entry:
    symbol: str
    long: bool
    price: Decimal
    ids: list[int]
    stop_id: int | None
    breakeven_done: bool = False


class ExitStrategy(Strategy):
    """``inner`` plus the exit rules (see the module docstring)."""

    def __init__(self, inner: Strategy, rules: ExitRules) -> None:
        super().__init__(**inner.params, exits=rules.as_dict())
        self.name = inner.name  # type: ignore[misc]
        self._inner = inner
        self._rules = rules
        self._entries: list[_Entry] = []

    def _vq_wrap_inner(self, ctx: Context) -> Context:
        # exits attach to every entry *fill* (``on_fill``), whichever callback placed the order,
        # so the inner strategy's schedule / consolidator callbacks need no special context
        return ctx

    def on_start(self, ctx: Context) -> None:
        self._entries = []
        self._inner.on_start(ctx)

    def on_bar(self, ctx: Context) -> None:
        self._breakeven(ctx)
        self._inner.on_bar(ctx)

    def on_end(self, ctx: Context) -> None:
        self._inner.on_end(ctx)

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        self._inner.on_fill(ctx, fill)
        after = ctx.portfolio.position(fill.symbol).quantity
        before = after - fill.signed_quantity
        if after == 0:
            self._cancel_all(ctx, fill.symbol)
            return
        if before == 0 or (before > 0) == (fill.signed_quantity > 0):
            added = fill.quantity
        elif (after > 0) != (before > 0):  # flipped: only the part beyond flat is new
            added = abs(after)
            self._cancel_all(ctx, fill.symbol)
        else:
            return  # a reduction
        self._protect(ctx, fill.symbol, after > 0, added, fill.price)

    # -- exits ---------------------------------------------------------------------

    def _protect(self, ctx: Context, symbol: str, long: bool, qty: Decimal, price: Decimal) -> None:
        rules = self._rules
        sign = _ONE if long else -_ONE
        exit_qty = -sign * qty
        ids: list[int] = []
        stop_id = None
        if rules.stop_loss_pct is not None:
            raw = price * (_ONE - sign * rules.stop_loss_pct)
            level = stop_level(Side.SELL if long else Side.BUY, raw, ctx.priced(symbol), price)
            if level > 0:  # a share at one tick has no price below it to stop at
                stop_id = ctx.stop(symbol, exit_qty, level, reduce_only=True, tag="exit:stop")
                ids.append(stop_id)
        if rules.take_profit_pct is not None:
            limit = price * (_ONE + sign * rules.take_profit_pct)
            ids.append(ctx.order(symbol, exit_qty, limit=limit, reduce_only=True, tag="exit:tp"))
        if rules.trailing_pct is not None:
            act = rules.trailing_activation_pct
            activation = None if act is None else price * (_ONE + sign * act)
            trail = Trail(TrailKind.BPS, rules.trailing_pct * _BPS, activation)
            ids.append(
                ctx.trailing_stop(symbol, exit_qty, trail, reduce_only=True, tag="exit:trail")
            )
        if rules.time_stop_bars is not None:
            ids.append(ctx.exit_after(symbol, exit_qty, rules.time_stop_bars, tag="exit:time"))
        # a leg the venue refused at once (no native stop on HOSE with emulation off) is not
        # open: keep the others protecting, link only the survivors, never raise
        open_ids = {o.id for o in ctx.open_orders()}
        live = [i for i in ids if i and i in open_ids]
        if stop_id not in open_ids:
            stop_id = None
        if len(live) > 1:
            ctx.ouo(*live)
        if live:
            self._entries.append(_Entry(symbol, long, price, live, stop_id or None))

    def _cancel_all(self, ctx: Context, symbol: str) -> None:
        kept = []
        for entry in self._entries:
            if entry.symbol == symbol:
                for order_id in entry.ids:
                    ctx.cancel(order_id)
            else:
                kept.append(entry)
        self._entries = kept

    def _breakeven(self, ctx: Context) -> None:
        pct = self._rules.breakeven_after_pct
        if pct is None or not self._entries:
            return
        open_ids = {o.id for o in ctx.open_orders()}
        kept = []
        for entry in self._entries:
            if entry.stop_id not in open_ids:
                continue
            kept.append(entry)
            if entry.breakeven_done:
                continue
            close = ctx.price(entry.symbol)
            if close is None:
                continue
            sign = _ONE if entry.long else -_ONE
            if (close - entry.price) * sign >= entry.price * pct:
                assert entry.stop_id is not None
                ctx.modify(entry.stop_id, trigger=entry.price)
                entry.breakeven_done = True
        self._entries = kept
