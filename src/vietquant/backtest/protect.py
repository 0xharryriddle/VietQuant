"""``ProtectedStrategy``: run any bar-engine strategy under freqtrade-style protections.

The wrapper needs no engine change.  Each callback hands the inner strategy a
:class:`~vietquant.backtest.strategy.Context` whose order channel is wrapped: an entry (an order
that opens or adds to a position) submitted while a lock covers its symbol and side is dropped and
``Context.order`` returns ``0``; orders that reduce a position always pass; an order that crosses
through zero is clipped to the closing quantity when the opposite entry is locked.  Blocked orders
are kept in :attr:`ProtectedStrategy.blocked`.

Closed trades are rebuilt from the fills the engine reports
(:class:`~vietquant.runtime.protections.TradeTracker`);
the exit reason of a trade is the ``tag`` of the order that closed it, so a strategy marks stop
exits with ``ctx.order(..., tag="stop_loss")``.  The decision day and the fill day are
consistent: a lock created by a fill at bar ``t`` is in force for the ``on_bar`` call at ``t``.

Usage::

    strategy = ProtectedStrategy(
        SmaCrossover(),
        [{"method": "CooldownPeriod", "stop_duration": "2 bars"}],
        bar_ns=NS_PER_DAY,
    )
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from vietquant.backtest.orders import OrderSpec
from vietquant.backtest.strategy import Context, OrderSink, Strategy
from vietquant.core.domain import Fill, OrderType, Side, TimeInForce
from vietquant.runtime.protections import (
    ClosedTrade,
    Lock,
    Protection,
    ProtectionHook,
    ProtectionManager,
)


@dataclass(frozen=True, slots=True)
class BlockedOrder:
    """An entry the protections stopped."""

    ts_ns: int
    symbol: str
    quantity: Decimal  # signed
    reason: str


class _GuardSink:
    """Order channel wrapper: forwards everything, filters ``submit``."""

    def __init__(self, owner: ProtectedStrategy, sink: OrderSink, ctx: Context) -> None:
        self._owner = owner
        self._sink = sink
        self._ctx = ctx

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sink, name)

    def submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        limit_price: Decimal | None,
        tif: TimeInForce,
        tag: str,
        order_type: OrderType = OrderType.MARKET,
        spec: OrderSpec | None = None,
    ) -> int:
        owner, ctx = self._owner, self._ctx
        held = ctx.portfolio.position(symbol).quantity
        signed = quantity * side.sign
        link = None if spec is None else spec.contingency
        protective = spec is not None and (
            spec.reduce_only or (link is not None and link.parent_id is not None)
        )  # exits and bracket children never open exposure: their entry was checked
        reason = None if protective else owner.hook.check_order(symbol, signed, held, ctx.ts_ns)
        if reason is not None:
            closing = abs(held) if held != 0 and (held > 0) != (signed > 0) else Decimal(0)
            owner.blocked.append(BlockedOrder(ctx.ts_ns, symbol, signed, reason))
            if closing == 0:
                return 0
            quantity = closing  # keep the part that only reduces the position
        order_id = self._sink.submit(
            symbol, side, quantity, limit_price, tif, tag, order_type, spec
        )
        if order_id:
            owner._tags[order_id] = tag
        return order_id


class ProtectedStrategy(Strategy):
    """Wrap ``inner`` so entries are blocked while a protection lock is in force.

    ``protections`` is a list of protection objects or ``{"method": ...}`` specs, or a ready
    :class:`ProtectionManager` / :class:`ProtectionHook`.  ``bar_ns``, ``calendar`` and ``tz``
    resolve ``"N bars"`` and ``"N sessions"`` durations (see
    :mod:`vietquant.runtime.protections`).  State is reset in ``on_start``, so one instance can
    run several backtests."""

    name = "protected"

    def __init__(
        self,
        inner: Strategy,
        protections: Sequence[Protection | Mapping[str, Any]] | ProtectionManager | ProtectionHook,
        **env: Any,
    ) -> None:
        if not isinstance(inner, Strategy):
            raise ValueError("inner must be a Strategy")
        self.inner = inner
        self.hook = (
            protections
            if isinstance(protections, ProtectionHook)
            else ProtectionHook(protections, **env)
        )
        specs = [p.config() for p in self.hook.manager.protections]
        super().__init__(inner=inner.name, inner_params=inner.params, protections=specs)
        self.name = f"protected_{inner.name}"
        self.blocked: list[BlockedOrder] = []
        self._tags: dict[int, str] = {}
        self._last_close: dict[str, Decimal] = {}

    @property
    def manager(self) -> ProtectionManager:
        return self.hook.manager

    @property
    def locks(self) -> tuple[Lock, ...]:
        return self.hook.manager.locks

    @property
    def closed_trades(self) -> tuple[ClosedTrade, ...]:
        return self.hook.manager.trades

    def _wrap(self, ctx: Context) -> Context:
        return ctx.with_sink(_GuardSink(self, ctx.sink, ctx), owner=self.inner)  # type: ignore[arg-type]

    def _vq_wrap_inner(self, ctx: Context) -> Context:
        return self._wrap(ctx)

    def on_start(self, ctx: Context) -> None:
        self.hook.reset()
        self.blocked.clear()
        self._tags.clear()
        self._last_close.clear()
        self.inner.on_start(self._wrap(ctx))

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        instrument = ctx.instruments[fill.symbol]
        self.hook.on_fill(
            fill.symbol,
            fill.signed_quantity,
            fill.price,
            fill.ts_ns,
            fee=fill.fee,
            tag=self._tags.get(fill.order_id, ""),
            multiplier=instrument.multiplier,
        )
        self.inner.on_fill(self._wrap(ctx), fill)

    def on_bar(self, ctx: Context) -> None:
        data = ctx.data
        for symbol in ctx.symbols:
            bar = data.bar(symbol)
            if bar is None:
                continue
            self.hook.observe_bar(
                symbol,
                ctx.ts_ns,
                bar,
                self._last_close.get(symbol),
                ctx.priced(symbol).tick_at(bar.close),
            )
            self._last_close[symbol] = bar.close
        self.inner.on_bar(self._wrap(ctx))

    def on_end(self, ctx: Context) -> None:
        self.inner.on_end(self._wrap(ctx))
