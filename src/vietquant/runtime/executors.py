"""Executors on the runtime: the same state machines as the bar engine, on any venue.

:class:`RuntimeExecutorStrategy` is a runtime ``Strategy`` that hosts an
:class:`~vietquant.backtest.executors.ExecutorOrchestrator`.  Its :class:`RuntimePort` sends orders
with ``Strategy.submit(..., spec=OrderSpec(...))`` (stop, stop-limit, market-if-touched, trailing
stop, at-close, reduce-only, OUO links), so the position / DCA / grid executors of
:mod:`vietquant.backtest.executors` run unchanged on the simulated, paper and live venues and
every risk and venue rule still applies.  Fed with the same bars they produce the same orders and
fills as in the bar engine (``tests/test_executors_parity.py``).

Runtime-only executors
----------------------
* :class:`TwapExecutorWrapper` wraps the existing :class:`~vietquant.runtime.strategy.TwapExecutor`
  strategy (timer-driven slices) so a TWAP shows up in the same report as the other executors.
* :class:`ArbitrageExecutor` buys on one instrument and sells on another when the quoted edge,
  net of both venues' fees, beats ``min_profitability`` (two immediate-or-cancel limit orders at
  the touch, then a market hedge of any imbalance).
* :class:`XemmExecutor` quotes a post-only maker order on one instrument at a price that leaves
  ``target_profitability`` after hedging on another and hedges every fill with a market order.

Two instruments can live on two *venues* (``"HOSE:AAA"`` and ``"HNX:AAA"``, ``"BINANCE:BTCUSDT"``
and ``"OKX:BTCUSDT"``) when one simulated venue is given the rules of both, which is how a backtest
or paper session runs.  The runtime has a single ``Venue`` per node (``BrokerVenue`` forwards to
one broker), so live cross-broker arbitrage needs a routing venue that does not exist yet; the
executors only need ``instrument -> rules``, orders and quotes.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from vietquant.backtest.executors import (
    CloseType,
    ControllerView,
    ExecFill,
    Executor,
    ExecutorOrchestrator,
    Handle,
    Status,
    as_controllers,
    board_quantity,
)
from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import ContingencyKind, Side, Trail
from vietquant.markets.base import MarketRules
from vietquant.runtime.events import (
    BarEvent,
    FillEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    TradeTick,
)
from vietquant.runtime.strategy import Strategy, TwapExecutor, to_decimal

_ZERO = Decimal(0)
_ONE = Decimal(1)
_BPS = Decimal(10_000)
_MAX_REFUSALS = 5

_WIRE = {
    "market": "market",
    "limit": "limit",
    "stop": "STOP",
    "stop_limit": "STOP_LIMIT",
    "mit": "MIT",
    "trailing_stop": "TRAILING_STOP",
    "atc": "ATC",
}
_ENDED = {
    OrderState.REJECTED: "rejected",
    OrderState.CANCELED: "canceled",
    OrderState.EXPIRED: "expired",
    OrderState.FILLED: "filled",
}


class RuntimePort:
    """:class:`~vietquant.backtest.executors.ExecutorPort` on a runtime strategy.  Order handles
    are client order ids; instruments are the runtime's ``VENUE:SYMBOL`` ids."""

    def __init__(self, strategy: RuntimeExecutorStrategy) -> None:
        self.strategy = strategy
        self.last_error = ""
        self._groups = 0

    @property
    def ts_ns(self) -> int:
        return self.strategy.clock.now_ns

    def price(self, symbol: str) -> Decimal | None:
        return self.strategy.cache.price(symbol)

    def quote(self, symbol: str) -> QuoteTick | None:
        return self.strategy.cache.quote(symbol)

    def is_fresh(self, symbol: str) -> bool:
        return symbol in self.strategy._fresh

    def position(self, symbol: str) -> Decimal:
        return self.strategy.portfolio.quantity(symbol)

    def multiplier(self, symbol: str) -> Decimal:
        return self.rules(symbol).multiplier

    def rules(self, symbol: str) -> MarketRules:
        return self.strategy.rules(symbol)

    def round_price(self, symbol: str, price: Decimal, side: Side) -> Decimal:
        return self.rules(symbol).ticks.round(price, side)

    def round_quantity(self, symbol: str, quantity: Decimal) -> Decimal:
        rules = self.rules(symbol)
        return board_quantity(quantity, _ONE, rules.lot_size, rules.odd_lot_allowed)

    def submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        kind: str,
        *,
        limit: Decimal | None = None,
        trigger: Decimal | None = None,
        trail: Trail | None = None,
        reduce_only: bool = False,
        post_only: bool = False,
        tif: str = "gtc",
        tag: str = "",
    ) -> str | None:
        spec = OrderSpec(
            trigger_price=trigger, trail=trail, post_only=post_only, reduce_only=reduce_only
        )
        try:
            cid = self.strategy.submit(
                symbol,
                side,
                quantity,
                _WIRE[kind],
                limit,
                tif,
                tags={"tag": tag} if tag else None,
                spec=None if spec.is_default else spec,
            )
        except (ValueError, TypeError) as exc:
            self.last_error = str(exc)
            return None
        return cid

    def cancel(self, handle: str) -> None:
        if handle not in self.strategy._ended:
            self.strategy.cancel(handle)

    def modify(
        self,
        handle: str,
        *,
        price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger: Decimal | None = None,
    ) -> bool:
        if handle in self.strategy._ended:
            return False
        return self.strategy.modify(handle, price=price, quantity=quantity, trigger=trigger)

    def link(self, kind: str, handles: Sequence[str]) -> None:
        self._groups += 1
        self.strategy.host.link_orders(
            self.strategy.id,
            ContingencyKind(kind),
            list(handles),
            f"{self.strategy.id}-X{self._groups}",
        )

    def is_open(self, handle: str) -> bool:
        return handle not in self.strategy._ended


class RuntimeExecutorStrategy(Strategy):
    """Runtime strategy that runs executors for its controllers.

    ``instruments`` are every ``VENUE:SYMBOL`` the executors trade (their bars / quotes are
    subscribed).  Executors update on each bar and tick event; the controllers run once per
    timestamp (``on_instant``) after the executors, as the bar engine runs them per bar.  Create
    executors from a controller (:class:`~vietquant.backtest.executors.CreateExecutor`) or by
    hand with :meth:`start`.  ``orchestrator.report()`` is the table.
    """

    name = "executors"

    def __init__(
        self,
        strategy_id: str | None = None,
        instruments: Sequence[str] = (),
        *,
        controllers: Any = None,
        history_limit: int = 1000,
    ) -> None:
        super().__init__(strategy_id, instruments)
        self.controllers = as_controllers(controllers)
        self.orchestrator = ExecutorOrchestrator()
        self.port = RuntimePort(self)
        self._fresh: frozenset[str] = frozenset()
        self._ended: dict[str, str] = {}
        self._early: dict[str, OrderEvent] = {}
        self._early_fills: dict[str, list[ExecFill]] = {}
        self._bars: dict[str, deque[BarEvent]] = {}
        self._history_limit = history_limit

    # -- API ------------------------------------------------------------------------------

    def start(self, config: Any, *, controller: str = "") -> Executor:
        """Start an executor now (from a handler, ``on_start`` or hand-written code)."""
        executor = self.orchestrator.create(self.port, config, controller=controller)
        self._drain()
        return executor

    def history(self, symbol: str, n: int, field: str = "close") -> list[Decimal]:
        bars = self._bars.get(symbol, ())
        return [getattr(b, field) for b in list(bars)[-n:]]

    # -- events ---------------------------------------------------------------------------

    def on_bar(self, event: BarEvent) -> None:
        self._bars.setdefault(event.instrument, deque(maxlen=self._history_limit)).append(event)
        self._fresh = frozenset((event.instrument,))
        self.orchestrator.update(self.port)
        self._fresh = frozenset()
        self._drain()

    def on_trade(self, event: TradeTick) -> None:
        self.orchestrator.update(self.port, tick=True)
        self._drain()

    def on_quote(self, event: QuoteTick) -> None:
        self.orchestrator.update(self.port, tick=True)
        self._drain()

    def on_instant(self, ts_ns: int) -> None:
        for controller in self.controllers:
            view = ControllerView(
                self.port,
                self.orchestrator,
                controller.id,
                self.history,
                self.instruments,
            )
            self.orchestrator.apply(self.port, controller.update(view) or (), controller.id)
        self._drain()

    def on_order(self, event: OrderEvent) -> None:
        ended = _ENDED.get(event.state)
        if ended is None:
            return
        self._ended[event.client_order_id] = ended
        self._early[event.client_order_id] = event  # submit() may not have returned yet
        self._drain()

    def on_fill(self, event: FillEvent) -> None:
        fill = ExecFill(
            event.instrument, event.side, event.quantity, event.price, event.fee, event.ts_init
        )
        if not self.orchestrator.on_fill(self.port, event.client_order_id, fill):
            # a venue may fill inside ``submit``, before the executor knows the order id
            self._early_fills.setdefault(event.client_order_id, []).append(fill)
        self._drain()

    def on_stop(self) -> None:
        self.orchestrator.update(self.port, tick=True)

    def _drain(self) -> None:
        """Hand fills and terminal order events that arrived before ``submit`` returned the order
        id (a market order can fill, a bad one be rejected, inside ``submit``) to their owner."""
        known = {h for e in self.orchestrator.executors.values() for h in e.orders}
        for cid in [c for c in self._early_fills if c in known]:
            for fill in self._early_fills.pop(cid):
                self.orchestrator.on_fill(self.port, cid, fill)
        for cid in [c for c in self._early if c in known]:
            event = self._early.pop(cid)
            self.orchestrator.on_order(self.port, cid, self._ended[cid], event.reason or "")


# --------------------------------------------------------------------------- TWAP wrapper


class _RecordingTwap(TwapExecutor):
    """The stock TWAP strategy, plus a record of its fill events."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.fill_events: list[FillEvent] = []

    def on_fill(self, event: FillEvent) -> None:
        super().on_fill(event)
        self.fill_events.append(event)


class TwapConfig:
    """Parameters of :class:`TwapExecutorWrapper` (those of the runtime ``TwapExecutor``)."""

    def __init__(
        self,
        symbol: str,
        side: Side | str,
        quantity: Decimal | int | str,
        *,
        duration_s: float = 60.0,
        slices: int = 10,
        order_type: str = "market",
        limit_offset_bps: Decimal | int | str = 0,
        tif: str = "day",
    ) -> None:
        from vietquant.backtest.executors import _side

        self.symbol = symbol
        self.side = _side(side)
        self.quantity = to_decimal(quantity, "quantity")
        if not self.quantity > 0:
            raise ValueError("quantity must be positive")
        self.duration_s = duration_s
        self.slices = slices
        self.order_type = order_type
        self.limit_offset_bps = to_decimal(limit_offset_bps, "limit_offset_bps")
        self.tif = tif


class TwapExecutorWrapper(Executor):
    """A TWAP run as an executor: the runtime's :class:`TwapExecutor` strategy does the slicing
    and the timers, this wrapper adds executor status, fills, average price and the report row.

    The child strategy is attached to the same runtime when the executor starts.  PnL is the
    execution cost against the arrival price (price when started): ``realized_pnl`` is
    ``-(avg - arrival) * qty`` for a buy.  Status refreshes on market events and at the end of
    the run.  It ends ``COMPLETED`` one slice interval after the last slice was sent, cancelling
    whatever is still resting."""

    kind = "twap"

    def __init__(self, config: TwapConfig, executor_id: str = "", controller_id: str = "") -> None:
        super().__init__(config, executor_id, controller_id)
        self._child: _RecordingTwap | None = None
        self._seen = 0
        self.arrival: Decimal | None = None
        self._done_at: int | None = None

    def _reject_reason(self, port: Any, rules: MarketRules | None) -> str | None:
        if (
            self.side is Side.SELL
            and rules is not None
            and not rules.allow_short
            and port.position(self.symbol) < self.config.quantity
        ):
            return f"short selling not allowed on {rules.id}"
        return None

    def _start(self, port: Any) -> None:
        cfg: TwapConfig = self.config
        strategy: RuntimeExecutorStrategy = port.strategy
        try:
            child = _RecordingTwap(
                f"{strategy.id}/{self.id}",
                instrument=cfg.symbol,
                side=cfg.side.value,
                quantity=cfg.quantity,
                duration_s=cfg.duration_s,
                slices=cfg.slices,
                order_type=cfg.order_type,
                limit_offset_bps=cfg.limit_offset_bps,
                tif=cfg.tif,
            )
        except (ValueError, TypeError) as exc:
            self._fail(port, str(exc))
            return
        child._attach(strategy.host)
        child.on_start()
        self._child = child
        self.arrival = port.price(cfg.symbol)

    def _sync(self, port: Any) -> None:
        child = self._child
        if child is None:
            return
        for event in child.fill_events[self._seen :]:
            self.orders.setdefault(event.client_order_id, "slice")
            self.on_fill(
                port,
                event.client_order_id,
                ExecFill(
                    event.instrument,
                    event.side,
                    event.quantity,
                    event.price,
                    event.fee,
                    event.ts_init,
                ),
            )
        self._seen = len(child.fill_events)

    def _update(self, port: Any) -> None:
        self._sync(port)
        child = self._child
        if child is None or not child.done:
            return
        now = port.ts_ns
        if self._done_at is None:
            self._done_at = now
        if now - self._done_at >= child._interval_ns or child.filled >= child.sent:
            self._finish(port)

    def _finish(self, port: Any) -> None:
        child = self._child
        assert child is not None
        if child.filled < self.config.quantity:
            self.warnings.append(f"filled {child.filled} of {self.config.quantity}")
        child.cancel_all()
        self._terminate(port, CloseType.COMPLETED)

    def _filled(self, port: Any, role: str, handle: Any, fill: ExecFill, entering: bool) -> None:
        if self.arrival is not None:
            sign = 1 if self.side is Side.BUY else -1
            self.realized += (self.arrival - fill.price) * fill.quantity * sign * self._multiplier
        return None

    def stop(self, port: Any, close_type: CloseType = CloseType.EARLY_STOP) -> None:
        if self.status in (Status.TERMINATED, Status.NOT_STARTED):
            return super().stop(port, close_type)
        child = self._child
        if child is not None:
            child.done = True
            child.cancel_timer("slice")
            child.cancel_all()
        self._sync(port)
        self._terminate(port, close_type)

    def on_fill(self, port: Any, handle: Any, fill: ExecFill) -> bool:  # type: ignore[override]
        # a TWAP is not a position: keep the average fill price, book the cost vs arrival
        role = self.orders.get(handle)
        if role is None:
            return False
        self._filled_handles.add(handle)
        self.fills.append((role, fill))
        self.fees += fill.fee
        total = self.held + fill.quantity
        self.avg_entry = (self.avg_entry * self.held + fill.price * fill.quantity) / total
        self.held = total
        if self.opened_ts is None:
            self.opened_ts = fill.ts_ns
        self._filled(port, role, handle, fill, True)
        return True

    def row(self, price: Decimal | None = None) -> dict[str, object]:
        out = super().row(price)
        out["unrealized_pnl"] = _ZERO  # an execution has no open PnL
        child = self._child
        out["detail"] = (
            ""
            if child is None
            else f"sent={child.sent} filled={child.filled} arrival={self.arrival}"
        )
        return out


# --------------------------------------------------------------------------- arbitrage / XEMM


def _fee_rates(rules: MarketRules) -> tuple[Decimal, Decimal]:
    """``(buy, sell)`` proportional cost of a trade on ``rules`` (commission, plus sell tax)."""
    commission = rules.fees.commission_bps / _BPS
    return commission, commission + rules.fees.sell_tax_bps / _BPS


class ArbitrageConfig:
    """Buy ``buy_symbol`` and sell ``sell_symbol`` (the same asset on two venues, or an
    ETF-versus-future pair) for ``quantity`` when the quoted edge net of fees reaches
    ``min_profitability`` (a fraction of the buy cost).  ``symbol`` / ``side`` describe the buy leg
    for the report."""

    def __init__(
        self,
        buy_symbol: str,
        sell_symbol: str,
        quantity: Decimal | int | str,
        *,
        min_profitability: Decimal | int | str = "0.001",
    ) -> None:
        if buy_symbol == sell_symbol:
            raise ValueError("an arbitrage needs two different instruments")
        self.buy_symbol = buy_symbol
        self.sell_symbol = sell_symbol
        self.symbol = buy_symbol
        self.side = Side.BUY
        self.quantity = to_decimal(quantity, "quantity")
        self.min_profitability = to_decimal(min_profitability, "min_profitability")
        if not self.quantity > 0:
            raise ValueError("quantity must be positive")


def _sell_leg_reason(port: Any, symbol: str, quantity: Decimal) -> str | None:
    rules = port.rules(symbol)
    if rules is not None and not rules.allow_short and port.position(symbol) < quantity:
        return f"short selling not allowed on {rules.id}"
    return None


class ArbitrageExecutor(Executor):
    """Cross-instrument arbitrage with a net-of-cost trigger (Hummingbot's ArbitrageExecutor).

    Waits for quotes on both instruments; when ``(bid_sell (1 - sell cost) - ask_buy (1 + buy
    cost)) / (ask_buy (1 + buy cost)) >= min_profitability`` it sends immediate-or-cancel limit
    orders at the touch on both (size capped by the quoted sizes and rounded to lots) and, once
    both ended, hedges any imbalance with a market order on the lagging leg.  Ends ``COMPLETED``;
    the realised PnL is sell proceeds minus buy cost minus fees.  A sell leg on a venue that bans
    short selling needs the inventory already held (the executor is rejected otherwise)."""

    kind = "arbitrage"

    def __init__(
        self, config: ArbitrageConfig, executor_id: str = "", controller_id: str = ""
    ) -> None:
        super().__init__(config, executor_id, controller_id)
        self._phase = "watch"
        self._legs: dict[str, Any] = {}
        self._hedge: Any = None
        self.edge: Decimal | None = None

    def _reject_reason(self, port: Any, rules: MarketRules | None) -> str | None:
        return _sell_leg_reason(port, self.config.sell_symbol, self.config.quantity)

    def _start(self, port: Any) -> None:
        self._update(port)

    def _edge(self, port: Any) -> tuple[Decimal, Decimal, Decimal, Decimal] | None:
        cfg: ArbitrageConfig = self.config
        qb, qs = port.quote(cfg.buy_symbol), port.quote(cfg.sell_symbol)
        if qb is None or qs is None or not qb.ask or not qs.bid:
            return None
        fee_buy, _ = _fee_rates(port.rules(cfg.buy_symbol))
        _, fee_sell = _fee_rates(port.rules(cfg.sell_symbol))
        cost = qb.ask * (_ONE + fee_buy)
        self.edge = (qs.bid * (_ONE - fee_sell) - cost) / cost
        return qb.ask, qs.bid, qb.ask_size, qs.bid_size

    def _update(self, port: Any) -> None:
        if self._phase != "watch":
            self._progress(port)
            return
        cfg: ArbitrageConfig = self.config
        quotes = self._edge(port)
        if quotes is None or self.edge is None or self.edge < cfg.min_profitability:
            return
        ask, bid, ask_size, bid_size = quotes
        size = cfg.quantity
        for cap in (ask_size, bid_size):
            if cap and cap > 0:
                size = min(size, cap)
        lot = max(port.rules(cfg.buy_symbol).lot_size, port.rules(cfg.sell_symbol).lot_size)
        size = (size // lot) * lot
        if size <= 0:
            return
        self._phase = "legs"
        self._legs["buy"] = self._send(
            port, "buy_leg", Side.BUY, size, "limit", symbol=cfg.buy_symbol, limit=ask, tif="ioc"
        )
        self._legs["sell"] = self._send(
            port, "sell_leg", Side.SELL, size, "limit", symbol=cfg.sell_symbol, limit=bid, tif="ioc"
        )
        self._progress(port)

    def _bought(self) -> Decimal:
        return sum(
            (
                f.quantity
                for r, f in self.fills
                if r in ("buy_leg",) or (r == "hedge" and f.side is Side.BUY)
            ),
            _ZERO,
        )

    def _sold(self) -> Decimal:
        return sum(
            (
                f.quantity
                for r, f in self.fills
                if r in ("sell_leg",) or (r == "hedge" and f.side is Side.SELL)
            ),
            _ZERO,
        )

    def _progress(self, port: Any) -> None:
        if self.status is not Status.RUNNING:
            return
        if self._phase == "legs":
            if any(h is not None and h in self._live for h in self._legs.values()):
                return
            gap = self._bought() - self._sold()
            if gap == 0:
                self._terminate(port, CloseType.COMPLETED)
                return
            cfg: ArbitrageConfig = self.config
            self._phase = "hedge"
            side, symbol = (Side.SELL, cfg.sell_symbol) if gap > 0 else (Side.BUY, cfg.buy_symbol)
            self._hedge = self._send(port, "hedge", side, abs(gap), "market", symbol=symbol)
            if self._hedge is None:
                self._fail(port, "unhedged leg: " + (port.last_error or "hedge not sent"))
        elif self._phase == "hedge" and (self._hedge is None or self._hedge not in self._live):
            if self._bought() != self._sold():
                self.warnings.append(f"unhedged imbalance {self._bought() - self._sold()}")
            self._terminate(port, CloseType.COMPLETED)

    def _filled(self, port: Any, role: str, handle: Any, fill: ExecFill, entering: bool) -> None:
        self._progress(port)

    def _ended(self, port: Any, role: str, handle: Any) -> None:
        self._progress(port)

    def _order_closed(self, port: Any, role: str, handle: Any, state: str, reason: str) -> None:
        self._progress(port)

    def stop(self, port: Any, close_type: CloseType = CloseType.EARLY_STOP) -> None:
        if self.status is Status.RUNNING:
            self._terminate(port, close_type)
        else:
            super().stop(port, close_type)


class XemmConfig:
    """Quote ``side`` on ``maker_symbol`` and hedge on ``taker_symbol`` (cross-exchange market
    making).  The maker price leaves ``target_profitability`` (fraction) after hedging at the
    taker's touch and fees; a resting quote is replaced when its profitability leaves
    ``[min_profitability, max_profitability]``."""

    def __init__(
        self,
        maker_symbol: str,
        taker_symbol: str,
        side: Side | str,
        quantity: Decimal | int | str,
        *,
        target_profitability: Decimal | int | str = "0.003",
        min_profitability: Decimal | int | str = "0.001",
        max_profitability: Decimal | int | str = "0.006",
    ) -> None:
        from vietquant.backtest.executors import _side

        if maker_symbol == taker_symbol:
            raise ValueError("XEMM needs two different instruments")
        self.maker_symbol = maker_symbol
        self.taker_symbol = taker_symbol
        self.symbol = maker_symbol
        self.side = _side(side)
        self.quantity = to_decimal(quantity, "quantity")
        self.target = to_decimal(target_profitability, "target_profitability")
        self.minimum = to_decimal(min_profitability, "min_profitability")
        self.maximum = to_decimal(max_profitability, "max_profitability")
        if not self.quantity > 0:
            raise ValueError("quantity must be positive")
        if not self.minimum <= self.target <= self.maximum:
            raise ValueError("need min_profitability <= target_profitability <= max_profitability")


class XemmExecutor(Executor):
    """Maker quote on one instrument, market hedge on another (Hummingbot's XEMMExecutor).

    For a maker **buy** the hedge is a sale at the taker's bid: the quote is
    ``bid (1 - sell cost) / ((1 + buy cost) (1 + target))`` rounded down to the tick (mirror for
    a maker sell).  Every maker fill is hedged at once with a market order of the same size on the
    taker instrument; the executor ends ``COMPLETED`` when the whole quantity is hedged."""

    kind = "xemm"

    def __init__(self, config: XemmConfig, executor_id: str = "", controller_id: str = "") -> None:
        super().__init__(config, executor_id, controller_id)
        self._maker: Any = None
        self._price: Decimal | None = None
        self.quotes_sent = 0
        self._maker_refusals = 0

    def _reject_reason(self, port: Any, rules: MarketRules | None) -> str | None:
        cfg: XemmConfig = self.config
        sells = cfg.maker_symbol if cfg.side is Side.SELL else cfg.taker_symbol
        return _sell_leg_reason(port, sells, cfg.quantity)

    def _start(self, port: Any) -> None:
        self._update(port)

    def _hedge_price(self, port: Any) -> Decimal | None:
        cfg: XemmConfig = self.config
        quote = port.quote(cfg.taker_symbol)
        if quote is None:
            return None
        return quote.bid if cfg.side is Side.BUY else quote.ask

    def _costs(self, port: Any) -> tuple[Decimal, Decimal]:
        cfg: XemmConfig = self.config
        maker_buy, maker_sell = _fee_rates(port.rules(cfg.maker_symbol))
        taker_buy, taker_sell = _fee_rates(port.rules(cfg.taker_symbol))
        return (maker_buy, taker_sell) if cfg.side is Side.BUY else (maker_sell, taker_buy)

    def _profitability(self, port: Any, price: Decimal, hedge: Decimal) -> Decimal:
        maker_cost, taker_cost = self._costs(port)
        if self.config.side is Side.BUY:
            return hedge * (_ONE - taker_cost) / (price * (_ONE + maker_cost)) - _ONE
        return price * (_ONE - maker_cost) / (hedge * (_ONE + taker_cost)) - _ONE

    def _quote_price(self, port: Any, hedge: Decimal) -> Decimal:
        """The maker price that leaves ``target`` after hedging, kept passive (a buy below the
        maker's ask, a sell above its bid) so a post-only quote is never refused for crossing."""
        cfg: XemmConfig = self.config
        maker_cost, taker_cost = self._costs(port)
        if cfg.side is Side.BUY:
            raw = hedge * (_ONE - taker_cost) / ((_ONE + maker_cost) * (_ONE + cfg.target))
        else:
            raw = hedge * (_ONE + taker_cost) * (_ONE + cfg.target) / (_ONE - maker_cost)
        price = port.round_price(cfg.maker_symbol, raw, cfg.side)
        quote = port.quote(cfg.maker_symbol)
        ticks = port.rules(cfg.maker_symbol).ticks
        if quote is not None:
            if cfg.side is Side.BUY and quote.ask:
                passive = port.round_price(
                    cfg.maker_symbol, quote.ask - ticks.tick(quote.ask), cfg.side
                )
                price = min(price, passive)
            elif cfg.side is Side.SELL and quote.bid:
                passive = port.round_price(
                    cfg.maker_symbol, quote.bid + ticks.tick(quote.bid), cfg.side
                )
                price = max(price, passive)
        return price

    def _update(self, port: Any) -> None:
        if self.status is not Status.RUNNING:
            return
        cfg: XemmConfig = self.config
        hedge = self._hedge_price(port)
        if hedge is None:
            return
        desired = self._quote_price(port, hedge)
        if self._maker is not None and self._maker in self._live:
            assert self._price is not None
            edge = self._profitability(port, self._price, hedge)
            if (edge < cfg.minimum or edge > cfg.maximum) and desired != self._price:
                self._cancel(port, self._maker)
                self._maker = None
            return
        left = port.round_quantity(cfg.maker_symbol, cfg.quantity - self._maker_filled())
        if left <= 0:
            return
        self._price = desired
        self._maker = self._send(
            port,
            "maker",
            cfg.side,
            left,
            "limit",
            symbol=cfg.maker_symbol,
            limit=desired,
            post_only=True,
        )
        self.quotes_sent += self._maker is not None

    def _order_closed(self, port: Any, role: str, handle: Handle, state: str, reason: str) -> None:
        if role == "maker" and state in ("rejected", "expired"):
            self._maker_refusals += 1
            if self._maker_refusals >= _MAX_REFUSALS:
                self._fail(port, f"maker quotes keep being refused: {reason or state}")

    def _maker_filled(self) -> Decimal:
        return sum((f.quantity for r, f in self.fills if r == "maker"), _ZERO)

    def _hedged(self) -> Decimal:
        return sum((f.quantity for r, f in self.fills if r == "hedge"), _ZERO)

    def _filled(self, port: Any, role: str, handle: Handle, fill: ExecFill, entering: bool) -> None:
        cfg: XemmConfig = self.config
        if role == "maker":
            self._send(
                port,
                "hedge",
                Side.SELL if cfg.side is Side.BUY else Side.BUY,
                fill.quantity,
                "market",
                symbol=cfg.taker_symbol,
            )
        elif role == "hedge" and self._hedged() >= cfg.quantity:
            self._terminate(port, CloseType.COMPLETED)

    def stop(self, port: Any, close_type: CloseType = CloseType.EARLY_STOP) -> None:
        if self.status is Status.RUNNING:
            self._cancel_all(port)
            if self._maker_filled() > self._hedged():
                self.warnings.append("stopped with an unhedged maker fill")
            self._terminate(port, close_type)
        else:
            super().stop(port, close_type)


__all__ = [
    "ArbitrageConfig",
    "ArbitrageExecutor",
    "RuntimeExecutorStrategy",
    "RuntimePort",
    "TwapConfig",
    "TwapExecutorWrapper",
    "XemmConfig",
    "XemmExecutor",
]
