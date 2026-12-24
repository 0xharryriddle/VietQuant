"""Executors on the runtime: the same state machines as the bar engine, on any venue.

:class:`RuntimeExecutorStrategy` is a runtime ``Strategy`` that hosts an
:class:`~vietquant.backtest.executors.ExecutorOrchestrator`.  Its :class:`RuntimePort` sends orders
with ``Strategy.submit(..., spec=OrderSpec(...))`` (stop, stop-limit, market-if-touched, trailing
stop, at-close, reduce-only, OUO links), so the position / DCA / grid executors of
:mod:`vietquant.backtest.executors` run unchanged on the simulated, paper and live venues and
every risk and venue rule still applies.  Fed with the same bars they produce the same orders and
fills as in the bar engine (``tests/test_executors_parity.py``).  On a broker that keeps no stop,
trailing or market-if-touched orders (``ProviderInfo.conditional_orders``) the executors watch
those exit levels themselves; executors are not restored after a restart, and
:meth:`RuntimeExecutorStrategy.on_start` logs every position the strategy's instruments hold.

On a broker the port asks the risk engine what an exit may send now
(:meth:`~vietquant.runtime.risk.RiskEngine.exit_room`) and when the session takes an order
(:meth:`~vietquant.runtime.risk.RiskEngine.opens_at`); a limit exit outside today's price band
waits for the next trading day's first session, a market order waits while the venue's status
says a call auction runs that the calendar does not know (the periodic auctions of a
restricted share), and a status with a new band, or one saying the instrument trades again,
wakes the executors of its instrument.  An executor that waits or retries sets ``wake_ns``; the
strategy keeps one clock alarm per executor at that time (``wake:<id>``) and logs the executor's
``notes`` (a wait once, a fifth refusal in a row as an error).  A broker that takes
day orders only (``ProviderInfo.time_in_force``) gets ``"day"`` where an executor asks for
``"gtc"``.  Where the broker has no market order for the instrument
(``ProviderInfo.limit_only``: UPCoM through SSI and DNSE) an executor's market order goes out as
a limit at the far end of today's price band (the floor to sell, the ceiling to buy, from
:meth:`~vietquant.runtime.risk.RiskEngine.band_edge`), logged as a warning: it can rest unfilled
in a locked market.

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

import dataclasses
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

from vietquant.backtest.algos import (
    AlgoStrategy,
    Iceberg,
    ParentReport,
    Pov,
    ScheduleAlgo,
    SpreadGated,
    Twap,
    Vwap,
)
from vietquant.backtest.executors import (
    _MAX_CLOSE_TRIES,
    CloseType,
    ControllerView,
    ExecFill,
    Executor,
    ExecutorOrchestrator,
    Handle,
    Status,
    _gap_ns,
    _next_session_ns,
    as_controllers,
)
from vietquant.backtest.orders import OrderSpec
from vietquant.backtest.strategy import Strategy as BarStrategy
from vietquant.core.domain import (
    NS_PER_SECOND,
    Bar,
    ContingencyKind,
    Side,
    TimeInForce,
    Trail,
    from_ns,
)
from vietquant.markets.base import MarketRules, board_quantity
from vietquant.runtime.events import (
    ORDER_ANSWERS,
    BarEvent,
    BookDelta,
    BookSnapshot,
    FillEvent,
    InstrumentStatus,
    OrderEvent,
    OrderState,
    QuoteTick,
    StatusEvent,
    TimerEvent,
    TradeTick,
    interval_ns,
)
from vietquant.runtime.risk import ExitRoom
from vietquant.runtime.strategy import Strategy, TwapExecutor, to_decimal

_ZERO = Decimal(0)
_ONE = Decimal(1)
_BPS = Decimal(10_000)
_MAX_REFUSALS = 5
_WAKE = "wake:"  # alarm name prefix of an executor's wake time
_FILLS = "fills:"  # alarm name prefix of an order end held back for its fills
# An order's end that the venue reported with more filled than the fills received so far is
# held back from its executor until they arrive; after this long a reconcile pass is asked for.
_FILL_WAIT_NS = 5 * NS_PER_SECOND
# ... and once a reconcile check ran after that request, or this long after the end came, the
# end goes to the executor with the fills booked so far.
_FILL_GIVE_UP_NS = 60 * NS_PER_SECOND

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


def _after(ts_event: int, ts_init: int, since_ns: int) -> bool:
    """Whether market data made at ``ts_event`` and received at ``ts_init`` is news after
    ``since_ns``: made at or after it and received after it."""
    return ts_event >= since_ns and ts_init > since_ns


def _sides(
    bid: Decimal | None, ask: Decimal | None
) -> tuple[Decimal | None, Decimal | None] | None:
    """The positive sides of a book, ``None`` when it has none or is crossed."""
    bid = bid if bid is not None and bid > 0 else None
    ask = ask if ask is not None and ask > 0 else None
    if (bid is None and ask is None) or (bid is not None and ask is not None and bid > ask):
        return None
    return bid, ask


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
        risk = self.strategy.host.risk  # type: ignore[attr-defined]
        market = kind == "market"
        at_band = market and not risk.venue_market_orders(symbol)
        if at_band:  # no market order at the broker: a limit at the far end of today's band
            limit = risk.band_edge(symbol, side)
            if limit is None:
                self.last_error = (
                    f"the broker of {symbol} takes no market orders and today's price band of "
                    f"{symbol} is not known (no status with a floor, ceiling or reference)"
                )
                return None
            kind = "limit"
        tifs = risk.venue_tifs(symbol)
        if tif == "gtc" and tifs and "gtc" not in tifs and "day" in tifs:
            tif = "day"  # a broker of day orders only: what expires at the close is sent again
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
        if self.strategy.host.oms.find(cid).refused_locally:  # type: ignore[attr-defined]
            # the risk engine refused it as it was sent: not open from now on (its end, a
            # rejection, reaches the executor as any other)
            self.strategy._ended[cid] = _ENDED[OrderState.REJECTED]
        price = self.price(symbol) if market else None
        if price is not None:
            self.strategy._market_price[cid] = price
        if at_band:
            end = "floor" if side is Side.SELL else "ceiling"
            self.strategy.log(
                f"{tag}: market {side.value} of {quantity} {symbol} sent as a {tif} limit at the "
                f"{end} {limit} (its broker takes no market orders there); a limit at the band "
                "can rest unfilled in a locked market",
                "warning",
            )
        return cid

    def cancel(self, handle: str) -> None:
        if handle not in self.strategy._ended and handle not in self.strategy._unbooked:
            self.strategy.cancel(handle)

    def modify(
        self,
        handle: str,
        *,
        price: Decimal | None = None,
        quantity: Decimal | None = None,
        trigger: Decimal | None = None,
    ) -> bool:
        if handle in self.strategy._ended or handle in self.strategy._unbooked:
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

    def enforces_reduce_only(self, symbol: str) -> bool:
        """What the runtime's risk engine knows of the venue (``ProviderInfo.reduce_only`` of a
        broker; simulated and paper venues enforce it)."""
        return self.strategy.host.risk.native_reduce_only(symbol)  # type: ignore[attr-defined]

    def holds_conditional(self, symbol: str, kind: str) -> bool:
        """What the runtime's risk engine knows of the venue (``ProviderInfo.conditional_orders``
        of a broker; simulated and paper venues hold or emulate every conditional order)."""
        return self.strategy.host.risk.venue_holds(symbol, _WIRE[kind])  # type: ignore[attr-defined]

    def bar(self, symbol: str) -> Bar | None:
        """The newest bar of ``symbol`` in the interval the executors use, stamped with the time
        it closed (its ``ts_event``)."""
        bars = self.strategy._bars.get(symbol)
        if not bars:
            return None
        last = bars[-1]
        return Bar(symbol, last.ts_event, last.open, last.high, last.low, last.close, last.volume)

    def tick(
        self, symbol: str, since_ns: int
    ) -> tuple[Decimal | None, Decimal | None, int, bool] | None:
        """``(bid, ask, made_ns, trade)`` of the newest of the last trade (as ``(price, price,
        made_ns, True)``), the quote and the top of the order book of ``symbol``, by exchange
        time then arrival, among those made (``ts_event``) at or after ``since_ns`` and received
        after it.  On a trade event of ``symbol`` it is that trade, whatever book came first.  A
        trade at no positive price, a side at no positive price and a crossed book are left
        out."""
        strategy = self.strategy
        cache = strategy.cache
        best: tuple[tuple[int, int], Decimal | None, Decimal | None, bool] | None = None
        event = strategy._trade_event
        if event is not None and event.instrument == symbol:
            if event.price > 0 and _after(event.ts_event, event.ts_init, since_ns):
                return event.price, event.price, event.ts_event, True
            return None
        trade = cache.trade(symbol)
        if (
            trade is not None
            and trade.price > 0
            and _after(trade.ts_event, trade.ts_init, since_ns)
        ):
            best = ((trade.ts_event, trade.ts_init), trade.price, trade.price, True)
        quote = cache.quote(symbol)
        if quote is not None and _after(quote.ts_event, quote.ts_init, since_ns):
            sides = _sides(quote.bid, quote.ask)
            stamp = (quote.ts_event, quote.ts_init)
            if sides is not None and (best is None or stamp > best[0]):
                best = (stamp, *sides, False)
        book = cache.book(symbol)
        seen = strategy._book_ns.get(symbol)
        if book is not None and seen is not None and _after(*seen, since_ns):
            bid, ask = book.best_bid(), book.best_ask()
            sides = _sides(None if bid is None else bid.price, None if ask is None else ask.price)
            if sides is not None and (best is None or seen > best[0]):
                best = (seen, *sides, False)
        return None if best is None else (best[1], best[2], best[0][0], best[3])

    def continuous(self, symbol: str, ts_ns: int) -> bool:
        return self.rules(symbol).calendar.book_matches_at(from_ns(ts_ns))

    def band(self, symbol: str) -> tuple[Decimal | None, Decimal | None]:
        risk = self.strategy.host.risk  # type: ignore[attr-defined]
        return risk.band_edge(symbol, Side.SELL), risk.band_edge(symbol, Side.BUY)

    def order_cap(self, symbol: str) -> Decimal | None:
        """The most of ``symbol`` one market order carries, rounded down to the lot
        (:meth:`~vietquant.runtime.risk.RiskEngine.order_cap`); ``None`` without a limit."""
        cap = self.strategy.host.risk.order_cap(symbol)  # type: ignore[attr-defined]
        return None if cap is None else self.round_quantity(symbol, cap)

    def exit_room(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        kind: str,
        replacing: str | None = None,
        price: Decimal | None = None,
    ) -> ExitRoom | None:
        """What the runtime's risk engine lets an exit send now (``None`` on a simulated or
        paper venue, which keeps an exit it cannot fill yet).  Nothing goes once the node is
        shutting down (level ``"error"``, as for the kill switch).  A limit exit whose ``price`` is
        outside today's price band (:meth:`~vietquant.runtime.risk.RiskEngine.band_edge`)
        waits for the first session of the next trading day, when a new band comes."""
        risk = self.strategy.host.risk  # type: ignore[attr-defined]
        room = risk.exit_room(symbol, side, quantity, _WIRE[kind], replacing or "", price)
        if room is not None and self.strategy.host.sends_closed:  # type: ignore[attr-defined]
            return ExitRoom(_ZERO, room.held, "the node is shutting down", None, "error")
        if room is None or room.quantity <= 0 or price is None or kind != "limit":
            return room
        why = self._outside_band(symbol, price)
        if why is None:
            return room
        ready = _next_session_ns(self.rules(symbol), self.ts_ns)
        return ExitRoom(_ZERO, room.held, f"{why}; it waits for the next session's band", ready)

    def _outside_band(self, symbol: str, price: Decimal) -> str | None:
        """Why a limit at ``price`` is outside today's price band of ``symbol``
        (:meth:`~vietquant.runtime.risk.RiskEngine.band_edge`), or ``None``."""
        risk = self.strategy.host.risk  # type: ignore[attr-defined]
        floor, ceiling = risk.band_edge(symbol, Side.SELL), risk.band_edge(symbol, Side.BUY)
        if floor is not None and price < floor:
            return f"its limit {price} is below today's floor {floor} of {symbol}"
        if ceiling is not None and price > ceiling:
            return f"its limit {price} is above today's ceiling {ceiling} of {symbol}"
        return None

    def last_trade(self, symbol: str, since_ns: int) -> Decimal | None:
        trade = self.strategy.cache.trade(symbol)
        if trade is None or trade.price <= 0:
            return None
        return trade.price if _after(trade.ts_event, trade.ts_init, since_ns) else None

    def is_day_order(self, handle: str) -> bool:
        order = self.strategy.host.oms.find(handle)  # type: ignore[attr-defined]
        return order is not None and order.time_in_force == "day"

    def nets(self, symbol: str) -> bool:
        return not self.strategy.host.oms.hedging  # type: ignore[attr-defined]

    def opens_at(self, symbol: str, kind: str, price: Decimal | None = None) -> int | None:
        """When the venue next takes a ``kind`` order, if the session takes none now (``None``
        on a simulated or paper venue, which keeps an order until it can work it).  A limit at
        a ``price`` outside today's price band waits for the first session of the next trading
        day, when a new band comes."""
        risk = self.strategy.host.risk  # type: ignore[attr-defined]
        ready = risk.opens_at(symbol, _WIRE[kind])
        if ready is not None or price is None or kind != "limit" or risk.holds_exits(symbol):
            return ready
        if self._outside_band(symbol, price) is None:
            return None
        return _next_session_ns(self.rules(symbol), self.ts_ns)


class RuntimeExecutorStrategy(Strategy):
    """Runtime strategy that runs executors for its controllers.

    ``instruments`` are every ``VENUE:SYMBOL`` the executors trade (their bars / quotes are
    subscribed).  Executors update on each bar and tick event; the controllers run once per
    timestamp (``on_instant``) after the executors, as the bar engine runs them per bar.  Create
    executors from a controller (:class:`~vietquant.backtest.executors.CreateExecutor`) or by
    hand with :meth:`start`.  ``orchestrator.report()`` is the table.

    Executors use the bars of one interval per instrument: the shortest seen so far (a shorter
    one replaces a longer one and starts the history again; bars of a longer one are left out
    and that is logged once).  An order's end that the venue reports with more filled than the
    fills received so far (order updates and executions travel on separate channels) reaches
    its executor only once those fills have: after ``_FILL_WAIT_NS`` without them a reconcile
    pass is asked for and an error logged, and the executor keeps waiting, so that no close or
    re-sent entry is sized from the smaller quantity, until that pass has run or
    ``_FILL_GIVE_UP_NS`` has passed; then the end goes to the executor with the fills booked,
    and it closes what the ledger holds (a fill that comes later still reaches it).

    When the kill switch is re-armed, every executor that waits for an alarm looks again at
    once: an exit, a close or a hedge the switch held back goes out.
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
        self._unbooked: dict[str, OrderEvent] = {}  # ends held back for their fills
        # reconcile checks done when the fills of a held end were found late (-1: none can run)
        self._asked: dict[str, int] = {}
        # fills counted when a held end was given up, by order, until the venue's own arrive
        self._assumed: dict[str, Decimal] = {}
        self._market_price: dict[str, Decimal] = {}  # the last price when a market order went out
        self._killed = False  # the kill switch was armed at the last event
        self._bars: dict[str, deque[BarEvent]] = {}
        self._interval: dict[str, str] = {}  # the bar interval the executors use, by instrument
        self._left_out: set[tuple[str, str]] = set()  # (instrument, interval) not used, logged
        self._book_ns: dict[str, tuple[int, int]] = {}  # (ts_event, ts_init) of the last book
        self._trade_event: TradeTick | None = None  # the trade being handled
        self._history_limit = history_limit
        self._failures_logged: set[str] = set()
        self._wakes: dict[str, int] = {}  # executor id -> the alarm set for it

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

    def on_start(self) -> None:
        """Warn about every position held at start in the strategy's instruments: executors
        are not restored after a restart, and an executor only manages its own fills, so no
        executor exit watches such a position."""
        for instrument in self.instruments:
            held = self.portfolio.quantity(instrument)
            if held:
                self.log(
                    f"{held} {instrument} is held at start and no executor manages it "
                    "(executors are not restored after a restart): no executor stop loss, "
                    "trailing stop, take profit or time limit protects it, and orders it left "
                    "at the broker stay there; close it or protect it by hand",
                    level="warning",
                    instrument=instrument,
                    quantity=str(held),
                )

    def on_bar(self, event: BarEvent) -> None:
        if not self._uses(event):
            return
        self._bars.setdefault(event.instrument, deque(maxlen=self._history_limit)).append(event)
        self._fresh = frozenset((event.instrument,))
        self.orchestrator.update(self.port)
        self._fresh = frozenset()
        self._drain()

    def on_trade(self, event: TradeTick) -> None:
        if event.off_book:  # no price of the book: watched levels do not see it
            return
        self._fresh = frozenset((event.instrument,))
        self._trade_event = event
        try:
            self.orchestrator.update(self.port, tick=True)
        finally:
            self._trade_event = None
        self._fresh = frozenset()
        self._drain()

    def on_quote(self, event: QuoteTick) -> None:
        self._fresh = frozenset((event.instrument,))
        self.orchestrator.update(self.port, tick=True)
        self._fresh = frozenset()
        self._drain()

    def on_book(self, event: BookSnapshot | BookDelta) -> None:
        self._book_ns[event.instrument] = (event.ts_event, event.ts_init)
        self._fresh = frozenset((event.instrument,))
        self.orchestrator.update(self.port, tick=True)
        self._fresh = frozenset()
        self._drain()

    def on_status(self, event: StatusEvent) -> None:
        """A status with a price band can let an exit that waited for today's band go, and one
        that says the instrument trades (continuous trading after a call auction the venue
        announced) a market order that waited for it: the executors of that instrument that
        wait for an alarm look again now."""
        banded = not (event.reference is None and event.floor is None and event.ceiling is None)
        if not banded and event.status is not InstrumentStatus.TRADING:
            return
        for executor in self.orchestrator.active():
            if executor.symbol == event.instrument and executor.wake_ns is not None:
                executor.wake(self.port)
        self._drain()

    def on_timer(self, event: TimerEvent) -> None:
        """An executor's alarm (:attr:`~vietquant.backtest.executors.Executor.wake_ns`), or the
        end of the wait for the fills of an order's reported end."""
        if event.name.startswith(_FILLS):
            self._fills_late(event.name.removeprefix(_FILLS))
            return
        executor_id = event.name.removeprefix(_WAKE)
        if executor_id == event.name:
            return
        self._wakes.pop(executor_id, None)
        executor = self.orchestrator.executors.get(executor_id)
        if executor is not None and executor.is_active:
            executor.wake(self.port)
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
        if event.state not in _ENDED:
            return
        cid = event.client_order_id
        order = self.host.oms.find(cid)  # type: ignore[attr-defined]
        if order is not None and order.reported_filled > order.filled:
            # the venue's fills of it trail its end on another channel: wait for them
            self._unbooked[cid] = event
            self.set_alarm(_FILLS + cid, self.clock.now_ns + _FILL_WAIT_NS)
            return
        self._end(event)

    def _end(self, event: OrderEvent) -> None:
        """Hand an order's end to its executor (once ``submit`` has returned its id)."""
        self._ended[event.client_order_id] = _ENDED[event.state]
        self._early[event.client_order_id] = event  # submit() may not have returned yet
        self._market_price.pop(event.client_order_id, None)
        self._drain()

    def _fills_late(self, cid: str) -> None:
        """The fills of an order whose end the venue reported have not all arrived in
        ``_FILL_WAIT_NS``: ask for a reconcile pass and log it once; the end still waits.  At
        each later alarm the end goes to the executor once a reconcile check ran after that
        request, or ``_FILL_GIVE_UP_NS`` after the end came, with a warning."""
        event = self._unbooked.get(cid)
        order = self.host.oms.find(cid)  # type: ignore[attr-defined]
        if event is None or order is None:
            return
        reconciler = self.host.reconciler  # type: ignore[attr-defined]
        now = self.clock.now_ns
        asked = self._asked.get(cid)
        if asked is not None:
            checked = asked >= 0 and self.host.reconciled_since(order.instrument, asked)  # type: ignore[attr-defined]
            if not checked and now - event.ts_init < _FILL_GIVE_UP_NS:
                self.set_alarm(_FILLS + cid, now + _FILL_WAIT_NS)
                return
            del self._unbooked[cid], self._asked[cid]
            self._give_up(order, event, checked)
            return
        if reconciler is not None:
            reconciler.request()
            self._asked[cid] = now
            how = "a reconcile pass is requested"
        else:
            self._asked[cid] = -1
            how = "no reconciliation is configured: check the order at the broker"
        self.set_alarm(_FILLS + cid, now + _FILL_WAIT_NS)
        self.log(
            f"{cid}: the venue reported it {_ENDED[event.state]} with {order.reported_filled} "
            f"{order.instrument} filled, but fills of only {order.filled} arrived in "
            f"{_FILL_WAIT_NS // NS_PER_SECOND} s; its executor waits for the rest before it acts "
            f"on the end; {how}",
            level="error",
            order=cid,
        )

    def _give_up(self, order: Any, event: OrderEvent, checked: bool) -> None:
        """Hand a held end to its executor without the fills that never came (the venue reports
        no average price): they count as filled at the last price when the order went out for a
        market order, also one sent as a limit at the band, at the limit price of a limit
        order, the worst it can have paid, else at the last price, so nothing is ordered again
        and the exits cover them.  When the ledger then holds less of the executor's side than
        the executor counts (a reconcile that only logs, or none), that is logged once as an
        error."""
        cid = order.client_order_id
        missing = order.reported_filled - order.filled
        sent_at = self._market_price.get(cid)
        if sent_at is not None:
            price, where = sent_at, f"at {sent_at}, the last price when it was sent"
        elif order.price is not None:
            price, where = order.price, f"at its limit price {order.price}"
        else:
            price = self.cache.price(order.instrument) or _ZERO
            where = f"at the last price {price}"
        self._assumed[cid] = missing
        fill = ExecFill(order.instrument, order.side, missing, price, _ZERO, self.clock.now_ns)
        self.orchestrator.on_fill(self.port, cid, fill)
        why = "a reconcile check of its broker ran" if checked else "no reconcile check ran"
        self.log(
            f"{cid}: {why} and fills of {missing} of the {order.reported_filled} "
            f"{order.instrument} the venue reported never arrived: its executor counts them filled "
            f"{where} and acts on the end",
            level="warning",
            order=cid,
        )
        executor = self.orchestrator.owner(cid)
        if executor is not None and order.instrument == executor.symbol:
            ledger = self.portfolio.quantity(order.instrument) * executor.direction
            if ledger < executor.held:
                self.log(
                    f"{cid}: the venue reported {order.reported_filled} {order.instrument} filled "
                    f"and the ledger holds {ledger} of executor {executor.id}'s side while it "
                    f"counts {executor.held}; the ledger was not corrected: check the position "
                    "at the broker",
                    level="error",
                    order=cid,
                )
        self._end(event)

    def on_fill(self, event: FillEvent) -> None:
        cid = event.client_order_id
        quantity = event.quantity
        assumed = self._assumed.get(cid)
        if assumed:  # a fill counted when its end was given up: the executor has it already
            taken = min(assumed, quantity)
            self._assumed[cid] = assumed - taken
            quantity -= taken
        kept = event.fee_quantity if event.fee_instrument == event.instrument else _ZERO
        fill = ExecFill(
            event.instrument, event.side, quantity, event.price, event.fee, event.ts_init, kept
        )
        if quantity <= 0:
            self._drain()
            return
        if not self.orchestrator.on_fill(self.port, cid, fill):
            # a venue may fill inside ``submit``, before the executor knows the order id
            self._early_fills.setdefault(cid, []).append(fill)
        held = self._unbooked.get(cid)
        if held is not None:
            order = self.host.oms.find(cid)  # type: ignore[attr-defined]
            if order is None or order.filled >= order.reported_filled:
                del self._unbooked[cid]
                self._asked.pop(cid, None)
                self.cancel_timer(_FILLS + cid)
                self._end(held)
                return
        self._drain()

    def on_stop(self) -> None:
        """Bring the executors up to date and log, as a warning, every one that still holds a
        position at a broker: nothing watches its levels any more.  One whose close is not done
        logs it as an error and as a ``blocked`` held-back close (``exit_waits``, pushed to the
        user like a close that waits): executors are not restored after a restart, so that
        close is never sent."""
        self.orchestrator.update(self.port, tick=True)
        self._drain()  # what that update did is told first
        port = self.port
        for executor in self.orchestrator.executors.values():
            if not executor.is_active:
                continue
            if port.exit_room(executor.symbol, executor.exit_side, _ZERO, "limit") is None:
                continue  # a simulated or paper venue
            if isinstance(executor, _Hedging):
                symbol, side, gap = executor._gap()
                if gap > 0:
                    self.log(
                        f"{executor.kind} {executor.id} stops with its legs differing by {gap} "
                        f"{symbol}: the {side.value} that hedges it was not done; hedge it at the "
                        "broker",
                        level="warning",
                        executor=executor.id,
                        instrument=symbol,
                        quantity=str(gap),
                    )
                continue
            if executor.held <= 0:
                continue
            levels = executor.watched_levels()
            unwatched = f"its {', '.join(levels)} no longer watched; " if levels else ""
            stops = f"executor {executor.id} stops with {executor.held} {executor.symbol} held: "
            orders = (
                "its orders at the broker are cancelled at shutdown unless "
                "run.cancel_on_shutdown is false"
            )
            if executor.status is Status.SHUTTING_DOWN:
                why = (
                    f"{unwatched}its close is not done and executors are not restored after a "
                    f"restart; {orders}; close the position at the broker"
                )
                self.log(
                    stops + why,
                    level="error",
                    executor=executor.id,
                    instrument=executor.symbol,
                    quantity=str(executor.held),
                    exit_waits="blocked",
                    symbol=executor.symbol,
                    reason=why,
                )
                continue
            self.log(
                f"{stops}{unwatched}{orders}; protect or close the position at the broker",
                level="warning",
                executor=executor.id,
                instrument=executor.symbol,
                quantity=str(executor.held),
            )

    def _uses(self, event: BarEvent) -> bool:
        """Whether the executors use this bar: bars of one interval per instrument, the shortest
        seen (a shorter one replaces the history of a longer one).  A bar of a longer interval
        is left out, logged once per interval."""
        instrument, interval = event.instrument, event.interval
        current = self._interval.get(instrument)
        if current == interval:
            return True
        far = 1 << 63  # an interval not of the form "<n><s|m|h|d|w>" ranks last
        if current is None or (interval_ns(interval) or far) < (interval_ns(current) or far):
            if current is not None:
                self._bars.pop(instrument, None)
            self._interval[instrument] = interval
            return True
        if (instrument, interval) not in self._left_out:
            self._left_out.add((instrument, interval))
            self.log(
                f"{instrument}: the executors use its {current} bars; its {interval} bars are "
                "left out (one bar interval per instrument)",
                level="warning",
                instrument=instrument,
            )
        return False

    def _drain(self) -> None:
        """Hand fills and terminal order events that arrived before ``submit`` returned the order
        id (a market order can fill, a bad one be rejected, inside ``submit``) to their owner;
        wake the executors that wait for an alarm once the kill switch is re-armed; log their
        notes and set their alarms."""
        killed = self.host.risk.killed  # type: ignore[attr-defined]
        if self._killed and not killed:  # re-armed: what the switch held back goes now
            for executor in self.orchestrator.active():
                if executor.wake_ns is not None:
                    executor.wake(self.port)
        self._killed = killed
        owner = self.orchestrator.owner
        for cid in [c for c in self._early_fills if owner(c) is not None]:
            for fill in self._early_fills.pop(cid):
                self.orchestrator.on_fill(self.port, cid, fill)
        for cid in [c for c in self._early if owner(c) is not None]:
            event = self._early.pop(cid)
            self.orchestrator.on_order(
                self.port,
                cid,
                self._ended[cid],
                event.reason or "",
                as_asked=event.reason_code in ORDER_ANSWERS,
            )
        for executor in self.orchestrator.running():
            for level, message in executor.notes:
                self.log(message, level=level, executor=executor.id)
            executor.notes.clear()
            # a held-back market close: the runtime turns ``exit_waits`` into a notification
            # and the bot's monitor into an alert (once per wait, never per retry)
            for level, message, state, reason in executor.exit_waits:
                self.log(
                    message,
                    level=level,
                    executor=executor.id,
                    exit_waits=state,
                    symbol=executor.symbol,
                    reason=reason,
                )
            executor.exit_waits.clear()
            if (  # gave up with a position open
                executor.close_type is CloseType.FAILED
                and executor.held
                and executor.id not in self._failures_logged
            ):
                self._failures_logged.add(executor.id)
                self.log(
                    f"executor {executor.id} failed with {executor.held} {executor.symbol} still "
                    f"held: {executor.reason}",
                    level="error",
                    executor=executor.id,
                )
            wake = executor.wake_ns if executor.is_active else None
            if self._wakes.get(executor.id) != wake:  # an alarm per executor, gone at its end
                if wake is None:
                    self.cancel_timer(_WAKE + executor.id)
                    del self._wakes[executor.id]
                else:
                    self.set_alarm(_WAKE + executor.id, wake)
                    self._wakes[executor.id] = wake
        self.orchestrator.settle()


# --------------------------------------------------------------------------- TWAP wrapper


class _RecordingTwap(TwapExecutor):
    """The stock TWAP strategy, handing each of its fill events to ``book`` and calling ``over``
    once no slice is due any more."""

    def __init__(
        self,
        book: Callable[[FillEvent], None],
        over: Callable[[], None],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._book = book
        self._over = over

    def on_fill(self, event: FillEvent) -> None:
        super().on_fill(event)
        self._book(event)

    def _end(self) -> None:
        super()._end()
        self._over()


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
    ``-(avg - arrival) * qty`` for a buy.  Every fill is booked when it comes, also one that
    comes after the end, across the final cancel.  Once everything sent is filled, or one slice
    interval after the last slice was due (by an alarm, so also without market data), it cancels
    whatever is still resting and ends ``COMPLETED`` when the whole lots of the quantity are
    filled or what is left is no order the venue takes, else ``TIME_LIMIT`` with a warning naming
    what was filled of what was asked.  On a broker it ends only once the venue confirmed the end of
    every slice it cancelled; until then it is ``SHUTTING_DOWN`` and asks again 1, 2, 4, ...
    seconds apart, at most 60, with one error after five requests.  It has no exit: it adds to
    or reduces what the account holds."""

    kind = "twap"
    closes = False

    def __init__(self, config: TwapConfig, executor_id: str = "", controller_id: str = "") -> None:
        super().__init__(config, executor_id, controller_id)
        self._child: _RecordingTwap | None = None
        self.arrival: Decimal | None = None
        self._due_ns: int | None = None  # when it ends although a slice still rests

    def _reject_reason(self, port: Any, rules: MarketRules | None) -> str | None:
        if (
            self.side is Side.SELL
            and rules is not None
            and not rules.allow_short
            and port.position(self.symbol) < self.config.quantity
        ):
            return f"short selling not allowed on {rules.id}"
        if port.round_quantity(self.symbol, self.config.quantity) <= 0:
            return f"quantity {self.config.quantity} rounds to zero lots"
        return None

    def _start(self, port: Any) -> None:
        cfg: TwapConfig = self.config
        strategy: RuntimeExecutorStrategy = port.strategy
        try:
            child = _RecordingTwap(
                lambda event: self._book(port, event),
                lambda: self._look(port),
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
        self._child = child
        self.arrival = port.price(cfg.symbol)
        child.on_start()

    def _book(self, port: Any, event: FillEvent) -> None:
        """Book a fill of a slice."""
        self.orders.setdefault(event.client_order_id, "slice")
        fill = ExecFill(
            event.instrument, event.side, event.quantity, event.price, event.fee, event.ts_init
        )
        self.on_fill(port, event.client_order_id, fill)
        self._look(port)

    def _look(self, port: Any) -> None:
        """End after a fill or the last slice if nothing is left to wait for, else set the alarm
        for the end."""
        if self.status is Status.RUNNING:
            self._update(port)
        port.strategy._drain()

    def _update(self, port: Any) -> None:
        child = self._child
        if child is None or not child.done:
            return
        due = self._due_ns
        if due is None:
            due = self._due_ns = port.ts_ns + child._interval_ns
        if port.ts_ns >= due or child.filled >= child.sent:
            self._close(port, None)
        else:
            self._wake_at(port, due)

    def _resume(self, port: Any) -> None:
        self._update(port)

    def _close(self, port: Any, close_type: CloseType | None) -> None:
        """Cancel the slices still resting and end with ``close_type`` (``None``: by what was
        filled, :meth:`_outcome`); on a broker once the venue confirmed their end
        (:meth:`_wind_down`)."""
        self._cancel_slices()
        if self._broker and self._resting():
            self.status = Status.SHUTTING_DOWN
            self._closing_type = close_type
            self._cancel_checks = 0
            self._wake_at(port, port.ts_ns + _gap_ns(1))
            return
        self._terminate(port, close_type or self._outcome(port))

    def _outcome(self, port: Any) -> CloseType:
        """``COMPLETED`` when the whole lots of the quantity are filled or what is left is no
        order the venue takes, else ``TIME_LIMIT``, with a warning naming what was filled of what
        was asked."""
        child = self._child
        assert child is not None
        cfg: TwapConfig = self.config
        lots = port.round_quantity(cfg.symbol, cfg.quantity)
        left = port.round_quantity(cfg.symbol, max(cfg.quantity - child.filled, _ZERO))
        if child.filled >= lots or left <= 0:
            return CloseType.COMPLETED
        self._note(
            "warning",
            f"twap {self.id}: filled {child.filled} of the {cfg.quantity} {cfg.symbol} asked "
            "when its time was up; it ends time_limit",
        )
        return CloseType.TIME_LIMIT

    def _resting(self) -> list[str]:
        """The slices still open, by the runtime's order book: a fill is in it before the
        cache hears of it."""
        assert self._child is not None
        return [o.client_order_id for o in self._child._orders if o.is_open]

    def _cancel_slices(self) -> None:
        assert self._child is not None
        for cid in self._resting():
            self._child.cancel(cid)

    def _wind_down(self, port: Any) -> None:
        """End once no slice rests; else ask again for the cancels, 1, 2, 4, ... seconds apart,
        at most 60, with one error after five requests."""
        resting = self._resting()
        if not resting:
            self._terminate(port, self._closing_type or self._outcome(port))
            return
        self._cancel_checks += 1
        if self._cancel_checks == _MAX_CLOSE_TRIES:
            self._note(
                "error",
                f"twap {self.id}: the venue has not confirmed the cancel of {len(resting)} slice "
                f"order(s) after {self._cancel_checks + 1} requests; asking again; check the "
                "orders at the broker",
            )
        self._cancel_slices()
        self._wake_at(port, port.ts_ns + _gap_ns(self._cancel_checks + 1))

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
            self._close(port, close_type)
            return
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

    def unrealized(self, price: Decimal | None) -> Decimal:
        """Zero: an execution has no open PnL."""
        return _ZERO

    def row(self, price: Decimal | None = None) -> dict[str, object]:
        out = super().row(price)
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


class _Hedging(Executor):
    """An executor that keeps two legs equal with market orders (arbitrage, XEMM).  On a venue
    that refuses what it cannot fill yet one hedge works at a time, for what the legs differ
    by: one refused or ended unfilled goes again 1, 2, 4, ... up to 60 seconds later for as
    long as they differ (the first such end in a row is logged as a warning, the fifth as an
    error), the rest of a partly filled one goes at once, and none goes while the kill switch
    is armed (it goes once the switch is re-armed)."""

    closes = False

    def _gap(self) -> tuple[str, Side, Decimal]:
        """``(symbol, side, quantity)`` of the hedge the legs need now (quantity 0: none)."""
        raise NotImplementedError

    def _hedging(self) -> bool:
        return any(self.orders.get(h) == "hedge" for h in self._live)

    def _unhedged(self, port: Any) -> Decimal:
        """What the legs differ by, rounded down to the hedge instrument's lot: less than one
        lot cannot be hedged and counts as hedged (logged once)."""
        symbol, _, gap = self._gap()
        quantity = port.round_quantity(symbol, gap) if gap > 0 else _ZERO
        if gap > 0 and quantity <= 0 and not self._dust_logged:
            self._dust_logged = True
            self._note(
                "warning",
                f"{self.kind} {self.id}: its legs differ by {gap} {symbol}, less than one lot: "
                "it counts as hedged",
            )
        return quantity

    def _hedge_now(self, port: Any) -> None:
        """Send the next piece of the hedge: what the legs differ by, at most what one order
        carries (:meth:`RuntimePort.order_cap`); the rest goes once it has ended."""
        if self._hedging():
            return
        quantity = self._unhedged(port)
        if quantity <= 0 or self._waits(port, "hedge"):
            return
        if self._killed(port):
            self._wake_at(port, None)
            return
        symbol, side, _ = self._gap()
        cap = port.order_cap(symbol)
        if cap is not None:
            quantity = min(quantity, cap)
        if (
            quantity <= 0
            or self._send(port, "hedge", side, quantity, "market", symbol=symbol) is None
        ):
            self._hedge_ended(port, "not sent", port.last_error or "one order carries no lot")

    def _hedge_ended(self, port: Any, state: str, reason: str) -> None:
        tries = self._backoff(port, "hedge")
        if tries not in (1, _MAX_CLOSE_TRIES):
            return
        symbol, _, quantity = self._gap()
        times = "" if tries == 1 else f" {tries} times in a row"
        why = f" ({reason})" if reason else ""
        self._note(
            "warning" if tries == 1 else "error",
            f"{self.kind} {self.id}: its hedge of {quantity} {symbol} was {state}{times}{why}; "
            "its legs differ by that much and the hedge goes again after a pause",
        )


class ArbitrageExecutor(_Hedging):
    """Cross-instrument arbitrage with a net-of-cost trigger (Hummingbot's ArbitrageExecutor).

    Waits for quotes on both instruments; when ``(bid_sell (1 - sell cost) - ask_buy (1 + buy
    cost)) / (ask_buy (1 + buy cost)) >= min_profitability`` it sends immediate-or-cancel limit
    orders at the touch on both (size capped by the quoted sizes and rounded to lots) and, once
    both ended, hedges any imbalance with a market order on the lagging leg.  Ends ``COMPLETED``;
    the realised PnL is sell proceeds minus buy cost minus fees.  A sell leg on a venue that bans
    short selling needs the inventory already held (the executor is rejected otherwise).  On a
    venue that refuses what it cannot fill yet it ends only once its legs are equal: a refused
    hedge goes again (see :class:`_Hedging`), and a stop cancels the legs and hedges what they
    left before it ends."""

    kind = "arbitrage"

    def __init__(
        self, config: ArbitrageConfig, executor_id: str = "", controller_id: str = ""
    ) -> None:
        super().__init__(config, executor_id, controller_id)
        self._phase = "watch"
        self._legs: dict[str, Any] = {}
        self._hedge: Any = None
        self.edge: Decimal | None = None
        self._dust_logged = False
        self._refused: list[str] = []  # why the venue refused legs

    def _trades(self) -> tuple[tuple[str, Side], ...]:
        return ((self.config.buy_symbol, Side.BUY), (self.config.sell_symbol, Side.SELL))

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
        if self._broker and self._killed(port):
            self._wake_at(port, None)
            return
        self._phase = "legs"
        self._legs["buy"] = self._send(
            port, "buy_leg", Side.BUY, size, "limit", symbol=cfg.buy_symbol, limit=ask, tif="ioc"
        )
        if self._legs["buy"] is None:
            self._refused.append(port.last_error or "not sent")
        self._legs["sell"] = self._send(
            port, "sell_leg", Side.SELL, size, "limit", symbol=cfg.sell_symbol, limit=bid, tif="ioc"
        )
        if self._legs["sell"] is None:
            self._refused.append(port.last_error or "not sent")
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

    def _gap(self) -> tuple[str, Side, Decimal]:
        cfg: ArbitrageConfig = self.config
        gap = self._bought() - self._sold()
        if gap > 0:
            return cfg.sell_symbol, Side.SELL, gap
        return cfg.buy_symbol, Side.BUY, -gap

    def _progress(self, port: Any) -> None:
        """Once both legs have ended, hedge the imbalance at market; end once it is hedged.  A
        stopped arbitrage whose cancelled legs a broker has not confirmed ended yet goes the
        same way once it has, and ends with the stop's close type."""
        if not self.is_active:
            return
        ending = self._closing_type or CloseType.COMPLETED
        if self._phase == "legs":
            if len(self._legs) < 2:
                return  # the first leg ended while the second is being sent
            legs = [h for h in self._legs.values() if h is not None]
            if any(h in self._live or h in self._cancelling for h in legs):
                return
            if len(self._refused) == 2 and self._bought() == self._sold() == 0:
                self._fail(port, f"both legs refused: {'; '.join(self._refused)}")
                return
            if not self._broker:
                gap = self._bought() - self._sold()
                if gap == 0:
                    self._terminate(port, ending)
                    return
                cfg: ArbitrageConfig = self.config
                self._phase = "hedge"
                side = Side.SELL if gap > 0 else Side.BUY
                symbol = cfg.sell_symbol if gap > 0 else cfg.buy_symbol
                self._hedge = self._send(port, "hedge", side, abs(gap), "market", symbol=symbol)
                if self._hedge is None:
                    self._fail(port, "unhedged leg: " + (port.last_error or "hedge not sent"))
                return
            self._phase = "hedge"
        if self._phase != "hedge":
            return
        if self._broker:
            self._hedge_now(port)
            if self._unhedged(port) == 0 and not self._hedging():
                self._terminate(port, ending)
        elif self._hedge is None or self._hedge not in self._live:
            if self._bought() != self._sold():
                self.warnings.append(f"unhedged imbalance {self._bought() - self._sold()}")
            self._terminate(port, ending)

    def _filled(self, port: Any, role: str, handle: Any, fill: ExecFill, entering: bool) -> None:
        if role == "hedge":
            self._retry.pop("hedge", None)
        if entering and self.exited < self._sold():
            self._book_early_sells(fill)
        self._progress(port)

    def _book_early_sells(self, fill: ExecFill) -> None:
        """A buy filled after sells that found nothing bought to close (the sell leg's fill
        came first): close them against it now, at their average price."""
        sold = [f for r, f in self.fills if f.side is Side.SELL]
        value = sum((f.price * f.quantity for f in sold), _ZERO)
        early = self._sold() - self.exited
        price = (value - self.avg_exit * self.exited) / early
        closed = min(self.held, early)
        self.realized += (price - self.avg_entry) * closed * self._multiplier
        done = self.exited + closed
        self.avg_exit = (self.avg_exit * self.exited + price * closed) / done
        self.exited = done
        self.held -= closed

    def _resume(self, port: Any) -> None:
        self._progress(port)

    def _ended(self, port: Any, role: str, handle: Any) -> None:
        self._progress(port)

    def _order_closed(
        self,
        port: Any,
        role: str,
        handle: Any,
        state: str,
        reason: str,
        *,
        as_asked: bool = False,
    ) -> None:
        if role in ("buy_leg", "sell_leg") and state == "rejected" and not as_asked:
            self._refused.append(reason or state)
        if role == "hedge" and self._broker and not self._killed(port):
            self._hedge_ended(port, state, reason)
        self._progress(port)

    def _wind_down(self, port: Any) -> None:
        self._progress(port)

    def stop(self, port: Any, close_type: CloseType = CloseType.EARLY_STOP) -> None:
        if self.status is Status.RUNNING and self._broker and self._phase != "watch":
            for handle in self._legs.values():  # the hedge is kept
                self._cancel(port, handle)
            self.status = Status.SHUTTING_DOWN
            self._closing_type = close_type
            if self._cancelling:
                self._wake_at(port, port.ts_ns + NS_PER_SECOND)
            self._progress(port)
        elif self.status is Status.RUNNING:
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


class XemmExecutor(_Hedging):
    """Maker quote on one instrument, market hedge on another (Hummingbot's XEMMExecutor).

    For a maker **buy** the hedge is a sale at the taker's bid: the quote is
    ``bid (1 - sell cost) / ((1 + buy cost) (1 + target))`` rounded down to the tick (mirror for
    a maker sell).  Every maker fill is hedged at once with a market order of the same size on the
    taker instrument; the executor ends ``COMPLETED`` when the whole quantity is hedged.  On a
    venue that refuses what it cannot fill yet a refused hedge goes again (see
    :class:`_Hedging`), a maker quote the venue refused or expired is sent again 1, 2, 4, ...
    up to 60 seconds later (the fifth in a row logged), no quote goes while the kill switch is
    armed, and a stop cancels the quote and ends once every maker fill is hedged."""

    kind = "xemm"

    def __init__(self, config: XemmConfig, executor_id: str = "", controller_id: str = "") -> None:
        super().__init__(config, executor_id, controller_id)
        self._maker: Any = None
        self._price: Decimal | None = None
        self.quotes_sent = 0
        self._maker_refusals = 0
        self._dust_logged = False

    def _trades(self) -> tuple[tuple[str, Side], ...]:
        return ((self.symbol, self.side), (self.config.taker_symbol, self.exit_side))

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
                self._retry.pop("maker", None)  # the quote worked: a new row of refusals
            return
        if self._broker and any(self.orders.get(h) == "maker" for h in self._cancelling):
            return  # the old quote can still fill until the venue confirms its end
        left = port.round_quantity(cfg.maker_symbol, cfg.quantity - self._maker_filled())
        if left <= 0:
            return
        if self._broker and self._waits(port, "maker"):
            return
        if self._broker and self._killed(port):
            self._wake_at(port, None)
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

    def _order_closed(
        self,
        port: Any,
        role: str,
        handle: Handle,
        state: str,
        reason: str,
        *,
        as_asked: bool = False,
    ) -> None:
        if role == "maker" and state in ("rejected", "expired", "canceled"):
            # a cancel reaching here is the venue's own (this executor's are confirmed apart)
            if state != "canceled" and not as_asked:
                self._maker_refusals += 1
                if self._maker_refusals >= _MAX_REFUSALS:
                    self._fail(port, f"maker quotes keep being refused: {reason or state}")
                    return
            if not self._broker or self._killed(port):
                return
            if self._backoff(port, "maker") == _MAX_CLOSE_TRIES:
                self._note(
                    "warning",
                    f"xemm {self.id}: its maker quote was {state} {_MAX_CLOSE_TRIES} times in a "
                    f"row ({reason or state}); it quotes again at most every 60 s",
                )
        elif role == "hedge" and self._broker and not self._killed(port):
            self._hedge_ended(port, state, reason)

    def _gap(self) -> tuple[str, Side, Decimal]:
        cfg: XemmConfig = self.config
        side = Side.SELL if cfg.side is Side.BUY else Side.BUY
        return cfg.taker_symbol, side, self._maker_filled() - self._hedged()

    def _resume(self, port: Any) -> None:
        self._hedge_now(port)
        self._update(port)

    def _wind_down(self, port: Any) -> None:
        """A stopped XEMM ends once its maker order has ended and every maker fill is hedged."""
        self._hedge_now(port)
        if not self._cancelling and not self._live and self._unhedged(port) <= 0:
            self._terminate(port, self._closing_type or CloseType.EARLY_STOP)

    def _ended(self, port: Any, role: str, handle: Handle) -> None:
        if self.status is Status.SHUTTING_DOWN:
            self._wind_down(port)
        elif self._broker and self.status is Status.RUNNING:
            self._hedge_now(port)

    def _maker_filled(self) -> Decimal:
        return sum((f.quantity for r, f in self.fills if r == "maker"), _ZERO)

    def _hedged(self) -> Decimal:
        return sum((f.quantity for r, f in self.fills if r == "hedge"), _ZERO)

    def _filled(self, port: Any, role: str, handle: Handle, fill: ExecFill, entering: bool) -> None:
        cfg: XemmConfig = self.config
        if role == "maker":
            self._retry.pop("maker", None)
            if self._broker:
                self._hedge_now(port)
                if self.status is not Status.TERMINATED:
                    self._end_if_hedged(port)
            else:
                self._send(
                    port,
                    "hedge",
                    Side.SELL if cfg.side is Side.BUY else Side.BUY,
                    fill.quantity,
                    "market",
                    symbol=cfg.taker_symbol,
                )
        elif role == "hedge":
            self._retry.pop("hedge", None)
            if self._broker:
                self._end_if_hedged(port)
            elif self._hedged() >= cfg.quantity:
                self._terminate(port, self._closing_type or CloseType.COMPLETED)

    def _end_if_hedged(self, port: Any) -> None:
        """On a broker: end once the maker quantity is filled and every maker fill is hedged,
        each to its lot (what is left below one lot counts as done)."""
        cfg: XemmConfig = self.config
        left = port.round_quantity(cfg.maker_symbol, cfg.quantity - self._maker_filled())
        if left <= 0 and self._unhedged(port) <= 0:
            self._terminate(port, self._closing_type or CloseType.COMPLETED)

    def stop(self, port: Any, close_type: CloseType = CloseType.EARLY_STOP) -> None:
        if self.status is Status.RUNNING and self._broker:
            self._cancel(port, self._maker)  # the hedges are kept
            self.status = Status.SHUTTING_DOWN
            self._closing_type = close_type
            if self._cancelling:
                self._wake_at(port, port.ts_ns + NS_PER_SECOND)
            self._wind_down(port)
        elif self.status is Status.RUNNING:
            self._cancel_all(port)
            if self._maker_filled() > self._hedged():
                self.warnings.append("stopped with an unhedged maker fill")
            self._terminate(port, close_type)
        else:
            super().stop(port, close_type)


# --------------------------------------------------------------------------- execution algos


class _NoopBar(BarStrategy):
    """The inner strategy an :class:`~vietquant.backtest.algos.AlgoStrategy` needs but never
    runs here: orders come from :meth:`AlgoExecutor.execute`."""

    name = "noop"

    def on_bar(self, ctx: Any) -> None:
        return None


class _HostRules(Mapping):
    """``instrument -> rules (or rulebook)`` of the strategy's runtime, for the algo wrapper's
    price-limit lock check."""

    def __init__(self, owner: AlgoExecutor) -> None:
        self._owner = owner

    def __getitem__(self, key: str) -> Any:
        host = self._owner.host
        source = getattr(host, "rules_of", None)
        return source(key) if source is not None else host.rules(key)

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0


class _RuleInstrument:
    """What the algorithms read from an ``Instrument``, taken from market rules: the lot, the
    tick at the last close, price moves on the tick ladder and board-lot quantity rounding."""

    __slots__ = ("_rules", "lot_size", "tick_size")

    def __init__(self, rules: MarketRules, last_close: Decimal) -> None:
        self._rules = rules
        self.lot_size = rules.lot_size
        self.tick_size = rules.ticks.tick(last_close)

    def round_price(self, price: Decimal, side: Side | None = None) -> Decimal:
        return self._rules.ticks.round(price, side)

    def tick_at(self, price: Decimal) -> Decimal:
        return self._rules.ticks.tick(price)

    def shift_price(self, price: Decimal, ticks: Decimal | int) -> Decimal:
        return self._rules.ticks.shift(price, ticks)

    def round_quantity(self, quantity: Decimal) -> Decimal:
        rules = self._rules
        return board_quantity(quantity, _ONE, rules.lot_size, rules.odd_lot_allowed)


class _BarsView:
    def __init__(self, owner: AlgoExecutor) -> None:
        self._owner = owner

    def bar(self, symbol: str) -> Bar | None:
        bars = self._owner._bars.get(symbol)
        return bars[-1] if bars else None


class _RuntimeCtx:
    """The slice of the bar engine's ``Context`` that
    :class:`~vietquant.backtest.algos.AlgoStrategy` uses, on a runtime strategy."""

    def __init__(self, owner: AlgoExecutor) -> None:
        self._owner = owner
        self.data = _BarsView(owner)

    @property
    def ts_ns(self) -> int:
        return self._owner.clock.now_ns

    def priced(self, symbol: str) -> _RuleInstrument:
        owner = self._owner
        bars = owner._bars.get(symbol)
        if not bars:
            raise KeyError(f"no bar yet for {symbol}")
        return _RuleInstrument(owner.rules(symbol), bars[-1].close)

    def price(self, symbol: str) -> Decimal | None:
        return self._owner.cache.price(symbol)

    def history(self, symbol: str, n: int, field_name: str = "close") -> list[Decimal]:
        bars = self._owner._bars.get(symbol, ())
        return [getattr(b, field_name) for b in list(bars)[-n:]]

    def open_orders(self, symbol: str | None = None) -> list[SimpleNamespace]:
        orders = self._owner.cache.orders(symbol, open_only=True)
        return [SimpleNamespace(id=o.client_order_id) for o in orders]

    def cancel(self, order_id: str) -> None:
        self._owner.cancel(order_id)

    def order(
        self,
        symbol: str,
        quantity: Decimal,
        *,
        limit: Decimal | None = None,
        tif: TimeInForce = TimeInForce.DAY,
        tag: str = "",
        type: str = "market",
    ) -> str:
        owner = self._owner
        side = Side.BUY if quantity > 0 else Side.SELL
        try:
            return owner.submit(
                symbol,
                side,
                abs(quantity),
                type,
                limit,
                tif,
                tags={"tag": tag} if tag else None,
            )
        except (ValueError, TypeError) as exc:
            owner.log(f"child order for {symbol} refused: {exc}", "warning")
            return ""


@dataclass(frozen=True, slots=True)
class _ChildFill:
    order_id: str
    quantity: Decimal
    price: Decimal
    fee: Decimal


def _positive_decimal(value: Any, path: str) -> Decimal:
    out = to_decimal(value, path)
    if not out > 0:
        raise ValueError(f"{path} must be positive")
    return out


def algo_from_config(spec: Mapping[str, Any] | Any, path: str = "algo") -> Any:
    """Build an execution algorithm of :mod:`vietquant.backtest.algos` from a JSON-style spec:
    ``{"type": "twap", "slices": 10, "every": 1}``, ``{"type": "vwap", "profile": [..] |
    "historical", "horizon": n, "period": n, "lookback": n}``, ``{"type": "pov", "rate": "0.1",
    "max_slice": q}``, ``{"type": "iceberg", "display": q, "refresh": n, "offset_ticks": n,
    "reprice": bool}``, ``{"type": "spread_gated", "inner": {...}, "max_spread_bps": x,
    "max_wait": n}`` or ``{"type": "schedule", "model": "ac" | "ow" | "gss", "horizon": T,
    "slices": n, ...}`` (an Almgren-Chriss, Obizhaeva-Wang or Gatheral-Schied-Slynko schedule;
    the model parameters are the fields of :class:`~vietquant.backtest.algos.ScheduleAlgo`);
    every algorithm takes ``child_type`` (``market``, ``at_open``,
    ``at_close``) where the class does.  An algorithm object is returned unchanged.  Unknown
    keys and bad values raise ``ValueError`` naming the key."""
    if not isinstance(spec, Mapping):
        return spec
    spec = dict(spec)
    kind = spec.pop("type", None)
    kinds: dict[str, tuple[Any, set[str]]] = {
        "twap": (Twap, {"slices", "every", "child_type"}),
        "vwap": (Vwap, {"profile", "horizon", "period", "lookback", "child_type"}),
        "pov": (Pov, {"rate", "max_slice", "child_type"}),
        "iceberg": (Iceberg, {"display", "refresh", "offset_ticks", "reprice"}),
        "spread_gated": (SpreadGated, {"inner", "max_spread_bps", "max_wait"}),
        "schedule": (ScheduleAlgo, {f.name for f in dataclasses.fields(ScheduleAlgo)}),
    }
    if kind not in kinds:
        raise ValueError(f"{path}.type must be one of {sorted(kinds)}")
    cls, allowed = kinds[kind]
    unknown = sorted(set(spec) - allowed)
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}; allowed: {sorted(allowed)}")
    if "rate" in spec:
        spec["rate"] = _positive_decimal(spec["rate"], f"{path}.rate")
    for key in ("max_slice", "display"):
        if key in spec and spec[key] is not None:
            spec[key] = _positive_decimal(spec[key], f"{path}.{key}")
    if "inner" in spec:
        spec["inner"] = algo_from_config(spec["inner"], f"{path}.inner")
    try:
        return cls(**spec)
    except TypeError as exc:
        raise ValueError(f"{path}: {exc}") from None


class AlgoExecutor(Strategy):
    """Runtime counterpart of the bar engine's execution algorithms (VWAP, POV, iceberg,
    spread-gated, TWAP, optimal-execution schedules): a parent order is worked as child orders,
    one decision per bar.

    The slicing is :mod:`vietquant.backtest.algos` itself: the executor wraps a real
    :class:`~vietquant.backtest.algos.AlgoStrategy` and gives it a runtime-backed ``Context``, so a
    child schedule is the engine's by construction (``tests/test_runtimeops_executors.py``
    compares them on the same bars).  Children are ordinary orders through the risk engine and
    the venue, so every rule still applies.  While the bar of the parent's instrument is locked
    at the ceiling (buys) or the floor (sells) of its price band (``MarketRules`` of the rule
    version in force; ``band`` overrides) no child is sent.  Timing follows the engine: a
    parent created while a bar is handled is first advanced at the end of that instant, and its
    children trade on later data.

    ``algo`` / ``by_tag`` are algorithm objects or specs (:func:`algo_from_config`);
    ``max_child_qty`` caps one child; ``parents`` (a list of ``{"instrument", "side",
    "quantity", "limit"?, "tag"?}``) are started at the first instant with a price.  Start more
    with :meth:`execute`; :meth:`reports` gives the per-parent shortfall report.
    """

    name = "algo_executor"

    def __init__(
        self,
        strategy_id: str | None = None,
        instruments: Sequence[str] = (),
        *,
        algo: Any = None,
        by_tag: Mapping[str, Any] | None = None,
        max_child_qty: Decimal | int | str | None = None,
        band: Decimal | int | str | None = None,
        min_quantity: Decimal | int | str = 0,
        parents: Sequence[Mapping[str, Any]] = (),
        history_limit: int = 1000,
    ) -> None:
        wanted = list(instruments) + [p["instrument"] for p in parents if "instrument" in p]
        super().__init__(strategy_id, tuple(dict.fromkeys(wanted)))
        self._algo = AlgoStrategy(
            _NoopBar(),
            None if algo is None else algo_from_config(algo),
            by_tag={k: algo_from_config(v, f"by_tag.{k}") for k, v in (by_tag or {}).items()},
            min_quantity=to_decimal(min_quantity, "min_quantity"),
            max_child_qty=None
            if max_child_qty is None
            else to_decimal(max_child_qty, "max_child_qty"),
            rules=_HostRules(self),
            band=None if band is None else to_decimal(band, "band"),
        )
        self._parents_spec = [dict(p) for p in parents]
        self._bars: dict[str, deque[Bar]] = {}
        self._history_limit = history_limit
        self._seen: set[str] = set()
        self._early: dict[str, list[_ChildFill]] = {}
        self._ctx = _RuntimeCtx(self)

    # -- API ------------------------------------------------------------------------------

    @property
    def parents(self) -> dict[int, Any]:
        """Parent orders by id (negative integers), in creation order."""
        return self._algo.parents

    def execute(
        self,
        instrument: str,
        side: Side | str,
        quantity: Decimal | int | str,
        limit: Decimal | int | str | None = None,
        *,
        tag: str = "",
        algo: Any = None,
    ) -> int:
        """Start a parent order; returns its id.  ``algo`` (object or spec) overrides the
        executor's algorithm for this parent; the last price is its decision price."""
        quantity = to_decimal(quantity, "quantity")
        if not quantity > 0:
            raise ValueError("quantity must be positive")
        chosen = algo_from_config(algo) if algo is not None else self._algo._select(tag, quantity)
        if chosen is None:
            raise ValueError("no algorithm: pass algo=, or give the executor algo / by_tag")
        return self._algo._adopt(
            self._ctx,
            chosen,
            instrument,
            _side_of(side),
            quantity,
            None if limit is None else to_decimal(limit, "limit"),
            tag,
        )

    def cancel_parent(self, parent_id: int) -> bool:
        """Cancel a working parent and its open children; ``False`` if it was not working."""
        return self._algo._cancel_parent(self._ctx, parent_id)

    def reports(self) -> list[ParentReport]:
        """One report per parent (shortfall against the decision price, fees, status)."""
        return self._algo.reports(self._ctx)

    # -- events ---------------------------------------------------------------------------

    def on_bar(self, event: BarEvent) -> None:
        series = self._bars.setdefault(event.instrument, deque(maxlen=self._history_limit))
        series.append(
            Bar(
                event.instrument,
                event.ts_init,
                event.open,
                event.high,
                event.low,
                event.close,
                event.volume,
            )
        )
        self._seen.add(event.instrument)

    def on_fill(self, event: FillEvent) -> None:
        self._apply_fill(_ChildFill(event.client_order_id, event.quantity, event.price, event.fee))

    def _apply_fill(self, fill: _ChildFill) -> None:
        algo = self._algo
        parent_id = algo._child_parent.get(fill.order_id)
        if parent_id is None:  # a venue may fill inside submit, before the child is registered
            self._early.setdefault(fill.order_id, []).append(fill)
            return
        parent = algo.parents[parent_id]
        parent.filled += fill.quantity
        parent.notional += fill.quantity * fill.price
        parent.fees += fill.fee
        algo._child_filled[fill.order_id] += fill.quantity
        if parent.status == "working" and parent.remaining <= 0:
            parent.status = "done"

    def on_instant(self, ts_ns: int) -> None:
        if self._parents_spec:
            ready = [
                spec
                for spec in self._parents_spec
                if self.cache.price(spec["instrument"]) is not None
            ]
            for spec in ready:
                self._parents_spec.remove(spec)
                self.execute(
                    spec["instrument"],
                    spec["side"],
                    spec["quantity"],
                    spec.get("limit"),
                    tag=spec.get("tag", ""),
                )
        seen, self._seen = self._seen, set()
        algo = self._algo
        for parent in list(algo.parents.values()):
            if parent.status == "working" and parent.symbol in seen:
                algo._advance(self._ctx, parent)
        for cid in [c for c in self._early if c in algo._child_parent]:
            for fill in self._early.pop(cid):
                self._apply_fill(fill)

    def on_stop(self) -> None:
        for parent in self._algo.parents.values():
            if parent.status == "working":
                parent.status = "unfilled"


def _side_of(value: Side | str) -> Side:
    if isinstance(value, Side):
        return value
    try:
        return Side(str(value).lower())
    except ValueError:
        raise ValueError(f"side must be 'buy' or 'sell', got {value!r}") from None


__all__ = [
    "AlgoExecutor",
    "ArbitrageConfig",
    "ArbitrageExecutor",
    "RuntimeExecutorStrategy",
    "RuntimePort",
    "TwapConfig",
    "TwapExecutorWrapper",
    "XemmConfig",
    "XemmExecutor",
]
