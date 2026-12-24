"""Exits on a broker that keeps no conditional orders, does not enforce reduce-only and refuses
what it cannot fill yet: executors watch their stop, trailing stop and market take profit
themselves, send an exit only when the shares are sellable and the session takes it, never give
a close up while the position is open, a plain strategy's conditional or linked order is refused
before it reaches the broker, and a restart names the positions no executor protects.  Fake
venues and brokers, no network."""

from __future__ import annotations

import asyncio
import heapq
import itertools
import random
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from test_runtime_reconcile import (
    BN,
    HL,
    NS,
    RULES,
    T0,
    FakeBroker,
    FakeFeed,
    StubVenue,
    drive,
    factory,
    node_config,
    quote,
    until,
    venue_position,
)

from vietquant import markets
from vietquant.adapters import dnse, ssi
from vietquant.adapters.base import OrderRequest, is_reduce_only
from vietquant.backtest.executors import (
    Barriers,
    CloseType,
    DcaConfig,
    DcaLevel,
    Executor,
    GridConfig,
    PositionConfig,
    Status,
)
from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import Contingency, ContingencyKind, Side, to_ns
from vietquant.markets.base import MarketRules
from vietquant.runtime.events import (
    WOULD_TAKE,
    BarEvent,
    BookLevel,
    BookSnapshot,
    FillEvent,
    InstrumentStatus,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    StatusEvent,
    TradeTick,
)
from vietquant.runtime.executors import (
    ArbitrageConfig,
    ArbitrageExecutor,
    RuntimeExecutorStrategy,
    TwapConfig,
    TwapExecutorWrapper,
    XemmConfig,
    XemmExecutor,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.killswitch import KillConfig
from vietquant.runtime.node import TradingNode
from vietquant.runtime.oms import ManagedOrder
from vietquant.runtime.reconcile import ReconcileConfig
from vietquant.runtime.risk import RiskConfig
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
S = OrderState
HOSE = markets.get_market("vn.hose")
AAA = "HOSE:AAA"
UPCOM = markets.get_market("vn.upcom")
UPC = "UPCOM:BBB"
ICT = ZoneInfo("Asia/Ho_Chi_Minh")


def at(second: float) -> int:
    return T0 + int(second * NS)


def ict(day: int, hour: int, minute: int = 0) -> int:
    """Venue-local time in the week of Monday 9 March 2026 (HOSE trading days 9-13)."""
    return to_ns(datetime(2026, 3, day, hour, minute, tzinfo=ICT))


class Session:
    """A runtime on a venue that, like a node's broker without them, keeps no conditional
    orders, does not enforce reduce-only, refuses what it cannot fill yet and takes no post-only
    order (the answers a node installs from ``ProviderInfo``); ``tifs`` are the times in force it
    takes (empty: every one) and ``market_orders`` whether it has a market order for the
    instrument.  The test plays the venue's reports by hand."""

    def __init__(
        self,
        instrument: str = HL,
        rules: MarketRules = RULES,
        start: int = T0,
        instruments: tuple[str, ...] = (),
        tifs: tuple[str, ...] = (),
        market_orders: bool = True,
        rules_by: dict[str, MarketRules] | None = None,
        **kwargs: object,
    ) -> None:
        self.instrument = instrument
        self.venue = StubVenue()
        self.rt = Runtime(
            rules={"*": rules, **(rules_by or {})},
            venue=self.venue,
            initial_cash=D(10**9),
            currency=rules.currency,
            **kwargs,
        )
        self.rt.risk.native_reduce_only = lambda _instrument: False
        self.rt.risk.venue_holds = lambda _instrument, _kind: False
        self.rt.risk.holds_exits = lambda _instrument: False
        self.rt.risk.venue_tifs = lambda _instrument: tifs
        self.rt.risk.venue_post_only = lambda _instrument: False
        self.rt.risk.venue_market_orders = lambda _instrument: market_orders
        strategy = RuntimeExecutorStrategy("ex", instruments or (instrument,))
        self.strategy = self.rt.add_strategy(strategy)
        self.logs: list[LogEvent] = []
        self.rt.bus.subscribe(LogEvent, self.logs.append)
        self._trades = 0
        self._start = start

    def start(self) -> Session:
        self.rt.start(self._start)
        return self

    @property
    def sent(self) -> list[OrderRequest]:
        return self.venue.submitted

    def notes(self, level: str) -> list[str]:
        return [e.message for e in self.logs if e.level == level and e.source == "ex"]

    def fill(self, order: OrderRequest, quantity: str, price: str) -> None:
        self._trades += 1
        now = self.rt.clock.now_ns
        self.venue.sink(
            FillEvent(
                ts_event=now,
                ts_init=now,
                client_order_id=order.client_order_id,
                instrument=order.instrument,
                side=order.side,
                price=D(price),
                quantity=D(quantity),
                trade_id=f"T{self._trades}",
            )
        )

    def end(
        self,
        order: OrderRequest,
        state: OrderState = S.CANCELED,
        filled: str = "0",
        reason: str = "",
        code: str = "",
    ) -> None:
        """The venue's report that ``order`` ended in ``state`` with ``filled`` executed."""
        now = self.rt.clock.now_ns
        self.venue.sink(
            OrderEvent(
                ts_event=now,
                ts_init=now,
                client_order_id=order.client_order_id,
                instrument=order.instrument,
                state=state,
                side=order.side,
                quantity=order.quantity,
                order_type=order.order_type,
                price=order.price,
                filled=D(filled),
                reason=reason,
                reason_code=code,
            )
        )

    def trade(self, ts: int, price: str, instrument: str = "") -> None:
        event = TradeTick(
            ts_event=ts,
            ts_init=ts,
            instrument=instrument or self.instrument,
            price=D(price),
            size=D(1),
        )
        self.rt.process([event])

    def quote(self, ts: int, bid: str, ask: str) -> None:
        event = QuoteTick(
            ts_event=ts,
            ts_init=ts,
            instrument=self.instrument,
            bid=D(bid),
            bid_size=D(10),
            ask=D(ask),
            ask_size=D(10),
        )
        self.rt.process([event])

    def bar(self, ts: int, open: str, high: str, low: str, close: str) -> None:
        event = BarEvent(
            ts_event=ts,
            ts_init=ts,
            instrument=self.instrument,
            interval="1m",
            open=D(open),
            high=D(high),
            low=D(low),
            close=D(close),
            volume=D(1),
        )
        self.rt.process([event])

    def long(self, quantity: str = "1", price: str = "100", **config: object) -> Executor:
        """Buy ``quantity`` at ``price`` with the position ``config`` (barriers and entry)."""
        barriers = {k: config.pop(k) for k in list(config) if k in Barriers.__slots__}
        position = PositionConfig(
            self.instrument, "buy", D(quantity), barriers=Barriers(**barriers), **config
        )
        executor = self.strategy.start(position)
        self.fill(self.sent[-1], quantity, price)
        return executor


def bracket() -> tuple[Session, Executor, OrderRequest]:
    """A long of 1 bought at 100: its stop at 95 is watched, its take profit rests at 105."""
    s = Session().start()
    executor = s.long(stop_loss=D("0.05"), take_profit=D("0.05"))
    entry, take_profit = s.sent  # no stop order: the broker could not keep it
    assert (take_profit.order_type, take_profit.price, take_profit.quantity) == (
        "limit",
        D(105),
        D(1),
    )
    assert take_profit.side is Side.SELL and is_reduce_only(take_profit)
    return s, executor, take_profit


# -- watched levels ------------------------------------------------------------------------


def test_ticks_through_a_watched_stop_close_once_after_the_take_profit_cancel():
    s, executor, take_profit = bracket()
    s.trade(at(1), "95.01")
    assert s.venue.canceled == [] and executor.status is Status.RUNNING
    s.trade(at(2), "94.99")
    # the take profit could still fill alongside a close: cancel it and wait for the answer
    assert s.venue.canceled == [take_profit.client_order_id] and len(s.sent) == 2
    s.end(take_profit)
    close = s.sent[2]
    assert (close.order_type, close.side, close.quantity) == ("market", Side.SELL, D(1))
    assert is_reduce_only(close)
    s.fill(close, "1", "94.9")
    s.trade(at(3), "90")
    assert len(s.sent) == 3 and s.rt.accounting.quantity(HL) == 0  # one close, no flip
    assert executor.close_type is CloseType.STOP_LOSS and executor.warnings == []
    assert executor.reason == "stop level 95.00 reached (price 94.99)"
    assert executor.realized == D("-5.1")


def test_a_bar_that_gaps_through_a_watched_stop_closes_after_that_bar():
    s = Session().start()
    executor = s.long(stop_loss=D("0.05"), take_profit=D("0.05"))
    take_profit = s.sent[1]
    s.bar(at(60), "99", "101", "95.5", "96")  # the bar of the fill: judged at its close
    assert s.venue.canceled == []
    s.bar(at(120), "93", "94", "92", "93.5")  # opens below the stop
    assert s.venue.canceled == [take_profit.client_order_id]
    s.end(take_profit)
    close = s.sent[2]
    assert (close.order_type, close.quantity) == ("market", D(1))
    s.fill(close, "1", "93.4")
    assert executor.close_type is CloseType.STOP_LOSS and s.rt.accounting.quantity(HL) == 0
    assert executor.reason == "stop level 95.00 reached (bar low 92, high 94)"


def test_a_take_profit_that_fills_while_the_stop_cancels_it_ends_the_executor_without_a_close():
    s, executor, take_profit = bracket()
    s.trade(at(1), "94")
    assert s.venue.canceled == [take_profit.client_order_id]
    s.fill(take_profit, "1", "105")  # it had filled before the cancel reached the venue
    s.end(take_profit, S.FILLED)
    s.trade(at(2), "93")
    assert len(s.sent) == 2 and s.rt.accounting.quantity(HL) == 0
    assert executor.close_type is CloseType.TAKE_PROFIT and executor.realized == D(5)


def test_a_stop_after_a_partly_filled_take_profit_closes_only_the_rest():
    s, executor, take_profit = bracket()
    s.fill(take_profit, "0.4", "105")
    s.trade(at(1), "94.5")
    s.end(take_profit)  # canceled with 0.4 of 1 filled
    close = s.sent[2]
    assert close.quantity == D("0.6")
    s.fill(close, "0.6", "94.4")
    assert s.rt.accounting.quantity(HL) == 0 and executor.close_type is CloseType.STOP_LOSS
    assert executor.realized == D("0.4") * 5 + D("0.6") * D("-5.6")


TRAIL_TICKS = ("99", "97.9", "103", "106", "103.89", "103.88")


def test_a_watched_trailing_stop_activates_trails_and_fires_where_the_venue_would():
    s = Session().start()
    executor = s.long(trailing_delta=D("0.02"), trailing_activation=D("0.03"))
    assert len(s.sent) == 1  # nothing rests: the trail is watched
    for second, price in enumerate(TRAIL_TICKS[:5], 1):
        s.trade(at(second), price)
    # 97.9 is over 2 % below the entry but the trail starts at 103; from 106 its level is
    # 106 - 2 % = 103.88
    assert len(s.sent) == 1
    s.trade(at(6), TRAIL_TICKS[5])
    close = s.sent[1]
    assert (close.order_type, close.side, close.quantity) == ("market", Side.SELL, D(1))
    assert executor.reason == "trail level 103.88 reached (price 103.88)"
    s.fill(close, "1", "103.88")
    assert executor.close_type is CloseType.TRAILING_STOP

    # the same executor on a simulated venue, which keeps the trailing order and emulates it
    venue = SimulatedVenue(lambda _instrument: RULES)
    sim = Runtime(rules={"*": RULES}, venue=venue, initial_cash=D(10_000))
    strategy = sim.add_strategy(RuntimeExecutorStrategy("ex", [HL]))
    reports: list[OrderEvent] = []
    sim.bus.subscribe(OrderEvent, reports.append)
    sim.start(T0)
    config = PositionConfig(
        HL, "buy", D(1), barriers=Barriers(trailing_delta="0.02", trailing_activation="0.03")
    )
    emulated = strategy.start(config)
    for second, price in enumerate(("100", *TRAIL_TICKS)):
        ts = at(second)
        sim.process([TradeTick(ts_event=ts, ts_init=ts, instrument=HL, price=D(price), size=D(1))])
    (trigger,) = [e for e in reports if e.state is S.TRIGGERED]
    assert trigger.ts_event == at(6) and trigger.reason == "trigger 103.88 reached at 103.88"
    assert emulated.close_type is CloseType.TRAILING_STOP


# -- which price a watched level is judged at ------------------------------------------------


def test_a_tick_of_another_instrument_does_not_judge_the_stop_on_an_old_bar_close():
    s = Session(instruments=(HL, BN)).start()
    s.bar(at(60), "91", "92", "89", "90")  # HL's newest price, from before the entry
    executor = s.long(stop_loss=D("0.05"))
    s.trade(at(61), "50000", BN)
    assert executor.status is Status.RUNNING and len(s.sent) == 1
    s.trade(at(62), "94.9")  # HL's own trade, after the entry
    assert executor.close_type is None and len(s.sent) == 2  # the close went out


def test_a_quote_after_an_old_trade_is_judged_at_its_mid():
    s = Session().start()
    s.trade(at(1), "90")  # before the entry
    executor = s.long(stop_loss=D("0.05"))
    s.quote(at(2), "99.9", "100.1")
    assert executor.status is Status.RUNNING and len(s.sent) == 1
    s.quote(at(3), "94.8", "95.0")
    assert executor.reason == "stop level 95.00 reached (price 94.9)"


def test_a_one_sided_book_gives_no_price_to_a_watched_stop():
    s = Session().start()
    executor = s.long(stop_loss=D("0.05"))
    s.quote(at(1), "0", "100")  # no bids: no mid, not half the ask
    assert executor.status is Status.RUNNING and len(s.sent) == 1


def test_the_bar_in_which_the_level_was_set_is_judged_at_its_close_only():
    # a limit buy filled at 95 in a bar that opened at 100: its high came before the fill
    s = Session().start()
    target = s.long(
        price="95", entry="limit", entry_price=D(95), take_profit=D("0.03"),
        take_profit_order="market",
    )  # fmt: skip
    s.bar(at(60), "100", "100", "94", "96")
    assert target.status is Status.RUNNING  # 96 is under the take profit at 97.85
    s.bar(at(120), "96", "98", "95.5", "97")
    assert target.reason == "take_profit level 97.85 reached (bar low 95.5, high 98)"

    s = Session().start()
    trail = s.long(price="95", entry="limit", entry_price=D(95), trailing_delta=D("0.02"))
    s.bar(at(60), "100", "100", "94", "96")  # folds 96, not the high of 100: level 94.08
    s.bar(at(120), "96", "97", "95.5", "96.5")  # above 94.08; then the high 97 gives 95.06
    assert trail.status is Status.RUNNING
    s.bar(at(180), "96", "96", "95", "95.5")
    assert trail.reason == "trail level 95.06 reached (bar low 95, high 96)"

    # a breakout buy at 100 in a bar whose low of 90 came before it
    s = Session().start()
    breakout = s.long(stop_loss=D("0.05"))
    s.bar(at(60), "91", "101", "90", "100")
    assert breakout.status is Status.RUNNING and len(s.sent) == 1


def test_a_dca_level_moved_by_a_new_fill_is_judged_afresh():
    s = Session().start()
    levels = [DcaLevel(D(1), price=D(100)), DcaLevel(D(1), price=D(96))]
    barriers = Barriers(take_profit=D("0.02"), take_profit_order="market")
    executor = s.strategy.start(DcaConfig(HL, "buy", levels, barriers=barriers))
    first, second = s.sent
    s.fill(first, "1", "100")  # take profit 102
    s.bar(at(60), "100", "101", "99", "100")
    s.fill(second, "1", "96")  # average 98: take profit 99.96, set in a bar that reaches 101
    s.bar(at(120), "99", "101", "95.5", "97")
    assert executor.status is Status.RUNNING and len(s.sent) == 2
    s.bar(at(180), "97", "100", "96.5", "99")
    assert executor.reason == "take_profit level 99.96 reached (bar low 96.5, high 100)"


# -- settlement, sessions and refusals --------------------------------------------------------


def hose(**barriers: Decimal) -> tuple[Session, Executor]:
    """100 HOSE:AAA bought at 20,000 VND on Monday 9 March at 10:00 (T+2: sellable on Wednesday
    at 13:00) through a broker of day orders only, as SSI and DNSE are."""
    s = Session(AAA, HOSE, start=ict(9, 9, 30), tifs=("day",)).start()
    s.rt.clock.advance_to(ict(9, 10))
    return s, s.long("100", "20000", **barriers)


def test_a_take_profit_goes_out_when_the_shares_are_released():
    s, executor = hose(take_profit=D("0.05"))
    assert len(s.sent) == 1  # the broker would refuse a sell of unsettled shares
    s.rt.clock.advance_to(ict(11, 12, 59))
    assert len(s.sent) == 1
    s.rt.clock.advance_to(ict(11, 13))
    take_profit = s.sent[1]
    assert (take_profit.order_type, take_profit.price, take_profit.quantity) == (
        "limit",
        D(21000),
        D(100),
    )
    assert s.rt.clock.now_ns == ict(11, 13) and executor.status is Status.RUNNING


def test_a_stop_reached_before_the_shares_settle_closes_when_they_do():
    s, executor = hose(stop_loss=D("0.05"))
    s.trade(ict(10, 10), "18950")  # Tuesday: through the stop at 19,000
    s.trade(ict(10, 10, 1), "18900")
    assert len(s.sent) == 1 and executor.status is Status.SHUTTING_DOWN
    (warning,) = s.notes("warning")
    assert warning == (
        "stop level 19000 reached (price 18950): 100 HOSE:AAA still held; the close waits: "
        "0 of 100 HOSE:AAA can be sold now: 100 settle at 2026-03-11 13:00 (T+2)"
    )
    s.rt.clock.advance_to(ict(11, 13))
    close = s.sent[1]
    assert (close.order_type, close.quantity) == ("market", D(100))
    s.fill(close, "100", "18800")
    assert executor.close_type is CloseType.STOP_LOSS and s.rt.accounting.quantity(AAA) == 0
    assert s.notes("error") == []


def test_dca_levels_settling_on_different_days_are_closed_as_each_settles():
    s = Session(AAA, HOSE, start=ict(9, 9, 30)).start()
    levels = [DcaLevel(D(100), price=D(20000)), DcaLevel(D(100), price=D(19500))]
    executor = s.strategy.start(DcaConfig(AAA, "buy", levels, barriers={"stop_loss": "0.1"}))
    first, second = s.sent
    s.rt.clock.advance_to(ict(9, 10))
    s.fill(first, "100", "20000")  # sellable Wednesday 13:00
    s.rt.clock.advance_to(ict(10, 10))
    s.fill(second, "100", "19500")  # sellable Thursday 13:00; average 19,750, stop 17,800
    s.trade(ict(11, 10), "17750")
    assert len(s.sent) == 2
    s.rt.clock.advance_to(ict(11, 13))
    assert s.sent[2].quantity == D(100)
    s.fill(s.sent[2], "100", "17700")
    s.rt.clock.advance_to(ict(12, 12, 59))
    assert len(s.sent) == 3
    s.rt.clock.advance_to(ict(12, 13))
    assert s.sent[3].quantity == D(100)
    s.fill(s.sent[3], "100", "17600")
    assert executor.close_type is CloseType.STOP_LOSS and s.rt.accounting.quantity(AAA) == 0
    # one per wait (Wednesday's lot, then Thursday's) and one as each close goes
    assert [m.split("; ")[-1] for m in s.notes("warning")[1::2]] == [
        "it waited since 2026-03-11 10:00",
        "it waited since 2026-03-11 13:00",
    ]
    assert len(s.notes("warning")) == 4


def settled_hose(**barriers: Decimal) -> tuple[Session, Executor]:
    """The :func:`hose` position on Thursday, its shares settled."""
    s, executor = hose(**barriers)
    s.rt.clock.advance_to(ict(12, 8))
    return s, executor


def test_a_stop_reached_in_the_opening_auction_closes_when_continuous_trading_starts():
    s, executor = settled_hose(stop_loss=D("0.05"))
    s.trade(ict(12, 9, 5), "18900")
    assert len(s.sent) == 1
    (warning,) = s.notes("warning")
    assert warning.endswith("the close waits: vn.hose takes no market orders now (opening_auction)")
    s.rt.clock.advance_to(ict(12, 9, 15))
    assert s.sent[1].order_type == "market" and s.rt.clock.now_ns == ict(12, 9, 15)


def test_a_stop_reached_in_the_lunch_break_closes_at_13_00():
    s, executor = settled_hose(stop_loss=D("0.05"))
    s.trade(ict(12, 11, 45), "18900")
    s.rt.clock.advance_to(ict(12, 12, 59))
    assert len(s.sent) == 1 and s.notes("warning")[0].endswith("(break)")
    s.rt.clock.advance_to(ict(12, 13))
    assert s.sent[1].quantity == D(100)


def test_a_node_on_daily_bars_closes_at_the_next_open_without_waiting_for_a_bar():
    s, executor = hose(stop_loss=D("0.05"))
    for day in (9, 10, 11):  # the fill's bar is judged at its close; none reaches 19,000
        s.bar(ict(day, 15), "20000", "20100", "19050", "20000")
    s.bar(ict(12, 15), "19500", "19600", "18900", "19000")  # Thursday's low is through it
    assert len(s.sent) == 1 and executor.status is Status.SHUTTING_DOWN
    assert s.notes("warning")[0].endswith("takes no market orders now (closed)")
    s.rt.clock.advance_to(ict(13, 9, 15))  # the alarm, not a bar, sends it on Friday at 09:15
    assert s.sent[1].order_type == "market" and s.rt.clock.now_ns == ict(13, 9, 15)


def test_a_take_profit_that_expires_at_the_close_goes_again_for_the_rest_at_the_next_open():
    s = Session(AAA, HOSE, start=ict(9, 9, 30), tifs=("day",)).start()
    s.rt.clock.advance_to(ict(9, 10))
    executor = s.long("300", "20000", take_profit=D("0.05"))
    s.rt.clock.advance_to(ict(11, 13))
    take_profit = s.sent[1]
    assert (take_profit.price, take_profit.quantity, take_profit.time_in_force) == (
        D(21000),
        D(300),
        "day",
    )
    s.rt.clock.advance_to(ict(11, 14))
    s.fill(take_profit, "100", "21000")
    s.rt.clock.advance_to(ict(11, 14, 45))
    s.end(take_profit, S.EXPIRED)  # the broker ends its day orders at the close
    assert len(s.sent) == 2 and executor.wake_ns == ict(12, 9)  # Thursday's opening auction
    s.rt.clock.advance_to(ict(12, 9))
    again = s.sent[2]
    assert (again.order_type, again.price, again.quantity, again.time_in_force) == (
        "limit",
        D(21000),
        D(200),
        "day",
    )
    assert is_reduce_only(again) and executor.status is Status.RUNNING
    assert not [w for w in executor.warnings if "expired" in w]


def test_a_limit_entry_that_expires_at_the_close_goes_again_for_the_rest_at_the_next_open():
    s = Session(AAA, HOSE, start=ict(9, 10), tifs=("day",)).start()
    barriers = Barriers(take_profit=D("0.05"))
    config = PositionConfig(
        AAA, "buy", D(300), entry="limit", entry_price=D(19900), barriers=barriers
    )
    executor = s.strategy.start(config)
    (entry,) = s.sent
    assert (entry.order_type, entry.price, entry.time_in_force) == ("limit", D(19900), "day")
    s.fill(entry, "100", "19900")
    s.rt.clock.advance_to(ict(9, 14, 45))
    s.end(entry, S.EXPIRED)
    assert len(s.sent) == 1 and executor.wake_ns == ict(10, 9)
    s.rt.clock.advance_to(ict(10, 9))
    again = s.sent[1]
    assert (again.side, again.order_type, again.price, again.quantity, again.time_in_force) == (
        Side.BUY,
        "limit",
        D(19900),
        D(200),
        "day",
    )
    assert executor.status is Status.RUNNING and executor.held == D(100)


def test_dca_levels_that_expire_at_the_close_go_again_for_the_rest_at_the_next_open():
    s = Session(AAA, HOSE, start=ict(9, 10), tifs=("day",)).start()
    levels = [DcaLevel(D(200), price=D(19900)), DcaLevel(D(100), price=D(19500))]
    executor = s.strategy.start(DcaConfig(AAA, "buy", levels, barriers={"stop_loss": "0.1"}))
    first, second = s.sent
    s.fill(first, "100", "19900")
    s.rt.clock.advance_to(ict(9, 14, 45))
    s.end(first, S.EXPIRED)
    s.end(second, S.EXPIRED)
    assert len(s.sent) == 2 and executor.wake_ns == ict(10, 9)
    s.rt.clock.advance_to(ict(10, 9))
    assert [(o.price, o.quantity, o.time_in_force) for o in s.sent[2:]] == [
        (D(19900), D(100), "day"),
        (D(19500), D(100), "day"),
    ]
    assert executor.status is Status.RUNNING


def test_grid_levels_that_expire_every_day_are_placed_again_each_morning():
    s = Session(AAA, HOSE, start=ict(9, 10), tifs=("day",)).start()
    s.trade(ict(9, 10), "20000")
    grid = GridConfig(AAA, "buy", D(19000), D(19900), levels=4, quantity_per_level=D(100))
    executor = s.strategy.start(grid)
    for day in (9, 10, 11, 12, 13):  # an expiry is no refusal: no level is ever disabled
        live = [o for o in s.sent if s.rt.oms.get(o.client_order_id).is_open]
        assert sorted(o.price for o in live) == [D(19000), D(19300), D(19600), D(19900)], day
        s.rt.clock.advance_to(ict(day, 14, 45))
        for order in live:
            s.end(order, S.EXPIRED)
        s.rt.clock.advance_to(ict(day, 23))
        assert not [o for o in s.sent if s.rt.oms.get(o.client_order_id).is_open]
        if day < 13:
            s.rt.clock.advance_to(ict(day + 1, 9))
    assert executor.status is Status.RUNNING


def band(s: Session, ts: int, floor: str, ceiling: str, reference: str) -> None:
    """The day's price band of ``s.instrument``, as a broker's feed sends it."""
    status = StatusEvent(
        ts_event=ts,
        ts_init=ts,
        instrument=s.instrument,
        status=InstrumentStatus.TRADING,
        reference=D(reference),
        floor=D(floor),
        ceiling=D(ceiling),
    )
    s.rt.process([status])


def upcom_long(**barriers: Decimal) -> tuple[Session, Executor]:
    """100 UPCOM:BBB bought at 20,000 VND on Monday at 10:00 through a broker without market
    orders on UPCoM (SSI, DNSE); Monday's band is 17,000 to 23,000."""
    s = Session(UPC, UPCOM, start=ict(9, 8), tifs=("day",), market_orders=False).start()
    band(s, ict(9, 8, 30), "17000", "23000", "20000")
    s.rt.clock.advance_to(ict(9, 10))
    return s, s.long("100", "20000", **barriers)


def test_where_the_broker_has_no_market_order_the_close_is_a_day_limit_at_the_floor():
    s, executor = upcom_long(stop_loss=D("0.05"))
    entry = s.sent[0]  # the market entry: a day limit at the ceiling
    assert (entry.order_type, entry.side, entry.price, entry.time_in_force) == (
        "limit",
        Side.BUY,
        D(23000),
        "day",
    )
    band(s, ict(11, 8, 30), "16600", "22400", "19500")  # Wednesday's band
    s.trade(ict(11, 13, 5), "18900")  # through the stop at 19,000; the shares are released
    close = s.sent[1]
    assert (close.order_type, close.side, close.price, close.quantity, close.time_in_force) == (
        "limit",
        Side.SELL,
        D(16600),
        D(100),
        "day",
    )
    assert is_reduce_only(close) and executor.status is Status.SHUTTING_DOWN
    assert [m for m in s.notes("warning") if "floor" in m] == [
        "position-1:close: market sell of 100 UPCOM:BBB sent as a day limit at the floor 16600 "
        "(its broker takes no market orders there); a limit at the band can rest unfilled in a "
        "locked market"
    ]


def test_where_the_broker_has_no_market_order_a_close_waits_for_the_days_band():
    s, executor = upcom_long(stop_loss=D("0.05"))
    s.trade(ict(11, 13, 5), "18900")  # Wednesday: Monday's band is no band
    s.trade(ict(11, 13, 6), "18800")
    assert len(s.sent) == 1 and executor.status is Status.SHUTTING_DOWN
    assert [m for m in s.notes("warning") if "the close waits" in m] == [
        "stop level 19000 reached (price 18900): 100 UPCOM:BBB still held; the close waits: the "
        "broker of UPCOM:BBB takes no market orders and today's price band of UPCOM:BBB is not "
        "known (no status with a floor, ceiling or reference)"
    ]
    band(s, ict(11, 13, 6) + 30 * NS, "16600", "22400", "19500")  # the close goes with it
    close = s.sent[1]
    assert (close.order_type, close.price, close.quantity) == ("limit", D(16600), D(100))
    s.fill(close, "100", "16600")
    assert executor.close_type is CloseType.STOP_LOSS and s.rt.accounting.quantity(UPC) == 0


def test_a_take_profit_the_kill_switch_cancelled_goes_again_after_the_re_arm():
    s, executor, take_profit = bracket()
    s.rt.kill_switch("test")
    assert s.venue.canceled == [take_profit.client_order_id]
    s.end(take_profit)  # the broker confirms the kill's cancel
    s.rt.clock.advance_to(executor.wake_ns)  # nothing goes while the switch is armed
    assert len(s.sent) == 2 and executor.status is Status.RUNNING
    s.rt.rearm()
    s.rt.clock.advance_to(executor.wake_ns)
    again = s.sent[2]
    assert (again.order_type, again.side, again.price, again.quantity) == (
        "limit",
        Side.SELL,
        D(105),
        D(1),
    )
    assert is_reduce_only(again) and executor.status is Status.RUNNING


def test_a_take_profit_cancelled_or_refused_at_the_broker_goes_again_after_a_pause():
    s, executor, take_profit = bracket()
    s.end(take_profit)  # cancelled at the broker; the position is still held
    assert executor.wake_ns == T0 + NS and len(s.sent) == 2  # a venue trading all day: 1 s
    assert s.notes("warning") == [
        "executor position-1: its take_profit order for 1 HYPERLIQUID:BTC was canceled; it "
        "goes again after a pause"
    ]
    s.rt.clock.advance_to(T0 + NS)
    again = s.sent[2]
    assert (again.order_type, again.price, again.quantity) == ("limit", D(105), D(1))
    s.end(again, S.REJECTED)  # refused this time: the pause doubles
    assert executor.wake_ns == T0 + 3 * NS
    s.rt.clock.advance_to(T0 + 3 * NS)
    assert len(s.sent) == 4 and executor.status is Status.RUNNING


def test_a_position_closed_outside_the_executor_ends_its_retries():
    s, executor, take_profit = bracket()
    s.trade(at(1), "94")
    s.end(take_profit)
    s.end(s.sent[2], S.REJECTED)  # the broker refuses the close; it is tried again in 1 s
    assert executor.wake_ns == at(2) and "ex/wake:position-1" in s.rt.clock.timer_names
    sold = s.rt.submit_order("by-hand", HL, Side.SELL, D(1), "market")
    s.fill(s.rt.oms.get(sold).request(), "1", "94")
    s.rt.clock.advance_to(at(2))
    assert len(s.sent) == 4 and executor.close_type is CloseType.STOP_LOSS
    assert executor.reason.endswith(
        "the account holds no long HYPERLIQUID:BTC position any more (closed outside this "
        "executor) while 1 were still to close"
    )
    assert "ex/wake:position-1" not in s.rt.clock.timer_names  # the alarm went with it


def test_a_stale_feed_arms_the_kill_switch_and_the_stop_closes_after_the_re_arm():
    s = Session(killswitch=KillConfig(stale_data_ms=5_000)).start()
    executor = s.long(stop_loss=D("0.05"), take_profit=D("0.05"))
    take_profit = s.sent[1]
    s.trade(at(1), "100")
    s.rt.clock.advance_to(at(10))
    s.rt.check_kill_triggers()
    assert s.rt.risk.killed and s.venue.canceled == [take_profit.client_order_id]
    s.end(take_profit)
    assert executor.status is Status.RUNNING  # still watching its stop
    for second in range(11, 200):  # the stop fires; nothing may leave during the kill
        s.trade(at(second), "94")
    assert len(s.sent) == 2 and s.rt.accounting.quantity(HL) == D(1)
    assert executor.status is Status.SHUTTING_DOWN
    assert [m for m in (e.message for e in s.logs) if "rejected" in m] == []
    (error,) = s.notes("error")
    assert error.startswith("stop level 95.00 reached (price 94): 1 HYPERLIQUID:BTC still held")
    assert "the close waits: kill switch active: " in error
    s.rt.rearm()
    s.rt.clock.advance_to(executor.wake_ns)  # checked again within 60 s
    close = s.sent[2]
    s.fill(close, "1", "94")
    assert s.rt.accounting.quantity(HL) == 0 and executor.close_type is CloseType.STOP_LOSS
    assert "ex/wake:position-1" not in s.rt.clock.timer_names


def test_a_restart_names_the_position_no_executor_protects():
    s = Session()
    s.rt.seed_ledger(D(10_000), [venue_position(HL, "0.5")], T0)
    s.start()
    (warning,) = [e for e in s.logs if e.source == "ex"]
    assert warning.level == "warning"
    assert warning.message.startswith(
        f"0.5 {HL} is held at start and no executor manages it (executors are not restored "
        "after a restart)"
    )


# -- the rest of the stack ----------------------------------------------------------------


def test_a_dca_exit_resized_without_amendments_is_resent_when_the_cancel_is_confirmed():
    s = Session().start()
    levels = [DcaLevel(D(1), price=D(100)), DcaLevel(D(1), price=D(90))]
    barriers = Barriers(take_profit=D("0.05"), stop_loss=D("0.2"))
    executor = s.strategy.start(DcaConfig(HL, "buy", levels, barriers=barriers))
    first, second = s.sent
    s.fill(first, "1", "100")
    old = s.sent[2]
    assert (old.price, old.quantity) == (D(105), D(1))  # stop watched at 80
    s.fill(second, "1", "90")  # average 95: take profit 99.75 for 2, stop 76
    # the venue cannot amend, and would count the old order and a new one together
    assert s.venue.canceled == [old.client_order_id] and len(s.sent) == 3
    s.end(old)
    new = s.sent[3]
    assert (new.order_type, new.price, new.quantity) == ("limit", D("99.75"), D(2))
    assert is_reduce_only(new) and s.rt.oms.get(new.client_order_id).state is S.SUBMITTED
    s.trade(at(1), "77")  # under the first stop (80), above the re-priced one
    assert len(s.sent) == 4 and executor.status is Status.RUNNING
    s.trade(at(2), "75.9")
    s.end(new)
    close = s.sent[4]
    assert (close.order_type, close.quantity) == ("market", D(2))
    assert executor.reason == "stop level 76.0 reached (price 75.9)"


def test_a_conditional_or_linked_order_the_broker_cannot_keep_is_refused_before_it_is_sent():
    s = Session(killswitch=KillConfig(reject_rate=0.5, reject_min_orders=1)).start()

    def send(order_type: str, price: Decimal | None, spec: OrderSpec) -> ManagedOrder:
        cid = s.rt.submit_order("s", HL, Side.SELL, D(1), order_type, price, "gtc", spec=spec)
        return s.rt.oms.get(cid)

    stop = send("STOP", None, OrderSpec(trigger_price=D(95)))
    assert stop.state is S.REJECTED
    assert stop.reason.startswith(
        f"STOP orders are not held by the broker of {HL} and a broker venue does not emulate "
        "them: watch the price in the strategy"
    )
    oco = send("limit", D(105), OrderSpec(contingency=Contingency(ContingencyKind.OCO, "G1")))
    assert oco.reason.startswith(f"OCO links are not held by the broker of {HL}")
    child = Contingency(ContingencyKind.OUO, "G2", parent_id="VQ-1")
    assert send("limit", D(105), OrderSpec(contingency=child)).reason.startswith(
        f"OUO and OTO links are not held by the broker of {HL}"
    )
    # refused here: nothing reached the venue, so its reject rate did not trip the kill switch
    assert s.venue.submitted == [] and not s.rt.risk.killed
    s.rt.risk.venue_holds = lambda _instrument, kind: kind == "STOP"  # a broker that says so
    assert send("STOP", None, OrderSpec(trigger_price=D(95))).state is S.SUBMITTED
    assert [o.order_type for o in s.venue.submitted] == ["STOP"]


def test_a_time_in_force_or_post_only_order_the_broker_does_not_take_is_refused_before_it_is_sent():
    kill = KillConfig(reject_rate=0.5, reject_min_orders=1)
    s = Session(AAA, HOSE, start=ict(9, 10), tifs=("day",), killswitch=kill).start()

    def send(tif: str, spec: OrderSpec | None = None) -> ManagedOrder:
        cid = s.rt.submit_order("s", AAA, Side.BUY, D(100), "limit", D(19900), tif, spec=spec)
        return s.rt.oms.get(cid)

    gtc = send("gtc")
    assert gtc.state is S.REJECTED and gtc.reason == (
        "time in force 'gtc' is not taken by the broker of HOSE:AAA, which takes day only: "
        "use tif='day'"
    )
    assert send("day", OrderSpec(post_only=True)).reason == (
        "post-only orders are not taken by the broker of HOSE:AAA: send a plain limit order "
        "(an executor's entry='limit')"
    )
    # refused here: nothing reached the venue, so its reject rate did not trip the kill switch
    assert s.venue.submitted == [] and not s.rt.risk.killed
    assert send("day").state is S.SUBMITTED and len(s.venue.submitted) == 1


def test_a_status_without_prices_keeps_the_days_band_and_an_earlier_days_band_is_none():
    hpg, bbb = "HOSE:HPG", "HOSE:BBB"
    s = Session(AAA, HOSE, start=ict(9, 8), instruments=(AAA, hpg, bbb)).start()
    feeds = {
        symbol: ssi._Mapper({symbol: "HOSE"}, frozenset({"status"}), D(1), D(1000))
        for symbol in ("AAA", "BBB")
    }  # BBB's feed sends no session flag: its last status is Monday's band

    def ssi_band(symbol: str, date: str, ceiling: str, floor: str, ref: str) -> None:
        data = {"s": symbol, "b": "HOSE", "t": date, "ce": ceiling, "fl": floor, "ref": ref}
        frame = {"topic": f"market.{symbol}", "data": data}
        s.rt.process(feeds[symbol].map(frame, s.rt.clock.now_ns))

    def dnse_event(kind: str, ts: int, **fields: object) -> None:
        msg = {"T": kind, "marketId": "STO", "boardId": "G1", "symbol": "HPG"} | fields
        msg["time"] = {"Seconds": ts // NS, "Nanos": 0}
        s.rt.process(dnse.data_events(msg, ts_init=ts))

    def buy(instrument: str, price: str) -> ManagedOrder:
        cid = s.rt.submit_order("s", instrument, Side.BUY, D(100), "limit", D(price), "day")
        return s.rt.oms.get(cid)

    s.rt.clock.advance_to(ict(9, 8, 30))
    ssi_band("AAA", "2026/03/09", "21.40", "18.60", "20.00")
    ssi_band("BBB", "2026/03/09", "21.40", "18.60", "20.00")
    secdef = {"basicPrice": 94.1, "ceilingPrice": 100.6, "floorPrice": 87.6}
    dnse_event("sd", ict(9, 8, 30), **secdef, securityStatus="NO_HALT")
    s.rt.clock.advance_to(ict(9, 9))
    flag = {"b": "HOSE", "t": "2026/03/09 09:00:00", "f": "ATO"}  # the opening auction
    s.rt.process(feeds["AAA"].map({"topic": "market.flag", "data": flag}, ict(9, 9)))
    auction = {"closePrice": 0, "expectedTradePrice": 94.1, "expectedTradeQuantity": 2000}
    dnse_event("e", ict(9, 9, 5), **auction)
    assert s.rt.cache.status(AAA).floor is None and s.rt.cache.status(hpg).floor is None
    assert buy(AAA, "21500").reason == "price 21500 is above the ceiling 21400"
    assert buy(hpg, "100700").reason == "price 100700 is above the ceiling 100600"
    s.rt.clock.advance_to(ict(10, 8, 45))  # Tuesday, before its band: Monday's is no band
    assert s.rt.risk.price_band(bbb) is None
    assert buy(bbb, "21500").state is S.SUBMITTED
    ssi_band("BBB", "2026/03/10", "22.40", "19.50", "21.00")
    assert buy(bbb, "22500").reason == "price 22500 is above the ceiling 22400"


def test_a_node_watches_an_executor_stop_on_a_broker_without_stop_orders(tmp_path):
    broker = FakeBroker()  # ProviderInfo.conditional_orders empty, reduce_only false
    broker.info = replace(broker.info, time_in_force=("day",))  # day orders only, as SSI's

    class Feed(FakeFeed):
        async def stream(self, symbols, channels):
            yield quote(HL, "99.9", "100.1")
            await until(lambda: any(o.order_type == "limit" for o in broker.resting.values()))
            yield quote(HL, "94.8", "95.0")  # mid 94.9: through the stop at 95
            await asyncio.sleep(30)

    node = TradingNode(
        node_config(),
        base_dir=tmp_path,
        rules={"*": RULES},
        provider_factory=factory(Feed([]), **{"fake-broker": broker}),
    )
    strategy = node.runtime.add_strategy(RuntimeExecutorStrategy("ex", [HL]))
    traded = []  # what the node names to a broker that asks, before it reads positions
    broker.expect_instruments = traded.extend

    async def scenario():
        assert traded == [HL]
        barriers = Barriers(stop_loss=D("0.05"), take_profit=D("0.05"))
        executor = strategy.start(PositionConfig(HL, "buy", D(1), barriers=barriers))
        await until(lambda: executor.is_done)
        assert executor.close_type is CloseType.STOP_LOSS

    asyncio.run(drive(node, scenario))
    assert [(o.order_type, o.side, o.time_in_force) for o in broker.submitted] == [
        ("market", Side.BUY, "day"),
        ("limit", Side.SELL, "day"),
        ("market", Side.SELL, "day"),
    ]
    assert broker.book[HL][0] == 0 and broker.resting == {}


# -- orders that end, fills that trail, prices that mislead -----------------------------------


def test_an_entry_that_fills_across_its_timeout_cancel_is_closed_before_the_executor_ends():
    s = Session().start()
    config = PositionConfig(
        HL, "buy", D(10), entry="limit", entry_price=D(100), entry_timeout=1,
        barriers=Barriers(stop_loss=D("0.05")),
    )  # fmt: skip
    executor = s.strategy.start(config)
    (entry,) = s.sent
    s.bar(at(60), "101", "101", "100.5", "101")  # one bar: the entry times out
    assert s.venue.canceled == [entry.client_order_id]
    assert executor.status is Status.SHUTTING_DOWN  # until the broker confirms the cancel
    s.fill(entry, "10", "100")  # the fill crossed the cancel
    close = s.sent[1]
    assert (close.side, close.order_type, close.quantity) == (Side.SELL, "market", D(10))
    s.fill(close, "10", "99.5")
    assert executor.close_type is CloseType.ENTRY_TIMEOUT and s.rt.accounting.quantity(HL) == 0
    assert s.notes("error") == []


def test_a_fill_reported_after_the_end_of_its_order_reopens_the_executor_to_close_it():
    s = Session().start()
    executor = s.strategy.start(PositionConfig(HL, "buy", D(10), entry="limit", entry_price=D(100)))
    (entry,) = s.sent
    s.strategy.orchestrator.stop(s.strategy.port, executor.id)
    s.end(entry)  # the broker confirms the cancel with nothing filled
    assert executor.close_type is CloseType.EARLY_STOP
    s.fill(entry, "4", "100")  # and reports a fill of 4 after all
    assert s.notes("error") == [
        "executor position-1 had ended (early_stop) when 4 HYPERLIQUID:BTC filled on its entry "
        "order; it closes them"
    ]
    close = s.sent[1]
    assert (close.side, close.order_type, close.quantity) == (Side.SELL, "market", D(4))
    s.fill(close, "4", "100")
    assert executor.close_type is CloseType.EARLY_STOP and s.rt.accounting.quantity(HL) == 0


def test_a_dca_stop_closes_a_level_that_fills_across_its_cancel():
    s = Session().start()
    s.rt.risk.native_reduce_only = lambda _instrument: True
    levels = [DcaLevel(D(10), price=D(100)), DcaLevel(D(10), price=D(95))]
    executor = s.strategy.start(DcaConfig(HL, "buy", levels, barriers={"stop_loss": "0.1"}))
    first, second = s.sent
    s.fill(first, "10", "100")  # stop at 90
    s.trade(at(1), "89")
    close = s.sent[2]
    assert close.quantity == D(10) and s.venue.canceled == [second.client_order_id]
    s.fill(close, "10", "89")
    assert executor.status is Status.SHUTTING_DOWN  # the second level's cancel is unconfirmed
    s.fill(second, "10", "95")  # it filled before the cancel landed
    rest = s.sent[3]
    assert (rest.side, rest.order_type, rest.quantity) == (Side.SELL, "market", D(10))
    s.fill(rest, "10", "89")
    assert executor.close_type is CloseType.STOP_LOSS and s.rt.accounting.quantity(HL) == 0
    assert s.notes("error") == []


def test_a_cancel_reported_with_fills_still_to_come_waits_for_them_before_the_close():
    s = Session().start()
    executor = s.long("10", stop_loss=D("0.05"), take_profit=D("0.05"))
    take_profit = s.sent[1]
    s.trade(at(2), "94")  # the stop: the take profit is cancelled first
    s.end(take_profit, filled="4")  # its fills of 4 travel on another channel
    assert len(s.sent) == 2  # a close sized from 10 would sell 4 too many
    s.fill(take_profit, "4", "105")
    close = s.sent[2]
    assert (close.side, close.quantity) == (Side.SELL, D(6))
    s.fill(close, "6", "94")
    assert executor.close_type is CloseType.STOP_LOSS and s.rt.accounting.quantity(HL) == 0


def test_an_expired_day_entry_reported_with_fills_still_to_come_goes_again_for_the_rest():
    s = Session(AAA, HOSE, start=ict(9, 10), tifs=("day",)).start()
    config = PositionConfig(AAA, "buy", D(300), entry="limit", entry_price=D(19900))
    executor = s.strategy.start(config)
    (entry,) = s.sent
    s.rt.clock.advance_to(ict(9, 14, 45))
    s.end(entry, S.EXPIRED, filled="100")
    s.fill(entry, "100", "19900")
    s.rt.clock.advance_to(ict(10, 9))
    again = s.sent[1]
    assert (again.side, again.price, again.quantity) == (Side.BUY, D(19900), D(200))
    assert executor.held == D(100)


def test_fills_that_do_not_come_ask_for_a_reconcile_pass_and_are_logged_once():
    s = Session(reconcile=ReconcileConfig(interval_s=0)).start()
    executor = s.long("10", stop_loss=D("0.05"), take_profit=D("0.05"))
    take_profit = s.sent[1]
    s.trade(at(2), "94")
    s.end(take_profit, filled="4")
    assert not s.rt.reconciler.due(s.rt.clock.now_ns)
    s.rt.clock.advance_to(at(30))
    assert s.rt.reconciler.due(s.rt.clock.now_ns)
    assert s.notes("error") == [
        f"{take_profit.client_order_id}: the venue reported it canceled with 4 HYPERLIQUID:BTC "
        "filled, but fills of only 0 arrived in 5 s; its executor waits for the rest before it "
        "acts on the end; a reconcile pass is requested"
    ]
    assert len(s.sent) == 2 and executor.status is Status.SHUTTING_DOWN


def sells(s: Session) -> list[OrderRequest]:
    return [o for o in s.sent if o.side is Side.SELL]


def test_a_grid_take_profit_waits_for_its_shares_and_a_refused_one_backs_off():
    s = Session(AAA, HOSE, start=ict(9, 10), tifs=("day",)).start()
    s.trade(ict(9, 10), "20500")
    grid = GridConfig(AAA, "buy", D(20000), D(21000), levels=3, quantity_per_level=D(100))
    executor = s.strategy.start(grid)
    (level,) = s.sent
    s.fill(level, "100", "20000")
    for k in range(1, 121):  # an hour of ticks on Monday: the broker would refuse each sell
        s.trade(ict(9, 10) + k * 30 * NS, "20500")
    assert sells(s) == []
    s.rt.clock.advance_to(ict(11, 13))  # the shares settle
    (take_profit,) = sells(s)
    assert (take_profit.price, take_profit.quantity) == (D(20500), D(100))
    s.end(take_profit, S.REJECTED, reason="not enough sellable shares")
    s.trade(ict(11, 13) + NS // 2, "20500")
    assert len(sells(s)) == 1  # not again at the next tick
    s.rt.clock.advance_to(ict(11, 13) + NS)
    assert len(sells(s)) == 2 and executor.status is Status.RUNNING


def test_a_grid_sends_nothing_while_the_kill_switch_is_armed_and_loses_no_level():
    s = Session().start()
    s.trade(at(0), "101")
    grid = GridConfig(HL, "buy", D(90), D(110), levels=5, quantity_per_level=D(1))
    executor = s.strategy.start(grid)
    nearest = s.sent[0]
    s.fill(nearest, "1", str(nearest.price))  # its take profit goes out
    s.rt.kill_switch("test")
    for order in list(s.sent):
        if s.rt.oms.get(order.client_order_id).is_open:
            s.end(order)  # the broker confirms the kill's cancels
    sent = len(s.sent)
    for k in range(1, 601):
        s.trade(at(k), "101")
    assert len(s.sent) == sent and [level.rejects for level in executor.levels] == [0] * 5
    s.rt.rearm()
    s.trade(at(700), "101")
    assert executor.level_states() == [
        "open_order_placed", "open_order_placed", "close_order_placed", "not_active",
        "not_active",
    ]  # fmt: skip


def test_an_order_that_expires_at_once_is_not_sent_again_at_once():
    s, executor, take_profit = bracket()  # a broker of gtc orders: no expiry is a day's end
    s.end(take_profit, S.EXPIRED, reason="expired to prevent a self trade")
    assert len(s.sent) == 2 and executor.wake_ns == T0 + NS  # a pause, as for a refusal

    s = Session().start()
    s.rt.risk.venue_post_only = lambda _instrument: True
    maker = s.strategy.start(
        PositionConfig(HL, "buy", D(1), entry="limit_maker", entry_price=D(100))
    )
    s.end(s.sent[0], S.EXPIRED, reason="would take")
    assert len(s.sent) == 1 and maker.close_type is CloseType.FAILED  # an entry does not return

    s = Session().start()
    levels = [DcaLevel(D(1), price=D(100))]
    dca = s.strategy.start(DcaConfig(HL, "buy", levels, barriers={"take_profit": "0.05"}))
    s.end(s.sent[0], S.EXPIRED)
    s.rt.clock.advance_to(at(120))
    assert len(s.sent) == 1 and dca.rungs[0].state == "dead"


def test_a_day_order_that_expires_before_the_close_by_the_nodes_clock_goes_next_morning():
    s = Session(AAA, HOSE, start=ict(9, 9, 20), tifs=("day",)).start()
    s.trade(ict(9, 9, 20), "20000")
    executor = s.strategy.start(
        PositionConfig(AAA, "buy", D(100), barriers=Barriers(take_profit=D("0.05")))
    )
    s.fill(s.sent[0], "100", "20000")
    s.trade(ict(11, 13, 1), "20000")  # the shares settled: the take profit goes
    take_profit = s.sent[1]
    s.rt.clock.advance_to(ict(11, 14, 45) - NS // 2)  # the node's clock is behind the venue's
    s.end(take_profit, S.EXPIRED)
    assert len(s.sent) == 2  # its session looks open, but the venue's has ended
    s.rt.clock.advance_to(ict(11, 14, 45) + NS)
    assert len(s.sent) == 2 and executor.wake_ns == ict(12, 9)
    s.rt.clock.advance_to(ict(12, 9))
    again = s.sent[2]
    assert (again.price, again.quantity, again.time_in_force) == (D(21000), D(100), "day")


def one_sided(s: Session, ts: int, bid: str | None, ask: str | None) -> None:
    quote = QuoteTick(
        ts_event=ts,
        ts_init=ts,
        instrument=s.instrument,
        bid=None if bid is None else D(bid),
        bid_size=D(5),
        ask=None if ask is None else D(ask),
        ask_size=D(5),
    )
    s.rt.process([quote])


def test_a_watched_stop_is_judged_on_the_book_and_on_the_newest_of_trade_and_quote():
    s = Session().start()
    executor = s.long(stop_loss=D("0.05"))
    book = BookSnapshot(
        ts_event=at(1),
        ts_init=at(1),
        instrument=HL,
        bids=(BookLevel(price=D("49.9"), size=D(5)),),
        asks=(BookLevel(price=D("50.1"), size=D(5)),),
    )
    s.rt.process([book])  # a feed of the order book only
    assert executor.reason == "stop level 95.00 reached (price 50.0)"
    s = Session().start()
    executor = s.long(stop_loss=D("0.05"))
    s.trade(at(1), "100")
    s.quote(at(2), "49.9", "50.1")  # newer than the trade
    assert executor.reason == "stop level 95.00 reached (price 50.0)"


def hand_fill(s: Session, side: Side, quantity: str) -> None:
    """A fill of another strategy (or a person) booked on the same account."""
    now = s.rt.clock.now_ns
    hand = FillEvent(
        ts_event=now, ts_init=now, client_order_id="by-hand", instrument=s.instrument,
        side=side, price=D(100), quantity=D(quantity), trade_id=f"hand-{now}",
    )  # fmt: skip
    for event in s.rt.accounting.apply_fill(hand):
        s.rt.bus.publish(event)


def test_a_wide_or_one_sided_quote_fires_a_stop_only_after_a_trade_through_it_or_limit_down():
    for bid, ask in (("1", "101"), ("91", "101"), ("91", None), (None, "50")):
        s = Session().start()  # a venue without a price band: a quote alone proves nothing
        s.trade(at(0.5), "100")
        executor = s.long(stop_loss=D("0.05"))
        for k in range(1, 30):
            one_sided(s, at(k), bid, ask)
        assert executor.status is Status.RUNNING, (bid, ask)

    s = Session(AAA, HOSE, start=ict(9, 9, 20), tifs=("day",)).start()
    band(s, ict(9, 9, 20), "18600", "21400", "20000")
    s.trade(ict(9, 9, 21), "20000")
    executor = s.long("100", "20000", stop_loss=D("0.05"))  # the stop at 19,000
    band(s, ict(12, 8, 50), "18600", "21400", "20000")
    for ts, bid, ask in (
        (ict(12, 9, 1), "18600", None),  # the opening auction: a stray bid at the floor
        (ict(12, 9, 2), None, "18600"),  # ... and a sale at the floor
        (ict(12, 10), "18700", None),  # continuous trading: a lone bid
        (ict(12, 11, 45), "18700", None),  # the lunch break
        (ict(12, 14, 31), None, "18600"),  # the closing auction: one lot offered at the floor
    ):
        one_sided(s, ts, bid, ask)
        assert executor.status is Status.RUNNING, (ts, bid, ask)
    band(s, ict(13, 8, 50), "18600", "21400", "20000")
    one_sided(s, ict(13, 10), None, "18600")  # Friday 10:00: only offers, at the floor
    # the trade at 20,000 was made before the entry: no last trade counts for the stop
    assert executor.reason == "stop level 19000 reached (bid None, ask 18600, last trade None)"


def test_a_held_position_without_a_usable_price_is_logged_once_and_again_after_a_gap():
    s = Session().start()
    s.long(stop_loss=D("0.05"))
    s.trade(at(1), "100")

    def blind() -> list[str]:
        return [m for m in s.notes("warning") if "no usable price" in m]

    for k in range(2, 400):  # only asks above the stop: they say nothing of where it is
        one_sided(s, at(k), None, "100")
    assert blind() == [
        "executor position-1: 1 HYPERLIQUID:BTC held and no usable price of it for 300 s, so "
        "its watched levels (stop at 95.00) are not checked; check the market data"
    ]
    s.trade(at(400), "100")
    for k in range(401, 702):
        one_sided(s, at(k), None, "100")
    assert len(blind()) == 2


def test_a_take_profit_above_the_days_ceiling_waits_for_the_next_days_band():
    s = Session(AAA, HOSE, start=ict(9, 9, 20), tifs=("day",)).start()
    band(s, ict(9, 9, 20), "18600", "21400", "20000")
    executor = s.strategy.start(
        PositionConfig(AAA, "buy", D(100), barriers=Barriers(take_profit=D("0.10")))
    )
    s.fill(s.sent[0], "100", "20000")  # take profit 22,000
    band(s, ict(11, 8, 50), "19100", "21900", "20500")
    s.rt.clock.advance_to(ict(11, 13, 5))  # sellable from 13:00, but above Wednesday's ceiling
    assert len(s.sent) == 1 and executor.wake_ns == ict(12, 9)
    assert not [o for o in s.rt.oms.orders() if o.state is S.REJECTED]
    band(s, ict(12, 8, 50), "20000", "23000", "21500")
    s.rt.clock.advance_to(ict(12, 9))
    take_profit = s.sent[1]
    assert (take_profit.side, take_profit.price, take_profit.quantity) == (
        Side.SELL,
        D(22000),
        D(100),
    )
    s.end(take_profit, S.REJECTED, reason="margin")  # refused: it goes again on Friday
    assert executor.wake_ns == ict(13, 9) and len(s.sent) == 2


def test_market_data_from_before_the_level_or_without_meaning_does_not_fire_a_stop():
    def bar(s: Session, ts_event: int, ts_init: int, interval: str, low: str, close: str) -> None:
        s.rt.process(
            [
                BarEvent(
                    ts_event=ts_event, ts_init=ts_init, instrument=HL, interval=interval,
                    open=D(100), high=D(101), low=D(low), close=D(close), volume=D(1),
                )
            ]
        )  # fmt: skip

    def trade(s: Session, ts_event: int, price: str) -> None:
        s.rt.process(
            [TradeTick(ts_event=ts_event, ts_init=at(1), instrument=HL, price=D(price), size=D(1))]
        )

    feeds = {
        "a stub bid": lambda s: s.quote(at(1), "1", "101"),
        "a crossed quote": lambda s: s.quote(at(1), "100.2", "1"),
        "a trade at 0": lambda s: trade(s, at(1), "0"),
        "a trade made before the fill": lambda s: trade(s, T0 - 5 * NS, "94"),
        "a bar that closed before the fill": lambda s: bar(s, T0, at(2), "1m", "93", "94"),
        "a daily bar beside minute bars": lambda s: (
            bar(s, at(60), at(60), "1m", "99", "100"),
            bar(s, at(120), at(120), "1d", "89", "100"),
        ),
    }
    for name, feed in feeds.items():
        s = Session().start()
        executor = s.long(stop_loss=D("0.05"))
        feed(s)
        assert executor.status is Status.RUNNING and len(s.sent) == 1, name


def test_a_post_only_grid_level_refused_for_crossing_is_not_given_up():
    s = Session().start()
    s.rt.risk.venue_post_only = lambda _instrument: True
    s.trade(at(0), "101")
    grid = GridConfig(
        HL, "buy", D(90), D(110), levels=5, quantity_per_level=D(1), max_open_orders=1,
        post_only=True,
    )  # fmt: skip
    executor = s.strategy.start(grid)
    for k in range(1, 10):  # every quote it sends would cross
        s.end(s.sent[-1], S.REJECTED, reason="would cross", code=WOULD_TAKE)
        s.rt.clock.advance_to(at(60 * k))
        s.trade(at(60 * k), "101")
    assert [level.rejects for level in executor.levels] == [0] * 5
    assert len(s.sent) == 10 and s.notes("warning") == []
    s.end(s.sent[-1], S.REJECTED, reason="insufficient margin")  # a refusal counts
    assert sorted(level.rejects for level in executor.levels) == [0, 0, 0, 0, 1]


def test_a_stopping_strategy_names_each_position_its_executors_still_hold():
    s, executor, take_profit = bracket()
    s.rt.stop()
    assert s.notes("warning") == [
        "executor position-1 stops with 1 HYPERLIQUID:BTC held: its stop at 95.00 no longer "
        "watched; its orders at the broker are cancelled at shutdown unless "
        "run.cancel_on_shutdown is false; protect or close the position at the broker"
    ]


def test_a_take_profit_cancelled_by_the_shutdown_is_not_announced_to_go_again():
    s, executor, take_profit = bracket()
    s.rt.close_sends()  # the node refuses new orders, then cancels the open ones
    s.end(take_profit)
    s.trade(at(1), "100")
    assert sells(s) == [take_profit] and s.notes("warning") == []
    s.rt.stop()
    (note,) = s.notes("warning")
    assert note.startswith("executor position-1 stops with 1 HYPERLIQUID:BTC held")


def test_an_executor_whose_position_was_sold_outside_it_ends_without_selling_again():
    s, executor, take_profit = bracket()
    s.end(take_profit)  # cancelled at the broker, and the position sold there by hand
    now = s.rt.clock.now_ns
    hand = FillEvent(
        ts_event=now, ts_init=now, client_order_id="by-hand", instrument=HL, side=Side.SELL,
        price=D(100), quantity=D(1), trade_id="hand-1",
    )  # fmt: skip
    for event in s.rt.accounting.apply_fill(hand):  # adopted by the reconcile
        s.rt.bus.publish(event)
    s.trade(at(1), "100")
    assert executor.close_type is CloseType.EARLY_STOP
    assert s.notes("warning")[-1] == (
        "executor position-1: the account holds no long HYPERLIQUID:BTC position any more while "
        "it held 1 (closed outside it); it ends and sends no exit"
    )
    other = s.rt.submit_order("other", HL, Side.BUY, D(1), "market")  # another strategy buys
    s.fill(s.rt.oms.get(other).request(), "1", "97")
    s.trade(at(60), "94.9")  # under the old stop
    assert sells(s) == [take_profit] and s.rt.accounting.quantity(HL) == 1


def test_an_executor_opposite_to_a_running_one_on_a_netting_account_is_refused():
    s = Session().start()
    s.long("10", stop_loss=D("0.05"))
    short = s.strategy.start(
        PositionConfig(HL, "sell", D(4), barriers=Barriers(stop_loss=D("0.05")))
    )
    assert short.close_type is CloseType.FAILED and len(s.sent) == 1
    assert short.reason == (
        "executor position-1 is long HYPERLIQUID:BTC and the account holds one net position of "
        "it: a short executor beside it would trade its position"
    )


def test_an_executor_against_the_net_position_of_the_account_is_refused():
    s = Session().start()
    hand_fill(s, Side.BUY, "10")
    short = PositionConfig(HL, "sell", D(4), barriers=Barriers(stop_loss=D("0.05")))
    refused = s.strategy.start(short)  # it would sell 4 of the 10, and could not exit
    assert refused.close_type is CloseType.FAILED and s.sent == []
    assert refused.reason == (
        "the account holds 10 HYPERLIQUID:BTC as one net position: a short executor would only "
        "reduce it and could not exit"
    )
    s.strategy.start(PositionConfig(HL, "buy", D(4)))
    assert len(s.sent) == 1


ETH = "HYPERLIQUID:ETH"


def quote_of(s: Session, instrument: str, ts: int, bid: str, ask: str) -> None:
    event = QuoteTick(
        ts_event=ts,
        ts_init=ts,
        instrument=instrument,
        bid=D(bid),
        bid_size=D(100),
        ask=D(ask),
        ask_size=D(100),
    )
    s.rt.process([event])


def two_legs(
    btc: tuple[str, str] = ("99.9", "100.1"),
    eth: tuple[str, str] = ("100.4", "100.6"),
    **runtime: object,
) -> Session:
    """A broker session trading BTC and ETH (it takes post-only orders), quoted at ``btc`` and
    ``eth``; ``runtime`` goes to the :class:`Runtime`."""
    s = Session(HL, instruments=(HL, ETH), **runtime)
    s.rt.risk.venue_post_only = lambda _instrument: True
    s.start()
    quote_of(s, HL, at(0.1), *btc)
    quote_of(s, ETH, at(0.1), *eth)
    return s


def test_a_refused_hedge_goes_again_after_a_pause_and_one_held_by_the_kill_switch_on_the_re_arm():
    s = two_legs()
    xemm = s.strategy.start(XemmExecutor(XemmConfig(HL, ETH, "buy", D(1))))
    s.fill(s.sent[0], "1", "99.9")
    for gap in (1, 2, 4, 8, 16):  # the venue refuses the hedge five times in a row
        hedge = s.sent[-1]
        assert (hedge.instrument, hedge.side, hedge.quantity) == (ETH, Side.SELL, D(1))
        s.end(hedge, S.REJECTED, reason="margin")
        s.rt.clock.advance_to(s.rt.clock.now_ns + gap * NS - 1)
        assert s.sent[-1] is hedge  # not before its pause
        s.rt.clock.advance_to(s.rt.clock.now_ns + 1)
    text = "its legs differ by that much and the hedge goes again after a pause"
    assert s.notes("warning") == [
        f"xemm xemm-1: its hedge of 1 HYPERLIQUID:ETH was rejected (margin); {text}"
    ]
    assert s.notes("error") == [
        f"xemm xemm-1: its hedge of 1 HYPERLIQUID:ETH was rejected 5 times in a row (margin); "
        f"{text}"
    ]
    hedge = s.sent[-1]
    s.fill(hedge, "1", "100.4")
    s.end(hedge, S.FILLED, "1")
    assert xemm.close_type is CloseType.COMPLETED
    assert (s.rt.accounting.quantity(HL), s.rt.accounting.quantity(ETH)) == (D(1), D(-1))

    s = two_legs()
    xemm = s.strategy.start(XemmExecutor(XemmConfig(HL, ETH, "buy", D(1))))
    s.rt.kill_switch("operator")
    s.fill(s.sent[0], "1", "99.9")  # the maker filled across the kill switch's cancel
    quote_of(s, ETH, at(1), "100.4", "100.6")
    assert [o.instrument for o in s.sent] == [HL]  # no hedge while the switch is armed
    s.rt.clock.advance_to(at(5))
    s.rt.rearm()
    quote_of(s, ETH, at(5.5), "100.4", "100.6")
    hedge = s.sent[-1]
    assert (hedge.instrument, hedge.side, hedge.quantity) == (ETH, Side.SELL, D(1))


def test_a_refused_hedge_goes_again_on_an_account_that_holds_the_other_side():
    s = two_legs()
    hand_fill(s, Side.SELL, "10")  # another strategy is short BTC
    xemm = s.strategy.start(XemmExecutor(XemmConfig(HL, ETH, "buy", D(1))))
    s.fill(s.sent[0], "1", str(s.sent[0].price))
    s.end(s.sent[-1], S.REJECTED, reason="margin")
    quote_of(s, HL, at(0.5), "99.9", "100.1")  # an event in the pause
    assert xemm.status is Status.RUNNING
    s.rt.clock.advance_to(at(2))
    s.fill(s.sent[-1], "1", "100.4")
    assert xemm.close_type is CloseType.COMPLETED
    assert (s.rt.accounting.quantity(HL), s.rt.accounting.quantity(ETH)) == (D(-9), D(-1))


def test_both_sides_of_an_xemm_run_together_and_no_position_runs_against_a_hedge_leg():
    s = two_legs()
    port = s.strategy
    buy = port.start(XemmExecutor(XemmConfig(HL, ETH, "buy", D(1))))
    sell = port.start(XemmExecutor(XemmConfig(HL, ETH, "sell", D(1))))
    assert (buy.status, sell.status) == (Status.RUNNING, Status.RUNNING) and len(s.sent) == 2
    long = port.start(PositionConfig(ETH, "buy", D(1), barriers=Barriers(stop_loss=D("0.05"))))
    assert long.close_type is CloseType.FAILED and len(s.sent) == 2
    assert long.reason == (
        "executor xemm-1 is short HYPERLIQUID:ETH and the account holds one net position of it: "
        "a long executor beside it would trade its position"
    )


def test_an_arbitrage_with_a_refused_hedge_keeps_hedging_and_ends_with_equal_legs():
    s = two_legs(btc=("99.8", "100"), eth=("102", "102.2"))
    arbitrage = s.strategy.start(ArbitrageExecutor(ArbitrageConfig(HL, ETH, D(1))))
    buy, sell = s.sent
    s.fill(buy, "1", "100")
    s.end(buy, S.FILLED, "1")
    s.end(sell, S.EXPIRED, code="no_match")  # the sell leg found nothing
    hedge = s.sent[-1]
    s.end(hedge, S.REJECTED, reason="margin")
    assert arbitrage.status is Status.RUNNING  # the legs differ: it does not end
    s.rt.clock.advance_to(s.rt.clock.now_ns + NS)
    again = s.sent[-1]
    assert again is not hedge
    assert (again.instrument, again.side, again.quantity) == (ETH, Side.SELL, D(1))
    s.fill(again, "1", "102")
    s.end(again, S.FILLED, "1")
    assert arbitrage.close_type is CloseType.COMPLETED and arbitrage.realized == D(2)


def test_an_arbitrage_whose_sell_leg_fills_first_books_the_same_profit():
    s = two_legs(btc=("99.8", "100"), eth=("102", "102.2"))
    arbitrage = s.strategy.start(ArbitrageExecutor(ArbitrageConfig(HL, ETH, D(1))))
    buy, sell = s.sent
    s.fill(sell, "1", "102")
    s.fill(buy, "1", "100")
    s.end(sell, S.FILLED, "1")
    s.end(buy, S.FILLED, "1")
    assert arbitrage.close_type is CloseType.COMPLETED
    assert (arbitrage.realized, arbitrage.held) == (D(2), D(0))


def test_fills_that_never_come_are_given_up_once_a_reconcile_pass_ran_and_the_ledger_is_closed():
    config = ReconcileConfig.from_dict(
        {"interval_s": 0, "confirmations": 1, "policy": {"position_drift": "adopt"}}
    )
    s = Session(reconcile=config).start()
    executor = s.long("1", stop_loss=D("0.05"), take_profit=D("0.05"))
    take_profit = s.sent[1]
    s.trade(at(1), "94")  # the stop: the take profit is cancelled first
    s.end(take_profit, filled="0.4")  # 0.4 of it sold, but that fill never comes
    s.rt.clock.advance_to(at(6))  # after 5 s an error, and a reconcile pass is asked for
    assert len(s.sent) == 2 and len(s.notes("error")) == 1
    s.rt.reconcile("hl", [], [venue_position(HL, "0.6", "100")])  # the broker holds 0.6
    assert s.rt.accounting.quantity(HL) == D("0.6")
    s.rt.clock.advance_to(at(11))
    close = s.sent[-1]
    assert (close.side, close.order_type, close.quantity) == (Side.SELL, "market", D("0.6"))
    assert len(s.notes("error")) == 1 and len(s.notes("warning")) == 1
    s.fill(close, "0.6", "94")
    s.end(close, S.FILLED, "0.6")
    assert executor.close_type is CloseType.STOP_LOSS


def test_a_maker_quote_refused_for_crossing_backs_off():
    s = two_legs()
    xemm = s.strategy.start(XemmExecutor(XemmConfig(HL, ETH, "buy", D(1))))
    for k in range(1, 601):  # a minute of quotes; each maker quote is refused as it would cross
        order = s.sent[-1]
        if s.rt.oms.get(order.client_order_id).is_open:
            s.end(order, S.REJECTED, reason="would cross", code=WOULD_TAKE)
        quote_of(s, HL, at(0.1 + k / 10), "99.9", "100.1")
    assert len(s.sent) == 6 and xemm.status is Status.RUNNING  # at 0, 1, 3, 7, 15 and 31 s
    assert s.notes("warning") == [
        "xemm xemm-1: its maker quote was rejected 5 times in a row (would cross); it quotes "
        "again at most every 60 s"
    ]


SPOT = markets.get_market("crypto.spot")
BTC = "BINANCE:BTCUSDT"


def coin_fill(s: Session, order: OrderRequest, quantity: str, price: str) -> None:
    """A fill of ``order`` on a spot venue that takes 0.1% of a buy in the bought coin."""
    s._trades += 1
    now = s.rt.clock.now_ns
    buy = order.side is Side.BUY
    s.venue.sink(
        FillEvent(
            ts_event=now,
            ts_init=now,
            client_order_id=order.client_order_id,
            instrument=order.instrument,
            side=order.side,
            price=D(price),
            quantity=D(quantity),
            fee_instrument=BTC if buy else "",
            fee_quantity=D(quantity) * D("0.001") if buy else D(0),
            trade_id=f"T{s._trades}",
        )
    )


def test_a_remainder_below_one_lot_left_by_a_fee_in_the_coin_counts_as_flat():
    s = Session(BTC, SPOT).start()
    s.trade(at(0.1), "100")
    position = PositionConfig(BTC, "buy", D("0.0105"), barriers=Barriers(take_profit=D("0.05")))
    executor = s.strategy.start(position)
    coin_fill(s, s.sent[0], "0.0105", "100")  # 0.0104895 is held after the fee
    take_profit = s.sent[-1]
    assert take_profit.quantity == D("0.01048")  # the whole lots of 0.00001 held
    coin_fill(s, take_profit, "0.01048", "105")
    s.end(take_profit, S.FILLED, "0.01048")  # 0.0000095 is left: less than one lot
    assert executor.close_type is CloseType.TAKE_PROFIT and executor.held == 0

    s = Session(BTC, SPOT).start()
    s.trade(at(0.1), "100")
    grid = s.strategy.start(
        GridConfig(BTC, "buy", D(98), D(102), levels=3, quantity_per_level=D("0.0105"))
    )
    (level,) = s.sent
    coin_fill(s, level, "0.0105", str(level.price))
    s.end(level, S.FILLED, "0.0105")
    take_profit = s.sent[-1]
    coin_fill(s, take_profit, str(take_profit.quantity), str(take_profit.price))
    s.end(take_profit, S.FILLED, str(take_profit.quantity))
    assert grid.round_trips == 1
    s.trade(at(2), "99")
    again = s.sent[-1]
    assert (again.side, again.price, again.quantity) == (Side.BUY, level.price, level.quantity)


def test_a_dca_level_whose_cancel_crosses_its_fill_is_not_bought_again():
    s = Session().start()
    s.trade(at(0.1), "100")
    levels = [DcaLevel(D(1), price=D(99)), DcaLevel(D(1), price=D(97))]
    dca = s.strategy.start(
        DcaConfig(
            HL, "buy", levels, activation_bounds=D("0.02"), barriers=Barriers(stop_loss=D("0.1"))
        )
    )
    s.trade(at(1), "99.5")
    s.trade(at(2), "98.9")  # 97 comes within 2%
    (level,) = [o for o in s.sent if o.price == D(97)]
    s.trade(at(3), "100")  # it leaves the bounds: its cancel is asked for ...
    s.fill(level, "1", "97")  # ... but it had filled
    s.trade(at(4), "98.5")
    s.trade(at(5), "98.4")
    assert [o for o in s.sent if o.price == D(97)] == [level]
    assert [rung.state for rung in dca.rungs] == ["placed", "filled"]


def test_a_close_held_back_by_the_kill_switch_goes_at_the_first_event_after_the_re_arm():
    s = Session().start()
    s.trade(at(0.1), "100")
    s.long(stop_loss=D("0.05"))
    s.rt.kill_switch("operator")
    s.trade(at(1), "94")
    s.rt.clock.advance_to(at(5))
    s.rt.rearm()
    s.trade(at(6), "94")
    close = s.sent[-1]
    assert (close.side, close.order_type, close.quantity) == (Side.SELL, "market", D(1))


def test_status_messages_do_not_skip_the_pause_after_a_refused_close():
    s = Session(AAA, HOSE, start=ict(9, 9, 20), tifs=("day",)).start()
    band(s, ict(9, 9, 20), "18600", "21400", "20000")
    s.trade(ict(9, 9, 21), "20000")
    s.long("100", "20000", stop_loss=D("0.05"))
    s.rt.clock.advance_to(ict(11, 13, 30))  # the shares have settled
    s.trade(ict(11, 13, 31), "18900")  # the stop at 19,000
    first = len(s.sent)
    for k in range(1, 101):  # each close is refused; the band is sent again every 0.1 s
        order = s.sent[-1]
        if s.rt.oms.get(order.client_order_id).is_open:
            s.end(order, S.REJECTED, reason="system busy")
        band(s, ict(11, 13, 31) + k * NS // 10, "18600", "21400", "20000")
    assert len(s.sent) - first == 3  # after 1, 3 and 7 s


def test_a_take_profit_that_worked_a_minute_before_its_cancel_starts_a_new_row():
    s, _executor, _take_profit = bracket()
    for k in range(5):  # cancelled at the broker each time it comes back
        s.end(s.sent[-1])
        s.rt.clock.advance_to(s.rt.clock.now_ns + (NS << k))
    assert (len(s.notes("warning")), len(s.notes("error"))) == (1, 1)
    s.rt.clock.advance_to(s.rt.clock.now_ns + 120 * NS)  # this one works two minutes
    s.end(s.sent[-1])
    assert s.notes("warning")[1] == (
        "executor position-1: its take_profit order for 1 HYPERLIQUID:BTC was canceled; it goes "
        "again after a pause"
    )


def test_grid_and_dca_levels_outside_the_days_band_wait_for_the_next_days_band():
    grid = GridConfig(AAA, "buy", D(18000), D(22000), levels=5, quantity_per_level=D(100))
    rungs = [DcaLevel(D(100), price=D(19500)), DcaLevel(D(100), price=D(18000))]
    dca = DcaConfig(AAA, "buy", rungs, barriers=Barriers(stop_loss=D("0.2")))
    for config in (grid, dca):
        s = Session(AAA, HOSE, start=ict(9, 9, 20), tifs=("day",)).start()
        band(s, ict(9, 9, 20), "18600", "21400", "20000")
        s.trade(ict(9, 9, 21), "20000")
        s.strategy.start(config)
        for m in range(1, 100):
            s.trade(ict(9, 9, 21) + m * 10 * NS, "20000")
        assert D(18000) not in [o.price for o in s.rt.oms.orders()]  # below Monday's floor
        s.rt.clock.advance_to(ict(9, 14, 46))
        for order in list(s.sent):  # the day orders expire at the close
            if s.rt.oms.get(order.client_order_id).is_open:
                s.end(order, S.EXPIRED)
        band(s, ict(10, 8, 50), "17500", "20100", "18800")
        for m in range(1, 100):
            s.trade(ict(10, 9, 20) + m * 10 * NS, "18800")
        working = [o.price for o in s.sent if s.rt.oms.get(o.client_order_id).is_open]
        assert D(18000) in working, config


def test_a_new_quote_waits_for_the_end_of_the_one_it_replaces_and_buys_only_what_is_left():
    s = two_legs()
    s.strategy.start(XemmExecutor(XemmConfig(HL, ETH, "buy", D(1))))
    (first,) = s.sent
    quote_of(s, ETH, at(1), "99.5", "99.7")  # the hedge price falls: the quote is re-priced
    quote_of(s, ETH, at(1.1), "99.5", "99.7")
    assert s.venue.canceled == [first.client_order_id] and s.sent == [first]
    s.fill(first, "0.4", str(first.price))  # it filled before the cancel reached the venue
    s.end(first, S.CANCELED, "0.4")
    quote_of(s, ETH, at(2), "99.5", "99.7")
    quotes = [o for o in s.sent if o.instrument == HL]
    assert len(quotes) == 2 and quotes[1].quantity == D("0.6")


def test_given_up_fills_count_as_filled_so_nothing_is_bought_again_and_the_stop_covers_them():
    config = ReconcileConfig.from_dict(
        {"interval_s": 0, "confirmations": 1, "policy": {"position_drift": "adopt"}}
    )
    s = Session(AAA, HOSE, start=ict(9, 9, 20), tifs=("day",), reconcile=config).start()
    band(s, ict(9, 9, 20), "18600", "21400", "20000")
    s.trade(ict(9, 9, 21), "20000")
    position = PositionConfig(
        AAA, "buy", D(1000), entry="limit", entry_price=D(19900),
        barriers=Barriers(stop_loss=D("0.05")),
    )  # fmt: skip
    executor = s.strategy.start(position)
    s.rt.clock.advance_to(ict(9, 14, 45))
    s.end(s.sent[0], S.EXPIRED, "600")  # 600 bought; those fills never come
    s.rt.clock.advance_to(ict(9, 14, 45) + 6 * NS)
    s.rt.reconcile("ssi", [], [venue_position(AAA, "600", "19900")])
    s.rt.clock.advance_to(ict(9, 14, 46))
    # counted at the limit 19,900: 5% below is 18,905, one step of 50 toward the entry
    assert executor.held == D(600) and executor.watched_levels() == ["stop at 18950"]
    band(s, ict(10, 8, 50), "18600", "21400", "20000")
    s.rt.clock.advance_to(ict(10, 9, 5))
    assert [(o.side, o.quantity) for o in s.sent[1:]] == [(Side.BUY, D(400))]


def test_a_held_end_waits_for_a_confirmed_check_of_its_own_broker():
    config = ReconcileConfig.from_dict(
        {"interval_s": 0, "confirmations": 2, "policy": {"position_drift": "adopt"}}
    )
    s = Session(reconcile=config).start()
    s.long("1", stop_loss=D("0.05"), take_profit=D("0.05"))
    take_profit = s.sent[1]
    s.trade(at(1), "94")
    s.end(take_profit, filled="0.4")
    s.rt.clock.advance_to(at(6))
    s.rt.reconcile("other", [], [], scope=lambda instrument: instrument.startswith("BINANCE"))
    s.rt.reconcile("hl", [], [venue_position(HL, "0.6", "100")])  # seen once: not confirmed
    s.rt.clock.advance_to(at(11))
    assert len(s.sent) == 2
    s.rt.reconcile("hl", [], [venue_position(HL, "0.6", "100")])  # confirmed and adopted
    s.rt.clock.advance_to(at(16))
    close = s.sent[-1]
    assert (close.side, close.order_type, close.quantity) == (Side.SELL, "market", D("0.6"))


def test_a_hedge_goes_in_pieces_one_order_can_carry_and_a_remainder_below_one_lot_is_hedged():
    s = two_legs(risk=RiskConfig(max_order_notional=D(1000)))
    xemm = s.strategy.start(XemmExecutor(XemmConfig(HL, ETH, "buy", D("9.99"))))
    maker = s.sent[0]
    s.fill(maker, "9.9895", str(maker.price))  # 0.0005 short: less than one lot is left
    first = s.sent[-1]  # 90% of 1,000 at the mid 100.5: 8.955
    assert (first.instrument, first.quantity) == (ETH, D("8.955"))
    s.fill(first, "8.955", "100.4")
    s.end(first, S.FILLED, "8.955")
    second = s.sent[-1]  # the rest, rounded down to the lot of 0.001
    assert (second.instrument, second.quantity) == (ETH, D("1.034"))
    s.fill(second, "1.034", "100.4")
    s.end(second, S.FILLED, "1.034")
    s.end(maker, S.CANCELED, "9.9895")  # the rest of the quote, cancelled as the XEMM ends
    assert xemm.close_type is CloseType.COMPLETED
    assert s.notes("warning") == [
        "xemm xemm-1: its legs differ by 0.0005 HYPERLIQUID:ETH, less than one lot: it counts "
        "as hedged"
    ]


def test_a_maker_quote_the_venue_cancels_on_arrival_backs_off():
    s = two_legs()
    s.strategy.start(XemmExecutor(XemmConfig(HL, ETH, "buy", D(1))))
    for k in range(1, 601):  # a minute of quotes; the venue cancels each maker quote
        order = s.sent[-1]
        if s.rt.oms.get(order.client_order_id).is_open:
            s.end(order, S.CANCELED, reason="marginCanceled")
        quote_of(s, HL, at(0.1 + k / 10), "99.9", "100.1")
    assert len(s.sent) == 6
    assert s.notes("warning") == [
        "xemm xemm-1: its maker quote was canceled 5 times in a row (marginCanceled); it quotes "
        "again at most every 60 s"
    ]


def test_a_stop_that_rounding_moves_by_more_than_a_fifth_of_its_distance_is_said_so():
    s = Session(UPC, UPCOM, start=ict(9, 9, 20), tifs=("day",)).start()
    band(s, ict(9, 9, 20), "900", "1100", "1000")
    s.trade(ict(9, 9, 21), "1000")
    executor = s.long("1000", "1000", stop_loss=D("0.05"))  # 950 is between ticks of 100
    s.trade(ict(9, 9, 30), "1000")
    assert executor.status is Status.RUNNING and executor.watched_levels() == ["stop at 900"]
    assert s.notes("warning") == [
        "executor position-1: a stop of 5% is at 900, 10% below the entry: one price step is 100"
    ]
    s = Session(UPC, UPCOM, start=ict(9, 9, 20), tifs=("day",)).start()
    band(s, ict(9, 9, 20), "2600", "3400", "3000")
    s.trade(ict(9, 9, 21), "3000")
    executor = s.long("1000", "3000", stop_loss=D("0.05"))  # 2,850: 50 off the asked 150
    assert executor.watched_levels() == ["stop at 2900"]
    assert s.notes("warning") == [
        "executor position-1: a stop of 5% is at 2,900, 3.3% below the entry: one price step is 100"
    ]
    s = Session(AAA, HOSE, start=ict(9, 9, 20), tifs=("day",)).start()
    band(s, ict(9, 9, 20), "18600", "21400", "20000")
    s.trade(ict(9, 9, 21), "20000")
    executor = s.long("100", "19900", stop_loss=D("0.05"))  # 18,905: 45 off the asked 995
    assert executor.watched_levels() == ["stop at 18950"] and s.notes("warning") == []


def test_an_arbitrage_whose_legs_were_both_refused_fails_and_a_stop_names_unequal_legs():
    s = two_legs(btc=("99.8", "100"), eth=("102", "102.2"))
    arbitrage = s.strategy.start(ArbitrageExecutor(ArbitrageConfig(HL, ETH, D(1))))
    buy, sell = s.sent
    s.end(buy, S.REJECTED, reason="margin")
    s.end(sell, S.REJECTED, reason="margin")
    assert arbitrage.close_type is CloseType.FAILED
    assert arbitrage.reason == "both legs refused: margin; margin"

    s = two_legs(btc=("99.8", "100"), eth=("102", "102.2"))
    s.strategy.start(ArbitrageExecutor(ArbitrageConfig(HL, ETH, D(1))))
    buy, sell = s.sent
    s.fill(sell, "1", "102")
    s.end(sell, S.FILLED, "1")
    s.end(buy, S.EXPIRED, code="no_match")
    s.end(s.sent[-1], S.REJECTED, reason="margin")  # the hedge
    s.strategy.on_stop()
    assert s.notes("warning")[-1] == (
        "arbitrage arbitrage-1 stops with its legs differing by 1 HYPERLIQUID:BTC: the buy that "
        "hedges it was not done; hedge it at the broker"
    )


def test_an_executor_that_ends_again_at_once_after_a_late_fill_is_logged():
    s = Session().start()
    s.trade(at(0.1), "100")
    position = PositionConfig(
        HL, "buy", D(3), entry="limit", entry_price=D(100), barriers=Barriers(stop_loss=D("0.05"))
    )
    first = s.strategy.start(position)
    entry = s.sent[0]
    first.stop(s.strategy.port)
    s.end(entry)
    s.trade(at(1), "100")  # it ended and left the event loop
    short = s.strategy.start(
        PositionConfig(HL, "sell", D(5), barriers=Barriers(stop_loss=D("0.05")))
    )
    s.fill(s.sent[-1], "5", "100")
    s.fill(entry, "3", "100")  # its entry had filled 3; the account holds no long to close
    assert first.status is Status.TERMINATED and short.held == D(5)
    assert s.notes("error")[0] == (
        "executor position-1 had ended (early_stop) when 3 HYPERLIQUID:BTC filled on its entry "
        "order; it closes them"
    )


def test_a_remainder_of_one_lot_or_more_is_not_written_off_when_the_account_is_flat():
    s, executor, take_profit = bracket()
    hand_fill(s, Side.SELL, "0.6")  # another strategy sells 0.6 on the netting account
    s.fill(take_profit, "0.4", "105")  # the account is flat
    assert executor.held == D("0.6") and executor.close_type is None
    assert s.notes("warning") == [
        "executor position-1: it holds 0.6 HYPERLIQUID:BTC after its exit filled, but the "
        "account holds less than one lot of a long position"
    ]


def grid_bought(s: Session) -> Executor:
    """A buy grid from 90 to 110 with its stop price at 85, whose levels below the market are
    all bought."""
    config = GridConfig(
        s.instrument, "buy", D(90), D(110), levels=5, quantity_per_level=D(1),
        stop_price=D(85), max_open_orders=5,
    )  # fmt: skip
    executor = s.strategy.start(config)
    for order in list(s.sent):
        if order.side is Side.BUY and s.rt.oms.get(order.client_order_id).is_open:
            s.fill(order, str(order.quantity), str(order.price))
    assert executor.held > 0
    return executor


def test_a_grid_stop_price_is_judged_like_a_watched_stop_on_a_feed_without_trades():
    s = Session().start()
    s.quote(at(0.2), "100.9", "101.1")
    executor = grid_bought(s)
    s.quote(at(1), "49.95", "50.05")  # a narrow quote in continuous trading
    assert executor.reason == "stop level 85 reached (price 50.00)"
    s = Session().start()
    s.bar(at(0.1), "101", "101", "101", "101")
    executor = grid_bought(s)
    s.bar(at(60) + 1, "50", "50", "50", "50")  # 1m bars only
    assert executor.reason == "stop level 85 reached (bar close 50)"
    s = Session().start()
    s.quote(at(0.2), "100.9", "101.1")
    executor = grid_bought(s)
    for k in range(1, 302):  # 12% wide: no price
        s.quote(at(k), "80", "89.6")
    assert executor.status is Status.RUNNING
    blind = [m for m in s.notes("warning") if "no usable price" in m]
    assert len(blind) == 1 and "(stop at 85)" in blind[0]


def trade_at(s: Session, made: int, received: int, price: str) -> None:
    trade = TradeTick(
        ts_event=made, ts_init=received, instrument=s.instrument, price=D(price), size=D(1)
    )
    s.rt.process([trade])


def test_a_last_trade_counts_for_a_level_only_when_made_after_the_level_was_set():
    s = Session().start()
    s.trade(at(0.1), "94")  # an hour before the entry, past the stop
    s.rt.clock.advance_to(at(3600))
    executor = s.long(stop_loss=D("0.05"))
    one_sided(s, at(3601), "90", "100.5")
    assert executor.status is Status.RUNNING
    s = Session().start()
    s.trade(at(0.1), "106")  # past the take profit
    s.rt.clock.advance_to(at(3600))
    executor = s.long(take_profit=D("0.05"), take_profit_order="market")
    one_sided(s, at(3601), "90", "100.5")
    assert executor.status is Status.RUNNING
    for received, status in ((at(3600), Status.RUNNING), (at(3600) + 1, Status.SHUTTING_DOWN)):
        s = Session().start()
        s.rt.clock.advance_to(at(3600))
        executor = s.long(stop_loss=D("0.05"))
        trade_at(s, at(3600), received, "94")  # made at the time of the fill
        one_sided(s, at(3601), "90", "100.5")
        assert executor.status is status, received
    assert executor.reason == "stop level 95.00 reached (price 94)"  # received after the fill


def test_an_unconfirmed_cancel_is_asked_again_while_the_executor_runs():
    s = two_legs()
    xemm = s.strategy.start(XemmExecutor(XemmConfig(HL, ETH, "buy", D(1))))
    (first,) = s.sent
    for k in range(1, 101):  # the hedge price falls at 1 s: the quote is cancelled, never ended
        quote_of(s, ETH, at(k), "97", "97.2")
    # asked at 1 s, then again at 2, 4, 8, 16, 32 and 64 s
    assert s.venue.canceled == [first.client_order_id] * 7 and s.sent == [first]
    assert s.notes("error") == [
        "executor xemm-1: the venue has not confirmed the cancel of the maker order(s) after 6 "
        "requests; asking again; check the orders at the broker"
    ]
    assert xemm.status is Status.RUNNING


def test_given_up_fills_are_counted_at_the_limit_price_or_else_at_the_last_price():
    config = ReconcileConfig.from_dict(
        {"interval_s": 0, "confirmations": 1, "policy": {"position_drift": "adopt"}}
    )
    s = Session(AAA, HOSE, start=ict(9, 9, 20), tifs=("day",), reconcile=config).start()
    band(s, ict(9, 9, 20), "18600", "21400", "20000")
    s.trade(ict(9, 9, 21), "20000")
    position = PositionConfig(
        AAA, "buy", D(1000), entry="limit", entry_price=D(19900),
        barriers=Barriers(stop_loss=D("0.05")),
    )  # fmt: skip
    executor = s.strategy.start(position)
    s.trade(ict(9, 14, 45), "21300")  # the last price is far above the limit
    s.end(s.sent[0], S.EXPIRED, "600")
    s.rt.clock.advance_to(ict(9, 14, 45) + 6 * NS)
    s.rt.reconcile("ssi", [], [venue_position(AAA, "600", "19900")])
    s.rt.clock.advance_to(ict(9, 14, 46))
    assert executor.avg_entry == D(19900) and executor.watched_levels() == ["stop at 18950"]
    (given_up,) = [m for m in s.notes("warning") if "never arrived" in m]
    assert given_up.endswith("counts them filled at its limit price 19900 and acts on the end")
    s = Session(reconcile=config).start()
    executor = s.strategy.start(PositionConfig(HL, "buy", D(1)))  # a market entry
    s.trade(at(1), "101")
    s.end(s.sent[0], S.CANCELED, "1")
    s.rt.clock.advance_to(at(6))
    s.rt.reconcile("hl", [], [venue_position(HL, "1", "101")])
    s.rt.clock.advance_to(at(11))
    assert executor.avg_entry == D(101)
    (given_up,) = [m for m in s.notes("warning") if "never arrived" in m]
    assert given_up.endswith("counts them filled at the last price 101 and acts on the end")


def test_given_up_fills_of_a_market_entry_are_counted_at_the_price_when_it_was_sent():
    config = ReconcileConfig.from_dict(
        {"interval_s": 0, "confirmations": 1, "policy": {"position_drift": "adopt"}}
    )
    s = Session(
        UPC, UPCOM, start=ict(9, 9, 5), tifs=("day",), market_orders=False, reconcile=config
    ).start()
    band(s, ict(9, 9, 5), "17000", "23000", "20000")
    s.trade(ict(9, 9, 6), "20000")
    executor = s.strategy.start(
        PositionConfig(UPC, "buy", D(1000), barriers=Barriers(stop_loss=D("0.05")))
    )
    assert s.sent[0].price == D(23000)  # no market order on UPCoM: a limit at the ceiling
    s.trade(ict(9, 9, 7), "18500")  # it filled at 20,000, then the price fell through the stop
    s.end(s.sent[0], S.EXPIRED, "600")
    s.rt.clock.advance_to(ict(9, 9, 7) + 6 * NS)
    s.rt.reconcile("ssi", [], [venue_position(UPC, "600", "20000")])
    s.rt.clock.advance_to(ict(9, 9, 8))
    assert (executor.held, executor.avg_entry) == (D(600), D(20000))
    assert executor.watched_levels() == ["stop at 19000"]
    (given_up,) = [m for m in s.notes("warning") if "never arrived" in m]
    assert given_up.endswith(
        "counts them filled at 20000, the last price when it was sent and acts on the end"
    )


def test_a_trade_event_is_judged_by_its_own_price_whatever_book_came_first():
    s = Session().start()
    executor = s.long(stop_loss=D("0.05"))
    quote = QuoteTick(
        ts_event=at(10), ts_init=at(10) + NS // 100, instrument=HL,
        bid=D("95.4"), bid_size=D(1), ask=D("95.6"), ask_size=D(1),
    )  # fmt: skip
    s.rt.process([quote])
    assert executor.status is Status.RUNNING
    trade_at(s, at(10) - NS // 1000, at(10) + NS // 50, "94")  # made 1 ms before that quote
    assert executor.reason == "stop level 95.00 reached (price 94)"
    s = Session(AAA, HOSE, start=ict(9, 9, 20), tifs=("day",)).start()
    band(s, ict(9, 9, 20), "18600", "21400", "20000")
    s.trade(ict(9, 9, 21), "20000")
    executor = s.long("100", "20000", stop_loss=D("0.05"))  # the stop at 19,000
    band(s, ict(12, 8, 50), "18600", "21400", "20000")
    book = ict(12, 9, 15)
    quote = QuoteTick(
        ts_event=book, ts_init=book + NS // 10, instrument=AAA,
        bid=D(18900), bid_size=D(100), ask=D(19200), ask_size=D(100),
    )  # fmt: skip
    s.rt.process([quote])
    assert executor.status is Status.RUNNING
    trade_at(s, book - NS, book + NS // 5, "18900")  # the opening match, printed after the book
    assert executor.reason == "stop level 19000 reached (price 18900)"


def test_an_xemm_whose_last_maker_fill_leaves_less_than_one_hedge_lot_completes():
    s = two_legs(rules_by={ETH: replace(RULES, lot_size=D("0.01"))})
    xemm = s.strategy.start(XemmExecutor(XemmConfig(HL, ETH, "buy", D("1.005"))))
    maker = s.sent[0]
    s.fill(maker, "1", str(maker.price))
    s.fill(s.sent[-1], "1", "100.4")  # the hedge of 1
    s.fill(maker, "0.005", str(maker.price))  # 0.005 is less than the hedge lot of 0.01
    assert xemm.close_type is CloseType.COMPLETED


def test_one_hedge_lot_goes_when_it_fits_the_whole_notional_cap():
    s = two_legs(
        risk=RiskConfig(max_order_notional=D(1100)),
        rules_by={ETH: replace(RULES, lot_size=D(10))},
    )
    s.strategy.start(XemmExecutor(XemmConfig(HL, ETH, "buy", D(10))))
    s.fill(s.sent[0], "10", str(s.sent[0].price))
    hedge = s.sent[-1]  # one lot is 10 x 100.5 = 1,005: above 90% of 1,100, within 1,100
    assert (hedge.instrument, hedge.side, hedge.quantity) == (ETH, Side.SELL, D(10))


def test_a_twap_slice_waits_for_continuous_trading_and_uses_the_band_without_market_orders():
    s = Session(AAA, HOSE, start=ict(9, 10, 59), tifs=("day",)).start()
    band(s, ict(9, 10, 59), "18600", "21400", "20000")
    s.trade(ict(9, 11), "20000")
    config = TwapConfig(AAA, "buy", D(1200), duration_s=10800, slices=12)
    s.strategy.start(TwapExecutorWrapper(config))
    s.rt.clock.advance_to(ict(9, 12, 59))  # due at 11:00 and 11:15, then six in the break
    assert [o.quantity for o in s.sent] == [D(100), D(100)]
    s.rt.clock.advance_to(ict(9, 13))
    assert len(s.sent) == 3
    s = Session(UPC, UPCOM, start=ict(9, 9, 5), tifs=("day",), market_orders=False).start()
    band(s, ict(9, 9, 5), "17000", "23000", "20000")
    s.trade(ict(9, 9, 6), "20000")
    config = TwapConfig(UPC, "buy", D(1200), duration_s=600, slices=6)
    s.strategy.start(TwapExecutorWrapper(config))
    s.rt.clock.advance_to(ict(9, 9, 6))  # the first slice is due at the start
    (first,) = s.sent
    assert (first.order_type, first.price, first.quantity) == ("limit", D(23000), D(200))


def test_a_twap_goes_on_the_next_day_only_within_its_duration():
    # a slice of 100 every 15 minutes from 13:45: the fourth is due at 14:30, in the auction
    for slices, sent in ((4, 3), (200, 4)):  # an hour, and two days
        s = Session(AAA, HOSE, start=ict(9, 13, 40), tifs=("day",)).start()
        band(s, ict(9, 13, 40), "18600", "21400", "20000")
        s.trade(ict(9, 13, 45), "20000")
        config = TwapConfig(AAA, "buy", D(100 * slices), duration_s=900 * slices, slices=slices)
        s.strategy.start(TwapExecutorWrapper(config))
        s.rt.clock.advance_to(ict(10, 9, 14))
        assert len(s.sent) == 3
        s.rt.clock.advance_to(ict(10, 9, 15))
        assert len(s.sent) == sent
        assert ("unsent remainder 100" in [e.message for e in s.logs]) is (slices == 4)


def twap_timed_out() -> tuple[Session, Executor, OrderRequest]:
    """A TWAP of 2 in two slices over 20 s on a broker: the first slice fills at 100.1, the
    second rests when the time is up, and its cancel is asked."""
    s = Session().start()
    s.quote(at(0.1), "99.9", "100.1")
    config = TwapConfig(HL, "buy", D(2), duration_s=20, slices=2)
    twap = s.strategy.start(TwapExecutorWrapper(config))
    s.rt.clock.advance_to(at(0.1))  # the first slice is due at the start
    s.fill(s.sent[0], "1", "100.1")
    s.rt.clock.advance_to(at(10.1))
    last = s.sent[1]
    s.quote(at(10.2), "99.9", "100.1")
    s.quote(at(20.3), "99.9", "100.1")  # one slice interval after the last slice
    assert twap.status is Status.SHUTTING_DOWN and s.venue.canceled == [last.client_order_id]
    return s, twap, last


def test_a_twap_ends_by_what_filled_once_its_last_cancel_is_confirmed():
    s, twap, last = twap_timed_out()
    s.end(last, S.CANCELED)
    s.rt.clock.advance_to(at(21.3))  # it looks again 1 s later
    assert twap.close_type is CloseType.TIME_LIMIT
    assert s.notes("warning") == [
        "twap twap-1: filled 1 of the 2 HYPERLIQUID:BTC asked when its time was up; it ends "
        "time_limit"
    ]
    s.fill(last, "1", "100.2")  # a fill reported after the cancel still reaches its report
    assert twap.held == D(2) and twap.avg_entry == D("100.15")
    s, twap, last = twap_timed_out()
    s.fill(last, "1", "100.2")  # it filled across the cancel
    s.rt.clock.advance_to(at(21.3))
    assert twap.close_type is CloseType.COMPLETED and s.notes("warning") == []
    s, twap, last = twap_timed_out()
    s.rt.clock.advance_to(at(51.3))  # asked again at 21.3, 23.3, 27.3, 35.3 and 51.3 s
    assert s.venue.canceled == [last.client_order_id] * 6
    assert s.notes("error") == [
        "twap twap-1: the venue has not confirmed the cancel of 1 slice order(s) after 6 "
        "requests; asking again; check the orders at the broker"
    ]


def test_a_twap_that_reduces_a_position_runs_to_its_end_and_can_be_stopped():
    config = TwapConfig(HL, "sell", D(6), duration_s=60, slices=6)
    for stopped in (False, True):
        s = Session().start()
        s.trade(at(0.1), "100")
        hand_fill(s, Side.BUY, "10")  # the shares were there before it
        twap = s.strategy.start(TwapExecutorWrapper(config))
        for second in range(1, 70):
            s.trade(at(second), "100")
            for order in s.sent:
                if s.rt.oms.get(order.client_order_id).is_open:
                    s.fill(order, str(order.quantity), "100")
            if stopped and second == 25:
                assert twap.status is Status.RUNNING and len(s.sent) == 3
                twap.stop(s.strategy.port)
        assert len(s.sent) == (3 if stopped else 6) and s.notes("warning") == []
        assert twap.close_type is (CloseType.EARLY_STOP if stopped else CloseType.COMPLETED)
        assert s.rt.accounting.quantity(HL) == (7 if stopped else 4)
        assert s.strategy.orchestrator.summary()["unrealized_pnl"] == 0


def test_a_twap_ends_without_market_data():
    fills = {"market": "filled", "limit": "resting"}
    for kind, what in fills.items():
        s = Session().start()
        s.quote(at(0.1), "99.9", "100.1")
        config = TwapConfig(HL, "buy", D(2), duration_s=20, slices=2, order_type=kind)
        twap = s.strategy.start(TwapExecutorWrapper(config))
        s.rt.clock.advance_to(at(10.1))  # both slices are out; nothing else comes in
        first, last = s.sent
        s.fill(first, "1", "100.1")
        if what == "filled":
            s.fill(last, "1", "100.1")
            assert twap.close_type is CloseType.COMPLETED  # at its last fill
            continue
        s.rt.clock.advance_to(at(20.1) - 1)
        assert twap.status is Status.RUNNING and s.venue.canceled == []
        s.rt.clock.advance_to(at(20.1))  # one slice interval after the last slice
        assert s.venue.canceled == [last.client_order_id]
        s.end(last, S.CANCELED)
        s.rt.clock.advance_to(at(21.1))
        assert twap.close_type is CloseType.TIME_LIMIT


def twap_of_six(slices_s: int = 10, **runtime: object) -> tuple[Session, Executor]:
    """A TWAP buying 600 in six slices, one every ``slices_s`` seconds from 0.1 s."""
    s = Session(rules=replace(RULES, lot_size=D(100)), **runtime).start()
    s.quote(at(0.1), "0.99", "1.01")
    config = TwapConfig(HL, "buy", D(600), duration_s=6 * slices_s, slices=6)
    twap = s.strategy.start(TwapExecutorWrapper(config))
    s.rt.clock.advance_to(at(0.1))
    return s, twap


def test_the_slices_still_due_carry_what_a_refused_slice_did_not_fill():
    s, twap = twap_of_six()
    s.fill(s.sent[0], "100", "1")
    s.rt.kill_switch("operator")  # for the slices due at 10.1 and 20.1 s
    s.rt.clock.advance_to(at(25))
    s.rt.rearm()
    s.rt.clock.advance_to(at(50.1))
    assert [o.quantity for o in s.sent] == [D(100), D(100), D(200), D(200)]
    for order in s.sent[1:]:
        s.fill(order, str(order.quantity), "1")
    assert (twap.close_type, twap.held) == (CloseType.COMPLETED, D(600))

    s, twap = twap_of_six()
    s.fill(s.sent[0], "40", "1")
    s.end(s.sent[0], S.REJECTED, "40", reason="system busy")  # the broker took back the rest
    s.rt.clock.advance_to(at(50.1))
    assert sum(o.quantity for o in s.sent[1:]) == 500 and twap._child.sent == 540  # 60: no lot


def test_slices_refused_for_long_do_not_end_in_one_large_order():
    s, twap = twap_of_six()
    s.rt.kill_switch("operator")  # for the slices due from 10.1 to 40.1 s
    s.rt.clock.advance_to(at(45))
    s.rt.rearm()
    s.rt.clock.advance_to(at(50.1))
    assert [o.quantity for o in s.sent] == [D(100), D(200)]  # not 500 at once
    for order in s.sent:
        s.fill(order, str(order.quantity), "1")
    assert (twap.close_type, twap.held) == (CloseType.TIME_LIMIT, D(300))
    assert any("unsent remainder 300" in e.message for e in s.logs if e.level == "warning")


def test_a_twap_sends_whole_lots_or_one_odd_lot():
    # a last slice of 137 would be refused as neither a board lot nor an odd lot
    for quantity, sizes in ((437, [100] * 4), (37, [37])):
        s = Session(rules=replace(RULES, lot_size=D(100), odd_lot_allowed=True)).start()
        s.quote(at(0.1), "0.99", "1.01")
        config = TwapConfig(HL, "buy", D(quantity), duration_s=40, slices=4)
        twap = s.strategy.start(TwapExecutorWrapper(config))
        s.rt.clock.advance_to(at(30.1))
        assert [o.quantity for o in s.sent] == sizes
        for order in s.sent[:4]:
            s.fill(order, str(order.quantity), "1")
        assert twap.close_type is CloseType.COMPLETED
        remainder = [e.message for e in s.logs if "unsent remainder" in e.message]
        assert remainder == ([f"unsent remainder {quantity - 400}"] if quantity > 400 else [])


def test_a_twap_short_of_a_whole_lot_ends_at_its_time_limit():
    s = Session(rules=replace(RULES, lot_size=D(100))).start()
    s.quote(at(0.1), "0.99", "1.01")
    twap = s.strategy.start(
        TwapExecutorWrapper(TwapConfig(HL, "buy", D(256), duration_s=20, slices=2))
    )
    s.rt.clock.advance_to(at(10.1))
    first, last = s.sent
    s.fill(first, "100", "1")
    s.fill(last, "20", "1")
    s.end(last, S.REJECTED, reason="system busy")
    s.rt.clock.advance_to(at(20.1))  # 136 of 256 are missing: one more lot could have gone
    assert (twap.close_type, twap.held) == (CloseType.TIME_LIMIT, D(120))
    none = s.strategy.start(TwapExecutorWrapper(TwapConfig(HL, "buy", D(50))))
    assert none.close_type is CloseType.FAILED and len(s.sent) == 2
    assert none.reason == "quantity 50 rounds to zero lots"


def test_a_slice_carries_at_most_what_one_order_may_so_a_refusal_does_not_block_the_rest():
    # 100 fit the cap of 150 at a price of 1 (90% of it: 135)
    s, twap = twap_of_six(risk=RiskConfig(max_order_notional=D(150)))
    s.end(s.sent[0], S.REJECTED, reason="system busy")
    s.rt.clock.advance_to(at(30.1))
    for order in s.sent[1:]:
        s.end(order, S.REJECTED, reason="system busy")
    s.rt.clock.advance_to(at(50.1))  # 600 are left for two slices
    assert [o.quantity for o in s.sent[4:]] == [D(100), D(100)]
    for order in s.sent[4:]:
        s.fill(order, "100", "1")
    assert twap.close_type is CloseType.TIME_LIMIT and twap.held == D(200)
    messages = [e.message for e in s.logs if e.level == "warning"]
    assert messages.count("a slice of 200 is cut to 100, all one order carries") == 1


def test_a_market_exit_goes_while_the_us_book_still_trades():
    us = markets.get_market("us.equity")
    ny = ZoneInfo("America/New_York")

    def moment(day: int, hour: int, minute: int) -> int:
        return to_ns(datetime(2026, 3, day, hour, minute, tzinfo=ny))

    for (hour, minute), status in (((15, 51), Status.SHUTTING_DOWN), ((16, 30), Status.RUNNING)):
        s = Session(
            "NASDAQ:AAPL", us, start=moment(10, 7, 0), risk=RiskConfig(check_sessions=True)
        ).start()
        s.quote(moment(10, 10, 0), "99.9", "100.1")
        executor = s.long(stop_loss=D("0.05"))
        s.quote(moment(10, hour, minute), "89.9", "90.1")
        assert executor.status is status, (hour, minute)
        # sold in the closing phase, not the next morning
        assert len(s.sent) == (2 if status is Status.SHUTTING_DOWN else 1)
        order = s.rt.submit_order("other", "NASDAQ:AAPL", Side.BUY, D(1), "market")
        taken = s.rt.oms.get(order).state is not S.REJECTED
        assert taken is (status is Status.SHUTTING_DOWN)


def test_market_events_do_not_go_through_ended_executors_and_a_late_fill_finds_its_own():
    s = Session().start()
    s.trade(at(0.1), "100")
    ended = []
    for _ in range(50):  # each entry is cancelled unfilled, and the executor ends
        executor = s.strategy.start(
            PositionConfig(HL, "buy", D(1), entry="limit", entry_price=D(90))
        )
        entry = s.sent[-1]
        executor.stop(s.strategy.port)
        s.end(entry)
        assert executor.close_type is CloseType.EARLY_STOP
        ended.append((executor, entry))

    def walked(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("an ended executor was updated")

    for executor, _entry in ended[1:]:
        executor.update = walked  # type: ignore[method-assign]
    s.trade(at(1), "100")
    first, entry = ended[0]
    s.fill(entry, "1", "90")  # its entry had filled after all: it closes that
    close = s.sent[-1]
    assert (close.side, close.order_type, close.quantity) == (Side.SELL, "market", D(1))
    assert first.status is Status.SHUTTING_DOWN


class Exchange:
    """An exact exchange behind the stub venue: an order arrives, and each report comes back,
    after a random latency; fills and order states travel on two channels, each in order (as
    SSI's and Hyperliquid's do); a limit order fills in random parts once the price reaches
    it; nothing is refused and reduce-only is not enforced."""

    def __init__(self, s: Session, rng: random.Random) -> None:
        self.s, self.rng = s, rng
        self.queue: list[tuple[int, int, Callable[[], None]]] = []
        self.seq = itertools.count()
        self.trade_ids = itertools.count(1)
        self.now = T0
        self.last = {"order": 0, "fill": 0}
        self.book: dict[str, OrderRequest] = {}
        self.filled: dict[str, Decimal] = {}
        self.position = D(0)
        self.low = self.high = D(0)
        self.price = 100.0
        submit, cancel = s.venue.submit, s.venue.cancel

        def on_submit(order: OrderRequest) -> None:
            submit(order)
            self.later(lambda: self.arrive(order))

        def on_cancel(cid: str) -> None:
            cancel(cid)
            self.later(lambda: self.cancel(cid))

        s.venue.submit, s.venue.cancel = on_submit, on_cancel  # type: ignore[method-assign]

    def later(self, action: Callable[[], None]) -> None:
        delay = int(self.rng.uniform(0.01, 0.6) * NS)
        heapq.heappush(self.queue, (self.now + delay, next(self.seq), action))

    def report(self, event: OrderEvent | FillEvent, channel: str) -> None:
        at_ns = max(self.now + int(self.rng.uniform(0.01, 0.6) * NS), self.last[channel] + 1)
        self.last[channel] = at_ns

        def deliver() -> None:
            self.s.venue.sink(replace(event, ts_init=self.s.rt.clock.now_ns))

        heapq.heappush(self.queue, (at_ns, next(self.seq), deliver))

    def state(self, order: OrderRequest, state: OrderState) -> None:
        event = OrderEvent(
            ts_event=self.now, ts_init=self.now, client_order_id=order.client_order_id,
            instrument=HL, state=state, side=order.side, quantity=order.quantity,
            order_type=order.order_type, price=order.price,
            filled=self.filled[order.client_order_id],
        )  # fmt: skip
        self.report(event, "order")

    def fill(self, order: OrderRequest, quantity: Decimal, price: float) -> None:
        sign = 1 if order.side is Side.BUY else -1
        self.position += sign * quantity
        self.low, self.high = min(self.low, self.position), max(self.high, self.position)
        self.filled[order.client_order_id] += quantity
        event = FillEvent(
            ts_event=self.now, ts_init=self.now, client_order_id=order.client_order_id,
            instrument=HL, side=order.side, price=D(str(round(price, 2))), quantity=quantity,
            trade_id=f"X{next(self.trade_ids)}",
        )  # fmt: skip
        self.report(event, "fill")

    def arrive(self, order: OrderRequest) -> None:
        self.filled[order.client_order_id] = D(0)
        if order.order_type == "market":
            self.fill(order, order.quantity, self.price)
            return
        self.state(order, S.ACCEPTED)
        self.book[order.client_order_id] = order
        self.match()

    def match(self) -> None:
        for cid, order in list(self.book.items()):
            assert order.price is not None
            buy = order.side is Side.BUY
            if (self.price <= float(order.price)) if buy else (self.price >= float(order.price)):
                left = order.quantity - self.filled[cid]
                part = max(D(1), D(int(left * D(str(round(self.rng.random(), 2))))))
                self.fill(order, left if self.rng.random() < 0.5 else part, float(order.price))
                if self.filled[cid] >= order.quantity:
                    del self.book[cid]

    def cancel(self, cid: str) -> None:
        order = self.book.pop(cid, None)
        if order is not None:
            self.state(order, S.CANCELED)

    def run_to(self, ts: int) -> None:
        while self.queue and self.queue[0][0] <= ts:
            at_ns, _, action = heapq.heappop(self.queue)
            self.now = max(self.now, at_ns)
            self.s.rt.clock.advance_to(max(self.now, self.s.rt.clock.now_ns))
            action()
        self.now = ts


def random_executor(rng: random.Random) -> tuple[object, Decimal, int]:
    """A position, DCA or grid config of a random side, the most it may hold, and its sign."""
    side = rng.choice(("buy", "sell"))
    sign = 1 if side == "buy" else -1
    barriers = Barriers(
        stop_loss=D(rng.choice(("0.01", "0.03"))),
        take_profit=D(rng.choice(("0.01", "0.03"))),
        trailing_delta=rng.choice((None, D("0.02"))),
        time_limit=None if rng.random() < 0.6 else timedelta(seconds=rng.randint(5, 90)),
    )
    kind = rng.random()
    if kind < 0.5:
        quantity = D(rng.randint(1, 40))
        entry = (
            {}
            if rng.random() < 0.5
            else {
                "entry": "limit",
                "entry_price": D(100) - sign * D(rng.choice(("0", "0.5", "1"))),
                "entry_timeout": rng.choice((None, 1, 2)),
            }
        )
        return PositionConfig(HL, side, quantity, barriers=barriers, **entry), quantity, sign
    if kind < 0.8:
        sizes = [D(rng.randint(1, 20)) for _ in range(3)]
        levels = [DcaLevel(q, price=D(100) - sign * D(str(i * 0.7))) for i, q in enumerate(sizes)]
        return DcaConfig(HL, side, levels, barriers=barriers), sum(sizes, D(0)), sign
    quantity = D(rng.randint(1, 10))
    stop = D(96) if sign > 0 else D(104)
    grid = GridConfig(
        HL, side, D(97), D(103), levels=5, quantity_per_level=quantity, stop_price=stop
    )
    return grid, 5 * quantity, sign


def test_random_executors_on_two_report_channels_keep_the_ledger_and_their_side():
    """Random executors (position, DCA, grid, either side) on :class:`Exchange`: partial fills,
    stops sent while a fill travels, a kill switch and its re-arm.  Once every report arrived:
    the ledger holds what the exchange holds, no executor flipped its side or bought more than
    it plans, an executor that ended left nothing, and the risk engine refused nothing."""
    runs = ended = 0
    for seed in range(80):
        rng = random.Random(seed)
        s = Session()
        s.rt.risk.venue_post_only = lambda _instrument: True
        s.start()
        exchange = Exchange(s, rng)
        s.trade(T0, "100")
        config, most, sign = random_executor(rng)
        executor = s.strategy.start(config)
        kill_at = rng.randint(1, 400) if seed % 4 == 0 else None
        for step in range(1, 500):
            ts = T0 + step * NS // 10
            exchange.run_to(ts)
            exchange.price = max(1.0, exchange.price * (1 + rng.gauss(0, 0.002)))
            exchange.match()
            s.trade(ts, str(round(exchange.price, 2)))
            if step == kill_at:
                s.rt.kill_switch("test")
            if kill_at is not None and step == kill_at + 20:
                s.rt.rearm()
            partly = any(exchange.filled[cid] > 0 for cid in exchange.book)
            if executor.status is Status.RUNNING and partly and rng.random() < 0.3:
                s.strategy.orchestrator.stop(s.strategy.port, executor.id)
                s.strategy._drain()
        for _ in range(1000):  # no new prices: the reports in flight and the alarms play out
            if not exchange.queue:
                break
            exchange.run_to(exchange.queue[0][0])
        assert not exchange.queue, seed
        runs += 1
        ended += executor.is_done
        held = exchange.position
        assert s.rt.accounting.quantity(HL) == held, seed
        assert (exchange.low >= 0) if sign > 0 else (exchange.high <= 0), seed
        assert (exchange.high if sign > 0 else -exchange.low) <= most, seed
        assert not executor.is_done or held == 0, seed
        assert not [o for o in s.rt.oms.orders() if o.state is S.REJECTED], seed
    assert runs == 80 and ended > 40
