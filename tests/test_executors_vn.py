"""Vietnamese market realities for executors: lots of 100, T+2 settlement keeps exits pending,
short selling is rejected on HOSE, the price band rejects out-of-band exits."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

import pytest
from test_executors_runtime import BrokerPort, answer, closes, fake_rules, quote
from test_watched_exits import AAA, Session, ict, settled_hose
from test_watched_exits import ICT as VN
from test_watched_exits import hose as hose_session

from vietquant import markets
from vietquant.adapters import dnse, ssi
from vietquant.adapters.base import OrderRequest
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.executors import (
    Barriers,
    CloseType,
    CreateExecutor,
    DcaConfig,
    DcaLevel,
    ExecFill,
    ExecutorStrategy,
    GridConfig,
    PositionConfig,
    PositionExecutor,
    Status,
)
from vietquant.core.domain import Bar, Instrument, Side, to_ns
from vietquant.data.bars import MarketData
from vietquant.hft import HftAsset
from vietquant.hft.data import events_from_runtime
from vietquant.runtime.events import (
    BarEvent,
    BookSnapshot,
    FillEvent,
    InstrumentStatus,
    OrderEvent,
    OrderState,
    QuoteTick,
    StatusEvent,
    TradeTick,
)
from vietquant.runtime.executors import RuntimeExecutorStrategy
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.notify import NotificationManager
from vietquant.runtime.replay import bar_events
from vietquant.runtime.risk import ExitRoom
from vietquant.runtime.strategy import Strategy
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
HOSE = markets.get_market("vn.hose")
INST = Instrument("AAA", currency="VND", tick_size=D(10), lot_size=D(100))
CASH = D(10**9)


def vn_bars(rows):
    out, day = [], date(2026, 11, 9)  # a Monday
    for row in rows:
        while day.weekday() >= 5:
            day += timedelta(days=1)
        out.append(
            Bar("AAA", to_ns(datetime.combine(day, time(0), tzinfo=UTC)), *map(D, row), D(10**6))
        )
        day += timedelta(days=1)
    return out


def flat(p):
    return (p, p, p, p)


def once(config):
    state = {"i": -1}

    def controller(view):
        state["i"] += 1
        return [CreateExecutor(config)] if state["i"] == 0 else []

    return controller


def engine(rows, config, rules=True):
    strategy = ExecutorStrategy(once(config), rules={"AAA": HOSE} if rules else None)
    result = run_backtest(
        MarketData.from_bars(vn_bars(rows)),
        {"AAA": INST},
        strategy,
        BacktestConfig(initial_cash=CASH, base_currency="VND", markets={"AAA": HOSE}),
    )
    return result, strategy


def runtime(rows, config):
    venue = SimulatedVenue({"SIM:AAA": HOSE}.__getitem__, max_leverage=D(1))
    rt = Runtime(rules={"SIM:AAA": HOSE}, venue=venue, initial_cash=CASH, currency="VND")
    strategy = RuntimeExecutorStrategy(instruments=["SIM:AAA"], controllers=once(config))
    rt.add_strategy(strategy)
    rt.run(bar_events(vn_bars(rows)))
    return rt, strategy


# gap through the stop while the shares are unsettled: the stop waits for T+2
GAP_ROWS = [
    flat(25_000),
    (25_000, 25_100, 24_900, 25_000),  # Tue: the entry fills at the open
    (24_000, 24_100, 23_900, 24_000),  # Wed: gaps through the 24 000 stop, shares unsettled
    (23_800, 23_900, 23_700, 23_800),  # Thu: settled; the pending stop fills at the open
    (23_800, 23_900, 23_700, 23_800),
]


def vn_config(symbol="AAA", **kwargs):
    barriers = Barriers(stop_loss=D("0.04"), take_profit=D("0.06"))
    return PositionConfig(symbol, "buy", D(650), barriers=barriers, **kwargs)


def test_stop_stays_pending_until_the_shares_settle_then_fills_at_that_open():
    result, strategy = engine(GAP_ROWS, vn_config())
    ex = strategy.orchestrator.get("position-1")
    bars = vn_bars(GAP_ROWS)
    buy_day = datetime.fromtimestamp(bars[1].ts_ns / 1e9, UTC).date()
    sellable = HOSE.calendar.add_trading_days(buy_day, HOSE.settlement_days)  # independent oracle
    assert sellable == date(2026, 11, 12)
    sells = [f for f in result.fills if f.side.value == "sell"]
    assert len(result.fills) == 2
    assert datetime.fromtimestamp(sells[0].ts_ns / 1e9, UTC).date() == sellable
    assert sells[0].price == D(23_800)  # the open of the first sellable bar, not the stop level
    assert sells[0].quantity == D(600)  # 650 rounds down to six lots of 100
    assert ex.settlement_blocked_until == sellable
    assert ex.close_type is CloseType.STOP_LOSS
    assert any("waited" in w or "settle" in w for w in result.warnings)


def test_runtime_gives_the_same_t_plus_2_exit():
    result, _ = engine(GAP_ROWS, vn_config())
    rt, strategy = runtime(GAP_ROWS, vn_config("SIM:AAA"))
    got = [(f.side, f.quantity, f.price, f.ts_init, f.fee) for f in rt.cache.fills()]
    assert got == [(f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in result.fills]
    assert strategy.orchestrator.get("position-1").close_type is CloseType.STOP_LOSS


def test_take_profit_waits_for_settlement_too():
    rows = [
        flat(25_000),
        (25_000, 25_100, 24_900, 25_000),  # entry
        (25_000, 26_700, 24_950, 26_500),  # the 26 500 target is touched on the first day
        (26_500, 26_600, 26_400, 26_500),
        (26_500, 26_600, 26_400, 26_500),
    ]
    result, strategy = engine(rows, vn_config())
    sell = next(f for f in result.fills if f.side.value == "sell")
    assert datetime.fromtimestamp(sell.ts_ns / 1e9, UTC).date() == date(2026, 11, 12)
    assert strategy.orchestrator.get("position-1").settlement_blocked_until == date(2026, 11, 12)


def test_executor_sizes_and_settles_under_the_rules_of_the_bar_date():
    # HOSE in 2019: board lot 10 and shares sellable T+3 (lot 100 from 2021-01-04, T+2 from
    # 2022-08-29); a 650-share entry keeps 650 shares and its stop waits for Friday 2019-11-08
    book = markets.get_rulebook("vn.hose")
    rows = [flat(25_000), *GAP_ROWS[1:], flat(23_800)]
    day, bars = date(2019, 11, 4), []  # a Monday
    for row in rows:
        while day.weekday() >= 5:
            day += timedelta(days=1)
        stamp = to_ns(datetime.combine(day, time(0), tzinfo=UTC))
        bars.append(Bar("AAA", stamp, *map(D, row), D(10**6)))
        day += timedelta(days=1)
    strategy = ExecutorStrategy(once(vn_config()), rules={"AAA": book})
    result = run_backtest(
        MarketData.from_bars(bars),
        {"AAA": Instrument("AAA", currency="VND", tick_size=D(10), lot_size=D(10))},
        strategy,
        BacktestConfig(initial_cash=CASH, base_currency="VND", markets={"AAA": book}),
    )
    dates = [
        (f.side.value, f.quantity, datetime.fromtimestamp(f.ts_ns / 1e9, UTC).date())
        for f in result.fills
    ]
    assert dates == [("buy", D(650), date(2019, 11, 5)), ("sell", D(650), date(2019, 11, 8))]
    ex = strategy.orchestrator.get("position-1")
    assert ex.settlement_blocked_until == date(2019, 11, 8)
    assert ex.close_type is CloseType.STOP_LOSS


@pytest.mark.parametrize("with_rules", [True, False])
def test_short_executors_are_rejected_with_the_venue_reason(with_rules):
    config = PositionConfig("AAA", "sell", D(100), barriers=Barriers(stop_loss=D("0.03")))
    result, strategy = engine(GAP_ROWS, config, rules=with_rules)
    ex = strategy.orchestrator.get("position-1")
    assert ex.close_type is CloseType.FAILED
    assert not result.fills
    if with_rules:
        assert ex.reason == "short selling not allowed on vn.hose"
        assert not result.orders  # rejected before any order was sent
    else:  # the engine itself refuses the fill, with the same wording
        assert "short selling not allowed on vn.hose" in result.orders[0].reason


def test_short_executors_are_rejected_on_the_runtime_too():
    config = PositionConfig("SIM:AAA", "sell", D(100))
    rt, strategy = runtime(GAP_ROWS, config)
    ex = strategy.orchestrator.get("position-1")
    assert ex.close_type is CloseType.FAILED
    assert ex.reason == "short selling not allowed on vn.hose"
    assert not rt.cache.fills()


def test_dca_and_grid_short_sides_are_rejected_on_hose():
    dca = DcaConfig("AAA", "sell", [DcaLevel(D(100), price=D(26_000))])
    grid = GridConfig("AAA", "sell", D(26_000), D(27_000), levels=3, quantity_per_level=D(100))
    for config in (dca, grid):
        result, strategy = engine(GAP_ROWS, config)
        ex = strategy.orchestrator.get(strategy.orchestrator.report()["id"][0])
        assert ex.close_type is CloseType.FAILED and "short selling" in ex.reason


def test_an_out_of_band_exit_is_rejected_by_the_venue_and_reported():
    # the +12 % target (28 000) lies above the ceiling 26 750 (25 000 + 7 %)
    config = PositionConfig(
        "AAA", "buy", D(600), barriers=Barriers(stop_loss=D("0.04"), take_profit=D("0.12"))
    )
    rows = [flat(25_000), (25_000, 25_100, 24_900, 25_000), flat(25_000), flat(25_000)]
    result, strategy = engine(rows, config)
    ex = strategy.orchestrator.get("position-1")
    target = next(r for r in result.orders if r.order.tag.endswith("take_profit"))
    assert target.status.value == "rejected" and "outside the daily band" in target.reason
    assert any("take_profit order" in w for w in ex.warnings)
    assert ex.is_active and ex.held == D(600)  # the stop still protects the position


def test_dca_levels_and_grid_prices_snap_to_the_hose_tick_ladder_and_lots():
    # ladder: 50 VND steps from 10 000 to 49 950; levels computed off 25 000 * (1 - 0.0123)
    level = DcaLevel(D(25_000_000), offset=D("0.0123"))
    dca = DcaConfig("AAA", "buy", [level], amount_unit="quote", reference_price=D(25_000))
    result, strategy = engine(GAP_ROWS, dca)
    (record,) = result.orders
    assert record.order.limit_price == D(24_650)  # 24 692.5 rounds down to the 50 tick
    assert record.order.quantity == D(1000)  # 25 000 000 / 24 650 = 1014 -> ten lots


# -- call auctions the venue announces (DNSE session channel) ---------------------------------


def _session(book, ts: int, event_id: str):
    """``event_id`` of the HOSE product group (STO) on board G1 at ``ts``, through the DNSE
    mapping a stream uses."""
    when = datetime.fromtimestamp(ts / 1e9, VN).isoformat()
    msg = {"T": "s", "marketId": "STO", "boardId": "G1", "eventId": event_id,
           "tradingSessionId": "40", "tscProdGrpId": "STO", "time": when}  # fmt: skip
    return dnse.data_events(msg, venues={"AAA": "HOSE"}, ts_init=ts, book=book)


def _feed(s, book, ts: int, event_id: str) -> None:
    s.rt.clock.advance_to(ts)
    events = _session(book, ts, event_id)
    if events:  # a restricted share keeps its auction when continuous trading starts
        s.rt.process(events)


def test_a_market_close_waits_while_the_venue_says_an_auction_it_added_runs():
    s, executor = settled_hose(stop_loss=D("0.05"))
    book = dnse._StatusBook({"AAA": "HOSE"})
    _feed(s, book, ict(12, 10), "AA1")  # an auction inside the calendar's continuous trading
    s.quote(ict(12, 10, 1), "18850", "18950")  # mid 18,900: through the stop, no print
    s.rt.clock.advance_to(ict(12, 10, 4))
    assert len(s.sent) == 1
    (warning,) = s.notes("warning")
    assert warning.startswith(
        "stop level 19000 reached (price 18900): 100 HOSE:AAA still held; the close waits: the "
        "venue announced a call auction for HOSE:AAA since 10:00 (auction: session AA1"
    )
    market = OrderRequest("m-1", AAA, Side.BUY, D(100))
    s.rt.risk.config = replace(s.rt.risk.config, check_sessions=True)
    assert "the venue announced a call auction for HOSE:AAA" in s.rt.risk.check(market)
    _feed(s, book, ict(12, 10, 5), "AB1")  # continuous trading: the close goes at once
    close = s.sent[1]
    assert (close.order_type, close.quantity) == ("market", D(100))
    assert s.rt.clock.now_ns == ict(12, 10, 5) and s.rt.risk.check(market) is None
    assert s.notes("warning")[1] == (
        "stop level 19000 reached (price 18900): the close of 100 HOSE:AAA goes now; it waited "
        "since 2026-03-12 10:01"
    )


@pytest.mark.parametrize(
    ("announced", "stop_at", "evidence"),
    [
        ((9, 0), (9, 26), "quote"),  # ten minutes into the continuous session of 09:15
        ((11, 30), (13, 11), "quote"),  # and into the one of 13:00
        ((10, 0), (10, 1), "trade"),  # a trade printed: the book matches
    ],
)
def test_an_announcement_whose_end_was_missed_does_not_hold_the_close(announced, stop_at, evidence):
    s, _ = settled_hose(stop_loss=D("0.05"))
    book = dnse._StatusBook({"AAA": "HOSE"})
    _feed(s, book, ict(12, *announced), "AW8" if announced == (11, 30) else "AA1")
    if announced == (9, 0):  # an auction ends by the calendar only with prints since 09:15
        s.rt.clock.advance_to(ict(12, 9, 20))
        s.rt.process([_print(ict(12, 9, 20), "HOSE:BBB")])
    if evidence == "quote":
        s.quote(ict(12, *stop_at), "18850", "18950")
    else:
        s.trade(ict(12, *stop_at), "18900")
    assert [o.order_type for o in s.sent] == ["market", "market"]


def _print(when: int, instrument: str = "HOSE:AAA", off_book: bool = False) -> TradeTick:
    return TradeTick(ts_event=when, ts_init=when, instrument=instrument, price=D(18900),
                     size=D(100), off_book=off_book)  # fmt: skip


def _bar(when: int, instrument: str = "HOSE:AAA") -> BarEvent:
    """A one-minute bar with volume closing at ``when``."""
    return BarEvent(ts_event=when, ts_init=when, instrument=instrument, interval="1m",
                    open=D(18800), high=D(18900), low=D(18700), close=D(18800),
                    volume=D(9000))  # fmt: skip


def _at(s, when: int, *events) -> None:
    s.rt.clock.advance_to(when)
    s.rt.process(list(events))


@pytest.mark.parametrize("status", [InstrumentStatus.AUCTION, InstrumentStatus.HALTED])
def test_bars_with_volume_show_that_the_share_trades_again(status):
    s, _ = settled_hose(stop_loss=D("0.05"))
    said, second = ict(12, 10), 10**9
    s.rt.clock.advance_to(said)
    detail = "kept through a reconnect" if status is InstrumentStatus.HALTED else ""
    s.rt.process([StatusEvent(ts_event=said, ts_init=said, instrument=AAA, status=status,
                              detail=detail)])  # fmt: skip
    _at(s, said + 30 * second, _bar(said + 30 * second))  # opened before the word
    s.rt.clock.advance_to(said + 80 * second)
    assert len(s.sent) == 1
    _at(s, said + 90 * second, _bar(said + 90 * second))
    s.rt.clock.advance_to(said + 200 * second)
    assert len(s.sent) == 2


def test_book_changes_count_by_their_exchange_time():
    s, _ = settled_hose(stop_loss=D("0.05"))
    _said(s, ict(12, 11, 30), InstrumentStatus.PRE_OPEN)
    s.trade(ict(12, 11, 30) + 10**9, "18900")
    stale = BookSnapshot(ts_event=ict(12, 11, 29), ts_init=ict(12, 13, 5), instrument="HOSE:BBB",
                         bids=(), asks=())  # fmt: skip
    _at(s, ict(12, 13, 5), stale)  # stamped before the afternoon, received in it
    s.rt.clock.advance_to(ict(12, 13, 20))
    assert len(s.sent) == 1


@pytest.mark.parametrize(("exchange", "closes"), [(True, 2), (False, 1)])
def test_a_kept_halt_of_the_exchange_ends_with_any_shares_print(exchange, closes):
    s, _ = settled_hose(stop_loss=D("0.05"))
    s.rt.clock.advance_to(ict(12, 10))
    detail = "kept through a reconnect"
    if exchange:  # SSI's HALT flag is the exchange's; DNSE halts a share
        detail = f"exchange halt {detail}"
    s.rt.process([StatusEvent(ts_event=ict(12, 10), ts_init=ict(12, 10), instrument=AAA,
                              status=InstrumentStatus.HALTED, detail=detail)])  # fmt: skip
    s.quote(ict(12, 10, 1), "18850", "18950")
    _at(s, ict(12, 10, 2), _print(ict(12, 10, 2), "HOSE:BBB"))
    s.rt.clock.advance_to(ict(12, 10, 5))
    assert len(s.sent) == closes


def test_a_late_print_does_not_replace_a_newer_one():
    s, _ = settled_hose()
    s.trade(ict(12, 10, 5), "19500")
    late = replace(_print(ict(12, 10, 6)), ts_event=ict(12, 9, 58))  # at 18,900
    _at(s, ict(12, 10, 6), late)
    assert s.rt.cache.trade(AAA).ts_event == ict(12, 10, 5)
    assert s.rt.accounting.position(AAA).mark == D(19500)  # the ledger keeps the newer price too


def test_no_consumer_takes_an_off_book_trade_for_the_books(tmp_path):
    from types import SimpleNamespace

    from vietquant.cli.live import _PriceSink
    from vietquant.hft.calibrate import infer_asset
    from vietquant.rl.runtime_env import DecisionCore
    from vietquant.runtime.audit import audit_events
    from vietquant.runtime.cross_venue import CrossVenueMaker
    from vietquant.runtime.killswitch import KillConfig, KillMonitor

    now = ict(12, 10)
    odd = replace(_print(now + 10**9, off_book=True), price=D(18700), size=D(7))

    def quote(ts):
        return QuoteTick(ts_event=ts, ts_init=ts, instrument=AAA, bid=D(19500), bid_size=D(1000),
                         ask=D(19550), ask_size=D(1000))  # fmt: skip

    book = [quote(now), replace(_print(now), price=D(19500), size=D(100))]
    assert infer_asset([*book, odd], "HOSE:AAA") == infer_asset(book, "HOSE:AAA")
    panel = _PriceSink()
    panel.write(odd)
    assert panel.prices == {}
    spec = SimpleNamespace(decision_on="trade", instrument=AAA, interval=None, lookback=1)
    assert not DecisionCore(spec).qualifies(odd)
    maker = SimpleNamespace(_feed=1, instrument=AAA, _trades=[], rules=lambda i: HOSE,
                            _requote=lambda: None)  # fmt: skip
    CrossVenueMaker.on_trade(maker, odd)
    assert maker._trades == []
    fill = FillEvent(ts_event=odd.ts_event, ts_init=odd.ts_init, client_order_id="c",
                     instrument=AAA, side=Side.BUY, price=D(18800), quantity=D(100))  # fmt: skip
    order = OrderEvent(ts_event=now, ts_init=now, client_order_id="c", instrument=AAA,
                       state=OrderState.ACCEPTED, side=Side.BUY, quantity=D(100),
                       order_type="limit", price=D(18800))  # fmt: skip
    explained = audit_events([quote(now), order, odd, fill]).to_dict()
    assert explained == audit_events([quote(now), order, fill]).to_dict()
    s, _ = settled_hose()
    s.rt.clock.advance_to(now)
    monitor = KillMonitor(KillConfig(stale_data_ms=60_000))
    monitor.start(now, [AAA])
    s.rt._monitor = monitor
    s.rt.process([quote(now)])
    for minute in (1, 2, 3):
        when = ict(12, 10, minute)
        _at(s, when, replace(odd, ts_event=when, ts_init=when))
    assert monitor.check(s.rt.clock.now_ns) is not None


def _said(s, when: int, status: InstrumentStatus) -> None:
    s.rt.clock.advance_to(when)
    s.rt.process([StatusEvent(ts_event=when, ts_init=when, instrument=AAA, status=status)])


@pytest.mark.parametrize(
    ("status", "said_at", "stop_at", "held_at", "goes_at"),
    [  # an opening auction that overruns, an early close, a break, and a halt: never ended
        (InstrumentStatus.AUCTION, (9, 0), (9, 16), (9, 24), (9, 25)),
        (InstrumentStatus.CLOSED, (10, 0), (10, 1), (13, 9), (13, 10)),
        (InstrumentStatus.PRE_OPEN, (11, 30), (13, 1), (13, 9), (13, 10)),
        (InstrumentStatus.HALTED, (10, 0), (10, 1), (14, 29), None),
    ],
)
def test_the_calendar_ends_a_venue_word_only_ten_minutes_into_continuous_trading(
    status, said_at, stop_at, held_at, goes_at
):
    s, _ = settled_hose(stop_loss=D("0.05"))
    _said(s, ict(12, *said_at), status)
    s.quote(ict(12, *stop_at), "18850", "18950")  # through the stop, no print
    if status in (InstrumentStatus.CLOSED, InstrumentStatus.PRE_OPEN):
        s.quote(ict(12, 13, 5), "18850", "18950")  # the venue is open in the afternoon
    elif status is InstrumentStatus.AUCTION:  # quotes move in an auction: a print is needed
        s.rt.clock.advance_to(ict(12, 9, 20))
        s.rt.process([_print(ict(12, 9, 20), "HOSE:BBB")])
    s.rt.clock.advance_to(ict(12, *held_at))
    assert len(s.sent) == 1
    s.rt.clock.advance_to(ict(12, *(goes_at or (14, 29))))
    assert len(s.sent) == (1 if goes_at is None else 2)


def test_quotes_alone_do_not_end_an_auction_word():
    s, _ = settled_hose(stop_loss=D("0.05"))  # quotes move while an auction still runs
    _said(s, ict(12, 9), InstrumentStatus.AUCTION)
    s.quote(ict(12, 9, 16), "18850", "18950")  # through the stop, no print
    s.rt.clock.advance_to(ict(12, 9, 40))
    assert len(s.sent) == 1


def test_without_market_data_the_calendar_does_not_end_the_venues_word():
    s, executor = settled_hose(stop_loss=D("0.05"))
    _said(s, ict(12, 11, 30), InstrumentStatus.PRE_OPEN)  # then no afternoon, as on 2021-06-01
    s.trade(ict(12, 11, 30) + 10**9, "18900")  # the morning's last print, through the stop
    s.rt.clock.advance_to(ict(12, 14, 0))
    assert len(s.sent) == 1 and s.notes("warning")
    other = QuoteTick(ts_event=ict(12, 14, 1), ts_init=ict(12, 14, 1), instrument="HOSE:BBB",
                      bid=D(10), bid_size=D(1), ask=D(11), ask_size=D(1))  # fmt: skip
    s.rt.clock.advance_to(ict(12, 14, 1))
    s.rt.process([other])  # any instrument of the exchange shows that it is open
    s.rt.clock.advance_to(ict(12, 14, 3))
    assert [o.order_type for o in s.sent] == ["market", "market"]


@pytest.mark.parametrize("broker", ["dnse", "ssi"])
def test_a_halt_kept_through_a_reconnect_ends_with_a_print_after_it(broker):
    s, _ = settled_hose(stop_loss=D("0.05"))
    s.rt.risk.config = replace(s.rt.risk.config, check_sessions=True)
    s.rt.clock.advance_to(ict(12, 10))
    venues = {"AAA": "HOSE"}
    if broker == "dnse":
        book = dnse._StatusBook(venues)
        secdef = {"T": "sd", "marketId": "STO", "boardId": "G1", "symbol": "AAA",
                  "basicPrice": 20.0, "ceilingPrice": 21.4, "floorPrice": 18.6,
                  "securityStatus": "HALT",
                  "time": {"Seconds": ict(12, 10) // 10**9, "Nanos": 0}}  # fmt: skip
        halt = dnse.data_events(secdef, venues=venues, ts_init=ict(12, 10), book=book)

        def lost(now):
            return book.drop(now)
    else:
        mapper = ssi._Mapper(venues, frozenset({"status"}), D(1), D(1000))
        flag = {
            "topic": "market.FLAG",
            "data": {"b": "HOSE", "t": "2026/03/12 10:00:00", "f": "HALT"},
        }
        halt = mapper.map(flag, ict(12, 10))
        lost = mapper.reconnected
    s.rt.process(halt)
    s.trade(ict(12, 10, 1), "18900")  # a print under a halt that was heard all along: held
    s.rt.clock.advance_to(ict(12, 10, 3))
    assert len(s.sent) == 1 and s.rt.risk.check(OrderRequest("m", AAA, Side.BUY, D(100)))
    s.rt.clock.advance_to(ict(12, 10, 5))
    s.rt.process(lost(ict(12, 10, 5)))  # the message that ended it may be in the gap
    s.rt.clock.advance_to(ict(12, 10, 8))
    assert len(s.sent) == 1
    s.trade(ict(12, 10, 9), "18900")
    s.rt.clock.advance_to(ict(12, 10, 11))
    assert [o.order_type for o in s.sent] == ["market", "market"]


def test_an_off_book_trade_is_no_price_of_the_book():
    s, _ = settled_hose(stop_loss=D("0.05"))
    seen = []
    s.rt.bus.subscribe(TradeTick, seen.append)
    s.quote(ict(12, 10), "19500", "19550")
    s.trade(ict(12, 10, 1), "19500")
    put_through = TradeTick(ts_event=ict(12, 10, 2), ts_init=ict(12, 10, 2), instrument=AAA,
                            price=D(18700), size=D(500000), off_book=True)  # fmt: skip
    s.rt.clock.advance_to(ict(12, 10, 2))
    s.rt.process([put_through])
    assert seen[-1] is put_through and len(s.sent) == 1  # no stop, the strategy still sees it
    assert s.rt.cache.price(AAA) == D(19500)
    assert s.rt.accounting.position(AAA).mark == D(19500)

    venue = SimulatedVenue(lambda _: HOSE)
    rt = Runtime(rules={"*": HOSE}, venue=venue, initial_cash=CASH, currency="VND")
    strategy, fills = rt.add_strategy(Strategy("s", (AAA,))), []
    rt.bus.subscribe(FillEvent, fills.append)
    rt.start(ict(12, 10) - 10**9)

    def quote(ts):
        return QuoteTick(ts_event=ts, ts_init=ts, instrument=AAA, bid=D(19500), bid_size=D(1000),
                         ask=D(19550), ask_size=D(1000))  # fmt: skip

    rt.process([quote(ict(12, 10))])
    strategy.submit(AAA, Side.BUY, D(1000), "limit", D(19000))
    rt.process([quote(ict(12, 10, 1))])
    rt.process([put_through])
    assert fills == []

    tape = events_from_runtime([quote(ict(12, 10)), put_through], HftAsset("AAA", D(50), D(100)))
    assert all(e.qty != 5000 for e in tape)


def test_a_print_off_the_main_board_does_not_end_an_auction():
    s, _ = settled_hose(stop_loss=D("0.05"))
    book = dnse._StatusBook({"AAA": "HOSE"})
    _feed(s, book, ict(12, 10), "AA1")

    def printed(when: int, board: str) -> None:
        s.rt.clock.advance_to(when)
        msg = {"T": "te", "marketId": "STO", "boardId": board, "symbol": "AAA",
               "matchPrice": 18.9, "matchQtty": 100, "side": "SELL",
               "time": datetime.fromtimestamp(when / 1e9, VN).isoformat()}  # fmt: skip
        s.rt.process(dnse.data_events(msg, ts_init=when))

    printed(ict(12, 10, 1), "T1")  # a put-through: not the order book's
    s.rt.clock.advance_to(ict(12, 10, 3))
    assert len(s.sent) == 1
    printed(ict(12, 10, 4), "G1")
    s.rt.clock.advance_to(ict(12, 10, 6))  # at the executor's next look, a minute at most
    assert len(s.sent) == 2


def test_a_movers_close_waits_for_its_first_hose_session_through_the_suspended_days():
    from test_watched_exits import Session

    from vietquant.markets.vn_history import hnx_to_hose

    def when(day: int, hour: int, minute: int = 0) -> int:
        return to_ns(datetime(2026, 12, day, hour, minute, tzinfo=VN))

    book, shs = hnx_to_hose(), "HNX:SHS"
    s = Session(shs, book.latest.rules, rules_by={shs: book}, start=when(14, 9, 30), tifs=("day",))
    s.start().rt.clock.advance_to(when(14, 10))
    s.long("100", "20000", stop_loss=D("0.05"))
    s.rt.clock.advance_to(when(24, 9, 50))
    s.trade(when(24, 10), "18900")  # through the stop on a suspended day
    room = s.rt.risk.exit_room(shs, Side.SELL, D(100), "market")
    assert (room.quantity, room.level, room.ready_ns) == (0, "warning", when(28, 9))
    assert "takes no orders" in room.reason and "2026-12-28" in room.reason
    assert s.rt.risk.opens_at(shs, "market") == when(28, 9)
    buy = OrderRequest("l-1", shs, Side.BUY, D(100), "limit", D(18900))
    assert "2026-12-28" in s.rt.risk.check(buy)
    s.rt.clock.advance_to(when(25, 14))
    assert len(s.sent) == 1  # nothing reaches the broker
    s.rt.clock.advance_to(when(28, 9, 16))
    assert [o.order_type for o in s.sent] == ["market", "market"]


@pytest.mark.parametrize("state", [InstrumentStatus.HALTED, InstrumentStatus.CLOSED])
def test_a_halt_or_close_of_an_earlier_day_refuses_no_order(state):
    s, _ = settled_hose()
    s.rt.risk.config = replace(s.rt.risk.config, check_sessions=True)
    s.rt.clock.advance_to(ict(12, 10))
    sell = OrderRequest("m-1", AAA, Side.SELL, D(100))

    def said(when: int) -> str | None:
        status = StatusEvent(ts_event=when, ts_init=ict(12, 10), instrument=AAA, status=state)
        s.rt.process([status])
        return s.rt.risk.check(sell)

    assert said(ict(11, 15)) is None
    assert said(ict(12, 9, 30)) == f"HOSE:AAA is {state.value}"
    s.trade(ict(12, 10, 1), "20000")  # a print ends a "closed", never a halt
    assert (s.rt.risk.check(sell) is None) is (state is InstrumentStatus.CLOSED)


def test_a_restricted_share_never_gets_a_market_close_in_its_periodic_auctions():
    s, executor = settled_hose(stop_loss=D("0.05"))
    book = dnse._StatusBook({"AAA": "HOSE"})
    secdef = {"T": "sd", "marketId": "STO", "boardId": "G1", "symbol": "AAA",
              "basicPrice": 20.0, "ceilingPrice": 21.4, "floorPrice": 18.6,
              "securityStatus": "NO_HALT", "symbolAdminStatusCode": "RES",
              "symbolTradingSanctionStatusCode": "NRM",
              "time": {"Seconds": ict(12, 8, 30) // 10**9, "Nanos": 0}}  # fmt: skip
    s.rt.clock.advance_to(ict(12, 8, 30))
    s.rt.process(
        dnse.data_events(secdef, venues={"AAA": "HOSE"}, ts_init=ict(12, 8, 30), book=book)
    )
    for ts, event_id in ((ict(12, 9), "AA1"), (ict(12, 9, 15), "AB1"), (ict(12, 9, 15), "CD1")):
        _feed(s, book, ts, event_id)
    s.trade(ict(12, 9, 20), "18900")
    _feed(s, book, ict(12, 9, 30), "BB1")  # continuous trading for normal shares only
    s.rt.clock.advance_to(ict(12, 11))
    assert len(s.sent) == 1 and executor.status is Status.SHUTTING_DOWN
    (error,) = s.notes("error")  # at once, and in plain words
    assert error.startswith(
        "stop level 19000 reached (price 18900): 100 HOSE:AAA still held; the close waits: there "
        "is no continuous trading for HOSE:AAA (venue status since 08:30: auction: "
    )
    assert error.endswith(
        "restricted share: call auctions only): this close cannot be sent as a market order; "
        "close it with a limit order in the next auction"
    )


def test_an_auction_status_of_an_earlier_day_leaves_the_calendar_to_decide():
    s, executor = hose_session(stop_loss=D("0.05"))
    book = dnse._StatusBook({"AAA": "HOSE"})
    _feed(s, book, ict(11, 9), "AA1")  # Wednesday; no later session event arrives
    s.rt.clock.advance_to(ict(12, 9, 15))
    s.trade(ict(12, 9, 16), "18900")
    assert [o.order_type for o in s.sent] == ["market", "market"]


# -- held-back closes reach the user: a notification per moment ------------------------------


class _Recorder:
    """A notification channel that keeps what it was given."""

    name = "recorder"
    enabled = True

    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def send(self, text: str, event, *, silent: bool = False) -> bool:
        if event.kind == "exit_waits":  # not the fills
            self.sent.append((event.fields["state"], text))
        return True


def _pushed(
    restricted: bool, settings: dict[str, str] | None = None, stop: bool = False
) -> list[tuple[str, str]]:
    """What is pushed of a stop reached at 10:01 in an auction the venue announced at 10:00,
    inside continuous trading, and that ends at 10:05; ``stop``: the node stops at 10:04."""
    channel = _Recorder()
    notifier = NotificationManager([channel], settings=settings)
    s = Session(AAA, HOSE, start=ict(9, 9, 30), tifs=("day",), notifier=notifier).start()
    s.rt.clock.advance_to(ict(9, 10))
    s.long("100", "20000", stop_loss=D("0.05"))
    s.rt.clock.advance_to(ict(12, 8))
    book = dnse._StatusBook({"AAA": "HOSE"})
    if restricted:
        secdef = {"T": "sd", "marketId": "STO", "boardId": "G1", "symbol": "AAA",
                  "basicPrice": 20.0, "ceilingPrice": 21.4, "floorPrice": 18.6,
                  "symbolAdminStatusCode": "RES", "symbolTradingSanctionStatusCode": "NRM",
                  "time": {"Seconds": ict(12, 8, 30) // 10**9, "Nanos": 0}}  # fmt: skip
        s.rt.clock.advance_to(ict(12, 8, 30))
        s.rt.process(
            dnse.data_events(secdef, venues={"AAA": "HOSE"}, ts_init=ict(12, 8, 30), book=book)
        )
    _feed(s, book, ict(12, 10), "AA1")
    s.quote(ict(12, 10, 1), "18850", "18950")  # mid 18,900, no print
    s.rt.clock.advance_to(ict(12, 10, 4))  # the executor asks again every minute: no new push
    if stop:
        s.rt.stop()
        return channel.sent
    _feed(s, book, ict(12, 10, 5), "AB1")
    s.rt.clock.advance_to(ict(12, 10, 10))
    return channel.sent


def test_a_held_back_close_is_pushed_when_it_waits_and_when_it_goes_once_each():
    waits, goes = _pushed(restricted=False)
    assert waits[0] == "waiting" and goes[0] == "gone"
    assert waits[1].startswith("Exit close waiting HOSE:AAA (executor position-1): the venue ")
    assert goes[1] == (
        "Exit close gone HOSE:AAA (executor position-1): it waited since 2026-03-12 10:01"
    )
    assert _pushed(restricted=False, settings={"exit_waits": "off"}) == []


def test_a_close_that_cannot_be_sent_is_pushed_once_as_blocked():
    [(state, text)] = _pushed(restricted=True)
    assert state == "blocked"
    assert text.endswith(
        "this close cannot be sent as a market order; close it with a limit order in the next "
        "auction"
    )


def test_a_close_still_waiting_when_the_node_stops_is_pushed_as_blocked():
    # executors are not restored after a restart: nothing sends this close any more
    waits, stops = _pushed(restricted=False, stop=True)
    assert waits[0] == "waiting" and stops[0] == "blocked"
    assert stops[1] == (
        "Exit close blocked HOSE:AAA (executor position-1): its close is not done and executors "
        "are not restored after a restart; its orders at the broker are cancelled at shutdown "
        "unless run.cancel_on_shutdown is false; close the position at the broker"
    )


def test_a_close_sent_one_order_at_a_time_is_told_when_it_waits_and_when_its_last_part_goes():
    s = Session(AAA, HOSE, start=ict(9, 9, 30), tifs=("day",)).start()
    s.rt.clock.advance_to(ict(9, 10))
    s.long("300", "20000", stop_loss=D("0.05"))
    s.rt.clock.advance_to(ict(12, 10))  # Thursday: the shares are settled
    # one order carries 2,000,000 / 18,900 = 105.8 shares: one lot of 100
    s.rt.risk.config = replace(s.rt.risk.config, max_order_notional=D(2_000_000))
    s.trade(ict(12, 10, 1), "18900")
    for _ in range(3):
        s.fill(s.sent[-1], "100", "18900")
    assert [o.quantity for o in s.sent[1:]] == [D(100)] * 3
    told = [(e.data["exit_waits"], e.message) for e in s.logs if "exit_waits" in e.data]
    assert [state for state, _ in told] == ["waiting", "gone"]
    assert told[1][1] == (
        "stop level 19000 reached (price 18900): the close of 100 HOSE:AAA goes now; it waited "
        "since 2026-03-12 10:01"
    )


def _two_hose_longs() -> Session:
    """Two executors that each bought 100 HOSE:AAA at 20,000 on Monday 9 March at 10:00
    (stops at 19,000; sellable on Wednesday at 13:00); then at most one order a second."""
    s = Session(AAA, HOSE, start=ict(9, 9, 30), tifs=("day",)).start()
    s.rt.clock.advance_to(ict(9, 10))
    for _ in range(2):
        s.long("100", "20000", stop_loss=D("0.05"))
    s.rt.risk.config = replace(s.rt.risk.config, max_orders_per_second=1)
    return s


def _sells(s: Session) -> int:
    return sum(o.side is Side.SELL for o in s.sent)


def _told(s: Session) -> list[tuple[str, str]]:
    return [(e.data["executor"], e.data["exit_waits"]) for e in s.logs if "exit_waits" in e.data]


def test_two_closes_that_meet_the_order_rate_in_the_same_second_are_not_told():
    s = _two_hose_longs()
    s.rt.clock.advance_to(ict(12, 10))  # Thursday: the shares are settled
    s.trade(ict(12, 10, 1), "18900")  # through both stops
    assert _sells(s) == 1  # the second close waits for the next second
    s.rt.clock.advance_to(ict(12, 10, 1) + 10**9)
    assert _sells(s) == 2 and _told(s) == []


def test_a_told_wait_that_meets_the_order_rate_as_it_ends_is_told_to_end_once():
    s = _two_hose_longs()
    s.trade(ict(10, 10), "18900")  # Tuesday: through both stops before the shares settle
    s.rt.clock.advance_to(ict(11, 13))  # both closes may go; the second meets the order rate
    assert _sells(s) == 1
    s.rt.clock.advance_to(ict(11, 13) + 10**9)
    assert _sells(s) == 2
    assert _told(s) == [
        ("position-1", "waiting"),
        ("position-2", "waiting"),
        ("position-1", "gone"),
        ("position-2", "gone"),
    ]


def _status(s: Session, ts: int, status: InstrumentStatus, detail: str = "") -> None:
    s.rt.clock.advance_to(ts)
    s.rt.process(
        [StatusEvent(ts_event=ts, ts_init=ts, instrument=AAA, status=status, detail=detail)]
    )


def test_a_halt_holds_the_close_without_refusals_and_is_told_as_blocked():
    s, executor = settled_hose(stop_loss=D("0.05"))
    s.rt.risk.config = replace(s.rt.risk.config, check_sessions=True, max_consecutive_rejects=5)
    s.trade(ict(12, 11, 45), "18900")  # stop reached in the lunch break
    _status(s, ict(12, 12, 59), InstrumentStatus.HALTED, "flag HALT")
    s.rt.clock.advance_to(ict(12, 14))  # an hour of the halt after the break
    assert len(s.sent) == 1 and not s.rt.risk.killed
    _status(s, ict(12, 14), InstrumentStatus.TRADING)  # trades again: the close goes at once
    assert s.sent[1].quantity == D(100)
    told = [(e.data["exit_waits"], e.data["reason"]) for e in s.logs if "exit_waits" in e.data]
    assert told == [
        ("waiting", "vn.hose takes no market orders now (break)"),
        (
            "blocked",
            "the venue reports HOSE:AAA halted since 12:59 (flag HALT); nothing can be sent until "
            "it trades again",
        ),
        ("gone", "it waited since 2026-03-12 11:45"),
    ]


def test_a_halt_after_a_close_the_venue_announced_is_told():
    s, executor = settled_hose(stop_loss=D("0.05"))
    _status(s, ict(12, 13, 10), InstrumentStatus.CLOSED)
    late = TradeTick(  # printed before the close, received after it: through the stop
        ts_event=ict(12, 13, 9), ts_init=ict(12, 13, 10) + 10**9, instrument=AAA,
        price=D(18900), size=D(100),
    )  # fmt: skip
    s.rt.process([late])
    _status(s, ict(12, 13, 15), InstrumentStatus.HALTED)
    s.rt.clock.advance_to(ict(12, 13, 20))
    assert len(s.sent) == 1
    assert [e.data["exit_waits"] for e in s.logs if "exit_waits" in e.data] == [
        "waiting",
        "blocked",
    ]


def test_a_close_refused_as_it_is_sent_is_told_to_go_when_it_does():
    s, executor = settled_hose(stop_loss=D("0.05"))
    s.trade(ict(12, 9, 5), "18900")  # in the opening auction: the close waits
    check, refusals = s.rt.risk.check, ["protection: one refusal"]
    s.rt.risk.check = lambda request: refusals.pop() if refusals else check(request)
    s.rt.clock.advance_to(ict(12, 9, 15))  # refused as it is sent; tried again a second later
    assert len(s.sent) == 1
    s.rt.clock.advance_to(ict(12, 9, 15) + 10**9)
    assert len(s.sent) == 2
    told = [(e.data["exit_waits"], e.ts_event) for e in s.logs if "exit_waits" in e.data]
    assert told == [("waiting", ict(12, 9, 5)), ("gone", ict(12, 9, 15) + 10**9)]


def test_a_restricted_shares_close_is_told_blocked_once_a_day_not_at_each_break():
    s, executor = settled_hose(stop_loss=D("0.05"))
    book = dnse._StatusBook({"AAA": "HOSE"})
    secdef = {"T": "sd", "marketId": "STO", "boardId": "G1", "symbol": "AAA",
              "basicPrice": 20.0, "ceilingPrice": 21.4, "floorPrice": 18.6,
              "securityStatus": "NO_HALT", "symbolAdminStatusCode": "RES",
              "symbolTradingSanctionStatusCode": "NRM",
              "time": {"Seconds": ict(12, 8, 30) // 10**9, "Nanos": 0}}  # fmt: skip
    s.rt.clock.advance_to(ict(12, 8, 30))
    s.rt.process(
        dnse.data_events(secdef, venues={"AAA": "HOSE"}, ts_init=ict(12, 8, 30), book=book)
    )
    _feed(s, book, ict(12, 9), "AA1")
    s.trade(ict(12, 9, 20), "18900")
    for ts, event_id in ((ict(12, 11, 30), "AW8"), (ict(12, 13), "AW9"), (ict(12, 14, 30), "BC1")):
        _feed(s, book, ts, event_id)  # lunch, afternoon auctions, closing auction
    s.rt.clock.advance_to(ict(12, 15))
    assert len(s.sent) == 1
    assert [e.data["exit_waits"] for e in s.logs if "exit_waits" in e.data] == ["blocked"]


class _UnruledBroker(BrokerPort):
    """A broker of an instrument without market rules whose exits send nothing while
    ``held_back`` says why."""

    held_back = ""

    def rules(self, symbol):
        return None

    def exit_room(self, symbol, side, quantity, kind, replacing=None, price=None):
        if self.held_back:
            return ExitRoom(D(0), quantity, self.held_back, None, "error")
        return ExitRoom(quantity, quantity)


def test_a_close_of_an_instrument_without_market_rules_tells_its_wait_in_utc():
    port = _UnruledBroker({"V1:X": quote(0, "V1:X", "99.9", "100")}, fake_rules())
    port.ts_ns = to_ns(datetime(2026, 3, 12, 2, 16, tzinfo=UTC))  # 09:16 in Hanoi
    ex = PositionExecutor(PositionConfig("V1:X", "buy", D(10)))
    ex.id = "p"
    ex.start(port)
    entry = port.sent[0]["handle"]
    ex.on_fill(port, entry, ExecFill("V1:X", Side.BUY, D(10), D(100), D(0), 1))
    answer(ex, port, entry, "filled")
    port.held_back = "kill switch active: test"
    ex.stop(port)
    assert closes(port) == [] and [wait[2] for wait in ex.exit_waits] == ["blocked"]
    port.held_back = ""
    port.ts_ns += 3600 * 10**9
    ex.wake(port)
    (close,) = closes(port)
    assert close["qty"] == D(10)
    assert ex.exit_waits[-1][2:] == ("gone", "it waited since 2026-03-12 02:16")
