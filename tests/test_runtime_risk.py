"""Pre-trade risk rules, T+n sell blocking and the kill switch, through the full runtime."""

from __future__ import annotations

from datetime import UTC, datetime, time
from decimal import Decimal

import pytest

from vietquant.backtest.orders import OrderSpec
from vietquant.core.domain import NS_PER_SECOND, Side, to_ns
from vietquant.markets.base import (
    FeeSchedule,
    MarketRules,
    Phase,
    PriceBand,
    Session,
    TickLadder,
    TradingCalendar,
)
from vietquant.runtime.events import (
    BookDelta,
    BookLevel,
    BookSnapshot,
    FillEvent,
    InstrumentStatus,
    LogEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
    QuoteTick,
    StatusEvent,
    TradeTick,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.risk import RiskConfig
from vietquant.runtime.strategy import Strategy
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
S = OrderState
A = "X:A"
WEEKDAYS = TradingCalendar("wk", UTC, ())
DAY = TradingCalendar(
    "day",
    UTC,
    [
        Session(Phase.OPENING_AUCTION, time(9, 0), time(9, 15)),
        Session(Phase.CONTINUOUS, time(9, 15), time(11, 30)),
        Session(Phase.BREAK, time(11, 30), time(13, 0)),
        Session(Phase.CONTINUOUS, time(13, 0), time(14, 30)),
        Session(Phase.CLOSING_AUCTION, time(14, 30), time(14, 45)),
    ],
)


class Probe(Strategy):
    name = "probe"

    def __init__(self):
        super().__init__("probe", (A,))
        self.orders: list[OrderEvent] = []
        self.fills: list[FillEvent] = []
        self.logs: list[LogEvent] = []

    def on_order(self, event):
        self.orders.append(event)

    def on_fill(self, event):
        self.fills.append(event)

    def last(self, cid) -> OrderEvent:
        return [o for o in self.orders if o.client_order_id == cid][-1]


def rules(**kw) -> MarketRules:
    base = dict(
        id="t.risk",
        name="t",
        currency="USD",
        calendar=WEEKDAYS,
        ticks=TickLadder.flat("0.01"),
        fees=FeeSchedule(),
        order_types=("ATO", "ATC"),
    )
    return MarketRules(**{**base, **kw})


def build(risk=None, market=None, cash="1000000", start=0):
    market = market or rules()
    venue = SimulatedVenue(lambda _i: market)
    rt = Runtime(
        rules=lambda _i: market, venue=venue, initial_cash=D(cash), risk=RiskConfig(**(risk or {}))
    )
    probe = Probe()
    rt.add_strategy(probe)
    rt.bus.subscribe(LogEvent, probe.logs.append)
    rt.start(start)
    return rt, probe


def ts(day: int, hour: int = 12, minute: int = 0) -> int:
    return to_ns(datetime(2025, 3, day, hour, minute, tzinfo=UTC))  # 3 = Monday


def quote(t, bid="9.9", ask="10", size=1000):
    return QuoteTick(
        ts_event=t,
        ts_init=t,
        instrument=A,
        bid=D(bid),
        bid_size=D(size),
        ask=D(ask),
        ask_size=D(size),
    )


def send(rt, side, qty, kind="limit", price="10", tif="gtc"):
    return rt.submit_order("probe", A, side, D(qty), kind, None if price is None else D(price), tif)


def ok(probe, cid) -> bool:
    return probe.last(cid).state is not S.REJECTED


def rejected(probe, cid, fragment) -> None:
    event = probe.last(cid)
    assert event.state is S.REJECTED, event
    assert fragment in event.reason, event.reason
    assert any(
        log.level == "warning" and log.source == "risk" and fragment in log.message
        for log in probe.logs
    ), probe.logs


def test_config_parsing_rejects_unknown_and_malformed_fields():
    assert RiskConfig.from_dict({"max_order_notional": "1000"}).max_order_notional == D(1000)
    with pytest.raises(ValueError, match="unknown keys"):
        RiskConfig.from_dict({"max_ordr_notional": 1})
    with pytest.raises(ValueError, match="max_orders_per_second"):
        RiskConfig.from_dict({"max_orders_per_second": 0})
    with pytest.raises(ValueError, match="daily_loss_limit"):
        RiskConfig.from_dict({"daily_loss_limit": -5})
    with pytest.raises(ValueError, match="check_sessions"):
        RiskConfig.from_dict({"check_sessions": "yes"})


def test_market_rules_lot_tick_and_cap_are_enforced_before_the_venue():
    rt, probe = build(market=rules(lot_size=D(100), max_order_quantity=D(1000)))
    rt.process([quote(1)])
    rejected(probe, send(rt, Side.BUY, 150), "lot size")
    rejected(probe, send(rt, Side.BUY, 100, price="10.005"), "tick grid")
    rejected(probe, send(rt, Side.BUY, 1100), "exceeds the venue maximum")
    rejected(probe, send(rt, Side.BUY, 0), "positive")
    assert ok(probe, send(rt, Side.BUY, 100, price="9"))
    assert rt.venue.open_order_count == 1  # rejected orders never reached the venue


def test_price_band_uses_reference_or_explicit_limits_from_the_latest_status():
    rt, probe = build(market=rules(band=PriceBand(D("0.07"))))
    rt.process([quote(1)])
    assert ok(probe, send(rt, Side.BUY, 1, price="50"))  # no reference yet
    rt.process(
        [
            StatusEvent(
                ts_event=2,
                ts_init=2,
                instrument=A,
                status=InstrumentStatus.TRADING,
                reference=D(10),
            )
        ]
    )
    rejected(probe, send(rt, Side.BUY, 1, price="10.8"), "outside the daily band")
    assert ok(probe, send(rt, Side.BUY, 1, price="10.7"))
    rt.process(
        [
            StatusEvent(
                ts_event=3,
                ts_init=3,
                instrument=A,
                status=InstrumentStatus.TRADING,
                reference=D(10),
                floor=D("9.5"),
                ceiling=D("10.2"),
            )
        ]
    )
    rejected(probe, send(rt, Side.BUY, 1, price="10.3"), "above the ceiling")
    rejected(probe, send(rt, Side.SELL, 1, price="9.4"), "below the floor")


def test_sessions_halts_and_auction_order_types_when_session_checks_are_on():
    rt, probe = build(risk={"check_sessions": True}, market=rules(calendar=DAY), start=ts(3, 9, 5))
    rt.process([quote(ts(3, 9, 5))])
    assert probe.last(send(rt, Side.BUY, 1, "ATO", None)).state is S.ACCEPTED
    rejected(probe, send(rt, Side.BUY, 1, "market", None), "continuous trading")
    rejected(probe, send(rt, Side.BUY, 1, "ATC", None), "ATC orders are only accepted")
    rt.process([quote(ts(3, 12, 0))])  # lunch break
    rejected(probe, send(rt, Side.BUY, 1), "break")
    rt.process([quote(ts(3, 13, 30))])
    assert ok(probe, send(rt, Side.BUY, 1))
    rejected(probe, send(rt, Side.BUY, 1, "ATO", None), "ATO orders are only accepted")
    rt.process(
        [
            StatusEvent(
                ts_event=ts(3, 13, 31),
                ts_init=ts(3, 13, 31),
                instrument=A,
                status=InstrumentStatus.HALTED,
            )
        ]
    )
    rejected(probe, send(rt, Side.BUY, 1), "halted")
    rt.process(
        [
            StatusEvent(
                ts_event=ts(3, 13, 40),
                ts_init=ts(3, 13, 40),
                instrument=A,
                status=InstrumentStatus.TRADING,
            )
        ]
    )
    assert ok(probe, send(rt, Side.BUY, 1))  # trading resumed
    rt.process([quote(ts(3, 15, 0))])
    rejected(probe, send(rt, Side.BUY, 1), "closed")
    rt.process([quote(ts(8, 12, 0))])  # Saturday 2025-03-08 12:00: weekend
    rejected(probe, send(rt, Side.BUY, 1), "closed")


def test_session_check_is_off_by_default_so_bar_backtests_can_trade_at_midnight():
    rt, probe = build(market=rules(calendar=DAY), start=ts(3, 3, 0))
    rt.process([quote(ts(3, 3, 0))])
    assert ok(probe, send(rt, Side.BUY, 1))


def test_t_plus_2_blocks_sells_of_unsettled_shares_then_allows_them():
    market = rules(settlement_days=2, sell_unsettled=False, allow_short=False)
    rt, probe = build(market=market, start=ts(3))
    rt.process([quote(ts(3))])
    bought = send(rt, Side.BUY, 100, "market", None)
    assert probe.last(bought).state is S.FILLED and rt.accounting.position(A).settled == 0
    rejected(probe, send(rt, Side.SELL, 10, "market", None), "settled quantity 0")
    rt.process([quote(ts(4))])  # Tuesday: still locked
    rejected(probe, send(rt, Side.SELL, 10, "market", None), "T+2")
    rt.process([quote(ts(5, 0, 0))])  # Wednesday 00:00 UTC: T+2 reached
    assert rt.accounting.position(A).settled == D(100)
    sold = send(rt, Side.SELL, 60, "market", None)
    assert probe.last(sold).state is S.FILLED
    rejected(probe, send(rt, Side.SELL, 41, "market", None), "exceeds settled quantity 40")
    assert probe.last(send(rt, Side.SELL, 40, "market", None)).state is S.FILLED
    rejected(probe, send(rt, Side.SELL, 1, "market", None), "settled quantity 0")  # flat now


def test_hose_shares_bought_on_t_become_sellable_at_13_00_on_t_plus_2():
    from datetime import timedelta, timezone

    from vietquant.markets import get_rulebook

    ict = timezone(timedelta(hours=7))
    book = get_rulebook("vn.hose")
    rt = Runtime(
        rules=lambda _i: book,
        venue=SimulatedVenue(lambda _i: book),
        initial_cash=D(10**9),
        currency="VND",
    )
    probe = Probe()
    rt.add_strategy(probe)
    rt.bus.subscribe(LogEvent, probe.logs.append)

    def at(day: int, hour: int, minute: int = 0) -> int:
        return to_ns(datetime(2026, 11, day, hour, minute, tzinfo=ict))

    def hose_quote(t: int) -> QuoteTick:
        return quote(t, bid="20000", ask="20050", size=10**5)

    rt.start(at(2, 9, 30))
    rt.process([hose_quote(at(2, 10))])  # Monday 2026-11-02
    assert probe.last(send(rt, Side.BUY, 100, "market", None)).state is S.FILLED
    rt.process([hose_quote(at(4, 9, 45))])  # Wednesday, T+2 morning: not yet released
    rejected(probe, send(rt, Side.SELL, 100, "market", None), "exceeds settled quantity 0")
    rt.process([hose_quote(at(4, 13, 0))])  # T+2 afternoon session
    assert probe.last(send(rt, Side.SELL, 100, "market", None)).state is S.FILLED
    assert rt.accounting.quantity(A) == 0


def test_open_sells_count_against_the_settled_quantity():
    market = rules(settlement_days=0, sell_unsettled=False, allow_short=False)
    rt, probe = build(market=market)
    rt.process([quote(1)])
    send(rt, Side.BUY, 10, "market", None)
    assert probe.last(send(rt, Side.SELL, 6, price="10.5")).state is S.ACCEPTED  # resting
    rejected(probe, send(rt, Side.SELL, 5, price="10.6"), "short selling is not allowed")


def test_notional_position_and_exposure_limits():
    rt, probe = build(
        risk={
            "max_order_notional": 1_000,
            "max_position": 150,
            "max_position_notional": 1_400,
            "max_gross_exposure": 1_500,
        }
    )
    rt.process([quote(1)])
    rejected(probe, send(rt, Side.BUY, 101), "max_order_notional")
    assert probe.last(send(rt, Side.BUY, 100, "limit", "9")).state is S.ACCEPTED  # rests
    assert probe.last(send(rt, Side.BUY, 40, "limit", "9")).state is S.ACCEPTED
    rejected(probe, send(rt, Side.BUY, 20, "limit", "9"), "max_position 150")  # 100+40+20
    rt.cancel_all()
    assert probe.last(send(rt, Side.BUY, 100, "limit", "10")).state is S.FILLED  # position 100
    rejected(probe, send(rt, Side.BUY, 51, "limit", "10"), "max_position")
    assert probe.last(send(rt, Side.SELL, 100, "market", None)).state is S.FILLED


def test_position_notional_limit_is_checked_on_its_own():
    rt, probe = build(risk={"max_position_notional": 1_000})
    rt.process([quote(1)])
    assert ok(probe, send(rt, Side.BUY, 90, "limit", "10"))
    rejected(probe, send(rt, Side.BUY, 11, "limit", "10"), "max_position_notional")


def test_gross_exposure_and_buying_power_limits():
    rt, probe = build(risk={"max_gross_exposure": 1_500, "require_buying_power": True}, cash="2000")
    rt.process([quote(1)])
    assert probe.last(send(rt, Side.BUY, 100)).state is S.FILLED  # 1000 of 2000 cash
    rejected(probe, send(rt, Side.BUY, 60, price="10"), "max_gross_exposure")
    assert probe.last(send(rt, Side.BUY, 40, price="10")).state is S.FILLED
    rt2, probe2 = build(risk={"require_buying_power": True}, cash="500")
    rt2.process([quote(1)])
    rejected(probe2, send(rt2, Side.BUY, 60), "buying power")


def test_limits_that_need_a_price_reject_instead_of_guessing():
    rt, probe = build(risk={"max_order_notional": 100})
    cid = send(rt, Side.BUY, 1, "market", None)  # no quote, no trade, no bar
    rejected(probe, cid, "no price available")


def test_order_rate_limit_counts_accepted_orders_per_second():
    rt, probe = build(risk={"max_orders_per_second": 3}, start=NS_PER_SECOND)
    rt.process([quote(NS_PER_SECOND)])
    states = [probe.last(send(rt, Side.BUY, 1, price="9")).state for _ in range(4)]
    assert states == [S.ACCEPTED] * 3 + [S.REJECTED]
    assert "rate limit" in probe.orders[-1].reason
    rt.process([quote(NS_PER_SECOND + 999_999_999)])
    assert probe.last(send(rt, Side.BUY, 1, price="9")).state is S.REJECTED
    rt.process([quote(2 * NS_PER_SECOND)])  # a second after the first three
    assert probe.last(send(rt, Side.BUY, 1, price="9")).state is S.ACCEPTED


def exit_order(rt: Runtime, quantity: str, price: str | None = None, reduce_only: bool = True):
    """A sell of A from the probe: a limit at ``price``, else a market order."""
    kind = "market" if price is None else "limit"
    spec = OrderSpec(reduce_only=reduce_only)
    limit = None if price is None else D(price)
    return rt.submit_order("probe", A, Side.SELL, D(quantity), kind, limit, "gtc", spec=spec)


def test_an_exit_worth_more_than_max_order_notional_goes_one_order_at_a_time():
    rt, probe = build(risk={"max_order_notional": 1_000})
    rt.risk.holds_exits = lambda _instrument: False  # a broker refuses what it cannot fill yet
    rt.process([quote(1, bid="79.9", ask="80")])
    assert probe.last(send(rt, Side.BUY, 12, "market", None)).state is S.FILLED
    trade = TradeTick(ts_event=2, ts_init=2, instrument=A, price=D(93), size=D(1))
    rt.process([quote(2, bid="92.9", ask="93.1"), trade])
    # all 12 at 93 is 1116; 10 x 93 = 930 fits under 1000, 11 x 93 = 1023 does not
    room = rt.risk.exit_room(A, Side.SELL, D(12), "market")
    assert (room.quantity, room.held, room.level) == (10, 12, "warning")
    assert "max_order_notional 1000" in room.reason
    assert rt.risk.exit_room(A, Side.SELL, D(12), "limit", price=D(125)).quantity == 8  # 1000
    assert probe.last(exit_order(rt, "10")).state is S.FILLED
    assert rt.risk.exit_room(A, Side.SELL, D(2), "market") == (2, 2, "", None, "warning")


def test_an_exit_is_cut_to_whole_lots_and_names_the_cap_when_no_lot_fits():
    rt, probe = build(risk={"max_order_notional": 4_500}, market=rules(lot_size=D(100)))
    rt.risk.holds_exits = lambda _instrument: False
    rt.process([quote(1, bid="9.9", ask="10")])
    for _ in range(3):
        assert probe.last(send(rt, Side.BUY, 400, "market", None)).state is S.FILLED
    # at the mid 9.95: 400 is 3980, 500 is 4975
    assert rt.risk.exit_room(A, Side.SELL, D(1200), "market").quantity == 400
    room = rt.risk.exit_room(A, Side.SELL, D(1200), "limit", price=D(50))  # a lot is 5000
    assert (room.quantity, room.level) == (0, "error")
    assert "raise max_order_notional to at least 5000" in room.reason
    venue_cap = rules(lot_size=D(100), max_order_quantity=D(300))
    rt, probe = build(market=venue_cap)
    rt.risk.holds_exits = lambda _instrument: False
    rt.process([quote(1, bid="9.9", ask="10")])
    for _ in range(2):
        assert probe.last(send(rt, Side.BUY, 300, "market", None)).state is S.FILLED
    room = rt.risk.exit_room(A, Side.SELL, D(600), "market")
    assert room.quantity == 300 and "the venue takes at most 300" in room.reason


def test_an_exit_at_the_band_edge_is_sized_at_that_price():
    rt, probe = build(
        risk={"max_order_notional": 1_700_000}, market=rules(lot_size=D(100)), cash="10000000"
    )
    rt.process([quote(1, bid="16990", ask="17000")])
    for _ in range(2):  # 100 x 16995 = 1 699 500 each
        assert probe.last(send(rt, Side.BUY, 100, "market", None)).state is S.FILLED
    rt.risk.holds_exits = lambda _instrument: False
    rt.risk.venue_market_orders = lambda _instrument: False  # the close goes at the floor
    band = StatusEvent(
        ts_event=2,
        ts_init=2,
        instrument=A,
        status=InstrumentStatus.TRADING,
        reference=D(19_000),
        floor=D(16_200),
        ceiling=D(21_800),
    )
    rt.process([band, TradeTick(ts_event=2, ts_init=2, instrument=A, price=D(18_500), size=D(1))])
    # a lot at the floor is 1 620 000 and fits; at the last price 18 500 it would be 1 850 000
    assert rt.risk.exit_room(A, Side.SELL, D(200), "market").quantity == 100


def test_an_exit_waits_out_the_order_rate_limit():
    rt, probe = build(risk={"max_orders_per_second": 1}, start=NS_PER_SECOND)
    rt.risk.holds_exits = lambda _instrument: False
    rt.process([quote(NS_PER_SECOND)])
    assert probe.last(send(rt, Side.BUY, 5, "market", None)).state is S.FILLED
    room = rt.risk.exit_room(A, Side.SELL, D(5), "market")
    assert (room.quantity, room.ready_ns) == (0, 2 * NS_PER_SECOND)
    assert "order rate limit 1/s" in room.reason
    rt.process([quote(2 * NS_PER_SECOND)])
    assert rt.risk.exit_room(A, Side.SELL, D(5), "market").quantity == 5
    assert probe.last(exit_order(rt, "5")).state is S.FILLED


def test_a_reduce_only_exit_needs_a_price_only_under_max_order_notional():
    rt, probe = seeded((A, "100", "10"), max_gross_exposure=5_000, max_position_notional=5_000)
    rt.start(ts(3))
    cid = exit_order(rt, "100")  # no trade, quote or bar yet
    assert "no price available" not in (probe.last(cid).reason or "")
    rt, probe = seeded((A, "100", "10"), max_order_notional=5_000)
    rt.start(ts(3))
    rejected(probe, exit_order(rt, "100"), "no price available for X:A")


def test_the_price_collar_lets_a_reduce_only_exit_go_at_the_band_edge_only():
    rt, probe = build(
        risk={"price_collar_bps": 500}, market=rules(lot_size=D(100)), cash="10000000"
    )
    rt.process([quote(1, bid="19990", ask="20000")])
    assert probe.last(send(rt, Side.BUY, 100, "market", None)).state is S.FILLED
    band = StatusEvent(
        ts_event=2,
        ts_init=2,
        instrument=A,
        status=InstrumentStatus.TRADING,
        reference=D(19_000),
        floor=D(16_200),
        ceiling=D(21_800),
    )
    rt.process([band, TradeTick(ts_event=2, ts_init=2, instrument=A, price=D(18_500), size=D(1))])
    # 500 bps of the last price 18 500 is 925: the floor 16 200 is 2 300 away
    collar = "more than 500 bps from the reference 18500"
    rejected(probe, exit_order(rt, "100", "16300"), collar)  # inside the band, not at its edge
    rejected(probe, exit_order(rt, "100", "16200", reduce_only=False), collar)  # not an exit
    assert ok(probe, exit_order(rt, "100", "16200"))  # where a close goes without market orders


def test_manual_kill_switch_cancels_open_orders_and_blocks_new_ones_until_rearmed():
    rt, probe = build()
    rt.process([quote(1)])
    resting = [send(rt, Side.BUY, 1, price="9") for _ in range(3)]
    rt.kill_switch("operator pressed the button")
    assert all(probe.last(c).state is S.CANCELED for c in resting)
    assert any(
        log.level == "error" and "KILL SWITCH: operator pressed the button" in log.message
        for log in probe.logs
    )
    blocked = send(rt, Side.BUY, 1, price="9")
    rejected(probe, blocked, "kill switch active: operator pressed the button")
    rt.kill_switch("again")  # idempotent: no second cancel sweep, no second log
    assert sum("KILL SWITCH" in log.message for log in probe.logs) == 1
    rt.rearm()
    assert probe.last(send(rt, Side.BUY, 1, price="9")).state is S.ACCEPTED


def test_daily_loss_limit_trips_the_kill_switch_automatically():
    rt, probe = build(risk={"daily_loss_limit": 500}, cash="10000")
    rt.process([quote(1)])
    assert probe.last(send(rt, Side.BUY, 100, "market", None)).state is S.FILLED  # 1000 at 10
    resting = send(rt, Side.SELL, 100, price="30")
    rt.process([TradeTick(ts_event=2, ts_init=2, instrument=A, price=D(6), size=D(1))])
    assert rt.risk.daily_pnl() == D(-400) and not rt.risk.killed
    rt.process([TradeTick(ts_event=3, ts_init=3, instrument=A, price=D(4), size=D(1))])
    assert rt.risk.killed and "daily loss limit 500 breached" in rt.risk.kill_reason
    assert probe.last(resting).state is S.CANCELED
    rejected(probe, send(rt, Side.SELL, 1, price="30"), "kill switch active")


def test_daily_loss_resets_on_a_new_day():
    rt, probe = build(
        risk={"daily_loss_limit": 500, "auto_kill_on_daily_loss": False}, cash="10000", start=ts(3)
    )
    rt.process([quote(ts(3))])
    send(rt, Side.BUY, 100, "market", None)
    rt.process(
        [TradeTick(ts_event=ts(3, 13), ts_init=ts(3, 13), instrument=A, price=D(4), size=D(1))]
    )
    rejected(probe, send(rt, Side.BUY, 1, price="9"), "daily loss limit 500 reached")
    rt.process([TradeTick(ts_event=ts(4), ts_init=ts(4), instrument=A, price=D(4), size=D(1))])
    assert probe.last(send(rt, Side.BUY, 1, price="3")).state is S.ACCEPTED  # fresh day baseline


def test_too_many_consecutive_rejections_arm_the_kill_switch():
    rt, probe = build(risk={"max_consecutive_rejects": 3}, market=rules(lot_size=D(10)))
    rt.process([quote(1)])
    for _ in range(3):
        send(rt, Side.BUY, 1)  # not a lot multiple
    assert rt.risk.killed and "3 consecutive risk rejections" in rt.risk.kill_reason
    rejected(probe, send(rt, Side.BUY, 10), "kill switch active")


def test_unknown_instrument_rules_are_a_rejection_not_a_crash():
    market = rules()

    def lookup(instrument):
        if instrument != A:
            raise KeyError(f"no rules for {instrument}")
        return market

    rt = Runtime(rules=lookup, venue=SimulatedVenue(lookup), initial_cash=D(1000))
    probe = Probe()
    rt.add_strategy(probe)
    rt.start(0)
    cid = rt.submit_order("probe", "X:ZZZ", Side.BUY, D(1), "market", None, "day")
    assert probe.last(cid).state is S.REJECTED and "no market rules" in probe.last(cid).reason


def test_orders_in_a_foreign_currency_are_rejected_not_booked():
    rt, probe = build(market=rules(currency="EUR"))  # the account is USD
    rt.process([quote(1)])
    rejected(probe, send(rt, Side.BUY, 1), "quoted in EUR")
    assert rt.venue.open_order_count == 0


def test_risk_resolves_a_rulebook_by_the_event_date():
    from datetime import date

    from vietquant.adapters.base import OrderRequest
    from vietquant.markets.rulebook import Rulebook, RuleVersion
    from vietquant.runtime.accounting import Accounting
    from vietquant.runtime.cache import Cache
    from vietquant.runtime.oms import OrderManager
    from vietquant.runtime.risk import RiskEngine

    old, new = rules(lot_size=D(10)), rules(lot_size=D(100))
    book = Rulebook(
        "t.risk",
        [
            RuleVersion(date(2026, 1, 1), old, summary="lot 10"),
            RuleVersion(date(2026, 11, 12), new, summary="lot 100"),
        ],
    )
    now = [to_ns(datetime(2026, 11, 11, 12, tzinfo=UTC))]
    engine = RiskEngine(
        RiskConfig(),
        rules_of=lambda _i: book,
        cache=Cache(),
        accounting=Accounting(D(1_000_000), "USD", lambda _i: old),
        oms=OrderManager("VQ"),
        now_ns=lambda: now[0],
    )

    def request(quantity: int) -> OrderRequest:
        return OrderRequest("c1", A, Side.BUY, D(quantity), "limit", D("10.00"), "day")

    assert engine.check(request(30)) is None  # lot 10 in force on Nov 11
    now[0] = to_ns(datetime(2026, 11, 12, 12, tzinfo=UTC))
    assert "not a multiple of the lot size 100" in (engine.check(request(30)) or "")
    assert engine.check(request(300)) is None
    now[0] = to_ns(datetime(2025, 6, 1, 12, tzinfo=UTC))  # before the book starts
    assert "no market rules" in (engine.check(request(300)) or "")


# -- worst case of one side: opposite working orders do not offset each other ---------------------


def test_alternating_orders_cannot_stack_one_side_past_max_position():
    rt, probe = build(risk={"max_position": 1})
    rt.process([quote(1)])
    states = []
    for i in range(10):
        side = Side.BUY if i % 2 == 0 else Side.SELL
        price = "9" if side is Side.BUY else "11"  # both rest, away from the touch
        states.append(probe.last(send(rt, side, 1, price=price)).state)
    # one resting bid and one resting ask fit (position +1 / -1 at worst); the rest is refused
    assert states[:2] == [S.ACCEPTED, S.ACCEPTED]
    assert states[2:] == [S.REJECTED] * 8
    assert "max_position 1" in probe.orders[-1].reason
    resting = rt.oms.open_orders()
    assert sum(o.remaining for o in resting if o.side is Side.BUY) == 1
    assert sum(o.remaining for o in resting if o.side is Side.SELL) == 1


def test_a_sell_counts_the_working_sells_only_and_a_reducing_order_still_passes():
    rt, probe = build(risk={"max_position": 5})
    rt.process([quote(1)])
    assert probe.last(send(rt, Side.BUY, 5, "market", None)).state is S.FILLED  # long 5
    rejected(probe, send(rt, Side.BUY, 1, price="9"), "max_position 5")  # 5 + 1
    assert ok(probe, send(rt, Side.SELL, 5, price="11"))  # reduces: 5 - 5 = 0
    assert ok(probe, send(rt, Side.SELL, 5, price="11.5"))  # worst case -5 is inside the limit
    rejected(probe, send(rt, Side.SELL, 1, price="11.6"), "max_position 5")  # 5 - 10 - 1 = -6


def test_notional_and_gross_limits_use_the_same_worst_case():
    rt, probe = build(risk={"max_position_notional": 150, "max_gross_exposure": 150})
    rt.process([quote(1)])
    assert ok(probe, send(rt, Side.BUY, 10, price="9"))  # 90 at 9 resting
    assert ok(probe, send(rt, Side.SELL, 10, price="11"))  # 110 at 11: its own side only
    rejected(probe, send(rt, Side.BUY, 8, price="9"), "max_position_notional")  # 18 * 9 = 162
    rejected(probe, send(rt, Side.SELL, 6, price="11"), "max_position_notional")  # 16 * 11 = 176


B = "X:B"


def seeded(
    *held: tuple[str, str, str], also_traded: tuple[str, ...] = (), **risk: object
) -> tuple[Runtime, Probe]:
    """A runtime with a 500 daily loss limit whose ledger starts from ``held`` positions
    (instrument, quantity, average price) and 9 000 of cash, as a broker seed gives it.  The
    probe trades A; ``also_traded`` instruments belong to a second, idle strategy."""
    market = rules()
    rt = Runtime(
        rules=lambda _i: market,
        venue=SimulatedVenue(lambda _i: market),
        initial_cash=D(10_000),
        risk=RiskConfig(daily_loss_limit=D(500), **risk),  # type: ignore[arg-type]
    )
    probe = Probe()
    rt.add_strategy(probe)
    if also_traded:
        rt.add_strategy(Strategy("other", also_traded))
    rt.bus.subscribe(LogEvent, probe.logs.append)
    positions = [
        PositionEvent(
            ts_event=0,
            ts_init=0,
            instrument=instrument,
            quantity=D(quantity),
            average_price=D(price),
            settled=D(quantity),
        )
        for instrument, quantity, price in held
    ]
    rt.accounting.seed(D(9_000), positions)
    return rt, probe


def test_a_seeded_position_without_a_market_price_holds_back_orders_that_add_risk():
    rt, probe = seeded((A, "100", "10"))  # 100 shares bought at 10, worth 17 at the window's open
    rt.risk.restore_daily({"day": "2025-03-03", "start_equity": "10700", "last_equity": "10700"})
    rt.start(ts(3))
    assert rt.accounting.equity == D(10_000)  # at the average price: 700 under the start
    rejected(
        probe,
        send(rt, Side.BUY, 1, price="9"),
        "daily loss limit 500 cannot be checked yet: no market price for X:A",
    )
    exit_order = rt.submit_order(
        "probe", A, Side.SELL, D(10), "limit", D(20), "gtc", spec=OrderSpec(reduce_only=True)
    )
    assert ok(probe, exit_order) and not rt.risk.killed
    rt.process([quote(ts(3, 13), bid="16.9", ask="17.1")])
    assert rt.risk.daily_pnl() == 0 and not rt.risk.killed
    assert ok(probe, send(rt, Side.BUY, 1, price="9"))
    rt.process([quote(ts(3, 14), bid="11.9", ask="12.1")])  # 100 x (12 - 17): a loss of 500
    assert rt.risk.killed and "daily loss limit 500 breached" in rt.risk.kill_reason


def test_an_order_book_prices_a_seeded_position_only_once_a_depth_message_is_whole():
    rt, probe = seeded((A, "100", "10"))
    rt.risk.restore_daily({"day": "2025-03-03", "start_equity": "10700", "last_equity": "10700"})
    rt.start(ts(3))
    t = ts(3, 13)
    book = BookSnapshot(
        ts_event=t,
        ts_init=t,
        instrument=A,
        bids=(BookLevel(price=D("16.9"), size=D(5)), BookLevel(price=D(5), size=D(5))),
        asks=(BookLevel(price=D("17.1"), size=D(5)),),
    )
    rt.process([book])
    assert rt.risk.daily_pnl() == 0 and ok(probe, send(rt, Side.BUY, 1, price="9"))

    def delta(minute: int, sequence: int, side: Side, price: str, size: int) -> BookDelta:
        t = ts(3, 14, minute)
        return BookDelta(
            ts_event=t,
            ts_init=t,
            instrument=A,
            side=side,
            price=D(price),
            size=D(size),
            sequence=sequence,
        )

    # One message moves the best bid a tick, 16.9 -> 16.8; a node processes its levels one by
    # one, and between them the book shows a bid of 5 (a mid of 11.05, a loss of 595).
    rt.process([delta(0, 1, Side.BUY, "16.9", 0)])
    rt.process([delta(0, 1, Side.BUY, "16.8", 5)])
    assert not rt.risk.killed
    # The next message moves the touch to 11.9 / 12.1; it counts once it is whole.
    for side, price, size in (
        (Side.BUY, "16.8", 0),
        (Side.BUY, "11.9", 5),
        (Side.SELL, "17.1", 0),
        (Side.SELL, "12.1", 5),
    ):
        rt.process([delta(1, 2, side, price, size)])
    assert not rt.risk.killed
    rt.process([delta(2, 3, Side.BUY, "5", 6)])  # a deeper level: message 2 is whole
    assert rt.risk.killed and "daily loss limit 500 breached (pnl -500" in rt.risk.kill_reason


def test_waiting_for_a_price_does_not_count_toward_consecutive_rejections():
    rt, probe = seeded((A, "100", "10"), max_consecutive_rejects=2)
    rt.start(ts(3))
    for _ in range(3):
        rejected(probe, send(rt, Side.BUY, 1, price="9"), "cannot be checked yet")
    assert not rt.risk.killed


def sides(hour: int, bid: str | None = None, ask: str | None = None) -> QuoteTick:
    """A quote of A on day 3 at ``hour`` showing only the sides given."""
    t = ts(3, hour)
    return QuoteTick(
        ts_event=t,
        ts_init=t,
        instrument=A,
        bid=None if bid is None else D(bid),
        bid_size=D(9),
        ask=None if ask is None else D(ask),
        ask_size=D(9),
    )


def test_a_one_sided_quote_near_the_last_price_prices_a_seeded_position():
    rt, probe = seeded((A, "1000", "10"))
    rt.start(ts(3))
    rt.process([sides(13, ask="10.5")])  # no bid, 5% from the average price
    assert rt.risk.daily_pnl() == 0 and ok(probe, send(rt, Side.BUY, 1, price="9"))
    rt.process([sides(14, ask="10")])  # 1000 x (10 - 10.5)
    assert rt.risk.killed and "daily loss limit 500 breached (pnl -500" in rt.risk.kill_reason


def test_a_stub_quote_does_not_mark_a_position():
    rt, probe = seeded((A, "100", "100"))
    rt.start(ts(3))
    rt.process([sides(13, bid="99.9", ask="100.1")])
    for hour, bid, ask in ((14, "1", None), (15, "2", None), (16, "30", "10"), (17, "1", "39")):
        rt.process([sides(hour, bid, ask)])  # one side, crossed, 190% wide: 80% or more away
        assert rt.accounting.mark_of(A) == 100 and not rt.risk.killed
    doubts = [log for log in probe.logs if "is not marked at its quote" in log.message]
    assert len(doubts) == 1 and "(only a bid of 1)" in doubts[0].message
    rt.process([sides(18, bid="49.9", ask="50.1")])  # a sound quote: the gap is real
    assert rt.risk.killed and "daily loss limit 500 breached (pnl -5000" in rt.risk.kill_reason


def test_a_stub_quote_leaves_a_seeded_position_without_a_price():
    rt, probe = seeded((A, "100", "100"))
    rt.start(ts(3))
    rt.process([sides(13, bid="1")])
    assert rt.risk.unpriced == {A} and not rt.risk.killed
    rejected(probe, send(rt, Side.BUY, 1, price="9"), "no market price for X:A")
    assert ok(probe, exit_order(rt, "100", "95"))


def test_a_one_sided_quote_at_the_band_edge_marks_a_locked_market():
    rt, probe = seeded((A, "100", "100"))
    rt.start(ts(3))
    t = ts(3, 13)
    band = StatusEvent(
        ts_event=t,
        ts_init=t,
        instrument=A,
        status=InstrumentStatus.TRADING,
        reference=D(100),
        floor=D(70),
        ceiling=D(130),
    )
    rt.process([sides(13, bid="99.9", ask="100.1"), band])
    rt.process([sides(14, ask="71")])  # 29% under the last price, not at the floor
    assert rt.accounting.mark_of(A) == 100 and not rt.risk.killed
    rt.process([sides(15, ask="70")])  # sellers at the floor, no buyer: 100 x (70 - 100)
    assert rt.risk.killed and "daily loss limit 500 breached (pnl -3000" in rt.risk.kill_reason


def test_the_status_reference_prices_a_suspended_seeded_position():
    rt, _ = seeded((A, "100", "10"))
    rt.risk.restore_daily({"day": "2025-03-03", "start_equity": "10700", "last_equity": "10700"})
    rt.start(ts(3))
    t = ts(3, 13)
    halted = StatusEvent(
        ts_event=t, ts_init=t, instrument=A, status=InstrumentStatus.HALTED, reference=D(17)
    )
    rt.process([halted])
    assert rt.accounting.equity == D(10_700) and not rt.risk.unpriced  # entries pass again


def test_a_loss_on_priced_positions_counts_while_another_waits_for_its_price():
    # A and B bought at 10; B, traded by another strategy, never gets a price
    rt, probe = seeded((A, "100", "10"), (B, "100", "10"), also_traded=(B,))
    rt.start(ts(3))
    rt.process([quote(ts(3, 13), bid="14.9", ask="15.1")])  # A's first price: +500, left out
    assert rt.risk.daily_pnl() == 0 and not rt.risk.killed
    rt.process([quote(ts(3, 14), bid="9.9", ask="10.1")])  # A loses 5 x 100
    assert rt.risk.killed and "daily loss limit 500 breached (pnl -500" in rt.risk.kill_reason


def test_the_last_first_price_neither_kills_nor_forgets_a_loss():
    rt, _ = seeded((A, "100", "10"), (B, "100", "10"), also_traded=(B,))
    rt.start(ts(3))
    rt.process([quote(ts(3, 13), bid="14.9", ask="15.1")])  # A: +500 left out
    rt.process([quote(ts(3, 14), bid="10.9", ask="11.1")])  # A loses 400
    assert rt.risk.daily_pnl() == -400
    t = ts(3, 15)
    b_first = QuoteTick(
        ts_event=t,
        ts_init=t,
        instrument=B,
        bid=D("4.9"),
        bid_size=D(9),
        ask=D("5.1"),
        ask_size=D(9),
    )
    rt.process([b_first])  # B's first price is 5 under its average: -500, left out too
    assert not rt.risk.unmarked and rt.risk.daily_pnl() == -400 and not rt.risk.killed
    rt.process([quote(ts(3, 16), bid="9.9", ask="10.1")])  # A loses 100 more
    assert rt.risk.killed and "daily loss limit 500 breached (pnl -500" in rt.risk.kill_reason


def test_a_fill_ends_the_wait_for_the_price_of_the_position_it_closes():
    rt, probe = seeded((A, "100", "10"))
    rt.start(ts(3))
    exit_order = rt.submit_order(
        "probe", A, Side.SELL, D(100), "limit", D(17), "gtc", spec=OrderSpec(reduce_only=True)
    )
    t = ts(3, 13)
    rt._on_venue_event(
        FillEvent(
            ts_event=t,
            ts_init=t,
            client_order_id=exit_order,
            instrument=A,
            side=Side.SELL,
            price=D(17),
            quantity=D(100),
            trade_id="T1",
        )
    )
    assert rt.accounting.quantity(A) == 0 and not rt.risk.unpriced
    assert ok(probe, send(rt, Side.BUY, 1, price="9"))


def test_a_next_day_restart_does_not_book_an_untraded_position_at_its_average_price():
    rt, probe = seeded((B, "100", "10"))  # held by hand, worth 20 at yesterday's last check
    rt.risk.restore_daily({"day": "2025-03-02", "start_equity": "10900", "last_equity": "11000"})
    rt.start(ts(3))
    assert ok(probe, send(rt, Side.BUY, 1, price="9"))  # nothing a strategy trades waits
    assert rt.risk.daily_pnl() == 0  # not 10 000 - 11 000
    t = ts(3, 13)
    b_quote = QuoteTick(
        ts_event=t,
        ts_init=t,
        instrument=B,
        bid=D("19.9"),
        bid_size=D(9),
        ask=D("20.1"),
        ask_size=D(9),
    )
    rt.process([b_quote])
    assert rt.risk.daily_pnl() == 0 and not rt.risk.killed


def test_daily_loss_limit_never_blocks_a_reduce_only_order():
    rt, probe = build(
        risk={"daily_loss_limit": 500, "auto_kill_on_daily_loss": False}, cash="10000"
    )
    rt.process([quote(1)])
    assert probe.last(send(rt, Side.BUY, 100, "market", None)).state is S.FILLED
    rt.process([TradeTick(ts_event=2, ts_init=2, instrument=A, price=D(4), size=D(1))])
    rejected(probe, send(rt, Side.BUY, 1, price="3"), "daily loss limit 500 reached")
    cid = rt.submit_order(
        "probe", A, Side.SELL, D(100), "market", None, "gtc", spec=OrderSpec(reduce_only=True)
    )
    assert probe.last(cid).state is not S.REJECTED
