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
    FillEvent,
    InstrumentStatus,
    LogEvent,
    OrderEvent,
    OrderState,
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
