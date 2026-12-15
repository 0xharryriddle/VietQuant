"""Maker fees in market rules, the runtime cross-venue maker and the session audit."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC
from decimal import Decimal

import pytest

from vietquant.core.domain import NS_PER_SECOND, Side
from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder, TradingCalendar
from vietquant.markets.crypto import perpetual_for
from vietquant.runtime.audit import audit_events
from vietquant.runtime.clock import SimClock
from vietquant.runtime.cross_venue import CrossVenueMaker
from vietquant.runtime.events import (
    EVENT_TYPES,
    BookLevel,
    BookSnapshot,
    FillEvent,
    LogEvent,
    PositionEvent,
    QuoteTick,
    TradeTick,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.recorder import MemorySink, Recorder
from vietquant.runtime.risk import RiskConfig
from vietquant.runtime.strategy import Strategy, make_strategy
from vietquant.runtime.venues.sim import SimulatedVenue

D = Decimal
SEC = NS_PER_SECOND
T = "HL:T"  # traded
R = "BN:R"  # reference


def rules() -> MarketRules:
    return MarketRules(
        id="t.xv",
        name="t",
        currency="USD",
        calendar=TradingCalendar("always", UTC, ()),
        ticks=TickLadder.flat("0.1"),
        lot_size=D("0.001"),
        fees=FeeSchedule(commission_bps=D(5), maker_bps=D(1)),
    )


def runtime(**risk) -> tuple[Runtime, MemorySink]:
    market = rules()
    rt = Runtime(
        rules=lambda _i: market,
        venue=SimulatedVenue(lambda _i: market),
        initial_cash=D(100000),
        risk=RiskConfig(**risk) if risk else None,
    )
    sink = MemorySink()
    Recorder(sink, list(EVENT_TYPES)).attach(rt.bus)
    return rt, sink


def quote(ts: float, instrument: str, bid: str, ask: str) -> QuoteTick:
    t = int(ts * SEC)
    return QuoteTick(
        ts_event=t,
        ts_init=t,
        instrument=instrument,
        bid=D(bid),
        bid_size=D(5),
        ask=D(ask),
        ask_size=D(5),
    )


def trade(ts: float, price: str, size: str = "1") -> TradeTick:
    t = int(ts * SEC)
    return TradeTick(ts_event=t, ts_init=t, instrument=T, price=D(price), size=D(size))


def maker(**kw) -> CrossVenueMaker:
    params = dict(
        instrument=T,
        reference=R,
        half_spread_bps="20",
        quote_size="0.5",
        max_position="1",
        skew_bps="0",
        warmup_s=1.0,
        requote_ticks=2,
        max_ref_age_s=2.0,
        report_s=0,
    )
    return CrossVenueMaker("xv", **{**params, **kw})


def working(rt: Runtime) -> dict[Side, tuple[str, Decimal]]:
    return {o.side: (o.client_order_id, o.price) for o in rt.oms.open_orders()}


def start(rt: Runtime, strat: CrossVenueMaker) -> None:
    rt.add_strategy(strat)
    rt.start(0)
    rt.process([quote(0, R, "99.9", "100.1"), quote(0, T, "100.9", "101.1")])  # basis log(1.01)


# -- maker fees ----------------------------------------------------------------------------------


def test_fee_schedule_charges_maker_fills_the_maker_rate():
    fees = FeeSchedule(commission_bps=D("4.5"), maker_bps=D("1.5"))
    assert fees.fee(Side.BUY, D(2), D(100), D(1)) == D("0.09")
    assert fees.fee(Side.BUY, D(2), D(100), D(1), maker=True) == D("0.03")
    flat = FeeSchedule(commission_bps=D("4.5"))  # no maker rate: every fill pays the taker rate
    assert flat.fee(Side.SELL, D(2), D(100), D(1), maker=True) == D("0.09")
    perp = perpetual_for("1", "0.001", taker_bps=5, maker_bps=2).fees
    assert (perp.commission_bps, perp.maker_bps) == (D(5), D(2))


# -- cross-venue maker ---------------------------------------------------------------------------


def test_quotes_the_reference_times_the_basis_after_warmup_and_fills_as_maker():
    rt, sink = runtime()
    strat = maker()
    start(rt, strat)
    rt.process([quote(0.5, T, "100.9", "101.1")])
    assert working(rt) == {}  # warming up
    rt.process([quote(1.2, T, "100.9", "101.1")])
    # fair = 100 * 1.01 = 101; 101 * 0.998 = 100.798 -> 100.7; 101 * 1.002 = 101.202 -> 101.3
    assert {s: p for s, (_, p) in working(rt).items()} == {
        Side.BUY: D("100.7"),
        Side.SELL: D("101.3"),
    }
    rt.process([trade(1.5, "100.6", "2")])  # through the bid: the resting buy fills as maker
    fills = [e for e in sink.events if isinstance(e, FillEvent)]
    assert [(f.side, f.price, f.quantity, f.liquidity) for f in fills] == [
        (Side.BUY, D("100.7"), D("0.5"), "maker")
    ]
    assert fills[0].fee == D("100.7") * D("0.5") * D(1) / 10_000
    assert strat.fills == 1 and rt.accounting.quantity(T) == D("0.5")


def test_replaces_a_quote_only_past_requote_ticks_and_pulls_on_a_quiet_reference():
    rt, _ = runtime()
    strat = maker()
    start(rt, strat)
    rt.process([quote(1.2, T, "100.9", "101.1")])
    first = working(rt)
    rt.process([quote(1.3, R, "99.95", "100.15")])  # fair +0.05: under 2 ticks, kept
    assert working(rt) == first and strat.replaced == 0
    rt.process([quote(1.4, R, "100.4", "100.6")])  # fair +0.5: both replaced
    moved = working(rt)
    assert set(moved) == {Side.BUY, Side.SELL}
    assert {cid for cid, _ in moved.values()}.isdisjoint(cid for cid, _ in first.values())
    assert strat.replaced == 2
    rt.process([quote(3.0, T, "100.9", "101.1")])
    rt.process([quote(3.5, T, "100.9", "101.1")])
    assert working(rt) == {} and strat.stale_pulls > 0  # reference mid unchanged for > 2 s
    rt.process([quote(3.6, R, "100.5", "100.7")])
    assert set(working(rt)) == {Side.BUY, Side.SELL}


def lagged(ts: float, instrument: str, bid: str, ask: str, lag: float) -> QuoteTick:
    """A quote that happened at ``ts`` and reached the node ``lag`` seconds later."""
    event = quote(ts, instrument, bid, ask)
    return replace(event, ts_init=event.ts_event + int(lag * SEC))


class BacklogClock(SimClock):
    """A node whose queue is behind: it reads the clock ``backlog_ns`` after the event it is
    handling was created, as a live node does after a stall."""

    backlog_ns = 0

    @property
    def now_ns(self) -> int:
        return self._now + self.backlog_ns


def runtime_on_arrival(clock: SimClock | None = None) -> tuple[Runtime, MemorySink]:
    """The strategy's rule alone: cancels reach an arrival-clock venue at once, where an
    exchange-clock venue would hold them until its (lagging) feed catches up."""
    market = rules()
    rt = Runtime(
        rules=lambda _i: market,
        venue=SimulatedVenue(lambda _i: market, match_clock="arrival"),
        initial_cash=D(100000),
        clock=clock,
    )
    sink = MemorySink()
    Recorder(sink, list(EVENT_TYPES)).attach(rt.bus)
    return rt, sink


def _quoting(rt: Runtime) -> bool:
    return set(working(rt)) == {Side.BUY, Side.SELL}


def arrive(now: float, instrument: str, bid: str, ask: str, age: float = 0.0) -> QuoteTick:
    """A quote that reaches the node at ``now`` having happened ``age`` seconds before."""
    return QuoteTick(
        ts_event=round(now * SEC) - round(age * SEC),
        ts_init=round(now * SEC),
        instrument=instrument,
        bid=D(bid),
        bid_size=D(5),
        ask=D(ask),
        ask_size=D(5),
    )


class Feed:
    """Fresh quotes of both instruments every 100 ms (the maker's timer period), so that only
    what a test withholds or ages goes stale.  ``run(until, ...)`` withholds one instrument
    (``silent``) or ages the events of one (``ref_age``, ``traded_age``, seconds)."""

    def __init__(self, rt: Runtime) -> None:
        self.rt, self.now = rt, 0.0

    def run(
        self, until: float, *, silent: str = "", ref_age: float = 0.0, traded_age: float = 0.0
    ) -> None:
        while self.now + 0.1 <= until + 1e-9:
            self.now = round(self.now + 0.1, 6)
            events = []
            if silent != R:
                events.append(arrive(self.now, R, "99.9", "100.1", ref_age))
            if silent != T:
                events.append(arrive(self.now, T, "100.9", "101.1", traded_age))
            self.rt.process(events)


def test_max_feed_lag_s_pulls_both_quotes_while_the_traded_feed_is_late():
    rt, _ = runtime_on_arrival()
    strat = maker(max_feed_lag_s=0.5, max_ref_age_s=0)
    start(rt, strat)
    feed = Feed(rt)
    feed.run(1.5)
    assert _quoting(rt) and strat.lag_pulls == 0
    feed.run(1.8, traded_age=0.3)  # late, but inside the limit
    assert _quoting(rt) and strat.lag_pulls == 0
    feed.run(2.0, traded_age=0.6)
    assert working(rt) == {} and strat.lag_pulls >= 1
    assert strat.stale_pulls == 0  # a late feed is not a stale reference
    feed.run(2.2)  # the feed caught up
    assert _quoting(rt)


def test_max_feed_lag_s_also_watches_the_reference_quote():
    rt, _ = runtime_on_arrival()
    strat = maker(max_feed_lag_s=0.5, max_ref_age_s=0)
    start(rt, strat)
    feed = Feed(rt)
    feed.run(1.5)
    assert _quoting(rt) and strat.lag_pulls == 0
    feed.run(1.8, ref_age=0.3)
    assert _quoting(rt) and strat.lag_pulls == 0
    feed.run(2.0, ref_age=0.8)  # the traded feed is fine, the reference is not
    assert working(rt) == {} and strat.lag_pulls >= 1
    feed.run(2.2)
    assert _quoting(rt)
    pulls = strat.lag_pulls
    feed.run(2.5)
    assert _quoting(rt) and strat.lag_pulls == pulls


@pytest.mark.parametrize("silent", [R, T])
def test_a_feed_that_goes_silent_pulls_both_quotes_though_no_late_event_arrives(silent):
    rt, _ = runtime_on_arrival()
    strat = maker(max_feed_lag_s=0.5, max_ref_age_s=0)
    start(rt, strat)
    feed = Feed(rt)
    feed.run(1.5)
    assert _quoting(rt)
    feed.run(1.8, silent=silent)  # its last event is 0.3 s old: still fine
    assert _quoting(rt) and strat.lag_pulls == 0
    feed.run(2.4, silent=silent)  # every event that did arrive is fresh; the silent feed ages
    assert working(rt) == {} and strat.lag_pulls >= 1 and strat.stale_pulls == 0
    feed.run(2.6)  # both speak again
    assert _quoting(rt)


def test_a_silent_feed_is_noticed_by_the_timer_alone():
    rt, _ = runtime_on_arrival()
    strat = maker(max_feed_lag_s=0.5, max_ref_age_s=0)
    start(rt, strat)
    Feed(rt).run(1.5)
    assert _quoting(rt)
    rt.clock.advance_to(round(2.5 * SEC))  # nothing at all arrives: only the requote timer wakes it
    assert working(rt) == {} and strat.lag_pulls >= 1


def test_an_event_that_waited_in_the_node_queue_counts_as_stale():
    clock = BacklogClock()
    rt, _ = runtime_on_arrival(clock)
    strat = maker(max_feed_lag_s=0.5, max_ref_age_s=0)
    start(rt, strat)
    feed = Feed(rt)
    feed.run(1.5)
    assert _quoting(rt) and strat.lag_pulls == 0
    clock.backlog_ns = round(0.8 * SEC)  # created just now (ts_init == ts_event), handled 0.8 s on
    feed.run(1.7)
    assert working(rt) == {} and strat.lag_pulls >= 1
    clock.backlog_ns = 0
    feed.run(1.9)
    assert _quoting(rt)


def test_max_feed_lag_s_uses_the_traded_book_events_too():
    rt, _ = runtime_on_arrival()
    strat = maker(max_feed_lag_s=0.5, max_ref_age_s=0)
    start(rt, strat)
    feed = Feed(rt)
    feed.run(1.5)
    assert _quoting(rt)
    now = round(1.6 * SEC)
    snapshot = BookSnapshot(
        ts_event=now - SEC,
        ts_init=now,
        instrument=T,
        bids=(BookLevel(price=D("100.9"), size=D(5)),),
        asks=(BookLevel(price=D("101.1"), size=D(5)),),
    )
    rt.process([arrive(1.6, R, "99.9", "100.1"), snapshot])
    assert working(rt) == {} and strat.lag_pulls >= 1


def test_max_feed_lag_s_defaults_to_two_seconds():
    rt, _ = runtime_on_arrival()
    strat = maker(max_ref_age_s=0)  # no max_feed_lag_s
    assert strat.params()["max_feed_lag_s"] == 2.0
    start(rt, strat)
    feed = Feed(rt)
    feed.run(1.5)
    feed.run(3.0, silent=R)  # the reference has been silent 1.5 s
    assert _quoting(rt) and strat.lag_pulls == 0
    feed.run(3.8, silent=R)  # 2.3 s
    assert working(rt) == {} and strat.lag_pulls >= 1
    feed.run(4.0)
    assert _quoting(rt)


def test_max_feed_lag_s_zero_turns_the_guard_off():
    rt, _ = runtime_on_arrival()
    strat = maker(max_feed_lag_s=0, max_ref_age_s=0)
    start(rt, strat)
    feed = Feed(rt)
    feed.run(1.5)
    feed.run(9.0, silent=R, traded_age=5.0)
    assert _quoting(rt) and strat.lag_pulls == 0
    assert strat.params()["max_feed_lag_s"] == 0.0


def test_max_feed_lag_s_is_tunable_validated_and_in_the_status_line():
    rt, _ = runtime_on_arrival()
    logs: list[LogEvent] = []
    rt.bus.subscribe(LogEvent, logs.append)
    strat = maker(max_ref_age_s=0)
    start(rt, strat)
    rt.process([lagged(1.2, T, "100.9", "101.1", 0.3)])
    assert _quoting(rt)
    assert "max_feed_lag_s" in strat.TUNABLE
    assert strat.set_param("max_feed_lag_s", "0.2") == 0.2
    assert strat.params()["max_feed_lag_s"] == pytest.approx(0.2)
    rt.process([lagged(1.3, T, "100.9", "101.1", 0.3)])
    assert working(rt) == {} and strat.lag_pulls >= 1
    assert strat.set_param("max_feed_lag_s", 0) == 0.0  # back off
    rt.process([lagged(1.5, T, "100.9", "101.1", 0.3)])
    assert _quoting(rt)
    for bad in ("nan", "-1"):
        with pytest.raises(ValueError, match=">= 0"):
            strat.set_param("max_feed_lag_s", bad)
    with pytest.raises(ValueError, match="max_feed_lag_s"):
        maker(max_feed_lag_s=-1.0)
    strat.on_stop()
    status = [e for e in logs if e.message == "cross_venue_maker status"]
    assert strat.lag_pulls >= 1
    assert status[-1].data["lag_pulls"] == str(strat.lag_pulls)
    assert status[-1].data["stale_pulls"] == "0"


def test_stops_quoting_the_side_that_would_pass_max_position():
    rt, _ = runtime()
    rt.accounting.seed(
        D(100000),
        [PositionEvent(ts_event=0, ts_init=0, instrument=T, quantity=D("0.8"),
                       average_price=D(101), settled=D("0.8"))],
    )  # fmt: skip
    start(rt, maker())
    rt.process([quote(1.2, T, "100.9", "101.1")])
    assert set(working(rt)) == {Side.SELL}  # 0.8 + 0.5 > 1


def test_a_rejected_quote_waits_retry_s_before_trying_again():
    rt, _ = runtime(max_order_notional=D(10))  # every quote (~50 USD) is refused
    strat = maker(retry_s=1.0)
    start(rt, strat)
    rt.process([quote(1.0 + i / 10, T, "100.9", "101.1") for i in range(10)])  # 1.0 .. 1.9 s
    assert strat.rejected == 2  # one per side, then held
    rt.process([quote(2.1, T, "100.9", "101.1")])
    assert strat.rejected == 4


def test_registered_and_validated():
    strat = make_strategy("cross_venue_maker", {"instrument": T, "reference": R})
    assert isinstance(strat, CrossVenueMaker) and strat.instruments == (T, R)
    for kwargs, message in (
        ({"reference": T}, "another instrument"),
        ({"quote_size": "2"}, "at least quote_size"),
        ({"requote_ticks": 0}, "positive integer"),
        ({"basis_halflife_s": 0}, "positive"),
        ({"retry_s": -1}, ">= 0"),
    ):
        with pytest.raises(ValueError, match=message):
            maker(**kwargs)


# -- audit ---------------------------------------------------------------------------------------


def _session():
    rt, sink = runtime()
    start(rt, maker())
    rt.process([quote(1.2, T, "100.9", "101.1")])
    rt.process([trade(1.5, "100.6", "2")])
    rt.process([quote(1.6, R, "100.4", "100.6")])
    rt.stop()
    return sink.events


def _audit(events):
    return audit_events(
        events,
        rules={T: rules()},
        initial_cash=D(100000),
        max_position={T: D(1)},
        max_orders_per_second=10,
        expect_maker=True,
        references={T: R},
        max_ref_age_s=2.0,
    )


def test_audit_passes_a_clean_session_and_reports_its_numbers():
    report = _audit(_session())
    assert report.ok, report.format_text()
    checks = {c.name: c for c in report.checks}
    assert checks["fill_market"].checked == 1 and checks["order_lifecycle"].checked > 4
    assert report.stats["fills"] == 1 and report.stats["fees"] == "0.005035"


@pytest.mark.parametrize(
    ("change", "check"),
    [
        (lambda f: replace(f, fee=D(0)), "fill_fee"),
        (lambda f: replace(f, price=D("100.5")), "fill_market"),  # no trade at or below 100.5
        (lambda f: replace(f, price=D("100.8")), "fill_price"),  # above the 100.7 limit
        (lambda f: replace(f, liquidity="taker", fee=f.fee * 5), "fill_liquidity"),
        (lambda f: replace(f, quantity=D("0.6")), "fill_quantity"),
        (lambda f: replace(f, client_order_id="VQ-unknown"), "fill_has_order"),
    ],
)
def test_audit_catches_a_tampered_fill(change, check):
    events = [change(e) if isinstance(e, FillEvent) else e for e in _session()]
    report = _audit(events)
    failed = {c.name for c in report.checks if not c.ok}
    assert check in failed


def test_audit_catches_a_position_that_disagrees_with_the_fills_and_a_cash_gap():
    events = [
        replace(e, quantity=D("0.4")) if isinstance(e, PositionEvent) else e for e in _session()
    ]
    report = _audit(events)
    assert {c.name for c in report.checks if not c.ok} >= {"position"}
    report = audit_events(_session(), rules={T: rules()}, initial_cash=D(99000))
    assert {c.name for c in report.checks if not c.ok} == {"cash"}


class Recorder_(Strategy):
    name = "plain"


class _LateClock(SimClock):
    """Fires due alarms only after time has moved to the new instant, as a wall clock does."""

    def advance_to(self, ts_ns: int) -> None:
        self._now = max(self._now, ts_ns)
        super().advance_to(ts_ns)


def test_a_report_delivered_late_is_stamped_when_the_runtime_hears_it():
    market = rules()
    rt = Runtime(
        rules=lambda _i: market,
        venue=SimulatedVenue(lambda _i: market, response_latency_ns=SEC // 10),
        clock=_LateClock(),
        initial_cash=D(100000),
    )
    sink = MemorySink()
    Recorder(sink, ["order"]).attach(rt.bus)
    strat = rt.add_strategy(Recorder_("r", (T,)))
    rt.start(0)
    rt.process([quote(1.0, T, "100.9", "101.1")])
    strat.submit(T, "buy", "1", "limit", "100.0", "gtc")
    rt.process([quote(1.5, T, "100.9", "101.1")])  # the venue answered at 1.0 s, heard at 1.1 s
    rt.process([quote(1.6, T, "100.9", "101.1")])
    stamps = [(e.state.value, e.ts_event, e.ts_init) for e in sink.events]
    assert [s for s, _, _ in stamps] == ["submitted", "accepted"]
    assert [t for _, _, t in stamps] == sorted(t for _, _, t in stamps)
    accepted = stamps[1]
    assert accepted[1] == SEC and accepted[2] == int(1.5 * SEC)  # not the scheduled 1.1 s


def test_audit_order_rate_counts_only_orders_that_passed_the_risk_engine():
    rt, sink = runtime(max_orders_per_second=2)
    strat = rt.add_strategy(Recorder_("r", (T,)))
    rt.start(0)
    rt.process([quote(1.0, T, "100.9", "101.1")])
    for price in ("100.0", "100.1", "100.2", "100.3"):  # the last two hit the rate limit
        strat.submit(T, "buy", "1", "limit", price, "gtc")
    rt.process([quote(1.1, T, "100.9", "101.1")])
    report = audit_events(sink.events, max_orders_per_second=2)
    rate = next(c for c in report.checks if c.name == "order_rate")
    assert report.stats["orders_rejected"] == 2
    assert (rate.checked, rate.violations, report.stats["max_orders_in_1s"]) == (2, 0, 2)


def test_set_param_applies_the_constructor_checks_and_takes_effect_on_the_next_quote():
    rt, _ = runtime()
    strat = maker()
    start(rt, strat)
    rt.process([quote(1.2, T, "100.9", "101.1")])
    before = working(rt)
    assert strat.set_param("half_spread_bps", "40") == D(40)
    assert strat.set_param("requote_ticks", 1) == 1
    rt.process([quote(1.3, T, "100.9", "101.1")])
    after = working(rt)
    assert after[Side.BUY][1] < before[Side.BUY][1] and after[Side.SELL][1] > before[Side.SELL][1]
    assert strat.params()["half_spread_bps"] == D(40)
    for name, value, message in (
        ("instrument", "X", "not tunable"),
        ("half_spread_bps", "0", "positive"),
        ("quote_size", "2", "at least quote_size"),
        ("requote_ticks", "1.5", "positive integer"),
        ("max_ref_age_s", "nan", ">= 0"),
        ("basis_halflife_s", 0, "positive"),
    ):
        with pytest.raises(ValueError, match=message):
            strat.set_param(name, value)
    assert strat.params()["quote_size"] == D("0.5")


def test_options_from_config_reads_what_a_maker_config_promises():
    from vietquant.runtime.audit import options_from_config

    config = {
        "account": {"initial_cash": "20000"},
        "risk": {"max_position_by_instrument": {T: "0.3"}, "max_orders_per_second": 30},
        "strategies": [
            {"name": "cross_venue_maker", "params": {"instrument": T, "reference": R}},
            {
                "name": "cross_venue_maker",
                "params": {"instrument": "HL:U", "reference": "BN:U", "max_ref_age_s": 8},
            },
        ],
    }
    options = options_from_config(config)
    assert options == {
        "initial_cash": D(20000),
        "expect_maker": True,
        "max_position": {T: D("0.3")},
        "max_orders_per_second": 30,
        "references": {T: R, "HL:U": "BN:U"},
        "max_ref_age_s": 8.0,
    }
    config["strategies"].append({"name": "plain"})
    config["risk"] = {"max_position": "2"}
    options = options_from_config(config)
    assert options["expect_maker"] is False
    assert options["max_position"] == {T: D(2), "HL:U": D(2)}
