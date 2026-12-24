"""DAY time in force on bars: one bar on daily bars, one venue trading day on intraday bars, in
the bar engine and the runtime's bar path alike."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, time, timedelta, timezone, tzinfo
from decimal import Decimal

import pytest

from vietquant import markets
from vietquant.backtest.algos import AlgoStrategy, ScheduleAlgo
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BarExecutionModel
from vietquant.backtest.result import BacktestResult, OrderRecord
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, OrderStatus, to_ns
from vietquant.data.bars import MarketData
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.replay import bar_events
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.strategy import BarStrategyAdapter
from vietquant.runtime.venues.sim import RulesCost, SimulatedVenue

D = Decimal
ICT = timezone(timedelta(hours=7))
HOSE = markets.get_market("vn.hose")  # sessions: ATO 9:00, continuous to 14:30, ATC to 14:45
MON, TUE = date(2026, 11, 9), date(2026, 11, 10)
FRI, NEXT_MON = date(2026, 11, 13), date(2026, 11, 16)
CASH = D(10**10)
INST = {
    s: Instrument(s, currency="VND", tick_size=D(10), lot_size=D(100))
    for s in ("AAA", "BBB", "X", "Y")
}

Step = Callable[[Context], object]


def at(day: date, hour: int, minute: int, tz: tzinfo = ICT) -> int:
    return to_ns(datetime.combine(day, time(hour, minute), tzinfo=tz))


def bar(symbol: str, ts: int, low: int = 24_900, volume: int = 10_000) -> Bar:
    """Opens and closes at 25,000; a buy limited at 24,800 fills only when ``low`` reaches it."""
    return Bar(symbol, ts, D(25_000), D(25_100), D(low), D(25_000), D(volume))


def day_limit(symbol: str, quantity: int = 100, tif: str = "day") -> Step:
    return lambda c: c.order(symbol, D(quantity), limit=D(24_800), tif=tif)


class Plan(Strategy):
    """Runs ``steps[ts]`` at the bar timestamp ``ts``."""

    name = "day-plan"

    def __init__(self, steps: dict[int, Step]) -> None:
        super().__init__()
        self.steps = steps

    def on_bar(self, ctx: Context) -> None:
        step = self.steps.get(ctx.ts_ns)
        if step is not None:
            step(ctx)


Scenario = tuple[list[Bar], dict[int, Step]]


def sparse() -> Scenario:
    """AAA prints every 5 minutes, BBB only at 09:20 and at 09:45, where its low reaches 24,800.
    A DAY and an IOC limit buy of BBB are sent at 09:20."""
    aaa = [bar("AAA", at(MON, 9, m)) for m in range(20, 55, 5)]
    bbb = [bar("BBB", at(MON, 9, 20)), bar("BBB", at(MON, 9, 45), low=24_700)]
    both = (day_limit("BBB"), day_limit("BBB", tif="ioc"))
    return aaa + bbb, {at(MON, 9, 20): lambda c: [step(c) for step in both]}


def closed_day() -> Scenario:
    """BBB prints once on Monday; Tuesday's first BBB bar reaches the limit.  A DAY and a GTC
    limit buy of BBB are sent on Monday at 09:20."""
    rows = [bar("AAA", at(MON, 9, m)) for m in (20, 25, 30)]
    rows += [bar("BBB", at(MON, 9, 20)), bar("AAA", at(TUE, 9, 20))]
    rows.append(bar("BBB", at(TUE, 9, 20), low=24_700))
    both = (day_limit("BBB"), day_limit("BBB", tif="gtc"))
    return rows, {at(MON, 9, 20): lambda c: [step(c) for step in both]}


def around_the_close() -> Scenario:
    """Friday: an ATC DAY order at 10:00, DAY limits at 14:30 (before the closing auction) and at
    14:45 (on the close), then a vendor bar at 15:00 outside the sessions; the Monday after the
    weekend opens with a low that reaches the limit."""
    friday = [(10, 0), (10, 5), (14, 25), (14, 30), (14, 35), (14, 40), (14, 45), (15, 0)]
    rows = [bar("AAA", at(FRI, h, m)) for h, m in friday]
    rows += [bar("AAA", at(NEXT_MON, 9, 20), low=24_700), bar("AAA", at(NEXT_MON, 9, 25))]
    steps = {
        at(FRI, 10, 0): lambda c: c.order("AAA", D(100), type="ATC", tif="day"),
        at(FRI, 14, 30): day_limit("AAA"),
        at(FRI, 14, 45): day_limit("AAA"),
    }
    return rows, steps


def partial_day() -> Scenario:
    """A DAY limit buy of 500 on 1,000-share bars that all reach the limit (run it with a 10%
    participation cap): 100 shares a bar."""
    rows = [bar("AAA", at(MON, 9, m), low=24_700, volume=1_000) for m in (20, 25, 30, 35)]
    rows.append(bar("AAA", at(TUE, 9, 20), low=24_700, volume=1_000))
    return rows, {at(MON, 9, 20): day_limit("AAA", 500)}


def midnight() -> Scenario:
    """No sessions (no market rules): X prints at 22:00, 23:00 and 23:30 UTC on Monday and at
    00:30 on Tuesday, where its low reaches the limit; Y prints at 23:45 and 00:15.  DAY limits
    of X are sent at 22:00 and at 23:30 (X's last bar of Monday)."""
    rows = [bar("X", at(MON, h, m, UTC)) for h, m in ((22, 0), (23, 0), (23, 30))]
    rows.append(bar("X", at(TUE, 0, 30, UTC), low=24_700))
    rows += [bar("Y", at(MON, 23, 45, UTC)), bar("Y", at(TUE, 0, 15, UTC))]
    steps = {at(MON, 22, 0, UTC): day_limit("X"), at(MON, 23, 30, UTC): day_limit("X")}
    return rows, steps


def engine(scenario: Scenario, *, ruled: bool = True, **config: object) -> BacktestResult:
    rows, steps = scenario
    symbols = sorted({b.symbol for b in rows})
    cfg = BacktestConfig(
        initial_cash=CASH,
        base_currency="VND",
        markets={s: HOSE for s in symbols} if ruled else {},
        **config,  # type: ignore[arg-type]
    )
    return run_backtest(MarketData.from_bars(rows), {s: INST[s] for s in symbols}, Plan(steps), cfg)


def runtime(
    scenario: Scenario, *, ruled: bool = True, max_participation: Decimal | None = None
) -> Runtime:
    rows, steps = scenario
    symbols = sorted({b.symbol for b in rows})
    rules = {
        f"SIM:{s}": HOSE if ruled else rules_from_instrument("SIM", INST[s], currency="VND")
        for s in symbols
    }
    model = None
    if max_participation is not None:
        model = BarExecutionModel(
            cost=RulesCost(rules.__getitem__), max_participation=max_participation
        )
    venue = SimulatedVenue(rules.__getitem__, bar_model=model, max_leverage=D(1))
    rt = Runtime(rules=rules, venue=venue, initial_cash=CASH, currency="VND")
    specs = {s: INST[s] for s in symbols}
    rt.add_strategy(BarStrategyAdapter(Plan(steps), instruments=list(rules), specs=specs))
    rt.run(bar_events(rows, interval="5m"))
    return rt


def outcome(record: OrderRecord) -> tuple[OrderStatus, Decimal, str, int]:
    """Final status, filled quantity, reason and the time of the last transition."""
    return record.status, record.filled_quantity, record.reason, record.history[-1].ts_ns


def fills(result: BacktestResult) -> list[tuple[str, Decimal, Decimal, int]]:
    return [(f.symbol, f.quantity, f.price, f.ts_ns) for f in result.fills]


EXPIRED = "day order expired"


def test_warn_only_when_a_held_mark_is_missing_for_a_trading_day():
    rows = [bar("AAA", at(FRI, 9, m)) for m in (20, 25)]
    steps = {at(FRI, 9, 20): lambda c: c.order("AAA", D(100))}
    rows.append(bar("BBB", at(FRI, 10, 0)))
    assert not any("final position uses" in w for w in engine((rows, steps)).warnings)
    rows.append(bar("BBB", at(NEXT_MON, 10, 0)))
    result = engine((rows, steps))
    assert any(
        "AAA: final position uses a mark from 2026-11-13, before 2026-11-16" in w
        for w in result.warnings
    )


# --------------------------------------------------------------------------- intraday bars


@pytest.mark.parametrize("ruled", [True, False], ids=["hose", "no-rules"])
def test_day_order_on_a_sparse_symbol_waits_for_its_own_next_bar(ruled):
    """Bars of AAA at 09:25-09:40 neither fill nor end BBB's DAY order; BBB's 09:45 bar fills
    it.  The IOC control still lapses at the first eligible timestamp."""
    result = engine(sparse(), ruled=ruled)
    day, ioc = result.orders
    assert fills(result) == [("BBB", D(100), D(24_800), at(MON, 9, 45))]
    assert outcome(day) == (OrderStatus.FILLED, D(100), "", at(MON, 9, 45))
    assert outcome(ioc) == (
        OrderStatus.CANCELLED,
        D(0),
        "ioc remainder cancelled",
        at(MON, 9, 25),
    )


def test_day_order_ends_with_the_session_and_is_not_carried_into_the_next_day():
    """BBB never prints again on Monday: its DAY order ends at Monday's 14:45 close (stamped
    there, applied at the next bar) and Tuesday's reachable bar fills only the GTC control."""
    result = engine(closed_day())
    day, gtc = result.orders
    assert outcome(day) == (OrderStatus.EXPIRED, D(0), EXPIRED, at(MON, 14, 45))
    assert outcome(gtc)[:2] == (OrderStatus.FILLED, D(100))
    assert fills(result) == [("BBB", D(100), D(24_800), at(TUE, 9, 20))]


def test_day_orders_around_the_close():
    """An ATC DAY order sent at 10:00 reaches the closing bar.  A DAY limit sent at 14:30 does not
    trade in the closing auction (limit orders match in continuous phases only) and ends with the
    14:45 bar.  One sent on the close is for the next trading day: the 15:00 vendor bar and the
    weekend do not end it, and Monday's first bar fills it."""
    result = engine(around_the_close())
    atc, before_close, on_close = result.orders
    assert outcome(atc) == (OrderStatus.FILLED, D(100), "", at(FRI, 14, 45))
    assert outcome(before_close) == (OrderStatus.EXPIRED, D(0), EXPIRED, at(FRI, 14, 45))
    assert outcome(on_close) == (OrderStatus.FILLED, D(100), "", at(NEXT_MON, 9, 20))
    assert fills(result) == [
        ("AAA", D(100), D(25_000), at(FRI, 14, 45)),
        ("AAA", D(100), D(24_800), at(NEXT_MON, 9, 20)),
    ]


def test_partly_filled_day_order_works_its_remainder_until_the_close():
    result = engine(partial_day(), max_participation=D("0.1"))
    (order,) = result.orders
    assert [(f.quantity, f.ts_ns) for f in result.fills] == [
        (D(100), at(MON, 9, m)) for m in (25, 30, 35)
    ]
    assert outcome(order) == (OrderStatus.EXPIRED, D(300), EXPIRED, at(MON, 14, 45))


def test_without_sessions_the_day_is_the_date_of_the_first_tradable_bar():
    """No market rules: the order sent at 22:00 meets X's 23:00 bar, so its day is Monday (UTC)
    and it ends at midnight, before X's reachable 00:30 bar; Y's 00:15 bar applies the expiry.
    The order sent with X's last Monday bar first meets X on Tuesday and fills there."""
    result = engine(midnight(), ruled=False)
    first, second = result.orders
    assert outcome(first) == (OrderStatus.EXPIRED, D(0), EXPIRED, at(TUE, 0, 0, UTC))
    assert outcome(second) == (OrderStatus.FILLED, D(100), "", at(TUE, 0, 30, UTC))
    assert fills(result) == [("X", D(100), D(24_800), at(TUE, 0, 30, UTC))]


# --------------------------------------------------------------------------- daily bars


def test_daily_bars_keep_the_one_bar_day_order():
    """Daily HOSE bars stamped 00:00 UTC; BBB has no bar on Wednesday and Thursday.  A DAY limit
    of AAA lapses after Tuesday's bar although Wednesday's would fill it; a DAY market buy of BBB
    sent on Tuesday lapses with Wednesday's timestamp; the GTC control fills on Friday."""
    days = [date(2026, 11, d) for d in (9, 10, 11, 12, 13)]
    lows = (24_900, 24_900, 24_700, 24_900, 24_900)
    rows = [bar("AAA", at(d, 0, 0, UTC), low=low) for d, low in zip(days, lows, strict=True)]
    rows += [bar("BBB", at(d, 0, 0, UTC)) for d in (days[0], days[1], days[4])]
    steps: dict[int, Step] = {
        at(days[0], 0, 0, UTC): day_limit("AAA"),
        at(days[1], 0, 0, UTC): lambda c: (
            c.order("BBB", D(100), tif="day"),
            c.order("BBB", D(100), tif="gtc"),
        ),
    }
    result = engine((rows, steps))
    aaa, bbb_day, bbb_gtc = result.orders
    assert outcome(aaa) == (OrderStatus.EXPIRED, D(0), EXPIRED, at(days[1], 0, 0, UTC))
    assert outcome(bbb_day) == (OrderStatus.EXPIRED, D(0), EXPIRED, at(days[2], 0, 0, UTC))
    assert fills(result) == [("BBB", D(100), D(25_000), at(days[4], 0, 0, UTC))]
    assert outcome(bbb_gtc)[0] is OrderStatus.FILLED


# --------------------------------------------------------------------------- runtime parity


@pytest.mark.parametrize(
    ("build", "ruled", "cap"),
    [
        (sparse, True, None),
        (sparse, False, None),
        (closed_day, True, None),
        (around_the_close, True, None),
        (partial_day, True, D("0.1")),
        (midnight, False, None),
    ],
    ids=["sparse-hose", "sparse-no-rules", "closed-day", "around-close", "partial", "midnight"],
)
def test_runtime_bar_path_matches_the_engine(build, ruled, cap):
    config = {} if cap is None else {"max_participation": cap}
    expected = engine(build(), ruled=ruled, **config)
    rt = runtime(build(), ruled=ruled, max_participation=cap)
    assert expected.fills, "the scenario must trade"
    got = [
        (f.instrument.split(":")[1], f.side, f.quantity, f.price, f.ts_init, f.fee)
        for f in rt.cache.fills()
    ]
    assert got == [(f.symbol, f.side, f.quantity, f.price, f.ts_ns, f.fee) for f in expected.fills]
    states = {"canceled": "cancelled"}
    assert [
        (states.get(o.state.value, o.state.value), o.filled, o.reason) for o in rt.cache.orders()
    ] == [(r.status.value, r.filled_quantity, r.reason) for r in expected.orders]


# --------------------------------------------------------------------------- algorithms


class _Buy(Strategy):
    name = "buy-once"

    def __init__(self, ts: int) -> None:
        super().__init__()
        self.ts = ts

    def on_bar(self, ctx: Context) -> None:
        if ctx.ts_ns == self.ts:
            ctx.order("X", D(400), limit=D(24_800))


def test_intraday_algo_children_keep_working_without_being_sent_again():
    """A four-slice limit schedule on 5-minute bars without market rules.  Each Monday child keeps
    working, so later slices only add what is not already working: four children of 100, never
    more than the parent.  They end at midnight; on Tuesday the wrapper sends the 400 left in one
    child, which fills when the price comes."""
    monday = [bar("X", at(MON, 2, m, UTC)) for m in range(0, 30, 5)]
    tuesday = [bar("X", at(TUE, 2, m, UTC)) for m in (0, 5)]
    tuesday.append(bar("X", at(TUE, 2, 10, UTC), low=24_700))
    algo = AlgoStrategy(
        _Buy(at(MON, 2, 0, UTC)),
        ScheduleAlgo(
            model="ac",
            horizon=4.0,
            slices=4,
            sigma=0.95,
            eta=2.5e-6,
            risk_aversion=0.0,
            child_type="limit",
        ),
    )
    result = run_backtest(
        MarketData.from_bars(monday + tuesday),
        {"X": INST["X"]},
        algo,
        BacktestConfig(initial_cash=CASH, base_currency="VND"),
    )
    children = [r for r in result.orders if r.order.tag.startswith("algo:")]
    assert [(r.order.quantity, r.order.ts_ns) for r in children] == [
        *[(D(100), at(MON, 2, m, UTC)) for m in (0, 5, 10, 15)],
        (D(400), at(TUE, 2, 0, UTC)),
    ]
    assert [outcome(r) for r in children[:4]] == [
        (OrderStatus.EXPIRED, D(0), EXPIRED, at(TUE, 0, 0, UTC))
    ] * 4
    assert outcome(children[4]) == (OrderStatus.FILLED, D(400), "", at(TUE, 2, 10, UTC))
    assert fills(result) == [("X", D(400), D(24_800), at(TUE, 2, 10, UTC))]
    (report,) = algo.reports()
    assert (report.status, report.filled) == ("done", D(400))
