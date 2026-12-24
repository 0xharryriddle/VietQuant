"""The end of the HNX share market (VNX Decision 122/QD-SGDCKVN of 2026-12-22).

All 299 HNX-listed shares move to HOSE: last HNX session 2026-12-23, suspended 2026-12-24/25,
first HOSE session 2026-12-28.  ``get_rulebook("vn.hnx")`` refuses every order from 2026-12-24 in
the bar engine, the simulated venue (bars, ticks) and the runtime risk engine, naming HOSE.  Every
page that shows the rules (CLI, MCP, HTTP, recipes, agent skill, dashboard) says so.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal as D

import pytest

from vietquant import markets
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import Context
from vietquant.backtest.strategy import Strategy as BarStrategy
from vietquant.core.domain import (
    Bar,
    Contingency,
    ContingencyKind,
    Instrument,
    OrderStatus,
    Side,
    from_ns,
    to_ns,
)
from vietquant.data.bars import MarketData
from vietquant.markets.rulebook import Rulebook, halt_on
from vietquant.markets.vn_history import hnx_to_hose
from vietquant.runtime.events import (
    BarEvent,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.strategy import OrderSpec, Strategy
from vietquant.runtime.venues.sim import SimulatedVenue

SYMBOL = "SHS"
WIRE = "HNX:SHS"
CASH = D(1_000_000_000)
ENDED = "no share is listed on HNX any more"
SUSPENDED = "suspended on 2026-12-24 and 2026-12-25"
Step = Callable[[Context], object]


def hnx() -> Rulebook:
    return markets.get_rulebook("vn.hnx")


def stamp(day: date, hour: int = 0) -> int:
    """``hour`` UTC on ``day``: 07:00 + hour in Hanoi, the same date."""
    return to_ns(datetime.combine(day, time(hour), tzinfo=UTC))


# --------------------------------------------------------------------------- the rulebook


def test_vn_hnx_refuses_every_date_from_2026_12_24_and_names_hose():
    book = hnx()
    assert halt_on(book, date(2026, 12, 23)) is None
    assert SUSPENDED in (halt_on(book, date(2026, 12, 25)) or "")
    for day in (date(2026, 12, 28), date(2027, 1, 4), date(2030, 6, 3)):
        reason = halt_on(book, day) or ""
        assert ENDED in reason and "HOSE:SHS" in reason and "hnx_to_hose()" in reason
    # the market's rules stay those of the last sessions; UPCoM and VN30F go on
    assert book.at(date(2026, 12, 28)).rules is markets.get_market("vn.hnx")
    assert halt_on(markets.get_rulebook("vn.upcom"), date(2027, 1, 4)) is None
    assert halt_on(markets.get_rulebook("vn.vn30f"), date(2027, 1, 4)) is None
    assert halt_on(markets.get_market("vn.hnx"), date(2027, 1, 4)) is None  # plain: undated


# --------------------------------------------------------------------------- bar engine


class Scripted(BarStrategy):
    name = "scripted"

    def __init__(self, plan: dict[int, list[Step]]) -> None:
        super().__init__()
        self._plan = plan
        self._i = -1

    def on_start(self, ctx: Context) -> None:
        self._i = -1

    def on_bar(self, ctx: Context) -> None:
        self._i += 1
        for step in self._plan.get(self._i, ()):
            step(ctx)


def buy(qty: int, **kwargs: object) -> Step:
    return lambda ctx: ctx.order(SYMBOL, D(qty), **kwargs)  # type: ignore[arg-type]


def sell(qty: int) -> Step:
    return lambda ctx: ctx.order(SYMBOL, D(-qty))


def run(days: list[date], plan: dict[int, list[Step]], rules: object) -> BacktestResult:
    bars = [
        Bar(SYMBOL, stamp(day), D(20_000), D(20_000), D(20_000), D(20_000), D(10**6))
        for day in days
    ]
    cfg = BacktestConfig(initial_cash=CASH, base_currency="VND", markets={SYMBOL: rules})
    inst = Instrument(SYMBOL, currency="VND", tick_size=D(100), lot_size=D(100))
    return run_backtest(MarketData.from_bars(bars), {SYMBOL: inst}, Scripted(plan), cfg)


def record(result: BacktestResult, order_id: int):
    return next(r for r in result.orders if r.order.id == order_id)


def fill_days(result: BacktestResult) -> list[tuple[str, date]]:
    return [(f.side.value, from_ns(f.ts_ns).date()) for f in result.fills]


def test_bar_engine_rejects_hnx_orders_from_the_suspension_on_and_says_so():
    days = [date(2026, 12, d) for d in (22, 23, 24, 28, 29)]
    plan: dict[int, list[Step]] = {
        0: [buy(100), buy(100, limit=D(19_000))],  # fills on 23/12; a limit that waits
        1: [buy(100)],  # first meets 24/12
        3: [buy(100)],  # first meets 29/12
    }
    result = run(days, plan, hnx())
    assert fill_days(result) == [("buy", date(2026, 12, 23))]
    waiting = record(result, 2)
    assert waiting.status is OrderStatus.REJECTED and SUSPENDED in waiting.reason
    # rejected once, on the first suspended bar, not again on later bars
    assert [u.status for u in waiting.history].count(OrderStatus.REJECTED) == 1
    assert SUSPENDED in record(result, 3).reason
    late = record(result, 4)
    assert late.status is OrderStatus.REJECTED and ENDED in late.reason and "HOSE" in late.reason
    (fill,) = result.fills
    assert result.cash[-1] == CASH - fill.quantity * fill.price - fill.fee
    assert any(
        "order(s) rejected: vn.hnx takes no orders from 2026-12-28" in w and "HOSE:SHS" in w
        for w in result.warnings
    )


def test_a_run_that_only_meets_the_ended_market_says_so():
    days = [date(2027, 1, d) for d in (4, 5, 6)]
    result = run(days, {0: [buy(100)], 1: [buy(100, limit=D(19_500))]}, hnx())
    assert not result.fills
    assert all(ENDED in r.reason for r in result.orders)
    assert any(
        f"2 order(s) rejected: vn.hnx takes no orders from 2026-12-28: {ENDED}" in w
        for w in result.warnings
    )


def test_a_run_that_ends_before_2026_12_24_is_unchanged_trade_for_trade():
    days = [date(2026, 12, d) for d in (15, 16, 17, 18, 21, 22, 23)]
    plan: dict[int, list[Step]] = {
        0: [buy(300), buy(200, limit=D(19_000))],
        3: [sell(300)],
        5: [buy(100, limit=D(20_000))],
    }
    dated = run(days, plan, hnx())
    plain = run(days, plan, markets.get_market("vn.hnx"))
    assert dated.fills == plain.fills and len(dated.fills) == 3
    assert dated.equity == plain.equity and dated.cash == plain.cash
    assert [(r.status, r.reason) for r in dated.orders] == [
        (r.status, r.reason) for r in plain.orders
    ]


def test_hnx_to_hose_follows_a_mover_across_the_date():
    # the data carries bars on 24-25/12, when the mover does not trade
    days = [date(2026, 12, d) for d in (22, 23, 24, 25, 28, 29)]
    plan: dict[int, list[Step]] = {
        0: [buy(100)],  # HNX rules, fills 23/12
        1: [buy(100)],  # meets 24/12: waits through the suspension, which ends
        2: [buy(100)],  # sent on 24/12: waits too, like an order for any suspended share
        3: [buy(100)],  # meets 28/12: first HOSE session, board lot by matching
        4: [sell(100)],  # the 23/12 shares settled (T+2 on 25/12): sold on HOSE, 29/12
    }
    result = run(days, plan, hnx_to_hose())
    assert fill_days(result) == [
        ("buy", date(2026, 12, 23)),
        *[("buy", date(2026, 12, 28))] * 3,
        ("sell", date(2026, 12, 29)),
    ]
    assert all(r.status is OrderStatus.FILLED for r in result.orders)
    assert not any("takes no orders" in w for w in result.warnings)


def test_a_position_held_past_the_end_of_vn_hnx_is_named_in_the_warnings():
    days = [date(2026, 12, 22), date(2026, 12, 23), date(2027, 1, 4)]
    held = run(days, {0: [buy(100)]}, hnx())
    assert any(
        w.startswith(
            "SHS: final position of 100 is valued at 20000, its last price, but cannot be "
            f"traded: vn.hnx takes no orders from 2026-12-28: {ENDED}"
        )
        for w in held.warnings
    )
    moved = run(days, {0: [buy(100)]}, hnx_to_hose())  # the mover trades on HOSE: no warning
    assert not any("cannot be traded" in w for w in moved.warnings)


def test_a_sell_before_settlement_names_the_first_day_it_can_trade():
    days = [date(2026, 12, d) for d in (21, 22, 23, 24, 25, 28)]
    plan: dict[int, list[Step]] = {0: [buy(100)], 1: [sell(100)]}  # bought 22/12, T+2 = 24/12
    moved = record(run(days, plan, hnx_to_hose()), 2).reason
    assert moved.endswith(
        "next shares sellable from 2026-12-28, the first trading day after 2026-12-24)"
    )
    ended = record(run(days, plan, hnx()), 2).reason
    assert ended.endswith("next shares settle on 2026-12-24, but vn.hnx takes no orders from then)")


def test_configs_name_the_mover_book_and_the_refusal_says_so():
    from vietquant.backtest.spec import _market

    assert markets.get_rulebook("vn.hnx->vn.hose").at(date(2026, 12, 28)).rules.id == "vn.hose"
    assert _market("vn.hnx->vn.hose", "market").id == "vn.hnx->vn.hose"
    assert '"vn.hnx->vn.hose" in a lab, MCP or node config' in (
        halt_on(hnx(), date(2027, 1, 4)) or ""
    )
    with pytest.raises(ValueError, match="no current profile"):
        markets.get_rulebook("vn.hnx->vn.hose", policy="current")


def test_every_surface_that_takes_a_market_id_accepts_the_mover_id(capsys, tmp_path):
    from vietquant.cli.main import main
    from vietquant.data.spec import load_data
    from vietquant.mcp.tools import ResearchSession
    from vietquant.research.study import Study

    mover = "vn.hnx->vn.hose"
    assert main(["markets", mover, "--json"]) == 0  # its current rules: HOSE's
    page = json.loads(capsys.readouterr().out)
    assert (page["id"], page["band_pct"], page["suspended"]) == (mover, "0.07", False)
    tool = ResearchSession(Study.open("t", path=tmp_path / "s.db")).tools["markets"].handler
    [summary] = dict(getattr(out := tool({"market": mover}), "payload", out))["markets"]
    assert (summary["id"], summary["suspended"]) == (mover, False)
    csv = tmp_path / "bars.csv"
    csv.write_text(
        "symbol,timestamp,open,high,low,close,volume\n"
        "SHS,2026-12-23T00:00:00Z,20000,20000,20000,20000,1000\n"
        "SHS,2026-12-28T00:00:00Z,20000,20000,20000,20000,1000\n"
    )
    loaded = load_data({"csv": str(csv), "session": "close", "market": mover})
    # restamped at the Vietnamese close, 15:00 in Hanoi = 08:00 UTC
    assert [b.ts_ns for b in loaded.data.rows("SHS")] == [
        stamp(date(2026, 12, 23), 8),
        stamp(date(2026, 12, 28), 8),
    ]


def test_a_run_ends_even_where_the_book_cannot_word_its_end():
    from vietquant.markets.vn_status import Status, StatusSpell, StatusTimeline

    hose = markets.get_rulebook("vn.hose")
    restricted = StatusSpell(SYMBOL, date(2024, 6, 3), date(2024, 9, 2), Status.RESTRICTED)
    book = StatusTimeline([restricted]).rulebook(SYMBOL, hose)  # not simulable from 3 June
    days = [date(2024, 5, d) for d in (27, 28, 29, 30, 31)]
    other = [*days, date(2024, 6, 3), date(2024, 7, 5)]

    def two(rules: object, mine: list[date], plan: dict[int, list[Step]]) -> BacktestResult:
        bars = [
            *(Bar(SYMBOL, stamp(d), *[D(20_000)] * 4, D(10**6)) for d in mine),
            *(Bar("HPG", stamp(d), *[D(20_000)] * 4, D(10**6)) for d in other),
        ]
        cfg = BacktestConfig(
            initial_cash=CASH, base_currency="VND", markets={SYMBOL: rules, "HPG": hose}
        )
        inst = {
            s: Instrument(s, currency="VND", tick_size=D(10), lot_size=D(100))
            for s in (SYMBOL, "HPG")
        }
        return run_backtest(MarketData.from_bars(bars), inst, Scripted(plan), cfg)

    # SHS's bars stop on 31 May; the run ends on 5 July, a day its book cannot simulate
    held = two(book, days, {0: [buy(100)]})
    assert len(held.final_positions) == 1
    assert not any("cannot be traded" in w for w in held.warnings)
    # the release (3 June) is in that spell: the reason keeps the plain release date
    sold = run(days[1:], {1: [buy(100)], 2: [sell(100)]}, book)  # bought 30 May, T+2 = 3 June
    assert record(sold, 2).reason.endswith("next shares sellable from 2024-06-03)")
    # a vn.hnx position whose own bars stop on 23/12 still gets the warning
    hnx_days = [date(2026, 12, 22), date(2026, 12, 23)]
    other = [*hnx_days, date(2027, 1, 4)]
    ended = two(hnx(), hnx_days, {0: [buy(100)]})
    assert any(
        w.startswith("SHS: final position of 100 is valued at 20000") for w in ended.warnings
    )


def test_a_waiting_odd_lot_order_is_refused_by_the_first_hose_session():
    days = [date(2026, 12, d) for d in (21, 22, 23, 24, 25, 28, 29)]
    closes = {28: 19_500, 29: 19_500}
    bars = [Bar(SYMBOL, stamp(d), *[D(closes.get(d.day, 20_000))] * 4, D(10**6)) for d in days]
    cfg = BacktestConfig(initial_cash=CASH, base_currency="VND", markets={SYMBOL: hnx_to_hose()})
    inst = Instrument(SYMBOL, currency="VND", tick_size=D(10), lot_size=D(1))
    plan: dict[int, list[Step]] = {1: [buy(50, limit=D(19_600))]}  # an HNX odd lot, resting
    result = run_backtest(MarketData.from_bars(bars), {SYMBOL: inst}, Scripted(plan), cfg)
    assert not result.fills
    assert record(result, 1).reason == (
        "quantity 50 is not a multiple of the lot size 100 under the rules in force on 2026-12-28"
    )


def test_a_what_if_move_on_another_date_has_no_batch_suspension():
    later = hnx_to_hose(on=date(2027, 1, 4))
    assert not any(v.suspended for v in later.versions)
    assert later.at(date(2026, 12, 29)).rules is markets.get_market("vn.hnx")
    assert later.at(date(2027, 1, 4)).rules.id == "vn.hose"
    assert hnx_to_hose().at(date(2026, 12, 24)).suspended  # the real batch keeps it


def test_a_scenario_on_vn_hnx_keeps_the_end_of_the_market():
    from vietquant.markets.vn_history import scenario_rulebook

    for effective in (date(2026, 6, 1), date(2026, 12, 24), date(2027, 3, 1)):
        book = scenario_rulebook("t0", hnx(), effective=effective)
        assert book.at(date(2027, 6, 1)).suspended, effective
        assert ENDED in (halt_on(book, date(2027, 6, 1)) or "")
    assert (
        scenario_rulebook("t0", hnx(), effective=date(2026, 6, 1))
        .at(date(2026, 12, 23))
        .rules.settlement_days
        == 0
    )  # the what-if still applies before the end


def test_fast_lock_mask_trades_nothing_on_suspended_days():
    pytest.importorskip("numpy")
    from vietquant.fast.panel import as_panel
    from vietquant.fast.portfolio import limit_lock_mask

    days = [date(2026, 12, d) for d in (22, 23, 24, 25, 28, 29)]
    bars = [Bar(SYMBOL, stamp(d), *[D(20_000)] * 4, D(10**6)) for d in days]
    for book, open_after in ((hnx_to_hose(), [True, True]), (hnx(), [False, False])):
        can_buy, can_sell = limit_lock_mask(as_panel(MarketData.from_bars(bars)), book)
        assert can_buy[:, 0].tolist() == [True, True, False, False, *open_after]
        assert can_sell[:, 0].tolist() == can_buy[:, 0].tolist()


def test_a_movers_stop_waits_through_24_and_25_december_and_sells_on_hose():
    from vietquant.backtest.exits import ExitRules, ExitStrategy

    closes = {22: 20_000, 23: 20_000, 24: 20_000, 25: 20_000, 28: 18_600, 29: 17_300}
    volume = {24: D(0), 25: D(0)}  # a vendor carries 24-25/12 forward with volume 0
    bars = [  # no bar is locked at a limit
        Bar(
            SYMBOL,
            stamp(date(2026, 12, d)),
            D(p),
            D(p + 50),
            D(p - 50),
            D(p),
            volume.get(d, D(10**6)),
        )
        for d, p in closes.items()
    ]

    inst = Instrument(SYMBOL, currency="VND", tick_size=D(100), lot_size=D(100))
    for book in (hnx_to_hose(), hnx()):
        cfg = BacktestConfig(initial_cash=CASH, base_currency="VND", markets={SYMBOL: book})
        strategy = ExitStrategy(Scripted({0: [buy(1000)]}), ExitRules(stop_loss_pct=D("0.05")))
        result = run_backtest(MarketData.from_bars(bars), {SYMBOL: inst}, strategy, cfg)
        if book.id == "vn.hnx->vn.hose":  # the stop (19,000) sells at the HOSE floor on 28/12
            assert [(f.side.value, from_ns(f.ts_ns).date(), f.price) for f in result.fills] == [
                ("buy", date(2026, 12, 23), D(20_000)),
                ("sell", date(2026, 12, 28), D(18_600)),
            ]
        else:  # vn.hnx never trades again: the stop is refused and the position stays
            assert len(result.fills) == 1 and SUSPENDED in result.orders[-1].reason


# --------------------------------------------------------------------------- runtime


class Probe(Strategy):
    name = "probe"

    def __init__(self) -> None:
        super().__init__("probe", (WIRE,))
        self.orders: list[OrderEvent] = []
        self.logs: list[LogEvent] = []

    def on_order(self, event: OrderEvent) -> None:
        self.orders.append(event)

    def states(self, cid: str) -> list[OrderState]:
        return [o.state for o in self.orders if o.client_order_id == cid]

    def reason(self, cid: str) -> str:
        return [o for o in self.orders if o.client_order_id == cid][-1].reason


def runtime(risk_rules: object, venue_rules: object) -> tuple[Runtime, Probe]:
    venue = SimulatedVenue({WIRE: venue_rules}.__getitem__)
    rt = Runtime(rules={WIRE: risk_rules}, venue=venue, initial_cash=CASH, currency="VND")
    probe = Probe()
    rt.add_strategy(probe)
    rt.bus.subscribe(LogEvent, probe.logs.append)
    rt.start(0)
    return rt, probe


def bar(day: date) -> BarEvent:
    p = D(20_000)
    t = stamp(day)
    return BarEvent(
        ts_event=t,
        ts_init=t,
        instrument=WIRE,
        interval="1d",
        open=p,
        high=p,
        low=p,
        close=p,
        volume=D(10**6),
    )


def quote(day: date, hour: int = 3) -> QuoteTick:
    t = stamp(day, hour)
    return QuoteTick(
        ts_event=t,
        ts_init=t,
        instrument=WIRE,
        bid=D(19_900),
        bid_size=D(10_000),
        ask=D(20_000),
        ask_size=D(10_000),
    )


def order(rt: Runtime, kind: str = "market", price: int | None = None, quantity: int = 100) -> str:
    limit = None if price is None else D(price)
    return rt.submit_order("probe", WIRE, Side.BUY, D(quantity), kind, limit, "gtc")


def test_simulated_venue_on_bars_rejects_hnx_orders_from_the_suspension_on():
    # the runtime's own check uses the undated profile, so the venue gate is what refuses
    rt, probe = runtime(markets.get_market("vn.hnx"), hnx())
    rt.process([bar(date(2026, 12, 22))])
    filled, waiting = order(rt), order(rt, "limit", 19_000)
    rt.process([bar(date(2026, 12, 23))])
    assert probe.states(filled)[-1] is OrderState.FILLED
    assert probe.states(waiting)[-1] is OrderState.ACCEPTED
    rt.process([bar(date(2026, 12, 24))])
    assert probe.states(waiting)[-1] is OrderState.REJECTED and SUSPENDED in probe.reason(waiting)
    rt.process([bar(date(2026, 12, 28))])
    late = order(rt)
    rt.process([bar(date(2026, 12, 29))])
    assert probe.states(late)[-1] is OrderState.REJECTED
    assert ENDED in probe.reason(late) and "HOSE:SHS" in probe.reason(late)
    assert probe.states(waiting).count(OrderState.REJECTED) == 1
    assert rt.venue.open_order_count == 0 and not rt.oms.open_orders(WIRE)


def test_simulated_venue_on_ticks_rejects_new_and_resting_hnx_orders_after_the_end():
    rt, probe = runtime(markets.get_market("vn.hnx"), hnx())
    rt.process([quote(date(2026, 12, 23))])
    resting = order(rt, "limit", 19_000)
    rt.process([quote(date(2026, 12, 23), 4)])
    assert probe.states(resting)[-1] is OrderState.ACCEPTED
    rt.process([quote(date(2026, 12, 28))])
    assert probe.states(resting)[-1] is OrderState.REJECTED and ENDED in probe.reason(resting)
    late = order(rt, "limit", 20_000)
    rt.process([quote(date(2026, 12, 28), 4), quote(date(2026, 12, 28), 5)])
    assert probe.states(late)[-1] is OrderState.REJECTED
    assert ENDED in probe.reason(late) and "HOSE" in probe.reason(late)
    assert probe.states(resting).count(OrderState.REJECTED) == 1
    assert rt.venue.open_order_count == 0 and not rt.oms.open_orders(WIRE)


def crossing(day: date) -> QuoteTick:
    """A quote whose ask has come down to the 19,900 our resting bids are at."""
    return replace(quote(day), bid=D(19_800), ask=D(19_900))


def test_simulated_venue_on_ticks_holds_a_movers_orders_through_the_suspension():
    rt, probe = runtime(markets.get_market("vn.hnx"), hnx_to_hose())
    rt.process([quote(date(2026, 12, 23))])
    resting = order(rt, "limit", 19_900)
    rt.process([quote(date(2026, 12, 23), 4)])
    rt.process([crossing(date(2026, 12, 24))])
    late = order(rt, "limit", 19_900)  # sent on a suspended date
    rt.process([crossing(date(2026, 12, 25))])
    assert probe.states(resting)[-1] is OrderState.ACCEPTED  # nothing trades on a suspended date
    assert probe.states(late)[-1] is OrderState.ACCEPTED
    rt.process([crossing(date(2026, 12, 28))])
    assert probe.states(resting)[-1] is OrderState.FILLED
    assert probe.states(late)[-1] is OrderState.FILLED


def test_exits_released_by_the_halt_do_not_fill_against_the_last_book():
    """A partly filled entry holds its exits.  The first quote after the end rejects the entry,
    which releases them; the last book would still fill the target."""
    rt, probe = runtime(hnx(), hnx())
    fills: list[FillEvent] = []
    rt.bus.subscribe(FillEvent, fills.append)
    thin = replace(quote(date(2026, 12, 18)), bid_size=D(0), ask_size=D(300))
    rt.process([thin])
    parent = order(rt, "limit", 20_000, quantity=1000)  # 300 shown: partly filled
    target = rt.submit_order(
        "probe",
        WIRE,
        Side.SELL,
        D(1000),
        "limit",
        D(20_500),
        "gtc",
        spec=OrderSpec(reduce_only=True, contingency=Contingency(ContingencyKind.OUO, "g", parent)),
    )
    rt.process([replace(quote(date(2026, 12, 23)), bid=D(20_800), ask=D(20_900))])
    rt.process([replace(quote(date(2026, 12, 28)), bid=D(20_800), ask=D(20_900))])
    assert [f for f in fills if f.side is Side.SELL] == []
    assert probe.states(target)[-1] is OrderState.REJECTED and ENDED in probe.reason(target)


def test_simulated_venue_dates_a_new_order_by_a_quote_past_the_last_bar():
    rt, probe = runtime(markets.get_market("vn.hnx"), hnx())
    rt.process([bar(date(2026, 12, 22))])
    rt.process([bar(date(2026, 12, 23))])
    rt.process([quote(date(2026, 12, 28))])
    cid = order(rt)
    assert probe.states(cid)[-1] is OrderState.REJECTED and ENDED in probe.reason(cid)


def test_risk_engine_refuses_hnx_orders_on_24_and_28_december_and_later():
    rt, probe = runtime(hnx(), hnx())
    rt.process([quote(date(2026, 12, 23))])
    first = order(rt, "limit", 19_000)
    assert probe.states(first)[-1] is OrderState.ACCEPTED
    for day, text in (
        (date(2026, 12, 24), SUSPENDED),
        (date(2026, 12, 28), ENDED),
        (date(2027, 1, 4), ENDED),
    ):
        rt.process([quote(day)])
        cid = order(rt, "limit", 19_000)
        assert probe.states(cid)[-1] is OrderState.REJECTED
        assert probe.reason(cid).startswith(f"{WIRE}: vn.hnx takes no orders") and text in (
            probe.reason(cid)
        )
        assert "HOSE" in probe.reason(cid)
    assert any(log.source == "risk" and ENDED in log.message for log in probe.logs)
    # the order of 23/12 reached the venue, which rejected it on the first quote of 24/12
    assert probe.states(first)[-1] is OrderState.REJECTED and SUSPENDED in probe.reason(first)
    assert rt.venue.open_order_count == 0
    rt.risk.holds_exits = lambda _instrument: False  # a broker: the exit gets no room
    room = rt.risk.exit_room(WIRE, Side.SELL, D(100), "limit", price=D(20_000))
    assert room is not None and room.quantity == 0 and room.level == "error"
    assert ENDED in room.reason


def test_risk_engine_lets_a_mover_trade_on_hose_through_hnx_to_hose():
    book = hnx_to_hose()
    rt, probe = runtime(book, book)
    rt.process([quote(date(2026, 12, 23))])
    assert probe.states(order(rt, "limit", 19_000))[-1] is OrderState.ACCEPTED
    rt.process([quote(date(2026, 12, 24))])
    cid = order(rt, "limit", 19_000)  # the suspension ends on 28/12: the order waits
    assert probe.states(cid)[-1] is OrderState.ACCEPTED
    assert rt.venue.open_order_count == 2  # the order of 23/12 waits as well
    rt.process([quote(date(2026, 12, 28))])
    assert probe.states(order(rt, "limit", 19_950))[-1] is OrderState.ACCEPTED  # HOSE tick 50
    assert rt.venue.open_order_count == 3


# --------------------------------------------------------------------------- pages and answers

LAST_SESSION = "vn.hnx takes no orders from 2026-12-24; the rules used here are those of its last"


def test_markets_cli_says_hnx_shares_ended_and_answers_past_dates(capsys):
    from vietquant.cli.main import main

    assert main(["markets", "vn.hnx", "--json"]) == 0
    page = json.loads(capsys.readouterr().out)
    assert (page["suspended"], page["suspended_from"]) == (True, "2026-12-24")
    assert ENDED in page["halt_reason"] and "HOSE:SHS" in page["halt_reason"]
    assert main(["markets", "vn.hnx", "--on", "2026-12-23", "--json"]) == 0
    last = json.loads(capsys.readouterr().out)  # the last session: trading, no reason
    assert (last["suspended"], last["suspended_from"], last["halt_reason"]) == (False, None, None)
    assert (last["lot_size"], last["band_pct"]) == ("100", "0.10")
    assert main(["markets", "vn.hnx", "--on", "2026-12-28"]) == 0
    text = capsys.readouterr().out
    assert "suspended_from    2026-12-24" in text and ENDED in text
    assert main(["markets", "vn.hnx", "--history"]) == 0
    assert "\n2026-12-24  [suspended] HNX-listed shares are suspended" in capsys.readouterr().out
    assert main(["markets"]) == 0
    rows = {line.split()[0]: line.rstrip() for line in capsys.readouterr().out.splitlines()}
    assert rows["vn.hnx"].endswith("suspended from 2026-12-24")
    for still in ("vn.hose", "vn.upcom", "vn.vn30f"):  # HOSE shares, UPCoM and VN30F go on
        assert rows[still].endswith("trading")


def test_mcp_and_http_market_pages_say_hnx_shares_ended(tmp_path):
    import asyncio

    from vietquant.mcp.tools import ResearchSession
    from vietquant.research.study import Study
    from vietquant.server.routes import Request, _market, _markets

    session = ResearchSession(Study.open("t", path=tmp_path / "s.db"))
    tool = session.tools["markets"].handler
    [page] = dict(getattr(out := tool({"market": "vn.hnx"}), "payload", out))["markets"]
    assert (page["suspended"], page["suspended_from"]) == (True, "2026-12-24")
    assert ENDED in page["halt_reason"]
    listed = dict(getattr(out := tool({}), "payload", out))["markets"]
    status = {m["id"]: m["suspended"] for m in listed}
    assert status["vn.hnx"] and not status["vn.hose"] and not status["vn.vn30f"]

    def get(path: str, params: dict[str, str]) -> dict:
        req = Request("GET", path, params, {}, {}, b"", None, None)  # type: ignore[arg-type]
        return asyncio.run((_market if params else _markets)(req))

    body = get("/markets/vn.hnx", {"id": "vn.hnx"})
    assert body["lot_size"] == "100" and body["suspended_from"] == "2026-12-24"
    assert ENDED in body["halt_reason"]
    listed = {m["id"]: m for m in get("/markets", {})["markets"]}
    assert listed["vn.hnx"]["suspended"] and listed["vn.hose"]["halt_reason"] is None


def test_hnx_recipes_answer_for_the_last_session_and_name_hose(tmp_path):
    from vietquant.recipes import run_recipe

    def card(recipe: str, lang: str = "en"):
        return run_recipe(recipe, lang=lang, study_dir=tmp_path / recipe / lang).card

    for recipe in ("vn-hnx-lot-size", "vn-hnx-limit-up"):  # the ids stay: cards name them
        answer = card(recipe)
        assert LAST_SESSION in answer.claim and len(answer.claim) <= 600
        assert answer.limits[0].startswith("The rulebook says: vn.hnx takes no orders")
        assert ENDED in answer.limits[0] and "HOSE:SHS" in answer.limits[0]
    vi = card("vn-hnx-lot-size", "vi")
    assert "lô giao dịch 100" in vi.claim
    assert "vn.hnx không nhận lệnh từ ngày 2026-12-24" in vi.claim
    assert vi.limits[0].startswith(
        "Theo hồ sơ quy định: vn.hnx không nhận lệnh từ ngày 2026-12-28: không còn cổ phiếu nào"
    )
    assert "hãy giao dịch cổ phiếu trên HOSE" in vi.limits[0]
    hose = card("vn-price-band-rule")  # HOSE goes on
    assert "takes no orders" not in hose.claim + " ".join(hose.limits)


def test_agent_rule_table_and_market_dashboard_say_hnx_shares_ended():
    from vietquant.agents import library
    from vietquant.viz import market_payload

    table = library.vn_rules_table()
    assert "| Rule | HOSE | HNX (no orders from 2026-12-24) | UPCoM | VN30F |" in table
    assert f"Ended: vn.hnx takes no orders from 2026-12-28: {ENDED}" in table
    assert market_payload("vn.hnx", 2027)["warnings"][0].startswith(
        f"Ended: vn.hnx takes no orders from 2026-12-28: {ENDED}"
    )
    assert not market_payload("vn.hose", 2027)["warnings"][0].startswith("Ended")


class _DnseBars:
    """``GET /price/ohlc`` around the move: SHS closes 20 thousand VND every day."""

    def call(self, method: str, path: str, *, query: dict, **_: object) -> dict:
        days = [date(2026, 12, 22), date(2026, 12, 23), date(2026, 12, 28), date(2026, 12, 29)]
        hanoi = timezone(timedelta(hours=7))
        n = len(days)
        return {
            "t": [int(datetime(d.year, d.month, d.day, tzinfo=hanoi).timestamp()) for d in days],
            **{key: [20.0] * n for key in ("o", "h", "l", "c")},
            "v": [1000] * n,
            "nextTime": 0,
        }


def test_studio_files_an_hnx_share_under_hose_from_2026_12_28():
    from vietquant.adapters.dnse import DnseData
    from vietquant.studio.sources import fetch_dnse

    data = DnseData()
    data._rest = _DnseBars()  # type: ignore[assignment]
    for symbol in ("HNX:SHS", "SHS"):  # asked under HNX, or bare (default venue HOSE)
        ds = fetch_dnse(
            start=date(2026, 12, 23), end=date(2026, 12, 29), symbols=[symbol], indices=(),
            data=data,
        )  # fmt: skip
        rows = [(r["date"], r["venue"], r["floor"], r["ceiling"]) for r in ds.panel.rows()]
        first = (
            ("HNX", 18_000.0, 22_000.0)
            if symbol.startswith("HNX")
            else ("HOSE", 18_600.0, 21_400.0)
        )
        assert rows == [
            (date(2026, 12, 23), *first),  # the last HNX session: +-10%
            (date(2026, 12, 28), "HOSE", 18_600.0, 21_400.0),  # HOSE +-7% on the last close
            (date(2026, 12, 29), "HOSE", 18_600.0, 21_400.0),
        ]
