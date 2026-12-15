"""Regression tests from the bar-engine correctness audit."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D

from test_audit_engine_fills import SYM, Script, flat, hose_like, vn_daily

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.detail import IntrabarData
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import TouchFill
from vietquant.backtest.margin import MarginPolicy
from vietquant.core.domain import Bar, Instrument, Side, to_ns
from vietquant.data.bars import MarketData
from vietquant.markets.base import FeeSchedule


def _hose_run(rows, plan, volume, odd_lots=False, **config):
    bars = [
        Bar(SYM, b.ts_ns, b.open, b.high, b.low, b.close, D(volume))
        for b in vn_daily(rows).rows(SYM)
    ]
    instrument = Instrument(SYM, currency="VND", tick_size=D(10), lot_size=D(1))
    cfg = BacktestConfig(
        initial_cash=D(10_000_000_000),
        base_currency="VND",
        markets={SYM: replace(hose_like(), odd_lot_allowed=odd_lots)},
        **config,
    )
    return run_backtest(MarketData.from_bars(bars), {SYM: instrument}, Script(plan), cfg)


def test_participation_capped_partial_fills_stay_on_board_lots():
    # 1% of 123_456 shares is 1_234.56: a board-lot venue (100) can only trade 1_200 per bar
    result = _hose_run(
        [flat(20_000)] * 5,
        {0: lambda c: c.order(SYM, D(5_000))},
        123_456,
        max_participation=D("0.01"),
    )
    assert [f.quantity for f in result.fills] == [D(1_200)] * 4


def test_odd_lot_remainder_still_trades_under_participation_cap():
    result = _hose_run(
        [flat(20_000)] * 4,
        {0: lambda c: c.order(SYM, D(50), limit=D(20_000))},
        10_000,
        odd_lots=True,
        max_participation=D("0.01"),
    )
    assert [f.quantity for f in result.fills] == [D(50)]


def test_at_close_order_trades_at_the_close_of_the_main_bar_with_intrabar_detail():
    main = [
        Bar(
            SYM,
            to_ns(datetime(2026, 3, 2 + i, 8, tzinfo=UTC)),
            D(100),
            D(110),
            D(90),
            D(105),
            D(1000),
        )
        for i in range(3)
    ]
    sub = []
    for i in range(3):
        base = datetime(2026, 3, 2 + i, 0, tzinfo=UTC)
        path = [(100, 102, 99, 101), (101, 110, 100, 108), (108, 109, 90, 95), (95, 106, 94, 105)]
        for k, (o, h, low, c) in enumerate(path):
            ts = to_ns(base + timedelta(hours=2 * (k + 1)))
            sub.append(Bar(SYM, ts, D(o), D(h), D(low), D(c), D(250)))
    instrument = Instrument(SYM, currency="VND", tick_size=D(1), lot_size=D(1))
    cfg = BacktestConfig(initial_cash=D(1_000_000), base_currency="VND", detail=IntrabarData(sub))
    plan = {0: lambda c: c.order(SYM, D(10), type="at_close")}
    result = run_backtest(MarketData.from_bars(main), {SYM: instrument}, Script(plan), cfg)
    assert [(f.price, f.ts_ns) for f in result.fills] == [(D(105), main[1].ts_ns)]


def _weekday_bars(rows):
    bars, day = [], datetime(2026, 3, 2, tzinfo=UTC)
    for o, h, low, c in rows:
        while day.weekday() >= 5:
            day += timedelta(days=1)
        bars.append(Bar(SYM, to_ns(day), D(o), D(h), D(low), D(c), D(1_000_000)))
        day += timedelta(days=1)
    return MarketData.from_bars(bars)


def test_margin_call_orders_are_planned_in_venue_board_lots():
    # the instrument lot is 1 but the venue lot is 100: the engine floors a ruled order to board
    # lots, so a plan that rounds up to single shares sells less than it computed
    rows = [flat(20_000)] * 2 + [flat(16_000), flat(13_000)] + [flat(12_500)] * 4
    instrument = Instrument(SYM, currency="VND", tick_size=D(10), lot_size=D(1))
    cfg = BacktestConfig(
        initial_cash=D(1_000_000_000),
        base_currency="VND",
        markets={SYM: hose_like()},
        max_leverage=D(2),
        margin=MarginPolicy(initial=D("0.5"), maintenance=D("0.3")),
    )
    plan = {0: lambda c: c.order(SYM, D(90_000))}
    result = run_backtest(_weekday_bars(rows), {SYM: instrument}, Script(plan), cfg)
    forced = [f for f in result.fills if f.side is Side.SELL]
    sent = [e for e in result.margin_events if e.kind == "liquidation"]
    assert forced and sent
    assert sent[0].detail == f"sell {forced[0].quantity} {SYM}"


def test_maker_fills_pay_the_venue_maker_rate():
    rules = replace(hose_like(), fees=FeeSchedule(commission_bps=D(15), maker_bps=D(5)))
    instrument = Instrument(SYM, currency="VND", tick_size=D(10), lot_size=D(1))
    cfg = BacktestConfig(initial_cash=D(1_000_000_000), base_currency="VND", markets={SYM: rules})
    rows = [flat(20_000), (20_000, 20_000, 19_900, 20_000), flat(20_000)]
    plan = {
        0: lambda c: (c.order(SYM, D(100), limit=D(19_900)), c.order(SYM, D(100))),
    }
    result = run_backtest(vn_daily(rows), {SYM: instrument}, Script(plan), cfg)
    fees = {f.order_id: (f.price, f.fee) for f in result.fills}
    assert fees[1] == (D(19_900), D(19_900) * 100 * 5 / 10_000)  # resting limit, hit: maker
    assert fees[2] == (D(20_000), D(20_000) * 100 * 15 / 10_000)  # market order: taker


def test_a_reused_config_gives_the_same_run_with_the_queue_policy():
    # the queue policy keeps per-order progress; a second run of the same config must start from
    # an empty queue, not from where the first run left the same order id
    instrument = Instrument(SYM, currency="VND", tick_size=D(10), lot_size=D(1))
    cfg = BacktestConfig(
        initial_cash=D(1_000_000_000),
        base_currency="VND",
        markets={SYM: hose_like()},
        fill=TouchFill("queue", queue_ahead=D(1_500)),
    )
    rows = [flat(20_000)] * 4
    bars = [
        Bar(SYM, b.ts_ns, b.open, b.high, b.low, b.close, D(1_000))
        for b in vn_daily(rows).rows(SYM)
    ]
    plan = {0: lambda c: c.order(SYM, D(100), limit=D(20_000))}

    def run():
        return run_backtest(MarketData.from_bars(bars), {SYM: instrument}, Script(plan), cfg)

    first, second = run(), run()
    assert [(f.ts_ns, f.quantity) for f in first.fills] == [(bars[2].ts_ns, D(100))]
    assert [(f.ts_ns, f.quantity) for f in second.fills] == [
        (f.ts_ns, f.quantity) for f in first.fills
    ]
