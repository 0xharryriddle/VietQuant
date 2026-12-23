"""Vietnamese market realities for executors: lots of 100, T+2 settlement keeps exits pending,
short selling is rejected on HOSE, the price band rejects out-of-band exits."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

import pytest

from vietquant import markets
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.executors import (
    Barriers,
    CloseType,
    CreateExecutor,
    DcaConfig,
    DcaLevel,
    ExecutorStrategy,
    GridConfig,
    PositionConfig,
)
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.runtime.executors import RuntimeExecutorStrategy
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.replay import bar_events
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
