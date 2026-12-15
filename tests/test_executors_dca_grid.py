"""DCA and grid executors on the bar engine, against closed forms and hand counts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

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
    LevelState,
)
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData

D = Decimal
T0 = datetime(2025, 1, 1, tzinfo=UTC)


DEFAULT = Instrument("A")


def run(rows, config, instrument=DEFAULT):
    bars = [
        Bar("A", to_ns(T0 + timedelta(days=i + 1)), *(D(str(x)) for x in row), D(10**9))
        for i, row in enumerate(rows)
    ]
    state = {"i": -1}

    def controller(view):
        state["i"] += 1
        return [CreateExecutor(config)] if state["i"] == 0 else []

    strategy = ExecutorStrategy(controller)
    result = run_backtest(
        MarketData.from_bars(bars),
        {"A": instrument},
        strategy,
        BacktestConfig(initial_cash=D(10**9)),
    )
    return result, strategy, strategy.orchestrator.get(strategy.orchestrator.report()["id"][0])


def flat(price):
    return (price, price, price, price)


# ------------------------------------------------------------------------------- DCA


def test_dca_average_price_and_take_profit_match_the_closed_form():
    # three levels of 10 000 quote each at 100, 50 and 25: 100 + 200 + 400 shares
    levels = [DcaLevel(D(10_000), price=D(p)) for p in (100, 50, 25)]
    config = DcaConfig(
        "A", "buy", levels, amount_unit="quote", barriers=Barriers(take_profit=D("0.1"))
    )
    rows = [
        flat(110),
        (110, 110, 99, 100),  # level 100 fills at its limit
        (100, 100, 49, 60),  # level 50
        (60, 60, 24, 30),  # level 25
        (30, 50, 30, 48),  # the take profit at average * 1.1
        flat(48),
    ]
    result, strategy, ex = run(rows, config)
    average = D(30_000) / (D(10_000) / 100 + D(10_000) / 50 + D(10_000) / 25)  # sum(amt)/sum(amt/p)
    assert average == D(30_000) / 700
    assert ex.avg_entry == pytest.approx(average, abs=D("1e-20"))
    assert ex.avg_entry == D(30_000) / 700
    target = ((average * D("1.1")) / D("0.01")).to_integral_value("ROUND_CEILING") * D("0.01")
    assert target == D("47.15")
    assert [(f.side.value, f.quantity, f.price) for f in result.fills] == [
        ("buy", D(100), D(100)),
        ("buy", D(200), D(50)),
        ("buy", D(400), D(25)),
        ("sell", D(700), target),
    ]
    assert ex.close_type is CloseType.TAKE_PROFIT
    assert ex.realized == pytest.approx(D(700) * target - D(30_000), abs=D("1e-15"))
    assert ex.net_pnl == pytest.approx(result.equity[-1] - D(10**9), abs=D("1e-15"))


def test_dca_stop_loss_follows_the_average_price_after_each_level():
    levels = [DcaLevel(D(100), price=D(100)), DcaLevel(D(100), price=D(90))]
    config = DcaConfig("A", "buy", levels, barriers=Barriers(stop_loss=D("0.15")))
    rows = [
        flat(105),
        (105, 105, 99, 101),  # level 100 fills, stop 85 for the first level
        (101, 101, 90, 92),  # level 90 fills: average 95, stop re-priced to 80.75
        (92, 92, 80, 81),  # low 80 touches 80.75
        flat(81),
    ]
    result, strategy, ex = run(rows, config)
    assert ex.avg_entry == D(95)
    assert ex.close_type is CloseType.STOP_LOSS
    assert result.fills[-1].price == D("80.75") and result.fills[-1].quantity == D(200)
    assert ex.realized == (D("80.75") - 95) * 200


def test_dca_taker_mode_buys_at_the_next_open_after_the_close_crosses_the_level():
    config = DcaConfig("A", "buy", [DcaLevel(D(10), price=D(98))], mode="taker")
    rows = [flat(100), (100, 100, 97, 97.5), (96, 97, 95, 96), flat(96)]
    result, strategy, ex = run(rows, config)
    assert [(f.side.value, f.price) for f in result.fills] == [("buy", D(96))]
    assert ex.close_type is CloseType.COMPLETED  # every level filled and no barrier to wait for


def test_dca_activation_bounds_hold_back_far_levels():
    config = DcaConfig("A", "buy", [DcaLevel(D(10), price=D(100))], activation_bounds=D("0.02"))
    rows = [flat(110), flat(108), flat(104), (104, 104, 101, 102), (102, 102, 99, 100), flat(100)]
    result, strategy, ex = run(rows, config)
    (record,) = result.orders
    # the 2% bound first holds at the close of bar 3 (102): placed there, fills on bar 4
    assert record.order.ts_ns == to_ns(T0 + timedelta(days=4))
    assert result.fills[0].price == D(100)


def test_dca_offsets_are_relative_to_the_reference_price_and_snap_to_the_tick():
    levels = [DcaLevel(D(10), offset=D("0.01")), DcaLevel(D(10), offset=D("0.03"))]
    config = DcaConfig("A", "buy", levels, reference_price=D("100.555"))
    rows = [flat(100), (100, 100, 90, 95), flat(95)]
    result, strategy, ex = run(rows, config)
    # 100.555 * 0.99 = 99.54945 -> 99.54 (buys round down); * 0.97 = 97.53835 -> 97.53
    assert sorted(f.price for f in result.fills) == [D("97.53"), D("99.54")]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"levels": []},
        {"levels": [DcaLevel(D(1), price=D(1))], "mode": "market"},
        {"levels": [DcaLevel(D(1), price=D(1))], "amount_unit": "usd"},
        {"levels": [DcaLevel(D(1), price=D(1))], "activation_bounds": D(0)},
    ],
)
def test_dca_config_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        DcaConfig("A", "buy", **kwargs)


def test_dca_level_needs_exactly_one_of_price_and_offset():
    with pytest.raises(ValueError):
        DcaLevel(D(1))
    with pytest.raises(ValueError):
        DcaLevel(D(1), price=D(1), offset=D("0.01"))
    with pytest.raises(ValueError):
        DcaLevel(D(0), price=D(1))


# ------------------------------------------------------------------------------ grid

GRID_ROWS = [
    flat(100.5),
    (100.5, 100.6, 99.5, 100),  # buy 100
    (100, 101.2, 99.2, 101),  # sell 101 (level 100 round trip)
    (101, 101, 98.5, 99),  # buy 99
    (99, 100.5, 97.5, 100),  # sell 100 (level 99), buy 98
    (99, 100, 98.8, 99.2),  # sell 99 (level 98) and re-buy 99 (level 99 re-armed)
]


def grid(**kwargs):
    base = {"levels": 5, "quantity_per_level": D(10), "max_open_orders": 2}
    return GridConfig("A", "buy", D(96), D(100), **{**base, **kwargs})


def test_grid_fills_on_an_oscillating_path_match_the_hand_count():
    result, strategy, ex = run(GRID_ROWS, grid())
    by_bar: dict[int, list[tuple[str, Decimal]]] = {}
    for f in result.fills:
        by_bar.setdefault((f.ts_ns - to_ns(T0)) // (86_400 * 10**9), []).append(
            (f.side.value, f.price)
        )
    assert {k: sorted(v) for k, v in by_bar.items()} == {
        2: [("buy", D(100))],
        3: [("sell", D(101))],
        4: [("buy", D(99))],
        5: [("buy", D(98)), ("sell", D(100))],
        6: [("buy", D(99)), ("sell", D(99))],
    }
    # the first two orders are the two levels nearest below the 100.5 close
    assert [r.order.limit_price for r in result.orders[:2]] == [D(100), D(99)]
    assert ex.round_trips == 3
    # realised PnL = round trips x spacing x quantity, no fees
    assert ex.realized == 3 * D(1) * 10
    assert ex.held == 10  # the re-armed level 99 holds 10 shares with its take profit at 100
    assert ex.net_pnl + ex.unrealized(D("99.2")) == result.equity[-1] - D(10**9)


def test_grid_levels_cycle_through_the_hand_states():
    result, strategy, ex = run(GRID_ROWS[:3], grid())
    states = ex.level_states()
    # after bar 2: level 100 completed its round trip and re-armed; 99 and 98 rest as entries
    assert states[4] == LevelState.NOT_ACTIVE.value
    assert states[3] == states[2] == LevelState.OPEN_ORDER_PLACED.value
    assert ex.levels[4].round_trips == 1


def test_short_grid_is_the_mirror_image():
    mirrored = [(200 - o, 200 - lo, 200 - h, 200 - c) for o, h, lo, c in GRID_ROWS]
    config = GridConfig(
        "A", "sell", D(100), D(104), levels=5, quantity_per_level=D(10), max_open_orders=2
    )
    result, strategy, ex = run(mirrored, config)
    assert ex.round_trips == 3
    assert ex.realized == 30
    assert ex.held == 10  # the mirrored path leaves the re-armed level open, as the long grid


def test_grid_stop_price_closes_everything_at_market():
    config = GridConfig(
        "A", "buy", D(98), D(100), levels=3, quantity_per_level=D(10), stop_price=D("98.5")
    )
    rows = [flat(100.5), (100.5, 100.5, 97.8, 98), (97, 97.5, 96.5, 97), flat(97)]
    result, strategy, ex = run(rows, config)
    assert ex.close_type is CloseType.STOP_LOSS
    assert [(f.side.value, f.quantity, f.price) for f in result.fills][-1] == ("sell", D(30), D(97))
    assert ex.realized == (D(97) - D(99)) * 30  # average entry of 100, 99, 98
    assert ex.held == 0


def test_grid_activation_bounds_keep_orders_close_to_the_price():
    config = grid(activation_bounds=D("0.015"), max_open_orders=5)
    result, strategy, ex = run([flat(100.5), flat(100.5)], config)
    # within 1.5% of 100.5: 100, 99 (1.5% = 1.5075), not 98 / 97 / 96
    assert sorted(r.order.limit_price for r in result.orders) == [D(99), D(100)]


def test_grid_min_spread_sets_the_number_of_levels():
    config = GridConfig(
        "A",
        "buy",
        D(100),
        D(110),
        min_spread=D("0.02"),
        quantity_per_level=D(10),
        max_open_orders=9,
    )
    result, strategy, ex = run([flat(120), flat(120)], config)
    # (110 / 100 - 1) / 0.02 = 5 -> 6 levels, 2 apart, all below 120
    assert sorted(r.order.limit_price for r in result.orders) == [D(100 + 2 * i) for i in range(6)]


def test_grid_total_amount_is_split_across_levels_in_lots():
    inst = Instrument("A", lot_size=D(100))
    config = GridConfig(
        "A", "buy", D(96), D(100), levels=5, total_amount=D(2600), max_open_orders=9
    )
    result, strategy, ex = run([flat(101), flat(101)], config, inst)
    assert {r.order.quantity for r in result.orders} == {D(500)}  # 2600 / 5 = 520 -> 5 lots


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_price": D(100), "end_price": D(90)},
        {"levels": 1},
        {"levels": None, "min_spread": None},
        {"min_spread": D("0.01")},  # with levels
        {"quantity_per_level": None, "total_amount": None},
        {"max_open_orders": 0},
        {"take_profit": D(0)},
        {"amount_unit": "eur"},
    ],
)
def test_grid_config_rejects_bad_values(kwargs):
    base = {
        "symbol": "A", "side": "buy", "start_price": D(96), "end_price": D(100),
        "levels": 5, "quantity_per_level": D(10),
    }  # fmt: skip
    with pytest.raises(ValueError):
        GridConfig(**{**base, **kwargs})


def test_grid_levels_that_collapse_on_the_tick_ladder_fail_with_a_reason():
    config = GridConfig("A", "buy", D(100), D("100.02"), levels=5, quantity_per_level=D(10))
    result, strategy, ex = run([flat(101), flat(101)], config)
    assert ex.close_type is CloseType.FAILED
    assert "collapse" in ex.reason
