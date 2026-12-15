"""Intrabar detail: orders resolve on the finer bars of a main bar (hand-walked paths)."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.detail import IntrabarData
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument
from vietquant.data.bars import MarketData

D = Decimal
H = NS_PER_DAY // 4  # a finer bar is a quarter of a day


def main_bar(day: int, o, h, low, c, v=1000, symbol="A") -> Bar:
    return Bar(symbol, day * NS_PER_DAY, D(o), D(h), D(low), D(c), D(v))


def fine_bars(day: int, rows, symbol="A") -> list[Bar]:
    """``rows`` are (o, h, l, c, v) of consecutive quarters ending at the main bar's close."""
    n = len(rows)
    return [
        Bar(symbol, day * NS_PER_DAY - (n - 1 - i) * H, *(D(str(x)) for x in row))
        for i, row in enumerate(rows)
    ]


class ExitPair(Strategy):
    """Buy 100 on bar 1; once filled, post a take-profit and a stop (OCO) for the position."""

    name = "exit_pair"

    def __init__(self, take: int = 105, stop: int = 95) -> None:
        super().__init__()
        self.take, self.stop = take, stop
        self.fills = []
        self.bars_seen = []

    def on_bar(self, ctx: Context) -> None:
        self.bars_seen.append(ctx.ts_ns)
        if ctx.ts_ns == NS_PER_DAY:
            ctx.order("A", D(100))

    def on_fill(self, ctx: Context, fill) -> None:
        self.fills.append(fill)
        if fill.side.value == "buy":
            tp = ctx.order("A", D(-100), limit=D(self.take), reduce_only=True)
            sl = ctx.stop("A", D(-100), D(self.stop), reduce_only=True)
            ctx.oco(tp, sl)


def run(main, fine=None, **config):
    strategy = ExitPair()
    detail = None if fine is None else IntrabarData(fine)
    result = run_backtest(
        MarketData.from_bars(main),
        {"A": Instrument("A")},
        strategy,
        BacktestConfig(initial_cash=D(100_000), detail=detail, **config),
    )
    return result, strategy


# bar 1 triggers the entry, bar 2 opens at 100 (fills the buy), bar 3 spans both exit levels
MAIN = [
    main_bar(1, 100, 100, 100, 100),
    main_bar(2, 100, 100, 100, 100),
    main_bar(3, 100, 110, 90, 100),
]


def test_detail_walks_the_path_so_the_target_can_come_first():
    fine = [
        *fine_bars(
            3,
            [
                (100, 106, 100, 106, 250),
                (106, 106, 90, 90, 250),
                (90, 100, 90, 100, 250),
                (100, 100, 100, 100, 250),
            ],
        )
    ]
    result, strategy = run(MAIN, fine)
    exits = [f for f in result.fills if f.side.value == "sell"]
    # quarter 1 trades up to 106: the take-profit limit (105) is reached first and fills at 105
    assert [(f.price, f.ts_ns, f.quantity) for f in exits] == [
        (D(105), 3 * NS_PER_DAY - 3 * H, D(100))
    ]
    assert len(result.fills) == 2  # the stop (OCO sibling) never fills


def test_detail_walks_the_path_so_the_stop_can_come_first():
    fine = fine_bars(
        3,
        [
            (100, 100, 94, 94, 250),
            (94, 110, 94, 110, 250),
            (110, 110, 110, 110, 250),
            (110, 110, 100, 100, 250),
        ],
    )
    result, _ = run(MAIN, fine)
    exits = [f for f in result.fills if f.side.value == "sell"]
    # quarter 1 trades down through 95 first: the stop fills at its level
    assert [(f.price, f.ts_ns) for f in exits] == [(D(95), 3 * NS_PER_DAY - 3 * H)]


def test_coarse_policies_bracket_the_detail_result():
    pessimistic, _ = run(MAIN)
    coarse_exit = [f for f in pessimistic.fills if f.side.value == "sell"][0].price
    assert coarse_exit == D(95)  # the stop wins when the order inside the bar is unknown
    optimistic_path, _ = run(MAIN, intrabar="olhc")  # open, low, high: the stop is first as well
    assert [f.price for f in optimistic_path.fills if f.side.value == "sell"] == [D(95)]
    ohlc, _ = run(MAIN, intrabar="ohlc")  # open, high, low: the target is first
    assert [f.price for f in ohlc.fills if f.side.value == "sell"] == [D(105)]


def test_detail_equals_the_coarse_run_when_the_detail_bar_is_the_main_bar():
    for main in (
        MAIN,
        [*MAIN[:2], main_bar(3, 100, 106, 99, 104), main_bar(4, 104, 104, 104, 104)],
    ):
        plain, _ = run(main)
        same, _ = run(
            main, [Bar(b.symbol, b.ts_ns, b.open, b.high, b.low, b.close, b.volume) for b in main]
        )
        assert plain.fills == same.fills
        assert plain.equity == same.equity and plain.cash == same.cash


def test_strategy_sees_main_bars_only_and_fills_stay_causal():
    fine = fine_bars(
        3,
        [
            (100, 106, 100, 106, 250),
            (106, 106, 90, 90, 250),
            (90, 100, 90, 100, 250),
            (100, 100, 100, 100, 250),
        ],
    )
    result, strategy = run(MAIN, fine)
    assert strategy.bars_seen == [b.ts_ns for b in MAIN]
    assert all(f.ts_ns <= 3 * NS_PER_DAY for f in result.fills)
    # the order resting from bar 2 is not eligible before bar 3's first finer bar
    assert min(f.ts_ns for f in result.fills if f.side.value == "sell") > 2 * NS_PER_DAY


def test_symbols_without_detail_resolve_on_their_main_bars():
    other = [main_bar(i, 50, 50, 50, 50, symbol="B") for i in (1, 2, 3)]
    fine = fine_bars(3, [(100, 106, 100, 106, 250), (106, 106, 90, 90, 250)], symbol="A")
    strategy = ExitPair()
    result = run_backtest(
        MarketData.from_bars([*MAIN, *other]),
        {"A": Instrument("A"), "B": Instrument("B")},
        strategy,
        BacktestConfig(initial_cash=D(100_000), detail=IntrabarData(fine)),
    )
    assert [f.price for f in result.fills if f.side.value == "sell"] == [D(105)]


def test_participation_cap_restarts_for_every_finer_bar():
    class Big(Strategy):
        name = "big"

        def on_bar(self, ctx: Context) -> None:
            if ctx.ts_ns == NS_PER_DAY:
                ctx.order("A", D(500), tif="gtc")

    rows = [(100, 101, 99, 100, 100)] * 4  # 100 shares per quarter, 400 over the day
    result = run_backtest(
        MarketData.from_bars(
            [main_bar(1, 100, 101, 99, 100), main_bar(2, 100, 101, 99, 100, v=400)]
        ),
        {"A": Instrument("A")},
        Big(),
        BacktestConfig(
            initial_cash=D(100_000),
            max_participation=D("0.5"),
            detail=IntrabarData(fine_bars(2, rows)),
        ),
    )
    # half of each quarter's 100 shares, four quarters: the same 200 a coarse bar of 400 allows
    assert [f.quantity for f in result.fills] == [D(50)] * 4


# -- IntrabarData ---------------------------------------------------------------------


def test_window_steps_and_validation():
    quarters = fine_bars(
        2,
        [
            (100, 102, 99, 101, 10),
            (101, 104, 100, 103, 20),
            (103, 103, 98, 99, 30),
            (99, 100, 97, 100, 40),
        ],
    )
    data = IntrabarData([*quarters, *fine_bars(1, [(100, 100, 100, 100, 5)])])
    assert data.symbols == ("A",)
    assert [b.ts_ns for b in data.window("A", NS_PER_DAY, 2 * NS_PER_DAY)] == [
        b.ts_ns for b in quarters
    ]
    assert data.window("A", 2 * NS_PER_DAY, 3 * NS_PER_DAY) == ()
    assert data.window("Z", None, 10**18) == ()
    main = {"A": main_bar(2, 100, 104, 97, 100, v=100), "B": main_bar(2, 5, 5, 5, 5, symbol="B")}
    steps = data.steps(main, lambda s: NS_PER_DAY if s == "A" else None)
    assert [sorted(step) for step in steps] == [["A", "B"], ["A"], ["A"], ["A"]]  # B only in step 0
    assert steps[0]["B"] is main["B"] and [s["A"] for s in steps] == quarters
    day1 = main_bar(1, 100, 100, 100, 100, v=5)
    assert data.validate([day1, main["A"]]) == []
    bad = main_bar(2, 100, 120, 97, 100, v=99)
    problems = data.validate([day1, bad])
    assert len(problems) == 2 and "high" in problems[0] and "volume" in problems[1]
    assert data.validate([day1, bad], tolerance=D("0.2")) == []


def test_detail_rejects_empty_and_duplicate_bars():
    with pytest.raises(ValueError, match="empty"):
        IntrabarData([])
    b = fine_bars(1, [(1, 1, 1, 1, 1)])[0]
    with pytest.raises(ValueError, match="duplicate"):
        IntrabarData([b, b])
