"""Top-N study: rank-mode buffer and max_turnover, cost accounting, calendar years, the CLI.

The strategy and accounting tests need only the standard library; the walk-forward study and the
CLI run need numpy (and scikit-learn for the CLI's ``ridge``) and skip without them.
"""

from __future__ import annotations

import importlib.util
import json
import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.cli.main import main
from vietquant.core.domain import Side, from_ns, to_ns
from vietquant.ml.strategy import MLSignalStrategy
from vietquant.ml.topn import (
    BENCHMARK,
    TopNCosts,
    backtest_variants,
    named_variants,
    synthetic_bars,
    topn_study,
    year_table,
    years_beaten,
)
from vietquant.tables import Table

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
START = datetime(2020, 1, 1, tzinfo=UTC)


class _Ctx:
    """Scripted context that records the orders a rank-mode strategy sends."""

    def __init__(self, symbols: list[str]) -> None:
        self.symbols, self.ts_ns = tuple(symbols), 0
        self.orders: list[tuple[str, float]] = []
        self.rebalanced: list[dict[str, float]] = []

    def order_target_percent(self, symbol: str, percent: float) -> int:
        self.orders.append((symbol, percent))
        return 1

    def rebalance(self, weights: dict[str, float]) -> list[int]:
        self.rebalanced.append(dict(weights))
        return [1]


def _strategy(symbols: list[str], **options: Any) -> tuple[MLSignalStrategy, _Ctx]:
    base = Table({"symbol": ["A"], "ts": [START], "prediction": [0.0]})
    strategy = MLSignalStrategy(base, mode="rank", gross=1.0, **options)
    ctx = _Ctx(symbols)
    strategy.on_start(ctx)  # type: ignore[arg-type]
    return strategy, ctx


def _step(strategy: MLSignalStrategy, ctx: _Ctx, order: list[str]) -> None:
    """One scoring bar; ``order`` lists the symbols best first."""
    ctx.ts_ns += 1
    n = len(order)
    strategy._by_ts[ctx.ts_ns] = {s: float(n - i) for i, s in enumerate(order)}
    ctx.orders.clear()
    strategy.on_bar(ctx)  # type: ignore[arg-type]


NAMES = list("ABCDEFGH")


def _ranking(*front: str) -> list[str]:
    return [*front, *[s for s in NAMES if s not in front]]


# --------------------------------------------------------------------------- buffer


def test_buffer_keeps_a_name_just_below_top_and_drops_one_beyond_the_band() -> None:
    strategy, ctx = _strategy(NAMES, top=3, buffer=2)
    _step(strategy, ctx, _ranking("A", "B", "C"))
    assert {s for s, w in ctx.orders if w > 0} == {"A", "B", "C"}
    assert all(w == pytest.approx(1 / 3) for _, w in ctx.orders)

    _step(strategy, ctx, _ranking("A", "B", "D", "C"))  # C is ranked top + 1 = 4: kept
    assert ctx.orders == []

    _step(strategy, ctx, _ranking("A", "B", "D", "E", "C"))  # C is ranked top + buffer = 5: kept
    assert ctx.orders == []

    _step(strategy, ctx, _ranking("A", "B", "D", "E", "F", "C"))  # rank 6 > 5: dropped
    assert ("C", 0.0) in ctx.orders
    assert ("D", pytest.approx(1 / 3)) in ctx.orders
    assert {s for s, _ in ctx.orders} == {"C", "D"}  # A and B are not re-traded
    assert ctx.orders[0] == ("C", 0.0)  # the sale goes first, so its cash funds the buy


def test_without_buffer_the_same_rankings_rotate_at_once() -> None:
    strategy, ctx = _strategy(NAMES, top=3)
    _step(strategy, ctx, _ranking("A", "B", "C"))
    _step(strategy, ctx, _ranking("A", "B", "D", "C"))
    assert ctx.rebalanced[-1].keys() == {"A", "B", "D"}  # the plain mode swaps C for D


def test_buffer_fills_free_slots_with_the_best_new_names() -> None:
    strategy, ctx = _strategy(NAMES, top=3, buffer=1)
    _step(strategy, ctx, _ranking("A", "B", "C"))
    _step(strategy, ctx, _ranking("D", "E", "F", "A"))
    # A is ranked 4 = top + buffer and kept; B and C fell out; D and E take the free slots
    bought = {s for s, w in ctx.orders if w > 0}
    assert bought == {"D", "E"}
    assert {s for s, w in ctx.orders if w == 0.0} == {"B", "C"}


def test_buffer_short_leg_has_its_own_band() -> None:
    strategy, ctx = _strategy(NAMES, top=2, bottom=2, buffer=1)
    _step(strategy, ctx, ["A", "B", "C", "D", "E", "F", "G", "H"])
    assert {s for s, w in ctx.orders if w < 0} == {"G", "H"}
    # G is now third from the bottom: inside bottom + buffer, so the short is kept
    _step(strategy, ctx, ["A", "B", "C", "D", "E", "G", "F", "H"])
    assert ctx.orders == []
    _step(strategy, ctx, ["A", "B", "C", "E", "G", "D", "F", "H"])  # G is 4th from the bottom
    assert ("G", 0.0) in ctx.orders and ("F", -0.25) in ctx.orders


# --------------------------------------------------------------------------- max_turnover


def test_max_turnover_caps_every_rebalance_and_converges_to_the_targets() -> None:
    strategy, ctx = _strategy(NAMES, top=2, max_turnover=0.3)
    weights: dict[str, float] = {}

    def move() -> float:
        before = dict(weights)
        weights.update(dict(ctx.orders))
        for symbol in [s for s, w in weights.items() if w == 0.0]:
            del weights[symbol]
        deltas = [weights.get(s, 0.0) - before.get(s, 0.0) for s in {*weights, *before}]
        return max(sum(d for d in deltas if d > 0), -sum(d for d in deltas if d < 0))

    moves = []
    for _ in range(4):  # building 1.0 of book from cash at 0.3 per bar
        _step(strategy, ctx, _ranking("A", "B"))
        moves.append(move())
    assert moves[:3] == [pytest.approx(0.3)] * 3  # from cash: buys only, still capped
    assert moves[3] == pytest.approx(0.1)  # the last slice finishes the build-up
    assert weights == {"A": pytest.approx(0.5), "B": pytest.approx(0.5)}

    _step(strategy, ctx, _ranking("C", "D"))  # replace the whole book: 1.0 bought, 1.0 sold
    assert move() == pytest.approx(0.3)
    assert weights["A"] < 0.5 and weights["C"] > 0.0  # partly sold and partly bought
    for _ in range(6):
        _step(strategy, ctx, _ranking("C", "D"))
        assert move() <= 0.3 + 1e-12
    assert weights == {"C": pytest.approx(0.5), "D": pytest.approx(0.5)}


def test_max_turnover_in_the_engine_limits_the_traded_book() -> None:
    data, bench, instruments = synthetic_bars(10, 120, seed=3)
    preds = _noisy_predictions(data, bench)
    cap = 0.05
    config = BacktestConfig(initial_cash=Decimal(10_000_000))
    traded: dict[str, float] = {}
    for label, options in (("plain", {}), ("capped", {"max_turnover": cap})):
        strategy = MLSignalStrategy(
            preds, mode="rank", top=3, gross=0.95, symbols=[s for s in data.symbols if s != bench],
            **options,
        )  # fmt: skip
        result = run_backtest(data, instruments, strategy, config)
        index = {ts: i for i, ts in enumerate(data.timeline)}
        sides: dict[int, list[float]] = {}
        for fill in result.fills:
            both = sides.setdefault(index[fill.ts_ns], [0.0, 0.0])
            both[fill.side is Side.SELL] += float(fill.price * fill.quantity)
        first = min(sides)  # the build-up from cash is capped too, but compare steady state
        traded[label] = max(
            max(both) / float(result.equity[bar]) for bar, both in sides.items() if bar != first
        )
    assert traded["plain"] > 3 * cap  # the plain mode really does trade far more than the cap
    assert traded["capped"] <= cap * 1.2  # drift and lot rounding blur the cap by a little


def test_controls_are_validated_and_default_off() -> None:
    base = Table({"symbol": ["A"], "ts": [START], "prediction": [0.0]})
    with pytest.raises(ValueError, match="mode='rank'"):
        MLSignalStrategy(base, mode="topk_drop", top=2, buffer=1)
    with pytest.raises(ValueError, match="mode='rank'"):
        MLSignalStrategy(base, mode="threshold", max_turnover=0.1)
    with pytest.raises(ValueError, match="buffer"):
        MLSignalStrategy(base, mode="rank", buffer=-1)
    for bad in (0, -0.1, float("nan"), True):
        with pytest.raises(ValueError, match="max_turnover"):
            MLSignalStrategy(base, mode="rank", max_turnover=bad)  # type: ignore[arg-type]
    plain = MLSignalStrategy(base, mode="rank", top=2)
    assert "buffer" not in plain.params and "max_turnover" not in plain.params
    tuned = MLSignalStrategy(base, mode="rank", top=2, buffer=3, max_turnover=0.2)
    assert tuned.params["buffer"] == 3 and tuned.params["max_turnover"] == 0.2


# --------------------------------------------------------------------------- calendar years


def _stamp(y: int, m: int, d: int) -> int:
    return to_ns(datetime(y, m, d, tzinfo=UTC))


def test_year_table_and_years_beaten_on_a_hand_built_series() -> None:
    stamps = [
        _stamp(2019, 1, 2), _stamp(2019, 12, 30), _stamp(2020, 1, 2),
        _stamp(2020, 12, 30), _stamp(2021, 1, 4), _stamp(2021, 12, 30),
    ]  # fmt: skip
    strategy = [100.0, 120.0, 125.0, 150.0, 150.0, 135.0]
    index = [100.0, 110.0, 112.0, 121.0, 125.0, 138.6]
    rows = year_table(stamps, strategy, index)
    assert [r.year for r in rows] == [2019, 2020, 2021]
    # each year runs from the previous year-end (the first from the first value)
    assert [r.strategy for r in rows] == [
        pytest.approx(0.20), pytest.approx(150 / 120 - 1), pytest.approx(135 / 150 - 1)
    ]  # fmt: skip
    assert [r.benchmark for r in rows] == [
        pytest.approx(0.10), pytest.approx(121 / 110 - 1), pytest.approx(138.6 / 121 - 1)
    ]  # fmt: skip
    assert [r.excess for r in rows] == [
        pytest.approx(0.10), pytest.approx(0.25 - 0.10), pytest.approx(-0.10 - (138.6 / 121 - 1))
    ]  # fmt: skip
    assert years_beaten(rows) == (2, 3)
    assert years_beaten([r for r in rows if r.year == 2021]) == (0, 1)


def test_a_tie_is_not_a_win_and_an_undefined_year_is_not_run() -> None:
    stamps = [_stamp(2019, 1, 2), _stamp(2019, 12, 30), _stamp(2020, 12, 30)]
    rows = year_table(stamps, [100.0, 110.0, 99.0], [100.0, 110.0, 120.0])
    assert rows[0].excess == pytest.approx(0.0)
    assert years_beaten(rows) == (0, 2)  # 2019 is a tie, 2020 a loss
    wiped = year_table(stamps, [100.0, 0.0, 0.0], [100.0, 110.0, 120.0])
    assert wiped[1].strategy is None and wiped[1].excess is None
    assert years_beaten(wiped) == (0, 1)  # only 2019 (a -100% year) is defined
    with pytest.raises(ValueError, match="equal length"):
        year_table(stamps, [1.0, 2.0], [1.0, 2.0, 3.0])


# --------------------------------------------------------------------------- accounting


def _noisy_predictions(data: Any, bench: str, persistence: float = 0.9, seed: int = 1) -> Table:
    """Autocorrelated scores, so a ranking drifts instead of reshuffling every bar."""
    rng = random.Random(seed)
    cols: dict[str, list[object]] = {"symbol": [], "ts": [], "prediction": []}
    state = {s: rng.gauss(0, 1) for s in data.symbols if s != bench}
    for ts in data.timeline:
        for s in state:
            state[s] = persistence * state[s] + (1 - persistence) * 3 * rng.gauss(0, 1)
            cols["symbol"].append(s)
            cols["ts"].append(from_ns(ts))
            cols["prediction"].append(state[s])
    return Table(cols)


@pytest.fixture(scope="module")
def world() -> tuple[Any, str, Table]:
    data, bench, _ = synthetic_bars(14, 220, seed=11)
    return data, bench, _noisy_predictions(data, bench)


def _run(world: tuple[Any, str, Table], costs: TopNCosts) -> dict[str, Any]:
    data, bench, preds = world
    variants = named_variants(["daily", "topk_drop", "buffer", "max_turnover"], buffer=4)
    reports = backtest_variants(
        data, preds, bench, top=4, variants=variants, costs=costs, initial_cash=10_000_000
    )
    return {r.name: r for r in reports}


def test_gross_minus_fees_and_slippage_is_net_and_costs_match_the_stated_bps(
    world: tuple[Any, str, Table],
) -> None:
    reports = _run(world, TopNCosts(commission_bps=8.0, slippage_bps=6.0))
    assert set(reports) == {"daily", "topk_drop", "buffer", "max_turnover", BENCHMARK}
    for name in ("daily", "topk_drop", "buffer", "max_turnover"):
        r = reports[name]
        assert r.fills > 0 and r.traded_notional > 0
        assert r.gross_pnl - r.fees - r.slippage == pytest.approx(r.net_pnl, abs=1e-6)
        assert r.gross_total_return - (r.fees + r.slippage) / r.initial_equity == pytest.approx(
            r.total_return
        )
        assert r.fees == pytest.approx(r.traded_notional * 8.0 / 10_000, rel=1e-9)
        # slippage is 6 bps per side, up to the adverse rounding to the 0.0001 tick grid
        assert r.slippage / r.traded_notional == pytest.approx(6.0 / 10_000, rel=0.02)
        if r.gross_pnl > 0:
            assert r.cost_share_of_gross == pytest.approx((r.fees + r.slippage) / r.gross_pnl)
        else:  # the costs cannot eat a profit that is not there
            assert r.cost_share_of_gross is None


def test_cost_share_of_a_real_gross_profit(world: tuple[Any, str, Table]) -> None:
    """With look-ahead scores (a test oracle, not a model) the gross P&L is positive and the
    report says which share of it the fees and the slippage took."""
    data, bench, _ = world
    cols: dict[str, list[object]] = {"symbol": [], "ts": [], "prediction": []}
    stamps = data.timeline
    for s in data.symbols:
        if s == bench:
            continue
        closes = data.series(s, "close")[1]
        for i in range(len(stamps) - 2):
            cols["symbol"].append(s)
            cols["ts"].append(from_ns(stamps[i]))
            cols["prediction"].append(float(closes[i + 2] / closes[i + 1]) - 1.0)
    shares = []
    for bps in (0.2, 5.0):
        r = backtest_variants(
            data, Table(cols), bench, top=4, variants=named_variants(["daily"]),
            costs=TopNCosts(bps, bps), initial_cash=10_000_000,
        )[0]  # fmt: skip
        assert r.gross_pnl > 0
        assert r.cost_share_of_gross == pytest.approx((r.fees + r.slippage) / r.gross_pnl)
        assert r.gross_annual_return > r.annual_return
        shares.append(r.cost_share_of_gross)
    assert 0 < shares[0] < 1  # cheap trading keeps most of the profit ...
    assert shares[1] > 1  # ... daily turnover at 5 + 5 bps pays out more than the oracle earns


def test_without_costs_gross_equals_net_and_the_fill_reference_is_the_open(
    world: tuple[Any, str, Table],
) -> None:
    reports = _run(world, TopNCosts(0.0, 0.0))
    for name in ("daily", "buffer"):
        r = reports[name]
        assert r.fees == 0.0 and r.slippage == pytest.approx(0.0, abs=1e-6)
        assert r.gross_pnl == pytest.approx(r.net_pnl, abs=1e-6)
        assert r.gross_total_return == pytest.approx(r.total_return)


def test_the_controls_cut_turnover_and_costs_on_the_same_predictions(
    world: tuple[Any, str, Table],
) -> None:
    reports = _run(world, TopNCosts())
    daily = reports["daily"]
    for name in ("topk_drop", "buffer", "max_turnover"):
        assert reports[name].fees < daily.fees
        assert reports[name].turnover_per_day < daily.turnover_per_day
    assert reports["max_turnover"].turnover_per_day <= 0.10 * 1.15
    bench = reports[BENCHMARK]
    assert bench.fees == 0.0 and bench.fills == 0 and bench.annual_excess == 0.0
    data, bench_symbol, preds = world
    first = min(to_ns(t) for t in preds["ts"])
    closes = [float(data.bar(bench_symbol, t).close) for t in data.timeline if t >= first]
    assert bench.total_return == pytest.approx(closes[-1] / closes[0] - 1)


def test_excess_is_the_annual_return_gap_to_the_benchmark(world: tuple[Any, str, Table]) -> None:
    reports = _run(world, TopNCosts())
    bench = reports[BENCHMARK]
    for r in reports.values():
        assert r.annual_excess == pytest.approx(r.annual_return - bench.annual_return)
        assert r.periods == bench.periods


def test_backtest_variants_rejects_a_bad_setup(world: tuple[Any, str, Table]) -> None:
    data, bench, preds = world
    variants = named_variants(["daily"])
    with pytest.raises(ValueError, match="not in the data"):
        backtest_variants(data, preds, "NOPE", top=4, variants=variants)
    with pytest.raises(ValueError, match="exceeds"):
        backtest_variants(data, preds, bench, top=99, variants=variants)
    with pytest.raises(ValueError, match="unknown variant"):
        named_variants(["daily", "bogus"])
    with pytest.raises(ValueError, match="at least one"):
        named_variants([BENCHMARK])
    with pytest.raises(ValueError, match="non-negative|>= 0|finite"):
        TopNCosts(commission_bps=-1.0)


# --------------------------------------------------------------------------- the study


def _least_squares() -> Any:
    import numpy as np

    class Model:
        def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Model:
            A = np.column_stack([np.asarray(X, dtype=float), np.ones(len(X))])
            self.w = np.linalg.lstsq(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ y, rcond=None)[0]
            return self

        def predict(self, X: Any) -> Any:
            return np.column_stack([np.asarray(X, dtype=float), np.ones(len(X))]) @ self.w

    return Model


def test_cs_rank_label_ranks_within_each_bar_only() -> None:
    from vietquant.ml.topn import _cs_rank_label

    t1, t2 = START, START + timedelta(days=1)
    panel = Table(
        {
            "symbol": ["A", "B", "C", "A", "B", "C", "D"],
            "ts": [t1, t1, t1, t2, t2, t2, t2],
            "LABEL0": [0.05, -0.02, 0.01, 7.0, 7.0, None, 1.0],
        }
    )
    out = _cs_rank_label(panel)["LABEL_CSRANK"]
    sd = 0.28867513459481287
    assert list(out[:3]) == [pytest.approx((3 / 3 - 0.5) / sd), pytest.approx((1 / 3 - 0.5) / sd),
                       pytest.approx((2 / 3 - 0.5) / sd)]  # fmt: skip
    # t2: D is lowest of three scored names; A and B tie for the top two ranks (average 2.5)
    assert out[3] == out[4] == pytest.approx((2.5 / 3 - 0.5) / sd)
    assert out[5] is None  # no label, no rank
    assert out[6] == pytest.approx((1 / 3 - 0.5) / sd)


@pytest.mark.skipif(not HAS_NUMPY, reason="the [ml] extra is not installed")
def test_topn_study_end_to_end_with_a_light_model() -> None:
    bars, bench, instruments = synthetic_bars(10, 420, seed=4)
    kwargs: dict[str, Any] = {
        "top": 3, "model": _least_squares(), "test_size": 40, "buffer": 4,
        "initial_cash": 5_000_000, "start": "2015-08-01", "end": "2016-02-20",
    }  # fmt: skip
    study = topn_study(bars, bench, instruments=instruments, **kwargs)
    again = topn_study(bars, bench, instruments=instruments, **kwargs)
    assert study.to_dict() == again.to_dict()  # deterministic
    assert [r.name for r in study.reports] == [
        "daily",
        "topk_drop",
        "buffer",
        "max_turnover",
        BENCHMARK,
    ]
    setup = study.setup
    assert setup["first_prediction"] >= "2015-08-01"  # nothing before start is traded
    assert setup["last_prediction"] <= "2016-02-20T00:00:00+00:00"  # nothing after end is used
    assert setup["folds"] >= 3 and setup["predictions"] > 0
    json.dumps(study.to_dict())
    text = study.render()
    assert "years beaten" in text and "daily" in text and BENCHMARK in text
    assert study.report("buffer").options == {"buffer": 4}
    with pytest.raises(ValueError, match="more than top"):
        topn_study(bars, bench, top=20, model=_least_squares())
    with pytest.raises(ValueError, match="label_norm"):
        topn_study(bars, bench, top=3, model=_least_squares(), label_norm="zscore")
    raw = topn_study(bars, bench, instruments=instruments, label_norm="none", **kwargs)
    assert raw.setup["label"] == "LABEL0" and study.setup["label"] == "LABEL_CSRANK"


@pytest.mark.skipif(not HAS_NUMPY, reason="the [ml] extra is not installed")
def test_topn_study_purges_a_halted_names_label_to_the_bar_it_ends_on() -> None:
    import numpy as np

    from vietquant.data.bars import MarketData
    from vietquant.features.alpha158 import alpha158, alpha158_names

    full, bench, instruments = synthetic_bars(6, 200, seed=2)
    halt = set(full.timeline[90:105])  # S001 is suspended for 15 bars
    data = MarketData.from_bars(
        [b for s in full.symbols for b in full.rows(s) if not (s == "S001" and b.ts_ns in halt)]
    )
    stocks = [s for s in data.symbols if s != bench]
    panel = alpha158(data, symbols=stocks, label=True)
    names = list(alpha158_names())
    row_of: dict[tuple[float, ...], Any] = {}  # feature vector -> (symbol, ts) of its row
    for i in range(len(panel)):
        x = [panel[n][i] for n in names]
        if all(v is not None for v in x):
            key = tuple(float(v) for v in x)  # type: ignore[arg-type]
            row_of[key] = (panel["symbol"][i], panel["ts"][i])
    ordinal = {t: k for k, t in enumerate(sorted(set(panel["ts"])))}  # type: ignore[type-var]
    end_of: dict[tuple[str, datetime], int | None] = {}  # LABEL0 is known two own bars later
    for s in stocks:
        own = [from_ns(t) for t in data.series(s, "close")[0]]
        for k, t in enumerate(own):
            end_of[(s, t)] = ordinal[own[k + 2]] if k + 2 < len(own) else None
    models: list[Any] = []

    class Spy:
        def __init__(self) -> None:
            self.train: list[tuple[str, datetime]] = []
            self.test: list[tuple[str, datetime]] = []
            models.append(self)

        def fit(self, X: Any, y: Any) -> Spy:
            self.train = [row_of[tuple(float(v) for v in r)] for r in np.asarray(X)]
            return self

        def predict(self, X: Any) -> Any:
            self.test.extend(row_of[tuple(float(v) for v in r)] for r in np.asarray(X))
            return np.asarray(X, dtype=float)[:, 0]

    embargo = 2
    study = topn_study(
        data, bench, instruments=instruments, top=3, buffer=4, model=Spy, min_train=100,
        test_size=20, embargo=embargo, min_rows=50,
    )  # fmt: skip
    fitted = [m for m in models if m.train and m.test]
    assert study.setup["folds"] >= 3 and len(fitted) >= 3
    stretched = 0
    for m in fitted:
        cutoff = min(ordinal[t] for _, t in m.test) - embargo
        for key in m.train:  # every training label is known before the embargoed block start
            end = end_of[key]
            assert end is not None and end < cutoff, key
        # S001 rows that two timeline bars would call known: the check above can fail
        stretched += sum(
            1
            for (s, t), end in end_of.items()
            if s == "S001" and end is not None and ordinal[t] + 2 < cutoff <= end
        )
    assert stretched > 0


@pytest.mark.skipif(not HAS_NUMPY, reason="the [ml] extra is not installed")
def test_random_control_model_is_seeded_and_really_changes_its_picks() -> None:
    bars, bench, instruments = synthetic_bars(10, 330, seed=6)
    kwargs: dict[str, Any] = {"top": 3, "model": "random", "test_size": 40, "start": "2015-07-01"}
    a = topn_study(bars, bench, instruments=instruments, seed=1, **kwargs)
    assert (
        a.to_dict() == topn_study(bars, bench, instruments=instruments, seed=1, **kwargs).to_dict()
    )
    b = topn_study(bars, bench, instruments=instruments, seed=2, **kwargs)
    assert a.report("daily").total_return != b.report("daily").total_return
    # noise re-ranks the names every bar; a constant prediction would never trade after day one
    assert a.report("daily").turnover_per_day > 0.2
    assert abs(a.setup["rank_ic"]) < 0.15


@pytest.mark.skipif(HAS_NUMPY, reason="checks the message when the [ml] extra is missing")
def test_topn_study_names_the_missing_extra() -> None:
    bars, bench, _ = synthetic_bars(6, 60, seed=1)
    with pytest.raises(ModuleNotFoundError, match=r"vietquant\[ml\]"):
        topn_study(bars, bench, top=2)


# --------------------------------------------------------------------------- the CLI


@pytest.mark.skipif(not (HAS_NUMPY and HAS_SKLEARN), reason="the [ml] extra is not installed")
def test_cli_synthetic_runs_every_variant(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "topn.json"
    code = main(
        ["factor", "topn", "--synthetic", "--synthetic-symbols", "10", "--synthetic-periods", "360",
         "--top", "3", "--model", "ridge", "--test-size", "40", "--buffer", "4",
         "--initial-cash", "5000000", "--json", str(out)]
    )  # fmt: skip
    assert code == 0
    shown = capsys.readouterr().out
    payload = json.loads(out.read_text())
    assert payload["kind"] == "topn_study"
    assert set(payload["variants"]) == {"daily", "topk_drop", "buffer", "max_turnover", BENCHMARK}
    for name in payload["variants"]:
        assert name in shown
    assert payload["variants"]["daily"]["fees"] > payload["variants"]["max_turnover"]["fees"]


def test_cli_rejects_bad_input_with_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["factor", "topn", "--synthetic", "--variants", "daily,bogus"]) == 2
    assert "unknown variant" in capsys.readouterr().err
    assert main(["factor", "topn", "--synthetic", "--benchmark-symbol", "S000"]) == 2
    assert "brings its own index" in capsys.readouterr().err
    assert (
        main(["factor", "topn", "--bars", "/nonexistent/bars.csv", "--benchmark-symbol", "X"]) == 2
    )


@pytest.mark.skipif(not HAS_NUMPY, reason="the [ml] extra is not installed")
def test_cli_json_refuses_to_replace_an_input(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    bars, index = tmp_path / "bars.csv", tmp_path / "index.csv"
    bars.write_text("symbol,ts,open,high,low,close,volume\n")
    index.write_text("symbol,ts,open,high,low,close,volume\n")
    for target in (bars, index):
        argv = ["factor", "topn", "--bars", str(bars), "--benchmark", str(index)]
        assert main([*argv, "--json", str(target)]) == 2
        assert f"--json {target} is an input of this command" in capsys.readouterr().err
    assert bars.read_text() == index.read_text() == "symbol,ts,open,high,low,close,volume\n"


@pytest.mark.skipif(HAS_NUMPY, reason="checks the message when the [ml] extra is missing")
def test_cli_names_the_missing_extra(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["factor", "topn", "--synthetic", "--synthetic-symbols", "6", "--top", "2"]) == 2
    assert "vietquant[ml]" in capsys.readouterr().err


def test_synthetic_bars_are_seeded_and_the_index_is_the_mean_of_the_stocks() -> None:
    a, bench, _ = synthetic_bars(5, 30, seed=2)
    b, _, _ = synthetic_bars(5, 30, seed=2)
    assert [x.close for x in a.rows(bench)] == [x.close for x in b.rows(bench)]
    s = [a.series(f"S{i:03d}", "close")[1] for i in range(5)]
    index = [float(x) for x in a.series(bench, "close")[1]]
    mean_move = sum(float(c[1] / c[0]) - 1 for c in s) / 5
    assert index[1] / index[0] - 1 == pytest.approx(mean_move, abs=2e-4)
