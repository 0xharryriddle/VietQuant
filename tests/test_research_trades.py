from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from vietquant.backtest.engine import BacktestResult
from vietquant.backtest.tables import result_tables
from vietquant.core.domain import Bar, Fill, Instrument, Side, to_ns
from vietquant.data.bars import MarketData
from vietquant.research.trades import (
    binned_analysis,
    correlation_report,
    heatmap_analysis,
    snooping_experiment,
    trade_analysis,
)
from vietquant.tables import Table

START = datetime(2020, 1, 1, tzinfo=UTC)
N_BARS = 30
# bar index -> (open, high, low, close); every other bar is flat: O=C=100, H=101, L=99
SCRIPT: dict[int, tuple[float, float, float, float]] = {
    20: (100, 103, 98, 102),
    21: (102, 106, 101, 105),
    22: (105, 105, 99, 100),
    23: (104, 105, 103, 104),  # long exit fills at this bar's open
    25: (100, 101, 97, 98),
    26: (98, 100, 96, 97),
    27: (97, 104, 97, 103),
    28: (103, 104, 102, 103),  # short exit fills at this bar's open
}


def ts_ns(i: int) -> int:
    return to_ns(START + timedelta(days=i))


def make_data(script: dict[int, tuple[float, float, float, float]] | None = None) -> MarketData:
    merged = {**SCRIPT, **(script or {})}
    bars = []
    for i in range(N_BARS):
        o, h, low, c = merged.get(i, (100, 101, 99, 100))
        bars.append(Bar("AAA", ts_ns(i), Decimal(o), Decimal(h), Decimal(low), Decimal(c)))
    return MarketData.from_bars(bars)


def fill(order_id: int, side: Side, qty: int, price: float, bar: int) -> Fill:
    return Fill(order_id, "AAA", side, Decimal(qty), Decimal(str(price)), ts_ns(bar))


FILLS = (
    fill(1, Side.BUY, 10, 100, 20),  # long, exit at the open of bar 23
    fill(2, Side.SELL, 10, 104, 23),
    fill(3, Side.SELL, 5, 100, 25),  # short, exit at the open of bar 28
    fill(4, Side.BUY, 5, 103, 28),
)


@dataclass
class FakeRun:
    """Stands in for ``lab.BacktestRun``: the fields trade_analysis reads."""

    result: BacktestResult
    instruments: dict[str, Instrument]
    data: MarketData

    def tables(self) -> dict[str, Table]:
        return result_tables(self.result, self.instruments)


def make_run(script: dict[int, tuple[float, float, float, float]] | None = None) -> FakeRun:
    data = make_data(script)
    n = len(data.timeline)
    zeros = (Decimal(0),) * n
    result = BacktestResult(
        timestamps=data.timeline,
        equity=(Decimal(100_000),) * n,
        cash=(Decimal(100_000),) * n,
        benchmark_equity=None,
        gross_exposure=zeros,
        net_exposure=zeros,
        weights=({},) * n,
        fills=FILLS,
        orders=(),
        records={},
        strategy_name="hand",
        strategy_params={},
        warnings=(),
        final_positions=(),
    )
    return FakeRun(result, {"AAA": Instrument("AAA")}, data)


# ------------------------------------------------------------------ trade analysis


def test_r_multiple_and_mae_mfe_on_two_hand_built_trades() -> None:
    table = trade_analysis(make_run(), risk="pct:0.02")  # risk = 2.0 per unit (close is 100)
    assert len(table) == 2
    long, short = table.rows()
    assert (long["side"], short["side"]) == ("long", "short")
    assert (long["entry_ts"], long["exit_ts"]) == (
        START + timedelta(days=20),
        START + timedelta(days=23),
    )
    assert long["holding_bars"] == 3 and short["holding_bars"] == 3
    # long: +4 x 10 units = 40 -> 2R; bars 20..22 low 98 / high 106
    assert long["pnl"] == pytest.approx(40.0) and long["return"] == pytest.approx(0.04)
    assert long["r_multiple"] == pytest.approx(2.0)
    assert long["mae"] == pytest.approx(0.02) and long["mfe"] == pytest.approx(0.06)
    assert long["mae_r"] == pytest.approx(1.0) and long["mfe_r"] == pytest.approx(3.0)
    # short: -3 x 5 units = -15 -> -1.5R; adverse = highest high 104, favourable = lowest low 96
    assert short["pnl"] == pytest.approx(-15.0)
    assert short["r_multiple"] == pytest.approx(-1.5)
    assert short["mae"] == pytest.approx(0.04) and short["mfe"] == pytest.approx(0.04)
    assert short["mae_r"] == pytest.approx(2.0) and short["mfe_r"] == pytest.approx(2.0)
    assert list(table["trade_id"]) == [0, 1]
    assert table.columns[:13] == (
        "trade_id", "symbol", "entry_ts", "exit_ts", "side", "return", "pnl", "holding_bars",
        "r_multiple", "mae", "mfe", "mae_r", "mfe_r",
    )  # fmt: skip


def test_atr_risk_uses_the_bar_before_entry() -> None:
    table = trade_analysis(make_run(), risk="atr:14")
    first = next(table.rows())
    assert first["risk"] == pytest.approx(2.0)  # flat bars: true range 2 -> ATR 2
    assert first["r_multiple"] == pytest.approx(2.0)
    # a violent entry bar must not change the ATR the entry was sized with
    wild = trade_analysis(make_run({20: (100, 130, 70, 110)}), risk="atr:14")
    assert next(wild.rows())["risk"] == pytest.approx(2.0)
    # but a violent bar *before* the entry does
    before = trade_analysis(make_run({19: (100, 130, 70, 100)}), risk="atr:14")
    assert next(before.rows())["risk"] > 2.0


def test_vol_risk_and_warmup_yield_none() -> None:
    table = trade_analysis(make_run(), risk="vol:5")
    first, second = table.rows()
    assert first["risk"] == pytest.approx(0.0)  # flat prices: no volatility -> no usable risk
    assert first["r_multiple"] is None and first["mae_r"] is None
    assert second["risk"] is not None and second["risk"] > 0
    warm = trade_analysis(make_run(), risk="atr:25")  # not enough history before bar 20
    assert next(warm.rows())["r_multiple"] is None


def test_indicator_at_entry_uses_the_bar_before_entry() -> None:
    specs = {"ma": "sma:3", "pct": "percentile:5:sma:3"}
    first, second = trade_analysis(make_run(), risk="pct:0.02", indicators=specs).rows()
    assert first["ma_entry"] == pytest.approx(100.0)  # closes of bars 17..19
    assert second["ma_entry"] == pytest.approx((100 + 104 + 100) / 3)  # bars 22..24
    assert first["pct_entry"] == 1.0  # all five trailing values equal -> rank 1
    # changing the ENTRY bar's close (bar 20) leaves the entry indicator untouched ...
    moved = next(
        trade_analysis(
            make_run({20: (100, 160, 98, 150)}), risk="pct:0.02", indicators=specs
        ).rows()
    )
    assert moved["ma_entry"] == first["ma_entry"] and moved["pct_entry"] == first["pct_entry"]
    # ... while changing the bar BEFORE it moves the value
    before = next(
        trade_analysis(
            make_run({19: (100, 130, 99, 121)}), risk="pct:0.02", indicators=specs
        ).rows()
    )
    assert before["ma_entry"] == pytest.approx((100 + 100 + 121) / 3)
    assert before["pct_entry"] == 1.0  # a new high ranks at the top of the window
    low = next(
        trade_analysis(make_run({19: (100, 101, 79, 80)}), risk="pct:0.02", indicators=specs).rows()
    )
    assert low["pct_entry"] == pytest.approx(0.2)  # only itself is <= the new low


def test_trade_analysis_rejects_bad_inputs() -> None:
    run = make_run()
    for bad in ("sharpe:3", "atr:0", "atr:x", "pct:2", "vol:1", "atr"):
        with pytest.raises(ValueError, match="risk"):
            trade_analysis(run, risk=bad)
    with pytest.raises(ValueError, match="unknown feature"):
        trade_analysis(run, risk="pct:0.02", indicators={"x": "nope:3"})
    with pytest.raises(ValueError, match="percentile"):
        trade_analysis(run, risk="pct:0.02", indicators={"x": "percentile:sma:3"})
    with pytest.raises(ValueError, match="window"):
        trade_analysis(run, risk="pct:0.02", indicators={"x": "percentile:1:sma:3"})
    with pytest.raises(ValueError, match="run.data"):
        trade_analysis(object())  # type: ignore[arg-type]


# ------------------------------------------------------------------ association


def _table(**columns: Any) -> Table:
    return Table(columns)


def test_correlation_report() -> None:
    rng = random.Random(1)
    x = [rng.gauss(0, 1) for _ in range(400)]
    y = [2 * a + 0.5 * rng.gauss(0, 1) for a in x]
    out = correlation_report(_table(x=x, y=y), "x", "y")
    assert out["n"] == 400 and out["pearson"] > 0.9 and out["spearman"] > 0.9
    assert out["p_value"] < 1e-10
    mono = correlation_report(_table(x=[1, 2, 3, 4, 5], y=[1, 4, 9, 16, 100]), "x", "y")
    assert mono["spearman"] == pytest.approx(1.0) and mono["pearson"] < 1.0
    # missing values are dropped; uncorrelated noise is not significant
    z = [rng.gauss(0, 1) for _ in range(400)]
    noisy = correlation_report(_table(x=[*x, None], y=[*z, 1.0]), "x", "y")
    assert noisy["n"] == 400 and abs(noisy["pearson"]) < 0.2 and noisy["p_value"] > 0.001
    const = correlation_report(_table(x=[1, 1, 1, 1], y=[1, 2, 3, 4]), "x", "y")
    assert math.isnan(const["pearson"])
    with pytest.raises(ValueError, match="at least 3"):
        correlation_report(_table(x=[1, 2], y=[1, 2]), "x", "y")
    with pytest.raises(ValueError, match="unknown column"):
        correlation_report(_table(x=[1, 2, 3], y=[1, 2, 3]), "x", "nope")


def test_binned_confidence_intervals_cover_the_true_mean() -> None:
    rng = random.Random(4)
    n = 3000
    x = [rng.random() for _ in range(n)]
    y = [0.5 + rng.gauss(0, 1) for _ in range(n)]  # y independent of x, true mean 0.5
    table = binned_analysis(_table(x=x, y=y), "x", "y", bins=5, n_boot=400, alpha=0.01, seed=3)
    assert table.columns == (
        "bin", "lo", "hi", "n", "mean", "ci_low", "ci_high", "p_value", "significant_bh",
    )  # fmt: skip
    assert len(table) == 5 and sum(table["n"]) == n
    assert all(n_ == 600 for n_ in table["n"])
    assert list(table["lo"][1:]) == list(table["hi"][:-1])
    for lo, hi, mean in zip(table["ci_low"], table["ci_high"], table["mean"], strict=True):
        assert lo < mean < hi and lo < 0.5 < hi
    assert all(table["significant_bh"])  # the mean 0.5 differs from the 0 null


def test_binned_analysis_finds_real_effects_and_controls_noise() -> None:
    rng = random.Random(6)
    x = [rng.random() for _ in range(2000)]
    y = [(0.4 if a > 0.8 else 0.0) + rng.gauss(0, 1) for a in x]
    table = binned_analysis(_table(x=x, y=y), "x", "y", bins=5, n_boot=500, seed=1)
    flags = list(table["significant_bh"])
    assert flags[-1] and not any(flags[:3])
    uniform = binned_analysis(_table(x=x, y=y), "x", "y", bins=4, method="uniform", n_boot=200)
    assert len(uniform) == 4 and uniform["lo"][0] == pytest.approx(min(x))
    assert uniform == binned_analysis(
        _table(x=x, y=y), "x", "y", bins=4, method="uniform", n_boot=200
    )


def test_binned_analysis_collapses_tied_edges_and_rejects_bad_inputs() -> None:
    x = [0.0] * 40 + [1.0] * 40
    y = [float(i % 3) for i in range(80)]
    table = binned_analysis(_table(x=x, y=y), "x", "y", bins=4, n_boot=100)
    assert len(table) == 1 or sum(table["n"]) == 80
    with pytest.raises(ValueError, match="bins"):
        binned_analysis(_table(x=x, y=y), "x", "y", bins=1)
    with pytest.raises(ValueError, match="method"):
        binned_analysis(_table(x=x, y=y), "x", "y", method="decile")
    with pytest.raises(ValueError, match="alpha"):
        binned_analysis(_table(x=x, y=y), "x", "y", alpha=0)
    with pytest.raises(ValueError, match="at least"):
        binned_analysis(_table(x=[1.0, 2.0], y=[1.0, 2.0]), "x", "y", bins=5)


def test_heatmap_analysis() -> None:
    rng = random.Random(2)
    n = 2000
    x = [rng.random() for _ in range(n)]
    y = [rng.random() for _ in range(n)]
    z = [10 * a + b for a, b in zip(x, y, strict=True)]
    table = heatmap_analysis(_table(x=x, y=y, z=z), "x", "y", "z", bins=(4, 3))
    assert table.columns == ("x_bin", "y_bin", "x_lo", "x_hi", "y_lo", "y_hi", "n", "mean")
    assert len(table) == 12 and sum(table["n"]) == n
    for row in table.rows():
        centre = 10 * (row["x_lo"] + row["x_hi"]) / 2 + (row["y_lo"] + row["y_hi"]) / 2  # type: ignore[operator]
        assert row["mean"] == pytest.approx(centre, abs=0.4)
    sparse = heatmap_analysis(_table(x=x, y=y, z=z), "x", "y", "z", bins=(4, 3), min_count=10_000)
    assert all(m is None for m in sparse["mean"])
    with pytest.raises(ValueError, match="pair"):
        heatmap_analysis(_table(x=x, y=y, z=z), "x", "y", "z", bins=(4,))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="min_count"):
        heatmap_analysis(_table(x=x, y=y, z=z), "x", "y", "z", min_count=0)
    with pytest.raises(ValueError, match="unknown column"):
        heatmap_analysis(_table(x=x, y=y, z=z), "x", "y", "w")


# ------------------------------------------------------------------ data snooping


def test_snooping_experiment_bh_reduces_false_positives() -> None:
    out = snooping_experiment(n_bins=50, n_trials=150, n_obs=500, seed=1)
    assert out["false_positive_rate"] == pytest.approx(0.05, abs=0.02)
    assert out["raw_any_rate"] > 0.85  # ~ 1 - 0.95**50: scanning always "finds" something
    assert out["bh_any_rate"] < 0.15  # BH keeps the family-wise discovery rate near alpha
    assert out["bh_mean_discoveries"] < out["raw_mean_discoveries"] / 10
    assert out == snooping_experiment(n_bins=50, n_trials=150, n_obs=500, seed=1)


def test_snooping_experiment_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="n_bins"):
        snooping_experiment(n_bins=0)
    with pytest.raises(ValueError, match="n_obs"):
        snooping_experiment(n_obs=10)
    with pytest.raises(ValueError, match="alpha"):
        snooping_experiment(alpha=1.5)
