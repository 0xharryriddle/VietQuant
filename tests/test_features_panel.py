from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime

import pytest

from vietquant.core.domain import from_ns
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.features import (
    FeatureSpec,
    compute_features,
    cross_sectional_rank,
    feature_names,
    indicators,
    train_test_split_time,
    winsorize,
)
from vietquant.tables import Table

START = datetime(2024, 1, 1, tzinfo=UTC)


def make_bars(periods=80, symbols=("AAA", "BBB", "CCC"), seed=11):
    _, bars = synthetic_universe(symbols, start=START, periods=periods, seed=seed)
    return bars


@pytest.fixture(scope="module")
def bars():
    return make_bars()


@pytest.fixture(scope="module")
def data(bars):
    return MarketData.from_bars(bars)


def column_for(table, symbol, column):
    return [v for s, v in zip(table["symbol"], table[column], strict=True) if s == symbol]


def test_panel_shape_columns_and_ordering(data):
    table = compute_features(data, ["rsi:14", "sma:20", "macd"], horizons=(1, 5))
    assert table.columns == (
        "symbol",
        "ts",
        "rsi_14",
        "sma_20",
        "macd_line",
        "macd_signal",
        "macd_hist",
        "fwd_ret_1",
        "fwd_ret_5",
    )
    assert len(table) == 3 * 80
    assert table["symbol"][:80] == ("AAA",) * 80
    ts = table["ts"][:80]
    assert list(ts) == sorted(ts) and all(t.tzinfo is not None for t in ts)


def test_features_match_indicator_functions(data):
    table = compute_features(
        data, ["rsi:14", "momentum:20:5", "atr:10", "bollinger:20:2.0"], horizons=(1,)
    )
    _, closes = data.series("BBB", "close")
    _, highs = data.series("BBB", "high")
    _, lows = data.series("BBB", "low")
    c, h, low = ([float(x) for x in s] for s in (closes, highs, lows))
    assert column_for(table, "BBB", "rsi_14") == indicators.rsi(c, 14)
    assert column_for(table, "BBB", "momentum_20_5") == indicators.momentum(c, 20, 5)
    assert column_for(table, "BBB", "atr_10") == indicators.atr(h, low, c, 10)
    assert column_for(table, "BBB", "bollinger_20_2_pct_b") == indicators.bollinger(c, 20, 2.0)[3]


def test_forward_returns_use_only_later_closes(data):
    table = compute_features(data, ["sma:5"], horizons=(1, 5))
    for symbol in data.symbols:
        _, closes = data.series(symbol, "close")
        c = [float(x) for x in closes]
        for h in (1, 5):
            fwd = column_for(table, symbol, f"fwd_ret_{h}")
            assert fwd[-h:] == [None] * h
            for i in (0, 10, len(c) - h - 1):
                assert fwd[i] == pytest.approx(c[i + h] / c[i] - 1.0)


def test_features_unchanged_by_future_bars_but_labels_change(bars):
    cut = 50
    ts_cut = sorted({b.ts_ns for b in bars})[cut]

    def scale_future(bar):
        if bar.ts_ns <= ts_cut:
            return bar
        return replace(
            bar,
            open=bar.open * 2,
            high=bar.high * 2,
            low=bar.low * 2,
            close=bar.close * 2,
            volume=bar.volume * 3,
        )

    specs = ["rsi:14", "macd", "atr:14", "garman_klass_volatility:10", "obv", "drawdown"]
    base = compute_features(MarketData.from_bars(bars), specs, horizons=(1, 3))
    changed = compute_features(
        MarketData.from_bars([scale_future(b) for b in bars]), specs, horizons=(1, 3)
    )
    feature_cols = [c for c in base.columns if not c.startswith("fwd_ret_") and c != "ts"]
    ts = base["ts"]
    cutoff = from_ns(ts_cut)
    early = [i for i, t in enumerate(ts) if t <= cutoff]
    for col in feature_cols:
        if col == "symbol":
            continue
        assert [base[col][i] for i in early] == [changed[col][i] for i in early], col
    # labels at the last pre-cut bars do reach into the changed future
    boundary = [i for i, t in enumerate(ts) if t == cutoff]
    assert any(base["fwd_ret_1"][i] != changed["fwd_ret_1"][i] for i in boundary)


def test_dropna_removes_warmup_and_unlabelled_rows(data):
    table = compute_features(data, ["sma:10", "rsi:5"], horizons=(3,), dropna=True)
    assert len(table) > 0
    assert all(v is not None for col in table.columns for v in table[col])
    # rsi needs 6 bars, sma 10 -> first kept bar is index 9; last 3 lack labels
    assert len(table) == 3 * (80 - 9 - 3)


def test_spec_forms_are_equivalent(data):
    a = compute_features(data, ["momentum:30:5"], horizons=(1,))
    b = compute_features(data, [{"function": "momentum", "lookback": 30, "skip": 5}], horizons=(1,))
    c = compute_features(
        data, [FeatureSpec("momentum", {"lookback": 30, "skip": 5})], horizons=(1,)
    )
    d = compute_features(
        data, [{"function": "momentum", "params": {"lookback": 30, "skip": 5}}], horizons=(1,)
    )
    assert a == b == c == d
    assert a.columns[2] == "momentum_30_5"
    named = compute_features(
        data, [{"function": "sma", "window": 5, "name": "fast"}], horizons=(1,)
    )
    assert named.columns[2] == "fast"


def test_every_registered_feature_computes(data):
    defaults = {"momentum": "momentum:10", "sma": "sma:5", "ema": "ema:5", "wma": "wma:5"}
    defaults |= {"rolling_zscore": "rolling_zscore:5", "vwap_rolling": "vwap_rolling:5"}
    specs = [defaults.get(name, name) for name in feature_names()]
    table = compute_features(data, specs, horizons=(1,))
    assert len(table) == 240 and len(table.columns) > len(specs)


@pytest.mark.parametrize(
    "specs",
    [
        [],
        ["nope:3"],
        ["rsi:fast"],
        ["rsi:14:3"],
        ["rsi:0"],
        [{"window": 5}],
        [{"function": "sma", "window": 5, "bogus": 1}],
        [{"function": "sma", "params": {"window": 5}, "extra": 1}],
        ["sma:5", "sma:5"],
        [42],
    ],
)
def test_bad_specs_rejected(data, specs):
    with pytest.raises(ValueError):
        compute_features(data, specs)


@pytest.mark.parametrize("horizons", [(), (0,), (-1,), (1, 1), (1.5,), (True,)])
def test_bad_horizons_rejected(data, horizons):
    with pytest.raises(ValueError):
        compute_features(data, ["sma:5"], horizons=horizons)


# ------------------------------------------------------------------ transforms


def small_table():
    d = [datetime(2024, 1, i, tzinfo=UTC) for i in (1, 2)]
    return Table(
        {
            "ts": [d[0]] * 4 + [d[1]] * 3,
            "symbol": ["A", "B", "C", "D", "A", "B", "C"],
            "x": [10.0, 30.0, 20.0, 20.0, 1.0, None, 3.0],
        },
        name="t",
    )


def test_cross_sectional_rank_per_date_with_ties_and_none():
    ranked = cross_sectional_rank(small_table(), "x")
    assert ranked.columns == ("ts", "symbol", "x", "x_rank")
    # day 1: ranks 1, 4, 2.5, 2.5 over n=4; day 2: 1, None, 2 over n=2
    assert ranked["x_rank"] == (0.25, 1.0, 0.625, 0.625, 0.5, None, 1.0)
    assert ranked["x"] == small_table()["x"]  # input untouched


def test_cross_sectional_rank_rejects_bad_input():
    with pytest.raises(ValueError):
        cross_sectional_rank(small_table(), "missing")
    with pytest.raises(ValueError):
        cross_sectional_rank(cross_sectional_rank(small_table(), "x"), "x")


def test_winsorize_pooled_and_grouped():
    table = Table({"g": ["a"] * 5 + ["b"] * 5, "v": [1.0, 2.0, 3.0, 4.0, 100.0] + [10.0] * 5})
    out = winsorize(table, "v", 0.0, 0.8)
    assert max(out["v"]) == pytest.approx(10.0)  # 80th pooled percentile
    assert min(out["v"]) == 1.0
    per_group = winsorize(table, "v", 0.0, 0.75, by="g")
    assert per_group["v"][:5] == (1.0, 2.0, 3.0, 4.0, 4.0)
    assert per_group["v"][5:] == (10.0,) * 5
    assert table["v"][4] == 100.0


@pytest.mark.parametrize("lo,hi", [(0.5, 0.5), (0.9, 0.1), (-0.1, 0.9), (0.1, 1.1)])
def test_winsorize_rejects_bad_quantiles(lo, hi):
    with pytest.raises(ValueError):
        winsorize(small_table(), "x", lo, hi)


def make_time_table(n=20):
    ts = [datetime(2024, 1, 1, tzinfo=UTC).replace(day=1 + i) for i in range(n)]
    return Table(
        {
            "ts": [t for t in ts for _ in "ab"],
            "symbol": ["a", "b"] * n,
            "v": list(range(2 * n)),
        }
    )


def test_split_embargo_is_chronological_and_disjoint():
    table = make_time_table(20)
    train, test = train_test_split_time(table, test_size=0.25, gap=3)
    days = sorted(set(table["ts"]))
    assert set(test["ts"]) == set(days[-5:])
    assert set(train["ts"]) == set(days[: 20 - 5 - 3])
    assert max(train["ts"]) < min(test["ts"])
    embargoed = set(days) - set(train["ts"]) - set(test["ts"])
    assert embargoed == set(days[12:15])
    assert len(train) + len(test) + 2 * 3 == len(table)
    assert list(train["v"]) == sorted(train["v"])  # order preserved, no shuffling


def test_split_int_test_size_and_no_gap():
    train, test = train_test_split_time(make_time_table(10), test_size=2)
    assert len(set(train["ts"])) == 8 and len(set(test["ts"])) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"test_size": 0.0},
        {"test_size": 1.0},
        {"test_size": 0},
        {"test_size": -2},
        {"test_size": True},
        {"test_size": 0.5, "gap": -1},
        {"test_size": 0.5, "gap": 1.5},
        {"test_size": 0.5, "gap": 10},  # leaves no training data
        {"test_size": 10},
    ],
)
def test_split_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        train_test_split_time(make_time_table(10), **kwargs)


def test_split_requires_ts_column():
    with pytest.raises(ValueError):
        train_test_split_time(Table({"x": [1, 2, 3]}), test_size=1)
