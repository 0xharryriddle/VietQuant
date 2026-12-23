from __future__ import annotations

import math
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from vietquant import layers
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
from vietquant.features import panel as panel_module
from vietquant.features.panel import Feature
from vietquant.plugins import PluginError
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
        "label_end_1",
        "label_end_5",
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


def test_label_end_columns_mark_the_closing_bar_of_each_label(data):
    table = compute_features(data, ["sma:5"], horizons=(1, 5))
    for symbol in data.symbols:
        ts_ns, _ = data.series(symbol, "close")
        stamps = [from_ns(t) for t in ts_ns]
        for h in (1, 5):
            ends = column_for(table, symbol, f"label_end_{h}")
            assert ends[:-h] == stamps[h:]
            assert ends[-h:] == [None] * h
            labels = column_for(table, symbol, f"fwd_ret_{h}")
            assert [e is None for e in ends] == [v is None for v in labels]


def test_label_end_lets_purged_kfold_work_without_a_manual_horizon(data):
    from vietquant.ml.cv import purged_kfold

    panel = compute_features(data, ["sma:5"], horizons=(1, 5), dropna=True)
    by_label_end = purged_kfold(panel, 4, label_end="label_end_5")
    by_horizon = purged_kfold(panel, 4, horizon=5)
    assert [(f.train, f.test) for f in by_label_end] == [(f.train, f.test) for f in by_horizon]
    assert all(f.purged > 0 for f in by_label_end[1:])
    # a purged training label never reaches the first test timestamp
    for fold in by_label_end[1:]:
        first_test = min(panel["ts"][i] for i in fold.test)
        before = [i for i in fold.train if panel["ts"][i] < first_test]
        assert all(panel["label_end_5"][i] < first_test for i in before)


def test_feature_columns_cannot_collide_with_label_end_names(data):
    with pytest.raises(ValueError, match="unique"):
        compute_features(data, [{"function": "sma", "window": 5, "name": "label_end_1"}])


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
    feature_cols = [
        c for c in base.columns if not c.startswith(("fwd_ret_", "label_end_")) and c != "ts"
    ]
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
    defaults |= {"vpin": "vpin:50000:5", "rolling_entropy": "rolling_entropy:12"}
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


def test_winsorize_by_time_ignores_other_dates_but_pooled_does_not():
    days = [datetime(2024, 1, d, tzinfo=UTC) for d in (1, 2)]
    ts = [d for d in days for _ in range(5)]
    base = [1.0, 2.0, 3.0, 4.0, 5.0] * 2
    table = Table({"ts": ts, "x": base})
    shocked = Table({"ts": ts, "x": [*base[:5], 0.0, 0.0, 0.0, 0.0, 0.0]})  # a calm day 2
    first_day = slice(0, 5)
    per_date_a = winsorize(table, "x", 0.0, 0.8, by="ts")["x"][first_day]
    per_date_b = winsorize(shocked, "x", 0.0, 0.8, by="ts")["x"][first_day]
    assert per_date_a == per_date_b  # the later date sets no threshold on the earlier one
    pooled_a = winsorize(table, "x", 0.0, 0.8)["x"][first_day]
    pooled_b = winsorize(shocked, "x", 0.0, 0.8)["x"][first_day]
    assert pooled_a != pooled_b  # the default pools time: day 2 moves day 1's clip level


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


def labelled_time_table(n=30, horizons=(1, 5)):
    table = make_time_table(n)
    cols = {c: list(table[c]) for c in table.columns}
    for h in horizons:
        cols[f"fwd_ret_{h}"] = [0.0] * len(table)
    return Table(cols)


def test_split_gap_defaults_to_the_largest_label_horizon():
    table = labelled_time_table(30, (1, 5, 21 // 3))
    train, test = train_test_split_time(table, test_size=5)
    stamps = sorted(set(table["ts"]))
    assert max(train["ts"]) == stamps[30 - 5 - 7 - 1]  # gap = max horizon = 7
    assert min(test["ts"]) == stamps[25]
    explicit, _ = train_test_split_time(table, test_size=5, gap=7)
    assert list(explicit["v"]) == list(train["v"])
    # no label column: no embargo is implied
    plain_train, _ = train_test_split_time(make_time_table(30), test_size=5)
    assert len(set(plain_train["ts"])) == 25


def halted_data(periods=90):
    """``make_bars`` with BBB suspended for 15 bars (timeline ordinals 30-44)."""
    bars = make_bars(periods)
    halted = set(sorted({b.ts_ns for b in bars})[30:45])
    return MarketData.from_bars([b for b in bars if not (b.symbol == "BBB" and b.ts_ns in halted)])


def own_label_ends(data, h):
    """Oracle from the raw bars: ``(symbol, ts)`` -> close time ``h`` of its own bars later."""
    ends = {}
    for symbol in data.symbols:
        stamps = [from_ns(t) for t in data.series(symbol, "close")[0]]
        for i, t in enumerate(stamps):
            ends[(symbol, t)] = stamps[i + h] if i + h < len(stamps) else None
    return ends


def without_label_ends(table):
    return Table({c: table[c] for c in table.columns if not c.startswith("label_end_")})


def test_split_drops_training_rows_whose_halted_label_reaches_the_test_period():
    data = halted_data()
    panel = compute_features(data, ["sma:5"], horizons=(1, 5))
    keys = list(zip(panel["symbol"], panel["ts"], strict=True))
    ends = {h: own_label_ends(data, h) for h in (1, 5)}
    for h in (1, 5):
        assert list(panel[f"label_end_{h}"]) == [ends[h][k] for k in keys]
    stamps = sorted(set(panel["ts"]))
    train, test = train_test_split_time(panel, test_size=50)  # gap defaults to 5 timestamps
    train_end, test_start = stamps[90 - 50 - 5 - 1], stamps[90 - 50]
    before_gap = [k for k in keys if k[1] <= train_end]
    expected = [
        k for k in before_gap if all(ends[h][k] is None or ends[h][k] < test_start for h in (1, 5))
    ]
    assert list(zip(train["symbol"], train["ts"], strict=True)) == expected
    # BBB's labels from just before its suspension end after it, past the 5-timestamp gap
    assert {k[0] for k in set(before_gap) - set(expected)} == {"BBB"}
    assert list(zip(test["symbol"], test["ts"], strict=True)) == [
        k for k in keys if k[1] >= test_start
    ]


def test_split_refuses_a_halted_symbol_without_label_end_columns():
    bare = without_label_ends(compute_features(halted_data(), ["sma:5"], horizons=(1, 5)))
    with pytest.raises(ValueError, match="'BBB' has no row at"):
        train_test_split_time(bare, test_size=50)
    with pytest.warns(UserWarning, match="'BBB' has no row at"):
        train, _ = train_test_split_time(bare, test_size=50, gap=5)
    assert len(set(train["ts"])) == 90 - 50 - 5  # an explicit gap is applied as given


def test_split_reads_a_generic_label_end_column_for_a_halted_symbol():
    panel = compute_features(halted_data(), ["sma:5"], horizons=(5,))
    generic = Table({("label_end" if c == "label_end_5" else c): panel[c] for c in panel.columns})
    rows = []
    for table in (panel, generic):
        train, test = train_test_split_time(table, test_size=50)
        rows.append([list(zip(t["symbol"], t["ts"], strict=True)) for t in (train, test)])
    assert rows[0] == rows[1]


def test_split_without_a_halt_is_unchanged_by_label_end_columns(data):
    panel = compute_features(data, ["sma:5"], horizons=(1, 5))
    rows = []
    for table in (panel, without_label_ends(panel)):
        train, test = train_test_split_time(table, test_size=20)
        rows.append([list(zip(t["symbol"], t["ts"], strict=True)) for t in (train, test)])
    assert rows[0] == rows[1]


def test_purged_kfold_on_a_halted_panel_purges_to_each_label_end():
    from vietquant.ml.cv import purged_kfold

    data = halted_data()
    panel = compute_features(data, ["sma:5"], horizons=(5,))
    ends = own_label_ends(data, 5)
    keys = list(zip(panel["symbol"], panel["ts"], strict=True))
    folds = purged_kfold(panel, 4, horizon=5)  # reads label_end_5
    for fold in folds:
        test = [(keys[j][1], ends[keys[j]]) for j in fold.test if ends[keys[j]] is not None]
        for i in fold.train:
            s, e = keys[i][1], ends[keys[i]]
            assert e is None or not any(s <= ej and sj <= e for sj, ej in test)
    with pytest.raises(ValueError, match="'BBB' has no row at"):
        purged_kfold(without_label_ends(panel), 4, horizon=5)


def test_split_warns_when_an_explicit_gap_is_below_the_label_horizon():
    table = labelled_time_table(30, (10,))
    with pytest.warns(UserWarning, match="overlap the test period"):
        train_test_split_time(table, test_size=5, gap=3)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        train_test_split_time(table, test_size=5, gap=10)
        train_test_split_time(table, test_size=5, gap=12)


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


# ------------------------------------------------------------------ regime features


def scaled(bar, k):
    return replace(bar, open=bar.open * k, high=bar.high * k, low=bar.low * k, close=bar.close * k)


def long_data(periods=420, symbols=("AAA", "BBB"), seed=5):
    return MarketData.from_bars(make_bars(periods, symbols, seed))


def test_regime_features_match_stats_functions():
    from vietquant import stats

    data = long_data()
    table = compute_features(
        data,
        [
            "efficiency_ratio:20",
            "adx:14",
            "variance_ratio:5:120",
            "hurst:100",
            "regression_slope:20",
            "regression_r2:20",
            "atr_pct:14",
        ],
        horizons=(1,),
    )
    assert table.columns[2:9] == (
        "efficiency_ratio_20",
        "adx_14",
        "variance_ratio_5_120",
        "hurst_100",
        "regression_slope_20",
        "regression_r2_20",
        "atr_pct_14",
    )
    close = [float(v) for v in data.series("AAA", "close")[1]]
    high = [float(v) for v in data.series("AAA", "high")[1]]
    low = [float(v) for v in data.series("AAA", "low")[1]]
    n = len(close)
    col = lambda name: list(column_for(table, "AAA", name))  # noqa: E731

    def same(actual, expected):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected, strict=True):
            assert (a is None) == (e is None) and (e is None or a == pytest.approx(e, rel=1e-9))

    same(col("efficiency_ratio_20"), stats.efficiency_ratio(close, 20))
    same(col("adx_14"), stats.adx(high, low, close, 14)[0])
    log_close = [math.log(c) for c in close]
    same(col("regression_slope_20"), stats.rolling_regression(log_close, 20)[0])
    same(col("regression_r2_20"), stats.rolling_regression(log_close, 20)[1])
    rets = [None] + [log_close[i] - log_close[i - 1] for i in range(1, n)]
    same(col("variance_ratio_5_120"), stats.variance_ratio(rets, 5, 120))
    same(col("hurst_100"), stats.rolling_hurst(rets, 100))
    atr = indicators.atr(high, low, close, 14)
    assert col("atr_pct_14")[20] == pytest.approx(atr[20] / close[20])
    assert col("efficiency_ratio_20")[:20] == [None] * 20
    assert col("hurst_100")[99] is None and col("hurst_100")[100] is not None


def test_regime_features_are_causal():
    base = long_data(300, ("AAA",))
    ts_ns, closes = base.series("AAA", "close")
    bars_a = make_bars(300, ("AAA",), 5)
    bars_b = [b if i < 200 else scaled(b, 3) for i, b in enumerate(bars_a)]
    specs = ["efficiency_ratio:20", "hurst:100", "variance_ratio:5:100", "regression_r2:20"]
    a = compute_features(MarketData.from_bars(bars_a), specs, horizons=(1,))
    b = compute_features(MarketData.from_bars(bars_b), specs, horizons=(1,))
    assert len(ts_ns) == len(closes) == 300
    for name in a.columns[2:6]:
        assert a[name][:200] == b[name][:200]


def test_garch_vol_feature_is_expanding_and_causal():
    bars = make_bars(330, ("AAA",), 9)
    changed = [b if i < 290 else scaled(b, 2) for i, b in enumerate(bars)]
    spec = "garch_vol:252:250"
    a = compute_features(MarketData.from_bars(bars), [spec], horizons=(1,))
    b = compute_features(MarketData.from_bars(changed), [spec], horizons=(1,))
    values = a["garch_vol_252_250"]
    assert values[:250] == (None,) * 250 and all(v is not None and v > 0 for v in values[250:])
    assert values[:290] == b["garch_vol_252_250"][:290]  # a later shock changes nothing earlier
    assert values[290] != b["garch_vol_252_250"][290]  # the shock bar itself moves


def test_percentile_rank_spec_forms_names_and_values():
    data = long_data(120, ("AAA",))
    spec = FeatureSpec.parse("percentile_rank:efficiency_ratio:20:30")
    assert spec.name == "percentile_rank_efficiency_ratio_20_30"
    assert (
        FeatureSpec.parse(
            {"function": "percentile_rank", "feature": "efficiency_ratio:20", "window": 30}
        )
        == spec
    )
    assert FeatureSpec.parse("percentile_rank:atr:3:5").columns == ("percentile_rank_atr_3_5",)
    table = compute_features(data, [spec, "efficiency_ratio:20"], horizons=(1,))
    ranks = table[spec.name]
    base = table["efficiency_ratio_20"]
    from vietquant.stats import rolling_percentile_rank

    assert list(ranks) == rolling_percentile_rank(list(base), 30)
    assert ranks[20] is None and ranks[20 + 29] is not None
    assert all(0 < r <= 1 for r in ranks if r is not None)


@pytest.mark.parametrize(
    "spec",
    [
        "percentile_rank:efficiency_ratio",
        "percentile_rank:efficiency_ratio:20:x",
        "percentile_rank:efficiency_ratio:20:0",
        "percentile_rank:macd:5",
        "percentile_rank:percentile_rank:efficiency_ratio:20:30:30",
        "percentile_rank:nope:20:30",
        {"function": "percentile_rank", "feature": "sma:5"},
        {"function": "percentile_rank", "feature": "sma:5", "window": 3, "extra": 1},
        "efficiency_ratio:20:1",
        "variance_ratio:1",
        "regression_r2:2",
        "garch_vol:0",
    ],
)
def test_bad_regime_feature_specs_rejected(spec):
    data = long_data(60, ("AAA",))
    with pytest.raises(ValueError):
        compute_features(data, [spec], horizons=(1,))


def _gap(open_, close, scale=1.0):
    return [scale * (c - o) for o, c in zip(open_, close, strict=True)]


def test_features_slot_lists_the_builtin_table(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    registry = layers.slot("features")
    assert registry is panel_module.features
    assert set(registry.names()) == set(panel_module._REGISTRY) == set(feature_names())
    assert feature_names()[:3] == ("returns", "log_returns", "sma")
    assert {"rsi", "macd", "supertrend", "vpin", "rolling_entropy"} <= set(registry.names())


def test_plugged_feature_is_computed_like_a_builtin(data, monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.plug("features", "open_close_gap", Feature(_gap, ("open", "close")))
    try:
        assert feature_names()[-1] == "open_close_gap"
        table = compute_features(data, ["open_close_gap:2", "rsi:14"], horizons=(1,))
        opens = [float(x) for x in data.series("BBB", "open")[1]]
        closes = [float(x) for x in data.series("BBB", "close")[1]]
        assert column_for(table, "BBB", "open_close_gap_2") == _gap(opens, closes, 2)
        ranked = compute_features(data, ["percentile_rank:open_close_gap:10"], horizons=(1,))
        assert "percentile_rank_open_close_gap_10" in ranked.columns
        with pytest.raises(ValueError, match="unknown parameter"):
            FeatureSpec("open_close_gap", {"window": 3})
    finally:
        layers.unplug("features", "open_close_gap")
    with pytest.raises(ValueError, match="unknown feature"):
        compute_features(data, ["open_close_gap"], horizons=(1,))


def test_switched_off_feature_is_refused_until_enabled(data, monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.disable("features", "rsi")
    try:
        assert "rsi" not in feature_names()
        with pytest.raises(ValueError, match="switched off"):
            compute_features(data, ["rsi:14"], horizons=(1,))
        with pytest.raises(ValueError, match="switched off"):
            FeatureSpec("rsi", {"window": 14})
    finally:
        layers.enable("features", "rsi")
    assert "rsi_14" in compute_features(data, ["rsi:14"], horizons=(1,)).columns


@pytest.mark.parametrize(
    "value",
    [_gap, (_gap, ("open", "close"), ()), Feature(_gap, ("bid",)), Feature(_gap, ())],
    ids=["bare-callable", "plain-tuple", "unknown-input", "no-input"],
)
def test_features_slot_refuses_objects_that_are_not_features(value, monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    with pytest.raises(PluginError, match="is not a vietquant.features.panel.Feature"):
        layers.plug("features", "bad_feature", value)
    assert "bad_feature" not in feature_names()
    with pytest.raises(PluginError, match="already defined"):
        layers.plug("features", "rsi", Feature(_gap, ("open", "close")))
