from __future__ import annotations

from datetime import UTC, datetime

import pytest

from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.features import FeatureSpec, compute_features, feature_names, patterns, ta

START = datetime(2024, 1, 1, tzinfo=UTC)


def market(periods):
    _, bars = synthetic_universe(("AAA", "BBB"), start=START, periods=periods, seed=21)
    return MarketData.from_bars(bars)


def column(table, symbol, name):
    return [v for s, v in zip(table["symbol"], table[name], strict=True) if s == symbol]


def floats(data, symbol, field):
    return [float(x) for x in data.series(symbol, field)[1]]


def test_new_indicators_are_registered_and_named_like_the_old_ones():
    names = feature_names()
    for expected in (
        "psar",
        "ichimoku",
        "cci",
        "mfi",
        "kama",
        "supertrend",
        "pivot_points",
        "ht_dcperiod",
    ):
        assert expected in names
    assert sum(n.startswith("cdl_") for n in names) == len(patterns.PATTERNS) >= 30
    spec = FeatureSpec.parse("cci:14")
    assert spec.name == "cci_14" and spec.columns == ("cci_14",)
    assert FeatureSpec.parse("aroon:10").columns == ("aroon_10_up", "aroon_10_down")
    assert (
        FeatureSpec.parse({"function": "pivot_points", "kind": "fibonacci"}).columns[0]
        == "pivot_points_fibonacci_pp"
    )
    with pytest.raises(ValueError):
        FeatureSpec("cci", {"periods": 3})


def test_panel_columns_equal_direct_calls_and_are_causal():
    data = market(160)
    specs = [
        "cci:14",
        "mfi:10",
        "williams_r:9",
        "kama:10",
        "t3:5",
        "supertrend:7",
        "psar",
        "ichimoku",
        "vortex:10",
        "donchian:10",
        "cdl_engulfing",
        "cdl_doji",
    ]
    table = compute_features(data, specs, horizons=(1,))
    h, low, c, v = (floats(data, "BBB", f) for f in ("high", "low", "close", "volume"))
    o = floats(data, "BBB", "open")
    assert column(table, "BBB", "cci_14") == ta.cci(h, low, c, 14)
    assert column(table, "BBB", "mfi_10") == ta.mfi(h, low, c, v, 10)
    assert column(table, "BBB", "williams_r_9") == ta.williams_r(h, low, c, 9)
    assert column(table, "BBB", "supertrend_7_direction") == ta.supertrend(h, low, c, 7)[1]
    assert column(table, "BBB", "psar_sar") == ta.psar(h, low)[0]
    assert column(table, "BBB", "ichimoku_senkou_b") == ta.ichimoku(h, low, c)[3]
    assert column(table, "BBB", "vortex_10_minus") == ta.vortex(h, low, c, 10)[1]
    assert column(table, "BBB", "donchian_10_middle") == ta.donchian(h, low, 10)[1]
    assert column(table, "BBB", "cdl_engulfing") == patterns.cdl_engulfing(o, h, low, c)
    # truncating the future leaves every feature column unchanged
    short = compute_features(market(120), specs, horizons=(1,))
    feature_cols = [
        col for col in table.columns if col not in ("symbol", "ts", "fwd_ret_1", "label_end_1")
    ]
    for col in feature_cols:
        assert column(table, "AAA", col)[:120] == column(short, "AAA", col), col


def test_microstructure_and_entropy_features_are_registered_and_causal():
    specs = [
        "roll_spread:10",
        "corwin_schultz",
        "becker_parkinson_vol:10",
        "kyle_lambda_bars:10",
        "amihud_lambda:10",
        "hasbrouck_lambda:10",
        {"function": "vpin", "bucket_volume": 50000.0, "window": 5},
        {"function": "rolling_entropy", "window": 12},
    ]
    long = compute_features(market(160), specs, horizons=(1,))
    short = compute_features(market(120), specs, horizons=(1,))
    cols = [c for c in long.columns if c not in ("symbol", "ts", "fwd_ret_1", "label_end_1")]
    assert len(cols) == len(specs)
    for col in cols:
        got = column(long, "AAA", col)
        assert any(v is not None for v in got), col
        assert got[:120] == column(short, "AAA", col), col
