"""The expression engine: operators against pandas / closed forms, parser rejections, causality,
and agreement of the NumPy evaluator with the stdlib one."""

from __future__ import annotations

import math
import statistics
from datetime import UTC, datetime

import pytest

from vietquant import layers
from vietquant.core.domain import to_ns
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.features import expr as expr_module
from vietquant.features.expr import (
    EvalContext,
    ExprError,
    compile_expr,
    compile_label,
    custom_op,
    evaluate_many,
    list_ops,
    register_op,
    unregister_op,
)
from vietquant.plugins import PluginError
from vietquant.tables import Table

SYMS = ["AAA", "BBB", "CCC", "DDD"]


@pytest.fixture(scope="module")
def data() -> MarketData:
    _, bars = synthetic_universe(SYMS, start=datetime(2024, 1, 2, tzinfo=UTC), periods=140, seed=11)
    return MarketData.from_bars(bars)


def series(text: str, data: MarketData, symbol: str = "AAA", **kw) -> list[float]:
    table = compile_expr(text).evaluate(data, [symbol], engine=kw.pop("engine", "python"), **kw)
    return [math.nan if v is None else v for v in table["value"]]


def close(data: MarketData, symbol: str = "AAA", field: str = "close") -> list[float]:
    return [float(x) for x in data.series(symbol, field)[1]]


def same(a: list[float], b: list[float], tol: float = 1e-11) -> None:
    assert len(a) == len(b)
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if math.isnan(x) or math.isnan(y):
            assert math.isnan(x) and math.isnan(y), (i, x, y)
        else:
            assert abs(x - y) <= tol * (1 + abs(y)), (i, x, y)


# ------------------------------------------------------------------ against pandas
@pytest.mark.parametrize(
    ("text", "attr", "kwargs"),
    [
        ("Mean($close, 7)", "mean", {}),
        ("Sum($close, 7)", "sum", {}),
        ("Std($close, 7)", "std", {}),
        ("Var($close, 7)", "var", {}),
        ("Max($close, 7)", "max", {}),
        ("Min($close, 7)", "min", {}),
        ("Med($close, 7)", "median", {}),
        ("Skew($close, 9)", "skew", {}),
        ("Kurt($close, 9)", "kurt", {}),
        ("Count($close, 7)", "count", {}),
        ("Quantile($close, 11, 0.3)", "quantile", {"q": 0.3}),
    ],
)
def test_rolling_ops_match_pandas(data, text, attr, kwargs):
    pd = pytest.importorskip("pandas")
    x = pd.Series(close(data))
    w = int(text.split(",")[1].split(")")[0])
    ref = getattr(x.rolling(w, min_periods=1), attr)(**kwargs)
    same(series(text, data), ref.tolist(), 1e-9)  # pandas' online skew/kurt drift ~1e-11


def test_expanding_window_is_zero(data):
    pd = pytest.importorskip("pandas")
    x = pd.Series(close(data))
    same(series("Mean($close, 0)", data), x.expanding(min_periods=1).mean().tolist())
    same(series("Std($close, 0)", data), x.expanding(min_periods=1).std().tolist())


def test_corr_cov_match_pandas(data):
    pd = pytest.importorskip("pandas")
    c, v = pd.Series(close(data)), pd.Series(close(data, field="volume"))
    same(series("Cov($close, $volume, 12)", data), c.rolling(12, min_periods=1).cov(v).tolist())
    got = series("Corr($close, $volume, 12)", data)
    ref = c.rolling(12, min_periods=1).corr(v)
    sd = c.rolling(12, min_periods=1).std()
    sv = v.rolling(12, min_periods=1).std()
    for g, r, a, b in zip(got, ref, sd, sv, strict=True):
        if (not math.isnan(a) and a <= 2e-5) or (not math.isnan(b) and b <= 2e-5):
            assert math.isnan(g)  # Qlib's flat-input guard
        elif math.isnan(r):
            assert math.isnan(g)
        else:
            assert g == pytest.approx(r, abs=1e-10)


def test_ema_matches_pandas_ewm(data):
    pd = pytest.importorskip("pandas")
    x = pd.Series(close(data))
    same(series("EMA($close, 10)", data), x.ewm(span=10, min_periods=1).mean().tolist())
    same(series("EMA($close, 0.2)", data), x.ewm(alpha=0.2, min_periods=1).mean().tolist())


# ------------------------------------------------------------------ closed forms
def test_closed_forms(data):
    c = close(data)
    w = 8
    mean = series(f"Mean($close, {w})", data)
    std = series(f"Std($close, {w})", data)
    slope = series(f"Slope($close, {w})", data)
    resi = series(f"Resi($close, {w})", data)
    rsq = series(f"Rsquare($close, {w})", data)
    rank = series(f"Rank($close, {w})", data)
    imax = series(f"IdxMax($close, {w})", data)
    imin = series(f"IdxMin($close, {w})", data)
    mad = series(f"Mad($close, {w})", data)
    wma = series(f"WMA($close, {w})", data)
    delta = series("Delta($close, 3)", data)
    for i in range(w - 1, len(c)):
        win = c[i - w + 1 : i + 1]
        assert mean[i] == pytest.approx(statistics.fmean(win), rel=1e-12)
        assert std[i] == pytest.approx(statistics.stdev(win), rel=1e-11)
        lr = statistics.linear_regression(range(w), win)
        assert slope[i] == pytest.approx(lr.slope, rel=1e-9, abs=1e-12)
        assert resi[i] == pytest.approx(win[-1] - (lr.intercept + lr.slope * (w - 1)), abs=1e-9)
        r = statistics.correlation(range(w), win) ** 2
        if statistics.stdev(win) > 2e-5:
            assert rsq[i] == pytest.approx(r, rel=1e-9)
        else:
            assert math.isnan(rsq[i])
        less = sum(v < win[-1] for v in win)
        equal = sum(v == win[-1] for v in win)
        assert rank[i] == pytest.approx((less + (equal + 1) / 2) / w)
        assert imax[i] == win.index(max(win)) + 1
        assert imin[i] == win.index(min(win)) + 1
        m = statistics.fmean(win)
        assert mad[i] == pytest.approx(statistics.fmean(abs(v - m) for v in win), rel=1e-11)
        assert wma[i] == pytest.approx(
            sum((k + 1) * v for k, v in enumerate(win)) / (w * (w + 1) / 2), rel=1e-12
        )
        assert delta[i] == pytest.approx(c[i] - c[i - 3], abs=1e-12)


def test_elementwise_semantics(data):
    c = close(data)
    o = close(data, field="open")
    same(
        series("($close - $open) / ($high - $low + 1e-12)", data),
        [
            (a - b) / (h - lo + 1e-12)
            for a, b, h, lo in zip(
                c, o, close(data, field="high"), close(data, field="low"), strict=True
            )
        ],
    )
    same(
        series("Greater($open, $close) - Less($open, $close)", data),
        [abs(a - b) for a, b in zip(c, o, strict=True)],
    )
    same(
        series("If($close > $open, 1, -1)", data),
        [1.0 if a > b else -1.0 for a, b in zip(c, o, strict=True)],
    )
    same(series("-$close ** 2", data), [-(a**2) for a in c])
    same(series("Power($close, 0.5)", data), [math.sqrt(a) for a in c])
    same(series("Abs(Sign(-$close))", data), [1.0] * len(c))
    got = series("($close > $open) & ~($high < $low) | ($close < 0)", data)
    assert set(got) <= {0.0, 1.0}
    assert series("$close > $open & $high > $low", data) == series(
        "($close>$open)&($high>$low)", data
    )
    mask = series("Mask($close, $close > $open)", data)
    assert all(math.isnan(m) == (a <= b) for m, a, b in zip(mask, c, o, strict=True))


def test_ieee_division_and_log():
    table = Table(
        {
            "symbol": ["X"] * 4,
            "ts": [datetime(2024, 1, d, tzinfo=UTC) for d in range(1, 5)],
            "close": [1.0, 0.0, -1.0, 2.0],
        }
    )
    out = compile_expr("1 / $close").evaluate(table, engine="python")["value"]
    assert out[0] == 1.0 and out[1] == math.inf and out[2] == -1.0
    lg = compile_expr("Log($close)").evaluate(table, engine="python")["value"]
    assert lg[1] == -math.inf and lg[2] is None  # log of a negative is NaN -> None


# ------------------------------------------------------------------ labels / causality
def test_future_reference_rules(data):
    with pytest.raises(ExprError, match="future"):
        compile_expr("Ref($close, -2) / $close")
    label = compile_label("Ref($close, -2) / Ref($close, -1) - 1")
    assert label.lookahead == 2 and label.is_label and compile_expr("Ref($close,3)").lookahead == 0
    got = [math.nan if v is None else v for v in label.evaluate(data, ["AAA"])["value"]]
    c = close(data)
    assert got[5] == pytest.approx(c[7] / c[6] - 1)
    assert math.isnan(got[-1]) and math.isnan(got[-2])


@pytest.mark.parametrize(
    "text",
    [
        "Mean($close, 5) / Std($close, 20)",
        "Corr($close, $volume, 10) * Rank($close, 15)",
        "EMA($close, 12) - WMA($close, 6)",
        "Slope($close, 9) + Resi($close, 9) - Skew($volume, 8)",
        "CSRank(Mean($close, 5) / $close) + CSZScore($volume)",
        "Sum(Greater($close - Ref($close, 1), 0), 10)",
        "Mean($close, 0) - Kurt($close, 12)",
    ],
)
def test_truncating_the_future_never_changes_a_feature(data, text):
    expr = compile_expr(text)
    full = expr.evaluate(data, engine="python")
    cut = data.timeline[70]
    part = expr.evaluate(data.between(data.timeline[0], cut), engine="python")
    n = len(part)
    rows = [r for r in full.rows() if to_ns(r["ts"]) <= cut]
    assert n == len(rows)
    for a, b in zip(part.rows(), rows, strict=True):
        assert a == b


def test_lookback_and_hash():
    e = compile_expr("Mean(Ref($close, 5), 10) / Std($close, 20)")
    assert e.lookback == 19  # max(5 + 9, 20 - 1)
    assert compile_expr("EMA($close, 5)").lookback == math.inf
    assert compile_expr("Mean($close, 0)").lookback == math.inf
    a = compile_expr("Mean($close,5)/Mean($close,20)")
    b = compile_expr("Div( Mean($close, 5.0) , Mean($close,20) )")
    assert a.hash() == b.hash() and str(a) == "Div(Mean($close,5),Mean($close,20))"
    assert compile_expr(str(a)).hash() == a.hash()
    assert a.hash() != compile_expr("Mean($close,5)/Mean($close,21)").hash()
    assert a.hash() != compile_label("Mean($close,5)/Mean($close,20)").hash()


# ------------------------------------------------------------------ rejections
@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("$clsoe + 1", r"unknown field.*\$close"),
        ("$nope", "unknown field"),
        ("$close.shift(1)", "unexpected character"),
        ("close + 1", "not a field"),
        ("Meen($close, 5)", "did you mean Mean"),
        ("Mean($close)", "takes"),
        ("Mean($close, 5, 6)", "takes"),
        ("Mean($close, 2.5)", "integer"),
        ("Mean($close, -3)", ">= 0"),
        ("Mean($close, $open)", "numeric literal"),
        ("Skew($close, 2)", ">= 3"),
        ("Kurt($close, 3)", ">= 4"),
        ("Delta($close, 0)", ">= 1"),
        ("Quantile($close, 5, 1.5)", "quantile"),
        ("Ref($close, 1.5)", "integer"),
        ("($close + 1", "expected"),
        ("$close $open", "unexpected"),
        ("1 < $close < 3", "chained"),
        ("$close = 1", "unexpected character"),
        ("CSRank($close, 5)", "string"),
        ('Mean("a", 5)', "not an expression"),
        ("", "non-empty"),
    ],
)
def test_parser_rejects(text, match):
    with pytest.raises(ExprError, match=match):
        compile_expr(text)


def test_evaluation_errors(data):
    with pytest.raises(ValueError, match="vwap"):
        compile_expr("$vwap").evaluate(data)
    with pytest.raises(ValueError, match="factor"):
        compile_expr("$factor", fields=("close", "factor")).evaluate(data)
    with pytest.raises(ValueError, match="unknown symbols"):
        compile_expr("$close").evaluate(data, ["ZZZ"])
    with pytest.raises(ValueError, match="group"):
        compile_expr('CSNeutralize($close, "sector")').evaluate(data)
    with pytest.raises(ExprError):
        compile_expr("CSNeutralize($close)")
    with pytest.raises(ValueError, match="engine"):
        compile_expr("$close").evaluate(data, engine="gpu")


def test_vwap_sources(data):
    typical = series("$vwap", data, vwap="typical")
    c, h, lo = close(data), close(data, field="high"), close(data, field="low")
    same(typical, [(a + b + d) / 3 for a, b, d in zip(h, lo, c, strict=True)])
    stamps = data.series("AAA", "close")[0]
    mapping = {"AAA": {stamps[0]: 12.5, stamps[3]: 13.0}}
    got = series("$vwap", data, vwap=mapping)
    assert got[0] == 12.5 and got[3] == 13.0 and math.isnan(got[1])
    fac = compile_expr("$factor * 2", fields=("close", "factor")).evaluate(
        data, ["AAA"], factor={"AAA": {stamps[1]: 2.0}}
    )["value"]
    assert fac[1] == 4.0 and fac[0] is None


# ------------------------------------------------------------------ cross-sectional
def test_cross_sectional_ops_and_groups(data):
    tab = compile_expr("CSRank($close)").evaluate(data, engine="python")
    by_ts: dict[object, list[float]] = {}
    for r in tab.rows():
        by_ts.setdefault(r["ts"], []).append(r["value"])
    for vals in by_ts.values():
        assert sorted(vals) == [i / len(vals) for i in range(1, len(vals) + 1)]
    desc = compile_expr("CSRankDesc($close)").evaluate(data, engine="python")
    top = [r for r in desc.rows() if r["value"] == 1.0]
    assert len(top) == len(by_ts)

    z = compile_expr("CSZScore($close)").evaluate(data, engine="python")
    ts0 = next(iter(by_ts))
    vals = [r["value"] for r in z.rows() if r["ts"] == ts0]
    assert statistics.fmean(vals) == pytest.approx(0, abs=1e-12)
    assert statistics.stdev(vals) == pytest.approx(1.0)

    groups = {"sector": {"AAA": "x", "BBB": "x", "CCC": "y", "DDD": "y"}}
    neut = compile_expr('CSNeutralize($close, "sector")').evaluate(data, groups=groups)
    for label in ("x", "y"):
        members = [s for s, g in groups["sector"].items() if g == label]
        vals = [r["value"] for r in neut.rows() if r["ts"] == ts0 and r["symbol"] in members]
        assert sum(vals) == pytest.approx(0, abs=1e-9)
    ranked = compile_expr('CSRank($close, "sector")').evaluate(data, groups=groups)
    assert {r["value"] for r in ranked.rows() if r["ts"] == ts0} == {0.5, 1.0}


def test_eligible_mask_excludes_names_from_cross_section(data):
    n = len(data.series("AAA", "close")[0])
    eligible = {s: [s != "DDD"] * n for s in SYMS}
    tab = compile_expr("CSRankDesc($close)").evaluate(data, eligible=eligible, engine="python")
    ts0 = tab["ts"][0]
    rows = {r["symbol"]: r["value"] for r in tab.rows() if r["ts"] == ts0}
    assert rows["DDD"] is None and sorted(v for v in rows.values() if v) == [1.0, 2.0, 3.0]


# ------------------------------------------------------------------ engines agree
ENGINE_CASES = [
    "Mean($close, 5)", "Sum($volume, 7) / Std($close, 6)", "Var($close, 9)", "Skew($close, 10)",
    "Kurt($close, 12)", "Max($high, 6) - Min($low, 6)", "Med($close, 8)", "Mad($close, 8)",
    "Count($close, 5)", "Quantile($close, 9, 0.8)", "WMA($close, 7)", "EMA($close, 9)",
    "EMA($close, 0)", "IdxMax($high, 9)", "IdxMin($low, 9)", "Rank($close, 10)",
    "Slope($close, 7)", "Rsquare($close, 7)", "Resi($close, 7)", "Corr($close, $volume, 10)",
    "Cov($close, $open, 10)", "Delta($close, 4) / Ref($close, 2)", "Mean($close, 0)",
    "Log($volume + 1) ** 2 - Abs(Sign($close - $open))",
    "If($close > Ref($close, 1), 1, Mean($close, 3))",
    "Greater($open, $close) + Less($high, $low)", "Mean($close > Ref($close, 1), 8)",
    "CSRank(Mean($close, 4)) - CSZScore($volume)",
    "Corr($close / Ref($close, 1), Log($volume / Ref($volume, 1) + 1), 12)",
    "Rsquare($close, 0)", "Std($close, 1)", "Mean($close, 500)",
]  # fmt: skip


@pytest.mark.parametrize("text", ENGINE_CASES)
def test_numpy_engine_equals_stdlib(data, text):
    pytest.importorskip("numpy")
    expr = compile_expr(text)
    a = expr.evaluate_panel(data, engine="python").values
    b = expr.evaluate_panel(data, engine="numpy").values
    for x, y in zip(a, b, strict=True):
        same(list(x), list(y), 1e-12)


def test_numpy_engine_handles_missing_and_infinite_values():
    pytest.importorskip("numpy")
    nan, inf = math.nan, math.inf
    vals = [1.0, nan, 3.0, inf, 5.0, 2.0, -inf, 4.0, nan, nan, 7.0, 1.0, 2.0]
    t = Table(
        {
            "symbol": ["X"] * len(vals),
            "ts": [datetime(2024, 1, 1 + i, tzinfo=UTC) for i in range(len(vals))],
            "close": vals,
            "open": [v * 2 for v in vals[::-1]],
        }
    )
    for text in [
        "Mean($close, 4)", "Std($close, 5)", "Skew($close, 5)", "Kurt($close, 6)", "Max($close, 3)",
        "IdxMax($close, 5)", "Rank($close, 5)", "Slope($close, 5)", "Resi($close, 5)",
        "Corr($close, $open, 6)", "Quantile($close, 6, 0.5)", "WMA($close, 5)", "Count($close, 4)",
    ]:  # fmt: skip
        e = compile_expr(text)
        same(
            list(e.evaluate_panel(t, engine="python").values[0]),
            list(e.evaluate_panel(t, engine="numpy").values[0]),
            1e-12,
        )
    # NaN and inf are skipped, not propagated
    got = list(compile_expr("Mean($close, 4)").evaluate_panel(t, engine="python").values[0])
    assert got[3] == pytest.approx((1 + 3) / 2) and got[1] == 1.0


@pytest.mark.parametrize("engine", ["python", "numpy"])
def test_regressions_keep_the_position_of_a_missing_bar(engine):
    if engine == "numpy":
        pytest.importorskip("numpy")
    # Golden values from Qlib's own algorithm (qlib/data/_libs/rolling.pyx and expanding.pyx,
    # ported line by line): a missing value keeps its slot in the window.  On 1, 3, NaN, 2, 6 the
    # finite points sit at x = 0, 1, 3, 4: slope 9 / 10, R^2 = 81 / 140, the last residual
    # 6 - (3 + 0.9 * 2) = 1.2.  Renumbering the four values 0..3 would give 1.4, 0.7, 0.9.
    vals = [1.0, 3.0, None, 2.0, 6.0]
    t = Table(
        {
            "symbol": ["X"] * 5,
            "ts": [datetime(2024, 1, 1 + i, tzinfo=UTC) for i in range(5)],
            "close": vals,
        }
    )

    def values(text: str) -> list[float]:
        return list(compile_expr(text).evaluate_panel(t, engine=engine).values[0])

    for n in (5, 0):
        assert values(f"Slope($close, {n})")[-1] == pytest.approx(0.9, rel=1e-12)
        assert values(f"Rsquare($close, {n})")[-1] == pytest.approx(81 / 140, rel=1e-12)
        assert values(f"Resi($close, {n})")[-1] == pytest.approx(1.2, rel=1e-12)
    # window 3 on bars 1..3 = (3, NaN, 2): x = 0, 2, slope -0.5, residual 0 (Qlib's values)
    assert values("Slope($close, 3)")[3] == pytest.approx(-0.5, rel=1e-12)
    assert values("Resi($close, 3)")[3] == pytest.approx(0.0, abs=1e-12)


def test_numpy_missing_raises_named_extra(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "numpy":
            raise ModuleNotFoundError("no numpy", name="numpy")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(ModuleNotFoundError, match=r"vietquant\[fast\]"):
        EvalContext(
            Table({"symbol": ["A"], "ts": [datetime(2024, 1, 1, tzinfo=UTC)], "close": [1.0]}),
            engine="numpy",
        )


# ------------------------------------------------------------------ extras
def test_table_input_and_many(data):
    wide = evaluate_many({"a": "Mean($close, 3)", "b": "$close / $open"}, data, engine="python")
    assert wide.columns == ("symbol", "ts", "a", "b")
    one = compile_expr("Mean($close, 3)").evaluate(data, engine="python")
    assert list(one["value"]) == list(wide["a"])
    # a Table with symbol / ts / field columns evaluates like MarketData
    rows = {c: [] for c in ("symbol", "ts", "open", "high", "low", "close", "volume")}
    for s in SYMS:
        for bar in data.rows(s):
            rows["symbol"].append(s)
            rows["ts"].append(datetime.fromtimestamp(bar.ts_ns / 1e9, UTC))
            for f in ("open", "high", "low", "close", "volume"):
                rows[f].append(float(getattr(bar, f)))
    via_table = compile_expr("Mean($close, 3)").evaluate(Table(rows), engine="python")
    assert list(via_table["value"]) == list(wide["a"])
    with pytest.raises(ValueError, match="empty"):
        evaluate_many({}, data)
    with pytest.raises(ValueError, match="symbol"):
        evaluate_many({"symbol": "$close"}, data)


def test_register_op(data):
    register_op("Sq", lambda x: x * x, version="1")
    register_op("Rng", lambda v: max(v) - min(v), window=None)
    register_op("Mid3", lambda v: sum(v) / len(v), window=3)
    try:
        c = close(data)
        same(series("Sq($close)", data), [x * x for x in c])
        got = series("Rng($close, 5)", data)
        assert got[10] == pytest.approx(max(c[6:11]) - min(c[6:11]))
        assert series("Mid3($close)", data)[7] == pytest.approx(sum(c[5:8]) / 3)
        assert compile_expr("Rng($close, 5)").lookback == 4
        v1 = compile_expr("Sq($close)").hash()
        unregister_op("Sq")
        register_op("Sq", lambda x: x, version="2")
        assert compile_expr("Sq($close)").hash() != v1
        with pytest.raises(ExprError, match="already exists"):
            register_op("Sq", abs)
        with pytest.raises(ExprError, match="already exists"):
            register_op("Mean", abs)
        pytest.importorskip("numpy")
        a = compile_expr("Sq($close) + Mid3($close)").evaluate_panel(data, engine="numpy").values
        b = compile_expr("Sq($close) + Mid3($close)").evaluate_panel(data, engine="python").values
        assert a == b
    finally:
        for name in ("Sq", "Rng", "Mid3"):
            unregister_op(name)
    with pytest.raises(ExprError, match="unknown operator"):
        compile_expr("Sq($close)")


def test_expr_operators_slot_lists_the_builtin_operators(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    registry = layers.slot("expr_operators")
    assert registry is expr_module.operators
    assert registry.names() == sorted(expr_module._BUILTIN) == list(list_ops())
    assert len(registry.names()) == 51
    assert {"Mean", "EMA", "Corr", "CSRank", "If", "WMA"} <= set(registry.names())


def test_plugged_operator_evaluates_inside_an_expression(data, monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.plug("expr_operators", "Spread", custom_op("Spread", lambda a, b: a - b, arity=2))
    try:
        assert "Spread" in list_ops()
        high, low = close(data, field="high"), close(data, field="low")
        same(series("Spread($high, $low)", data), [h - lo for h, lo in zip(high, low, strict=True)])
        same(series("Mean(Spread($high, $low), 3)", data), series("Mean($high - $low, 3)", data))
        with pytest.raises(ExprError, match="already exists"):
            register_op("Spread", abs)
        with pytest.raises(ExprError, match="takes"):
            compile_expr("Spread($high)")
    finally:
        layers.unplug("expr_operators", "Spread")
    with pytest.raises(ExprError, match="unknown operator"):
        compile_expr("Spread($high, $low)")


def test_register_op_and_the_slot_share_one_table(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    register_op("Twice", lambda x: 2 * x)
    try:
        assert "Twice" in layers.slot("expr_operators").names()
        with pytest.raises(PluginError, match="already defined"):
            layers.plug("expr_operators", "Twice", custom_op("Twice", abs))
    finally:
        unregister_op("Twice")
    assert "Twice" not in list_ops()
    with pytest.raises(ExprError, match="not a registered custom operator"):
        unregister_op("Mean")


def test_switched_off_operator_is_refused_until_enabled(data, monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    compiled = compile_expr("Mean($close, 5)")
    layers.disable("expr_operators", "Mean")
    try:
        assert "Mean" not in list_ops()
        with pytest.raises(ExprError, match="switched off"):
            compile_expr("Mean($close, 5)")
        with pytest.raises(ExprError, match="switched off"):
            compiled.evaluate(data, ["AAA"], engine="python")
        assert series("Sum($close, 5)", data)[10] == pytest.approx(sum(close(data)[6:11]))
    finally:
        layers.enable("expr_operators", "Mean")
    assert series("Mean($close, 5)", data)[10] == pytest.approx(sum(close(data)[6:11]) / 5)


def test_expr_operators_slot_refuses_objects_that_are_not_custom_operators(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    for value in (abs, "Mean", expr_module._BUILTIN["Mean"]):
        with pytest.raises(PluginError, match="is not the result of"):
            layers.plug("expr_operators", "Wrong", value)
    with pytest.raises(PluginError, match="names must match"):
        layers.plug("expr_operators", "not-a-name", custom_op("X", abs))
    assert "Wrong" not in list_ops()
