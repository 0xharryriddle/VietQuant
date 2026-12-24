"""Macro data inside backtests and research: no look-ahead, risk-free series, report currency,
the macro_filter strategy and the growth / inflation quadrants."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path

import pytest

from vietquant import analytics as va
from vietquant import lab
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.strategy import BuyAndHold, Strategy
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.provenance import Citation
from vietquant.lab.config import _analysis
from vietquant.lab.macro import _report_currency
from vietquant.macro.backtest import MacroFeed, MacroFilterStrategy
from vietquant.macro.model import FetchResult, MacroError, MacroPoint, SeriesMeta
from vietquant.macro.regime import QUADRANTS, macro_quadrants, quadrant_labels
from vietquant.macro.store import MacroStore


def utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def put(
    store: MacroStore, code: str, frequency: str, points: list[MacroPoint], **meta: object
) -> None:
    citation = Citation("fake", "/x", {}, utc(2026, 1, 1), "0" * 64)
    result = FetchResult(SeriesMeta("fake", code, code, frequency, **meta), tuple(points), citation)  # type: ignore[arg-type]
    store.ingest(result, fetched_at=utc(2030, 1, 1))


def vint(period: str, value: str, at: datetime) -> MacroPoint:
    return MacroPoint(period, D(value), at, "vintage")


DAY0 = utc(2024, 1, 1)


def daily(values: list[str]) -> list[MacroPoint]:
    """One value per day from DAY0, each public at its own bar."""
    return [
        vint((DAY0 + timedelta(days=i)).date().isoformat(), v, DAY0 + timedelta(days=i))
        for i, v in enumerate(values)
    ]


def bars(
    n: int, symbol: str = "AAA", currency: str = "USD"
) -> tuple[dict[str, Instrument], MarketData]:
    rows = [
        Bar(symbol, to_ns(DAY0 + timedelta(days=i)), D(100), D(101), D(99), D(100), D(1000))
        for i in range(n)
    ]
    return {symbol: Instrument(symbol, currency=currency)}, MarketData.from_bars(rows)


class Recorder(Strategy):
    name = "recorder"

    def __init__(self, *names: str) -> None:
        super().__init__(names=list(names))
        self.names = names
        self.seen: dict[str, list[float | None]] = {}

    def on_start(self, ctx) -> None:
        self.seen = {n: [] for n in self.names}

    def on_bar(self, ctx) -> None:
        for n in self.names:
            self.seen[n].append(ctx.macro(n))


class Idle(Strategy):
    name = "idle"

    def on_bar(self, ctx) -> None:
        pass


@pytest.fixture
def store():
    with MacroStore(":memory:") as s:
        yield s


# --------------------------------------------------------------------------- Context.macro


def test_revision_after_a_bar_is_invisible(store: MacroStore) -> None:
    put(
        store,
        "X",
        "D",
        [
            vint("2024-01-03", "10", utc(2024, 1, 3)),
            vint("2024-01-03", "99", utc(2024, 1, 6, 12)),  # published after the Jan 6 bar
        ],
    )
    insts, data = bars(8)
    feed = MacroFeed(store, [{"name": "x", "series": "fake:X"}])
    rec = Recorder("x")
    run_backtest(data, insts, rec, BacktestConfig(macro=feed))
    # bars Jan 1..8: nothing, nothing, 10 from Jan 3 (stamped exactly at the bar), 99 only Jan 7
    assert rec.seen["x"] == [None, None, 10.0, 10.0, 10.0, 10.0, 99.0, 99.0]


def test_estimated_rows_are_counted_and_strict_excludes_them(store: MacroStore) -> None:
    # monthly 2024-01 with no stated availability: estimated, public from 2024-01-31 + 45 + 1 days
    put(store, "M", "M", [MacroPoint("2024-01", D("5"))])
    first_visible = utc(2024, 1, 31) + timedelta(days=46)
    n = 100
    insts, data = bars(n)
    loose = MacroFeed(store, [{"name": "m", "series": "fake:M"}])
    rec = Recorder("m")
    run_backtest(data, insts, rec, BacktestConfig(macro=loose))
    visible = [DAY0 + timedelta(days=i) >= first_visible for i in range(n)]
    assert rec.seen["m"] == [5.0 if v else None for v in visible]
    cov = loose.coverage()["m"]
    assert cov["lookups"] == n and cov["estimated"] == sum(visible)
    assert cov["missing"] == n - sum(visible)

    strict = MacroFeed(store, [{"name": "m", "series": "fake:M"}], strict=True)
    rec = Recorder("m")
    run_backtest(data, insts, rec, BacktestConfig(macro=strict))
    assert rec.seen["m"] == [None] * n
    assert strict.coverage()["m"]["estimated"] == 0


def test_per_spec_strict_and_transform(store: MacroStore) -> None:
    put(store, "M", "M", [MacroPoint("2023-01", D("100")), MacroPoint("2024-01", D("110"))])
    feed = MacroFeed(
        store,
        [
            {"name": "level", "series": "fake:M"},
            {"name": "yoy", "series": "fake:M", "transform": "yoy"},
            {"name": "hard", "series": "fake:M", "strict": True},
        ],
    )
    t = to_ns(utc(2025, 1, 1))
    assert feed.value("level", t) == 110.0
    assert feed.value("yoy", t) == pytest.approx(10.0)
    assert feed.value("hard", t) is None
    assert feed.names() == ("level", "yoy", "hard")


def test_context_macro_errors(store: MacroStore) -> None:
    put(store, "X", "D", [vint("2024-01-01", "1", DAY0)])
    insts, data = bars(3)
    with pytest.raises(RuntimeError, match="BacktestConfig.macro"):
        run_backtest(data, insts, Recorder("x"), BacktestConfig())
    feed = MacroFeed(store, [{"name": "x", "series": "fake:X"}])
    with pytest.raises(KeyError, match=r"unknown macro series 'nope'.*\['x'\]"):
        run_backtest(data, insts, Recorder("nope"), BacktestConfig(macro=feed))
    with pytest.raises(ValueError, match="macro must have"):
        BacktestConfig(macro=object())


def test_feed_validation(store: MacroStore) -> None:
    put(store, "X", "D", [vint("2024-01-01", "1", DAY0)])
    with pytest.raises(MacroError, match="duplicated"):
        MacroFeed(store, [{"name": "a", "series": "fake:X"}, {"name": "a", "series": "fake:X"}])
    with pytest.raises(MacroError, match="unknown macro spec keys"):
        MacroFeed(store, [{"name": "a", "series": "fake:X", "oops": 1}])
    with pytest.raises(MacroError):
        MacroFeed(store, [{"name": "a", "series": "fake:NOPE"}])
    with pytest.raises(MacroError, match="transform"):
        MacroFeed(store, [{"name": "a", "series": "fake:X", "transform": "log"}])


def test_unused_macro_changes_nothing(store: MacroStore) -> None:
    put(store, "X", "D", [vint("2024-01-01", "1", DAY0)])
    insts, data = bars(12)
    feed = MacroFeed(store, [{"name": "x", "series": "fake:X"}])
    plain = run_backtest(data, insts, BuyAndHold(), BacktestConfig())
    withfeed = run_backtest(data, insts, BuyAndHold(), BacktestConfig(macro=feed))
    assert plain.equity == withfeed.equity and plain.fills == withfeed.fills


# --------------------------------------------------------------------------- macro_filter


def _gated(store: MacroStore, **kwargs: object):
    # days 1-4 low, 5-8 high, 9-12 low
    put(store, "X", "D", daily(["1"] * 4 + ["9"] * 4 + ["1"] * 4))
    insts, data = bars(12)
    feed = MacroFeed(store, [{"name": "x", "series": "fake:X"}])
    gate = MacroFilterStrategy(
        {"name": "buy_and_hold", "params": {}},
        {"name": "x", "op": "<", "value": 5},
        **kwargs,  # type: ignore[arg-type]
    )
    result = run_backtest(data, insts, gate, BacktestConfig(macro=feed))
    return gate, result, data.timeline


def test_macro_filter_flat_on_off_transitions(store: MacroStore) -> None:
    gate, result, ts = _gated(store)
    assert gate.transitions == [(ts[0], "on"), (ts[4], "off"), (ts[8], "on")]
    # orders go out at a bar's close and fill on the next bar
    assert [(f.ts_ns, f.side.value) for f in result.fills] == [
        (ts[1], "buy"),
        (ts[5], "sell"),
        (ts[9], "buy"),
    ]
    assert gate.regime_at(ts[5]) == "off" and gate.regime_at(ts[9]) == "on"


def test_macro_filter_hold_keeps_positions(store: MacroStore) -> None:
    gate, result, ts = _gated(store, when_off="hold")
    assert [f.ts_ns for f in result.fills] == [ts[1]]
    assert gate.transitions == [(ts[0], "on"), (ts[4], "off"), (ts[8], "on")]


def test_macro_filter_rising_and_falling(store: MacroStore) -> None:
    levels = ["1", "2", "3", "2", "1", "1", "2"]
    put(store, "R", "D", daily(levels))
    insts, data = bars(len(levels))
    feed = MacroFeed(store, [{"name": "r", "series": "fake:R"}])
    for op, expected in (
        ("rising", ["off", "off", "on", "off", "off", "off", "on"]),
        ("falling", ["off", "off", "off", "off", "on", "on", "off"]),
    ):
        gate = MacroFilterStrategy(
            {"name": "buy_and_hold"}, {"name": "r", "op": op, "lookback_periods": 2}
        )
        run_backtest(data, insts, gate, BacktestConfig(macro=feed))
        assert [gate.regime_at(t) for t in data.timeline] == expected, op


@pytest.mark.parametrize(
    "condition",
    [
        {"name": "x", "op": "~", "value": 1},
        {"name": "x", "op": "<"},
        {"name": "x", "op": "rising", "value": 1},
        {"name": "x", "op": "rising", "lookback_periods": 0},
        {"name": "x", "op": "<", "value": 1, "lookback_periods": 2},
        {"op": "<", "value": 1},
    ],
)
def test_macro_filter_rejects_bad_conditions(condition: dict) -> None:
    with pytest.raises(ValueError):
        MacroFilterStrategy({"name": "buy_and_hold"}, condition)


def test_macro_filter_rejects_bad_when_off() -> None:
    with pytest.raises(ValueError, match="when_off"):
        MacroFilterStrategy(
            {"name": "buy_and_hold"}, {"name": "x", "op": "<", "value": 1}, when_off="x"
        )


@pytest.mark.parametrize("params", [5, "fast"])
def test_macro_filter_rejects_inner_params_that_are_not_a_mapping(params: object) -> None:
    # a config error raises ValueError like every other bad spec (dict(5) raised TypeError)
    with pytest.raises(ValueError, match="params"):
        MacroFilterStrategy(
            {"name": "sma_crossover", "params": params}, {"name": "x", "op": "<", "value": 1}
        )


def test_macro_filter_is_a_registered_strategy() -> None:
    from vietquant import plugins

    assert plugins.strategies.get("macro_filter") is MacroFilterStrategy


# --------------------------------------------------------------------------- risk free


def test_series_risk_free_equals_constant_when_flat() -> None:
    returns = [0.01, -0.004, 0.007, 0.0, 0.012, -0.009]
    rate, ppy = 0.04, 252
    flat = [rate / ppy] * len(returns)
    assert va.sharpe_ratio_series(returns, flat, ppy) == va.sharpe_ratio(returns, ppy, rate)
    assert va.sortino_ratio_series(returns, flat, ppy) == va.sortino_ratio(returns, ppy, rate)
    with pytest.raises(ValueError, match="one rate per return period"):
        va.sharpe_ratio_series(returns, flat[:-1], ppy)


def _lab_config(**extra: object) -> dict:
    return {
        "data": {
            "synthetic": {
                "symbols": ["AAA"],
                "periods": 90,
                "seed": 3,
                "start": "2024-03-10T00:00:00Z",
            }
        },
        "strategy": {"name": "buy_and_hold", "params": {}},
        **extra,
    }


def test_lab_risk_free_series_matches_constant_when_flat(tmp_path: Path) -> None:
    path = tmp_path / "m.sqlite"
    with MacroStore(path) as s:
        put(s, "RF", "D", [vint("2023-12-31", "3.0", utc(2024, 1, 1))])
        put(
            s,
            "RAMP",
            "D",
            [
                vint("2023-12-31", "0.0", utc(2024, 1, 1)),
                vint("2024-04-15", "9.0", utc(2024, 4, 15)),
            ],
        )
    const = lab.run_backtest_config(_lab_config(analysis={"risk_free": 0.03}))
    flat = lab.run_backtest_config(
        _lab_config(analysis={"risk_free": {"series": "fake:RF", "store": str(path)}})
    )
    for key in ("sharpe", "sortino"):
        assert flat.summary["performance"][key] == pytest.approx(
            const.summary["performance"][key], rel=1e-12
        )
    assert flat.summary["risk_free"]["missing"] == 0
    assert flat.summary["risk_free"]["mean_annual_rate"] == pytest.approx(0.03)
    default = lab.run_backtest_config(_lab_config())
    assert "risk_free" not in default.summary and "macro_coverage" not in default.summary
    ramp = lab.run_backtest_config(
        _lab_config(analysis={"risk_free": {"series": "fake:RAMP", "store": str(path)}})
    )
    assert ramp.summary["performance"]["sharpe"] != default.summary["performance"]["sharpe"]
    assert (
        ramp.summary["performance"]["total_return"]
        == default.summary["performance"]["total_return"]
    )


def test_lab_risk_free_missing_rate_warns(tmp_path: Path) -> None:
    path = tmp_path / "m.sqlite"
    with MacroStore(path) as s:
        put(s, "RF", "D", [vint("2024-04-01", "3.0", utc(2024, 4, 1))])  # data starts Mar 10
    run = lab.run_backtest_config(
        _lab_config(analysis={"risk_free": {"series": "fake:RF", "store": str(path)}})
    )
    assert run.summary["risk_free"]["missing"] > 0
    assert any("analysis.risk_free" in w for w in run.summary["warnings"])


# --------------------------------------------------------------------------- report currency


def test_report_currency_usd_on_synthetic_fx_path(tmp_path: Path) -> None:
    path = tmp_path / "fx.sqlite"
    with MacroStore(path) as s:
        put(
            s,
            "USDVND",
            "D",
            [
                vint("2024-01-01", "24000", utc(2024, 1, 1)),
                vint("2024-01-02", "24000", utc(2024, 1, 2)),
                vint("2024-01-03", "25000", utc(2024, 1, 3)),
                vint("2024-01-03", "26000", utc(2024, 1, 3, 12)),  # revised after the Jan 3 bar
            ],
        )
    insts, data = bars(4, currency="VND")
    result = run_backtest(
        data, insts, Idle(), BacktestConfig(initial_cash=D("2400000000"), base_currency="VND")
    )
    spec = {
        "currency": "USD",
        "series": "fake:USDVND",
        "quote": "VND per USD",
        "store": str(path),
    }
    summary, payload = _report_currency(spec, result, "VND", None, {"periods_per_year": 252})
    # hand computed: 2.4e9 VND / 24000, / 24000, / 25000 (not the later 26000), / 26000
    assert summary["equity"] == pytest.approx([100000.0, 100000.0, 96000.0, 2.4e9 / 26000])
    assert summary["returns"] == pytest.approx([0.0, -0.04, 2.4e9 / 26000 / 96000 - 1.0])
    assert summary["total_return_base"] == 0.0
    assert summary["total_return"] == pytest.approx(24000 / 26000 - 1.0)  # -0.0769230769...
    assert summary["fx_contribution"] == pytest.approx(24000 / 26000 - 1.0)
    assert summary["fx_effect"] == pytest.approx(24000 / 26000 - 1.0)
    assert summary["currency"] == "USD" and "presentation only" in summary["note"]
    assert payload["t"] == [t // 1_000_000 for t in data.timeline]
    flipped = {**spec, "currency": "VND"}
    with pytest.raises(lab.LabConfigError, match="do not convert"):
        _report_currency(flipped, result, "VND", None, {"periods_per_year": 252})


def test_report_currency_config_validation() -> None:
    base = {"currency": "USD", "series": "a:b", "quote": "VND per USD", "store": "x"}
    for bad in (
        {**base, "quote": "VND/USD"},
        {**base, "currency": "EUR"},
        {"currency": "USD"},
        {**base, "extra": 1},
    ):
        with pytest.raises(lab.LabConfigError):
            _analysis({"report_currency": bad})
    with pytest.raises(lab.LabConfigError, match="unit"):
        _analysis({"risk_free": {"series": "a:b", "store": "x", "unit": "bps"}})
    with pytest.raises(lab.LabConfigError):
        _analysis({"risk_free": True})


def test_lab_report_currency_end_to_end(tmp_path: Path) -> None:
    path = tmp_path / "fx.sqlite"
    with MacroStore(path) as s:
        put(s, "USDVND", "D", [vint("2024-03-01", "25000", utc(2024, 3, 1))])
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    for i in range(30):
        px = 100 + i
        stamp = (utc(2024, 3, 10) + timedelta(days=i)).isoformat()
        rows.append(f"AAA,{stamp},{px},{px + 1},{px - 1},{px},1000")
    csv = tmp_path / "bars.csv"
    csv.write_text("\n".join(rows) + "\n")
    run = lab.run_backtest_config(
        {
            "data": {"csv": str(csv), "instruments": {"AAA": {"currency": "VND"}}},
            "strategy": {"name": "buy_and_hold", "params": {}},
            "account": {"currency": "VND", "initial_cash": "2500000000"},
            "analysis": {
                "report_currency": {
                    "currency": "USD",
                    "series": "fake:USDVND",
                    "quote": "VND per USD",
                    "store": str(path),
                }
            },
        }
    )
    block = run.summary["report_currency"]
    # a constant rate: the USD return equals the VND return and the FX contribution is zero
    assert block["total_return"] == pytest.approx(block["total_return_base"])
    assert block["total_return_base"] > 0
    assert block["fx_contribution"] == pytest.approx(0.0, abs=1e-12)
    assert run.payload["report_currency"]["equity"][0] == pytest.approx(100000.0)
    assert len(run.payload["report_currency"]["t"]) == len(run.payload["series"]["t"])


# --------------------------------------------------------------------------- lab macro block


def _estimated_store(path: Path) -> None:
    with MacroStore(path) as s:
        put(s, "X", "M", [MacroPoint("2024-01", D("5"))])  # estimated, public from 2024-03-17


def test_lab_macro_block_filter_and_coverage(tmp_path: Path) -> None:
    path = tmp_path / "m.sqlite"
    _estimated_store(path)
    macro = {"store": str(path), "series": [{"name": "x", "series": "fake:X"}]}
    config = _lab_config(
        macro=macro,
        strategy={
            "name": "macro_filter",
            "params": {
                "inner": {"name": "buy_and_hold", "params": {}},
                "condition": {"name": "x", "op": ">", "value": 1},
            },
        },
    )
    run = lab.run_backtest_config(config)
    cov = run.summary["macro_coverage"]
    assert cov["lookups"] > 0 and cov["estimated"] > 0 and cov["missing"] > 0
    assert any(w.startswith("macro:") and "estimated" in w for w in run.summary["warnings"])
    assert run.result.fills  # the filter let the inner strategy trade once x was public

    strict = lab.run_backtest_config({**config, "macro": {**macro, "strict": True}})
    assert strict.summary["macro_coverage"]["estimated"] == 0
    assert not any(w.startswith("macro:") for w in strict.summary["warnings"])
    assert not strict.result.fills  # nothing ever public in strict mode: the gate stays shut


def test_lab_macro_block_validation(tmp_path: Path) -> None:
    path = tmp_path / "m.sqlite"
    _estimated_store(path)
    good = {"store": str(path), "series": [{"name": "x", "series": "fake:X"}]}
    for bad, message in (
        ({**good, "series": []}, "macro.series"),
        ({**good, "oops": 1}, "unknown keys"),
        ({"store": str(path)}, "missing"),
        ({**good, "series": [{"name": "x", "series": "fake:X", "transform": "log"}]}, "transform"),
        ({**good, "series": [{"name": "x", "series": "fake:X"}] * 2}, "duplicated"),
        ({**good, "strict": "yes"}, "boolean"),
        ({**good, "store": str(tmp_path / "missing.sqlite")}, "no macro store file"),
        ({**good, "series": [{"name": "x", "series": "fake:NOPE"}]}, "macro:"),
    ):
        with pytest.raises(lab.LabConfigError, match=message):
            lab.run_backtest_config(_lab_config(macro=bad))


# --------------------------------------------------------------------------- quadrants


def test_quadrant_labels_by_change() -> None:
    growth = [1, 2, 3, 2, 1, 2]
    inflation = [5, 4, 5, 6, 5, 4]
    assert quadrant_labels(growth, inflation, method="change", window=1) == [
        None,
        "goldilocks",
        "reflation",
        "stagflation",
        "deflation",
        "goldilocks",
    ]
    assert set(QUADRANTS) == {"goldilocks", "reflation", "stagflation", "deflation"}


def test_quadrant_labels_by_trailing_median_and_gaps() -> None:
    growth = [1, 3, 2, 4, 0]
    inflation = [5, 5, 5, 1, 9]
    assert quadrant_labels(growth, inflation, method="median", window=3) == [
        None,
        None,
        None,
        "goldilocks",
        "stagflation",
    ]
    # a tie with the reference gives no label; missing values give none either
    assert quadrant_labels([1, 1, 1], [1, 2, 3], method="change", window=1) == [None, None, None]
    assert quadrant_labels([1, None, 3], [1, 2, 3], method="change", window=1) == [
        None,
        None,
        None,
    ]
    with pytest.raises(ValueError):
        quadrant_labels([1], [1, 2])
    with pytest.raises(ValueError):
        quadrant_labels([1], [1], method="nope")


def test_quadrants_are_point_in_time(store: MacroStore) -> None:
    growth = ["50", "52", "51", "53", "49"]
    inflation = ["3", "2", "3", "4", "5"]
    for code, values in (("GROWTH", growth), ("CPI", inflation)):
        # period i (0 = January) is public on the 1st of the next month
        put(
            store,
            code,
            "M",
            [vint(f"2024-{i + 1:02d}", v, utc(2024, i + 2, 1)) for i, v in enumerate(values)],
        )
    # May's growth is revised on June 15, after the last decision instant
    put(store, "GROWTH", "M", [vint("2024-05", "60", utc(2024, 6, 15))])
    instants = [utc(2024, m, 1) for m in range(2, 7)]
    spec = {"growth": {"series": "fake:GROWTH"}, "inflation": {"series": "fake:CPI"}}
    result = macro_quadrants(store, instants, method="change", window=1, **spec)
    assert result.labels == (None, "goldilocks", "stagflation", "reflation", "stagflation")
    assert result.growth[-1] == 49.0  # not the 60 published on June 15
    later = macro_quadrants(store, [*instants, utc(2024, 6, 20)], method="change", window=1, **spec)
    assert later.labels[:5] == result.labels and later.growth[-1] == 60.0
    assert result.at(utc(2024, 3, 20)) == "goldilocks" and result.at(utc(2024, 1, 1)) is None
    assert sum(result.shares().values()) == pytest.approx(1.0)
    assert result.table()["regime"] == result.labels
    with pytest.raises(MacroError, match="ascending"):
        macro_quadrants(store, instants[::-1], **spec)


def test_quadrants_feed_regime_performance(store: MacroStore) -> None:
    put(store, "G", "D", daily(["1", "2", "3", "2", "1", "2"]))
    put(store, "P", "D", daily(["5", "4", "5", "6", "5", "4"]))
    instants = [utc(2024, 1, d) for d in range(1, 7)]
    q = macro_quadrants(
        store,
        instants,
        growth={"series": "fake:G"},
        inflation={"series": "fake:P"},
        method="change",
        window=1,
    )
    stamps = [to_ns(m) for m in instants]
    returns = [0.01, 0.02, -0.01, 0.0, 0.03]  # return k spans stamps[k] -> stamps[k+1]
    table = q.performance(returns, stamps, periods_per_year=252)
    by_regime = {row["regime"]: row for row in table.rows()}
    # labels known at the start of each period: None, goldilocks, reflation, stagflation, deflation
    assert set(by_regime) == {"goldilocks", "reflation", "stagflation", "deflation"}
    assert by_regime["goldilocks"]["ann_return"] == pytest.approx(0.02 * 252)
    assert by_regime["stagflation"]["ann_return"] == pytest.approx(0.0)
    assert by_regime["deflation"]["ann_return"] == pytest.approx(0.03 * 252)
    assert q.labels_for(stamps[:-1]) == list(q.labels[:-1])
