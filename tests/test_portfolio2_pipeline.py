"""The algo-stack strategy against the built-in periodic strategies and independent facts."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.pipeline import PipelineStrategy, pipeline_to_weights
from vietquant.backtest.strategy import InverseVolatility
from vietquant.core.domain import Bar, from_ns
from vietquant.core.schedule import Schedule, month_end
from vietquant.data.bars import MarketData, synthetic_universe

D = Decimal
CONFIG = BacktestConfig(initial_cash=D(1_000_000))


def universe(periods: int = 200, symbols: int = 6, seed: int = 3):
    return synthetic_universe(
        [f"S{i}" for i in range(symbols)],
        start=datetime(2020, 1, 1, tzinfo=UTC),
        periods=periods,
        seed=seed,
    )


class Probe(PipelineStrategy):
    """Records (bar index, target weights, held weights before the order) of every rebalance."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.calls = []

    def on_start(self, ctx):
        super().on_start(ctx)
        self.calls = []

    def on_bar(self, ctx):
        from vietquant.backtest.pipeline import _CtxData

        held = _CtxData(ctx).current_weights()
        super().on_bar(ctx)
        if self._pending is not None:
            self.calls.append((len(ctx.history("S0", 10_000)) - 1, dict(self._pending), held))


def run(strategy, periods: int = 200, **kw):
    instruments, bars = universe(periods, **kw)
    result = run_backtest(MarketData.from_bars(bars), instruments, strategy, CONFIG)
    return result, bars


def closes(bars, symbol):
    return [float(b.close) for b in bars if b.symbol == symbol]


def test_pipeline_reproduces_inverse_volatility_exactly() -> None:
    reference, _ = run(InverseVolatility(window=30, rebalance_every=17, gross=0.9))
    stack, _ = run(
        PipelineStrategy(schedule={"every": 17}, weigh="inverse_volatility", lookback=30, gross=0.9)
    )
    assert reference.fills and stack.fills == reference.fills
    assert stack.equity == reference.equity and stack.weights == reference.weights


def test_calendar_schedule_rebalances_on_first_computable_bar_then_month_ends() -> None:
    probe = Probe(schedule={"every": "M"}, weigh="equal", lookback=20)
    result, bars = run(probe, periods=200)
    stamps = [t for t in result.timestamps]
    rule = Schedule(month_end(), calendar="weekdays").bar_indices(stamps)
    # "equal" weighting needs no history, so the first bar is the first computable bar
    assert [i for i, *_ in probe.calls] == sorted({0, *rule})
    for _, target, _ in probe.calls:
        assert sum(target.values()) == pytest.approx(0.95)
    # the month-end bars really are the last weekday of their month
    for i in rule:
        day = from_ns(stamps[i]).date()
        assert day.weekday() < 5 and (day.month != from_ns(stamps[i + 3]).date().month)


def test_vn_calendar_and_time_keys_are_accepted() -> None:
    strat = PipelineStrategy(
        schedule={"every": "W", "calendar": "vn.hose", "time": {"before_close": 30}}, lookback=10
    )
    result, _ = run(strat, periods=60)
    assert result.fills


def test_select_top_by_momentum_matches_independent_ranking() -> None:
    probe = Probe(
        schedule={"every": 25},
        select={"top": 2, "by": "momentum", "lookback": 20, "skip": 3},
        weigh="equal",
        lookback=20,
    )
    result, bars = run(probe)
    assert len(probe.calls) >= 6
    for i, target, _ in probe.calls:
        score = {}
        for s in (f"S{k}" for k in range(6)):
            c = closes(bars, s)
            score[s] = c[i - 3] / c[i - 20] - 1.0
        want = sorted(sorted(score, key=lambda s: (-score[s], s))[:2])
        assert sorted(target) == want
        assert list(target.values()) == pytest.approx([0.475, 0.475])


def test_limits_cap_gross_and_delta() -> None:
    probe = Probe(
        schedule={"every": 15},
        weigh={"method": "inverse_volatility", "lookback": 25},
        limits={"cap": 0.25, "delta": 0.08, "gross": 0.9},
    )
    run(probe)
    assert len(probe.calls) >= 8
    for _, target, held in probe.calls:
        assert max(target.values()) <= 0.25 + 1e-12
        for s, w in target.items():
            assert abs(w - held.get(s, 0.0)) <= 0.08 + 1e-9
    # with a cap below 1/n the stack cannot be satisfied
    with pytest.raises(ValueError, match="cannot cap"):
        run(Probe(schedule={"every": 15}, weigh="equal", limits={"cap": 0.1}))


def test_target_vol_scales_to_the_requested_volatility() -> None:
    probe = Probe(
        schedule={"every": 30},
        weigh="equal",
        lookback=40,
        limits={"target_vol": 0.05, "vol_lookback": 40, "max_leverage": 1.0},
    )
    _, bars = run(probe, periods=200)
    assert probe.calls
    for i, target, _ in probe.calls:
        series = [
            sum(w * (closes(bars, s)[k] / closes(bars, s)[k - 1] - 1) for s, w in target.items())
            for k in range(i - 39, i + 1)
        ]
        mean = sum(series) / 40
        vol = math.sqrt(sum((v - mean) ** 2 for v in series) / 39 * 252)
        gross = sum(abs(w) for w in target.values())
        assert vol == pytest.approx(0.05, abs=1e-9) or gross == pytest.approx(1.0)


def test_drift_schedule_only_trades_after_drifting_past_the_threshold() -> None:
    probe = Probe(schedule={"drift": {"threshold": 0.03}}, weigh="equal", lookback=20)
    run(probe, periods=250)
    assert len(probe.calls) > 2
    last = None
    for _, target, held in probe.calls[1:]:
        last = probe.calls[probe.calls.index((_, target, held)) - 1][1]
        gap = max(abs(held.get(s, 0.0) - last.get(s, 0.0)) for s in {*held, *last})
        assert gap > 0.03
    both = Probe(
        schedule={"every": 40, "drift": {"threshold": 0.5}, "combine": "and"}, weigh="equal"
    )
    run(both, periods=120)
    assert len(both.calls) == 1  # "and" needs the drift as well, which never reaches 0.5


def test_rebalance_over_n_bars_glides_to_the_target() -> None:
    probe = Probe(
        schedule={"every": 50}, weigh="equal", limits={"over": 4, "gross": 0.8}, lookback=20
    )
    run(probe, periods=120)
    bars = [i for i, *_ in probe.calls]
    assert bars[:4] == [0, 1, 2, 3] and bars[4:8] == [50, 51, 52, 53]
    first = [t for _, t, _ in probe.calls[:4]]
    n = 6
    assert [t["S0"] for t in first] == pytest.approx([0.8 / n * k / 4 for k in (1, 2, 3, 4)])


@pytest.mark.parametrize(
    "weigh",
    [
        {"method": "min_variance", "covariance": "oas"},
        {"method": "risk_parity", "covariance": "ledoit_wolf_single_factor"},
        {"method": "hrp"},
        {"method": "herc", "options": {"n_clusters": 2}},
        {"method": "nco", "options": {"n_clusters": 2}},
        {"method": "schur", "options": {"gamma": 0.5}},
        {"method": "max_sharpe", "mu": "james_stein"},
        {"method": "inverse_volatility"},
    ],
    ids=lambda w: w["method"],
)
def test_every_weigher_builds_a_valid_book(weigh) -> None:
    probe = Probe(schedule={"every": 30}, weigh={**weigh, "lookback": 60}, gross=0.9)
    result, _ = run(probe, periods=180)
    assert probe.calls and result.fills
    for _, target, _ in probe.calls:
        assert sum(target.values()) == pytest.approx(0.9) and min(target.values()) >= -1e-12


def test_pipeline_is_causal() -> None:
    instruments, bars = universe()
    cutoff = MarketData.from_bars(bars).timeline[120]
    bad = [
        Bar(b.symbol, b.ts_ns, b.open * 3, b.high * 3, b.low * 3, b.close * 3, b.volume)
        if b.ts_ns > cutoff
        else b
        for b in bars
    ]
    params = {"schedule": {"every": "M"}, "select": {"top": 3, "lookback": 20}, "weigh": "hrp",
              "lookback": 40}  # fmt: skip
    a = run_backtest(MarketData.from_bars(bars), instruments, PipelineStrategy(**params), CONFIG)
    b = run_backtest(MarketData.from_bars(bad), instruments, PipelineStrategy(**params), CONFIG)
    past = [i for i, t in enumerate(a.timestamps) if t <= cutoff]
    assert [a.equity[i] for i in past] == [b.equity[i] for i in past]
    assert a.equity != b.equity


def test_params_roundtrip_and_validation() -> None:
    params = {
        "schedule": {"every": "M", "anchor": "first"},
        "select": {"top": 3, "by": "low_volatility", "lookback": 30},
        "weigh": {"method": "risk_parity", "covariance": "oas"},
        "limits": {"cap": 0.5, "delta": 0.1},
        "gross": 0.9,
        "lookback": 40,
        "calendar": "vn.hose",
        "symbols": ["S0", "S1", "S2", "S3"],
    }
    strat = PipelineStrategy(**json.loads(json.dumps(params)))
    assert strat.params == params and strat.name == "pipeline"
    bad = [
        {"weigh": "magic"},
        {"schedule": {"every": 0}},
        {"schedule": {"every": 5, "time": {"at": "10:00"}}},
        {"schedule": {"time": 1430}},  # schedule.time is a mapping such as {"at": "14:30"}
        {"schedule": {"every": "W", "time": "9"}},
        {"schedule": {"banana": 1}},
        {"schedule": {"combine": "or"}},
        {"select": {"by": "momentum"}},
        {"select": {"top": 2, "by": "alpha"}},
        {"limits": {"cap": -1}},
        {"limits": {"vol_lookback": 20}},
        {"limits": {"unknown": 1}},
        {"gross": 0},
        {"lookback": 1},
        {"weigh": {"method": "hrp", "covariance": "nope"}},
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            PipelineStrategy(**kw)
    with pytest.raises(ValueError, match="unknown symbols"):
        run(PipelineStrategy(symbols=["S0", "ZZZ"]))


def test_pipeline_to_weights_matches_event_targets_and_runs_in_the_fast_engine() -> None:
    np = pytest.importorskip("numpy")
    from vietquant.fast import backtest as fast_backtest
    from vietquant.fast.panel import Panel

    instruments, bars = universe(150)
    data = MarketData.from_bars(bars)
    params = {"schedule": {"every": 20}, "weigh": "inverse_volatility", "lookback": 30,
              "gross": 0.9}  # fmt: skip
    probe = Probe(**params)
    run_backtest(data, instruments, probe, CONFIG)
    panel = Panel.from_market_data(data)
    w = pipeline_to_weights(panel.close, panel.ts_ns, panel.symbols, **params)
    rebal = [i for i in range(len(w)) if not np.isnan(w[i]).any()]
    assert rebal == [i for i, *_ in probe.calls]
    for i, target, _ in probe.calls:
        got = dict(zip(panel.symbols, w[i], strict=True))
        assert got == pytest.approx(target)
    assert np.isnan(w[0]).all()
    result = fast_backtest(panel, w)
    assert result.equity[-1] > 0 and (result.turnover > 0).sum() == len(rebal)


def test_weigh_covariance_goes_through_the_slot(monkeypatch) -> None:
    from vietquant import layers

    monkeypatch.setattr(layers, "_session", {})
    calls = []

    def identity(returns, **options):
        calls.append((len(returns), options))
        n = len(returns[0])
        return [[float(i == j) for j in range(n)] for i in range(n)]

    weigh = {"method": "min_variance", "lookback": 60, "covariance_options": {"shrink": 1}}
    layers.plug("covariance_estimators", "identity_test", identity)
    try:
        probe = Probe(schedule={"every": 30}, weigh={**weigh, "covariance": "identity_test"})
        result, _ = run(probe, periods=120)
        assert result.fills and calls and all(c == (60, {"shrink": 1}) for c in calls)
        values = list(probe.calls[0][1].values())
        assert values == pytest.approx([values[0]] * len(values))
    finally:
        layers.unplug("covariance_estimators", "identity_test")
    with pytest.raises(ValueError, match="covariance must be one of"):
        PipelineStrategy(weigh={"method": "hrp", "covariance": "identity_test"})
    layers.disable("covariance_estimators", "oas")
    try:
        with pytest.raises(ValueError, match="covariance estimator 'oas' is switched off"):
            PipelineStrategy(weigh={"method": "hrp", "covariance": "oas"})
    finally:
        layers.enable("covariance_estimators", "oas")
    assert PipelineStrategy(weigh={"method": "hrp", "covariance": "oas"})


def test_weigh_method_goes_through_the_optimizers_slot(monkeypatch) -> None:
    from vietquant import layers
    from vietquant.backtest.pipeline import WEIGHERS
    from vietquant.portfolio.optimize import OPTIMIZERS, Allocation

    monkeypatch.setattr(layers, "_session", {})
    assert set(OPTIMIZERS) < set(WEIGHERS)
    seen = []

    def first_symbol(cov, *, mu=None, constraints=None, names=None, returns=None, **options):
        seen.append((len(returns), mu is not None, options))
        return Allocation((1.0,) + (0.0,) * (len(cov) - 1), tuple(names), "first_test")

    layers.plug("optimizers", "first_test", first_symbol)
    try:
        weigh = {"method": "first_test", "lookback": 60, "options": {"tilt": 2}}
        probe = Probe(schedule={"every": 30}, weigh=weigh, gross=0.9)
        result, _ = run(probe, periods=120)
        assert result.fills and seen and all(s == (60, True, {"tilt": 2}) for s in seen)
        target = probe.calls[0][1]
        assert target["S0"] == pytest.approx(0.9) and sum(target.values()) == pytest.approx(0.9)
    finally:
        layers.unplug("optimizers", "first_test")
    with pytest.raises(ValueError, match="weigh.method must be one of"):
        PipelineStrategy(weigh="first_test")
    layers.disable("optimizers", "hrp")
    try:
        with pytest.raises(ValueError, match="optimizer 'hrp' is switched off"):
            PipelineStrategy(weigh="hrp")
        assert PipelineStrategy(weigh="herc")
    finally:
        layers.enable("optimizers", "hrp")
    assert PipelineStrategy(weigh="hrp")
