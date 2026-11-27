"""Strategy audits: planted leaks are flagged, causal strategies and indicators pass."""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from decimal import Decimal as D

import pytest

from vietquant.backtest.engine import BacktestConfig
from vietquant.backtest.strategy import Context, Strategy, build_strategy
from vietquant.cli.audit import add_audit_parser, run_audit
from vietquant.core.domain import NS_PER_DAY
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.features import indicators
from vietquant.research.lookahead import (
    audit_lookahead,
    audit_recursive,
    indicator_feature,
    strategy_feature,
)

SYMBOLS = ["AAA", "BBB", "CCC"]


@pytest.fixture(scope="module")
def world():
    instruments, bars = synthetic_universe(
        SYMBOLS, start=datetime(2024, 1, 1, tzinfo=UTC), periods=260, seed=5
    )
    return MarketData.from_bars(bars), instruments, BacktestConfig(initial_cash=D(1_000_000))


# ------------------------------------------------------------------ lookahead


BUILTINS = [
    ("buy_and_hold", {}),
    ("sma_crossover", {"fast": 5, "slow": 20}),
    ("xs_momentum", {"lookback": 30, "skip": 2, "top": 2, "rebalance_every": 5}),
    ("zscore_reversion", {"window": 10}),
    ("inverse_volatility", {"window": 10, "rebalance_every": 5}),
]


@pytest.mark.parametrize(("name", "params"), BUILTINS, ids=[b[0] for b in BUILTINS])
def test_builtin_strategies_pass(world, name, params):
    data, instruments, config = world
    report = audit_lookahead(
        lambda _data: build_strategy(name, params),
        data,
        instruments,
        config,
        n_signals=8,
        min_signals=1,
        seed=3,
    )
    assert report.status == "pass", str(report)
    assert report.differences == () and report.n_order_times >= 1


class PeekNextClose(Strategy):
    """Precomputes ``next close > close`` from the data it was built with (``shift(-1)``)."""

    name = "peek_next_close"

    def __init__(self, data: MarketData) -> None:
        super().__init__()
        self.up: set[tuple[str, int]] = set()
        for symbol in data.symbols:
            rows = data.rows(symbol)
            for a, b in zip(rows, rows[1:], strict=False):
                if b.close > a.close:
                    self.up.add((symbol, a.ts_ns))

    def on_bar(self, ctx: Context) -> None:
        for symbol in ctx.symbols:
            ctx.order_target_percent(symbol, 0.3 if (symbol, ctx.ts_ns) in self.up else 0.0)


def test_next_bar_close_strategy_is_flagged(world):
    data, instruments, config = world
    report = audit_lookahead(PeekNextClose, data, instruments, config, n_signals=12, seed=1)
    assert report.status == "biased"
    assert report.biased_entry_signals + report.biased_exit_signals > 0
    (bias,) = [b for b in report.biased_fields if b.field == "orders"]
    first = min(d.ts_ns for d in report.differences)
    assert bias.first_ts_ns == first and first in data.timeline


class FullSampleZScore(Strategy):
    """Normalises with the mean and std of the *whole* sample, computed up front."""

    name = "full_sample_z"

    def __init__(self, data: MarketData) -> None:
        super().__init__()
        closes = [float(v) for v in data.series("AAA", "close")[1]]
        self.mean = sum(closes) / len(closes)
        self.std = math.sqrt(sum((c - self.mean) ** 2 for c in closes) / len(closes))

    def on_bar(self, ctx: Context) -> None:
        z = (float(ctx.price("AAA")) - self.mean) / self.std
        ctx.record(z=z)
        ctx.order_target_percent("AAA", 0.5 if z < 0 else 0.0)


def test_full_sample_normalisation_is_attributed_to_its_field(world):
    data, instruments, config = world
    report = audit_lookahead(FullSampleZScore, data, instruments, config, n_signals=6, seed=2)
    assert report.status == "biased"
    assert "z" in {b.field for b in report.biased_fields}
    z = next(b for b in report.biased_fields if b.field == "z")
    assert z.count >= 1 and z.first_ts_ns in data.timeline


class PrivateFuture(Strategy):
    """Reaches past ``ctx.ts_ns`` through the context's private data handle."""

    name = "private_future"

    def on_bar(self, ctx: Context) -> None:
        nxt = ctx._data.history("AAA", ctx.ts_ns + NS_PER_DAY, 1)[0]
        ctx.order_target_percent("AAA", 0.4 if nxt > ctx.price("AAA") else 0.0)


def test_private_data_peek_is_flagged(world):
    data, instruments, config = world
    report = audit_lookahead(PrivateFuture, data, instruments, config, n_signals=8, seed=4)
    assert report.status == "biased"


def test_causal_recorded_feature_passes_and_few_orders_are_inconclusive(world):
    data, instruments, config = world

    class Quiet(Strategy):
        name = "quiet"

        def on_bar(self, ctx: Context) -> None:
            ctx.record(close=float(ctx.price("AAA")))

    ok = audit_lookahead(Quiet, data, instruments, config, n_signals=5, min_signals=1)
    assert ok.status == "inconclusive"  # nothing ever ordered, nothing differs
    assert ok.differences == ()
    ok_none = audit_lookahead(Quiet, data, instruments, config, n_signals=5, min_signals=0)
    assert ok_none.status == "pass"


def test_report_serialises_and_prints(world):
    data, instruments, config = world
    report = audit_lookahead(PeekNextClose, data, instruments, config, n_signals=4, seed=1)
    payload = json.loads(json.dumps(report.to_dict(), allow_nan=False))
    assert payload["status"] == "biased" and payload["differences"]
    assert "BIASED" in str(report)


def test_lookahead_rejects_bad_arguments(world):
    data, instruments, config = world
    with pytest.raises(ValueError):
        audit_lookahead(PeekNextClose, data, instruments, config, n_signals=-1)
    with pytest.raises(ValueError):
        audit_lookahead(PeekNextClose, data, instruments, config, tolerance=float("nan"))
    with pytest.raises(ValueError, match="must return a Strategy"):
        audit_lookahead(lambda _d: object(), data, instruments, config)


# ------------------------------------------------------------------ recursive


def ema_seeded_first(alpha: float):
    """EMA seeded with the first value of the window (a deliberately recursive feature)."""

    def feature(window: MarketData) -> dict[str, float]:
        out = {}
        for symbol in window.symbols:
            closes = [float(v) for v in window.series(symbol, "close")[1]]
            level = closes[0]
            for x in closes[1:]:
                level = (1 - alpha) * level + alpha * x
            out[symbol] = level
        return out

    return feature


def full_ema(closes, alpha):
    levels = [closes[0]]
    for x in closes[1:]:
        levels.append((1 - alpha) * levels[-1] + alpha * x)
    return levels


def test_recursive_deviation_matches_the_geometric_closed_form(world):
    data, _, _ = world
    alpha = 2 / 11
    startups = (5, 10, 20, 40, 80)
    report = audit_recursive(
        ema_seeded_first(alpha), data, warmup=20, startups=startups, n_points=4, tolerance=1e-4
    )
    timeline = data.timeline
    for field in report.fields:
        closes = [float(v) for v in data.series(field.field, "close")[1]]
        levels = full_ema(closes, alpha)
        for s in report.startups:
            worst = 0.0
            for ts in report.eval_ts_ns:
                e = timeline.index(ts)
                b = e - s + 1
                # window EMA - full EMA at e = (1 - alpha)^(s - 1) * (x_b - full_ema_b)
                bound = (1 - alpha) ** (s - 1) * abs(closes[b] - levels[b])
                worst = max(worst, bound / abs(levels[e]) * 100)
            assert field.deviation_pct[s] == pytest.approx(worst, rel=1e-6, abs=1e-12)
        # the decay is geometric: each 20 extra bars shrinks the worst deviation a lot
        assert field.deviation_pct[80] < field.deviation_pct[40] < field.deviation_pct[20]


def test_ema_with_short_warmup_is_flagged_and_long_warmup_passes(world):
    data, _, _ = world
    feature = ema_seeded_first(2 / 11)
    short = audit_recursive(feature, data, warmup=10, startups=(10, 20, 40, 80, 120), n_points=4)
    assert short.status == "biased"
    assert all(f.biased and f.first_ts_ns in data.timeline for f in short.fields)
    assert all((f.min_safe_startup or 0) > 10 for f in short.fields)
    enough = audit_recursive(feature, data, warmup=120, startups=(10, 20, 40, 80), n_points=4)
    assert enough.status == "pass"
    assert all(f.min_safe_startup is not None and f.min_safe_startup <= 120 for f in enough.fields)


def test_library_indicators_have_the_expected_warmup_behaviour(world):
    data, _, _ = world
    ema = indicator_feature(indicators.ema, 10)
    assert audit_recursive(ema, data, warmup=100, startups=(20, 50), n_points=3).status == "pass"
    assert audit_recursive(ema, data, warmup=12, startups=(12, 20), n_points=3).status == "biased"
    # an SMA is not recursive: exact as soon as the window holds its period, missing before
    sma = indicator_feature(indicators.sma, 20)
    exact = audit_recursive(sma, data, warmup=20, startups=(20, 40), n_points=3)
    assert exact.status == "pass" and all(
        v == 0 for f in exact.fields for v in f.deviation_pct.values()
    )
    too_short = audit_recursive(sma, data, warmup=15, startups=(15, 40), n_points=3)
    assert too_short.status == "biased"
    assert all(math.isinf(f.deviation_pct[15]) for f in too_short.fields)


def test_window_normalised_feature_is_never_safe(world):
    data, _, _ = world

    def over_max(window: MarketData) -> dict[str, float]:
        out = {}
        for symbol in window.symbols:
            closes = [float(v) for v in window.series(symbol, "close")[1]]
            out[symbol] = closes[-1] / max(closes)  # depends on how much history is visible
        return out

    report = audit_recursive(over_max, data, warmup=60, startups=(60, 120, 200), n_points=5)
    assert report.status == "biased"
    assert any(f.min_safe_startup is None for f in report.fields)


def test_strategy_recorded_values_can_be_audited(world):
    data, instruments, config = world

    class RecordsEma(Strategy):
        name = "records_ema"

        def __init__(self) -> None:
            super().__init__()
            self.level: float | None = None

        def on_start(self, ctx: Context) -> None:
            self.level = None

        def on_bar(self, ctx: Context) -> None:
            x = float(ctx.price("AAA"))
            self.level = x if self.level is None else 0.8 * self.level + 0.2 * x
            ctx.record(ema=self.level)

    feature = strategy_feature(RecordsEma, instruments, config)
    flagged = audit_recursive(feature, data, warmup=5, startups=(5, 20, 60), n_points=3)
    assert flagged.status == "biased"
    ok = audit_recursive(feature, data, warmup=150, startups=(20, 60), n_points=2)
    assert ok.status == "pass"


def test_recursive_rejects_bad_arguments(world):
    data, _, _ = world
    feature = ema_seeded_first(0.2)
    with pytest.raises(ValueError):
        audit_recursive(feature, data, warmup=0)
    with pytest.raises(ValueError, match="more than"):
        audit_recursive(feature, data, warmup=10_000)
    with pytest.raises(ValueError):
        audit_recursive(feature, data, warmup=5, n_points=0)
    report = audit_recursive(feature, data, warmup=5, startups=(5, 99_999), n_points=2)
    assert 99_999 not in report.startups
    assert json.loads(json.dumps(report.to_dict(), allow_nan=False))["warmup"] == 5


# ------------------------------------------------------------------ CLI


def cli(*argv):
    parser = argparse.ArgumentParser()
    add_audit_parser(parser.add_subparsers(dest="command"))
    return run_audit(parser.parse_args(["audit", *argv]))


@pytest.fixture
def config_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "data": {"synthetic": {"symbols": SYMBOLS, "periods": 200, "seed": 7}},
                "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
            }
        )
    )
    return path


def test_cli_lookahead_passes_a_builtin_and_prints_json(config_file, capsys):
    assert cli("lookahead", str(config_file), "--n-signals", "5", "--json") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "pass" and out["n_sampled"] >= 5


def test_cli_recursive_uses_the_indicator_and_declared_warmup(config_file, capsys):
    assert cli("recursive", str(config_file), "--indicator", "ema:5", "--startups", "20,40,80") == 0
    assert "PASS" in capsys.readouterr().out
    # slow=20 is the declared warm-up: an EMA(30) is not converged by then
    code = cli("recursive", str(config_file), "--indicator", "ema:30", "--startups", "20,40,80")
    assert code == 1
    assert "BIASED" in capsys.readouterr().out


def test_cli_rejects_bad_input(config_file, tmp_path, capsys):
    assert cli("recursive", str(config_file)) == 2  # sma_crossover records nothing
    assert "records no values" in capsys.readouterr().err
    assert cli("recursive", str(config_file), "--indicator", "macd:12") == 2
    assert cli("lookahead", str(tmp_path / "missing.json")) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert cli("lookahead", str(bad)) == 2
