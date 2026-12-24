"""Strategy audits: planted leaks are flagged, causal strategies and indicators pass."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from datetime import UTC, datetime
from decimal import Decimal as D
from fractions import Fraction

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.strategy import Context, Strategy, build_strategy
from vietquant.cli.audit import add_audit_parser, run_audit
from vietquant.core.domain import NS_PER_DAY
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.features import indicators
from vietquant.research.lookahead import (
    Coverage,
    audit_lookahead,
    audit_recursive,
    indicator_feature,
    miss_probability,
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


def test_a_pass_says_when_the_strategy_never_received_the_run_data(world):
    data, instruments, config = world
    # built once from the full sample and handed over as an instance: every truncated run reuses
    # the same precomputed signal, so the audit cannot see the peek and must say so
    leaky = audit_lookahead(PeekNextClose(data), data, instruments, config, n_signals=6, seed=1)
    assert leaky.status == "pass" and leaky.received_data is False
    assert "never received the run's data" in leaky.message
    assert leaky.to_dict()["received_data"] is False
    fresh = audit_lookahead(PeekNextClose, data, instruments, config, n_signals=6, seed=1)
    assert fresh.status == "biased" and fresh.received_data is True
    builtin = audit_lookahead(
        lambda _data: build_strategy("buy_and_hold", {}), data, instruments, config, min_signals=1
    )
    assert builtin.received_data and "never received" not in builtin.message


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


# ------------------------------------------------------------------ coverage and sensitivity

SPARSE_K = 3


@pytest.fixture(scope="module")
def small():
    instruments, bars = synthetic_universe(
        ["AAA"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=40, seed=9
    )
    return MarketData.from_bars(bars), instruments, BacktestConfig(initial_cash=D(1_000_000))


class SparsePeek(Strategy):
    """Buys one share every bar, two before the ``SPARSE_K`` largest next-bar rises of the data
    it was built with: a look-ahead at exactly ``SPARSE_K`` decision times."""

    name = "sparse_peek"

    def __init__(self, data: MarketData) -> None:
        super().__init__()
        rows = data.rows("AAA")
        rises = sorted(
            ((float(b.close / a.close), a.ts_ns) for a, b in zip(rows, rows[1:], strict=False)),
            reverse=True,
        )
        self.peek = {ts for _, ts in rises[:SPARSE_K]}

    def on_bar(self, ctx: Context) -> None:
        ctx.order("AAA", D(2) if ctx.ts_ns in self.peek else D(1))


class Idle(Strategy):
    name = "idle"

    def on_bar(self, ctx: Context) -> None:
        pass


def detected_95_from(population: int, checked: int) -> int:
    """Smallest number of affected times a sample includes with probability >= 0.95 (scan)."""
    total = math.comb(population, checked)
    return next(
        k
        for k in range(1, population + 1)
        if Fraction(math.comb(population - k, checked), total) <= Fraction(1, 20)
    )


def test_miss_probability_is_the_share_of_samples_without_an_affected_time():
    population, checked = 8, 3
    samples = list(itertools.combinations(range(population), checked))
    for affected in range(population + 1):  # times 0 .. affected-1 are affected
        missed = sum(1 for s in samples if min(s) >= affected)
        assert miss_probability(population, checked, affected) == pytest.approx(
            missed / len(samples)
        )
    # review P04: a peek at 5 of 287 order times passed 8 of 12 seeds with n_signals=20
    assert miss_probability(287, 20, 5) == pytest.approx(0.695, abs=5e-4)
    for population in range(1, 25):
        for checked in range(1, population + 1):
            coverage = Coverage.of(population, checked, checked, 0)
            assert coverage.affected_for_95 == detected_95_from(population, checked)
    for bad in ((5, 6, 1), (5, 2, 6), (5, 2, -1), (5, True, 1)):
        with pytest.raises(ValueError):
            miss_probability(*bad)


def test_exhaustive_audit_finds_a_sparse_peek_that_a_sample_can_miss(small):
    data, instruments, config = small
    full = audit_lookahead(SparsePeek, data, instruments, config, n_signals=10_000)
    assert full.status == "biased" and full.scope == "exhaustive" and full.n_runs == 40
    signals = full.signal_coverage
    assert (signals.population, signals.requested, signals.checked) == (39, 10_000, 39)
    assert signals.differed == full.biased_entry_signals == SPARSE_K
    assert signals.miss_if_one == 0 and signals.affected_for_95 == 1
    assert full.quiet_coverage.scope == "empty" and full.quiet_coverage.miss_if_one is None
    assert full.checked_ts_ns == tuple(sorted(set(full.checked_ts_ns))) == data.timeline[:-1]

    reports = (
        audit_lookahead(SparsePeek, data, instruments, config, n_signals=5, seed=seed)
        for seed in range(20)
    )
    missed = next(r for r in reports if r.status == "pass")
    assert missed.scope == "sampled" and "cannot show" in missed.message
    sample = missed.signal_coverage
    assert (sample.population, sample.checked, sample.differed) == (39, 5, 0)
    assert sample.miss_if_one == pytest.approx(34 / 39)
    assert sample.affected_for_95 == detected_95_from(39, 5) == 17
    assert miss_probability(39, 5, SPARSE_K) > 0.5  # this sample size misses the peek more often
    payload = json.loads(json.dumps(missed.to_dict(), allow_nan=False))
    assert payload["scope"] == "sampled" and payload["coverage"]["signals"]["checked"] == 5
    assert payload["coverage"]["checked_times"] == payload["n_sampled"] == 5
    text = str(missed)
    assert "scope sampled" in text and "order times: 5 of 39 checked (sampled)" in text
    assert "not the probability that the strategy looks ahead" in text


def test_sample_size_at_and_just_below_the_number_of_order_times(small):
    data, instruments, config = small
    at = audit_lookahead(SparsePeek, data, instruments, config, n_signals=39)
    assert at.scope == "exhaustive" and at.signal_coverage.differed == SPARSE_K
    below = audit_lookahead(SparsePeek, data, instruments, config, n_signals=38)
    assert below.scope == "sampled" and below.signal_coverage.checked == below.n_sampled == 38
    assert below.signal_coverage.miss_if_one == pytest.approx(1 / 39)
    assert below.signal_coverage.affected_for_95 == 1  # 1/39 <= 1/20
    assert below.status == "biased"  # 38 of 39 cannot miss all three affected times


def test_no_decisions_or_no_checked_time_is_inconclusive(small):
    data, instruments, config = small
    idle = audit_lookahead(Idle, data, instruments, config)
    assert idle.status == "inconclusive" and idle.signal_coverage.scope == "empty"
    assert idle.signal_coverage.affected_for_95 is None
    quiet = idle.quiet_coverage
    assert (quiet.population, quiet.requested, quiet.checked, quiet.scope) == (39, 5, 5, "sampled")
    nothing = audit_lookahead(
        SparsePeek, data, instruments, config, n_signals=0, n_quiet=0, min_signals=0
    )
    assert nothing.status == "inconclusive" and "no decision time was checked" in nothing.message
    assert nothing.scope == "none" and nothing.n_runs == 1 and nothing.checked_ts_ns == ()
    assert nothing.signal_coverage.scope == "none" and nothing.signal_coverage.miss_if_one == 1
    assert nothing.signal_coverage.affected_for_95 is None


def test_decisions_before_every_symbol_started_are_not_checkable():
    instruments, bars = synthetic_universe(
        ["AAA", "BBB"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=12, seed=4
    )
    last = max(b.ts_ns for b in bars)
    data = MarketData.from_bars([b for b in bars if b.symbol == "AAA" or b.ts_ns == last])
    config = BacktestConfig(initial_cash=D(1_000_000))
    report = audit_lookahead(SparsePeek, data, instruments, config, min_signals=0)
    assert report.status == "inconclusive" and report.scope == "none"
    assert report.n_decision_times == 0 and report.n_runs == 1
    assert report.to_dict()["coverage"]["not_checkable"] == {
        "before_start": 11,
        "before_start_orders": 11,
    }
    assert "not checkable: 11 times before every symbol started (11 with orders)" in str(report)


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


def test_cli_lookahead_reports_scope_and_coverage(config_file, capsys):
    argv = ("lookahead", str(config_file), "--n-signals", "1000", "--n-quiet", "0", "--json")
    assert cli(*argv) == 0
    out = json.loads(capsys.readouterr().out)
    signals, quiet = out["coverage"]["signals"], out["coverage"]["quiet"]
    assert signals["scope"] == "exhaustive" and signals["checked"] == out["n_order_times"]
    assert signals["miss_if_one"] == 0 and signals["affected_for_95"] == 1
    assert quiet["scope"] == "none" and quiet["checked"] == 0
    assert quiet["population"] == out["n_decision_times"] - out["n_order_times"]
    assert out["scope"] == "sampled" and "cannot show" in out["message"]
    assert out["coverage"]["checked_times"] == out["n_sampled"] == out["n_runs"] - 1
    assert cli("lookahead", str(config_file), "--n-signals", "2") == 0
    text = capsys.readouterr().out
    assert "scope sampled" in text and "order times: 2 of" in text
    assert "missed with probability" in text and "not checkable: 0 times" in text


def test_cli_recursive_uses_the_indicator_and_declared_warmup(config_file, capsys):
    assert cli("recursive", str(config_file), "--indicator", "ema:5", "--startups", "20,40,80") == 0
    assert "PASS" in capsys.readouterr().out
    # slow=20 is the declared warm-up: an EMA(30) is not converged by then
    code = cli("recursive", str(config_file), "--indicator", "ema:30", "--startups", "20,40,80")
    assert code == 1
    assert "BIASED" in capsys.readouterr().out


def test_cli_recursive_json_writes_null_where_a_window_cannot_compute(config_file, capsys):
    # an SMA(30) needs 30 bars: the 20-bar windows (the declared warm-up) cannot compute it
    argv = ("recursive", str(config_file), "--indicator", "sma:30", "--startups", "20,40,80")
    assert cli(*argv, "--json") == 1
    report = json.loads(capsys.readouterr().out)["sma:30"]
    assert report["status"] == "biased"
    assert all(f["deviation_pct"]["20"] is None for f in report["fields"])
    assert all(f["deviation_pct"]["40"] == 0 for f in report["fields"])  # exact from 30 bars on


def test_cli_recursive_is_inconclusive_when_nothing_was_compared(config_file, capsys):
    # 200 bars: an SMA(500) has no value in any window or in the full history
    argv = ("recursive", str(config_file), "--indicator", "sma:500", "--warmup", "50")
    assert cli(*argv) == 3
    assert "INCONCLUSIVE" in capsys.readouterr().out
    assert cli(*argv, "--indicator", "ema:5") == 3  # one feature checked, one not


def test_cli_rejects_bad_input(config_file, tmp_path, capsys):
    assert cli("recursive", str(config_file)) == 2  # sma_crossover records nothing
    assert "records no values" in capsys.readouterr().err
    assert cli("recursive", str(config_file), "--indicator", "macd:12") == 2
    assert cli("lookahead", str(tmp_path / "missing.json")) == 2
    missing = f"cannot read {tmp_path / 'missing.json'}: No such file or directory"
    assert missing in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert cli("lookahead", str(bad)) == 2
