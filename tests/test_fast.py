"""Vectorised engine: parity with the event engine, causality, costs, signals and sweeps."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="install the optional fast extra")

from vietquant import analytics  # noqa: E402
from vietquant.data.bars import MarketData, synthetic_universe, write_bars_csv  # noqa: E402
from vietquant.fast import Panel, backtest, signal, sweep  # noqa: E402
from vietquant.fast.signals import SIGNALS  # noqa: E402
from vietquant.lab import run_backtest_config  # noqa: E402

SYMBOLS = [f"S{i}" for i in range(6)]
PERIODS = 300
COSTS = {"commission_bps": 5, "sell_tax_bps": 10, "slippage_bps": 3}

CASES = {
    "sma_crossover": {"fast": 5, "slow": 20},
    "xs_momentum": {"lookback": 30, "skip": 5, "top": 2, "bottom": 2, "rebalance_every": 7},
    "zscore_reversion": {"window": 15, "entry": 1.5, "exit": 0.3},
    "inverse_volatility": {"window": 30, "rebalance_every": 10},
}


@pytest.fixture(scope="module")
def bars() -> list:
    _, rows = synthetic_universe(
        SYMBOLS, start=datetime(2019, 1, 1, tzinfo=UTC), periods=PERIODS, seed=7
    )
    return rows


@pytest.fixture(scope="module")
def csv_path(bars: list, tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("fast") / "bars.csv"
    with path.open("w", encoding="utf-8") as stream:
        write_bars_csv(bars, stream)
    return path


@pytest.fixture(scope="module")
def panel(bars: list) -> Panel:
    return Panel.from_market_data(MarketData.from_bars(bars))


def _config(csv_path: Path, name: str, params: dict, *, costs: bool, lot: str, tick: str) -> dict:
    spec: dict = {
        "data": {
            "csv": str(csv_path),
            "instruments": {s: {"tick_size": tick, "lot_size": lot} for s in SYMBOLS},
        },
        "strategy": {"name": name, "params": params},
        # leverage 3 so the event engine never rejects a fill that drifted past 1x at the open
        "account": {"initial_cash": "1000000", "allow_short": True, "max_leverage": "3"},
    }
    if costs:
        spec["costs"] = {
            "commission_bps": str(COSTS["commission_bps"]),
            "sell_tax_bps": str(COSTS["sell_tax_bps"]),
        }
        spec["slippage"] = {"model": "fixed_bps", "bps": str(COSTS["slippage_bps"])}
    return spec


def _fast_kwargs(costs: bool) -> dict:
    if not costs:
        return {}
    return {
        "costs_bps": COSTS["commission_bps"],
        "sell_tax_bps": COSTS["sell_tax_bps"],
        "slippage_bps": COSTS["slippage_bps"],
    }


@pytest.mark.parametrize("costs", [False, True])
@pytest.mark.parametrize("name", sorted(CASES))
def test_parity_with_event_engine_fractional_lots(
    name: str, costs: bool, csv_path: Path, panel: Panel
) -> None:
    """Fractional lots, no participation cap, same costs: equity agrees to rounding error."""
    run = run_backtest_config(
        _config(csv_path, name, CASES[name], costs=costs, lot="0.000001", tick="0.0000001")
    )
    assert not [w for w in run.result.warnings if "rejected" in w]
    assert len(run.result.fills) > 20  # the case really trades
    result = backtest(panel, signal(name, panel, **CASES[name]), **_fast_kwargs(costs))
    event = np.array([float(x) for x in run.result.equity])
    assert len(event) == len(result.equity)
    assert np.abs(result.equity / event - 1.0).max() < 1e-8


def test_integer_lot_residual_is_small(csv_path: Path, panel: Panel) -> None:
    """With whole-share lots and a 0.01 tick the event engine rounds; the gap stays tiny."""
    name = "xs_momentum"
    run = run_backtest_config(
        _config(csv_path, name, CASES[name], costs=True, lot="1", tick="0.01")
    )
    result = backtest(panel, signal(name, panel, **CASES[name]), **_fast_kwargs(True))
    event = np.array([float(x) for x in run.result.equity])
    assert np.abs(result.equity / event - 1.0).max() < 2e-3


def test_timing_decision_at_close_execution_at_next_open() -> None:
    open_ = np.array([[10.0], [11.0], [12.0], [13.0]])
    close = np.array([[10.5], [11.5], [12.5], [13.5]])
    weights = np.full((4, 1), np.nan)
    weights[0, 0] = 1.0  # decided at close 0 -> bought at open 1
    result = backtest({"open": open_, "close": close}, weights, initial_cash=1000.0)
    shares = 1000.0 / 10.5  # sized at the decision close
    assert result.equity[0] == 1000.0
    assert result.equity[1] == pytest.approx(1000.0 - shares * 11.0 + shares * 11.5)
    assert result.equity[3] == pytest.approx(1000.0 + shares * (13.5 - 11.0))
    assert result.turnover[0] == 0.0 and result.turnover[1] == pytest.approx(shares * 11 / 1000)
    assert result.turnover[2] == 0.0
    assert len(result.returns) == 3


def test_causality_future_prices_do_not_change_the_past(panel: Panel) -> None:
    cut = 200
    short = Panel.from_arrays(panel.open[:cut], panel.close[:cut], panel.symbols, panel.ts_ns[:cut])
    for name, params in CASES.items():
        full_w, short_w = signal(name, panel, **params), signal(name, short, **params)
        assert np.array_equal(full_w[:cut], short_w, equal_nan=True), name
    w = signal("xs_momentum", panel, **CASES["xs_momentum"])
    a = backtest(panel, w, costs_bps=5)
    b = backtest(short, w[:cut], costs_bps=5)
    assert np.allclose(a.equity[:cut], b.equity, rtol=0, atol=1e-9)


def test_costs_reduce_equity_by_the_accounted_amount() -> None:
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (50, 3)), axis=0))
    open_ = close * (1 + rng.normal(0, 0.002, close.shape))
    weights = np.full(close.shape, 1 / 3)
    free = backtest({"open": open_, "close": close}, weights)
    paid = backtest({"open": open_, "close": close}, weights, costs_bps=10)
    assert paid.equity[-1] < free.equity[-1]
    # no slippage: commission is exactly 10 bps of the traded notional at the open
    traded = (paid.turnover * np.concatenate([[1.0], paid.equity[:-1]])).sum()
    gap = free.equity[-1] - paid.equity[-1]
    assert 0.9 * traded * 1e-3 < gap < 1.5 * traded * 1e-3
    assert paid.stats["annual_turnover"] > 0


def test_stats_match_analytics(panel: Panel) -> None:
    result = backtest(panel, signal("inverse_volatility", panel, window=30), costs_bps=5)
    equity = result.equity.tolist()
    assert result.stats["sharpe"] == pytest.approx(
        analytics.sharpe_ratio(analytics.simple_returns(equity))
    )
    assert result.stats["max_drawdown"] == pytest.approx(analytics.max_drawdown(equity)[0])
    weights_gross = np.abs(result.weights).sum(axis=1)
    assert weights_gross.max() < 1.0 + 1e-9
    assert len(result.to_table()) == PERIODS


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda p: backtest(p, np.zeros((3, 6))), "shape"),
        (lambda p: backtest(p, np.full(p.shape, np.inf)), "infinities"),
        (lambda p: backtest(p, np.zeros(p.shape), costs_bps=-1), "costs_bps"),
        (lambda p: backtest(p, np.zeros(p.shape), initial_cash=0), "initial_cash"),
        (lambda p: signal("sma_crossover", p, fast=30, slow=20), "fast must be smaller"),
        (lambda p: signal("xs_momentum", p, top=5, bottom=5), "exceeds"),
        (lambda p: signal("zscore_reversion", p, entry=0.2, exit=0.5), "entry > exit"),
        (lambda p: signal("nope", p), "unknown signal"),
        (lambda p: signal("sma_crossover", p, symbols=["ZZZ"]), "unknown symbols"),
    ],
)
def test_rejected_input(call, match: str, panel: Panel) -> None:
    with pytest.raises(ValueError, match=match):
        call(panel)


def test_panel_rejects_ragged_and_bad_prices(bars: list) -> None:
    ragged = [b for b in bars if not (b.symbol == "S0" and b.ts_ns == bars[0].ts_ns)]
    with pytest.raises(ValueError, match="S0 lacks bars"):
        Panel.from_market_data(MarketData.from_bars(ragged))
    with pytest.raises(ValueError, match="positive"):
        Panel.from_arrays(np.zeros((3, 1)), np.ones((3, 1)))
    with pytest.raises(ValueError, match="at least 2|T >= 2"):
        Panel.from_arrays(np.ones((1, 1)), np.ones((1, 1)))


def test_ruin_raises() -> None:
    close = np.array([[100.0], [100.0], [1.0], [1.0]])
    weights = np.full((4, 1), np.nan)
    weights[0, 0] = -5.0  # 5x short into a 100x rally of the loss
    close[2, 0] = 400.0
    with pytest.raises(ValueError, match="ruin"):
        backtest({"open": close, "close": close}, weights)


def test_sweep_matches_individual_backtests(panel: Panel) -> None:
    grid = {"fast": [3, 5, 8], "slow": [20, 30]}
    result = sweep(panel, "sma_crossover", grid, costs_bps=5)
    assert len(result.table) == 6 and result.n_trials == 6
    for i, params in enumerate(result.sets):
        single = backtest(panel, signal("sma_crossover", panel, **params), costs_bps=5)
        assert result.table["sharpe"][i] == pytest.approx(single.stats["sharpe"], abs=1e-9)
        assert result.table["max_drawdown"][i] == pytest.approx(single.stats["max_drawdown"])
        assert result.table["final_equity"][i] == pytest.approx(single.equity[-1])


def test_sma_grid_sweep_equals_the_per_set_signal_path(panel: Panel) -> None:
    from vietquant.fast.signals import sma_crossover, sma_crossover_batch

    grid = {"fast": [2, 5, 9, 14], "slow": [20, 31, PERIODS - 1]}
    fixed = {"gross": 0.7, "symbols": SYMBOLS[:4]}
    fast = sweep(panel, "sma_crossover", grid, fixed=fixed, costs_bps=5, slippage_bps=3)
    plain = sweep(panel, sma_crossover, grid, fixed=fixed, costs_bps=5, slippage_bps=3)
    assert fast.sets == plain.sets
    for name in ("final_equity", "sharpe", "max_drawdown", "annual_turnover", "dsr"):
        assert fast.table[name] == pytest.approx(plain.table[name], rel=1e-12, abs=1e-12)
    pairs = [(2, 20), (14, PERIODS - 1), (5, 31)]
    batch = sma_crossover_batch(
        panel, [f for f, _ in pairs], [s for _, s in pairs], fixed["symbols"], 0.7
    )
    for i, (f, s) in enumerate(pairs):
        single = sma_crossover(panel, f, s, fixed["symbols"], 0.7)
        assert np.array_equal(batch[i], single, equal_nan=True)


def test_order_driven_simulation_matches_the_bar_by_bar_loop(panel: Panel) -> None:
    from vietquant.fast import engine

    rng = np.random.default_rng(3)
    shape = (5, PERIODS, len(SYMBOLS))
    weights = np.where(rng.random(shape) < 0.01, rng.normal(0.2, 0.3, shape), np.nan)
    weights[1] = np.nan  # a set that never orders
    weights[2, ::7] = 0.1  # a set that orders on whole rows
    costs = {"initial_cash": 1e6, "costs_bps": 5.0, "slippage_bps": 3.0, "sell_tax_bps": 10.0}
    dense = engine._simulate_dense(panel, weights, 1e6, 5.0, 3.0, 10.0, keep_weights=False)
    both = engine.simulate(panel, weights, **costs)
    assert both[2] is None
    assert np.allclose(dense[0], both[0], rtol=1e-12, atol=0)
    assert np.allclose(dense[1], both[1], rtol=1e-12, atol=1e-15)


def test_order_driven_path_keeps_the_same_weights_bit_for_bit(panel: Panel) -> None:
    from vietquant.fast import engine

    rng = np.random.default_rng(7)
    weights = np.where(rng.random((1, PERIODS, len(SYMBOLS))) < 0.02, 0.15, np.nan)
    args = (1e6, 5.0, 3.0, 10.0)
    dense = engine._simulate_dense(panel, weights, *args, keep_weights=True)
    costs = dict(
        zip(("initial_cash", "costs_bps", "slippage_bps", "sell_tax_bps"), args, strict=True)
    )
    stepped = engine.simulate(panel, weights, keep_weights=True, **costs)
    assert (~np.isnan(weights)).any(axis=2).sum() * engine._SPARSE_RATIO <= PERIODS  # order path
    for a, b in zip(dense, stepped, strict=True):
        assert a.tobytes() == b.tobytes()


def test_batched_zscore_sweep_equals_scalar_signals(panel: Panel) -> None:
    grid = {"window": [10, 20], "entry": [1.2, 2.0], "exit": [0.0, 0.5]}
    batched = sweep(panel, "zscore_reversion", grid, batched=True, costs_bps=5)
    looped = sweep(panel, "zscore_reversion", grid, costs_bps=5)
    assert batched.sets == looped.sets
    assert batched.table["final_equity"] == pytest.approx(looped.table["final_equity"])
    one = signal("zscore_reversion", panel, window=10, entry=1.2, exit=0.5)
    many = signal("zscore_reversion", panel, window=[10, 20], entry=[1.2, 1.2], exit=[0.5, 0.5])
    assert np.array_equal(one, many[0], equal_nan=True)


def test_sweep_deflated_sharpe_and_invalid_sets(panel: Panel) -> None:
    grid = {"fast": [3, 5, 25], "slow": [20, 30]}
    with pytest.raises(ValueError, match=r"parameter set \{'fast': 25, 'slow': 20\}"):
        sweep(panel, "sma_crossover", grid)
    result = sweep(panel, "sma_crossover", grid, skip_invalid=True)
    assert result.skipped == ({"fast": 25, "slow": 20},)
    assert len(result.sets) == 5
    dsr = [d for d in result.table["dsr"] if d is not None]
    assert dsr and all(0.0 <= d <= 1.0 for d in dsr)
    assert result.expected_max_sharpe == pytest.approx(
        analytics.expected_max_sharpe(result.n_trials, result.sr_variance)
    )
    best = result.best("sharpe")
    assert best["sharpe"] == max(s for s in result.table["sharpe"] if s is not None)
    with pytest.raises(ValueError, match="at least two"):
        sweep(panel, "sma_crossover", {"fast": [3], "slow": [20]})


def test_every_builtin_signal_is_registered() -> None:
    from vietquant.backtest.strategy import STRATEGIES

    assert set(SIGNALS) == set(STRATEGIES) - {"buy_and_hold"}


def test_import_without_numpy_names_the_extra() -> None:
    code = (
        "import sys; sys.modules['numpy'] = None\n"
        "import vietquant.fast\n"
        "try:\n    vietquant.fast.backtest\n"
        "except ModuleNotFoundError as e:\n    print(str(e))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "vietquant[fast]" in out.stdout


def test_bench_quick_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import argparse

    from vietquant.cli.bench import add_bench_parser, run_bench

    parser = argparse.ArgumentParser()
    add_bench_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(
        ["bench", "--quick", "--only", "book", "--json", "--out", str(tmp_path)]
    )
    assert run_bench(args) == 0
    report = json.loads(capsys.readouterr().out)
    row = report["results"][0]
    assert row["suite"] == "book" and row["rate"] > 0 and report["machine"]["python"]
    machine = report["machine"]
    assert report["warmup"] == 1
    assert machine["code_version"] and machine["native"] and machine["gc"]["threshold"]
    assert len(machine["load_average"]) == len(machine["load_average_end"]) == 3
    assert (tmp_path / "bench-quick.json").exists() and (tmp_path / "bench-quick.md").exists()
    bad = parser.parse_args(["bench", "--quick", "--repeats", "0"])
    assert run_bench(bad) == 2
