"""fast.sweep: random subsets, conditions, thread/process engines equal to serial."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")

from vietquant.fast import Panel, sweep  # noqa: E402
from vietquant.research.study import Study  # noqa: E402


@pytest.fixture(scope="module")
def panel() -> Panel:
    rng = np.random.default_rng(11)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (300, 3)), axis=0))
    return Panel.from_arrays(close * 0.999, close, ["A", "B", "C"])


@pytest.fixture(autouse=True)
def _tiny_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Probe one set at a time so these small grids really reach the worker pool."""
    from vietquant.fast import grid

    monkeypatch.setattr(grid, "_PROBES", (1, 2))


GRID = {"fast": list(range(3, 15)), "slow": list(range(10, 40, 3))}


def _same(a, b) -> None:
    assert a.sets == b.sets
    assert a.table.to_dict() == b.table.to_dict()


def test_condition_matches_the_filtered_cartesian_product(panel: Panel) -> None:
    kept = [(f, s) for f in GRID["fast"] for s in GRID["slow"] if f < s]
    for condition in ("fast < slow", lambda p: p["fast"] < p["slow"]):
        result = sweep(panel, "sma_crossover", GRID, condition=condition)
        assert [(p["fast"], p["slow"]) for p in result.sets] == kept
    with pytest.raises(ValueError, match="rejected every"):
        sweep(panel, "sma_crossover", GRID, condition="fast > 999")


def test_random_search_returns_a_seeded_distinct_subset(panel: Panel) -> None:
    a = sweep(panel, "sma_crossover", GRID, condition="fast < slow", search="random", n=15, seed=3)
    b = sweep(panel, "sma_crossover", GRID, condition="fast < slow", search="random", n=15, seed=3)
    c = sweep(panel, "sma_crossover", GRID, condition="fast < slow", search="random", n=15, seed=4)
    _same(a, b)
    assert len(a.sets) == 15 == a.n_trials
    assert len({(p["fast"], p["slow"]) for p in a.sets}) == 15
    assert a.sets != c.sets
    assert all(p["fast"] < p["slow"] for p in a.sets)
    full = sweep(panel, "sma_crossover", GRID, condition="fast < slow")
    index = {(p["fast"], p["slow"]): i for i, p in enumerate(full.sets)}
    # a random subset's rows are the full grid's rows for the same parameter sets
    for row, params in zip(a.table.rows(), a.sets, strict=True):
        assert (
            row["sharpe"]
            == list(full.table.rows())[index[(params["fast"], params["slow"])]]["sharpe"]
        )
    for bad in (
        {"search": "random"},
        {"search": "random", "n": 10_000},
        {"n": 3},
        {"search": "sobol"},
    ):
        with pytest.raises(ValueError):
            sweep(panel, "sma_crossover", GRID, **bad)


@pytest.mark.parametrize("engine", ["thread", "process"])
def test_parallel_sweep_equals_serial(panel: Panel, engine: str) -> None:
    serial = sweep(panel, "sma_crossover", GRID, condition="fast < slow", costs_bps=3)
    parallel = sweep(
        panel, "sma_crossover", GRID, condition="fast < slow", costs_bps=3, workers=3, engine=engine
    )
    _same(serial, parallel)
    assert serial.expected_max_sharpe == parallel.expected_max_sharpe


def test_parallel_batched_and_per_set_paths_equal_serial(panel: Panel) -> None:
    grid = {"window": [10, 15, 20, 30, 40, 60], "entry": [1.0, 1.5, 2.0]}
    serial = sweep(panel, "zscore_reversion", grid, batched=True)
    _same(serial, sweep(panel, "zscore_reversion", grid, batched=True, workers=2, engine="thread"))
    _same(serial, sweep(panel, "zscore_reversion", grid, batched=True, workers=2))
    per_set = sweep(panel, "xs_momentum", {"lookback": [30, 40, 60, 90], "top": [1, 2]})
    _same(
        per_set,
        sweep(panel, "xs_momentum", {"lookback": [30, 40, 60, 90], "top": [1, 2]}, workers=2),
    )


def test_parallel_sweep_records_every_set_in_the_study(panel: Panel, tmp_path) -> None:
    study = Study.open("sw", path=tmp_path / "s.db")
    result = sweep(
        panel, "sma_crossover", GRID, condition="fast < slow", search="random", n=10,
        workers=2, engine="thread", study=study,
    )  # fmt: skip
    assert study.n_trials == 10 == result.n_trials


def test_sweep_on_a_sealed_study_needs_market_time_before_the_seal(tmp_path) -> None:
    """P13: a panel reaching the seal, or with row-number timestamps, is refused before any
    condition, signal or simulation runs; one that ends before the seal is recorded."""
    study = Study.open("p13", path=tmp_path / "s.db")
    cut = study.seal("2020-08-01")
    closes = 100 + np.sin(np.arange(100)).reshape(-1, 1)
    days = np.arange(100, dtype=np.int64) * 86_400 * 10**9
    grid = {"fast": [3, 5], "slow": [11, 14]}
    seen: list[dict] = []

    def keep(params: dict) -> bool:
        seen.append(params)
        return True

    spanning = Panel.from_arrays(closes * 0.999, closes, ["A"], ts_ns=cut - days[80] + days)
    with pytest.raises(ValueError, match="at or after the seal"):
        sweep(spanning, "sma_crossover", grid, study=study, condition=keep)
    for stamps in (None, np.arange(100)):
        ordinal = Panel.from_arrays(closes * 0.999, closes, ["A"], ts_ns=stamps)
        with pytest.raises(ValueError, match="row numbers"):
            sweep(ordinal, "sma_crossover", grid, study=study, condition=keep)
    assert seen == [] and study.n_trials == 0
    before = Panel.from_arrays(closes * 0.999, closes, ["A"], ts_ns=cut - days[-1] - 1 + days)
    sweep(before, "sma_crossover", grid, study=study, condition=keep)
    assert len(seen) == 4 and study.n_trials == 4
    assert all(t.timestamps[-1] < cut for t in study.trials())
    assert study.report().lockbox["trials_touching_lockbox"] == 0


def test_explicit_nanosecond_market_times_are_not_inferred_from_spacing(tmp_path):
    study = Study.open("ticks", path=tmp_path / "s.db")
    cut = study.seal("2020-08-01")
    stamps = cut + np.arange(-100, 0, dtype=np.int64)
    close = 100 + np.sin(np.arange(100))
    panel = Panel.from_arrays(close, close, ts_ns=stamps)
    sweep(panel, "sma_crossover", {"fast": [3, 5], "slow": [11]}, study=study)
    assert study.n_trials == 2 and all(t.timestamps[-1] == cut - 1 for t in study.trials())


def test_process_engine_rejects_unpicklable_signal(panel: Panel) -> None:
    def local(p, fast):  # a closure is not picklable
        return np.full(p.shape, 0.1)

    with pytest.raises(ValueError, match="picklable"):
        sweep(panel, local, {"fast": [1, 2]}, workers=2, engine="process")
    assert sweep(panel, local, {"fast": [1, 2]}, workers=2, engine="thread").n_trials >= 1


@pytest.fixture(scope="module")
def ohlc_panel() -> Panel:
    rng = np.random.default_rng(21)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, (320, 3)), axis=0))
    open_ = close * (1 + rng.normal(0, 0.003, close.shape))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.006, close.shape)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.006, close.shape)))
    return Panel.from_arrays(open_, close, ["A", "B", "C"], high=high, low=low)


STOP_GRID = {"fast": [5, 10], "slow": [30], "sl": [0.02, 0.05, 0.1], "tp": [0.03, 0.08]}


def test_stop_parameters_sweep_equals_backtest_per_set(ohlc_panel: Panel) -> None:
    from vietquant.fast import StopSpec, backtest, signal

    result = sweep(ohlc_panel, "sma_crossover", STOP_GRID, costs_bps=4, slippage_bps=2)
    assert result.n_trials == 2 * 3 * 2
    metrics = result.table.to_dict()
    exact_stops = 0
    for i, params in enumerate(result.sets):
        weights = signal("sma_crossover", ohlc_panel, fast=params["fast"], slow=params["slow"])
        spec = StopSpec(sl=params["sl"], tp=params["tp"])
        direct = backtest(ohlc_panel, weights, costs_bps=4, slippage_bps=2, stops=spec)
        assert metrics["final_equity"][i] == pytest.approx(direct.equity[-1], rel=1e-9)
        assert metrics["sharpe"][i] == pytest.approx(direct.stats["sharpe"], rel=1e-6)
        exact_stops += direct.trades is not None and len(direct.trades["set"]) > 0
    assert exact_stops > 0
    # the stops actually bite: the same signals without stops give different equity
    plain = sweep(
        ohlc_panel, "sma_crossover", {"fast": [5, 10], "slow": [30]}, costs_bps=4, slippage_bps=2
    )
    assert plain.table.to_dict()["final_equity"][0] not in metrics["final_equity"]


@pytest.mark.parametrize("engine", ["thread", "process"])
def test_stop_sweep_parallel_equals_serial(ohlc_panel: Panel, engine: str) -> None:
    grid = {**STOP_GRID, "tsl": [0.04, 0.08], "time_bars": [15, 40]}
    serial = sweep(ohlc_panel, "sma_crossover", grid, costs_bps=3, condition="fast < slow")
    parallel = sweep(
        ohlc_panel,
        "sma_crossover",
        grid,
        costs_bps=3,
        condition="fast < slow",
        workers=3,
        engine=engine,
    )
    _same(serial, parallel)


def test_stop_sweep_invalid_values_and_static_stops(ohlc_panel: Panel) -> None:
    from vietquant.fast import StopSpec

    with pytest.raises(ValueError, match="parameter set"):
        sweep(ohlc_panel, "sma_crossover", {"fast": [5, 10], "slow": [30], "sl": [0.05, -1.0]})
    skipped = sweep(
        ohlc_panel,
        "sma_crossover",
        {"fast": [5, 10], "slow": [30], "sl": [0.05, -1.0]},
        skip_invalid=True,
    )
    assert skipped.n_trials == 2 and len(skipped.skipped) == 2
    static = sweep(
        ohlc_panel, "sma_crossover", {"fast": [5, 10], "slow": [30]}, stops=StopSpec(sl=0.05)
    )
    explicit = sweep(ohlc_panel, "sma_crossover", {"fast": [5, 10], "slow": [30], "sl": [0.05]})
    assert static.table.to_dict()["final_equity"] == explicit.table.to_dict()["final_equity"]


def test_auto_engine_equals_serial_whether_or_not_it_fans_out(
    ohlc_panel: Panel, monkeypatch: pytest.MonkeyPatch
) -> None:
    from vietquant.fast import grid

    assert grid._pays(1.0, 2.0) and not grid._pays(1.9, 2.0)
    serial = sweep(ohlc_panel, "sma_crossover", STOP_GRID, costs_bps=3)
    monkeypatch.setattr(grid, "_AUTO_MIN_CELLS", 0)
    monkeypatch.setattr(grid, "_pays", lambda parallel_s, serial_s: False)
    _same(serial, sweep(ohlc_panel, "sma_crossover", STOP_GRID, costs_bps=3, workers=3))
    monkeypatch.setattr(grid, "_pays", lambda parallel_s, serial_s: True)
    monkeypatch.setattr(grid, "_MIN_TASK_S", 0.0)
    monkeypatch.setattr(grid, "_AUTO_MIN_CELLS", 0)
    _same(serial, sweep(ohlc_panel, "sma_crossover", STOP_GRID, costs_bps=3, workers=3))


def test_pool_decision_and_task_sizing() -> None:
    from vietquant.research import _pool

    assert not _pool.worth_parallel(0.05, 4)  # a 50 ms sweep never repays a process pool
    assert _pool.worth_parallel(20.0, 4)
    assert _pool.n_tasks(0.2, 8) == 2  # tasks stay >= ~100 ms
    assert _pool.n_tasks(100.0, 4) == 16
    assert _pool.n_tasks(0.0, 4) == 1


# ----------------------------------------------------------------- numba simulation engine


def _equal(a, b) -> None:
    """Sweep results from two simulators: rows agree to 1e-12 relative (as Fast-2's parity)."""
    assert a.sets == b.sets
    ta, tb = a.table.to_dict(), b.table.to_dict()
    for key in ("final_equity", "total_return", "max_drawdown", "annual_turnover"):
        x, y = np.array(ta[key], dtype=float), np.array(tb[key], dtype=float)
        assert np.allclose(x, y, rtol=1e-12, atol=1e-12), key
    assert np.allclose(
        np.array(ta["sharpe"], dtype=float), np.array(tb["sharpe"], dtype=float), rtol=1e-9
    )


def test_sim_engine_validation_and_numpy_core_equivalence(ohlc_panel: Panel) -> None:
    with pytest.raises(ValueError, match="sim_engine"):
        sweep(ohlc_panel, "sma_crossover", GRID, sim_engine="gpu")
    # the order-driven NumPy core (no numba needed) equals the dense engine for plain weights
    dense = sweep(ohlc_panel, "sma_crossover", {"fast": [4, 8], "slow": [20, 30]})
    from vietquant.fast import portfolio

    assert portfolio._resolve_engine("numpy") == "numpy"
    core = sweep(ohlc_panel, "sma_crossover", {"fast": [4, 8], "slow": [20, 30]}, sim_engine="auto")
    _equal(dense, core)


def test_sim_engine_numba_equals_numpy_serial_and_parallel(ohlc_panel: Panel) -> None:
    pytest.importorskip("numba", reason="numba is an optional accelerator")
    grid = {**STOP_GRID, "tsl": [0.05, 0.1], "time_bars": [20, 60]}
    kwargs = {"costs_bps": 4, "slippage_bps": 2, "condition": "fast < slow"}
    reference = sweep(ohlc_panel, "sma_crossover", grid, **kwargs)
    compiled = sweep(ohlc_panel, "sma_crossover", grid, sim_engine="numba", **kwargs)
    _equal(reference, compiled)
    for engine in ("thread", "process"):
        parallel = sweep(
            ohlc_panel,
            "sma_crossover",
            grid,
            sim_engine="numba",
            workers=3,
            engine=engine,
            **kwargs,
        )
        _same(compiled, parallel)  # workers never change a numba result
    plain = sweep(ohlc_panel, "sma_crossover", {"fast": [4, 8], "slow": [20, 30]})
    _equal(
        plain,
        sweep(ohlc_panel, "sma_crossover", {"fast": [4, 8], "slow": [20, 30]}, sim_engine="numba"),
    )


def test_sim_engine_numba_without_numba_names_the_extra(ohlc_panel: Panel) -> None:
    import importlib.util

    if importlib.util.find_spec("numba") is not None:
        pytest.skip("numba is installed")
    with pytest.raises(ModuleNotFoundError, match="jit"):
        sweep(ohlc_panel, "sma_crossover", GRID, sim_engine="numba")
