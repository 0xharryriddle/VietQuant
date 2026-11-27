"""optimize(): lab configs, parallel == serial, caching, study accounting, timeouts."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from vietquant.research.optimize import (
    FastEvaluator,
    OptimizeError,
    ResultCache,
    apply_params,
    optimize,
)
from vietquant.research.search import Float, Int, Space
from vietquant.research.study import Study

np = pytest.importorskip("numpy")

LAB = {
    "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 300, "seed": 5}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}},
}
SPACE = Space({"fast": Int(3, 15), "slow": Int(16, 60)})


def bowl(params: dict) -> float:
    return -((params["x"] - 0.3) ** 2) - (params["k"] - 7) ** 2 / 100


def with_returns(params: dict) -> dict:
    rng = np.random.default_rng(int(params["k"]))
    r = rng.normal(params["x"] * 1e-3, 1e-2, 60)
    return {"returns": r.tolist(), "value": float(r.mean())}


def _signature(result) -> list:
    return [(t.params, t.budget, t.score, t.metrics, t.error) for t in result.trials]


def test_apply_params_paths_and_rejection() -> None:
    out = apply_params(LAB, {"fast": 9, "costs.bps": 5, "account.initial_cash": "5000"})
    assert out["strategy"]["params"] == {"fast": 9, "slow": 20}
    assert out["costs"] == {"bps": 5} and out["account"]["initial_cash"] == "5000"
    assert LAB["strategy"]["params"]["fast"] == 5  # input untouched
    with pytest.raises(OptimizeError, match="data"):
        apply_params(LAB, {"data.synthetic.seed": 1})


def test_lab_config_search_finds_a_usable_best_and_counts_trials(tmp_path: Path) -> None:
    study = Study.open("lab", path=tmp_path / "s.db")
    result = optimize(
        LAB, SPACE, sampler="tpe", n_trials=15, objective="sharpe", seed=3, study=study
    )
    assert result.n_trials == len(result.trials) == 15
    assert result.n_evaluated + result.n_cached == 15  # repeated points run once
    assert study.n_trials == 15 == result.n_recorded  # every evaluation is a Study trial
    best = max(t.score for t in result.trials if t.score is not None)
    assert result.best_score == best
    assert result.table().rows()  # tabular view works
    assert set(result.best_params) == {"fast", "slow"}
    assert {t.source for t in study.trials(with_returns=False)} == {"optimize:tpe"}


def test_invalid_parameter_sets_are_not_study_trials(tmp_path: Path) -> None:
    study = Study.open("bad", path=tmp_path / "s.db")
    space = Space({"fast": Int(10, 40), "slow": Int(5, 30)})  # many fast >= slow
    result = optimize(LAB, space, sampler="random", n_trials=20, seed=1, study=study)
    assert result.n_invalid > 0
    assert study.n_trials == result.n_trials - result.n_invalid == result.n_recorded
    with pytest.raises(OptimizeError, match="no trial produced a usable score"):
        optimize(LAB, Space({"fast": Int(30, 40), "slow": Int(5, 10)}), n_trials=5)


@pytest.mark.parametrize("engine", ["thread", "process"])
def test_parallel_results_equal_serial_bit_for_bit(engine: str) -> None:
    for sampler in ("random", {"name": "tpe", "batch_size": 4}):
        serial = optimize(LAB, SPACE, sampler=sampler, n_trials=16, seed=9)
        parallel = optimize(
            LAB, SPACE, sampler=sampler, n_trials=16, seed=9, workers=3, engine=engine
        )
        assert _signature(serial) == _signature(parallel)
        assert serial.best_params == parallel.best_params


def test_process_engine_runs_module_level_callables_and_rejects_closures() -> None:
    space = Space({"x": Float(-1, 1), "k": Int(1, 15)})
    serial = optimize(bowl, space, sampler="lhs", n_trials=24, seed=2)
    parallel = optimize(bowl, space, sampler="lhs", n_trials=24, seed=2, workers=2)
    assert _signature(serial) == _signature(parallel)
    offset = 1.0
    with pytest.raises(OptimizeError, match="picklable"):
        optimize(lambda p: p["x"] + offset, space, n_trials=4, workers=2, engine="process")


def test_cache_skips_finished_evaluations_and_keys_on_data(tmp_path: Path) -> None:
    path = tmp_path / "cache.jsonl"
    first = optimize(LAB, SPACE, sampler="lhs", n_trials=10, seed=1, cache=path)
    assert first.n_evaluated == 10 and first.n_cached == 0
    again = optimize(LAB, SPACE, sampler="lhs", n_trials=10, seed=1, cache=path)  # reloads the file
    assert again.n_evaluated == 0 and again.n_cached == 10
    assert _signature(first) == _signature(again)
    other_data = {
        **LAB,
        "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 300, "seed": 6}},
    }
    changed = optimize(
        other_data, SPACE, sampler="lhs", n_trials=10, seed=1, cache=ResultCache(path)
    )
    assert changed.n_cached == 0 and changed.n_evaluated == 10  # different data fingerprint
    assert len(ResultCache(path)) == 20


def test_cached_trials_still_count_in_the_study(tmp_path: Path) -> None:
    study = Study.open("c", path=tmp_path / "s.db")
    cache = ResultCache()
    for _ in range(2):
        optimize(LAB, SPACE, sampler="lhs", n_trials=6, seed=1, cache=cache, study=study)
    assert study.n_trials == 12  # a re-look at the same configs is still a look


def test_callable_cache_needs_a_fingerprint() -> None:
    space = Space({"x": Float(-1, 1), "k": Int(1, 15)})
    with pytest.raises(OptimizeError, match="fingerprint"):
        optimize(bowl, space, n_trials=3, cache=True)
    cache = ResultCache()
    optimize(bowl, space, n_trials=8, seed=1, cache=cache, fingerprint="v1")
    hit = optimize(bowl, space, n_trials=8, seed=1, cache=cache, fingerprint="v1")
    miss = optimize(bowl, space, n_trials=8, seed=1, cache=cache, fingerprint="v2")
    assert hit.n_cached == 8 and miss.n_cached == 0


def test_duplicate_suggestions_run_once_but_count_as_trials() -> None:
    calls: list[dict] = []

    def fn(params: dict) -> float:
        calls.append(params)
        return float(params["a"])

    result = optimize(fn, Space({"a": Int(1, 2)}), sampler="random", n_trials=30, seed=0)
    assert len(calls) == 2 and result.n_trials == 30 and result.n_cached == 28
    assert result.n_evaluated == 2


def test_study_recording_needs_returns_and_accepts_mappings(tmp_path: Path) -> None:
    study = Study.open("m", path=tmp_path / "s.db")
    space = Space({"x": Float(-1, 1), "k": Int(1, 15)})
    with pytest.raises(OptimizeError, match="returns"):
        optimize(bowl, space, n_trials=3, study=study)
    result = optimize(
        with_returns, space, sampler="random", n_trials=9, seed=1, objective="sharpe", study=study
    )
    assert study.n_trials == 9 == result.n_recorded


def test_timeout_stops_new_evaluations() -> None:
    def slow(params: dict) -> float:
        time.sleep(0.03)
        return params["x"]

    result = optimize(slow, Space({"x": Float(0, 1)}), n_trials=200, timeout=0.15)
    assert result.timed_out and 1 <= result.n_trials < 200


def test_fast_evaluator_matches_fast_backtest() -> None:
    from vietquant.fast import backtest, signal
    from vietquant.fast.panel import Panel

    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (260, 2)), axis=0))
    panel = Panel.from_arrays(close, close, ["A", "B"])
    evaluator = FastEvaluator(panel, "sma_crossover", costs_bps=5)
    result = optimize(
        evaluator, Space({"fast": Int(3, 12), "slow": Int(15, 50)}), n_trials=6, seed=0
    )
    best = result.best_params
    direct = backtest(panel, signal("sma_crossover", panel, **best), costs_bps=5)
    assert result.best_metrics["sharpe"] == pytest.approx(direct.stats["sharpe"], rel=1e-12)
    parallel = optimize(
        FastEvaluator(panel, "sma_crossover", costs_bps=5),
        Space({"fast": Int(3, 12), "slow": Int(15, 50)}),
        n_trials=6,
        seed=0,
        workers=2,
    )
    assert _signature(parallel) == _signature(result)


def test_fast_evaluator_searches_stop_parameters() -> None:
    from vietquant.fast import StopSpec, backtest, signal
    from vietquant.fast.panel import Panel

    rng = np.random.default_rng(5)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, (300, 2)), axis=0))
    panel = Panel.from_arrays(close, close, ["A", "B"], high=close * 1.01, low=close * 0.99)
    evaluator = FastEvaluator(panel, "sma_crossover", fixed={"fast": 5, "slow": 25})
    space = Space({"sl": Float(0.01, 0.1), "tp": Float(0.02, 0.2)})
    result = optimize(evaluator, space, sampler="random", n_trials=8, seed=1)
    best = result.best_params
    direct = backtest(
        panel,
        signal("sma_crossover", panel, fast=5, slow=25),
        stops=StopSpec(sl=best["sl"], tp=best["tp"]),
    )
    assert result.best_metrics["sharpe"] == pytest.approx(direct.stats["sharpe"], rel=1e-12)
    parallel = optimize(evaluator, space, sampler="random", n_trials=8, seed=1, workers=2)
    assert _signature(parallel) == _signature(result)


def test_auto_engine_fans_out_only_when_worth_it_and_matches_serial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vietquant.research import _pool

    space = Space({"x": Float(-1, 1), "k": Int(1, 15)})
    serial = optimize(bowl, space, sampler="lhs", n_trials=24, seed=2)
    monkeypatch.setattr(_pool, "worth_parallel", lambda remaining, workers: True)
    pooled = optimize(bowl, space, sampler="lhs", n_trials=24, seed=2, workers=2)
    assert _signature(pooled) == _signature(serial)
    monkeypatch.setattr(_pool, "worth_parallel", lambda remaining, workers: False)
    inline = optimize(bowl, space, sampler="lhs", n_trials=24, seed=2, workers=2)
    assert _signature(inline) == _signature(serial)


def test_fast_evaluator_sim_engine_numba_matches_numpy() -> None:
    pytest.importorskip("numba", reason="numba is an optional accelerator")
    from vietquant.fast.panel import Panel

    rng = np.random.default_rng(8)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, (260, 2)), axis=0))
    panel = Panel.from_arrays(close, close, ["A", "B"], high=close * 1.01, low=close * 0.99)
    space = Space({"sl": Float(0.01, 0.1), "tp": Float(0.02, 0.2)})
    fixed = {"fast": 5, "slow": 25}
    numpy_run = optimize(
        FastEvaluator(panel, "sma_crossover", fixed=fixed), space, n_trials=6, seed=2
    )
    numba_run = optimize(
        FastEvaluator(panel, "sma_crossover", fixed=fixed, sim_engine="numba"),
        space,
        n_trials=6,
        seed=2,
    )
    assert [t.params for t in numpy_run.trials] == [t.params for t in numba_run.trials]
    for a, b in zip(numpy_run.trials, numba_run.trials, strict=True):
        assert b.metrics["total_return"] == pytest.approx(
            a.metrics["total_return"], rel=1e-9, abs=1e-12
        )
    with pytest.raises(OptimizeError, match="sim_engine"):
        FastEvaluator(panel, "sma_crossover", sim_engine="gpu")
