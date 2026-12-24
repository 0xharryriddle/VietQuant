"""optimize(): lab configs, parallel == serial, caching, study accounting, timeouts."""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import pytest

from vietquant.research.optimize import (
    Evaluation,
    Evaluator,
    FastEvaluator,
    LabEvaluator,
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


# ----------------------------------------------------------------- files beside the data


def _bars_csv(path: Path) -> None:
    rows = ["symbol,timestamp,open,high,low,close,volume"]
    for i in range(60):
        price = 100 + i
        day = date(2026, 1, 5) + timedelta(i)
        rows.append(f"AAA,{day}T08:00:00+00:00,{price},{price + 1},{price - 1},{price},100000")
    path.write_text("\n".join(rows) + "\n")


ACTIONS = "symbol,ex_date,type,value\nAAA,2026-02-02,{}\n"
COSTS = Space({"costs.commission_bps": Int(1, 5)})
ONE = {"n_trials": 1, "seed": 7, "objective": "total_return"}


def test_corporate_actions_file_content_is_part_of_the_cache_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P11: same path, bars and seed; actions.csv changes from a dividend to a 2:1 split."""
    base, cwd = tmp_path / "base", tmp_path / "cwd"
    base.mkdir()
    cwd.mkdir()
    _bars_csv(base / "bars.csv")
    monkeypatch.chdir(cwd)  # a same-named file here is not the input of base_dir's config
    (cwd / "actions.csv").write_text(ACTIONS.format("dividend,5"))
    config = {
        "data": {"csv": "bars.csv"},
        "strategy": {"name": "buy_and_hold", "params": {}},
        "corporate_actions": {"path": "actions.csv"},
    }

    def run(event: str, cache: Path):
        (base / "actions.csv").write_text(ACTIONS.format(event))
        return optimize(config, COSTS, cache=cache, base_dir=base, **ONE)

    dividend = run("dividend,5", tmp_path / "warm.jsonl")
    warm = run("split,2", tmp_path / "warm.jsonl")
    cold = run("split,2", tmp_path / "cold.jsonl")
    assert warm.n_cached == 0 and warm.best_score == cold.best_score
    assert dividend.best_score != cold.best_score
    again = run("split,2", tmp_path / "warm.jsonl")  # unchanged content: a hit on its digest
    assert again.n_cached == 1 and again.best_score == cold.best_score
    (cwd / "actions.csv").write_text(ACTIONS.format("split,3"))
    assert run("split,2", tmp_path / "warm.jsonl").n_cached == 1


def test_source_replacement_is_visible_to_a_reused_evaluator(tmp_path: Path) -> None:
    path = tmp_path / "bars.csv"
    _bars_csv(path)
    config = {"data": {"csv": path.name}, "strategy": {"name": "buy_and_hold"}}
    evaluator = LabEvaluator(config, base_dir=tmp_path)
    cache = ResultCache()
    first = optimize(evaluator, COSTS, cache=cache, **ONE)
    path.write_text(path.read_text().replace(",159,160,158,159,", ",139,140,138,139,"))
    warm = optimize(evaluator, COSTS, cache=cache, **ONE)
    cold = optimize(config, COSTS, base_dir=tmp_path, **ONE)
    assert warm.best_score == cold.best_score < first.best_score
    assert warm.n_cached == 0


def test_cached_optimization_retains_hurdle_and_rejects_rate_search(tmp_path: Path) -> None:
    study = Study.open("monthly", path=tmp_path / "study.db")
    cfg = {**LAB, "analysis": {"periods_per_year": 12, "risk_free": 0.03}}
    path = tmp_path / "cached.jsonl"
    result = optimize(cfg, COSTS, cache=path, n_trials=3, seed=2)
    warm = optimize(cfg, COSTS, cache=path, n_trials=3, seed=2, study=study)
    assert warm.n_cached == 3 and warm.best_score == result.best_score
    assert warm.best_score == pytest.approx(max(t.annualized_sharpe for t in study.trials()))
    assert all(t.risk_free == 0.03 for t in study.trials())
    with pytest.raises(OptimizeError, match="fixed"):
        apply_params(cfg, {"analysis.risk_free": -0.05})


def test_files_the_key_cannot_identify_bypass_the_result_cache(tmp_path: Path) -> None:
    _bars_csv(tmp_path / "bars.csv")
    (tmp_path / "statuses.csv").write_text("symbol,start,end,status\nAAA,2026-01-05,,normal\n")
    config = {
        "data": {"csv": "bars.csv"},
        "strategy": {"name": "buy_and_hold", "params": {}},
        "statuses": {"path": "statuses.csv"},
    }
    memory, path = ResultCache(), tmp_path / "cache.jsonl"
    for cache in (path, memory, path, memory):
        result = optimize(config, COSTS, cache=cache, base_dir=tmp_path, **ONE)
        assert result.n_cached == 0 and result.n_evaluated == 1
    assert len(memory) == 0 and not path.exists()


# ----------------------------------------------------------------- sealed studies


DAY_NS = 86_400 * 10**9


def test_sealed_study_runs_fast_evaluators_on_bars_before_the_seal(tmp_path: Path) -> None:
    from vietquant.fast import Panel

    study = Study.open("sealed-fast", path=tmp_path / "s.db")
    seal = study.seal("2020-08-01")
    close = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.01, (300, 2)), axis=0))
    stamps = seal + np.arange(-200, 100, dtype=np.int64) * DAY_NS
    changed = close.copy()
    changed[200:] *= 3.0  # only the lockbox rows differ
    space = Space({"fast": Int(3, 10), "slow": Int(20, 40)})
    runs = []
    for prices in (close, changed):
        evaluator = FastEvaluator(Panel.from_arrays(prices, prices, ts_ns=stamps), "sma_crossover")
        runs.append(optimize(evaluator, space, n_trials=4, seed=1, study=study))
    assert [t.score for t in runs[0].trials] == [t.score for t in runs[1].trials]
    assert study.n_trials == 8 and all(t.timestamps[-1] < seal for t in study.trials())
    assert study.report().lockbox["trials_touching_lockbox"] == 0


def test_sealed_study_refuses_what_it_cannot_cut_before_anything_runs(tmp_path: Path) -> None:
    from vietquant.fast import Panel

    study = Study.open("sealed-refuse", path=tmp_path / "s.db")
    seal = study.seal("2020-08-01")
    close = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.01, (300, 2)), axis=0))
    calls: list[dict] = []

    def peek(params: dict) -> dict:
        calls.append(params)
        return {"returns": [0.01, -0.01, 0.02]}

    class Opaque(Evaluator):
        def cache_key(self, params, budget, window):
            return dict(params)

        def __call__(self, params, budget=1.0, window=None):
            calls.append(params)
            return Evaluation({"sharpe": 1.0})

    class IgnoresWindow(LabEvaluator):
        def __call__(self, params, budget=1.0, window=None):
            calls.append(params)
            return super().__call__(params)

    days = np.arange(300, dtype=np.int64) * DAY_NS
    timed = Panel.from_arrays(close, close, ["A", "B"], ts_ns=seal - 200 * DAY_NS + days)
    after = Panel.from_arrays(close, close, ["A", "B"], ts_ns=seal + days)
    space = Space({"fast": Int(3, 10), "slow": Int(20, 40)})
    refused = [
        (peek, {}, "callable or custom"),
        (Opaque(), {}, "callable or custom"),
        (IgnoresWindow(LAB), {}, "callable or custom"),
        (FastEvaluator(Panel.from_arrays(close, close), "sma_crossover"), {}, "row numbers"),
        (FastEvaluator(after, "sma_crossover"), {}, "no bars before"),
        (FastEvaluator(timed, "sma_crossover"), {"window": (0, 250)}, "reaches the sealed"),
    ]
    for config, extra, message in refused:
        with pytest.raises(OptimizeError, match=message):
            optimize(config, space, n_trials=2, study=study, cache=True, fingerprint="x", **extra)
    assert calls == [] and study.n_trials == 0


# ----------------------------------------------------------------- the config the lab runs


def _macro_store(path: Path) -> None:
    """Series ``fake:X``: 0 for 20 days, then 2 for 20 days, and so on from the first bar of
    the synthetic data (2019-01-01), each value public on its own day."""
    from datetime import UTC, datetime
    from decimal import Decimal

    from vietquant.data.provenance import Citation
    from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
    from vietquant.macro.store import MacroStore

    start = datetime(2019, 1, 1, tzinfo=UTC)
    days = [start + timedelta(days=i) for i in range(400)]
    points = tuple(
        MacroPoint(d.date().isoformat(), Decimal(i // 20 % 2 * 2), d, "vintage")
        for i, d in enumerate(days)
    )
    citation = Citation("fake", "/x", {}, datetime(2026, 1, 1, tzinfo=UTC), "0" * 64)
    with MacroStore(path) as store:
        meta = SeriesMeta("fake", "X", "X", "D")  # type: ignore[arg-type]
        store.ingest(
            FetchResult(meta, points, citation), fetched_at=datetime(2030, 1, 1, tzinfo=UTC)
        )


def test_the_optimizer_scores_exits_regime_gates_and_macro_feeds_as_the_lab_runs_them(
    tmp_path: Path,
) -> None:
    from vietquant import lab

    _macro_store(tmp_path / "m.sqlite")
    plain = {**LAB, "costs": {"commission_bps": 5}}
    exits = {"stop_loss_pct": 0.02, "take_profit_pct": 0.03}
    regime = {"symbol": "AAA", "allow": ["trend_quiet"], "spec": {"percentile_window": 60}}
    inner = {"name": "sma_crossover", "params": {"fast": 5, "slow": 20}}
    configs = {
        "exits": {**plain, "exits": exits},
        "regime": {**plain, "regime": regime},
        "exits and regime": {**plain, "exits": exits, "regime": regime},
        "macro": {
            **plain,
            "strategy": {
                "name": "macro_filter",
                "params": {"inner": inner, "condition": {"name": "x", "op": ">", "value": 1}},
            },
            "macro": {
                "store": str(tmp_path / "m.sqlite"),
                "series": [{"name": "x", "series": "fake:X"}],
            },
        },
    }

    def score(config: dict) -> float:
        # a grid of the config's own value: the optimizer scores exactly the config itself
        own = {"costs.commission_bps": [5]}
        return optimize(config, own, sampler="grid", n_trials=1, objective="sharpe").best_score

    unblocked = score(plain)
    for name, config in configs.items():
        sharpe = lab.run_backtest_config(config).summary["performance"]["sharpe"]
        assert score(config) == sharpe, name
        assert sharpe != unblocked, name  # the block changes what the lab runs


def test_a_trade_statistics_search_does_not_reuse_a_sharpe_search(tmp_path: Path) -> None:
    cache = ResultCache(tmp_path / "cache.jsonl")
    grid = {"fast": [8, 12]}
    optimize(LAB, {"fast": [8]}, sampler="grid", n_trials=1, objective="sharpe", cache=cache)
    warm = optimize(LAB, grid, sampler="grid", n_trials=2, objective="profit_factor", cache=cache)
    cold = optimize(LAB, grid, sampler="grid", n_trials=2, objective="profit_factor")
    assert warm.n_cached == 0 and None not in [t.score for t in cold.trials]
    assert [t.score for t in warm.trials] == [t.score for t in cold.trials]
    assert warm.best_params == cold.best_params


def test_a_signal_function_is_cached_only_under_a_fingerprint() -> None:
    from vietquant.fast.panel import Panel

    rng = np.random.default_rng(4)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, (200, 2)), axis=0))
    panel = Panel.from_arrays(close, close, ["A", "B"])

    def holding(sign: int):
        def signal(p, k):  # one name, two bodies
            return np.full(p.shape, sign * k / 4)

        return signal

    def search(evaluator: FastEvaluator, cache: ResultCache | None):
        grid = {"k": [1, 2]}
        return optimize(
            evaluator, grid, sampler="grid", n_trials=2, objective="sharpe", cache=cache
        )

    def scores(result) -> list:
        return [t.score for t in result.trials]

    cache = ResultCache()
    search(FastEvaluator(panel, holding(1)), cache)
    short = search(FastEvaluator(panel, holding(-1)), cache)
    assert len(cache) == 0 and short.n_cached == 0
    assert scores(short) == scores(search(FastEvaluator(panel, holding(-1)), None))
    tagged = search(FastEvaluator(panel, holding(1), signal_fingerprint="long v1"), cache)
    again = search(FastEvaluator(panel, holding(1), signal_fingerprint="long v1"), cache)
    other = search(FastEvaluator(panel, holding(-1), signal_fingerprint="short v1"), cache)
    assert (tagged.n_cached, again.n_cached, other.n_cached) == (0, 2, 0)
    assert scores(other) == scores(short) != scores(tagged)
    with pytest.raises(OptimizeError, match="signal_fingerprint"):
        FastEvaluator(panel, "sma_crossover", signal_fingerprint="v1")
