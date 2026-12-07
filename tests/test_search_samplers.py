"""Adaptive samplers: convergence on a known function, budgets, determinism, backends."""

from __future__ import annotations

import statistics

import pytest

from vietquant import layers
from vietquant.plugins import PluginError
from vietquant.research import search as search_module
from vietquant.research.optimize import optimize
from vietquant.research.search import (
    Categorical,
    Float,
    Int,
    Sampler,
    SearchError,
    Space,
    Suggestion,
    make_objective,
    make_sampler,
)

CENTRE = {"x": 1.3, "y": -0.7, "z": 2.2}
SPACE = Space({"x": Float(-5, 5), "y": Float(-5, 5), "z": Float(-5, 5)})


def quadratic(params: dict) -> float:
    return -sum((params[k] - v) ** 2 for k, v in CENTRE.items())


def _mean_error(name: str, n: int = 50, seeds: int = 6, **options: object) -> float:
    sampler = {"name": name, **options}
    errors = [
        -optimize(quadratic, SPACE, sampler=sampler, n_trials=n, seed=s).best_score
        for s in range(seeds)
    ]
    return statistics.mean(errors)


def test_model_based_samplers_beat_random_on_a_quadratic() -> None:
    """Fixed seeds, 50 evaluations of a 3-D quadratic (optimum value 0)."""
    random_error = _mean_error("random")
    tpe_error = _mean_error("tpe")
    gp_error = _mean_error("gp")
    assert random_error > 1.0  # the benchmark is not trivial for random search
    assert tpe_error < random_error / 3
    assert gp_error < random_error / 10
    assert gp_error < 0.2


def test_gp_python_backend_matches_quality_of_numpy() -> None:
    assert _mean_error("gp", n=40, seeds=3, backend="python") < 0.3


def test_evolutionary_samplers_improve_on_random() -> None:
    random_error = _mean_error("random")
    assert _mean_error("cmaes") < random_error / 2
    assert _mean_error("genetic", n=80) < random_error


@pytest.mark.parametrize("name", ["tpe", "gp", "genetic", "cmaes", "halving", "hyperband"])
def test_adaptive_samplers_are_reproducible(name: str) -> None:
    def run(seed: int) -> list[tuple[dict, float]]:
        def fn(params: dict, budget: float = 1.0) -> float:
            return quadratic(params) * (0.5 + 0.5 * budget)

        result = optimize(fn, SPACE, sampler=name, n_trials=30, seed=seed)
        return [(t.params, t.budget) for t in result.trials]

    assert run(4) == run(4)
    assert run(4) != run(5)


def test_batched_proposals_do_not_depend_on_worker_count_semantics() -> None:
    """batch_size is a sampler property: the same batches whatever evaluates them."""
    a = optimize(quadratic, SPACE, sampler={"name": "tpe", "batch_size": 4}, n_trials=30, seed=2)
    b = optimize(
        quadratic,
        SPACE,
        sampler={"name": "tpe", "batch_size": 4},
        n_trials=30,
        seed=2,
        engine="thread",
        workers=3,
    )
    assert [t.params for t in a.trials] == [t.params for t in b.trials]


def test_mixed_space_with_conditions_converges_and_stays_feasible() -> None:
    space = Space(
        {"k": Int(1, 40), "mode": Categorical(["a", "b", "c"]), "r": Float(1e-3, 1.0, log=True)},
        conditions=["k > 3"],
    )

    def fn(p: dict) -> float:
        bonus = {"a": 0.0, "b": 1.0, "c": 0.2}[p["mode"]]
        return bonus - abs(p["k"] - 17) / 10 - abs(p["r"] - 0.05)

    for name in ("tpe", "gp"):
        result = optimize(fn, space, sampler=name, n_trials=60, seed=1)
        assert all(t.params["k"] > 3 for t in result.trials)
        assert result.best_params["mode"] == "b"
        assert abs(result.best_params["k"] - 17) <= 3


def test_halving_spends_at_most_n_trials_and_ends_at_full_budget() -> None:
    seen: list[float] = []

    def fn(params: dict, budget: float = 1.0) -> float:
        seen.append(budget)
        return quadratic(params)

    result = optimize(
        fn, SPACE, sampler={"name": "halving", "eta": 3, "min_budget": 1 / 9}, n_trials=40
    )
    assert result.n_trials == len(seen) <= 40
    assert set(seen) == {1 / 9, 1 / 3, 1.0}
    assert seen.count(1.0) < seen.count(1 / 9)  # cheap rung evaluates the most configs
    assert result.trials[result.best_index].budget == 1.0
    # promoted configs are the best of the previous rung
    by_budget = {b: [t for t in result.trials if t.budget == b] for b in set(seen)}
    top_rung_params = [t.params for t in by_budget[1 / 3]]
    first_rung = sorted(by_budget[1 / 9], key=lambda t: -t.score)[: len(top_rung_params)]
    assert [t.params for t in first_rung] == top_rung_params


def test_hyperband_total_evaluations_fit_and_brackets_differ() -> None:
    def fn(params: dict, budget: float = 1.0) -> float:
        return quadratic(params)

    result = optimize(fn, SPACE, sampler="hyperband", n_trials=100, seed=0)
    assert 0 < result.n_trials <= 100
    budgets = {t.budget for t in result.trials}
    assert 1.0 in budgets and min(budgets) < 1.0
    assert result.trials[result.best_index].budget == 1.0


def test_halving_needs_a_budget_aware_evaluator() -> None:
    with pytest.raises(ValueError, match="budget"):
        optimize(quadratic, SPACE, sampler="halving", n_trials=20)


def test_objective_losses_and_metric_directions() -> None:
    metrics = {
        "sharpe": 1.5,
        "sortino": 2.0,
        "calmar": 0.8,
        "total_return": 0.4,
        "max_drawdown": -0.2,
        "volatility": 0.15,
        "trades": 20,
        "profit_factor": 1.7,
    }
    assert make_objective("sharpe")(metrics) == 1.5
    assert make_objective("volatility")(metrics) == -0.15  # lower is better -> negated
    assert make_objective("-sharpe")(metrics) == -1.5
    assert make_objective("max_drawdown")(metrics) == -0.2
    assert make_objective("max_drawdown_relative")(metrics) == pytest.approx(0.4 / 0.2)
    assert make_objective({"name": "profit_drawdown", "multiplier": 2.0})(metrics) == pytest.approx(
        0.0
    )
    assert make_objective({"name": "multi_metric", "weights": {"sharpe": 1, "max_drawdown": 2}})(
        metrics
    ) == pytest.approx(1.5 - 0.4)
    assert make_objective({"name": "trade_count_normalised", "optimal_total": 40})(
        metrics
    ) == pytest.approx(0.75)
    assert make_objective("sharpe", min_trades=30)(metrics) is None
    assert make_objective(lambda m: m["sharpe"] * 2)(metrics) == 3.0
    assert make_objective("sharpe")({"sharpe": None}) is None
    assert make_objective("sharpe")({"sharpe": float("nan")}) is None
    assert (
        make_objective("profit_factor").needs_trading and not make_objective("sharpe").needs_trading
    )
    with pytest.raises(ValueError):
        make_objective("sharpe", bogus=1)
    with pytest.raises(ValueError):
        make_objective("")
    assert make_sampler("bayes").name == "gp"


def test_a_deadline_that_passes_before_the_first_trial_still_gives_a_result() -> None:
    # a slow machine can spend the whole timeout on setup; the search still runs one batch
    result = optimize(quadratic, SPACE, n_trials=50, timeout=1e-9)
    assert result.timed_out and 1 <= result.n_trials < 50 and result.best_params is not None


class CentreSampler(Sampler):
    """Proposes the known optimum, shifted by ``offset`` on every axis."""

    name = "centre"
    adaptive = False

    def __init__(self, *, offset: float = 0.0) -> None:
        super().__init__()
        self.offset = offset

    def ask(self, limit: int) -> list[Suggestion]:
        return [Suggestion({k: v + self.offset for k, v in CENTRE.items()})]


def test_samplers_slot_lists_the_builtin_table(monkeypatch) -> None:
    monkeypatch.setattr(layers, "_session", {})
    registry = layers.slot("samplers")
    assert registry is search_module.samplers
    assert (
        registry.names()
        == sorted(search_module.SAMPLERS)
        == sorted(
            [
                "grid",
                "random",
                "lhs",
                "halving",
                "hyperband",
                "tpe",
                "gp",
                "bayes",
                "genetic",
                "cmaes",
            ]
        )
    )
    assert registry.get("bayes") is registry.get("gp") is search_module.GPSampler


def test_plugged_sampler_drives_optimize_and_the_cli_accepts_it(monkeypatch) -> None:
    from vietquant.cli.optimize import _sampler_name

    monkeypatch.setattr(layers, "_session", {})
    layers.plug("samplers", "centre", CentreSampler)
    try:
        result = optimize(quadratic, SPACE, sampler="centre", n_trials=1, seed=0)
        assert result.sampler == "centre" and result.best_score == pytest.approx(0.0)
        shifted = optimize(
            quadratic, SPACE, sampler={"name": "centre", "offset": 1.0}, n_trials=1, seed=0
        )
        assert shifted.best_score == pytest.approx(-3.0)
        assert _sampler_name("centre") == "centre"
        with pytest.raises(SearchError, match="invalid options"):
            make_sampler("centre", bogus=1)
    finally:
        layers.unplug("samplers", "centre")
    with pytest.raises(SearchError, match="unknown sampler"):
        optimize(quadratic, SPACE, sampler="centre", n_trials=1)


def test_switched_off_sampler_is_refused_until_enabled(monkeypatch) -> None:
    import argparse

    from vietquant.cli.optimize import _sampler_name

    monkeypatch.setattr(layers, "_session", {})
    layers.disable("samplers", "tpe")
    try:
        with pytest.raises(SearchError, match="switched off"):
            optimize(quadratic, SPACE, sampler="tpe", n_trials=4)
        with pytest.raises(SearchError, match="switched off"):
            make_sampler({"name": "TPE", "n_startup": 4})
        with pytest.raises(argparse.ArgumentTypeError, match="invalid choice"):
            _sampler_name("tpe")
        assert optimize(quadratic, SPACE, sampler="random", n_trials=4).n_trials == 4
    finally:
        layers.enable("samplers", "tpe")
    assert optimize(quadratic, SPACE, sampler="tpe", n_trials=4).sampler == "tpe"
    assert _sampler_name("tpe") == "tpe"


def test_samplers_slot_refuses_objects_that_are_not_sampler_classes(monkeypatch) -> None:
    monkeypatch.setattr(layers, "_session", {})
    for value in (CentreSampler(), Sampler, dict, lambda **options: CentreSampler()):
        with pytest.raises(PluginError, match="is not a vietquant.research.search.Sampler"):
            layers.plug("samplers", "wrong", value)
    with pytest.raises(PluginError, match="already defined"):
        layers.plug("samplers", "bayes", CentreSampler)
    with pytest.raises(SearchError, match="unknown sampler"):
        make_sampler("wrong")
