"""Hyperparameter search: finds known optima, halving saves budget, determinism, logging."""

from __future__ import annotations

import math
import random
import statistics
from typing import Any

import pytest

from vietquant.experiments import ExperimentStore
from vietquant.rl import Env, register, unregister
from vietquant.rl.spaces import Box, Discrete
from vietquant.rl.tune import (
    Choice,
    IntUniform,
    LogUniform,
    RLObjective,
    Trial,
    Uniform,
    grid_search,
    hyperband,
    random_search,
    selection_report,
    successive_halving,
)

BEST_X, BEST_LR = 0.3, 0.01


def bowl(params: dict[str, Any], budget: int, seed: int) -> dict[str, Any]:
    """Known optimum at x = 0.3, lr = 0.01; noise shrinks with the budget (deterministic)."""
    noise = random.Random(f"{seed}/{budget}/{sorted(params.items())}").gauss(0, 1) / budget**0.5
    penalty = (params["x"] - BEST_X) ** 2 + 0.05 * (math.log10(params["lr"] / BEST_LR)) ** 2
    return {"score": -penalty + 0.02 * noise, "metrics": {"penalty": penalty}}


def plain(params: dict[str, Any], budget: int, seed: int) -> float:
    return -abs(params["x"] - 0.3)


def broken(params: dict[str, Any], budget: int, seed: int) -> float:
    raise RuntimeError("boom")


SPACE = {"x": Uniform(0.0, 1.0), "lr": LogUniform(1e-4, 1.0)}


def test_grid_search_finds_the_best_grid_point() -> None:
    result = grid_search(plain, {"x": [0.0, 0.2, 0.3, 0.9], "y": Choice((1, 2))}, budget=1)
    assert result.n_evaluations == 8 and result.n_configs == 8
    assert result.best.params["x"] == 0.3
    assert result.best_params["x"] == 0.3
    # grid_points controls ranges: 5 points of Uniform(0, 1) include 0.25 and 0.5
    ranged = grid_search(plain, {"x": Uniform(0.0, 1.0)}, budget=1, grid_points=5)
    assert [t.params["x"] for t in ranged.trials] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert ranged.best.params["x"] == 0.25


def test_grid_search_minimise_flips_the_ranking() -> None:
    result = grid_search(plain, {"x": [0.0, 0.3, 1.0]}, budget=1, maximize=False)
    assert result.best.params["x"] == 1.0


def test_random_search_finds_the_known_optimum() -> None:
    result = random_search(bowl, SPACE, n_trials=150, budget=16, seed=1)
    assert abs(result.best.params["x"] - BEST_X) < 0.1
    assert abs(math.log10(result.best.params["lr"] / BEST_LR)) < 0.7
    assert result.best.score >= max(t.score for t in result.trials)


def test_distributions_respect_bounds_and_scale() -> None:
    rng = random.Random(0)
    ints = [IntUniform(2, 9).sample(rng) for _ in range(300)]
    assert min(ints) == 2 and max(ints) == 9
    logs = [IntUniform(1, 1000, log=True).sample(rng) for _ in range(2000)]
    assert min(logs) == 1 and max(logs) <= 1000
    assert statistics.median(logs) < 100  # log-uniform: median near sqrt(1000) ~ 32
    lu = [LogUniform(1e-4, 1.0).sample(rng) for _ in range(2000)]
    assert 1e-4 <= min(lu) and max(lu) <= 1.0 and statistics.median(lu) < 0.05
    assert IntUniform(1, 100, log=True).grid(3) == [1, 10, 100]
    with pytest.raises(ValueError, match="low must be < high"):
        Uniform(1.0, 1.0)
    with pytest.raises(ValueError, match="positive"):
        LogUniform(0.0, 1.0)
    with pytest.raises(ValueError, match="at least one"):
        Choice(())


def test_successive_halving_spends_less_and_still_finds_the_optimum() -> None:
    kwargs = {"n_configs": 27, "max_budget": 27, "seed": 4}
    sh = successive_halving(bowl, SPACE, min_budget=1, eta=3, **kwargs)
    full = random_search(bowl, SPACE, n_trials=27, budget=27, seed=4)
    # same 27 configs; rungs: 27@1, 9@3, 3@9, 1@27
    assert [t.config for t in sh.trials[:27]] == list(range(27))
    assert sh.n_evaluations == 27 + 9 + 3 + 1
    assert sh.total_budget == 27 * 1 + 9 * 3 + 3 * 9 + 1 * 27 == 108
    assert full.total_budget == 27 * 27
    assert sh.total_budget < full.total_budget / 5
    assert sh.best.budget == 27  # the winner was evaluated at the full budget
    # survivors of every rung are the best of the previous one
    first = sorted(sh.trials[:27], key=lambda t: (-t.score, t.id))[:9]
    assert {t.config for t in sh.trials[27:36]} == {t.config for t in first}
    assert sh.best.config in {t.config for t in first}


def test_successive_halving_quality_close_to_full_budget() -> None:
    sh = successive_halving(bowl, SPACE, n_configs=81, max_budget=81, eta=3, seed=2)
    assert abs(sh.best.params["x"] - BEST_X) < 0.15
    assert sh.total_budget < 81 * 81 / 4


def test_hyperband_bracket_structure_matches_li_et_al() -> None:
    result = hyperband(bowl, SPACE, max_budget=9, min_budget=1, eta=3, seed=0)
    by_bracket: dict[int, list[Trial]] = {}
    for t in result.trials:
        by_bracket.setdefault(t.bracket, []).append(t)
    # R = 9, eta = 3 -> s_max = 2: brackets (n, r) = (9, 1), (5, 3), (3, 9)
    sizes = {
        b: [sum(1 for t in ts if t.rung == r) for r in range(max(t.rung for t in ts) + 1)]
        for b, ts in by_bracket.items()
    }
    assert sizes == {0: [9, 3, 1], 1: [5, 1], 2: [3]}
    assert result.n_evaluations == 13 + 6 + 3
    assert result.total_budget == (9 + 9 + 9) + (15 + 9) + 27
    assert result.best.budget == 9
    assert len({t.config for t in result.trials}) == 9 + 5 + 3


def test_searches_are_deterministic_and_seed_dependent() -> None:
    a = random_search(bowl, SPACE, n_trials=12, budget=4, seed=3)
    b = random_search(bowl, SPACE, n_trials=12, budget=4, seed=3)
    c = random_search(bowl, SPACE, n_trials=12, budget=4, seed=4)
    key = lambda r: [(t.params, t.score, t.budget) for t in r.trials]  # noqa: E731
    assert key(a) == key(b)
    assert key(a) != key(c)
    assert a.selection == b.selection
    h1 = hyperband(bowl, SPACE, max_budget=9, seed=5)
    h2 = hyperband(bowl, SPACE, max_budget=9, seed=5)
    assert key(h1) == key(h2) and h1.best == h2.best


def test_process_pool_gives_the_same_result_as_serial() -> None:
    serial = successive_halving(bowl, SPACE, n_configs=9, max_budget=9, seed=6)
    pooled = successive_halving(bowl, SPACE, n_configs=9, max_budget=9, seed=6, max_workers=2)
    strip = lambda r: [(t.id, t.params, t.score, t.budget) for t in r.trials]  # noqa: E731
    assert strip(serial) == strip(pooled)
    assert serial.best.id == pooled.best.id


def test_every_trial_and_a_summary_are_logged_to_the_registry(tmp_path) -> None:
    store = ExperimentStore(tmp_path / "runs.db")
    result = successive_halving(
        bowl, SPACE, n_configs=9, max_budget=9, seed=1, store=store, name="sh-test"
    )
    runs = store.runs()
    trials = [r for r in runs if "trial" in r.tags]
    summary = [r for r in runs if "summary" in r.tags]
    assert len(trials) == result.n_evaluations and len(summary) == 1
    assert all(r.status == "ok" and "tune" in r.tags for r in runs)
    assert {r.id for r in trials} == {t.run_id for t in result.trials}
    one = store.get(result.best.run_id)
    assert one.params == result.best.params
    assert one.metrics["score"] == pytest.approx(result.best.score)
    assert one.metrics["budget"] == result.best.budget
    assert one.metrics["penalty"] == pytest.approx(result.best.metrics["penalty"])
    assert summary[0].metrics["n_evaluations"] == result.n_evaluations
    assert summary[0].metrics["best_score"] == pytest.approx(result.best.score)


def test_failing_trial_is_logged_as_failed_and_raises(tmp_path) -> None:
    store = ExperimentStore(tmp_path / "runs.db")
    with pytest.raises(RuntimeError, match="boom"):
        random_search(broken, SPACE, n_trials=2, budget=1, store=store)
    (run,) = store.runs()
    assert run.status == "failed" and "boom" in run.error


def test_objective_must_return_a_finite_score() -> None:
    with pytest.raises(ValueError, match="finite score"):
        random_search(lambda p, b, s: float("nan"), SPACE, n_trials=1, budget=1)


def test_input_validation() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        grid_search(plain, {}, budget=1)
    with pytest.raises(ValueError, match="Choice/Uniform"):
        grid_search(plain, {"x": 3}, budget=1)
    with pytest.raises(ValueError, match="n_trials"):
        random_search(plain, {"x": [1]}, n_trials=0, budget=1)
    with pytest.raises(ValueError, match="eta"):
        hyperband(plain, {"x": [1]}, max_budget=9, eta=1)
    with pytest.raises(ValueError, match="min_budget"):
        successive_halving(plain, {"x": [1]}, n_configs=3, max_budget=2, min_budget=5)
    with pytest.raises(ValueError, match="max_workers"):
        grid_search(plain, {"x": [1]}, budget=1, max_workers=0)


# ------------------------------------------------------------------ selection honesty
def _trial(cid: int, returns: list[float], budget: int = 1, **metrics: float) -> Trial:
    score = statistics.fmean(returns)
    return Trial(cid, cid, {"c": cid}, budget, 0, score, 0, 0, tuple(returns), dict(metrics))


def test_selection_of_the_best_of_many_noise_configs_is_flagged() -> None:
    rng = random.Random(0)
    trials = [_trial(i, [rng.gauss(0.0, 1.0) for _ in range(60)]) for i in range(40)]
    best = max(trials, key=lambda t: t.score)
    report = selection_report(trials, best, n_boot=200, seed=1)
    assert report["n_configs"] == 40
    assert report["best_score"] == best.score > 0.1  # looks skilful ...
    assert report["bootstrap_optimism"] > 0.1  # ... but the bootstrap sees the selection bias
    assert report["corrected_score"] < best.score - 0.1
    assert report["psr_zero"] > 0.8  # ignoring the 40 trials the winner looks significant
    assert report["dsr"] < 0.5 * report["psr_zero"]  # the deflated Sharpe does not
    # the winner is about as good as the best of 40 equals is expected to be by luck
    assert abs(report["expected_max_null"] - best.score) < 0.5 * report["score_std_across_configs"]


def test_corrected_score_needs_a_score_in_return_units() -> None:
    rng = random.Random(2)
    trials = []
    for i in range(10):
        returns = [rng.gauss(0.0, 1.0) for _ in range(60)]
        score = 15.87 * statistics.fmean(returns)  # e.g. annualised: not in return units
        trials.append(Trial(i, i, {"c": i}, 1, 0, score, 0, 0, tuple(returns), {}))
    best = max(trials, key=lambda t: t.score)
    report = selection_report(trials, best, n_boot=100)
    assert report["bootstrap_optimism"] > 0  # still reported, in return units
    assert report["corrected_score"] is None and report["corrected_score_reason"]


def test_a_truly_better_config_survives_deflation() -> None:
    rng = random.Random(1)
    trials = [_trial(i, [rng.gauss(0.0, 1.0) for _ in range(200)]) for i in range(5)]
    trials.append(_trial(5, [rng.gauss(0.5, 1.0) for _ in range(200)]))
    best = max(trials, key=lambda t: t.score)
    assert best.config == 5
    report = selection_report(trials, best, n_boot=100)
    assert report["dsr"] > 0.9


def test_selection_report_without_returns_uses_scores_and_bonferroni() -> None:
    scores = [100.1, 100.5, 100.2, 100.3]
    trials = [
        Trial(i, i, {"c": i}, 1, 0, s, 0, 0, None, {"diff_pvalue": 0.004})
        for i, s in enumerate(scores)
    ]
    report = selection_report(trials, trials[1])
    assert "dsr" not in report and "bootstrap_optimism" not in report
    assert report["pvalue_bonferroni"] == pytest.approx(0.016)
    # the best of 4 equals with mean m and spread s is expected near m + 1.03 s
    # (E[max of 4 N(0, 1)] = 1.0294); when minimising, near m - 1.03 s
    mean, spread = statistics.fmean(scores), statistics.stdev(scores)
    assert mean + 0.9 * spread < report["expected_max_null"] < mean + 1.2 * spread
    low = selection_report(trials, trials[0], maximize=False)["expected_max_null"]
    assert mean - 1.2 * spread < low < mean - 0.9 * spread


def test_each_config_is_represented_by_its_largest_budget() -> None:
    low = Trial(0, 0, {}, 1, 0, 9.0, 0, 0)
    high = Trial(1, 0, {}, 9, 0, 1.0, 0, 1)
    other = Trial(2, 1, {}, 9, 0, 0.5, 0, 1)
    report = selection_report([low, high, other], high)
    assert report["n_configs"] == 2
    assert report["score_std_across_configs"] == pytest.approx(statistics.stdev([1.0, 0.5]))


# ------------------------------------------------------------------ agent + env
class Sign(Env):
    """Ten steps; reward 1 when the action matches the sign shown in the observation."""

    id = "test/TuneSign-v0"
    observation_space = Box.uniform(-1.0, 1.0, 1)
    action_space = Discrete(2)
    observation_names = ("x",)
    action_names = ("neg", "pos")

    def __init__(self, flip: bool = False) -> None:
        self.rng, self.t, self.x, self.flip = random.Random(0), 0, 1, flip

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = random.Random(seed)
        self.t, self.x = 0, self.rng.choice([-1, 1])
        return (float(self.x),), {}

    def step(self, action):
        reward = float(action == (self.x > 0))
        self.t += 1
        self.x = self.rng.choice([-1, 1])
        return (float(self.x),), reward, self.t >= 10, False, {}

    @classmethod
    def from_config(cls, config):
        if set(config) - {"flip"}:
            raise ValueError("unknown key")
        return cls(**config)


@pytest.fixture
def sign_env():
    register("test/TuneSign-v0", Sign, "tuning test env")
    yield "test/TuneSign-v0"
    unregister("test/TuneSign-v0")


def test_rl_objective_tunes_a_real_agent_against_a_random_baseline(sign_env, tmp_path) -> None:
    objective = RLObjective(
        "q_learning",
        sign_env,
        fixed_params={"gamma": 0.0, "alpha": 0.5},
        validation_episodes=20,
        validation_seed=500,
        n_boot=200,
    )
    store = ExperimentStore(tmp_path / "rl.db")
    result = grid_search(objective, {"bins": [1, 2]}, budget=60, seed=0, store=store)
    assert result.best.params["bins"] == 2
    assert result.best.score > 9.0  # optimum 10, random ~5
    assert result.best.metrics["diff_mean"] > 3.0
    assert result.best.metrics["diff_pvalue"] < 0.05
    worst = min(result.trials, key=lambda t: t.score)
    assert worst.params["bins"] == 1 and worst.score < result.best.score
    assert len(result.best.returns or ()) == 20
    assert result.selection["pvalue_bonferroni"] == pytest.approx(
        min(1.0, result.best.metrics["diff_pvalue"] * 2)
    )
    assert len(store.runs()) == 3  # two trials + the summary


def test_rl_objective_nests_dotted_names_and_uses_the_validation_config(sign_env) -> None:
    from vietquant.rl.tune import _nest

    assert _nest({"a.b": 1, "a.c": 2, "d": 3}) == {"a": {"b": 1, "c": 2}, "d": 3}
    with pytest.raises(ValueError, match="conflicts"):
        _nest({"a": 1, "a.b": 2})
    objective = RLObjective(
        "q_learning", sign_env, validation_config={"flip": True}, validation_episodes=4
    )
    with pytest.raises(ValueError, match="unknown key"):  # the validation env config is checked
        RLObjective("q_learning", sign_env, validation_config={"bad": 1})({"alpha": 0.5}, 2, 0)
    assert objective({"alpha": 0.5}, 2, 0)["returns"]
    with pytest.raises(ValueError, match="unknown parameters"):
        objective({"nonsense": 1}, 2, 0)
    with pytest.raises(ValueError, match="validation_episodes"):
        RLObjective("q_learning", sign_env, validation_episodes=1)


# ------------------------------------------------------------------ excess over the reference
def _cost_trial(cid: int, rng: random.Random, edge: float, n: int = 60) -> Trial:
    """Cost-type validation: every return is negative; ``excess`` is agent minus reference."""
    excess = [edge + rng.gauss(0.0, 1.0) for _ in range(n)]
    returns = [-10.0 + e + rng.gauss(0.0, 0.5) for e in excess]
    score = statistics.fmean(returns)
    return Trial(
        cid, cid, {"c": cid}, 1, 0, score, 0, 0, tuple(returns), {}, 0.0, None, tuple(excess)
    )


def test_sharpe_statistics_use_the_excess_over_the_reference_when_available() -> None:
    from vietquant.analytics import sharpe_ratio

    rng = random.Random(3)
    trials = [_cost_trial(i, rng, 0.0) for i in range(5)] + [_cost_trial(5, rng, 1.0)]
    best = max(trials, key=lambda t: t.score)
    assert best.config == 5
    assert sharpe_ratio(best.returns, 1) < -3  # raw returns: hugely negative Sharpe
    report = selection_report(trials, best, n_boot=50)
    assert report["sharpe_basis"] == "excess_over_reference"
    assert report["sharpe"] > 0.5 and report["psr_zero"] > 0.95
    assert report["dsr"] > 0.8
    assert "bootstrap_optimism" in report  # still on returns, in score units
    # without excess the same trials fall back to the (meaningless) raw-returns statistics
    raw = [
        Trial(t.id, t.config, t.params, t.budget, t.seed, t.score, 0, 0, t.returns) for t in trials
    ]
    fallback = selection_report(raw, raw[5])
    assert fallback["sharpe_basis"] == "returns"
    assert fallback["sharpe"] < 0 and fallback["psr_zero"] < 0.01
    # one config missing its excess also forces the raw basis for all
    mixed = [*trials[:5], raw[5]]
    assert selection_report(mixed, mixed[5])["sharpe_basis"] == "returns"


def test_noise_configs_with_no_edge_over_the_reference_are_deflated() -> None:
    rng = random.Random(11)
    trials = [_cost_trial(i, rng, 0.0) for i in range(30)]
    best = max(trials, key=lambda t: sum(t.excess))
    report = selection_report(trials, best)
    assert report["sharpe_basis"] == "excess_over_reference"
    assert report["psr_zero"] > 0.5  # the best of 30 looks better than zero ...
    assert report["dsr"] < 0.5  # ... but not after deflating by the 30 trials


def test_minimise_objectives_flip_the_sign_of_the_excess_series() -> None:
    rng = random.Random(5)
    trials = [_cost_trial(i, rng, 0.0) for i in range(4)]
    # a cost the agent lowers by 1 vs the reference: excess = agent - reference < 0
    good = Trial(
        9,
        9,
        {},
        1,
        0,
        0.0,
        0,
        0,
        None,
        {},
        0.0,
        None,
        tuple(-1 + rng.gauss(0, 1) for _ in range(60)),
    )
    report = selection_report([*trials, good], good, maximize=False)
    assert report["sharpe"] > 0.5 and report["psr_zero"] > 0.95


def with_excess(params: dict[str, Any], budget: int, seed: int) -> dict[str, Any]:
    edge = params["x"]
    excess = [edge + 0.1 * math.sin(i) for i in range(6)]
    return {"score": edge, "returns": [e - 5.0 for e in excess], "excess": excess}


def test_excess_survives_the_process_pool_and_is_logged(tmp_path) -> None:
    store = ExperimentStore(tmp_path / "x.db")
    result = random_search(
        with_excess, {"x": Uniform(0.0, 1.0)}, n_trials=3, budget=1, max_workers=2, store=store
    )
    for t in result.trials:
        assert t.excess == tuple(t.params["x"] + 0.1 * math.sin(i) for i in range(6))
        assert store.get(t.run_id).metrics["excess_mean"] == pytest.approx(
            statistics.fmean(t.excess)
        )
    assert result.selection["sharpe_basis"] == "excess_over_reference"


def test_rl_objective_reports_the_paired_difference_to_random(sign_env) -> None:
    objective = RLObjective(
        "q_learning",
        sign_env,
        fixed_params={"gamma": 0.0, "alpha": 0.5, "bins": 2},
        validation_episodes=12,
        n_boot=100,
    )
    out = objective({}, 40, 0)
    assert len(out["excess"]) == 12 == len(out["returns"])
    assert statistics.fmean(out["excess"]) == pytest.approx(out["metrics"]["diff_mean"])
