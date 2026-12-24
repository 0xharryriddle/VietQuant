"""Hyperparameter search for any agent and environment config (stdlib only).

Search methods, all taking an *objective* ``objective(params, budget, seed) -> float | dict``
(higher is better unless ``maximize=False``; a dict carries ``score`` and optionally
``returns``, a list of the per-episode (or per-period) returns behind the score, and
``metrics``, a mapping of finite floats):

* :func:`grid_search` -- the Cartesian product of the space at one budget.
* :func:`random_search` -- ``n_trials`` independent draws (Bergstra & Bengio, 2012).
* :func:`successive_halving` -- evaluate many configs at a small budget, keep the best
  ``1/eta`` and re-evaluate them with ``eta`` times the budget (Jamieson & Talwalkar, 2016).
* :func:`hyperband` -- successive halving over several bracket sizes so that neither
  "many cheap trials" nor "few long trials" has to be guessed (Li, Jamieson, DeSalvo,
  Rostamizadeh & Talwalkar, 2017, Algorithm 1; the configuration returned is the best one
  among the final rungs, which are all evaluated at ``max_budget``).

Spaces map a parameter name to :class:`Choice` (a plain list is a ``Choice``),
:class:`Uniform`, :class:`LogUniform` or :class:`IntUniform`.  A dotted name such as
``"algo_kwargs.learning_rate"`` is passed to :class:`RLObjective` as a nested dict.

Reproducibility.  The configs drawn depend on ``seed`` only; every evaluation of a config
gets the same ``seed`` (common random numbers, so configs are compared on identical
randomness and a re-run gives identical trials).  The objective must be deterministic in
``(params, budget, seed)``.  Process-pool runs (``max_workers``) give the same result as
serial ones: trials are independent and collected in submission order.  The objective must be
picklable then (a module-level function or a dataclass such as :class:`RLObjective`).

Selection honesty.  Taking the maximum of many noisy scores is optimistic.  Every result
carries ``selection``: the number of configs tried; the non-annualised Sharpe of the winner with
its Probabilistic Sharpe Ratio against zero and its Deflated Sharpe Ratio (Bailey & Lopez de
Prado, 2014, via :mod:`vietquant.analytics`, with the number of configs as the number of trials
and the cross-config Sharpe variance).  These are computed on the per-episode ``excess``
(agent minus reference policy on identical seeds) when every config reports it, because raw
returns of cost-type objectives (all negative) say nothing about whether the winner beats the
reference; otherwise on ``returns``; ``sharpe_basis`` names which.  Next, a paired
bootstrap *optimism* estimate (best in-sample mean on a resample minus the same config's mean
on the episodes the resample left out, averaged over resamples; White, 2000 and Efron's
optimism idea) when all configs share equally long returns, subtracted from the best score
only when that score is the mean return; and always the analytic expected best of ``N``
equal-skill scores (their mean plus the expected maximum from the cross-config spread).  The
Bonferroni adjusted p-value of the winner's ``diff_pvalue`` metric is added when the objective
reports one.  Validation episodes are reused across configs, so also confirm the winner on fresh
seeds.  The environments are simulations: nothing here says anything about tradable results.

``store=`` (an :class:`vietquant.experiments.ExperimentStore`) logs every trial as a
``custom`` run tagged ``tune`` (with its true duration, params and metrics; a crashing trial
is stored as failed) plus one summary run.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from vietquant.tables import Table

__all__ = [
    "Choice",
    "IntUniform",
    "LogUniform",
    "RLObjective",
    "Trial",
    "TuneResult",
    "Uniform",
    "grid_search",
    "hyperband",
    "random_search",
    "run_tune",
    "selection_report",
    "space_from_config",
    "successive_halving",
]

Objective = Callable[[dict[str, Any], int, int], "float | Mapping[str, Any]"]


# ---------------------------------------------------------------------------- search space
@dataclass(frozen=True)
class Choice:
    """A finite set of values (any JSON values)."""

    values: tuple[Any, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", tuple(self.values))
        if not self.values:
            raise ValueError("Choice needs at least one value")

    def sample(self, rng: random.Random) -> Any:
        return self.values[rng.randrange(len(self.values))]

    def grid(self, points: int) -> list[Any]:
        return list(self.values)


def _bounds(low: float, high: float, *, positive: bool) -> tuple[float, float]:
    for name, v in (("low", low), ("high", high)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number")
    if low >= high:
        raise ValueError("low must be < high")
    if positive and low <= 0:
        raise ValueError("log-scaled bounds must be positive")
    return float(low), float(high)


@dataclass(frozen=True)
class Uniform:
    """A float uniform on ``[low, high]``."""

    low: float
    high: float

    def __post_init__(self) -> None:
        _bounds(self.low, self.high, positive=False)

    def sample(self, rng: random.Random) -> float:
        return rng.uniform(self.low, self.high)

    def grid(self, points: int) -> list[float]:
        if points == 1:
            return [(self.low + self.high) / 2.0]
        return [self.low + (self.high - self.low) * i / (points - 1) for i in range(points)]


@dataclass(frozen=True)
class LogUniform:
    """A float whose logarithm is uniform on ``[log low, log high]`` (``low > 0``)."""

    low: float
    high: float

    def __post_init__(self) -> None:
        _bounds(self.low, self.high, positive=True)

    def sample(self, rng: random.Random) -> float:
        return math.exp(rng.uniform(math.log(self.low), math.log(self.high)))

    def grid(self, points: int) -> list[float]:
        lo, hi = math.log(self.low), math.log(self.high)
        if points == 1:
            return [math.exp((lo + hi) / 2.0)]
        return [math.exp(lo + (hi - lo) * i / (points - 1)) for i in range(points)]


@dataclass(frozen=True)
class IntUniform:
    """An int uniform on ``[low, high]`` inclusive; ``log=True`` draws log-uniformly."""

    low: int
    high: int
    log: bool = False

    def __post_init__(self) -> None:
        for name, v in (("low", self.low), ("high", self.high)):
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{name} must be an int")
        if self.low > self.high:
            raise ValueError("low must be <= high")
        if self.log and self.low < 1:
            raise ValueError("log-scaled bounds must be positive")

    def sample(self, rng: random.Random) -> int:
        if not self.log:
            return rng.randint(self.low, self.high)
        lo, hi = math.log(self.low - 0.5), math.log(self.high + 0.5)
        return min(max(int(round(math.exp(rng.uniform(lo, hi)))), self.low), self.high)

    def grid(self, points: int) -> list[int]:
        if self.low == self.high:
            return [self.low]
        if points == 1:
            return [(self.low + self.high) // 2]
        if self.log:
            raw = LogUniform(self.low, self.high).grid(points)
        else:
            raw = [self.low + (self.high - self.low) * i / (points - 1) for i in range(points)]
        return sorted({min(max(int(round(v)), self.low), self.high) for v in raw})


Dimension = Choice | Uniform | LogUniform | IntUniform
Space = Mapping[str, "Dimension | Sequence[Any]"]


def _dimensions(space: Space) -> dict[str, Dimension]:
    if not isinstance(space, Mapping) or not space:
        raise ValueError("space must be a non-empty mapping of name -> dimension")
    out: dict[str, Dimension] = {}
    for name, dim in space.items():
        if not isinstance(name, str) or not name or name.startswith(".") or name.endswith("."):
            raise ValueError(f"invalid parameter name {name!r}")
        if isinstance(dim, (Choice, Uniform, LogUniform, IntUniform)):
            out[name] = dim
        elif isinstance(dim, Sequence) and not isinstance(dim, (str, bytes)):
            out[name] = Choice(tuple(dim))
        else:
            raise ValueError(f"space[{name!r}] must be a Choice/Uniform/... or a list of values")
    return out


def _count(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return value


# ---------------------------------------------------------------------------- results
@dataclass(frozen=True)
class Trial:
    """One evaluation: a config at a budget (``config`` indexes the distinct param sets)."""

    id: int
    config: int
    params: dict[str, Any]
    budget: int
    seed: int
    score: float
    bracket: int
    rung: int
    returns: tuple[float, ...] | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    seconds: float = field(default=0.0, compare=False)
    run_id: str | None = field(default=None, compare=False)
    excess: tuple[float, ...] | None = None


@dataclass(frozen=True)
class TuneResult:
    """All trials, the chosen one and the selection-bias report (see the module docstring)."""

    method: str
    best: Trial
    trials: tuple[Trial, ...]
    selection: dict[str, Any]
    maximize: bool = True

    @property
    def n_evaluations(self) -> int:
        return len(self.trials)

    @property
    def n_configs(self) -> int:
        return len({t.config for t in self.trials})

    @property
    def total_budget(self) -> int:
        """Sum of the budgets of every evaluation (the cost of the search)."""
        return sum(t.budget for t in self.trials)

    @property
    def best_params(self) -> dict[str, Any]:
        return dict(self.best.params)

    def table(self) -> Table:
        """One row per trial: ``trial, config, bracket, rung, budget, score, seconds, params``."""
        import json

        rows = {
            "trial": [t.id for t in self.trials],
            "config": [t.config for t in self.trials],
            "bracket": [t.bracket for t in self.trials],
            "rung": [t.rung for t in self.trials],
            "budget": [t.budget for t in self.trials],
            "score": [t.score for t in self.trials],
            "seconds": [t.seconds for t in self.trials],
            "params": [json.dumps(t.params, sort_keys=True, default=str) for t in self.trials],
        }
        return Table(rows, name="tuning_trials")


# ---------------------------------------------------------------------------- selection
def selection_report(
    trials: Sequence[Trial],
    best: Trial,
    *,
    maximize: bool = True,
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, Any]:
    """Multiple-testing diagnostics for choosing ``best`` among the configs in ``trials``.

    Each config is represented by its highest-budget evaluation.  Keys: ``n_configs``,
    ``best_score``, ``score_std_across_configs``, ``expected_max_null`` (the best score to
    expect by luck alone: if every config had the skill of their mean score, the expected
    maximum -- minimum when minimising -- of ``n_configs`` scores with the observed
    cross-config spread, i.e. the mean score plus
    :func:`vietquant.analytics.expected_max_sharpe` of the spread; a best score near it is
    what selection among equals produces), and, when available, ``sharpe``, ``psr_zero``,
    ``dsr`` and ``sharpe_basis`` (``"excess_over_reference"`` when every config reports
    ``excess`` -- the per-episode paired difference agent minus reference policy on identical
    seeds -- else ``"returns"``; the series is sign-adjusted so higher is better; the
    cross-config Sharpe variance uses the same basis), ``bootstrap_optimism`` (paired episode
    bootstrap on ``returns``, in return units; needs equally long returns for all configs),
    ``corrected_score`` (``best_score`` minus that optimism, only when the score is the mean
    episode return; otherwise ``None`` and ``corrected_score_reason`` says why) and
    ``pvalue_bonferroni``.  Scores are reported in the objective's own units, sign as returned.
    """
    from vietquant import analytics

    final: dict[int, Trial] = {}
    for t in trials:
        cur = final.get(t.config)
        if cur is None or t.budget > cur.budget:
            final[t.config] = t
    reps = list(final.values())
    n = len(reps)
    sign = 1.0 if maximize else -1.0
    scores = [sign * t.score for t in reps]
    spread = statistics.stdev(scores) if n > 1 else 0.0
    report: dict[str, Any] = {
        "n_configs": n,
        "best_score": best.score,
        "score_std_across_configs": spread,
        "expected_max_null": sign
        * (statistics.fmean(scores) + analytics.expected_max_sharpe(n, spread * spread)),
    }
    winner = final.get(best.config, best)
    use_excess = all(t.excess is not None for t in reps)

    def basis(t: Trial) -> list[float] | None:
        values = t.excess if use_excess else t.returns
        return None if values is None else [sign * v for v in values]

    wseries = basis(winner)
    sr = None if wseries is None or len(wseries) < 4 else analytics.sharpe_ratio(wseries, 1)
    if wseries is not None and sr is not None:
        report["sharpe"] = sr
        report["sharpe_basis"] = "excess_over_reference" if use_excess else "returns"
        report["psr_zero"] = analytics.psr(wseries)
        srs = [
            v
            for t in reps
            if (b := basis(t)) is not None and len(b) >= 4
            if (v := analytics.sharpe_ratio(b, 1)) is not None
        ]
        variance = statistics.variance(srs) if len(srs) > 1 else 0.0
        report["dsr"] = analytics.dsr(wseries, max(n, 1), variance)
    with_returns = [t for t in reps if t.returns is not None]
    lengths = {len(t.returns or ()) for t in with_returns}
    if n > 1 and len(with_returns) == n and len(lengths) == 1 and next(iter(lengths)) >= 4:
        series = [[sign * r for r in (t.returns or ())] for t in with_returns]
        optimism = _bootstrap_optimism(series, n_boot, seed)
        if optimism is not None:
            report["bootstrap_optimism"] = optimism
            if best.returns and math.isclose(
                best.score, statistics.fmean(best.returns), rel_tol=1e-9, abs_tol=1e-12
            ):
                report["corrected_score"] = best.score - sign * optimism
            else:
                report["corrected_score"] = None
                report["corrected_score_reason"] = (
                    "the score is not the mean episode return, so the bootstrap optimism "
                    "(in return units) cannot be subtracted from it"
                )
    p = best.metrics.get("diff_pvalue")
    if p is not None:
        report["pvalue_bonferroni"] = min(1.0, p * n)
    return report


def _bootstrap_optimism(series: list[list[float]], n_boot: int, seed: int) -> float | None:
    """Mean of (best in-sample resample mean - that config's out-of-bag mean)."""
    rng = random.Random(seed)
    m = len(series[0])
    total, used = 0.0, 0
    for _ in range(n_boot):
        draw = [rng.randrange(m) for _ in range(m)]
        seen = set(draw)
        oob = [i for i in range(m) if i not in seen]
        if not oob:
            continue
        inside = [sum(s[i] for i in draw) / m for s in series]
        k = max(range(len(series)), key=inside.__getitem__)
        total += inside[k] - sum(series[k][i] for i in oob) / len(oob)
        used += 1
    return total / used if used else None


# ---------------------------------------------------------------------------- evaluation
def _normalise(
    raw: object,
) -> tuple[float, tuple[float, ...] | None, dict[str, float], tuple[float, ...] | None]:
    if isinstance(raw, Mapping):
        score = raw.get("score")
        returns = raw.get("returns")
        excess = raw.get("excess")
        metrics = raw.get("metrics") or {}
    else:
        score, returns, metrics, excess = raw, None, {}, None
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError(f"objective must return a finite score, got {score!r}")
    rets = None if returns is None else tuple(float(r) for r in returns)
    exc = None if excess is None else tuple(float(r) for r in excess)
    clean = {
        str(k): float(v)
        for k, v in dict(metrics).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    }
    return float(score), rets, clean, exc


def _run_trial(
    objective: Objective,
    spec: tuple[int, int, dict[str, Any], int, int, int, int],
    store_path: str | None,
    tags: tuple[str, ...],
    name: str,
) -> Trial:
    """Evaluate one trial (runs in a worker process under ``max_workers``)."""
    trial_id, config, params, budget, seed, bracket, rung = spec
    started = time.perf_counter()
    run_id: str | None = None
    if store_path is None:
        score, returns, metrics, excess = _normalise(objective(dict(params), budget, seed))
    else:
        from vietquant.experiments import ExperimentStore, track

        cfg = {"params": params, "budget": budget, "seed": seed, "bracket": bracket, "rung": rung}
        with track(
            "custom",
            cfg,
            name=f"{name}/{trial_id}",
            tags=tags,
            params=params,
            store=ExperimentStore(store_path),
        ) as run:
            run_id = run.id
            score, returns, metrics, excess = _normalise(objective(dict(params), budget, seed))
            extra = {} if excess is None else {"excess_mean": statistics.fmean(excess)}
            run.log_metrics(score=score, budget=float(budget), **metrics, **extra)
    return Trial(
        trial_id,
        config,
        params,
        budget,
        seed,
        score,
        bracket,
        rung,
        returns,
        metrics,
        time.perf_counter() - started,
        run_id,
        excess,
    )


class _Search:
    """Shared machinery: trial ids, optional process pool, store logging and the result."""

    def __init__(
        self,
        method: str,
        objective: Objective,
        *,
        seed: int,
        maximize: bool,
        max_workers: int | None,
        store: Any,
        name: str | None,
    ) -> None:
        if not callable(objective):
            raise ValueError("objective must be callable")
        self.method = method
        self.objective = objective
        self.seed = _count("seed", seed, minimum=-(2**63))
        if not isinstance(maximize, bool):
            raise ValueError("maximize must be a bool")
        self.maximize = maximize
        self.max_workers = None if max_workers is None else _count("max_workers", max_workers)
        self.store = store
        self.name = name or f"tune-{method}"
        self.trials: list[Trial] = []
        self._pool: ProcessPoolExecutor | None = None
        self._started = time.perf_counter()

    def __enter__(self) -> _Search:
        if self.store is not None:
            self.store.runs()  # create the schema once, before workers race to do it
        if self.max_workers is not None and self.max_workers > 1:
            self._pool = ProcessPoolExecutor(max_workers=self.max_workers)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)

    def evaluate(self, items: Sequence[tuple[int, dict[str, Any], int, int, int]]) -> list[Trial]:
        """Evaluate ``(config, params, budget, bracket, rung)`` items; results keep order."""
        specs = [
            (len(self.trials) + k, cfg, params, budget, self.seed, bracket, rung)
            for k, (cfg, params, budget, bracket, rung) in enumerate(items)
        ]
        path = None if self.store is None else str(self.store.path)
        tags = ("tune", self.method, "trial")
        if self._pool is None:
            done = [_run_trial(self.objective, s, path, tags, self.name) for s in specs]
        else:
            futures = [
                self._pool.submit(_run_trial, self.objective, s, path, tags, self.name)
                for s in specs
            ]
            done = [f.result() for f in futures]
        self.trials.extend(done)
        return done

    def key(self, trial: Trial) -> float:
        return trial.score if self.maximize else -trial.score

    def ranked(self, trials: Sequence[Trial]) -> list[Trial]:
        return sorted(trials, key=lambda t: (-self.key(t), t.id))

    def finish(self, candidates: Sequence[Trial]) -> TuneResult:
        best = self.ranked(candidates)[0]
        selection = selection_report(
            self.trials, best, maximize=self.maximize, seed=self.seed & 0x7FFFFFFF
        )
        if self.store is not None:
            from vietquant.experiments import track

            metrics = {
                "best_score": best.score,
                "n_evaluations": float(len(self.trials)),
                "total_budget": float(sum(t.budget for t in self.trials)),
            }
            for k, v in selection.items():
                if isinstance(v, float) and math.isfinite(v):
                    metrics[f"selection_{k}"] = v
            with track(
                "custom",
                {"method": self.method, "best_params": best.params, "seed": self.seed},
                name=self.name,
                tags=("tune", self.method, "summary"),
                params=best.params,
                store=self.store,
            ) as run:
                run.log_metrics(**metrics)
                run.log_params(duration_s=time.perf_counter() - self._started)
        return TuneResult(self.method, best, tuple(self.trials), selection, self.maximize)


def _draw(space: Mapping[str, Dimension], rng: random.Random) -> dict[str, Any]:
    return {name: dim.sample(rng) for name, dim in space.items()}


def _draws(space: Mapping[str, Dimension], n: int, rng: random.Random) -> list[dict[str, Any]]:
    return [_draw(space, rng) for _ in range(n)]


# ---------------------------------------------------------------------------- methods
def grid_search(
    objective: Objective,
    space: Space,
    *,
    budget: int,
    seed: int = 0,
    grid_points: int = 3,
    maximize: bool = True,
    max_workers: int | None = None,
    store: Any = None,
    name: str | None = None,
) -> TuneResult:
    """Evaluate the full grid at ``budget``: every ``Choice`` value, ``grid_points`` per range."""
    dims = _dimensions(space)
    budget = _count("budget", budget)
    points = _count("grid_points", grid_points)
    axes = [dim.grid(points) for dim in dims.values()]
    configs = [dict(zip(dims, combo, strict=True)) for combo in itertools.product(*axes)]
    with _Search(
        "grid",
        objective,
        seed=seed,
        maximize=maximize,
        max_workers=max_workers,
        store=store,
        name=name,
    ) as search:
        done = search.evaluate([(i, p, budget, 0, 0) for i, p in enumerate(configs)])
        return search.finish(done)


def random_search(
    objective: Objective,
    space: Space,
    *,
    n_trials: int,
    budget: int,
    seed: int = 0,
    maximize: bool = True,
    max_workers: int | None = None,
    store: Any = None,
    name: str | None = None,
) -> TuneResult:
    """``n_trials`` configs drawn from ``space`` (seeded), each evaluated at ``budget``."""
    dims = _dimensions(space)
    n_trials = _count("n_trials", n_trials)
    budget = _count("budget", budget)
    rng = random.Random(f"tune/{seed}")
    configs = _draws(dims, n_trials, rng)
    with _Search(
        "random",
        objective,
        seed=seed,
        maximize=maximize,
        max_workers=max_workers,
        store=store,
        name=name,
    ) as search:
        done = search.evaluate([(i, p, budget, 0, 0) for i, p in enumerate(configs)])
        return search.finish(done)


def _rungs(max_budget: int, n_rungs: int, eta: int) -> list[int]:
    """Budgets ``max * eta^-(k-1-i)`` (at least 1), the last one exactly ``max_budget``."""
    return [max(1, round(max_budget * eta ** -(n_rungs - 1 - i))) for i in range(n_rungs)]


def _halve(
    search: _Search,
    configs: list[tuple[int, dict[str, Any]]],
    budgets: Sequence[int],
    eta: int,
    bracket: int,
) -> list[Trial]:
    """Successive halving of ``configs`` over ``budgets``; returns the last rung's trials."""
    survivors = configs
    trials: list[Trial] = []
    for rung, budget in enumerate(budgets):
        trials = search.evaluate([(c, p, budget, bracket, rung) for c, p in survivors])
        if rung == len(budgets) - 1:
            break
        keep = max(1, len(survivors) // eta)
        top = search.ranked(trials)[:keep]
        by_config = {c: p for c, p in survivors}
        survivors = [(t.config, by_config[t.config]) for t in top]
    return trials


def successive_halving(
    objective: Objective,
    space: Space,
    *,
    n_configs: int,
    max_budget: int,
    min_budget: int = 1,
    eta: int = 3,
    seed: int = 0,
    maximize: bool = True,
    max_workers: int | None = None,
    store: Any = None,
    name: str | None = None,
) -> TuneResult:
    """Successive halving: ``n_configs`` random configs, rung ``i`` runs at ``max_budget *
    eta^(i - last)`` and keeps the top ``1/eta``; the last rung runs at ``max_budget``.

    The number of rungs is the largest ``k`` with ``min_budget * eta^(k-1) <= max_budget``.
    Each rung re-trains from scratch (objectives are stateless), so the total budget is
    ``sum_i n_i * b_i``, far below ``n_configs * max_budget``.
    """
    dims = _dimensions(space)
    n_configs = _count("n_configs", n_configs)
    max_budget = _count("max_budget", max_budget)
    min_budget = _count("min_budget", min_budget)
    eta = _count("eta", eta, minimum=2)
    if min_budget > max_budget:
        raise ValueError("min_budget must be <= max_budget")
    n_rungs = 1
    while min_budget * eta**n_rungs <= max_budget:
        n_rungs += 1
    rng = random.Random(f"tune/{seed}")
    configs = list(enumerate(_draws(dims, n_configs, rng)))
    with _Search(
        "successive_halving",
        objective,
        seed=seed,
        maximize=maximize,
        max_workers=max_workers,
        store=store,
        name=name,
    ) as search:
        last = _halve(search, configs, _rungs(max_budget, n_rungs, eta), eta, 0)
        return search.finish(last)


def hyperband(
    objective: Objective,
    space: Space,
    *,
    max_budget: int,
    min_budget: int = 1,
    eta: int = 3,
    seed: int = 0,
    maximize: bool = True,
    max_workers: int | None = None,
    store: Any = None,
    name: str | None = None,
) -> TuneResult:
    """Hyperband (Li et al. 2017, Algorithm 1) with ``R = max_budget``.

    ``s_max`` is the largest ``s`` with ``min_budget * eta^s <= R``.  Bracket ``s`` (from
    ``s_max`` down to 0) draws ``n = ceil((s_max + 1) / (s + 1) * eta^s)`` configs and runs
    successive halving over ``s + 1`` rungs ending at ``R``.  Returns the best final-rung
    trial over all brackets (all at ``R``).
    """
    dims = _dimensions(space)
    max_budget = _count("max_budget", max_budget)
    min_budget = _count("min_budget", min_budget)
    eta = _count("eta", eta, minimum=2)
    if min_budget > max_budget:
        raise ValueError("min_budget must be <= max_budget")
    s_max = 0
    while min_budget * eta ** (s_max + 1) <= max_budget:
        s_max += 1
    rng = random.Random(f"tune/{seed}")
    finals: list[Trial] = []
    next_config = 0
    with _Search(
        "hyperband",
        objective,
        seed=seed,
        maximize=maximize,
        max_workers=max_workers,
        store=store,
        name=name,
    ) as search:
        for s in range(s_max, -1, -1):
            n = math.ceil((s_max + 1) / (s + 1) * eta**s)
            configs = [(next_config + i, p) for i, p in enumerate(_draws(dims, n, rng))]
            next_config += n
            finals.extend(_halve(search, configs, _rungs(max_budget, s + 1, eta), eta, s_max - s))
        return search.finish(finals)


# ---------------------------------------------------------------------------- RL objective
def _nest(params: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in params.items():
        node = out
        *parents, leaf = key.split(".")
        for part in parents:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ValueError(f"parameter {key!r} conflicts with {part!r}")
            node = child
        if isinstance(node.get(leaf), dict):
            raise ValueError(f"parameter {key!r} conflicts with its nested parameters")
        node[leaf] = value
    return out


def _merge(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class RLObjective:
    """Train ``agent`` for ``budget`` episodes, score it on a validation env.

    ``budget`` is the number of training episodes.  The agent is built with
    :func:`vietquant.rl.agents.make_agent` from ``fixed_params`` merged with the searched
    ``params`` (dotted names nest), trained on ``make(env_id, train_config)`` with ``seed``,
    then its greedy policy is compared by :func:`vietquant.rl.evaluate.compare_policies` with
    the ``random`` agent on ``make(env_id, validation_config)`` over ``validation_episodes``
    episodes with seeds ``validation_seed ..`` (identical for every config).  The score is
    the agent's mean validation return; ``metrics`` hold ``diff_mean`` and ``diff_pvalue``
    against random and ``std_return``; ``returns`` are the per-episode validation returns and
    ``excess`` the per-episode paired difference agent - random on the same seeds.

    Give disjoint train and validation data through the env configs (for ``Trading-v0``,
    ``start``/``end``), leaving one bar between them.  ``validation_config`` defaults to
    ``train_config``.
    """

    agent: str
    env_id: str
    train_config: Mapping[str, Any] | None = None
    validation_config: Mapping[str, Any] | None = None
    fixed_params: Mapping[str, Any] = field(default_factory=dict)
    validation_episodes: int = 20
    validation_seed: int = 10_000
    n_boot: int = 500

    def __post_init__(self) -> None:
        _count("validation_episodes", self.validation_episodes, minimum=2)
        _count("n_boot", self.n_boot)

    def __call__(self, params: dict[str, Any], budget: int, seed: int) -> dict[str, Any]:
        from vietquant.rl.agents import make_agent
        from vietquant.rl.evaluate import compare_policies, evaluate_policy
        from vietquant.rl.registry import make

        kwargs = _merge(self.fixed_params, _nest(params))
        kwargs.setdefault("seed", seed)
        train_env = make(self.env_id, self.train_config)
        agent = make_agent(self.agent, train_env, **kwargs)
        agent.learn(train_env, budget, seed=seed)
        val_config = self.train_config if self.validation_config is None else self.validation_config
        val_env = make(self.env_id, val_config)

        def random_reference() -> Any:  # fresh each time: same seed, same episode sequence
            return make_agent("random", val_env, seed=seed).policy()

        policies = {"random": random_reference(), "agent": agent.policy()}
        table = compare_policies(
            val_env,
            policies,
            episodes=self.validation_episodes,
            seed=self.validation_seed,
            baseline="random",
            n_boot=self.n_boot,
        )
        row = {name: i for i, name in enumerate(table["policy"])}["agent"]
        evaluated = evaluate_policy(
            val_env,
            policies["agent"],
            episodes=self.validation_episodes,
            seed=self.validation_seed,
            n_boot=10,
        )
        metrics = {
            "std_return": table["std_return"][row],
            "diff_mean": table["diff_mean"][row],
            "diff_pvalue": table["diff_pvalue"][row],
        }
        baseline_returns = evaluate_policy(
            val_env,
            random_reference(),
            episodes=self.validation_episodes,
            seed=self.validation_seed,
            n_boot=10,
        )["returns"]
        excess = [a - b for a, b in zip(evaluated["returns"], baseline_returns, strict=True)]
        return {
            "score": table["mean_return"][row],
            "returns": evaluated["returns"],
            "excess": excess,
            "metrics": metrics,
        }


# ---------------------------------------------------------------------------- config runner

_SPACE_KINDS: dict[str, Any] = {
    "choice": Choice,
    "uniform": Uniform,
    "loguniform": LogUniform,
    "int": IntUniform,
}


def space_from_config(raw: object) -> Space:
    """``{"name": {"choice": [...]} | {"uniform": [lo, hi]} | {"loguniform": [lo, hi]} |
    {"int": [lo, hi]}}`` to a search space (dotted names nest into the agent params)."""
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("space must be a non-empty object")
    out: dict[str, Any] = {}
    for name, value in raw.items():
        if (
            not isinstance(value, Mapping)
            or len(value) != 1
            or next(iter(value)) not in _SPACE_KINDS
        ):
            raise ValueError(
                f"space.{name} must be one of {sorted(_SPACE_KINDS)}: [values or bounds]"
            )
        kind, bounds = next(iter(value.items()))
        if not isinstance(bounds, list):
            raise ValueError(f"space.{name}.{kind} must be a list")
        cls = _SPACE_KINDS[kind]
        out[name] = cls(tuple(bounds)) if kind == "choice" else cls(*bounds)
    return out


def run_tune(config: Mapping[str, Any]) -> TuneResult:
    """Tune an agent from a JSON-ready config (``vietquant rl tune``).

    Keys: ``env`` (``{"id", "train_config", "validation_config"}``; give disjoint data or seeds),
    ``agent`` (``{"name", "params"}``: fixed params), ``space`` (see :func:`space_from_config`),
    ``method`` (``grid`` | ``random`` | ``successive_halving`` | ``hyperband``, default
    ``random``), ``options`` (the method's keyword arguments, e.g. ``n_trials`` and ``budget``,
    or ``max_budget``), ``seed``, ``validation`` (``episodes``, ``seed``, ``n_boot``) and an
    optional ``title``.  Invalid configs raise ``ValueError`` naming the field.
    """
    from vietquant.core.spec import _object

    spec = _object(
        config, "config",
        required={"env", "agent", "space"},
        optional={"title", "method", "options", "seed", "validation"},
    )  # fmt: skip
    env = _object(spec["env"], "env", required={"id"},
                  optional={"train_config", "validation_config"})  # fmt: skip
    agent = _object(spec["agent"], "agent", required={"name"}, optional={"params"})
    validation = _object(spec.get("validation", {}), "validation", required=set(),
                         optional={"episodes", "seed", "n_boot"})  # fmt: skip
    objective = RLObjective(
        agent=agent["name"],
        env_id=env["id"],
        train_config=env.get("train_config"),
        validation_config=env.get("validation_config"),
        fixed_params=dict(agent.get("params", {})),
        validation_episodes=validation.get("episodes", 20),
        validation_seed=validation.get("seed", 10_000),
        n_boot=validation.get("n_boot", 500),
    )
    methods: dict[str, Callable[..., TuneResult]] = {
        "grid": grid_search,
        "random": random_search,
        "successive_halving": successive_halving,
        "hyperband": hyperband,
    }
    method = spec.get("method", "random")
    if method not in methods:
        raise ValueError(f"method must be one of {sorted(methods)}")
    options = spec.get("options", {})
    if not isinstance(options, dict):
        raise ValueError("options must be an object")
    seed = spec.get("seed", 0)
    return methods[method](objective, space_from_config(spec["space"]), seed=seed, **options)
