"""Robustness and stress testing of RL policies.

Tools, all deterministic given their seeds and built on the stdlib scenario generators of
:mod:`vietquant.synth.scenarios`:

* :func:`evaluate_robustness` plays policies on simulated markets from stress presets
  (``crash``, ``vol_spike``, ``liquidity_drought``, ``trend``, ``mean_reverting``) or any
  scenario spec, several seeded draws each, and reports per scenario the mean, standard
  deviation, CVaR (mean of the worst ``alpha`` share of draws), worst case, and across scenarios
  the *rank stability*: the mean pairwise Spearman correlation of the policy rankings of
  different scenarios (1 = the same ordering everywhere, near 0 or below = the ranking depends
  on the regime).  Draws are paired: every policy sees the same simulated market.
* :func:`random_scenarios` draws domain-randomised specs (volatility, drift of either sign,
  jumps, cost level, liquidity) for :func:`evaluate_robustness`.
* :class:`DomainRandomization` wraps an environment *factory*: at each reset it draws config
  parameters, builds a fresh environment and records the draw in ``info`` (``dr_<name>``), so
  an agent trained through it sees a distribution of environments (Tobin et al. 2017 domain
  randomisation, applied to markets).
* :class:`LatencyWrapper`, :func:`adversarial_stress` and :func:`stress_evaluator` perturb costs
  and decision latency and search for the worst case in a box of perturbations (random corners
  and samples followed by a shrinking local search).
* :func:`sensitivity_curve` traces a metric against one scenario parameter.
* :func:`regime_conditioned_metrics` splits a policy's per-step returns by the causal regime
  labels of :mod:`vietquant.regimes`.

Policies enter as *factories* ``policy_factory(env) -> policy`` (for example
``lambda env: policies.sma_trend(env, 10, 50)`` or ``lambda env: agent.policy()``), because
reference policies read their environment; the factory always receives the plain (unwrapped)
bar environment.

Limits.  Bar environments ignore traded volume: a lower ``volume_multiplier`` matters only
through the ``cost_multiplier`` coupling in :func:`random_scenarios`.  Simulated scenarios
test sensitivity to the assumed dynamics; they do not prove behaviour in real markets.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from vietquant.data.bars import MarketData
from vietquant.rl.core import Action, Env, Info, Observation, StepResult, Wrapper
from vietquant.rl.spaces import Box, Discrete
from vietquant.rl.validation import episode_metrics
from vietquant.tables import Table

__all__ = [
    "DomainRandomization",
    "LatencyWrapper",
    "RobustnessResult",
    "adversarial_stress",
    "evaluate_robustness",
    "random_scenarios",
    "regime_conditioned_metrics",
    "sensitivity_curve",
    "stress_env_factory",
    "stress_evaluator",
]

Policy = Callable[..., Any]
PolicyFactory = Callable[[Env], Policy]
StressEnvFactory = Callable[[MarketData, Mapping[str, float]], Env]
_METRICS = ("total_return", "episode_return", "sharpe")
_START = datetime(2020, 1, 1, tzinfo=UTC)


def _int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return value


# ---------------------------------------------------------------------- domain randomisation


def _draw(name: str, rule: Any, rng: random.Random) -> Any:
    """One draw: a constant, ``[lo, hi]``, ``{"uniform"|"loguniform"|"randint": [lo, hi]}``,
    or ``{"choice": [...]}``."""
    if isinstance(rule, bool) or not isinstance(rule, (list, tuple, dict)):
        return rule
    if isinstance(rule, (list, tuple)):
        rule = {"uniform": rule}
    if len(rule) != 1:
        raise ValueError(f"ranges[{name!r}] must be a constant, [lo, hi] or a single-key dict")
    ((kind, arg),) = rule.items()
    if kind == "choice":
        if not isinstance(arg, (list, tuple)) or not arg:
            raise ValueError(f"ranges[{name!r}].choice must be a nonempty list")
        return arg[rng.randrange(len(arg))]
    if kind not in ("uniform", "loguniform", "randint"):
        raise ValueError(f"ranges[{name!r}]: unknown rule {kind!r}")
    if (
        not isinstance(arg, (list, tuple))
        or len(arg) != 2
        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in arg)
        or not arg[0] <= arg[1]
    ):
        raise ValueError(f"ranges[{name!r}].{kind} must be [lo, hi] with lo <= hi")
    lo, hi = arg
    if kind == "randint":
        if not (isinstance(lo, int) and isinstance(hi, int)):
            raise ValueError(f"ranges[{name!r}].randint bounds must be ints")
        return rng.randint(lo, hi)
    if kind == "loguniform":
        if lo <= 0:
            raise ValueError(f"ranges[{name!r}].loguniform bounds must be positive")
        return math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * rng.random())
    return float(lo) + (float(hi) - float(lo)) * rng.random()


def _same_space(a: Discrete | Box, b: Discrete | Box) -> bool:
    if isinstance(a, Discrete) and isinstance(b, Discrete):
        return a.n == b.n
    if isinstance(a, Box) and isinstance(b, Box):
        return a.shape == b.shape
    return False


class DomainRandomization(Wrapper):
    """Resample environment parameters at every reset and record the draw in ``info``.

    ``make_env(params)`` builds an environment from the dict of drawn parameters;
    ``ranges`` maps parameter names to a constant, ``[lo, hi]`` (uniform),
    ``{"loguniform": [lo, hi]}``, ``{"uniform": [lo, hi]}``, ``{"randint": [lo, hi]}`` or
    ``{"choice": [...]}`` (choice values must be JSON scalars).  Every environment built must
    have the same observation and action space.  Episode ``i`` of the sequence started by
    ``reset(seed=s)`` (or the constructor ``seed``) uses the draw and the inner environment seed
    derived from ``(s, i)`` only, so equal seeds give equal parameter sequences and trajectories,
    whatever the policy does (policy comparisons stay paired).  ``info`` gains ``dr_<name>`` for
    each parameter at reset and at every step; ``draws`` lists the draws made so far.

    Use it to train robust agents, then judge them with :func:`evaluate_robustness` on held-out
    scenarios: training on a wide range is not evidence of robustness outside that range.
    """

    def __init__(
        self,
        make_env: Callable[[dict[str, Any]], Env],
        ranges: Mapping[str, Any],
        *,
        seed: int = 0,
    ) -> None:
        if not callable(make_env):
            raise ValueError("make_env must be callable")
        if not isinstance(ranges, Mapping) or not ranges:
            raise ValueError("ranges must be a non-empty mapping")
        if any(not isinstance(k, str) or not k for k in ranges):
            raise ValueError("ranges keys must be non-empty strings")
        self._make_env = make_env
        self._ranges = dict(ranges)
        self._base_seed = _int("seed", seed, 0)
        self._episode = -1
        self.draws: list[dict[str, Any]] = []
        self._current: dict[str, Any] = {}
        # validate every rule and fix the spaces from the episode-0 draw
        first = self._sample(self._base_seed, 0)
        super().__init__(make_env(dict(first)))

    @classmethod
    def for_env(
        cls,
        env_id: str,
        config: Mapping[str, Any],
        ranges: Mapping[str, Any],
        *,
        seed: int = 0,
    ) -> DomainRandomization:
        """Randomise config keys of a registered env: ``make(env_id, {**config, **draw})``."""
        from vietquant.rl.registry import make

        return cls(lambda draw: make(env_id, {**config, **draw}), ranges, seed=seed)

    def _sample(self, base: int, episode: int) -> dict[str, Any]:
        rng = random.Random(f"{base}/{episode}/draw")
        draw = {name: _draw(name, rule, rng) for name, rule in self._ranges.items()}
        for name, value in draw.items():
            if value is not None and not isinstance(value, (bool, int, float, str)):
                raise ValueError(f"ranges[{name!r}] must draw a JSON scalar")
        return draw

    def reset(self, seed: int | None = None, options: Any = None) -> tuple[Observation, Info]:
        if seed is not None:
            self._base_seed = _int("seed", seed, 0)
            self._episode = 0
        else:
            self._episode += 1
        draw = self._sample(self._base_seed, self._episode)
        env = self._make_env(dict(draw))
        if not _same_space(env.observation_space, self.observation_space) or not _same_space(
            env.action_space, self.action_space
        ):
            raise ValueError(f"draw {draw} changed the observation or action space")
        self.env = env
        self._current = {f"dr_{k}": v for k, v in draw.items()}
        self.draws.append(draw)
        inner_seed = random.Random(f"{self._base_seed}/{self._episode}/env").getrandbits(31)
        observation, info = env.reset(seed=inner_seed, options=options)
        return observation, {**info, **self._current}

    def step(self, action: Action) -> StepResult:
        observation, reward, terminated, truncated, info = self.env.step(action)
        return observation, reward, terminated, truncated, {**info, **self._current}


class LatencyWrapper(Wrapper):
    """Execute each action ``delay`` decisions late (stale-signal / slow-link stress).

    The action chosen at decision ``t`` is applied at ``t + delay``; the first ``delay``
    decisions of an episode apply ``neutral_action`` (default: flat for environments with
    ``action_for_position``, otherwise the first allowed discrete action or the zero /
    mid-range vector of a box).  With ``delay > 0``, a delayed discrete action that the
    environment's ``action_mask()`` no longer allows is replaced by the neutral action if that
    is allowed, else by the first allowed action (with ``delay = 0`` the environment rejects a
    forbidden action as usual).  ``info["latency"]`` is the delay and
    ``info["latency_replaced"]`` says whether this step's action was replaced.
    """

    def __init__(self, env: Env, delay: int, neutral_action: Action | None = None) -> None:
        super().__init__(env)
        self.delay = _int("delay", delay, 0)
        self._neutral = neutral_action
        self._queue: list[Action] = []

    def _neutral_action(self) -> Action:
        if self._neutral is not None:
            return self._neutral
        base = self.env.unwrapped
        if hasattr(base, "action_for_position"):
            return base.action_for_position(0.0)  # type: ignore[no-any-return]
        space = self.action_space
        if isinstance(space, Discrete):
            mask = self.env.action_mask()
            return next(i for i in range(space.n) if mask is None or mask[i])
        return tuple(min(max(0.0, lo), hi) for lo, hi in zip(space.low, space.high, strict=True))

    def reset(self, seed: int | None = None, options: Any = None) -> tuple[Observation, Info]:
        observation, info = self.env.reset(seed=seed, options=options)
        self._queue = [self._neutral_action()] * self.delay
        return observation, {**info, "latency": self.delay}

    def step(self, action: Action) -> StepResult:
        self._queue.append(action)
        delayed = self._queue.pop(0)
        mask = self.env.action_mask()
        replaced = (
            self.delay > 0
            and mask is not None
            and isinstance(delayed, int)
            and self.action_space.contains(delayed)
            and not mask[delayed]
        )
        if replaced:
            assert mask is not None
            neutral = self._neutral_action()
            delayed = neutral if isinstance(neutral, int) and mask[neutral] else mask.index(True)
        observation, reward, terminated, truncated, info = self.env.step(delayed)
        info = {**info, "latency": self.delay, "latency_replaced": replaced}
        return observation, reward, terminated, truncated, info


# ---------------------------------------------------------------------- scenarios


def stress_env_factory(env_id: str = "vietquant/Trading-v0", **config: Any) -> StressEnvFactory:
    """An ``env_factory`` for the robustness tools: ``cls(data, **config)`` with scaled costs.

    ``commission_bps`` and ``slippage_bps`` (read from ``config``, default 1.0 each) are
    multiplied by ``stress["cost_multiplier"]``.  Everything else in ``config`` is passed on.
    """
    if "data" in config:
        raise ValueError("config must not contain data")

    def factory(data: MarketData, stress: Mapping[str, float]) -> Env:
        from vietquant.rl.registry import env_class

        mult = float(stress.get("cost_multiplier", 1.0))
        scaled = {
            **config,
            "commission_bps": float(config.get("commission_bps", 1.0)) * mult,
            "slippage_bps": float(config.get("slippage_bps", 1.0)) * mult,
        }
        cls: Any = env_class(env_id)
        return cls(data, **scaled)  # type: ignore[no-any-return]

    return factory


def _resolve_spec(spec: str | Mapping[str, Any], n_steps: int | None) -> dict[str, Any]:
    from vietquant.synth import scenarios

    out = scenarios.preset(spec) if isinstance(spec, str) else {**spec}
    if not isinstance(out, dict) or "model" not in out:
        raise ValueError("a scenario must be a preset name or a synth spec with a 'model'")
    out.setdefault("params", {})
    out["params"] = dict(out["params"])
    if n_steps is not None:
        out["n_steps"] = n_steps
    scenarios.validate_spec(out)
    return out


def _simulate(
    spec: Mapping[str, Any], seed: int, draw: int, symbol: str
) -> tuple[MarketData, dict[str, float]]:
    from vietquant.synth import scenarios

    rng = random.Random(f"{seed}/{spec.get('name', spec['model'])}/{draw}")
    scenario = scenarios.sample_scenario(dict(spec), rng)
    path = scenario.simulate(rng, 1)[0]
    data = scenarios.to_market_data(
        path, [symbol], _START, rng=rng, volume_multiplier=scenario.volume_multiplier
    )
    stress = {
        "cost_multiplier": scenario.cost_multiplier,
        "volume_multiplier": scenario.volume_multiplier,
    }
    return data, stress


def random_scenarios(
    n: int,
    *,
    seed: int = 0,
    base: str | Mapping[str, Any] = "crash",
    volatility: Sequence[float] = (0.10, 0.60),
    drift: Sequence[float] = (-0.50, 0.50),
    jump_intensity: Sequence[float] = (0.0, 10.0),
    jump_mean: Sequence[float] = (-0.10, 0.0),
    cost_multiplier: Sequence[float] = (1.0, 5.0),
    liquidity: Sequence[float] = (0.25, 1.0),
    n_steps: int = 252,
) -> dict[str, dict[str, Any]]:
    """``n`` domain-randomised Merton scenario specs, named ``rand_000``, ``rand_001``...

    Per draw: annual volatility (log-uniform), annual drift (uniform over a range that
    contains both signs by default), jump intensity per year and mean jump (uniform), a cost
    level (log-uniform) and a liquidity factor ``L`` in ``(0, 1]`` (log-uniform).  Costs scale
    by ``cost_multiplier / sqrt(L)`` (spreads widen as liquidity falls) and volumes by ``L``.
    ``base`` supplies ``jump_std`` and ``dt`` (the ``crash`` preset by default).
    """
    _int("n", n, 1)
    _int("n_steps", n_steps, 1)
    template = _resolve_spec(base, n_steps)
    params = template["params"]
    rng = random.Random(f"{seed}/random_scenarios")
    out: dict[str, dict[str, Any]] = {}
    for i in range(n):
        name = f"rand_{i:03d}"
        liq = _draw("liquidity", {"loguniform": list(liquidity)}, rng)
        cost = _draw("cost_multiplier", {"loguniform": list(cost_multiplier)}, rng)
        out[name] = {
            "name": name,
            "model": "merton",
            "n_steps": n_steps,
            "dt": template.get("dt", 1.0 / 252.0),
            "params": {
                "mu": _draw("drift", list(drift), rng),
                "sigma": _draw("volatility", {"loguniform": list(volatility)}, rng),
                "jump_intensity": _draw("jump_intensity", list(jump_intensity), rng),
                "jump_mean": _draw("jump_mean", list(jump_mean), rng),
                "jump_std": params.get("jump_std", 0.04),
            },
            "cost_multiplier": cost / math.sqrt(liq),
            "volume_multiplier": liq,
        }
    return out


# ---------------------------------------------------------------------- robustness table


def _cvar(values: Sequence[float], alpha: float) -> float:
    k = max(1, math.ceil(alpha * len(values)))
    return statistics.fmean(sorted(values)[:k])


def _metric_value(metrics: Mapping[str, Any], metric: str) -> float:
    value = metrics[metric]
    return 0.0 if value is None else float(value)


def _check_metric(metric: str, alpha: float) -> None:
    if metric not in _METRICS:
        raise ValueError(f"metric must be one of {_METRICS}")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("cvar_alpha must be in (0, 1]")


def _play_scenario(
    env_factory: StressEnvFactory,
    policy_factories: Mapping[str, PolicyFactory],
    spec: Mapping[str, Any],
    *,
    n_draws: int,
    seed: int,
    metric: str,
    symbol: str,
    periods_per_year: int,
) -> dict[str, list[float]]:
    values: dict[str, list[float]] = {name: [] for name in policy_factories}
    for draw in range(n_draws):
        data, stress = _simulate(spec, seed, draw, symbol)
        env = env_factory(data, stress)
        for name, factory in policy_factories.items():
            result = episode_metrics(
                env, factory(env.unwrapped), seed=seed + draw, periods_per_year=periods_per_year
            )
            values[name].append(_metric_value(result, metric))
    return values


def _ranks(means: Mapping[str, float]) -> dict[str, float]:
    """1 = best (largest mean); ties share the average rank."""
    ordered = sorted(means, key=lambda n: -means[n])
    ranks: dict[str, float] = {}
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and means[ordered[j + 1]] == means[ordered[i]]:
            j += 1
        for name in ordered[i : j + 1]:
            ranks[name] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


@dataclass(slots=True)
class RobustnessResult:
    """Output of :func:`evaluate_robustness`.

    ``table``: one row per (policy, scenario) with ``n``, ``mean``, ``std``, ``cvar``,
    ``worst`` and ``best``.  ``summary``: one row per policy over all scenarios: mean of the
    scenario means, the worst scenario mean, pooled ``cvar`` and ``worst`` draw, and the rank
    mean / standard deviation / worst across scenarios.  ``rank_stability`` is the mean pairwise
    Spearman correlation of the scenario rankings (``None`` with fewer than 2 policies or
    scenarios).  ``values[policy][scenario]`` holds the raw per-draw metric.
    """

    table: Table
    summary: Table
    rank_stability: float | None
    values: dict[str, dict[str, list[float]]]
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "table": self.table.to_dict(),
            "summary": self.summary.to_dict(),
            "rank_stability": self.rank_stability,
        }


def evaluate_robustness(
    env_factory: StressEnvFactory,
    policies: Mapping[str, PolicyFactory],
    scenarios: Mapping[str, str | Mapping[str, Any]] | Sequence[str],
    *,
    n_draws: int = 5,
    seed: int = 0,
    metric: str = "total_return",
    cvar_alpha: float = 0.2,
    n_steps: int | None = None,
    symbol: str = "SYN",
    periods_per_year: int = 252,
) -> RobustnessResult:
    """Evaluate every policy on ``n_draws`` simulated markets of every scenario.

    ``env_factory(data, stress)`` builds the environment (:func:`stress_env_factory`; ``stress``
    holds ``cost_multiplier`` and ``volume_multiplier`` of the sampled scenario);
    ``policies`` maps names to ``policy_factory(env)``; ``scenarios`` maps names to a preset
    name or a ``vietquant.synth.scenarios`` spec (a plain list of preset names also works).
    Draw ``i`` of a scenario is the same simulated market for every policy and episode seed
    ``seed + i``.  ``metric``: ``total_return`` (final equity / initial - 1), ``episode_return``
    (sum of rewards) or ``sharpe`` (undefined values count as 0).  ``n_steps`` overrides the
    scenario length.  The CVaR is the mean of the worst ``ceil(cvar_alpha * n)`` draws.
    """
    _check_metric(metric, cvar_alpha)
    _int("n_draws", n_draws, 1)
    _int("seed", seed, 0)
    if not policies:
        raise ValueError("policies must not be empty")
    named = {s: s for s in scenarios} if not isinstance(scenarios, Mapping) else dict(scenarios)
    if not named:
        raise ValueError("scenarios must not be empty")
    specs = {name: _resolve_spec(spec, n_steps) for name, spec in named.items()}

    values: dict[str, dict[str, list[float]]] = {p: {} for p in policies}
    for scenario, spec in specs.items():
        played = _play_scenario(
            env_factory,
            policies,
            spec,
            n_draws=n_draws,
            seed=seed,
            metric=metric,
            symbol=symbol,
            periods_per_year=periods_per_year,
        )
        for policy, series in played.items():
            values[policy][scenario] = series

    rows: dict[str, list[object]] = {
        k: [] for k in ("policy", "scenario", "n", "mean", "std", "cvar", "worst", "best")
    }
    for policy, by_scenario in values.items():
        for scenario, series in by_scenario.items():
            row = {
                "policy": policy,
                "scenario": scenario,
                "n": len(series),
                "mean": statistics.fmean(series),
                "std": statistics.stdev(series) if len(series) > 1 else None,
                "cvar": _cvar(series, cvar_alpha),
                "worst": min(series),
                "best": max(series),
            }
            for key, value in row.items():
                rows[key].append(value)

    means = {s: {p: statistics.fmean(values[p][s]) for p in policies} for s in specs}
    ranks = {s: _ranks(means[s]) for s in specs}
    stability = _rank_stability(ranks, list(policies))
    summary: dict[str, list[object]] = {
        k: []
        for k in (
            "policy",
            "mean",
            "worst_scenario_mean",
            "cvar",
            "worst",
            "rank_mean",
            "rank_std",
            "rank_worst",
        )
    }
    for policy in policies:
        pooled = [v for series in values[policy].values() for v in series]
        policy_ranks = [ranks[s][policy] for s in specs]
        row = {
            "policy": policy,
            "mean": statistics.fmean(means[s][policy] for s in specs),
            "worst_scenario_mean": min(means[s][policy] for s in specs),
            "cvar": _cvar(pooled, cvar_alpha),
            "worst": min(pooled),
            "rank_mean": statistics.fmean(policy_ranks),
            "rank_std": statistics.pstdev(policy_ranks),
            "rank_worst": max(policy_ranks),
        }
        for key, value in row.items():
            summary[key].append(value)
    config = {
        "metric": metric,
        "n_draws": n_draws,
        "seed": seed,
        "cvar_alpha": cvar_alpha,
        "scenarios": specs,
    }
    return RobustnessResult(
        Table(rows, name="robustness"),
        Table(summary, name="robustness_summary"),
        stability,
        values,
        config,
    )


def _rank_stability(
    ranks: Mapping[str, Mapping[str, float]], policies: Sequence[str]
) -> float | None:
    if len(policies) < 2 or len(ranks) < 2:
        return None
    vectors = [[r[p] for p in policies] for r in ranks.values()]
    correlations = []
    for a, b in itertools.combinations(vectors, 2):
        try:
            correlations.append(statistics.correlation(a, b))
        except statistics.StatisticsError:  # a scenario ranks every policy equally
            continue
    return statistics.fmean(correlations) if correlations else None


# ---------------------------------------------------------------------- sensitivity


def sensitivity_curve(
    env_factory: StressEnvFactory,
    policy_factory: PolicyFactory,
    scenario: str | Mapping[str, Any],
    parameter: str,
    values: Sequence[float],
    *,
    n_draws: int = 5,
    seed: int = 0,
    metric: str = "total_return",
    cvar_alpha: float = 0.2,
    n_steps: int | None = None,
    symbol: str = "SYN",
    periods_per_year: int = 252,
) -> Table:
    """Metric of one policy against one scenario parameter.

    ``parameter`` is a key of the scenario's ``params`` (``sigma``, ``mu``, ``jump_intensity``,
    ``kappa``...) or one of ``cost_multiplier`` / ``volume_multiplier``; each value in
    ``values`` replaces it in ``scenario`` (a preset name or spec).  Columns: ``value``, ``n``,
    ``mean``, ``std``, ``cvar``, ``worst``.  Every value uses the same draw seeds.
    """
    _check_metric(metric, cvar_alpha)
    _int("n_draws", n_draws, 1)
    if not values:
        raise ValueError("values must not be empty")
    base = _resolve_spec(scenario, n_steps)
    top_level = parameter in ("cost_multiplier", "volume_multiplier")
    if (
        not top_level
        and parameter not in base["params"]
        and parameter not in base.get("randomize", {})
    ):
        raise ValueError(f"{parameter!r} is not a parameter of scenario {base.get('name')!r}")
    cols: dict[str, list[object]] = {k: [] for k in ("value", "n", "mean", "std", "cvar", "worst")}
    for value in values:
        spec = {
            **base,
            "params": dict(base["params"]),
            "randomize": dict(base.get("randomize", {})),
        }
        spec["randomize"].pop(parameter, None)
        if top_level:
            spec[parameter] = float(value)
        else:
            spec["params"][parameter] = value
        series = _play_scenario(
            env_factory,
            {"policy": policy_factory},
            spec,
            n_draws=n_draws,
            seed=seed,
            metric=metric,
            symbol=symbol,
            periods_per_year=periods_per_year,
        )["policy"]
        row = {
            "value": value,
            "n": len(series),
            "mean": statistics.fmean(series),
            "std": statistics.stdev(series) if len(series) > 1 else None,
            "cvar": _cvar(series, cvar_alpha),
            "worst": min(series),
        }
        for key, item in row.items():
            cols[key].append(item)
    return Table(cols, name="sensitivity")


# ---------------------------------------------------------------------- adversarial search


def stress_evaluator(
    env_factory: StressEnvFactory,
    policy_factory: PolicyFactory,
    data: MarketData,
    *,
    seeds: Sequence[int] = (0,),
    metric: str = "total_return",
    periods_per_year: int = 252,
) -> Callable[[Mapping[str, float]], float]:
    """``evaluate(params) -> metric`` for :func:`adversarial_stress` on fixed ``data``.

    ``params`` may hold ``cost_multiplier`` (passed to ``env_factory``) and ``latency``
    (rounded to whole decisions, applied with :class:`LatencyWrapper`); the mean metric over
    ``seeds`` is returned.
    """
    _check_metric(metric, 1.0)
    if not seeds:
        raise ValueError("seeds must not be empty")

    def evaluate(params: Mapping[str, float]) -> float:
        unknown = set(params) - {"cost_multiplier", "latency"}
        if unknown:
            raise ValueError(f"unknown stress parameter(s) {sorted(unknown)}")
        env = env_factory(data, {"cost_multiplier": float(params.get("cost_multiplier", 1.0))})
        policy = policy_factory(env.unwrapped)
        delay = round(params.get("latency", 0))
        play: Env = LatencyWrapper(env, delay) if delay else env
        return statistics.fmean(
            _metric_value(
                episode_metrics(play, policy, seed=s, periods_per_year=periods_per_year), metric
            )
            for s in seeds
        )

    return evaluate


def adversarial_stress(
    evaluate: Callable[[Mapping[str, float]], float],
    bounds: Mapping[str, tuple[float, float]],
    *,
    budget: int = 40,
    seed: int = 0,
) -> dict[str, Any]:
    """Find the perturbation in the box ``bounds`` that minimises ``evaluate`` (worst case).

    Search: all corners of the box (up to 3 dimensions, which is where monotone cost/latency
    effects peak) plus uniform random points use half of ``budget``; the rest refines the best
    point by Gaussian steps whose scale shrinks from 20% of each range, keeping improvements.
    Integer bounds (both ``int``) give integer values.  Not a global optimiser: it reports the
    worst case *found*, which bounds the true worst case from above.  Returns ``params`` and
    ``value`` of the worst point, ``history`` (``[(params, value), ...]`` in evaluation order)
    and ``evaluations``.
    """
    _int("budget", budget, 2)
    if not bounds:
        raise ValueError("bounds must not be empty")
    names = list(bounds)
    for name, (lo, hi) in bounds.items():
        if not lo <= hi:
            raise ValueError(f"bounds[{name!r}] must satisfy lo <= hi")
    rng = random.Random(f"{seed}/adversarial")
    integral = {n: all(isinstance(v, int) for v in bounds[n]) for n in names}

    def clip(name: str, x: float) -> float:
        lo, hi = bounds[name]
        x = min(max(x, lo), hi)
        return int(round(x)) if integral[name] else x

    history: list[tuple[dict[str, float], float]] = []

    def run(point: dict[str, float]) -> float:
        value = float(evaluate(point))
        history.append((dict(point), value))
        return value

    initial: list[dict[str, float]] = []
    if len(names) <= 3:
        initial.extend(
            dict(zip(names, c, strict=True))
            for c in itertools.product(*[sorted({bounds[n][0], bounds[n][1]}) for n in names])
        )
    while len(initial) < max(budget // 2, 1):
        initial.append(
            {n: clip(n, bounds[n][0] + (bounds[n][1] - bounds[n][0]) * rng.random()) for n in names}
        )
    best_point, best = {}, math.inf
    for point in initial[: max(budget // 2, 1)]:
        value = run(point)
        if value < best:
            best_point, best = point, value
    remaining = budget - len(history)
    for i in range(remaining):
        scale = 0.2 * (1.0 - i / max(remaining, 1))
        candidate = {
            n: clip(n, best_point[n] + rng.gauss(0.0, scale * (bounds[n][1] - bounds[n][0])))
            for n in names
        }
        value = run(candidate)
        if value < best:
            best_point, best = candidate, value
    return {
        "params": best_point,
        "value": best,
        "history": history,
        "evaluations": len(history),
    }


# ---------------------------------------------------------------------- regime attribution


def regime_conditioned_metrics(
    env: Env,
    policy: Policy,
    data: MarketData,
    symbol: str,
    *,
    seed: int,
    spec: Any = None,
    periods_per_year: int = 252,
) -> Table:
    """Split one episode's per-step returns by the regime known at each decision bar.

    Labels come from :func:`vietquant.regimes.classify_regimes` on ``data`` (causal unless the
    ``spec`` uses full-sample percentiles, in which case the result is only descriptive).  The
    return of step ``i`` (decision bar ``i`` to ``i + 1``) is assigned the label of bar ``i``.
    Columns: ``regime`` (``unclassified`` during the label warm-up), ``steps``, ``share``,
    ``mean_return``, ``volatility`` (per step, ``None`` for a single step), ``sharpe``
    (annualised; ``None`` if undefined), ``hit_rate`` and ``total_return`` (compounded).  The
    environment must report ``info['ts']`` and ``info['equity']``.
    """
    from vietquant.analytics import sharpe_ratio
    from vietquant.regimes import classify_regimes

    result = episode_metrics(env, policy, seed=seed, periods_per_year=periods_per_year)
    if result["ts"] is None:
        raise ValueError("the environment must report info['ts']")
    classified = classify_regimes(data, symbol, spec)
    # aware datetimes compare by instant, so an info stamp in any UTC offset finds its bar
    labels = dict(zip(classified.table["ts"], classified.labels, strict=True))
    equity, stamps = result["equity"], result["ts"]
    returns = [b / a - 1.0 if a > 0 else 0.0 for a, b in zip(equity, equity[1:], strict=False)]
    groups: dict[str, list[float]] = {}
    for stamp, r in zip(stamps, returns, strict=False):
        key = labels.get(datetime.fromisoformat(stamp)) or "unclassified"
        groups.setdefault(key, []).append(r)
    cols: dict[str, list[object]] = {
        k: []
        for k in (
            "regime",
            "steps",
            "share",
            "mean_return",
            "volatility",
            "sharpe",
            "hit_rate",
            "total_return",
        )
    }
    for key in sorted(groups):
        rs = groups[key]
        row = {
            "regime": key,
            "steps": len(rs),
            "share": len(rs) / len(returns),
            "mean_return": statistics.fmean(rs),
            "volatility": statistics.stdev(rs) if len(rs) > 1 else None,
            "sharpe": sharpe_ratio(rs, periods_per_year) if len(rs) > 1 else None,
            "hit_rate": sum(r > 0 for r in rs) / len(rs),
            "total_return": math.prod(1.0 + r for r in rs) - 1.0,
        }
        for k, v in row.items():
            cols[k].append(v)
    return Table(cols, name="regime_conditioned_metrics")
