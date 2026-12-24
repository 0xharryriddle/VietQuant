"""Honest validation of RL trading policies: walk-forward folds and overfitting statistics.

**Walk-forward** (:func:`walk_forward`).  A bar environment is trained on a window of history and
tested on the bars right after it (optionally separated by an ``embargo``), then the window
moves forward by ``step >= test_bars`` bars; the test periods are disjoint, so the per-fold
test equity curves are stitched into one out-of-sample curve that holds every test bar once,
in order (and nothing else).  The window is *anchored* (train always
starts at the first bar and grows) or *rolling* (fixed length).  With ``retrain=True`` a fresh
agent is trained on every fold; with ``retrain=False`` the agent trained on the first fold is
frozen and tested on every fold, which measures how fast a fixed policy decays.  Baselines
(by default buy-and-hold / flat for ``Trading-v0`` and equal weight for ``Portfolio-v0``) are
played on the same test bars; the agent is compared with the first baseline by a paired
bootstrap over the per-fold returns.

Timing.  Bars are those of the environment's own calendar (``bar_times`` of an environment
built over the whole data: its symbol's bars for ``Trading-v0``, the bars all its symbols share
for pairs, stat-arb and VN trading; the union of every symbol's timestamps for an environment
without ``bar_times``), so a day missing from one symbol is not a gap in a window.  Fold ``k``
uses ``train_bars`` bars ``[a, e)`` and ``test_bars`` bars ``[s, s + test_bars)`` with
``s = e + embargo``.  The training episodes decide up to bar
``e - 2`` and fill at bar ``e - 1``, so no training reward covers a return after the close of
``e - 1``; they keep the environment's ``episode_length`` and ``random_start``.  The test is
one episode over the whole test window, whatever the training episodes use: it decides from
the close of bar ``s - 1`` (the last train bar when ``embargo = 0``), so its rewards are
exactly the ``test_bars`` returns into the closes of ``[s, s + test_bars)`` and consecutive
folds join without a gap when ``step = test_bars``.  An episode ruined before the end of the
window (``info["ruined"]``) stays flat for the rest of it, and its fold row says
``ruined``; any other test episode that does not cover the window is an error.  Features are
causal, so the test environment sees the earlier bars only as history (its expanding
normalisation statistics) - nothing from the future.

**Overfitting statistics** (:func:`cscv`, :func:`overfitting_report`).  Combinatorially
Symmetric Cross-Validation and the Probability of Backtest Overfitting of Bailey, Borwein,
López de Prado & Zhu, "The probability of backtest overfitting", *Journal of Computational
Finance* 20(4), 2017.  Given the return series of N configurations over the same T periods,
split time into S blocks; for each of the C(S, S/2) choices of S/2 in-sample blocks pick the
configuration ``n*`` with the best in-sample performance, rank it among the N configurations
out of sample (``omega = rank / (N + 1)``, rank 1 = worst) and take ``lambda = ln(omega /
(1 - omega))``.  PBO is the share of combinations with ``lambda <= 0``: how often the
in-sample winner ends in the lower half out of sample.  For N strategies without any edge the
rank is uniform, so PBO is about 0.5 (and the in-sample/out-of-sample regression slope is
negative, selection only picks luck); with a genuine edge PBO is near 0.  The report adds the
Deflated Sharpe Ratio of the selected configuration (Bailey & López de Prado 2014,
:func:`vietquant.analytics.deflated_sharpe_ratio`), which discounts the best Sharpe for the
number of configurations tried, and the in-sample vs out-of-sample performance-degradation
regression of the paper.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from vietquant.analytics import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    kurtosis,
    max_drawdown,
    sharpe_ratio,
    skewness,
)
from vietquant.core.domain import from_ns
from vietquant.data.bars import MarketData
from vietquant.rl.agents import Agent
from vietquant.rl.core import Env
from vietquant.rl.evaluate import reset_policy_state
from vietquant.stats import bootstrap_ci, bootstrap_pvalue
from vietquant.stats.overfitting import CSCVResult, cscv
from vietquant.tables import Table

__all__ = [
    "CSCVResult",
    "FoldPlan",
    "OverfittingReport",
    "WalkForwardResult",
    "bar_env_factory",
    "cscv",
    "default_baselines",
    "episode_metrics",
    "overfitting_report",
    "plan_folds",
    "policy_returns",
    "run_walk_forward",
    "walk_forward",
]

Policy = Callable[..., Any]
EnvFactory = Callable[[MarketData, str, str], Env]


def _int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return value


# ---------------------------------------------------------------------- episode metrics


def episode_metrics(
    env: Env, policy: Policy, *, seed: int, periods_per_year: int = 252
) -> dict[str, Any]:
    """Play one episode (``reset(seed=seed)``) and summarise it from ``info``.

    ``info["equity"]`` is required (every bar environment reports it); ``turnover`` and
    ``cost`` are summed when present.  Keys: ``episode_return`` (sum of rewards),
    ``total_return`` (final equity / initial equity - 1), ``sharpe`` (annualised, from the
    per-step equity returns; ``None`` when undefined), ``max_drawdown`` (positive fraction),
    ``turnover``, ``cost`` (equity units), ``cost_pct`` (cost / initial equity), ``steps``,
    ``ruined`` (the last ``info["ruined"]``, ``False`` when absent), ``equity`` (path including
    the initial value) and ``ts`` (``info["ts"]`` per equity point, or ``None``).
    """
    _int("periods_per_year", periods_per_year, 1)
    observation, info = env.reset(seed=seed)
    reset_policy_state(policy)
    if not isinstance(info.get("equity"), int | float):
        raise ValueError("the environment must report numeric info['equity']")
    equity = [float(info["equity"])]
    stamps: list[Any] = [info.get("ts")]
    total = turnover = cost = 0.0
    steps = 0
    while True:
        action = policy(observation, {**info, "action_mask": env.action_mask()})
        observation, reward, terminated, truncated, info = env.step(action)
        total += reward
        steps += 1
        equity.append(float(info["equity"]))
        stamps.append(info.get("ts"))
        if "turnover" in info:
            turnover += float(info["turnover"] or 0.0)
        elif "traded_value" in info and equity[-2] > 0.0:  # VN: traded value per step
            turnover += float(info["traded_value"] or 0.0) / equity[-2]
        if "cost" in info:
            cost += float(info["cost"] or 0.0)
        else:  # VN: commission and sell tax per step
            cost += float(info.get("commission") or 0.0) + float(info.get("tax") or 0.0)
        if terminated or truncated:
            break
    returns = [b / a - 1.0 if a > 0.0 else 0.0 for a, b in zip(equity, equity[1:], strict=False)]
    sharpe = sharpe_ratio(returns, periods_per_year) if len(returns) > 1 else None
    return {
        "episode_return": total,
        "total_return": equity[-1] / equity[0] - 1.0,
        "sharpe": sharpe,
        "max_drawdown": -max_drawdown(equity)[0] if equity[0] > 0 else None,
        "turnover": turnover,
        "cost": cost,
        "cost_pct": cost / equity[0],
        "steps": steps,
        "ruined": bool(info.get("ruined", False)),
        "equity": equity,
        "ts": stamps if all(s is not None for s in stamps) else None,
    }


# ---------------------------------------------------------------------- walk-forward


_EPISODE_KEYS = frozenset({"episode_length", "random_start"})


class _BarEnvFactory:
    """``factory(data, start, end)`` builds a training env; ``factory.test_env(...)`` a test env."""

    __slots__ = ("config", "env_id")

    def __init__(self, env_id: str, config: dict[str, Any]) -> None:
        self.env_id = env_id
        self.config = config

    def __call__(self, data: MarketData, start: str, end: str) -> Env:
        return self._build(data, start, end, self.config)

    def test_env(self, data: MarketData, start: str, end: str) -> Env:
        """One episode over the whole window: the config without its episode settings."""
        config = {k: v for k, v in self.config.items() if k not in _EPISODE_KEYS}
        return self._build(data, start, end, config)

    def _build(self, data: MarketData, start: str, end: str, config: dict[str, Any]) -> Env:
        from vietquant.rl.registry import env_class
        from vietquant.rl.trading import BarEnv

        cls: Any = env_class(self.env_id)
        if issubclass(cls, BarEnv):
            return cls(data, **config, start=start, end=end)  # type: ignore[no-any-return]
        if not hasattr(cls, "split"):
            raise ValueError(f"{self.env_id} cannot be restricted to a time window")
        return cls(data, **config).split(start=start, end=end)  # type: ignore[no-any-return]


def bar_env_factory(env_id: str = "vietquant/Trading-v0", **config: Any) -> EnvFactory:
    """An ``env_factory`` for :func:`walk_forward` from a registered environment id.

    ``config`` is any constructor keyword of the environment (``symbol``, ``features``,
    ``actions``, ``commission_bps``, ``reward``...) except ``data``, ``start`` and ``end``.
    Bar environments (``Trading-v0``, ``Portfolio-v0``) are built as ``cls(data, **config,
    start=..., end=...)``; environments with a ``split`` method (``PairsTrading-v0``,
    ``VNTrading-v0``) as ``cls(data, **config).split(start=..., end=...)``.  Calling the
    factory builds a training env with ``config`` as given; its ``test_env(data, start, end)``
    method builds one without ``episode_length`` and ``random_start``, so the test episode is
    the whole window.
    """
    if {"data", "start", "end"} & set(config):
        raise ValueError("config must not contain data, start or end; walk_forward sets them")
    return _BarEnvFactory(env_id, config)


def default_baselines(env: Env) -> dict[str, Policy]:
    """Reference policies for ``env``: buy-and-hold and flat (Trading), equal weight (Portfolio),
    else the env module's ``baseline_policies(env)`` (VN, pairs, ...), else none."""
    import importlib

    from vietquant.rl import policies
    from vietquant.rl.portfolio import PortfolioEnv
    from vietquant.rl.trading import TradingEnv

    base = env.unwrapped
    if isinstance(base, TradingEnv):
        return {"buy_and_hold": policies.buy_and_hold(base), "flat": policies.flat(base)}
    if isinstance(base, PortfolioEnv):
        return {"equal_weight": policies.equal_weight(base)}
    module = importlib.import_module(type(base).__module__)
    build: Callable[[Env], Mapping[str, Policy]] | None = getattr(module, "baseline_policies", None)
    return dict(build(base)) if callable(build) else {}


@dataclass(frozen=True, slots=True)
class FoldPlan:
    """Bar index ranges (into ``data.timeline``) of one fold; ends are exclusive."""

    fold: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def plan_folds(
    n_bars: int,
    *,
    train_bars: int,
    test_bars: int,
    step: int | None = None,
    embargo: int = 0,
    anchored: bool = False,
) -> list[FoldPlan]:
    """Fold index ranges for ``n_bars`` bars; see the module docstring for the layout."""
    _int("n_bars", n_bars, 1)
    _int("train_bars", train_bars, 1)
    _int("test_bars", test_bars, 1)
    _int("embargo", embargo, 0)
    step = test_bars if step is None else _int("step", step, 1)
    plans: list[FoldPlan] = []
    k = 0
    while True:
        lo = 0 if anchored else k * step
        train_end = k * step + train_bars
        test_start = train_end + embargo
        test_end = test_start + test_bars
        if test_end > n_bars:
            break
        plans.append(FoldPlan(k, lo, train_end, test_start, test_end))
        k += 1
    if not plans:
        raise ValueError(
            f"{n_bars} bars are too few for train_bars={train_bars}, embargo={embargo}, "
            f"test_bars={test_bars}"
        )
    return plans


def _stamp(ts_ns: int) -> str:
    return from_ns(ts_ns).isoformat()


@dataclass(slots=True)
class WalkForwardResult:
    """Output of :func:`walk_forward`.

    ``folds`` has one dict per (fold, policy): the fold bounds (ISO strings) and the metrics of
    :func:`episode_metrics` (without the paths).  ``stitched`` maps each policy to the
    out-of-sample equity compounded over the folds (starting at 1.0; ``stitched_ts`` has the
    matching timestamps).  ``comparison`` is the paired comparison table.
    """

    folds: list[dict[str, Any]]
    stitched: dict[str, list[float]]
    stitched_ts: list[str]
    comparison: Table
    config: dict[str, Any] = field(default_factory=dict)

    def table(self) -> Table:
        """Per-fold metrics as a table (one row per fold and policy)."""
        keys = list(self.folds[0])
        return Table({k: [row[k] for row in self.folds] for k in keys}, name="walk_forward")

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "folds": self.folds,
            "stitched": self.stitched,
            "stitched_ts": self.stitched_ts,
            "comparison": self.comparison.to_dict(),
        }


_METRIC_KEYS = (
    "episode_return",
    "total_return",
    "sharpe",
    "max_drawdown",
    "turnover",
    "cost",
    "cost_pct",
    "steps",
    "ruined",
)


def walk_forward(
    env_factory: EnvFactory,
    agent_factory: Callable[[Env], Agent],
    data: MarketData,
    *,
    train_bars: int,
    test_bars: int,
    step: int | None = None,
    embargo: int = 0,
    anchored: bool = False,
    retrain: bool = True,
    episodes: int = 20,
    seed: int = 0,
    baselines: Callable[[Env], Mapping[str, Policy]] | None = None,
    baseline: str | None = None,
    periods_per_year: int = 252,
    n_boot: int = 2000,
    agent_name: str = "agent",
) -> WalkForwardResult:
    """Train and test an agent over successive time folds.

    ``env_factory(data_slice, start, end)`` builds an environment whose decision bars lie in
    ``[start, end]`` (ISO strings); ``data_slice`` holds the fold's bars (train start through
    test end), so a train env and a test env built from the same slice share causal features.
    The test env comes from ``env_factory.test_env(data_slice, start, end)`` when the factory
    has that method, else from ``env_factory`` itself; its episode must take one decision per
    test bar (``ValueError`` naming the fold otherwise, unless ``info["ruined"]`` ends it).
    :func:`bar_env_factory` builds such a factory from an environment id and config.
    ``agent_factory(train_env)`` returns an untrained agent.  The agent learns ``episodes``
    episodes (seed ``seed + fold``) on each train env and is tested greedily on the fold's test
    env with ``reset(seed=seed)``.  ``baselines(test_env)`` returns ``{name: policy}``
    (default :func:`default_baselines`); the agent is compared with ``baseline`` (default the
    first baseline) by a bootstrap on the paired per-fold total returns.  See the module
    docstring for ``anchored``, ``embargo`` and ``retrain``.
    """
    _int("episodes", episodes, 1)
    _int("seed", seed, 0)
    if not agent_name:
        raise ValueError("agent_name must not be empty")
    if step is not None and step < test_bars:
        raise ValueError("step must be >= test_bars: overlapping test windows count bars twice")
    make_baselines = default_baselines if baselines is None else baselines
    make_test_env = getattr(env_factory, "test_env", env_factory)
    # folds count the environment's own bars (``bar_times``), not the union of every symbol's
    # timestamps: a bar missing from a symbol the environment trades is no bar of its calendar
    union = data.timeline
    whole = make_test_env(data, _stamp(union[0]), _stamp(union[-1]))
    timeline = getattr(whole.unwrapped, "bar_times", None) or union
    plans = plan_folds(
        len(timeline),
        train_bars=train_bars,
        test_bars=test_bars,
        step=step,
        embargo=embargo,
        anchored=anchored,
    )

    folds: list[dict[str, Any]] = []
    paths: dict[str, list[list[float]]] = {}
    agent: Agent | None = None
    for plan in plans:
        sliced = data.between(timeline[plan.train_start], timeline[plan.test_end - 1])
        train_span = (_stamp(timeline[plan.train_start]), _stamp(timeline[plan.train_end - 1]))
        test_span = (_stamp(timeline[plan.test_start]), _stamp(timeline[plan.test_end - 1]))
        if agent is None or retrain:
            train_env = env_factory(sliced, *train_span)
            agent = agent_factory(train_env)
            agent.learn(train_env, episodes, seed=seed + plan.fold)
        # the first test decision is at the close before the test window (see the docstring)
        test_env = make_test_env(sliced, _stamp(timeline[plan.test_start - 1]), test_span[1])
        policies: dict[str, Policy] = {agent_name: agent.policy()}
        for name, policy in make_baselines(test_env).items():
            if name == agent_name:
                raise ValueError(f"baseline name {name!r} clashes with agent_name")
            policies[name] = policy
        for name, policy in policies.items():
            result = episode_metrics(test_env, policy, seed=seed, periods_per_year=periods_per_year)
            steps = result["steps"]
            if steps > test_bars or (steps < test_bars and not result["ruined"]):
                raise ValueError(
                    f"fold {plan.fold}: the test episode of {name!r} took {steps} steps but the "
                    f"test window has {test_bars} bars of the environment; walk_forward needs "
                    "one test episode over the whole window"
                )
            row: dict[str, Any] = {
                "fold": plan.fold,
                "policy": name,
                "train_start": train_span[0],
                "train_end": train_span[1],
                "test_start": test_span[0],
                "test_end": test_span[1],
            }
            row.update({k: result[k] for k in _METRIC_KEYS})
            folds.append(row)
            equity = result["equity"]
            base = equity[0]
            path = [e / base for e in equity]
            path += [path[-1]] * (test_bars - steps)  # flat after ruin
            paths.setdefault(name, []).append(path)

    stitched: dict[str, list[float]] = {}
    for name, parts in paths.items():
        level = 1.0
        curve = [1.0]
        for part in parts:
            curve.extend(level * v for v in part[1:])
            level = curve[-1]
        stitched[name] = curve
    stitched_ts = [_stamp(timeline[plans[0].test_start - 1])]
    stitched_ts += [_stamp(timeline[i]) for p in plans for i in range(p.test_start, p.test_end)]
    comparison = _compare(folds, stitched, agent_name, baseline, n_boot, seed, periods_per_year)
    config = {
        "train_bars": train_bars,
        "test_bars": test_bars,
        "step": test_bars if step is None else step,
        "embargo": embargo,
        "anchored": anchored,
        "retrain": retrain,
        "episodes": episodes,
        "seed": seed,
        "n_folds": len(plans),
    }
    return WalkForwardResult(folds, stitched, stitched_ts, comparison, config)


def _compare(
    folds: Sequence[Mapping[str, Any]],
    stitched: Mapping[str, Sequence[float]],
    agent: str,
    baseline: str | None,
    n_boot: int,
    seed: int,
    periods_per_year: int,
) -> Table:
    names = list(stitched)
    if baseline is None:
        baseline = names[1] if len(names) > 1 else agent
    if baseline not in names:
        raise ValueError(f"baseline {baseline!r} is not one of {names}")
    by_policy = {n: [r for r in folds if r["policy"] == n] for n in names}
    base_ret = [r["total_return"] for r in by_policy[baseline]]
    cols: dict[str, list[object]] = {
        k: []
        for k in (
            "policy",
            "folds",
            "mean_fold_return",
            "std_fold_return",
            "mean_fold_sharpe",
            "mean_max_drawdown",
            "total_turnover",
            "total_cost_pct",
            "stitched_return",
            "stitched_sharpe",
            "stitched_max_drawdown",
            "diff_mean",
            "diff_ci_low",
            "diff_ci_high",
            "diff_pvalue",
            "win_rate",
        )
    }
    for name in names:
        rows = by_policy[name]
        rets = [r["total_return"] for r in rows]
        sharpes = [r["sharpe"] for r in rows if r["sharpe"] is not None]
        curve = stitched[name]
        step_returns = [
            b / a - 1.0 if a > 0 else 0.0 for a, b in zip(curve, curve[1:], strict=False)
        ]
        row: dict[str, object] = {
            "policy": name,
            "folds": len(rows),
            "mean_fold_return": statistics.fmean(rets),
            "std_fold_return": statistics.stdev(rets) if len(rets) > 1 else None,
            "mean_fold_sharpe": statistics.fmean(sharpes) if sharpes else None,
            "mean_max_drawdown": statistics.fmean(r["max_drawdown"] for r in rows),
            "total_turnover": math.fsum(r["turnover"] for r in rows),
            "total_cost_pct": math.fsum(r["cost_pct"] for r in rows),
            "stitched_return": curve[-1] - 1.0,
            "stitched_sharpe": sharpe_ratio(step_returns, periods_per_year)
            if len(step_returns) > 1
            else None,
            "stitched_max_drawdown": -max_drawdown(curve)[0],
            "diff_mean": None,
            "diff_ci_low": None,
            "diff_ci_high": None,
            "diff_pvalue": None,
            "win_rate": None,
        }
        if name != baseline and len(rets) >= 2:
            diffs = [a - b for a, b in zip(rets, base_ret, strict=True)]
            row["diff_mean"] = statistics.fmean(diffs)
            row["diff_ci_low"], row["diff_ci_high"] = bootstrap_ci(
                diffs, "mean", n_boot=n_boot, seed=seed
            )
            row["diff_pvalue"] = bootstrap_pvalue(diffs, null=0.0, n_boot=n_boot, seed=seed)
            row["win_rate"] = sum(d > 0 for d in diffs) / len(diffs)
        for key, value in row.items():
            cols[key].append(value)
    return Table(cols, name="walk_forward_comparison")


# ---------------------------------------------------------------------- policy return matrix


def policy_returns(
    env: Env, policies: Mapping[str, Policy], *, seed: int
) -> dict[str, list[float]]:
    """Per-step equity returns of each policy over one episode of ``env`` (same seed).

    The result feeds :func:`cscv` / :func:`overfitting_report`.  The episodes must have equal
    length (they do for a deterministic bar environment without ruin).
    """
    out = {}
    for name, policy in policies.items():
        equity = episode_metrics(env, policy, seed=seed)["equity"]
        out[name] = [
            b / a - 1.0 if a > 0 else 0.0 for a, b in zip(equity, equity[1:], strict=False)
        ]
    lengths = {len(v) for v in out.values()}
    if len(lengths) > 1:
        raise ValueError(f"episodes have different lengths {sorted(lengths)}; cannot align")
    return out


# ---------------------------------------------------------------------- report


@dataclass(slots=True)
class OverfittingReport:
    """PBO, degradation and the Deflated Sharpe Ratio of the best full-sample configuration."""

    cscv: CSCVResult
    selected: str
    annualized_sharpe: float | None
    sharpe: float
    expected_max_sharpe: float
    deflated_sharpe: float | None
    n_trials: int
    names: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected": self.selected,
            "annualized_sharpe": self.annualized_sharpe,
            "sharpe": self.sharpe,
            "expected_max_sharpe": self.expected_max_sharpe,
            "deflated_sharpe": self.deflated_sharpe,
            "n_trials": self.n_trials,
            "pbo": self.cscv.pbo,
            "cscv": self.cscv.to_dict(),
        }


def _moments(values: Sequence[float]) -> tuple[float, float, float]:
    """Sharpe (non-annualised), skewness and non-excess kurtosis of ``values``."""
    sharpe = sharpe_ratio(values, 1)
    if sharpe is None:
        return 0.0, 0.0, 3.0
    skew, kurt = skewness(values), kurtosis(values)
    return sharpe, 0.0 if skew is None else skew, 3.0 if kurt is None else kurt


def overfitting_report(
    returns: Mapping[str, Sequence[float]],
    *,
    n_splits: int = 16,
    max_combinations: int | None = 20_000,
    periods_per_year: int = 252,
    seed: int = 0,
) -> OverfittingReport:
    """CSCV/PBO over ``returns`` plus the deflated Sharpe ratio of the best configuration.

    The selected configuration is the one with the highest full-sample Sharpe.  Its DSR uses
    the number of configurations as ``n_trials`` and the variance of the configurations'
    non-annualised Sharpe ratios as ``sr_variance`` (Bailey & López de Prado 2014); a DSR near
    1 means the Sharpe survives the selection among the trials, near 0 means it is what the
    best of that many unskilled configurations would show.
    """
    names = list(returns)
    result = cscv(returns, n_splits=n_splits, max_combinations=max_combinations, seed=seed)
    stats = {n: _moments(returns[n]) for n in names}
    best = max(names, key=lambda n: stats[n][0])
    sr, skew, kurt = stats[best]
    variance = statistics.variance([stats[n][0] for n in names])
    dsr = deflated_sharpe_ratio(sr, len(returns[best]), skew, kurt, len(names), variance)
    return OverfittingReport(
        cscv=result,
        selected=best,
        annualized_sharpe=sharpe_ratio(returns[best], periods_per_year),
        sharpe=sr,
        expected_max_sharpe=expected_max_sharpe(len(names), variance),
        deflated_sharpe=dsr,
        n_trials=len(names),
        names=names,
    )


# ---------------------------------------------------------------------- config runner

_WALK_FORWARD_KEYS = frozenset(
    {
        "train_bars", "test_bars", "step", "embargo", "anchored", "retrain", "episodes", "seed",
        "n_boot", "periods_per_year",
    }
)  # fmt: skip


def run_walk_forward(config: Mapping[str, Any], base_dir: Any = None) -> WalkForwardResult:
    """:func:`walk_forward` from a JSON-ready config (``vietquant rl walk-forward``).

    Keys: ``env`` (``{"id", "config"}``; the config must not hold ``data``/``start``/``end``),
    ``data`` (a lab data spec, relative paths resolved against ``base_dir``), ``symbols``,
    ``agent`` (``{"name", "params"}``), ``walk_forward`` (``train_bars``, ``test_bars`` and the
    optional keyword arguments of :func:`walk_forward`) and an optional ``title``.  Invalid
    configs raise ``ValueError`` naming the field.
    """
    from pathlib import Path

    from vietquant.core.spec import _object
    from vietquant.rl.agents import make_agent
    from vietquant.rl.experiment import _resolve_paths
    from vietquant.rl.trading import load_market

    spec = _object(
        config, "config",
        required={"env", "data", "symbols", "agent", "walk_forward"}, optional={"title"},
    )  # fmt: skip
    env = _object(spec["env"], "env", required={"id"}, optional={"config"})
    agent = _object(spec["agent"], "agent", required={"name"}, optional={"params"})
    options = _object(
        spec["walk_forward"], "walk_forward", required={"train_bars", "test_bars"},
        optional=set(_WALK_FORWARD_KEYS),
    )  # fmt: skip
    symbols = spec["symbols"]
    if not isinstance(symbols, list) or not symbols or not all(isinstance(s, str) for s in symbols):
        raise ValueError("symbols must be a non-empty list of strings")
    env_config = env.get("config", {})
    params = agent.get("params", {})
    if not isinstance(env_config, dict) or not isinstance(params, dict):
        raise ValueError("env.config and agent.params must be objects")
    base = Path(base_dir) if base_dir is not None else None
    data = load_market(_resolve_paths(spec["data"], base), symbols)
    kwargs = {"seed": options.get("seed", 0), **params}
    return walk_forward(
        bar_env_factory(env["id"], **env_config),
        lambda train_env: make_agent(agent["name"], train_env, **kwargs),
        data,
        agent_name=agent["name"],
        **options,
    )
