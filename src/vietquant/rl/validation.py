"""Honest validation of RL trading policies: walk-forward folds and overfitting statistics.

**Walk-forward** (:func:`walk_forward`).  A bar environment is trained on a window of history and
tested on the bars right after it (optionally separated by an ``embargo``), then the window
moves forward by ``step`` bars; the test periods are disjoint, so the per-fold test equity
curves can be stitched into one out-of-sample curve.  The window is *anchored* (train always
starts at the first bar and grows) or *rolling* (fixed length).  With ``retrain=True`` a fresh
agent is trained on every fold; with ``retrain=False`` the agent trained on the first fold is
frozen and tested on every fold, which measures how fast a fixed policy decays.  Baselines
(by default buy-and-hold / flat for ``Trading-v0`` and equal weight for ``Portfolio-v0``) are
played on the same test bars; the agent is compared with the first baseline by a paired
bootstrap over the per-fold returns.

Timing.  Fold ``k`` uses ``train_bars`` bars ``[a, e)`` and ``test_bars`` bars
``[e + embargo, e + embargo + test_bars)``.  Decisions at the last train bar fill one bar later
(still inside the train window's own last bar), so test decisions never trade on a bar the
training episode used.  Features are causal, so the test environment sees the train bars only
as history (its expanding normalisation statistics) - nothing from the future.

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

import itertools
import math
import random
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from vietquant.analytics import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    max_drawdown,
    sharpe_ratio,
)
from vietquant.core.domain import from_ns
from vietquant.data.bars import MarketData
from vietquant.rl.agents import Agent
from vietquant.rl.core import Env
from vietquant.stats import bootstrap_ci, bootstrap_pvalue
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
    ``equity`` (path including the initial value) and ``ts`` (``info["ts"]`` per equity point,
    or ``None``).
    """
    _int("periods_per_year", periods_per_year, 1)
    observation, info = env.reset(seed=seed)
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
        "equity": equity,
        "ts": stamps if all(s is not None for s in stamps) else None,
    }


# ---------------------------------------------------------------------- walk-forward


def bar_env_factory(env_id: str = "vietquant/Trading-v0", **config: Any) -> EnvFactory:
    """An ``env_factory`` for :func:`walk_forward` from a registered environment id.

    ``config`` is any constructor keyword of the environment (``symbol``, ``features``,
    ``actions``, ``commission_bps``, ``reward``...) except ``data``, ``start`` and ``end``.
    Bar environments (``Trading-v0``, ``Portfolio-v0``) are built as ``cls(data, **config,
    start=..., end=...)``; environments with a ``split`` method (``PairsTrading-v0``,
    ``VNTrading-v0``) as ``cls(data, **config).split(start=..., end=...)``.
    """
    if {"data", "start", "end"} & set(config):
        raise ValueError("config must not contain data, start or end; walk_forward sets them")

    def factory(data: MarketData, start: str, end: str) -> Env:
        from vietquant.rl.registry import env_class
        from vietquant.rl.trading import BarEnv

        cls: Any = env_class(env_id)
        if issubclass(cls, BarEnv):
            return cls(data, **config, start=start, end=end)  # type: ignore[no-any-return]
        if not hasattr(cls, "split"):
            raise ValueError(f"{env_id} cannot be restricted to a time window")
        return cls(data, **config).split(start=start, end=end)  # type: ignore[no-any-return]

    return factory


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
    build = getattr(module, "baseline_policies", None)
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
    :func:`bar_env_factory` builds one from an environment id and config.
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
    timeline = data.timeline
    plans = plan_folds(
        len(timeline),
        train_bars=train_bars,
        test_bars=test_bars,
        step=step,
        embargo=embargo,
        anchored=anchored,
    )
    make_baselines = default_baselines if baselines is None else baselines

    folds: list[dict[str, Any]] = []
    paths: dict[str, list[list[float]]] = {}
    stamps: list[str] = []
    agent: Agent | None = None
    for plan in plans:
        sliced = data.between(timeline[plan.train_start], timeline[plan.test_end - 1])
        train_span = (_stamp(timeline[plan.train_start]), _stamp(timeline[plan.train_end - 1]))
        test_span = (_stamp(timeline[plan.test_start]), _stamp(timeline[plan.test_end - 1]))
        if agent is None or retrain:
            train_env = env_factory(sliced, *train_span)
            agent = agent_factory(train_env)
            agent.learn(train_env, episodes, seed=seed + plan.fold)
        test_env = env_factory(sliced, *test_span)
        policies: dict[str, Policy] = {agent_name: agent.policy()}
        for name, policy in make_baselines(test_env).items():
            if name == agent_name:
                raise ValueError(f"baseline name {name!r} clashes with agent_name")
            policies[name] = policy
        for name, policy in policies.items():
            result = episode_metrics(test_env, policy, seed=seed, periods_per_year=periods_per_year)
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
            fold_paths = paths.setdefault(name, [])
            fold_paths.append([e / base for e in equity])
            if name == agent_name:
                stamps.extend(result["ts"] if result["ts"] else [])

    stitched: dict[str, list[float]] = {}
    for name, parts in paths.items():
        level = 1.0
        curve = [1.0]
        for part in parts:
            curve.extend(level * v for v in part[1:])
            level = curve[-1]
        stitched[name] = curve
    stitched_ts = _stitch_stamps(stamps, plans, folds, agent_name)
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


def _stitch_stamps(
    stamps: Sequence[str], plans: Sequence[FoldPlan], folds: Sequence[Mapping[str, Any]], agent: str
) -> list[str]:
    """Timestamps matching the stitched curve (initial point labelled with the first test bar)."""
    if not stamps:
        return []
    steps = [row["steps"] for row in folds if row["policy"] == agent]
    out = [stamps[0]]
    cursor = 0
    for n in steps:
        out.extend(stamps[cursor + 1 : cursor + n + 1])
        cursor += n + 1
    return out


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


# ---------------------------------------------------------------------- CSCV / PBO


@dataclass(slots=True)
class CSCVResult:
    """Output of :func:`cscv`.

    ``logits`` are the ``lambda`` of each combination; ``is_best`` and ``oos_of_best`` the
    in-sample performance of the selected configuration and its out-of-sample performance;
    ``selected`` how often each configuration (index) was chosen; ``degradation`` the
    regression ``oos = intercept + slope * is`` with ``r_squared`` and ``prob_oos_loss``.
    """

    pbo: float
    logits: list[float]
    is_best: list[float]
    oos_of_best: list[float]
    selected: list[int]
    n_configs: int
    n_splits: int
    n_combinations: int
    degradation: dict[str, float | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pbo": self.pbo,
            "n_configs": self.n_configs,
            "n_splits": self.n_splits,
            "n_combinations": self.n_combinations,
            "degradation": self.degradation,
            "mean_logit": statistics.fmean(self.logits),
            "selected": self.selected,
        }


def _block_stats(column: Sequence[float]) -> tuple[float, float, int]:
    return math.fsum(column), math.fsum(x * x for x in column), len(column)


def _metric_from_sums(kind: str, total: float, total_sq: float, n: int) -> float:
    mean = total / n
    if kind == "mean":
        return mean
    var = (total_sq - n * mean * mean) / (n - 1)
    return mean / math.sqrt(var) if var > 1e-24 else 0.0


def _regress(x: Sequence[float], y: Sequence[float]) -> dict[str, float | None]:
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sxx = math.fsum((a - mx) ** 2 for a in x)
    syy = math.fsum((b - my) ** 2 for b in y)
    prob_loss = sum(v < 0 for v in y) / len(y)
    if sxx <= 1e-24:
        return {"slope": None, "intercept": None, "r_squared": None, "prob_oos_loss": prob_loss}
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    slope = sxy / sxx
    r2 = sxy * sxy / (sxx * syy) if syy > 1e-24 else None
    return {
        "slope": slope,
        "intercept": my - slope * mx,
        "r_squared": r2,
        "prob_oos_loss": prob_loss,
    }


def cscv(
    returns: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    *,
    n_splits: int = 16,
    metric: str | Callable[[Sequence[float]], float] = "sharpe",
    max_combinations: int | None = 20_000,
    seed: int = 0,
) -> CSCVResult:
    """Combinatorially Symmetric Cross-Validation and PBO (Bailey et al. 2017, section 2).

    ``returns`` holds one return series per configuration, all of equal length ``T``.  Time is
    cut into ``n_splits`` (even) consecutive blocks of ``T // n_splits`` rows (a remainder is
    dropped from the start).  Every way of choosing half the blocks as in-sample is a
    combination; if there are more than ``max_combinations`` a seeded random subset is used
    (``None`` forces all).  ``metric`` is ``"sharpe"`` (non-annualised mean / sample std),
    ``"mean"`` or a callable on a list of returns.  Needs at least 2 configurations.
    """
    series = list(returns.values()) if isinstance(returns, Mapping) else list(returns)
    n_configs = len(series)
    if n_configs < 2:
        raise ValueError("need at least 2 configurations")
    _int("n_splits", n_splits, 2)
    if n_splits % 2:
        raise ValueError("n_splits must be even")
    length = len(series[0])
    if any(len(s) != length for s in series):
        raise ValueError("all return series must have the same length")
    if any(not math.isfinite(x) for s in series for x in s):
        raise ValueError("returns must be finite")
    block = length // n_splits
    if block < 2:
        raise ValueError(f"{length} observations are too few for n_splits={n_splits}")
    if not callable(metric) and metric not in ("sharpe", "mean"):
        raise ValueError("metric must be 'sharpe', 'mean' or a callable")
    offset = length - block * n_splits
    slices = [slice(offset + j * block, offset + (j + 1) * block) for j in range(n_splits)]
    sums = [[_block_stats(s[sl]) for sl in slices] for s in series]

    def performance(blocks: Sequence[int]) -> list[float]:
        if callable(metric):
            return [float(metric([x for j in blocks for x in s[slices[j]]])) for s in series]
        out = []
        for n in range(n_configs):
            total = math.fsum(sums[n][j][0] for j in blocks)
            total_sq = math.fsum(sums[n][j][1] for j in blocks)
            out.append(_metric_from_sums(metric, total, total_sq, block * len(blocks)))
        return out

    half = n_splits // 2
    count = math.comb(n_splits, half)
    if max_combinations is not None and count > _int("max_combinations", max_combinations, 1):
        rng = random.Random(seed)
        chosen = {tuple(sorted(rng.sample(range(n_splits), half))) for _ in range(max_combinations)}
        combos: list[tuple[int, ...]] = sorted(chosen)
    else:
        combos = list(itertools.combinations(range(n_splits), half))

    logits: list[float] = []
    is_best: list[float] = []
    oos_best: list[float] = []
    selected = [0] * n_configs
    for combo in combos:
        inside = set(combo)
        outside = [j for j in range(n_splits) if j not in inside]
        perf_is = performance(combo)
        perf_oos = performance(outside)
        star = max(range(n_configs), key=lambda n: (perf_is[n], -n))
        target = perf_oos[star]
        below = sum(v < target for v in perf_oos)
        ties = sum(v == target for v in perf_oos) - 1
        rank = 1.0 + below + 0.5 * ties
        omega = rank / (n_configs + 1)
        logits.append(math.log(omega / (1.0 - omega)))
        is_best.append(perf_is[star])
        oos_best.append(target)
        selected[star] += 1
    return CSCVResult(
        pbo=sum(x <= 0.0 for x in logits) / len(logits),
        logits=logits,
        is_best=is_best,
        oos_of_best=oos_best,
        selected=selected,
        n_configs=n_configs,
        n_splits=n_splits,
        n_combinations=len(combos),
        degradation=_regress(is_best, oos_best),
    )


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
    n = len(values)
    mean = statistics.fmean(values)
    std = statistics.stdev(values)
    if std <= 1e-12:
        return 0.0, 0.0, 3.0
    m2 = math.fsum((x - mean) ** 2 for x in values) / n
    m3 = math.fsum((x - mean) ** 3 for x in values) / n
    m4 = math.fsum((x - mean) ** 4 for x in values) / n
    return mean / std, m3 / m2**1.5, m4 / (m2 * m2)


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

    from vietquant.lab import _object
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
