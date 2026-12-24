"""One-config reinforcement-learning experiment: train, evaluate out of sample, compare.

:func:`run_rl_experiment` takes a JSON-style config (see ``examples/lab/rl_*.json``) and returns
an :class:`RLExperiment` with a JSON-safe ``summary``, a dict of :class:`~vietquant.tables.Table`
objects, a ``kind = "rl"`` dashboard ``payload`` and the trained ``agent``.
:func:`run_rl_evaluation` skips training and evaluates a saved agent the same way.

Config (unknown keys are rejected with the field name)::

    {"title": str, "seed": int,
     "env": {"id": "vietquant/Trading-v0", "config": {<the environment's from_config keys>}},
     "split": {"train_end": ISO, "test_start": ISO},      # bar environments only
     "wrappers": [{"name": "normalize", "clip": 5, "episodes": 5},
                  {"name": "frame_stack", "k": 3}, {"name": "time_limit", "max_steps": 500},
                  {"name": "scale_reward", "scale": 100}, {"name": "discretize", "bins": 5}],
     "agent": {"name": "q_learning", "params": {...}},     # an AGENTS name, or "sb3:ppo" etc.
     "train": {"episodes": 200, "eval_every": 20, "eval_episodes": 5, "window": 10},
     "evaluate": {"episodes": 20, "baselines": ["buy_and_hold", ...], "n_boot": 1000}}

Evaluation discipline
---------------------
* **Bar environments** (``Trading``, ``Portfolio``) need ``split.train_end``.  The agent trains
  on a copy of the environment restricted to bars up to ``train_end`` and is evaluated on a copy
  restricted to bars from ``test_start`` (default: the first bar after ``train_end``; it must be
  later than ``train_end``).  ``env.config`` must set ``episode_length`` and ``random_start``
  so that episodes differ; the test episodes are random windows of the test period and
  therefore overlap each other, so the confidence intervals are optimistic (the summary says so).
* **Book environments** (``Execution``, ``MarketMaking``) have no ``split``: training, the
  periodic validation and the final test use disjoint episode-seed ranges
  (``seed``, ``seed + 1_000_000``, ``seed + 2_000_000``), and every episode is a fresh simulated
  session.
* The periodic validation during training (``eval_every``/``eval_episodes``) is a greedy
  evaluation on the *training* data (train period or training seeds), never on the test data.
* ``normalize`` fits its mean and standard deviation on ``episodes`` random-action episodes of
  the *training* environment, freezes them, and reuses the frozen statistics for the validation
  and test environments.  Statistics are a function of the config, so ``run_rl_evaluation``
  recomputes the same ones.
* Every policy is evaluated on the same test seeds (paired); ``agent`` and each baseline are
  compared with a paired bootstrap on the per-episode return.  ``agent_beats`` needs a positive
  mean difference and a two-sided bootstrap p-value below 0.05.  With a handful of episodes
  this is weak evidence (the warnings say so below 30 test episodes); the p-values are not
  adjusted for testing against several baselines, and a single training seed says nothing
  about the spread across seeds.
* A wrapped environment may change the reward scale (``scale_reward``); returns are in the
  scale of the wrapped environment for every policy alike.  With ``discretize`` the baselines'
  continuous actions are mapped to the nearest grid point.

Everything is simulated: results say nothing about tradable performance.
"""

from __future__ import annotations

import importlib
import math
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from vietquant.core.payload import SIMULATION_WARNING
from vietquant.core.spec import LabConfigError, _int, _number, _object, _text, _timestamp
from vietquant.distribution import extra_install_command
from vietquant.rl import book_policies, policies
from vietquant.rl.agents import (
    SB3_AGENTS,
    TORCH_AGENTS,
    Agent,
    agent_names,
    make_agent,
)
from vietquant.rl.agents import agents as agent_registry
from vietquant.rl.core import _READ, Env, Wrapper
from vietquant.rl.evaluate import evaluate_policy, learning_curve, rollout
from vietquant.rl.execution import ExecutionEnv
from vietquant.rl.market_making import MarketMakingEnv
from vietquant.rl.portfolio import PortfolioEnv
from vietquant.rl.registry import env_class, environments, list_envs
from vietquant.rl.spaces import Box, Discrete
from vietquant.rl.trading import BarEnv, TradingEnv
from vietquant.rl.wrappers import (
    DiscretizeAction,
    FrameStack,
    NormalizeObservation,
    ScaleReward,
    TimeLimit,
)
from vietquant.stats import bootstrap_ci, bootstrap_pvalue
from vietquant.tables import Table

__all__ = [
    "DEMO_RL_EXPERIMENT",
    "RLExperiment",
    "available_baselines",
    "default_baselines",
    "run_rl_evaluation",
    "run_rl_experiment",
]

ALPHA = 0.05
AGENT = "agent"
_WARMUP_OFFSET = 500_000
_VALID_OFFSET = 1_000_000
_TEST_OFFSET = 2_000_000
_MAX_BASELINES = 6
_MAX_EPISODES = 1_000_000
_MAX_EVAL_EPISODES = 10_000
_KEYS = {"title", "seed", "env", "split", "wrappers", "agent", "train", "evaluate"}
_WRAPPER_KEYS = {
    "normalize": {"clip", "episodes"},
    "frame_stack": {"k"},
    "time_limit": {"max_steps"},
    "scale_reward": {"scale"},
    "discretize": {"bins"},
}
_BASELINE_PARAMS: dict[str, tuple[str, ...]] = {
    "sma_trend": ("fast", "slow"),
    "momentum": ("lookback",),
    "inverse_volatility": ("window",),
    "fixed_spread": ("offset",),
    "avellaneda_stoikov": ("gamma", "k", "sigma"),
}
_BASELINES: dict[type[Env], tuple[str, ...]] = {
    TradingEnv: ("buy_and_hold", "flat", "sma_trend", "momentum", "random"),
    PortfolioEnv: ("equal_weight", "inverse_volatility", "random"),
    ExecutionEnv: ("twap", "aggressive", "passive", "random"),
    MarketMakingEnv: ("avellaneda_stoikov", "inventory_skew", "fixed_spread", "random"),
}
_DEFAULT_BASELINES: dict[type[Env], list[str]] = {
    TradingEnv: ["buy_and_hold", "flat", "sma_trend", "random"],
    PortfolioEnv: ["equal_weight", "inverse_volatility", "random"],
    ExecutionEnv: ["twap", "aggressive", "passive", "random"],
    MarketMakingEnv: ["avellaneda_stoikov", "inventory_skew", "fixed_spread", "random"],
}
_INFO_KEYS: dict[type[Env], tuple[str, ...]] = {
    TradingEnv: ("equity", "drawdown"),
    PortfolioEnv: ("equity",),
    ExecutionEnv: ("shortfall_bps", "forced_quantity", "fills"),
    MarketMakingEnv: ("pnl", "inventory", "fills"),
}
_STATE_LABEL: dict[type[Env], str] = {
    TradingEnv: "position",
    PortfolioEnv: "gross exposure",
    ExecutionEnv: "remaining quantity",
    MarketMakingEnv: "inventory",
}


@dataclass(frozen=True, slots=True)
class _EnvMeta:
    """Experiment metadata of an environment whose module exposes ``baseline_policies(env)``."""

    baselines: tuple[str, ...]
    defaults: tuple[str, ...]
    info_keys: tuple[str, ...]
    state_key: str
    state_label: str


#: "module:Class" -> metadata; baselines come from the module's ``baseline_policies(env)`` and
#: read the unwrapped observation (see ``_RawObservation``).
_GENERIC: dict[str, _EnvMeta] = {
    "vietquant.rl.hedging:HedgingEnv": _EnvMeta(
        ("bs_delta", "whalley_wilmott", "leland", "delta_vega", "no_hedge", "random"),
        ("bs_delta", "whalley_wilmott", "leland", "no_hedge"),
        ("cumulative_pnl", "cumulative_cost", "turnover", "terminal_pnl"),
        "hedge",
        "hedge ratio",
    ),  # fmt: skip
    "vietquant.rl.optimal_stopping:AmericanOptionEnv": _EnvMeta(
        ("lsm", "binomial_boundary", "exercise_immediately", "never", "random"),
        ("lsm", "binomial_boundary", "exercise_immediately", "never"),
        ("discounted_payoff", "step"),
        "spot",
        "spot",
    ),  # fmt: skip
    "vietquant.rl.liquidation:LiquidationEnv": _EnvMeta(
        ("ac", "twap", "immediate", "random"),
        ("ac", "twap", "immediate", "random"),
        ("shortfall_bps", "risk_cost", "remaining_frac"),
        "remaining_frac",
        "remaining fraction",
    ),  # fmt: skip
    "vietquant.rl.routing:OrderRoutingEnv": _EnvMeta(
        ("greedy", "round_robin", "cheapest_fee", "oracle", "uniform", "random"),
        ("greedy", "round_robin", "cheapest_fee", "oracle", "random"),
        ("regret", "total_cost_bps", "missed"),
        "regret",
        "cumulative regret",
    ),  # fmt: skip
    "vietquant.rl.runtime_env:RuntimeTradingEnv": _EnvMeta(
        ("long", "flat", "momentum", "reversal", "random"),
        ("long", "flat", "momentum", "random"),
        ("equity", "fees_total", "rejects"),
        "position",
        "position",
    ),  # fmt: skip
    "vietquant.rl.wealth:WealthEnv": _EnvMeta(
        ("merton", "constant_mix", "sixty_forty", "all_cash", "all_risky", "browne_goal", "random"),
        ("merton", "sixty_forty", "all_cash", "all_risky"),
        ("wealth", "fraction", "consumption"),
        "fraction",
        "risky fraction",
    ),  # fmt: skip
    "vietquant.rl.pairs:PairsTradingEnv": _EnvMeta(
        ("bollinger", "bertram", "flat", "random"),
        ("bollinger", "bertram", "flat", "random"),
        ("equity", "cost", "turnover"),
        "position",
        "spread position",
    ),  # fmt: skip
    "vietquant.rl.statarb:StatArbEnv": _EnvMeta(
        ("ou_threshold", "contrarian", "flat", "random"),
        ("ou_threshold", "contrarian", "flat", "random"),
        ("equity", "cost", "turnover"),
        "gross_exposure",
        "gross exposure",
    ),  # fmt: skip
    "vietquant.rl.vn_trading:VNTradingEnv": _EnvMeta(
        ("buy_and_hold", "cash", "sma_trend", "equal_weight_monthly", "random"),
        ("buy_and_hold", "cash", "sma_trend", "random"),
        ("net_liquidation_equity", "commission", "tax", "rejected_unsettled"),
        "position_value",
        "position value",
    ),  # fmt: skip
    "vietquant.rl.bandits:StrategySelectionEnv": _EnvMeta(
        ("trailing_best", "oracle_fixed", "fixed:buy_hold", "fixed:cash", "random"),
        ("trailing_best", "oracle_fixed", "fixed:buy_hold", "random"),
        ("cum_return", "cum_regret_fixed", "cum_regret_dynamic"),
        "cum_regret_dynamic",
        "cumulative regret",
    ),
}


def _meta(cls: type[Env]) -> _EnvMeta | None:
    return _GENERIC.get(f"{cls.__module__}:{cls.__name__}")


class _RawObservation(Wrapper):
    """Innermost wrapper keeping the unwrapped observation for module baselines."""

    last: Any = None

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        observation, info = self.env.reset(seed=seed, options=options)
        self.last = observation
        return observation, info

    def step(self, action: Any) -> Any:
        result = self.env.step(action)
        self.last = result[0]
        return result


# Mirrors examples/lab/rl_trading.json (a test keeps them equal); served to the app.
DEMO_RL_EXPERIMENT: dict[str, Any] = {
    "title": "RL trading · linear Q-learning on synthetic bars",
    "seed": 7,
    "env": {
        "id": "vietquant/Trading-v0",
        "config": {
            "data": {"synthetic": {"symbols": ["SYN"], "periods": 1500, "seed": 11}},
            "features": ["returns:1", "returns:5", "rsi:14", "efficiency_ratio:20"],
            "actions": "discrete3",
            "commission_bps": 2.0,
            "slippage_bps": 1.0,
            "reward": "log_return",
            "episode_length": 120,
            "random_start": True,
        },
    },
    "split": {"train_end": "2021-12-31T00:00:00Z", "test_start": "2022-01-03T00:00:00Z"},
    "wrappers": [{"name": "normalize", "clip": 3.0, "episodes": 5}],
    "agent": {
        "name": "linear_q",
        "params": {"alpha": 0.05, "gamma": 0.9, "epsilon_decay": 0.998, "degree": 2},
    },
    "train": {"episodes": 3000, "eval_every": 300, "eval_episodes": 10},
    "evaluate": {
        "episodes": 30,
        "baselines": ["buy_and_hold", "flat", "sma_trend", "random"],
        "n_boot": 1000,
    },
}


@dataclass(frozen=True, slots=True)
class RLExperiment:
    """``summary`` (JSON-safe), ``tables``, the ``kind = "rl"`` ``payload``, the ``agent`` and
    the ``data_fingerprint`` of the run: its ``env`` config, then the fingerprint of each
    distinct set of bars and each file its environments read (``data`` bars, the lake files of
    the window, replay files), in the order first read."""

    summary: dict[str, Any]
    tables: dict[str, Table]
    payload: dict[str, Any]
    agent: Agent
    data_fingerprint: str = ""

    def _repr_html_(self) -> str:
        from vietquant.viz.notebook import show

        return show(self.payload)._repr_html_()


# --------------------------------------------------------------------------- config


def available_baselines(env_id: str) -> tuple[str, ...]:
    """Baseline policy names the experiment accepts for ``env_id`` (always ends with random)."""
    cls = env_class(env_id)
    meta = _meta(cls)
    if meta is not None:
        return meta.baselines
    return _BASELINES.get(cls, ("random",))


def default_baselines(env_id: str) -> list[str]:
    """The baselines used when ``evaluate.baselines`` is omitted."""
    cls = env_class(env_id)
    meta = _meta(cls)
    if meta is not None:
        return list(meta.defaults)
    return list(_DEFAULT_BASELINES.get(cls, ["random"]))


def _plain_dict(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise LabConfigError(f"{name} must be an object")
    return value


def _baseline_entry(value: object, position: int, env_id: str) -> dict[str, Any]:
    where = f"evaluate.baselines[{position}]"
    names = available_baselines(env_id)
    if isinstance(value, str):
        name, params, label = value, {}, value
    else:
        spec = _object(value, where, required={"name"}, optional={"params", "label"})
        name = spec["name"]
        params = _plain_dict(spec.get("params", {}), f"{where}.params")
        label = _text(spec.get("label", name), f"{where}.label") if "label" in spec else name
        if not isinstance(name, str):
            raise LabConfigError(f"{where}.name must be a string")
    if name not in names:
        raise LabConfigError(f"{where} {name!r} must be one of {list(names)} for {env_id}")
    allowed = _BASELINE_PARAMS.get(name, ())
    unknown = sorted(set(params) - set(allowed))
    if unknown:
        raise LabConfigError(f"{where}.params has unknown keys {unknown}; allowed {list(allowed)}")
    if not label or label == AGENT:
        raise LabConfigError(f"{where} needs a label other than {AGENT!r}")
    return {"name": name, "params": dict(params), "label": label}


def _wrapper_entries(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list) or len(value) > len(_WRAPPER_KEYS):
        raise LabConfigError("wrappers must be a list of at most one entry per wrapper")
    out: list[dict[str, Any]] = []
    for i, raw in enumerate(value):
        where = f"wrappers[{i}]"
        if not isinstance(raw, dict) or raw.get("name") not in _WRAPPER_KEYS:
            raise LabConfigError(f"{where}.name must be one of {sorted(_WRAPPER_KEYS)}")
        name = raw["name"]
        spec = _object(raw, where, required={"name"}, optional=_WRAPPER_KEYS[name])
        if any(item["name"] == name for item in out):
            raise LabConfigError(f"{where}: wrapper {name!r} is listed twice")
        entry: dict[str, Any] = {"name": name}
        if name == "normalize":
            entry["clip"] = _number(spec.get("clip", 5.0), f"{where}.clip", 1e-6, 1e6)
            entry["episodes"] = _int(spec.get("episodes", 5), f"{where}.episodes", 1, 1000)
        elif name == "frame_stack":
            entry["k"] = _int(spec.get("k", 2), f"{where}.k", 1, 64)
        elif name == "time_limit":
            if "max_steps" not in spec:
                raise LabConfigError(f"{where} is missing ['max_steps']")
            entry["max_steps"] = _int(spec["max_steps"], f"{where}.max_steps", 1, 10**9)
        elif name == "scale_reward":
            if "scale" not in spec:
                raise LabConfigError(f"{where} is missing ['scale']")
            entry["scale"] = _number(spec["scale"], f"{where}.scale", 1e-12, 1e12)
        else:
            entry["bins"] = _int(spec.get("bins", 3), f"{where}.bins", 2, 64)
        out.append(entry)
    return out


def _resolve_paths(data: object, base_dir: Path | None) -> object:
    """Make relative ``csv``/``parquet``/``sql.database`` paths absolute against ``base_dir``."""
    if base_dir is None or not isinstance(data, dict):
        return data
    out = dict(data)
    for key in ("csv", "parquet"):
        if isinstance(out.get(key), str) and not Path(out[key]).is_absolute():
            out[key] = str(base_dir / out[key])
    sql = out.get("sql")
    if isinstance(sql, dict) and isinstance(sql.get("database"), str):
        if not Path(sql["database"]).is_absolute():
            out["sql"] = {**sql, "database": str(base_dir / sql["database"])}
    return out


def _guard(where: str, build: Callable[[], Any]) -> Any:
    """Run ``build``; ``ValueError`` from the library becomes a config error naming ``where``."""
    try:
        return build()
    except LabConfigError:
        raise
    except ValueError as exc:
        raise LabConfigError(f"{where}: {exc}") from None


def _parse(config: object, base_dir: Path | None) -> dict[str, Any]:
    spec = _object(config, "config", required={"env", "agent"}, optional=_KEYS)
    env_spec = _object(spec["env"], "env", required={"id"}, optional={"config"})
    env_id = env_spec["id"]
    if not isinstance(env_id, str) or env_id not in environments.known():
        raise LabConfigError(f"env.id must be one of {environments.names()}")
    env_config = _plain_dict(env_spec.get("config", {}), "env.config")
    if "data" in env_config:
        env_config = {**env_config, "data": _resolve_paths(env_config["data"], base_dir)}
    cls = _guard("env.id", lambda: env_class(env_id))
    seed = _int(spec.get("seed", 0), "seed", 0, 2**31 - 1)
    out: dict[str, Any] = {
        "title": _text(spec.get("title"), "title", f"RL experiment · {env_id}"),
        "seed": seed,
        "env_id": env_id,
        "env_cls": cls,
        "env_config": env_config,
        "env_config_raw": _plain_dict(env_spec.get("config", {}), "env.config"),
    }
    # bar environments always replay fixed bars; other environments with a ``split`` method
    # (pairs, VN, strategy selection) say so through ``uses_fixed_data``: train and test then
    # need disjoint time windows, while freshly drawn paths are separated by episode seeds
    uses_split = issubclass(cls, BarEnv) or (
        hasattr(cls, "split")
        and bool(_guard("env.config", lambda: cls.from_config(env_config)).uses_fixed_data)
    )
    if uses_split:
        sp = (
            _object(spec.get("split"), "split", required={"train_end"}, optional={"test_start"})
            if "split" in spec
            else None
        )
        if sp is None:
            raise LabConfigError(
                f"split.train_end is required for {env_id}: the agent must train on bars up to "
                "train_end and be tested on later bars"
            )
        if "start" in env_config or "end" in env_config:
            raise LabConfigError("env.config.start/end conflict with split; use split only")
        train_end = _timestamp(sp["train_end"], "split.train_end")
        if "test_start" in sp:
            test_start = _timestamp(sp["test_start"], "split.test_start")
            if test_start <= train_end:
                raise LabConfigError("split.test_start must be later than split.train_end")
        else:
            test_start = train_end + timedelta(microseconds=1)
        out["split"] = {"train_end": train_end, "test_start": test_start}
    elif "split" in spec:
        raise LabConfigError(
            f"split applies to environments replaying fixed bars only; {env_id} separates "
            "train and test by disjoint episode seeds"
        )
    else:
        out["split"] = None
    out["wrappers"] = _wrapper_entries(spec.get("wrappers", []))

    agent = _object(spec["agent"], "agent", required={"name"}, optional={"params"})
    name = agent["name"]
    if not isinstance(name, str) or name not in agent_registry.known():
        raise LabConfigError(f"agent.name must be one of {agent_names()}")
    _guard("agent.name", lambda: agent_registry.require_enabled(name))
    if name in (*SB3_AGENTS, *TORCH_AGENTS) and name not in agent_names():
        raise LabConfigError(
            f"agent.name {name!r} needs the optional [drl] extra: {extra_install_command('drl')}"
        )
    params = _plain_dict(agent.get("params", {}), "agent.params")
    out["agent"] = {"name": agent["name"], "params": {"seed": seed, **params}}

    train = _object(
        spec.get("train", {}), "train", required=set(),
        optional={"episodes", "eval_every", "eval_episodes", "window"},
    )  # fmt: skip
    episodes = _int(train.get("episodes", 100), "train.episodes", 1, _MAX_EPISODES)
    every = _int(train.get("eval_every", max(1, episodes // 10)), "train.eval_every", 0, episodes)
    out["train"] = {
        "episodes": episodes,
        "eval_every": every,
        "eval_episodes": _int(train.get("eval_episodes", 5), "train.eval_episodes", 2, 1000),
        "window": _int(train.get("window", max(1, episodes // 20)), "train.window", 1, episodes),
    }

    ev = _object(
        spec.get("evaluate", {}), "evaluate", required=set(),
        optional={"episodes", "baselines", "n_boot"},
    )  # fmt: skip
    raw = ev.get("baselines", default_baselines(env_id))
    if not isinstance(raw, list) or not 1 <= len(raw) <= _MAX_BASELINES:
        raise LabConfigError(f"evaluate.baselines must list 1-{_MAX_BASELINES} baselines")
    entries = [_baseline_entry(item, i, env_id) for i, item in enumerate(raw)]
    labels = [e["label"] for e in entries]
    if len(set(labels)) != len(labels):
        raise LabConfigError("evaluate.baselines labels must be unique")
    out["evaluate"] = {
        "episodes": _int(ev.get("episodes", 20), "evaluate.episodes", 2, _MAX_EVAL_EPISODES),
        "baselines": entries,
        "n_boot": _int(ev.get("n_boot", 1000), "evaluate.n_boot", 100, 20_000),
    }
    return out


# --------------------------------------------------------------------------- environments


@dataclass(slots=True)
class _Chains:
    """The three wrapped environments and the shared frozen observation statistics."""

    train: Env
    valid: Env
    test: Env
    norm_state: dict[str, Any] | None


def _wrap(env: Env, wrappers: Sequence[Mapping[str, Any]]) -> Env:
    for w in wrappers:
        name = w["name"]
        if name == "normalize":
            env = NormalizeObservation(env, clip=w["clip"])
        elif name == "frame_stack":
            env = FrameStack(env, w["k"])
        elif name == "time_limit":
            env = TimeLimit(env, w["max_steps"])
        elif name == "scale_reward":
            env = ScaleReward(env, w["scale"])
        else:
            env = DiscretizeAction(env, w["bins"])
    return env


def _normalizer(env: Env) -> NormalizeObservation | None:
    node: Env = env
    while isinstance(node, Wrapper):
        if isinstance(node, NormalizeObservation):
            return node
        node = node.env
    return None


def _build_chains(cfg: Mapping[str, Any]) -> _Chains:
    cls, config, wrappers, seed = cfg["env_cls"], cfg["env_config"], cfg["wrappers"], cfg["seed"]
    split = cfg["split"]
    if split is None:
        raw = [
            _guard("env.config", lambda: cls.from_config(config)) for _ in range(3)
        ]  # independent instances; seeds come from reset
    else:
        base = _guard("env.config", lambda: cls.from_config(config))
        end, start = split["train_end"].isoformat(), split["test_start"].isoformat()
        train = _guard("split.train_end", lambda: base.split(end=end))
        raw = [
            train,
            _guard("split.train_end", lambda: base.split(end=end)),
            _guard("split.test_start", lambda: base.split(start=start)),
        ]
        for env in (raw[0], raw[2]):
            if getattr(env, "random_start", True) is not True or env.episode_length is None:
                raise LabConfigError(
                    "env.config needs episode_length and random_start=true so that training "
                    "and test episodes differ"
                )
    if _meta(cls) is not None:
        raw = [_RawObservation(e) for e in raw]
    train_env, valid_env, test_env = (
        _guard("wrappers", lambda e=e: _wrap(e, wrappers)) for e in raw
    )
    state: dict[str, Any] | None = None
    norm = _normalizer(train_env)
    if norm is not None:
        entry = next(w for w in wrappers if w["name"] == "normalize")
        policy = policies.random_policy(train_env, seed + _WARMUP_OFFSET)
        for i in range(entry["episodes"]):
            observation, info = (
                train_env.reset(seed=seed + _WARMUP_OFFSET) if i == 0 else train_env.reset()
            )
            while True:
                action = policy(observation, {**info, "action_mask": train_env.action_mask()})
                observation, _, terminated, truncated, info = train_env.step(action)
                if terminated or truncated:
                    break
        state = norm.get_state()
        for env in (train_env, valid_env, test_env):
            frozen = _normalizer(env)
            assert frozen is not None
            frozen.set_state(state)
            frozen.freeze()
    return _Chains(train_env, valid_env, test_env, state)


# --------------------------------------------------------------------------- baselines


def _grid_of(env: Env) -> tuple[tuple[float, ...], ...] | None:
    node: Env = env
    while isinstance(node, Wrapper):
        if isinstance(node, DiscretizeAction):
            return node.grid
        node = node.env
    return None


def _to_grid(policy: Callable[..., Any], grid: tuple[tuple[float, ...], ...]) -> Callable[..., Any]:
    def mapped(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> int:
        action = policy(observation, info)
        return min(
            range(len(grid)),
            key=lambda i: sum((a - b) ** 2 for a, b in zip(grid[i], action, strict=True)),
        )

    return mapped


def _raw_recorder(env: Env) -> _RawObservation | None:
    node: Env = env
    while isinstance(node, Wrapper):
        if isinstance(node, _RawObservation):
            return node
        node = node.env
    return None


def _module_baseline(env: Env, name: str) -> Callable[..., Any]:
    """``name`` from the env module's ``baseline_policies``, fed the unwrapped observation."""
    raw = env.unwrapped
    available = importlib.import_module(type(raw).__module__).baseline_policies(raw)
    if name not in available:
        raise ValueError(f"baseline {name!r} is not available for this configuration")
    base, recorder = available[name], _raw_recorder(env)
    if recorder is None:
        return base

    def policy(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
        return base(recorder.last, info)

    return policy


def _baseline_policy(env: Env, entry: Mapping[str, Any], seed: int) -> Callable[..., Any]:
    name, params = entry["name"], entry["params"]
    raw = env.unwrapped
    where = f"evaluate.baselines[{entry['label']}]"

    def build() -> Callable[..., Any]:
        if name == "random":
            return policies.random_policy(env, seed)
        if _meta(type(raw)) is not None:
            return _module_baseline(env, name)
        if name == "buy_and_hold":
            return policies.buy_and_hold(raw)  # type: ignore[arg-type]
        if name == "flat":
            return policies.flat(raw)  # type: ignore[arg-type]
        if name == "sma_trend":
            return policies.sma_trend(raw, **params)  # type: ignore[arg-type]
        if name == "momentum":
            return policies.momentum(raw, **params)  # type: ignore[arg-type]
        if name == "equal_weight":
            return policies.equal_weight(raw)  # type: ignore[arg-type]
        if name == "inverse_volatility":
            return policies.inverse_volatility(raw, **params)  # type: ignore[arg-type]
        if name == "twap":
            return book_policies.twap(raw)  # type: ignore[arg-type]
        if name == "aggressive":
            return book_policies.aggressive(raw)  # type: ignore[arg-type]
        if name == "passive":
            return book_policies.passive(raw)  # type: ignore[arg-type]
        if name == "fixed_spread":
            return book_policies.fixed_spread(raw, **{"offset": 1, **params})  # type: ignore[arg-type]
        if name == "inventory_skew":
            return book_policies.inventory_skew(raw)  # type: ignore[arg-type]
        return book_policies.avellaneda_stoikov(raw, **params)  # type: ignore[arg-type]

    policy = _guard(where, build)
    grid = _grid_of(env)
    if grid is not None and name != "random":
        return _to_grid(policy, grid)
    return policy


def _policies(env: Env, cfg: Mapping[str, Any], agent: Agent) -> dict[str, Callable[..., Any]]:
    """Fresh policies (the random baseline restarts from its seed), the agent first."""
    out: dict[str, Callable[..., Any]] = {AGENT: agent.policy()}
    for entry in cfg["evaluate"]["baselines"]:
        out[entry["label"]] = _baseline_policy(env, entry, cfg["seed"] + 17)
    return out


# --------------------------------------------------------------------------- helpers


def _metric(key: str, label: str, value: Any, fmt: str) -> dict[str, Any]:
    return {"key": key, "label": label, "value": _fin(value), "format": fmt}


def _fin(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _safe(value: Any) -> Any:
    """JSON-safe copy: tuples become lists, datetimes ISO strings, non-finite floats ``None``."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_safe(v) for v in value]
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
    return value


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _paired(
    a: Mapping[str, Any], b: Mapping[str, Any], n_boot: int, seed: int
) -> tuple[float, float | None, float | None, float | None]:
    """Paired difference of two ``evaluate_policy`` results: mean, interval and p-value.

    When both replayed one path in every episode the mean is exact and nothing is tested.
    """
    diffs = [x - y for x, y in zip(a["returns"], b["returns"], strict=True)]
    if a["distinct_episodes"] == 1 and b["distinct_episodes"] == 1:
        return statistics.fmean(diffs), None, None, None
    low, high = bootstrap_ci(diffs, "mean", n_boot=n_boot, alpha=ALPHA, seed=seed)
    return (
        statistics.fmean(diffs),
        low,
        high,
        bootstrap_pvalue(diffs, null=0.0, n_boot=n_boot, seed=seed),
    )


def _counting(policy: Callable[..., Any], sink: list[Any]) -> Callable[..., Any]:
    def counted(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
        action = policy(observation, info)
        sink.append(action)
        return action

    hook = getattr(policy, "reset_state", None)
    if hook is not None:  # a stateful policy keeps its per-episode reset
        counted.reset_state = hook  # type: ignore[attr-defined]
    return counted


def _reward_text(cfg: Mapping[str, Any]) -> str:
    cls, config = cfg["env_cls"], cfg["env_config_raw"]
    reward = config.get("reward")
    if cls in (TradingEnv, PortfolioEnv):
        kind = "log_return" if reward is None else reward if isinstance(reward, str) else None
        if kind is None and isinstance(reward, dict):
            kind = reward.get("type")
        text = {
            "log_return": "log(1 + equity return) of each step, after costs",
            "pnl": "equity change of each step after costs, in initial-equity units",
            "differential_sharpe": "differential Sharpe ratio increment (Moody & Saffell, 2001)",
            "risk_adjusted": "log return minus drawdown_penalty x drawdown change minus "
            "turnover_penalty x turnover",
        }.get(str(kind), "environment reward")
        if cls is PortfolioEnv and config.get("benchmark") == "equal_weight":
            text += ", relative to an equal-weight benchmark"
        return f"Step reward: {text}. Episode return = sum of step rewards."
    if cls is ExecutionEnv:
        return (
            "Step reward: minus the implementation shortfall of the step's fills in ticks per "
            "unit of the parent order, minus risk_aversion x (remaining / quantity)^2 / n_steps. "
            "Episode return = minus the total shortfall; leftovers are force-completed at the "
            "horizon."
        )
    if cls is MarketMakingEnv:
        kind = "pnl_inventory" if reward is None else reward
        if isinstance(kind, dict):
            kind = kind.get("type")
        text = {
            "pnl_inventory": "change in mark-to-mid PnL minus inventory_penalty x "
            "(inventory / order_size)^2",
            "pnl": "change in mark-to-mid PnL",
            "asymmetric": "asymmetrically dampened PnL change (Spooner et al., 2018) minus "
            "inventory_penalty x (inventory / order_size)^2",
        }.get(str(kind), "environment reward")
        return f"Step reward: {text}. Episode return = sum of step rewards."
    return "Environment-defined step reward; episode return = sum of step rewards."


# --------------------------------------------------------------------------- training


def _train(
    cfg: Mapping[str, Any], chains: _Chains, agent: Agent
) -> tuple[list[dict[str, Any]], dict[int, tuple[float, float, float]]]:
    t = cfg["train"]
    valid: dict[int, tuple[float, float, float]] = {}

    def validate(index: int) -> None:
        result = evaluate_policy(
            chains.valid,
            agent.policy(),
            episodes=t["eval_episodes"],
            seed=cfg["seed"] + _VALID_OFFSET,
            n_boot=200,
        )
        valid[index] = (result["mean_return"], result["ci_low"], result["ci_high"])

    def callback(record: dict[str, Any]) -> None:
        if t["eval_every"] and (record["episode"] + 1) % t["eval_every"] == 0:
            validate(record["episode"])

    records = _guard(
        "train",
        lambda: agent.learn(chains.train, t["episodes"], seed=cfg["seed"], callback=callback),
    )
    last = len(records) - 1
    if t["eval_every"] and last not in valid:
        validate(last)
    return records, valid


def _train_summary(
    cfg: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    valid: Mapping[int, tuple[float, float, float]],
) -> dict[str, Any]:
    t = cfg["train"]
    rewards = [float(r["reward"]) for r in records]
    tail = rewards[-t["window"] :]
    out: dict[str, Any] = {
        "episodes": len(records),
        "seed": cfg["seed"],
        "window": t["window"],
        "eval_every": t["eval_every"],
        "eval_episodes": t["eval_episodes"],
        "validation_data": "train period" if cfg["split"] else "training episode seeds",
        "mean_reward_first_window": statistics.fmean(rewards[: t["window"]]),
        "mean_reward_last_window": statistics.fmean(tail),
        "validation": [{"episode": k, "mean_return": v[0]} for k, v in sorted(valid.items())],
    }
    if valid:
        final = valid[max(valid)]
        out["final_validation_return"] = final[0]
    return out


# --------------------------------------------------------------------------- evaluation


def _evaluate(
    cfg: Mapping[str, Any], chains: _Chains, agent: Agent
) -> tuple[dict[str, Any], dict[str, Table], dict[str, Any]]:
    ev, seed = cfg["evaluate"], cfg["seed"] + _TEST_OFFSET
    cls = cfg["env_cls"]
    env = chains.test
    meta = _meta(cls)
    info_keys = list(meta.info_keys if meta is not None else _INFO_KEYS.get(cls, ()))
    if cls is PortfolioEnv and cfg["env_config_raw"].get("benchmark"):
        info_keys.append("benchmark_equity")
    labels = [e["label"] for e in ev["baselines"]]
    reference = labels[0]

    # rollouts first, with fresh policies, so each equals the first evaluation episode exactly
    roll_tables: dict[str, Table] = {}
    for name, policy in _policies(env, cfg, agent).items():
        roll_tables[name] = rollout(env, policy, seed=seed)

    actions: dict[str, list[Any]] = {}
    results: dict[str, dict[str, Any]] = {}
    for name, policy in _policies(env, cfg, agent).items():
        actions[name] = []
        results[name] = _guard(
            "evaluate",
            lambda p=policy, n=name: evaluate_policy(
                env, _counting(p, actions[n]), episodes=ev["episodes"], seed=seed,
                info_keys=info_keys, n_boot=ev["n_boot"], alpha=ALPHA,
            ),
        )  # fmt: skip

    boot_seed = cfg["seed"]
    names = list(results)
    comparison: dict[str, list[Any]] = {
        k: []
        for k in (
            "policy", "kind", "episodes", "distinct_episodes", "mean_return", "std_return",
            "ci_low", "ci_high", "mean_steps", *(f"mean_{k}" for k in info_keys),
            "diff_mean", "diff_ci_low", "diff_ci_high", "diff_pvalue",
            "agent_diff_mean", "agent_diff_pvalue", "agent_beats",
        )
    }  # fmt: skip
    summary_policies: dict[str, Any] = {}
    versus: dict[str, Any] = {}
    for name in names:
        r = results[name]
        row: dict[str, Any] = {
            "policy": name,
            "kind": "agent" if name == AGENT else "baseline",
            "episodes": r["episodes"],
            "distinct_episodes": r["distinct_episodes"],
            "mean_return": r["mean_return"],
            "std_return": r["std_return"],
            "ci_low": r["ci_low"],
            "ci_high": r["ci_high"],
            "mean_steps": r["mean_steps"],
            **{f"mean_{k}": r["info_means"][k] for k in info_keys},
            "diff_mean": None, "diff_ci_low": None, "diff_ci_high": None, "diff_pvalue": None,
            "agent_diff_mean": None, "agent_diff_pvalue": None, "agent_beats": None,
        }  # fmt: skip
        if name != reference:
            d = _paired(r, results[reference], ev["n_boot"], boot_seed)
            row.update(diff_mean=d[0], diff_ci_low=d[1], diff_ci_high=d[2], diff_pvalue=d[3])
        if name != AGENT:
            d = _paired(results[AGENT], r, ev["n_boot"], boot_seed)
            beats = d[0] > 0.0 and d[3] is not None and d[3] < ALPHA
            row.update(agent_diff_mean=d[0], agent_diff_pvalue=d[3], agent_beats=beats)
            versus[name] = {
                "diff_mean": d[0], "ci_low": d[1], "ci_high": d[2], "p_value": d[3],
                "beats": beats,
            }  # fmt: skip
        for key, value in row.items():
            comparison[key].append(value)
        summary_policies[name] = {
            "distinct_episodes": r["distinct_episodes"],
            "mean_return": r["mean_return"],
            "std_return": r["std_return"],
            "ci_low": r["ci_low"],
            "ci_high": r["ci_high"],
            "min_return": r["min_return"],
            "max_return": r["max_return"],
            "mean_steps": r["mean_steps"],
            "info_means": r["info_means"],
            "diff_vs_reference": None
            if name == reference
            else {
                "diff_mean": row["diff_mean"], "ci_low": row["diff_ci_low"],
                "ci_high": row["diff_ci_high"], "p_value": row["diff_pvalue"],
            },
        }  # fmt: skip
    best = max(labels, key=lambda n: results[n]["mean_return"])

    evaluation = Table(
        {
            "policy": [n for n in names for _ in results[n]["returns"]],
            "episode": [i for n in names for i in range(len(results[n]["returns"]))],
            "seed": [seed + i for n in names for i in range(len(results[n]["returns"]))],
            "return": [x for n in names for x in results[n]["returns"]],
            "steps": [x for n in names for x in results[n]["steps"]],
        },
        name="evaluation",
    )
    test_rollout = _stack_rollouts(roll_tables, env)
    action_distribution = _action_table(actions, env)
    tables = {
        "evaluation": evaluation,
        "comparison": Table(comparison, name="comparison"),
        "test_rollout": test_rollout,
        "action_distribution": action_distribution,
    }
    test = {
        "seed": seed,
        "episodes": ev["episodes"],
        "n_boot": ev["n_boot"],
        "alpha": ALPHA,
        "reference": reference,
        "policies": summary_policies,
        "agent_vs_baselines": versus,
        "best_baseline": best,
        "agent_beats_all": all(v["beats"] for v in versus.values()),
        "info_keys": info_keys,
    }
    return test, tables, {"results": results, "rolls": roll_tables, "actions": actions}


def _stack_rollouts(tables: Mapping[str, Table], env: Env) -> Table:
    names = list(tables)
    columns = list(tables[names[0]].columns)
    for t in tables.values():
        for c in t.columns:
            if c not in columns:
                columns.append(c)
    out: dict[str, list[Any]] = {"policy": [], **{c: [] for c in columns}}
    names_of: dict[object, str] = dict(enumerate(env.action_names))
    if isinstance(env.action_space, Discrete):
        out["action_name"] = []
    for name, table in tables.items():
        n = len(table)
        out["policy"].extend([name] * n)
        for c in columns:
            out[c].extend(table[c] if c in table else [None] * n)
        if isinstance(env.action_space, Discrete):
            out["action_name"].extend(names_of[a] for a in table["action"])
    return Table(out, name="test_rollout")


def _bin_edges(low: float, high: float, bins: int) -> list[float]:
    return [low + (high - low) * i / bins for i in range(bins + 1)]


def _action_table(actions: Mapping[str, Sequence[Any]], env: Env) -> Table:
    cols: dict[str, list[Any]] = {"policy": [], "action": [], "count": [], "share": []}

    def add(policy: str, label: str, count: int, total: int) -> None:
        cols["policy"].append(policy)
        cols["action"].append(label)
        cols["count"].append(count)
        cols["share"].append(count / total)

    space = env.action_space
    for name, chosen in actions.items():
        if isinstance(space, Discrete):
            counts = Counter(chosen)
            for index, label in enumerate(env.action_names):
                add(name, label, counts.get(index, 0), len(chosen))
            continue
        assert isinstance(space, Box)
        for dim, label in enumerate(env.action_names):
            values = [float(a[dim]) for a in chosen]
            low, high = space.low[dim], space.high[dim]
            if not (math.isfinite(low) and math.isfinite(high)):
                low, high = min(values), max(values)
            edges = _bin_edges(low, high if high > low else low + 1.0, 5)
            counts = Counter(
                min(4, max(0, int((v - edges[0]) / (edges[1] - edges[0])))) for v in values
            )
            for b in range(5):
                add(
                    name,
                    f"{label} [{edges[b]:.3g}, {edges[b + 1]:.3g})",
                    counts.get(b, 0),
                    len(values),
                )
    return Table(cols, name="action_distribution")


# --------------------------------------------------------------------------- payload


def _state_label(cls: type[Env]) -> str:
    meta = _meta(cls)
    return meta.state_label if meta is not None else _STATE_LABEL.get(cls, "state")


def _state_series(cls: type[Env], table: Table) -> list[float | None] | None:
    meta = _meta(cls)
    if meta is not None:
        column = f"info_{meta.state_key}"
        return [_fin(v) for v in table[column]] if column in table else None
    if cls is TradingEnv:
        return [_fin(v) for v in table["info_position"]]
    if cls is ExecutionEnv:
        return [_fin(v) for v in table["info_remaining"]]
    if cls is MarketMakingEnv:
        return [_fin(v) for v in table["info_inventory"]]
    if cls is PortfolioEnv:
        return [_fin(v) for v in table["info_gross_leverage"]]
    return None


def _build_payload(
    cfg: Mapping[str, Any],
    summary: Mapping[str, Any],
    chains: _Chains,
    agent: Agent,
    tables: Mapping[str, Table],
    records: Sequence[Mapping[str, Any]] | None,
    valid: Mapping[int, tuple[float, float, float]],
    details: Mapping[str, Any],
) -> dict[str, Any]:
    cls, env = cfg["env_cls"], chains.test
    test = summary["test"]
    names = list(test["policies"])
    pol = test["policies"]
    best = test["best_baseline"]
    best_vs = test["agent_vs_baselines"][best]
    beaten = sum(1 for v in test["agent_vs_baselines"].values() if v["beats"])
    versus = test["agent_vs_baselines"]
    metrics = [
        _metric("train_episodes", "Train episodes", agent.episodes_done, "int"),
        _metric("test_episodes", "Test episodes", test["episodes"], "int"),
        _metric("agent_return", "Agent test return", pol[AGENT]["mean_return"], "num"),
        _metric("best_baseline_return", f"Best baseline ({best})", pol[best]["mean_return"], "num"),
        _metric("diff_vs_best", "Agent minus best baseline", best_vs["diff_mean"], "num"),
        _metric("p_value", "Paired p-value", best_vs["p_value"], "num"),
        _metric("baselines_beaten", f"Baselines beaten (of {len(versus)})", beaten, "int"),
    ]
    description = chains.train.describe()
    payload: dict[str, Any] = {
        "kind": "rl",
        "title": cfg["title"],
        "subtitle": f"{cfg['env_id']} · agent {cfg['agent']['name']} · seed {cfg['seed']}",
        "metrics": metrics,
        "env": {
            "id": cfg["env_id"],
            "summary": list_envs()[cfg["env_id"]],
            "observation": description["observation"],
            "action": description["action"],
            "reward": _reward_text(cfg),
            "split": summary["env"]["split"],
            "wrappers": summary["wrappers"],
            "state_label": _state_label(cls),
        },
        "agent": {
            "name": cfg["agent"]["name"],
            "params": {
                k: v
                for k, v in summary["agent"]["params"].items()
                if isinstance(v, str | int | float | bool) or v is None
            },
            "episodes_done": agent.episodes_done,
        },
        "evaluation": {
            "policies": names,
            "reference": test["reference"],
            "mean": [pol[n]["mean_return"] for n in names],
            "ci_low": [pol[n]["ci_low"] for n in names],
            "ci_high": [pol[n]["ci_high"] for n in names],
            "returns": [details["results"][n]["returns"] for n in names],
            "n_boot": test["n_boot"],
            "episodes": test["episodes"],
        },
    }
    if records is not None:
        curve = learning_curve(records, cfg["train"]["window"])
        payload["learning"] = {
            "episode": list(curve["episode"]),
            "reward": list(curve["reward"]),
            "reward_smoothed": list(curve["reward_smoothed"]),
            "window": cfg["train"]["window"],
            "valid_episode": sorted(valid),
            "valid_return": [valid[k][0] for k in sorted(valid)],
            "valid_low": [valid[k][1] for k in sorted(valid)],
            "valid_high": [valid[k][2] for k in sorted(valid)],
        }
    series = []
    for name in names:
        table = details["rolls"][name]
        entry: dict[str, Any] = {
            "policy": name,
            "step": list(table["step"]),
            "cumulative": list(table["cumulative_reward"]),
            "equity": [_fin(v) for v in table["info_equity"]] if "info_equity" in table else None,
            "state": _state_series(cls, table),
            "action": list(table["action"]) if "action" in table else None,
        }
        series.append(entry)
    payload["rollout"] = {
        "seed": test["seed"],
        "state_label": _state_label(cls),
        "action_names": list(env.action_names) if isinstance(env.action_space, Discrete) else None,
        "series": series,
    }
    act = tables["action_distribution"]
    labels = list(dict.fromkeys(act["action"]))
    payload["actions"] = {
        "labels": labels,
        "policies": [
            {
                "name": n,
                "share": [s for p, s in zip(act["policy"], act["share"], strict=True) if p == n],
            }
            for n in names
        ],
    }
    comp = tables["comparison"]
    payload["comparison"] = {
        c: [_fin(v) if isinstance(v, float) else v for v in comp[c]] for c in comp.columns
    }
    return payload


# --------------------------------------------------------------------------- orchestration


def _check_agent_spaces(chains: _Chains, agent: Agent) -> None:
    env = chains.train
    if agent.observation_space.shape != env.observation_space.shape:
        raise LabConfigError(
            f"agent expects {agent.observation_space.shape[0]} observation values but the "
            f"configured environment gives {env.observation_space.shape[0]}"
        )
    mine, theirs = agent.action_space, env.action_space
    same = (
        mine == theirs
        if isinstance(mine, Discrete) and isinstance(theirs, Discrete)
        else isinstance(mine, Box) and isinstance(theirs, Box) and mine.shape == theirs.shape
    )
    if not same:
        raise LabConfigError("agent action space differs from the configured environment's")


def _split_summary(split: Mapping[str, Any], chains: _Chains) -> dict[str, Any]:
    """The configured split plus the first and last decision bars each side actually uses."""
    train, test = chains.train.unwrapped, chains.test.unwrapped
    out: dict[str, Any] = {
        "train_end": _iso(split["train_end"]),
        "test_start": _iso(split["test_start"]),
    }
    if isinstance(train, BarEnv) and isinstance(test, BarEnv):
        out.update(train_last_bar=train.timeline[-1], test_first_bar=test.timeline[0])
    return out


def _finish(
    cfg: dict[str, Any],
    chains: _Chains,
    agent: Agent,
    records: list[dict[str, Any]] | None,
    valid: dict[int, tuple[float, float, float]],
) -> RLExperiment:
    test, tables, details = _evaluate(cfg, chains, agent)
    if records is not None:
        tables["learning_curve"] = _curve_table(cfg, records, valid)
    split = cfg["split"]
    summary: dict[str, Any] = {
        "title": cfg["title"],
        "seed": cfg["seed"],
        "env": {
            "id": cfg["env_id"],
            "config": cfg["env_config_raw"],
            "description": chains.train.describe(),
            "reward": _reward_text(cfg),
            "split": None if split is None else _split_summary(split, chains),
            "test_data": "later bars than the training period"
            if split
            else "disjoint episode seeds",
        },
        "wrappers": cfg["wrappers"],
        "agent": {
            "name": cfg["agent"]["name"],
            "params": agent.to_dict()["params"],
            "episodes_done": agent.episodes_done,
        },
        "train": None if records is None else _train_summary(cfg, records, valid),
        "test": test,
    }
    summary["warnings"] = _warnings(cfg, test)
    payload = _build_payload(cfg, summary, chains, agent, tables, records, valid, details)
    payload["warnings"] = list(summary["warnings"])
    order = ("learning_curve", "evaluation", "comparison", "test_rollout", "action_distribution")
    ordered = {k: tables[k] for k in order if k in tables}
    return RLExperiment(_safe(summary), ordered, _safe(payload), agent)


def _curve_table(
    cfg: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    valid: Mapping[int, tuple[float, float, float]],
) -> Table:
    curve = learning_curve(records, cfg["train"]["window"])
    columns: dict[str, list[Any]] = {c: list(curve[c]) for c in curve.columns}
    columns["valid_return"] = [valid[e][0] if e in valid else None for e in columns["episode"]]
    columns["valid_ci_low"] = [valid[e][1] if e in valid else None for e in columns["episode"]]
    columns["valid_ci_high"] = [valid[e][2] if e in valid else None for e in columns["episode"]]
    return Table(columns, name="learning_curve")


def _warnings(cfg: Mapping[str, Any], test: Mapping[str, Any]) -> list[str]:
    out = [SIMULATION_WARNING]
    if cfg["split"] is not None:
        out.append(
            "Test episodes are overlapping random windows of one test period (and one synthetic "
            "or historical path), so the confidence intervals and p-values are optimistic."
        )
    if test["episodes"] < 30:
        out.append(
            f"Only {test['episodes']} test episodes: confidence intervals are wide and the "
            "p-values weak."
        )
    same = [n for n, p in test["policies"].items() if p["distinct_episodes"] == 1]
    if same:
        out.append(
            f"The {test['episodes']} test episodes are identical for {', '.join(same)} (1 "
            "distinct path, e.g. one data window whatever the seed): no confidence interval, "
            "and no p-value between two such policies."
        )
    for name, v in test["agent_vs_baselines"].items():
        if v["beats"]:
            continue
        if v["p_value"] is None:
            out.append(
                f"The agent's difference from {name} ({v['diff_mean']:+.4g}) is exact for the "
                "one path both replay, and untested."
            )
        elif v["diff_mean"] > 0:
            out.append(
                f"The agent's mean advantage over {name} ({v['diff_mean']:+.4g}) is not "
                f"significant (paired p = {v['p_value']:.3f})."
            )
        else:
            out.append(
                f"The agent does not beat {name} (mean difference {v['diff_mean']:+.4g}, "
                f"paired p = {v['p_value']:.3f})."
            )
    return out


def _prepare(config: object, base_dir: Path | None) -> tuple[dict[str, Any], _Chains]:
    cfg = _parse(config, base_dir)
    return cfg, _build_chains(cfg)


def _recorded(config: Mapping[str, Any], run: Callable[[], RLExperiment]) -> RLExperiment:
    """``run()`` with its ``data_fingerprint`` set from what its environments read."""
    from vietquant.experiments.registry import fingerprint

    read: dict[object, object] = {}
    token = _READ.set(read)
    try:
        experiment = run()
    finally:
        _READ.reset(token)
    inputs: dict[str, object] = {}
    for item in read.values():
        if isinstance(item, Path):
            inputs.setdefault(str(item.resolve()), item)
        else:
            digest = fingerprint(item)
            inputs.setdefault(digest, digest)
    return replace(
        experiment, data_fingerprint=fingerprint(config.get("env", {}), *inputs.values())
    )


def run_rl_experiment(config: Mapping[str, Any], *, base_dir: Path | None = None) -> RLExperiment:
    """Train the configured agent on the training data and evaluate it out of sample."""

    def run() -> RLExperiment:
        cfg, chains = _prepare(config, base_dir)
        agent = _guard(
            "agent",
            lambda: make_agent(cfg["agent"]["name"], chains.train, **cfg["agent"]["params"]),
        )
        records, valid = _train(cfg, chains, agent)
        return _finish(cfg, chains, agent, records, valid)

    return _recorded(config, run)


def run_rl_evaluation(
    config: Mapping[str, Any], agent: Agent, *, base_dir: Path | None = None
) -> RLExperiment:
    """Evaluate an already trained ``agent`` with the config's test setup; nothing is trained.

    ``config.agent`` is not used (the agent's own parameters are reported) but must still be
    valid.  Use the config the agent was trained with so the observation statistics match.
    """
    if not isinstance(agent, Agent):
        raise LabConfigError("agent must be a vietquant.rl.Agent")

    def run() -> RLExperiment:
        cfg, chains = _prepare(config, base_dir)
        _check_agent_spaces(chains, agent)
        cfg["agent"] = {**cfg["agent"], "name": agent.name}
        return _finish(cfg, chains, agent, None, {})

    return _recorded(config, run)
