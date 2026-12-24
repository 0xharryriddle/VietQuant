"""Offline RL study: log data with a behaviour policy, fit offline agents, vet them with OPE.

``run_offline_study(config)`` is the end-to-end workflow of offline reinforcement learning for
trading-style problems where the live market cannot be used for training:

1. build a discrete-action environment from the registry;
2. collect (or load) a :class:`~vietquant.rl.offline.TransitionDataset` with a behaviour policy
   that exposes its action probabilities ``b(a|s)``: uniform random, or an epsilon-mixture of
   one of the environment module's ``baseline_policies`` (the mixture keeps coverage, which
   importance sampling needs);
3. fit each requested offline agent (``fitted_q``, ``cql``, ``behaviour_cloning`` and, with the
   optional ``[drl]`` extra, ``torch:fqi|cql|bc|bcq|iql``) on the dataset only;
4. estimate the value of each fitted agent's greedy policy *off-policy*
   (:func:`vietquant.rl.ope.evaluate_offline`: IS, WIS, PDIS, WPDIS, doubly robust, FQE) and,
   because the environment is a simulator, also the *online* value from fresh episodes whose
   seeds are disjoint from the collection seeds.  Comparing the two shows whether OPE ranked
   the policies correctly, which is the whole point of the exercise.

Configuration (JSON-ready mapping)::

    {"title": str, "seed": int,
     "env": {"id": "vietquant/OrderRouting-v0", "config": {...}},
     "behaviour": {"policy": "random" | "<baseline name>", "epsilon": 0.2},
     "dataset": {"episodes": 300} | {"file": "data.jsonl"}  (+ optional "save": "out.jsonl"),
     "agents": [{"name": "fitted_q", "label": str, "params": {...}}, ...],
     "evaluate": {"methods": ["is", "wis", "pdis", "dr", "fqe"], "gamma": 1.0, "n_boot": 200,
                  "online_episodes": 50, "seed": int}}

``behaviour.policy`` and ``epsilon``: ``epsilon`` (default 0.2) mixes a baseline with the
uniform policy and is rejected for ``"random"``.  With ``dataset.file`` the behaviour block is
optional; without it the behaviour policy gets no online row.  Relative paths resolve against
``base_dir``.

Limits: discrete actions only; a baseline used as behaviour must be a function of the
observation and the action mask (the rules that read hidden simulator state, such as an
oracle, still run as behaviour but cannot be a target).  Estimates from simulators are not
forecasts of live performance.
"""

from __future__ import annotations

import importlib
import inspect
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from vietquant.core.spec import LabConfigError, _int, _number, _object, _text, _timestamp
from vietquant.plugins import PluginError
from vietquant.rl import ope
from vietquant.rl.agents import Agent, agent_class, make_agent
from vietquant.rl.agents import agents as agent_registry
from vietquant.rl.core import Env
from vietquant.rl.evaluate import reset_policy_state
from vietquant.rl.offline import (
    EpsilonGreedyPolicy,
    TransitionDataset,
    UniformPolicy,
    _sample,
    action_probabilities,
    collect,
)
from vietquant.rl.registry import environments, make
from vietquant.rl.spaces import Discrete
from vietquant.tables import Table

__all__ = ["OfflineStudy", "run_offline_study"]

OFFLINE_AGENTS = (
    "fitted_q",
    "cql",
    "behaviour_cloning",
    "torch:fqi",
    "torch:cql",
    "torch:bc",
    "torch:bcq",
    "torch:iql",
)
STUDY_METHODS = ("is", "wis", "pdis", "wpdis", "dr", "fqe")
DEFAULT_METHODS = ("is", "wis", "pdis", "dr", "fqe")
BEHAVIOUR = "behaviour"
LOW_ESS = 0.1
#: online evaluation seeds start this far above the study seed, past every collection seed
ONLINE_SEED_OFFSET = 1_000_000
DISCLAIMER = (
    "Simulation study on a synthetic environment: value estimates describe the simulator, "
    "not live markets, and are not investment advice."
)
_KEYS = {"title", "seed", "env", "split", "behaviour", "dataset", "agents", "evaluate"}
WEIGHTED = ("is", "wis", "pdis", "wpdis", "dr")


@dataclass(frozen=True)
class OfflineStudy:
    """Result of :func:`run_offline_study`.

    ``summary`` is JSON-safe (``fqe_horizon`` is the number of fitted backups of the FQE/DR
    model when some logged episode was cut, ``None`` when every episode ended in a terminal
    state, so the model is the stationary fit, or no model-based method ran); ``tables`` holds
    ``estimates`` (policy, method, estimate, ci_low, ci_high, ess_fraction, n_episodes),
    ``dataset`` (episode, return, steps) and ``fit`` (agent, iteration and the numeric
    training diagnostics); ``agents`` are the fitted agents
    by label; ``dataset`` is the logged data.
    """

    summary: dict[str, Any]
    tables: dict[str, Table]
    agents: dict[str, Agent]
    dataset: TransitionDataset

    def payload(self) -> dict[str, Any]:
        """Dashboard payload of kind ``"rl_offline"`` (see :mod:`vietquant.viz.builders`)."""
        from vietquant.viz.builders import offline_payload

        return offline_payload(self)


# ---------------------------------------------------------------------------- parsing
def _path(value: object, name: str, base_dir: Path | None) -> Path:
    if not isinstance(value, str) or not value:
        raise LabConfigError(f"{name} must be a non-empty path string")
    path = Path(value)
    return path if path.is_absolute() or base_dir is None else base_dir / path


def _accepts_gamma(name: str) -> bool:
    cls = agent_class(name)
    return any(
        "gamma" in inspect.signature(k.__init__).parameters
        for k in cls.__mro__
        if "__init__" in vars(k)
    )


def _parse(config: object, base_dir: Path | None, has_factory: bool) -> dict[str, Any]:
    spec = _object(config, "config", required={"agents", "dataset"}, optional=_KEYS)
    out: dict[str, Any] = {
        "title": _text(spec.get("title"), "title", "Offline RL study"),
        "seed": _int(spec.get("seed", 0), "seed", 0, 2**31 - 1 - ONLINE_SEED_OFFSET),
    }
    # environment
    if has_factory:
        if "env" in spec:
            raise LabConfigError("env must be omitted when env_factory is given")
        out["env_id"], out["env_config"] = None, {}
    else:
        if "env" not in spec:
            raise LabConfigError("config is missing ['env']")
        env = _object(spec["env"], "env", required={"id"}, optional={"config"})
        if not isinstance(env["id"], str) or env["id"] not in environments.known():
            raise LabConfigError(f"env.id must be one of {environments.names()}")
        try:
            environments.require_enabled(env["id"])
        except PluginError as exc:
            raise LabConfigError(f"env.id: {exc}") from None
        cfg = env.get("config", {})
        if not isinstance(cfg, dict):
            raise LabConfigError("env.config must be an object")
        if isinstance(cfg.get("data"), dict):
            from vietquant.rl.experiment import _resolve_paths

            cfg = {**cfg, "data": _resolve_paths(cfg["data"], base_dir)}
        out["env_id"], out["env_config"] = env["id"], cfg
    # split (fixed-data environments only; checked against the built environment later)
    out["split"] = None
    if "split" in spec:
        sp = _object(spec["split"], "split", required={"train_end"}, optional={"test_start"})
        if "start" in out["env_config"] or "end" in out["env_config"]:
            raise LabConfigError("env.config.start/end conflict with split; use split only")
        train_end = _timestamp(sp["train_end"], "split.train_end")
        if "test_start" in sp:
            test_start = _timestamp(sp["test_start"], "split.test_start")
            if test_start <= train_end:
                raise LabConfigError("split.test_start must be later than split.train_end")
        else:
            test_start = train_end + timedelta(microseconds=1)
        out["split"] = {"train_end": train_end, "test_start": test_start}
    # dataset
    ds = _object(spec["dataset"], "dataset", required=set(), optional={"episodes", "file", "save"})
    if ("episodes" in ds) == ("file" in ds):
        raise LabConfigError("dataset needs exactly one of 'episodes' (collect) or 'file' (load)")
    out["episodes"] = (
        _int(ds["episodes"], "dataset.episodes", 2, 100_000) if "episodes" in ds else None
    )
    out["file"] = _path(ds["file"], "dataset.file", base_dir) if "file" in ds else None
    out["save"] = _path(ds["save"], "dataset.save", base_dir) if "save" in ds else None
    # behaviour
    if "behaviour" in spec:
        bh = _object(spec["behaviour"], "behaviour", required={"policy"}, optional={"epsilon"})
        policy = bh["policy"]
        if not isinstance(policy, str) or not policy:
            raise LabConfigError("behaviour.policy must be 'random' or a baseline name")
        if policy == "random" and "epsilon" in bh:
            raise LabConfigError("behaviour.epsilon applies to baseline policies, not 'random'")
        epsilon = (
            1.0
            if policy == "random"
            else _number(bh.get("epsilon", 0.2), "behaviour.epsilon", 0.0, 1.0)
        )
        out["behaviour"] = {"policy": policy, "epsilon": epsilon}
    elif out["file"] is None:
        raise LabConfigError("behaviour is required when dataset.episodes collects the data")
    else:
        out["behaviour"] = None
    # agents
    agents = spec["agents"]
    if not isinstance(agents, list) or not agents:
        raise LabConfigError("agents must be a non-empty list")
    parsed, labels = [], set()
    for i, raw in enumerate(agents):
        where = f"agents[{i}]"
        a = _object(raw, where, required={"name"}, optional={"label", "params"})
        if a["name"] not in OFFLINE_AGENTS:
            raise LabConfigError(f"{where}.name must be one of {list(OFFLINE_AGENTS)}")
        try:
            agent_registry.require_enabled(a["name"])
        except PluginError as exc:
            raise LabConfigError(f"{where}.name: {exc}") from None
        params = a.get("params", {})
        if not isinstance(params, dict):
            raise LabConfigError(f"{where}.params must be an object")
        label = _text(a.get("label"), f"{where}.label", a["name"]) or a["name"]
        if label == BEHAVIOUR or label in labels:
            raise LabConfigError(f"{where}.label {label!r} is reserved or duplicated")
        labels.add(label)
        parsed.append({"name": a["name"], "label": label, "params": params})
    out["agents"] = parsed
    # evaluation
    ev = _object(
        spec.get("evaluate", {}),
        "evaluate",
        required=set(),
        optional={"methods", "gamma", "n_boot", "online_episodes", "seed"},
    )
    methods = ev.get("methods", list(DEFAULT_METHODS))
    if (
        not isinstance(methods, list)
        or not methods
        or len(set(methods)) != len(methods)
        or any(m not in STUDY_METHODS for m in methods)
    ):
        raise LabConfigError(
            f"evaluate.methods must be a non-empty list without repeats from {list(STUDY_METHODS)}"
        )
    n_boot = ev.get("n_boot", 200)
    if n_boot != 0:
        n_boot = _int(n_boot, "evaluate.n_boot", 10, 10_000)
    out["methods"] = methods
    out["gamma"] = _number(ev.get("gamma", 1.0), "evaluate.gamma", 0.0, 1.0)
    out["n_boot"] = n_boot
    out["online_episodes"] = _int(
        ev.get("online_episodes", 50), "evaluate.online_episodes", 2, 100_000
    )
    out["eval_seed"] = _int(ev.get("seed", out["seed"]), "evaluate.seed", 0, 2**31 - 1)
    return out


# ---------------------------------------------------------------------------- helpers
def _behaviour_policy(env: Env, spec: Mapping[str, Any], seed: int) -> Any:
    n = env.action_space.n  # type: ignore[union-attr]
    if spec["policy"] == "random":
        return UniformPolicy(n, seed)
    module = importlib.import_module(type(env.unwrapped).__module__)
    factory = getattr(module, "baseline_policies", None)
    available = {} if factory is None else factory(env.unwrapped)
    if spec["policy"] not in available:
        raise LabConfigError(
            f"behaviour.policy must be 'random' or one of {sorted(available)} for this environment"
        )
    return EpsilonGreedyPolicy(available[spec["policy"]], n, spec["epsilon"], seed)


def _online_returns(env: Env, policy: Any, episodes: int, seed: int, gamma: float) -> list[float]:
    """Discounted returns of ``policy`` on fresh episodes ``env.reset(seed=seed + i)``."""
    n = env.action_space.n  # type: ignore[union-attr]
    rng = random.Random(seed)
    out = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        reset_policy_state(policy)
        total, disc = 0.0, 1.0
        while True:
            mask = env.action_mask()
            if hasattr(policy, "probs"):
                action = _sample(action_probabilities(policy, obs, mask, n), rng)
            else:
                action = policy(obs, {"action_mask": None if mask is None else tuple(mask)})
            obs, reward, terminated, truncated, _ = env.step(action)
            total, disc = total + disc * reward, disc * gamma
            if terminated or truncated:
                break
        out.append(total)
    return out


def _first_allowed(observation: Sequence[float], info: Mapping[str, Any]) -> int:
    """A legal placeholder target for the behaviour row, which only reads the logged returns."""
    mask = info["action_mask"]
    return 0 if mask is None else mask.index(True)


def _mean_ci(
    values: Sequence[float], n_boot: int, seed: int
) -> tuple[float, float | None, float | None]:
    mean = sum(values) / len(values)
    if not n_boot:
        return mean, None, None
    n = len(values)
    rng = random.Random(seed)
    stats = sorted(sum(values[j] for j in rng.choices(range(n), k=n)) / n for _ in range(n_boot))
    return mean, ope._percentile(stats, 0.025), ope._percentile(stats, 0.975)


def _fit_table(histories: Mapping[str, Sequence[Mapping[str, Any]]]) -> Table:
    keys: list[str] = []
    for records in histories.values():
        for rec in records:
            for k, v in rec.items():
                if (
                    k not in ("iteration", "step")
                    and k not in keys
                    and isinstance(v, int | float)
                    and not isinstance(v, bool)
                ):
                    keys.append(k)
    cols: dict[str, list[object]] = {"agent": [], "iteration": [], **{k: [] for k in keys}}
    for label, records in histories.items():
        for i, rec in enumerate(records):
            cols["agent"].append(label)
            cols["iteration"].append(int(rec.get("iteration", rec.get("step", i + 1))))
            for k in keys:
                v = rec.get(k)
                cols[k].append(
                    float(v) if isinstance(v, int | float) and math.isfinite(v) else None
                )
    return Table(cols, name="offline_fit")


def _dataset_table(data: TransitionDataset, gamma: float) -> Table:
    returns = data.returns(gamma)
    return Table(
        {
            "episode": [data.episodes[lo] for lo, _ in data.episode_bounds],
            "return": returns,
            "steps": [hi - lo for lo, hi in data.episode_bounds],
        },
        name="offline_dataset",
    )


# ---------------------------------------------------------------------------- the study
def run_offline_study(
    config: Mapping[str, Any],
    base_dir: Path | None = None,
    *,
    env_factory: Callable[[], Env] | None = None,
) -> OfflineStudy:
    """Run the study described in the module docstring.

    ``env_factory`` (programmatic use, e.g. a :class:`~vietquant.rl.offline.FiniteMDP`) builds the
    environment instead of ``config["env"]``, which must then be omitted.  Config problems raise
    :class:`~vietquant.lab.LabConfigError` (a ``ValueError``) naming the field.
    """
    cfg = _parse(
        dict(config) if isinstance(config, Mapping) else config, base_dir, env_factory is not None
    )
    try:
        env = env_factory() if env_factory is not None else make(cfg["env_id"], cfg["env_config"])
    except ValueError as exc:
        raise LabConfigError(f"env: {exc}") from None
    env_id = cfg["env_id"] or str(getattr(env, "id", type(env).__name__))
    if not isinstance(env.action_space, Discrete):
        raise LabConfigError(
            f"env {env_id} has a continuous action space; offline studies need discrete actions"
        )
    n_actions, seed, gamma, n_boot = env.action_space.n, cfg["seed"], cfg["gamma"], cfg["n_boot"]

    fixed = bool(getattr(env, "uses_fixed_data", False))
    split = cfg["split"]
    if fixed and split is None:
        raise LabConfigError(
            f"split.train_end is required for {env_id}: it replays fixed data, so the log is "
            "collected up to train_end and the online truth is evaluated from test_start"
        )
    if not fixed and split is not None:
        raise LabConfigError(
            f"split applies to environments replaying fixed data only; {env_id} separates "
            "logged and online episodes by disjoint episode seeds"
        )
    collect_env = online_env = env
    if split is not None:  # the environment replays fixed data
        end = split["train_end"].isoformat()
        start = split["test_start"].isoformat()
        try:
            collect_env, online_env = env.split(end=end), env.split(start=start)  # type: ignore[attr-defined]
        except ValueError as exc:
            raise LabConfigError(f"split: {exc}") from None
    behaviour = None
    if cfg["behaviour"] is not None:
        try:
            behaviour = _behaviour_policy(collect_env, cfg["behaviour"], seed)
        except ValueError as exc:
            if isinstance(exc, LabConfigError):
                raise
            raise LabConfigError(f"behaviour: {exc}") from None

    # dataset
    try:
        if cfg["file"] is not None:
            data = TransitionDataset.load(cfg["file"])
        else:
            assert behaviour is not None
            data = collect(collect_env, behaviour, cfg["episodes"], seed, name=env_id)
        if data.n_actions != n_actions or data.observation_size != env.observation_space.shape[0]:
            raise ValueError(
                "the dataset does not match the environment's action/observation spaces"
            )
        if data.behaviour_probs is None or any(p is None for p in data.behaviour_probs):
            raise ValueError("the dataset has no behaviour probabilities, so OPE is impossible")
        if cfg["save"] is not None:
            data.save(cfg["save"])
    except (ValueError, OSError) as exc:
        raise LabConfigError(f"dataset: {exc}") from None

    # fit
    agents: dict[str, Agent] = {}
    histories: dict[str, list[dict[str, Any]]] = {}
    for i, a in enumerate(cfg["agents"]):
        params = dict(a["params"])
        try:
            if "gamma" not in params and _accepts_gamma(a["name"]):
                params["gamma"] = gamma
            agent = make_agent(a["name"], env, **params)
            histories[a["label"]] = list(agent.fit(data))  # type: ignore[attr-defined]
        except ValueError as exc:
            raise LabConfigError(f"agents[{i}] {a['name']!r}: {exc}") from None
        agents[a["label"]] = agent

    # evaluation
    methods = cfg["methods"]
    eval_seed, online_n = cfg["eval_seed"], cfg["online_episodes"]
    online_seed = seed + ONLINE_SEED_OFFSET
    warnings: list[str] = []
    columns: dict[str, list[object]] = {
        k: []
        for k in ("policy", "method", "estimate", "ci_low", "ci_high", "ess_fraction", "n_episodes")
    }

    def add(
        policy: str, method: object, est: object, lo: object, hi: object, ess: object, n: object
    ) -> None:
        for k, v in zip(columns, (policy, method, est, lo, hi, ess, n), strict=True):
            columns[k].append(v)

    def add_ope(label: str, policy: Any, which: Sequence[str]) -> None:
        def run(names: Sequence[str]) -> Table:
            return ope.evaluate_offline(
                data, policy, names, gamma=gamma, n_boot=n_boot, seed=eval_seed
            )

        try:
            tables = [run(which)]
        except ValueError as exc:
            if "importance weights are zero" not in str(exc):
                raise
            # the target never follows a logged trajectory to the end: keep what is estimable
            tables = []
            for name in which:
                try:
                    tables.append(run([name]))
                except ValueError as inner:
                    if "importance weights are zero" not in str(inner):
                        raise
                    warnings.append(
                        f"{label}/{name}: every logged trajectory has zero importance weight "
                        "(the policy never follows the behaviour for a whole episode); no estimate"
                    )
        for table in tables:
            for row in table.rows():
                if row["method"] in WEIGHTED and row["ess_fraction"] == 0.0:
                    warnings.append(
                        f"{label}/{row['method']}: no logged trajectory has non-zero weight; "
                        "the estimator is undefined (no estimate)"
                    )
                    continue
                add(
                    label,
                    row["method"],
                    row["estimate"],
                    row["ci_low"],
                    row["ci_high"],
                    row["ess_fraction"],
                    row["n_episodes"],
                )

    def add_online(label: str, policy: Any) -> float:
        returns = _online_returns(online_env, policy, online_n, online_seed, gamma)
        mean, lo, hi = _mean_ci(returns, n_boot, eval_seed)
        add(label, "online", mean, lo, hi, None, online_n)
        return mean

    online: dict[str, float] = {}
    add_ope(BEHAVIOUR, _first_allowed, ["behaviour"])
    if behaviour is not None:
        spec = cfg["behaviour"]
        assert spec is not None  # behaviour was built from it
        online_behaviour = (
            behaviour if online_env is collect_env else _behaviour_policy(online_env, spec, seed)
        )
        online_behaviour.reseed(online_seed)
        online[BEHAVIOUR] = add_online(BEHAVIOUR, online_behaviour)
    for label, agent in agents.items():
        add_ope(label, agent.policy(), methods)
        online[label] = add_online(label, agent.policy())
    estimates = Table(columns, name="offline_estimates")

    # diagnostics
    ess_rows = [
        (p, m, f)
        for p, m, f in zip(
            columns["policy"], columns["method"], columns["ess_fraction"], strict=True
        )
        if isinstance(f, float) and f < LOW_ESS
    ]
    for p, m, f in ess_rows:
        warnings.append(
            f"{p}/{m}: effective sample size is {f:.1%} of the episodes (< {LOW_ESS:.0%}); "
            "the estimate rests on a few trajectories"
        )
    rank_method = "dr" if "dr" in methods else methods[0]
    value = {
        p: e
        for p, m, e in zip(columns["policy"], columns["method"], columns["estimate"], strict=True)
        if isinstance(p, str)
        and isinstance(e, float)
        and (m == rank_method or (p == BEHAVIOUR and m == "behaviour"))
    }
    comparable = [p for p in value if p in online]
    by_ope = sorted(comparable, key=lambda p: -value[p])
    by_online = sorted(comparable, key=lambda p: -online[p])
    agrees = by_ope == by_online
    if not agrees:
        warnings.append(
            f"OPE ({rank_method}) ranks the policies {by_ope} but online evaluation ranks them "
            f"{by_online}: do not trust the offline ranking"
        )
    if cfg["split"] is not None:
        warnings.append(
            "fixed-data environment: the logged data and every OPE estimate describe the "
            "in-period value (bars up to split.train_end); the online value is out-of-period "
            "(bars from split.test_start), so OPE and online need not agree"
        )
    warnings.append(DISCLAIMER)

    returns = data.returns(gamma)
    summary: dict[str, Any] = {
        "title": cfg["title"],
        "env_id": env_id,
        "seed": seed,
        "behaviour": cfg["behaviour"]
        if cfg["behaviour"] is not None
        else {"policy": "dataset", "epsilon": None},
        "dataset": {
            "episodes": data.n_episodes,
            "transitions": len(data),
            "mean_return": sum(returns) / len(returns),
            "n_actions": n_actions,
        },
        "policies": [BEHAVIOUR, *agents],
        "methods": list(methods),
        "gamma": gamma,
        "fqe_horizon": ope._fqe_horizon(data) if {"dr", "fqe"} & set(methods) else None,
        "best_online": max(online, key=online.__getitem__),
        "ope_ranking_agrees": agrees,
        "split": None
        if cfg["split"] is None
        else {k: v.isoformat() for k, v in cfg["split"].items()},
        "warnings": warnings,
    }
    tables = {
        "estimates": estimates,
        "dataset": _dataset_table(data, gamma),
        "fit": _fit_table(histories),
    }
    return OfflineStudy(summary=summary, tables=tables, agents=agents, dataset=data)
