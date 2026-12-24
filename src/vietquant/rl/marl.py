"""Multi-agent reinforcement learning on the agent-based market.

The venue is :class:`vietquant.rl.multiagent.ParallelMarketEnv`: several learners (market makers
and traders) share one price-time-priority book with a population of noise traders,
fundamentalists, chartists, rule-based makers and informed traders.  This module adds

**Learning**

* **Independent learners** (:func:`train_independent`): every learner is an ordinary
  :class:`vietquant.rl.agents.Agent` (tabular, linear, policy gradient, CEM, or ``sb3:*`` with the
  ``[drl]`` extra) and treats the other learners as part of the environment (Tan 1993).  The
  learners really train *simultaneously*: each runs its own unmodified ``Agent.learn`` against a
  single-agent view of the market, and a lock-step hub advances the shared market once all of them
  have chosen their action.  Runs are deterministic (the hub is the only thread that steps the
  market and each agent has its own random stream).
* **Fictitious self-play** (:class:`FictitiousSelfPlay`; Brown 1951, Heinrich, Lanctot & Silver,
  *Fictitious Self-Play in Extensive-Form Games*, ICML 2015): every iteration each player learns
  an approximate *best response* (reinforcement learning, warm-started) to the **average policy**
  of the others; the best response is then added to the player's history.  The average policy is
  the uniform mixture of the history, sampled once per episode (:class:`PolicyMixture`), which is
  the realisation-equivalent mixed strategy of the behavioural average.
* **League** (:class:`League`; Vinyals et al. 2019 style prioritised fictitious self-play):
  learners train against opponents drawn from a pool of baselines and past snapshots, weighted
  by ``p ** power`` where ``p`` is how often the opponent beats the learner (PFSP).  Pools are
  rated with :func:`rate_policies` (Elo by Bradley-Terry maximum likelihood, and TrueSkill-lite).
* **Centralised training, decentralised execution** (:class:`CentralisedCriticTrainer`; Lowe et
  al. 2017, Foerster et al. 2018): each agent has a linear softmax actor on its *own* observation
  (what it can use at execution time) and a linear value baseline on the *joint* observation of all
  agents (training only).  The actor-critic update uses the advantage ``G_t - V(joint_t)``; because
  the baseline does not depend on the agent's own action the policy gradient stays unbiased while
  its variance drops when other agents' states explain the return.

**Evaluation**

* :func:`play` runs policies against each other; every episode returns an
  :class:`EpisodeResult` with returns, PnL, market-quality metrics and the welfare split.
* :func:`empirical_game` builds the payoff matrices between two policy populations (makers vs
  takers, or a symmetric same-role game via :meth:`EmpiricalGame.symmetrized`); matrix-game tools
  (:func:`nash_conv`, :func:`fictitious_play_matrix`, :func:`nash_2x2`) give exact exploitability
  for finite games, :func:`best_response_gain` estimates it against a fixed opponent population.
* **Market quality**: mean quoted spread (ticks), depth (lots in the top five levels per side),
  volatility (std of the mid change per decision, ticks), trade count, and price efficiency
  against the latent fundamental: ``pricing_mae``, ``pricing_rmse`` and ``pricing_bias`` of
  ``mid - fundamental`` in ticks, and ``tracking_r2 = 1 - sum((mid-f)^2) / sum((f-mean f)^2)``.
  The fundamental is hidden from the *agents*; the metrics read it from the simulator
  (``AgentMarket.fundamental_ticks``) through the environment's market object.
* **Welfare**: mark-to-mid PnL (price units) summed per participant kind (learner makers,
  learner traders, noise, fundamentalist, chartist, informed, rule-based makers, the seed book).
  PnL is marked to the mid, so the total is close to but not exactly zero.

:func:`train_marl` runs all of it from a JSON config and returns a :class:`MARLResult` whose
tables feed a dashboard.  Everything is synthetic; results say nothing about real markets, and
learned behaviour is only as good as the simulator's population.
"""

from __future__ import annotations

import math
import random
import statistics
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from vietquant.rl.agents import Agent, agent_class, make_agent
from vietquant.rl.core import Env
from vietquant.rl.evaluate import reset_policy_state
from vietquant.rl.market_making import check_keys, config_number
from vietquant.rl.multiagent import (
    OBSERVATION_NAMES,
    MultiAgentMarketEnv,
    ParallelMarketEnv,
    baseline_policies,
)
from vietquant.rl.spaces import Box, Discrete
from vietquant.tables import Table

__all__ = [
    "CentralisedCriticTrainer",
    "EmpiricalGame",
    "EpisodeResult",
    "FictitiousSelfPlay",
    "League",
    "MARLResult",
    "MarketGame",
    "PolicyMixture",
    "RatingReport",
    "SoftmaxActor",
    "TrueSkill",
    "best_response_gain",
    "elo_ratings",
    "empirical_game",
    "fictitious_play_matrix",
    "market_quality",
    "nash_2x2",
    "nash_conv",
    "play",
    "rate_policies",
    "train_independent",
    "train_marl",
    "welfare_split",
]

Policy = Callable[..., Any]
Record = dict[str, Any]
_QUALITY_KEYS = (
    "spread_ticks",
    "depth_lots",
    "volatility_ticks",
    "trades",
    "pricing_mae",
    "pricing_rmse",
    "pricing_bias",
    "tracking_r2",
)
_DEFAULT_BASELINE = {"market_maker": "quote_touch", "trader": "imbalance"}
_IDLE_BASELINE = {"market_maker": "pause", "trader": "flat"}


# ---------------------------------------------------------------------------- small helpers
def _int(name: str, value: object, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return value


def _real(name: str, value: object, low: float, high: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return float(value)


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else math.nan


def _se(values: Sequence[float]) -> float:
    return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else math.nan


def _mean_opt(values: Sequence[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return statistics.fmean(kept) if kept else None


def _frozen(agent: Agent) -> Agent:
    """An independent copy of ``agent`` (parameters, state and random stream)."""
    return Agent.from_dict(agent.to_dict())


# ---------------------------------------------------------------------------- the market game
@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """One finished episode: per-learner outcomes, market quality and the welfare split.

    ``returns`` are the sums of the environments' rewards (ticks per lot unit); ``pnl`` is the
    final mark-to-mid profit in price units; ``welfare`` sums the PnL of every account of a kind.
    """

    seed: int | None
    returns: dict[str, float]
    pnl: dict[str, float]
    inventory: dict[str, int]
    quality: dict[str, float | None]
    welfare: dict[str, float]


class MarketGame:
    """Named learner seats in one :class:`ParallelMarketEnv`, with market-quality accounting.

    ``agents`` maps a seat name to ``"market_maker"``/``"trader"`` (or ``{"role": ...}``) and
    ``market`` is the shared market configuration of
    :class:`~vietquant.rl.multiagent.MultiAgentMarketEnv`.  ``reset``/``step`` follow the parallel
    API and additionally record the episode statistics read by :meth:`result`.

    The fundamental is read from the simulator (``env.market``); it is never shown to the agents.
    """

    def __init__(
        self,
        agents: Mapping[str, str | Mapping[str, Any]],
        market: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(agents, Mapping) or not agents:
            raise ValueError("agents must be a non-empty mapping of seat -> role")
        roles: dict[str, str] = {}
        for name, spec in agents.items():
            role = spec if isinstance(spec, str) else spec.get("role", "market_maker")
            if role not in ("market_maker", "trader"):
                raise ValueError(f"agents[{name!r}]: role must be 'market_maker' or 'trader'")
            roles[str(name)] = role
        self.market_config = dict(market or {})
        self.roles = roles
        self.names = tuple(roles)
        self.env = ParallelMarketEnv(
            {n: {"role": r} for n, r in roles.items()}, **self.market_config
        )
        self._probes = {
            r: MultiAgentMarketEnv(r, **self.market_config) for r in set(roles.values())
        }
        self.n_steps = self._probes[next(iter(self._probes))].n_steps
        self._returns: dict[str, float] = {}
        self._series: dict[str, list[float]] = {}
        self._trades0 = 0

    # ---- spaces and baselines ------------------------------------------------------------
    def probe(self, role: str) -> MultiAgentMarketEnv:
        """A single-learner environment with the same market (spaces, action names)."""
        if role not in self._probes:
            self._probes[role] = MultiAgentMarketEnv(role, **self.market_config)
        return self._probes[role]

    def observation_space(self, name: str) -> Box:
        return self.env.observation_spaces[name]

    def action_space(self, name: str) -> Discrete:
        return self.env.action_spaces[name]

    def baselines(self, role: str) -> dict[str, Policy]:
        """The reference policies of :func:`vietquant.rl.multiagent.baseline_policies`."""
        return baseline_policies(self.probe(role))

    def default_policy(self, name: str) -> Policy:
        return self.baselines(self.roles[name])[_DEFAULT_BASELINE[self.roles[name]]]

    def idle_policy(self, name: str) -> Policy:
        return self.baselines(self.roles[name])[_IDLE_BASELINE[self.roles[name]]]

    @property
    def market(self) -> Any:
        market = self.env.market
        if market is None:
            raise ValueError("call reset() first")
        return market

    # ---- stepping with accounting --------------------------------------------------------
    def _record(self) -> None:
        market, series = self.market, self._series
        bid, ask = market.best_bid, market.best_ask
        if bid is not None and ask is not None:
            series["spread"].append(float(ask - bid))
        snap = market.snapshot(5)
        bids = sum(float(level.quantity) for level in snap.bids)
        asks = sum(float(level.quantity) for level in snap.asks)
        series["depth"].append((bids + asks) / 2.0)
        series["mid"].append(float(market.mid_ticks))
        series["fundamental"].append(float(market.fundamental_ticks))

    def reset(
        self, seed: int | None = None
    ) -> tuple[dict[str, tuple[float, ...]], dict[str, dict[str, Any]]]:
        observations, infos = self.env.reset(seed=seed)
        self._returns = dict.fromkeys(self.names, 0.0)
        self._series = {"spread": [], "depth": [], "mid": [], "fundamental": []}
        self._trades0 = int(self.market.counts["trade"])
        self._record()
        return observations, infos

    def step(self, actions: Mapping[str, int]) -> tuple[Any, Any, Any, Any, Any]:
        observations, rewards, terminations, truncations, infos = self.env.step(actions)
        for name, reward in rewards.items():
            self._returns[name] += reward
        self._record()
        return observations, rewards, terminations, truncations, infos

    def result(self, seed: int | None = None) -> EpisodeResult:
        """Summarise the episode just played (call after the final ``step``)."""
        market, series = self.market, self._series
        summary = market.account_summary()
        mid, fund = series["mid"], series["fundamental"]
        error = [m - f for m, f in zip(mid, fund, strict=True)]
        moves = [b - a for a, b in zip(mid, mid[1:], strict=False)]
        fmean = statistics.fmean(fund)
        denom = sum((f - fmean) ** 2 for f in fund)
        welfare: dict[str, float] = {}
        for row in summary.values():
            welfare[row["kind"]] = welfare.get(row["kind"], 0.0) + float(row["pnl"])
        quality: dict[str, float | None] = {
            "spread_ticks": _mean_opt(series["spread"]),
            "depth_lots": _mean_opt(series["depth"]),
            "volatility_ticks": statistics.pstdev(moves) if moves else None,
            "trades": float(market.counts["trade"] - self._trades0),
            "pricing_mae": statistics.fmean(abs(e) for e in error),
            "pricing_rmse": math.sqrt(statistics.fmean(e * e for e in error)),
            "pricing_bias": statistics.fmean(error),
            "tracking_r2": 1.0 - sum(e * e for e in error) / denom if denom > 1e-12 else None,
        }
        return EpisodeResult(
            seed=seed,
            returns=dict(self._returns),
            pnl={n: float(summary[n]["pnl"]) for n in self.names},
            inventory={n: int(summary[n]["inventory"]) for n in self.names},
            quality=quality,
            welfare=welfare,
        )


def _start_episode(policies: Mapping[str, Policy], seed: int) -> None:
    for policy in policies.values():
        hook = getattr(policy, "start_episode", None)
        if hook is not None:
            hook(seed)
        reset_policy_state(policy)


def play(
    game: MarketGame, policies: Mapping[str, Policy], *, episodes: int, seed: int
) -> list[EpisodeResult]:
    """Run ``episodes`` episodes (``reset(seed + i)``) with one policy per seat.

    Policies follow the evaluator convention ``policy(observation, info) -> action`` where
    ``info["action_mask"]`` is the seat's mask; equal ``seed`` means equal market randomness, so
    results of different policy sets are paired.
    """
    _int("episodes", episodes)
    missing = [n for n in game.names if n not in policies]
    if missing:
        raise ValueError(f"no policy for seats {missing}")
    results: list[EpisodeResult] = []
    for i in range(episodes):
        episode_seed = seed + i
        observations, infos = game.reset(seed=episode_seed)
        _start_episode(policies, episode_seed)
        done = False
        while not done:
            actions = {n: policies[n](observations[n], infos[n]) for n in game.names}
            observations, _, terminated, truncated, infos = game.step(actions)
            done = all(terminated.values()) or all(truncated.values())
        results.append(game.result(episode_seed))
    return results


def market_quality(results: Sequence[EpisodeResult]) -> dict[str, float | None]:
    """Mean of each market-quality metric over episodes (``None`` when never defined)."""
    return {k: _mean_opt([r.quality[k] for r in results]) for k in _QUALITY_KEYS}


def welfare_split(results: Sequence[EpisodeResult]) -> dict[str, float]:
    """Mean PnL per participant kind (price units) plus ``total`` (close to zero)."""
    kinds = dict.fromkeys(k for r in results for k in r.welfare)
    out = {k: _mean([r.welfare.get(k, 0.0) for r in results]) for k in kinds}
    out["total"] = sum(out.values())
    return out


def _mean_return(results: Sequence[EpisodeResult], seat: str) -> float:
    return _mean([r.returns[seat] for r in results])


# ---------------------------------------------------------------------------- policy mixtures
class _RandomPolicy:
    """Uniform random (masked) actions, reseeded per episode."""

    def __init__(self, salt: str = "random") -> None:
        self.salt, self._rng = salt, random.Random(salt)

    def start_episode(self, seed: int) -> None:
        self._rng = random.Random(f"{self.salt}/{seed}")

    def __call__(self, observation: Sequence[float], info: Mapping[str, Any] | None = None) -> int:
        mask = None if info is None else info.get("action_mask")
        n = len(mask) if mask is not None else 3
        allowed = [i for i in range(n) if mask is None or mask[i]]
        return allowed[self._rng.randrange(len(allowed))]


class PolicyMixture:
    """A mixed strategy over policies: one component is drawn per episode.

    ``start_episode(seed)`` (called by :func:`play` and the training hub) draws the component from
    ``random.Random(f"{salt}/{seed}")``, so a fixed seed gives a fixed draw - paired comparisons
    stay paired.  ``weights`` default to uniform.  Calling the mixture calls the active component
    (the first one before any episode was started).
    """

    def __init__(
        self,
        policies: Sequence[Policy],
        weights: Sequence[float] | None = None,
        *,
        salt: str = "mixture",
    ) -> None:
        if not policies:
            raise ValueError("a mixture needs at least one policy")
        self.policies = list(policies)
        w = [1.0] * len(policies) if weights is None else [float(x) for x in weights]
        if len(w) != len(policies) or any(x < 0 or not math.isfinite(x) for x in w) or sum(w) <= 0:
            raise ValueError("weights must be finite, non-negative, one per policy, sum > 0")
        total = sum(w)
        self.weights = [x / total for x in w]
        self.salt = salt
        self.active = 0

    def start_episode(self, seed: int) -> None:
        rng = random.Random(f"{self.salt}/{seed}")
        self.active = rng.choices(range(len(self.policies)), self.weights)[0]
        _start_episode({"c": self.policies[self.active]}, seed)

    def reset_state(self) -> None:
        """Start a new episode for a stateful active component."""
        reset_policy_state(self.policies[self.active])

    def __call__(self, observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
        return self.policies[self.active](observation, info)


# ---------------------------------------------------------------------------- lock-step hub
class _Slot(Env):
    """One learner's single-agent view of the shared market (what ``Agent.learn`` trains on)."""

    id = "vietquant/MARLSlot-v0"

    def __init__(self, hub: _Hub, name: str) -> None:
        self._hub, self._name = hub, name
        game = hub.game
        self.observation_space = game.observation_space(name)
        self.action_space = game.action_space(name)
        self.observation_names = OBSERVATION_NAMES
        self.action_names = game.env.action_names[name]

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[tuple[float, ...], dict[str, Any]]:
        return self._hub.submit(self._name, ("reset",))

    def step(self, action: Any) -> Any:
        return self._hub.submit(self._name, ("step", action))

    def action_mask(self) -> tuple[bool, ...] | None:
        return self._hub.mask(self._name)


class _Hub:
    """Advance the shared market once every active learner has submitted its action.

    ``learners`` train through :meth:`run`; the other seats act with ``fixed`` policies.  A learner
    that finished its episodes keeps playing greedily until the others are done.  Resets are
    synchronised the same way, so all learners must train the same number of episodes.  The first
    reset uses ``seed``; later ones advance the environment's episode sequence.
    """

    def __init__(
        self,
        game: MarketGame,
        learners: Mapping[str, Agent],
        fixed: Mapping[str, Policy],
        *,
        seed: int,
    ) -> None:
        unknown = set(learners) | set(fixed)
        if set(game.names) != unknown or set(learners) & set(fixed):
            raise ValueError(
                f"learners and fixed policies must cover each seat exactly once; seats "
                f"{list(game.names)}, got learners {sorted(learners)} fixed {sorted(fixed)}"
            )
        self.game, self.learners, self.fixed, self.seed = game, dict(learners), dict(fixed), seed
        self.active = set(learners)
        self.episodes: list[EpisodeResult] = []
        self._cond = threading.Condition()
        self._requests: dict[str, tuple[Any, ...]] = {}
        self._results: dict[str, Any] = {}
        self._generation = 0
        self._error: BaseException | None = None
        self._resets = 0
        self._observations: dict[str, tuple[float, ...]] = {}
        self._infos: dict[str, dict[str, Any]] = {}
        self._done = True
        self._retired: dict[str, Policy] = {}

    # ---- rendezvous ----------------------------------------------------------------------
    def mask(self, name: str) -> tuple[bool, ...] | None:
        return self._infos[name].get("action_mask")

    def _complete(self) -> bool:
        return bool(self._requests) and self.active <= set(self._requests)

    def submit(self, name: str, request: tuple[Any, ...]) -> Any:
        with self._cond:
            if self._error is not None:
                raise RuntimeError("another learner failed") from self._error
            self._requests[name] = request
            generation = self._generation
            if self._complete():
                self._execute()
            else:
                while self._generation == generation and self._error is None:
                    self._cond.wait()
            if self._error is not None:
                raise RuntimeError("another learner failed") from self._error
            return self._results[name]

    def retire(self, name: str) -> None:
        with self._cond:
            self.active.discard(name)
            self._retired[name] = self.learners[name].policy()
            if self._error is None and self._complete():
                self._execute()

    def fail(self, error: BaseException) -> None:
        with self._cond:
            if self._error is None:
                self._error = error
            self._cond.notify_all()

    def _execute(self) -> None:
        try:
            self._advance()
        except BaseException as exc:
            self._error = exc
            self._cond.notify_all()
            raise
        self._requests.clear()
        self._generation += 1
        self._cond.notify_all()

    def _advance(self) -> None:
        game, requests = self.game, self._requests
        kinds = {request[0] for request in requests.values()}
        if len(kinds) != 1:
            raise RuntimeError(
                "learners are out of step (some reset while others step); give every learner "
                "the same number of whole episodes"
            )
        if kinds == {"reset"}:
            seed = self.seed if self._resets == 0 else None
            self._observations, infos = game.reset(seed=seed)
            self._infos = infos
            _start_episode({**self.fixed, **self._retired}, self.seed + self._resets)
            self._resets += 1
            self._done = False
            for name in requests:
                self._results[name] = (self._observations[name], _plain_info(infos[name]))
            return
        if self._done:
            raise RuntimeError("episode is over; learners must reset()")
        actions: dict[str, int] = {}
        for name in game.names:
            if name in requests:
                actions[name] = requests[name][1]
            else:
                policy = self.fixed.get(name) or self._retired[name]
                actions[name] = policy(self._observations[name], self._infos[name])
        observations, rewards, terminated, truncated, infos = game.step(actions)
        self._observations, self._infos = observations, infos
        done = all(terminated.values()) or all(truncated.values())
        if done:
            self._done = True
            self.episodes.append(game.result(self.seed + self._resets - 1))
        for name in requests:
            self._results[name] = (
                observations[name],
                float(rewards[name]),
                bool(terminated[name]),
                bool(truncated[name]),
                _plain_info(infos[name]),
            )

    # ---- running -------------------------------------------------------------------------
    def run(self, episodes: int, seeds: Mapping[str, int]) -> dict[str, list[Record]]:
        """Train every learner for ``episodes`` episodes; returns each learner's records."""
        records: dict[str, list[Record]] = {}

        def work(name: str) -> None:
            try:
                records[name] = self.learners[name].learn(
                    _Slot(self, name), episodes, seed=seeds[name]
                )
            except BaseException as exc:
                self.fail(exc)
            finally:
                self.retire(name)

        if len(self.learners) == 1:
            work(next(iter(self.learners)))
        else:
            threads = [threading.Thread(target=work, args=(n,), daemon=True) for n in self.learners]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        if self._error is not None:
            root = self._error.__cause__ if isinstance(self._error, RuntimeError) else None
            raise self._error if root is None else root
        return records


def _plain_info(info: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in info.items() if k != "action_mask"}


@dataclass(slots=True)
class TrainingLog:
    """Outcome of :func:`train_independent`: per-learner agent records and the episodes."""

    records: dict[str, list[Record]]
    episodes: list[EpisodeResult] = field(default_factory=list)


def train_independent(
    game: MarketGame,
    learners: Mapping[str, Agent],
    *,
    episodes: int,
    seed: int,
    fixed: Mapping[str, Policy] | None = None,
) -> TrainingLog:
    """Train ``learners`` (seat -> :class:`Agent`) simultaneously, each treating the rest as env.

    Seats not in ``learners`` need a policy in ``fixed``.  Learner *k* uses random stream
    ``seed + k``; the market episode sequence starts at ``seed``.  Returns the per-learner
    ``Agent.learn`` records and the :class:`EpisodeResult` of every training episode.
    """
    _int("episodes", episodes)
    _int("seed", seed, -(2**31))
    fixed = dict(fixed or {})
    hub = _Hub(game, learners, fixed, seed=seed)
    seeds = {name: seed + k for k, name in enumerate(learners)}
    records = hub.run(episodes, seeds)
    return TrainingLog(records, hub.episodes)


# ---------------------------------------------------------------------------- matrix games
def _check_matrix(name: str, matrix: Sequence[Sequence[float]]) -> tuple[int, int]:
    rows = len(matrix)
    cols = len(matrix[0]) if rows else 0
    if rows == 0 or cols == 0 or any(len(r) != cols for r in matrix):
        raise ValueError(f"{name} must be a non-empty rectangular matrix")
    return rows, cols


def _check_dist(name: str, p: Sequence[float], n: int) -> None:
    if len(p) != n or any(x < -1e-12 for x in p) or abs(sum(p) - 1.0) > 1e-9:
        raise ValueError(f"{name} must be a probability vector of length {n}")


def nash_conv(
    row_payoff: Sequence[Sequence[float]],
    col_payoff: Sequence[Sequence[float]],
    x: Sequence[float],
    y: Sequence[float],
) -> dict[str, float]:
    """Best-response gains of the mixed profile ``(x, y)`` in a bimatrix game.

    ``row_payoff[i][j]`` / ``col_payoff[i][j]`` are the payoffs when row plays ``i`` and column
    ``j``.  ``gain_row = max_i (A y)_i - x'Ay`` (likewise for the column player);
    ``nash_conv`` is their sum (Lanctot et al. 2017) and ``exploitability`` their mean.  Zero
    exactly at a Nash equilibrium.
    """
    n, m = _check_matrix("row_payoff", row_payoff)
    if _check_matrix("col_payoff", col_payoff) != (n, m):
        raise ValueError("payoff matrices must have the same shape")
    _check_dist("x", x, n)
    _check_dist("y", y, m)
    ay = [sum(row_payoff[i][j] * y[j] for j in range(m)) for i in range(n)]
    bx = [sum(col_payoff[i][j] * x[i] for i in range(n)) for j in range(m)]
    value_row = sum(x[i] * ay[i] for i in range(n))
    value_col = sum(y[j] * bx[j] for j in range(m))
    gain_row, gain_col = max(ay) - value_row, max(bx) - value_col
    return {
        "value_row": value_row,
        "value_col": value_col,
        "gain_row": gain_row,
        "gain_col": gain_col,
        "nash_conv": gain_row + gain_col,
        "exploitability": (gain_row + gain_col) / 2.0,
    }


@dataclass(frozen=True, slots=True)
class FictitiousPlayResult:
    """Empirical mixtures and the exploitability of ``(x_t, y_t)`` after each iteration."""

    x: list[float]
    y: list[float]
    exploitability: list[float]
    nash_conv: list[float]


def fictitious_play_matrix(
    row_payoff: Sequence[Sequence[float]],
    col_payoff: Sequence[Sequence[float]],
    iterations: int,
    *,
    start: tuple[int, int] = (0, 0),
) -> FictitiousPlayResult:
    """Classical fictitious play (Brown 1951): best-respond to the opponent's empirical average.

    Both players start from the pure actions ``start`` and then play a best response (lowest
    index on ties) to the other's empirical mixture of everything played so far.  Converges in
    zero-sum games (Robinson 1951) and 2x2 games (Miyasawa 1961).  The trace holds the
    exploitability of the empirical mixtures after each iteration.
    """
    _int("iterations", iterations)
    n, m = _check_matrix("row_payoff", row_payoff)
    if _check_matrix("col_payoff", col_payoff) != (n, m):
        raise ValueError("payoff matrices must have the same shape")
    if not (0 <= start[0] < n and 0 <= start[1] < m):
        raise ValueError("start must be valid action indices")
    row_counts, col_counts = [0.0] * n, [0.0] * m
    row_counts[start[0]] += 1.0
    col_counts[start[1]] += 1.0
    trace: list[float] = []
    conv: list[float] = []
    for t in range(iterations):
        x = [c / (t + 1) for c in row_counts]
        y = [c / (t + 1) for c in col_counts]
        report = nash_conv(row_payoff, col_payoff, x, y)
        trace.append(report["exploitability"])
        conv.append(report["nash_conv"])
        ay = [sum(row_payoff[i][j] * y[j] for j in range(m)) for i in range(n)]
        bx = [sum(col_payoff[i][j] * x[i] for i in range(n)) for j in range(m)]
        row_counts[ay.index(max(ay))] += 1.0
        col_counts[bx.index(max(bx))] += 1.0
    total = iterations + 1
    return FictitiousPlayResult(
        [c / total for c in row_counts], [c / total for c in col_counts], trace, conv
    )


def nash_2x2(
    row_payoff: Sequence[Sequence[float]], col_payoff: Sequence[Sequence[float]]
) -> tuple[list[float], list[float]]:
    """The fully mixed Nash equilibrium ``(x, y)`` of a generic 2x2 bimatrix game.

    ``x`` makes the column player indifferent, ``y`` the row player.  Raises ``ValueError`` when
    there is no fully mixed equilibrium (a dominated action, or a degenerate game).
    """
    if _check_matrix("row_payoff", row_payoff) != (2, 2) or _check_matrix(
        "col_payoff", col_payoff
    ) != (2, 2):
        raise ValueError("both payoff matrices must be 2x2")
    a, b = row_payoff, col_payoff
    den_x = b[0][0] - b[1][0] - b[0][1] + b[1][1]
    den_y = a[0][0] - a[0][1] - a[1][0] + a[1][1]
    if abs(den_x) < 1e-12 or abs(den_y) < 1e-12:
        raise ValueError("no fully mixed equilibrium (degenerate game)")
    x0 = (b[1][1] - b[1][0]) / den_x
    y0 = (a[1][1] - a[0][1]) / den_y
    if not (0.0 < x0 < 1.0 and 0.0 < y0 < 1.0):
        raise ValueError("no fully mixed equilibrium (an action is dominated)")
    return [x0, 1.0 - x0], [y0, 1.0 - y0]


# ---------------------------------------------------------------------------- empirical games
@dataclass(frozen=True, slots=True)
class EmpiricalGame:
    """Payoffs between two policy populations estimated by simulation (a bimatrix game).

    ``row_payoff[i][j]`` is the mean return of the row seat playing ``row_names[i]`` against the
    column seat playing ``col_names[j]``; ``col_payoff`` is the column seat's.  ``*_se`` are the
    standard errors over episodes.
    """

    row_seat: str
    col_seat: str
    row_names: tuple[str, ...]
    col_names: tuple[str, ...]
    row_payoff: list[list[float]]
    col_payoff: list[list[float]]
    row_se: list[list[float]]
    col_se: list[list[float]]
    episodes: int

    def symmetrized(self) -> EmpiricalGame:
        """Average the two seats of a same-population game: ``A = (R + C') / 2``, ``C = A'``.

        Removes seat effects (the first seat acts first and so queues first); the result is an
        exactly symmetric game whose row payoff of ``(i, j)`` equals the column payoff of
        ``(j, i)``.
        """
        if self.row_names != self.col_names:
            raise ValueError("symmetrized needs the same policies on both seats")
        n = len(self.row_names)
        a = [
            [(self.row_payoff[i][j] + self.col_payoff[j][i]) / 2.0 for j in range(n)]
            for i in range(n)
        ]
        se = [
            [math.hypot(self.row_se[i][j], self.col_se[j][i]) / 2.0 for j in range(n)]
            for i in range(n)
        ]
        at = [[a[j][i] for j in range(n)] for i in range(n)]
        set_ = [[se[j][i] for j in range(n)] for i in range(n)]
        return EmpiricalGame(
            self.row_seat, self.col_seat, self.row_names, self.col_names, a, at, se, set_,
            self.episodes,
        )  # fmt: skip

    def nash_conv(self, x: Sequence[float], y: Sequence[float]) -> dict[str, float]:
        """:func:`nash_conv` of the mixed profile ``(x, y)`` over the two populations."""
        return nash_conv(self.row_payoff, self.col_payoff, x, y)

    def fictitious_play(self, iterations: int) -> FictitiousPlayResult:
        """:func:`fictitious_play_matrix` on the estimated game."""
        return fictitious_play_matrix(self.row_payoff, self.col_payoff, iterations)

    def to_table(self) -> Table:
        rows = [
            (rn, cn, self.row_payoff[i][j], self.col_payoff[i][j], self.row_se[i][j],
             self.col_se[i][j])
            for i, rn in enumerate(self.row_names)
            for j, cn in enumerate(self.col_names)
        ]  # fmt: skip
        keys = ("row_policy", "col_policy", "row_payoff", "col_payoff", "row_se", "col_se")
        return Table({k: [r[n] for r in rows] for n, k in enumerate(keys)}, name="payoff")


def empirical_game(
    game: MarketGame,
    row_seat: str,
    col_seat: str,
    row_policies: Mapping[str, Policy],
    col_policies: Mapping[str, Policy],
    *,
    others: Mapping[str, Policy] | None = None,
    episodes: int = 8,
    seed: int = 0,
) -> EmpiricalGame:
    """Simulate every (row policy, column policy) pair: the payoff matrices of the empirical game.

    ``others`` supplies the remaining seats (default: each seat's reference baseline).  Every pair
    uses the same ``episodes`` market seeds, so entries are paired.  For makers vs takers, pass a
    maker seat and a trader seat; for a same-role game pass the same population twice and use
    :meth:`EmpiricalGame.symmetrized`.
    """
    if row_seat == col_seat or row_seat not in game.names or col_seat not in game.names:
        raise ValueError("row_seat and col_seat must be two different seats of the game")
    if not row_policies or not col_policies:
        raise ValueError("both populations must be non-empty")
    rest = {n: game.default_policy(n) for n in game.names if n not in (row_seat, col_seat)}
    rest.update(others or {})
    row_names, col_names = tuple(row_policies), tuple(col_policies)
    shape = (len(row_names), len(col_names))
    a, b, sa, sb = (
        [[math.nan] * shape[1] for _ in range(shape[0])] for _ in range(4)
    )  # fmt: skip
    for i, rn in enumerate(row_names):
        for j, cn in enumerate(col_names):
            results = play(
                game,
                {**rest, row_seat: row_policies[rn], col_seat: col_policies[cn]},
                episodes=episodes,
                seed=seed,
            )
            ra = [r.returns[row_seat] for r in results]
            rb = [r.returns[col_seat] for r in results]
            a[i][j], b[i][j], sa[i][j], sb[i][j] = _mean(ra), _mean(rb), _se(ra), _se(rb)
    return EmpiricalGame(row_seat, col_seat, row_names, col_names, a, b, sa, sb, episodes)


def best_response_gain(
    game: MarketGame,
    seat: str,
    policy: Policy,
    candidates: Mapping[str, Policy],
    opponents: Mapping[str, Policy],
    *,
    episodes: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    """Exploitability of ``policy`` against a fixed opponent population.

    ``opponents`` maps every other seat to a policy - a :class:`PolicyMixture` for a mixed
    population.  ``gain = max over candidates of value - value(policy)`` with common random
    numbers; it is a *lower bound* on the true exploitability because only the candidates (for
    example baselines and trained best responses, see :meth:`FictitiousSelfPlay.step`) are
    searched.  Returns ``value``, ``best`` (candidate name), ``best_value``, ``gain``, ``gain_se``
    (paired standard error) and ``values`` per candidate.
    """
    if seat not in game.names:
        raise ValueError(f"unknown seat {seat!r}")
    if not candidates:
        raise ValueError("candidates must be non-empty")
    rest = {n: p for n, p in opponents.items() if n != seat}
    if set(rest) | {seat} != set(game.names):
        raise ValueError("opponents must cover every seat except the evaluated one")
    base = [
        r.returns[seat] for r in play(game, {**rest, seat: policy}, episodes=episodes, seed=seed)
    ]
    values: dict[str, float] = {}
    gains: dict[str, list[float]] = {}
    for name, candidate in candidates.items():
        got = [
            r.returns[seat]
            for r in play(game, {**rest, seat: candidate}, episodes=episodes, seed=seed)
        ]
        values[name] = _mean(got)
        gains[name] = [g - b for g, b in zip(got, base, strict=True)]
    best = max(values, key=lambda k: values[k])
    return {
        "value": _mean(base),
        "best": best,
        "best_value": values[best],
        "gain": values[best] - _mean(base),
        "gain_se": _se(gains[best]),
        "values": values,
    }


# ---------------------------------------------------------------------------- ratings
def elo_ratings(
    matches: Sequence[tuple[str, str, float]],
    *,
    method: str = "mle",
    k: float = 16.0,
    initial: float = 1000.0,
    prior: float = 0.5,
    iterations: int = 500,
) -> dict[str, float]:
    """Elo-scale ratings from ``(a, b, score_a)`` matches, ``score_a`` in ``{0, 0.5, 1}``.

    ``method="online"`` is the classic sequential Elo update with step ``k`` (Elo 1978; order
    dependent).  ``method="mle"`` fits the Bradley-Terry model ``P(a beats b) = p_a / (p_a + p_b)``
    by the minorise-maximise iteration of Hunter (2004) and maps ``400 log10 p`` onto the Elo scale
    centred at ``initial``; a virtual half-win/half-loss of weight ``prior`` between every pair
    keeps unbeaten players finite.  A rating gap of 400 means 10:1 odds either way.
    """
    players = list(dict.fromkeys(p for a, b, _ in matches for p in (a, b)))
    for a, b, score in matches:
        if a == b or not 0.0 <= score <= 1.0:
            raise ValueError("matches need two different players and a score in [0, 1]")
    if method == "online":
        rating = dict.fromkeys(players, float(initial))
        for a, b, score in matches:
            expected = 1.0 / (1.0 + 10.0 ** ((rating[b] - rating[a]) / 400.0))
            rating[a] += k * (score - expected)
            rating[b] -= k * (score - expected)
        return rating
    if method != "mle":
        raise ValueError("method must be 'online' or 'mle'")
    wins = dict.fromkeys(players, 0.0)
    games: dict[tuple[str, str], float] = {}
    for a, b, score in matches:
        wins[a] += score
        wins[b] += 1.0 - score
        key = (a, b) if a < b else (b, a)
        games[key] = games.get(key, 0.0) + 1.0
    for i, a in enumerate(players):
        for b in players[i + 1 :]:
            key = (a, b) if a < b else (b, a)
            games[key] = games.get(key, 0.0) + 2.0 * prior
            wins[a] += prior
            wins[b] += prior
    strength = dict.fromkeys(players, 1.0)
    for _ in range(iterations):
        new = {}
        for p in players:
            denom = sum(
                n / (strength[p] + strength[q if p == a else a])
                for (a, q), n in games.items()
                if p in (a, q)
            )
            new[p] = wins[p] / denom
        norm = math.exp(statistics.fmean(math.log(v) for v in new.values()))
        strength = {p: v / norm for p, v in new.items()}
    return {p: initial + 400.0 * math.log10(v) for p, v in strength.items()}


class TrueSkill:
    """Two-player TrueSkill (Herbrich, Minka & Graepel 2006) with Gaussian skill beliefs.

    Each player has ``(mu, sigma)``; :meth:`update` applies the closed-form win/draw message
    passing: with ``c^2 = 2 beta^2 + sigma_w^2 + sigma_l^2``, ``t = (mu_w - mu_l) / c`` and draw
    margin ``eps``, the winner moves by ``sigma_w^2 / c * v`` and each ``sigma`` shrinks by the
    factor ``1 - sigma^2 / c^2 * w``.  ``tau`` adds dynamics before every game.  The
    conservative skill is ``mu - 3 sigma``.
    """

    def __init__(
        self,
        mu: float = 25.0,
        sigma: float = 25.0 / 3.0,
        beta: float = 25.0 / 6.0,
        tau: float = 25.0 / 300.0,
        draw_probability: float = 0.10,
    ) -> None:
        self.mu0 = _real("mu", mu, -math.inf)
        self.sigma0 = _real("sigma", sigma, 1e-9)
        self.beta = _real("beta", beta, 1e-9)
        self.tau = _real("tau", tau, 0.0)
        p = _real("draw_probability", draw_probability, 0.0, 0.999)
        self.draw_margin = statistics.NormalDist().inv_cdf((p + 1.0) / 2.0) * math.sqrt(2.0) * beta
        self.skill: dict[str, tuple[float, float]] = {}

    def rating(self, player: str) -> tuple[float, float]:
        return self.skill.get(player, (self.mu0, self.sigma0))

    def update(self, winner: str, loser: str, *, draw: bool = False) -> None:
        """Record that ``winner`` beat ``loser`` (or drew with it)."""
        if winner == loser:
            raise ValueError("a player cannot play itself")
        norm = statistics.NormalDist()
        mw, sw = self.rating(winner)
        ml, sl = self.rating(loser)
        sw2, sl2 = sw * sw + self.tau**2, sl * sl + self.tau**2
        c = math.sqrt(2.0 * self.beta**2 + sw2 + sl2)
        t, eps = (mw - ml) / c, self.draw_margin / c
        if draw:
            lo, hi = norm.cdf(-eps - t), norm.cdf(eps - t)
            v = (norm.pdf(-eps - t) - norm.pdf(eps - t)) / (hi - lo)
            w = v * v + ((eps - t) * norm.pdf(eps - t) + (eps + t) * norm.pdf(eps + t)) / (hi - lo)
        else:
            cdf = norm.cdf(t - eps)
            v = norm.pdf(t - eps) / cdf
            w = v * (v + t - eps)
        sign = 1.0 if not draw else 1.0
        self.skill[winner] = (
            mw + sign * sw2 / c * v,
            math.sqrt(sw2 * max(1.0 - sw2 / c**2 * w, 1e-9)),
        )
        self.skill[loser] = (
            ml - sign * sl2 / c * v,
            math.sqrt(sl2 * max(1.0 - sl2 / c**2 * w, 1e-9)),
        )


@dataclass(frozen=True, slots=True)
class RatingReport:
    """Round-robin outcome of :func:`rate_policies`."""

    names: tuple[str, ...]
    elo: dict[str, float]
    trueskill: dict[str, tuple[float, float]]
    record: dict[str, dict[str, int]]
    mean_return: dict[str, float]
    games: int

    def to_table(self) -> Table:
        order = sorted(self.names, key=lambda n: -self.elo[n])
        return Table(
            {
                "policy": order,
                "elo": [self.elo[n] for n in order],
                "trueskill_mu": [self.trueskill[n][0] for n in order],
                "trueskill_sigma": [self.trueskill[n][1] for n in order],
                "wins": [self.record[n]["wins"] for n in order],
                "draws": [self.record[n]["draws"] for n in order],
                "losses": [self.record[n]["losses"] for n in order],
                "mean_return": [self.mean_return[n] for n in order],
            },
            name="ratings",
        )


def rate_policies(
    game: MarketGame,
    seats: tuple[str, str],
    policies: Mapping[str, Policy],
    *,
    others: Mapping[str, Policy] | None = None,
    episodes: int = 8,
    seed: int = 0,
    draw_margin: float = 0.0,
) -> RatingReport:
    """Round-robin of same-role policies in one market, rated by Elo and TrueSkill.

    Each pair plays ``episodes`` episodes per seat assignment (so ``2 * episodes`` games, seats
    swapped, equal market seeds); the policy with the larger episode return wins, a gap of at most
    ``draw_margin`` is a draw.  Elo is the Bradley-Terry fit of :func:`elo_ratings`; TrueSkill
    processes the games in order.  ``others`` fills the remaining seats (default baselines).
    """
    first, second = seats
    if (
        first == second
        or game.roles.get(first) != game.roles.get(second)
        or first not in game.roles
    ):
        raise ValueError("seats must be two different seats with the same role")
    if len(policies) < 2:
        raise ValueError("need at least two policies to rate")
    rest = {n: game.default_policy(n) for n in game.names if n not in seats}
    rest.update(others or {})
    names = tuple(policies)
    ts = TrueSkill()
    matches: list[tuple[str, str, float]] = []
    record = {n: {"wins": 0, "draws": 0, "losses": 0} for n in names}
    returns: dict[str, list[float]] = {n: [] for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for seat_a, seat_b in ((first, second), (second, first)):
                results = play(
                    game,
                    {**rest, seat_a: policies[a], seat_b: policies[b]},
                    episodes=episodes,
                    seed=seed,
                )
                for r in results:
                    ra, rb = r.returns[seat_a], r.returns[seat_b]
                    returns[a].append(ra)
                    returns[b].append(rb)
                    if abs(ra - rb) <= draw_margin:
                        score = 0.5
                        record[a]["draws"] += 1
                        record[b]["draws"] += 1
                        ts.update(a, b, draw=True)
                    elif ra > rb:
                        score = 1.0
                        record[a]["wins"] += 1
                        record[b]["losses"] += 1
                        ts.update(a, b)
                    else:
                        score = 0.0
                        record[b]["wins"] += 1
                        record[a]["losses"] += 1
                        ts.update(b, a)
                    matches.append((a, b, score))
    return RatingReport(
        names,
        elo_ratings(matches),
        {n: ts.rating(n) for n in names},
        record,
        {n: _mean(v) for n, v in returns.items()},
        len(matches),
    )


# ---------------------------------------------------------------------------- self-play
def _snapshot_policy(snapshot: Mapping[str, Any]) -> Policy:
    return Agent.from_dict(snapshot).policy()


class FictitiousSelfPlay:
    """Fictitious self-play (Heinrich et al. 2015) with reinforcement-learning best responses.

    Players are seats with an :class:`Agent` each; ``fixed`` policies occupy the other seats.
    Each player keeps a history of policies, starting with ``initial`` (uniform random by
    default).  One :meth:`step`:

    1. freeze every player's *average policy* ``pi_bar`` = uniform :class:`PolicyMixture` of its
       history;
    2. each player's agent trains ``episodes`` episodes (warm start) against the others'
       ``pi_bar`` - an approximate best response ``BR_i(pi_bar_-i)``;
    3. every player's greedy BR is appended to its history, so the average moves by ``1/n``.

    The exploitability estimate compares, with common random numbers, the value of ``BR_i``
    against ``pi_bar_-i`` with the value of ``pi_bar_i`` itself: ``gain_i = V(BR_i) - V(pi_bar_i)``.
    This is the exact NashConv term when the best response is exact; a learned best response is
    approximate, so the estimate is a lower bound that is noisy for short training.
    """

    def __init__(
        self,
        game: MarketGame,
        learners: Mapping[str, Agent],
        *,
        fixed: Mapping[str, Policy] | None = None,
        initial: Mapping[str, Policy] | None = None,
        seed: int = 0,
        episodes: int = 20,
        eval_episodes: int = 8,
    ) -> None:
        self.game = game
        self.learners = dict(learners)
        self.fixed = dict(fixed or {})
        self.episodes = _int("episodes", episodes)
        self.eval_episodes = _int("eval_episodes", eval_episodes, 2)
        self.seed = _int("seed", seed, 0)
        if set(self.learners) & set(self.fixed) or set(self.learners) | set(self.fixed) != set(
            game.names
        ):
            raise ValueError("learners and fixed must cover every seat exactly once")
        start = dict(initial or {})
        self.components: dict[str, list[Policy]] = {
            n: [start.get(n) or _RandomPolicy(f"fsp-init/{n}")] for n in self.learners
        }
        self.labels: dict[str, list[str]] = {n: ["initial"] for n in self.learners}
        self.snapshots: dict[str, list[dict[str, Any]]] = {n: [] for n in self.learners}
        self.iteration = 0
        self.history: list[Record] = []

    def average_policy(self, name: str) -> PolicyMixture:
        """The uniform mixture of ``name``'s history (what the others best-respond to)."""
        return PolicyMixture(list(self.components[name]), salt=f"fsp/{name}")

    def _opponents(self, name: str, averages: Mapping[str, Policy]) -> dict[str, Policy]:
        return {**self.fixed, **{n: p for n, p in averages.items() if n != name}}

    def step(self) -> Record:
        """Run one iteration; returns the iteration record (also appended to ``history``)."""
        game, k = self.game, self.iteration
        averages = {n: self.average_policy(n) for n in self.learners}
        trained: dict[str, Agent] = {}
        quality: list[EpisodeResult] = []
        for index, name in enumerate(self.learners):
            agent = self.learners[name]
            hub = _Hub(
                game, {name: agent}, self._opponents(name, averages),
                seed=self.seed + 7919 * (k * len(self.learners) + index),
            )  # fmt: skip
            hub.run(self.episodes, {name: self.seed + 31 * k + index})
            quality.extend(hub.episodes)
            trained[name] = _frozen(agent)
        record: Record = {"iteration": k + 1, "history": k + 2, "players": {}}
        eval_seed = self.seed + 5_000_000
        gains: list[float] = []
        for name, br in trained.items():
            rest = self._opponents(name, averages)
            br_runs = play(
                game, {**rest, name: br.policy()}, episodes=self.eval_episodes, seed=eval_seed
            )
            avg_runs = play(
                game, {**rest, name: averages[name]}, episodes=self.eval_episodes, seed=eval_seed
            )
            diff = [
                a.returns[name] - b.returns[name] for a, b in zip(br_runs, avg_runs, strict=True)
            ]
            gain = _mean(diff)
            gains.append(max(gain, 0.0))
            record["players"][name] = {
                "br_value": _mean_return(br_runs, name),
                "average_value": _mean_return(avg_runs, name),
                "gain": gain,
                "gain_se": _se(diff),
            }
        record["exploitability"] = _mean(gains)
        record["nash_conv"] = sum(gains)
        record["training_quality"] = market_quality(quality)
        for name, br in trained.items():
            self.components[name].append(br.policy())
            self.labels[name].append(f"{name}@{k + 1}")
            self.snapshots[name].append(br.to_dict())
        self.iteration += 1
        self.history.append(record)
        return record

    def run(
        self, iterations: int, callback: Callable[[Record], None] | None = None
    ) -> list[Record]:
        """Run ``iterations`` more iterations."""
        _int("iterations", iterations)
        for _ in range(iterations):
            record = self.step()
            if callback is not None:
                callback(record)
        return self.history

    def population(self, name: str) -> dict[str, Policy]:
        """Labelled history of ``name`` (``initial`` first) as policies."""
        return dict(zip(self.labels[name], self.components[name], strict=True))


@dataclass(slots=True)
class _Entry:
    name: str
    role: str
    policy: Policy
    kind: str  # "baseline", "random" or "snapshot"
    source: str = ""


class League:
    """A league of past snapshots and baselines with prioritised fictitious self-play (PFSP).

    ``pool[role]`` holds an entry for each reference baseline of the role, a random policy and,
    after every :meth:`step`, a frozen snapshot of each learner (Vinyals et al. 2019, AlphaStar
    league; Heinrich et al. 2015).  A learner trains against opponents sampled per episode from the
    pool of each other seat's role with weight ``max(p, floor) ** power`` where ``p`` is the
    fraction of episodes in which the entry's return beat the learner's (same role) or was
    positive (different role): hard opponents get more weight.  ``fixed`` seats stay fixed.
    """

    def __init__(
        self,
        game: MarketGame,
        learners: Mapping[str, Agent],
        *,
        fixed: Mapping[str, Policy] | None = None,
        seed: int = 0,
        episodes: int = 20,
        eval_episodes: int = 6,
        power: float = 1.0,
        floor: float = 0.05,
    ) -> None:
        self.game = game
        self.learners = dict(learners)
        self.fixed = dict(fixed or {})
        self.episodes = _int("episodes", episodes)
        self.eval_episodes = _int("eval_episodes", eval_episodes)
        self.seed = _int("seed", seed, 0)
        self.power = _real("power", power, 0.0)
        self.floor = _real("floor", floor, 1e-9, 1.0)
        if set(self.learners) & set(self.fixed) or set(self.learners) | set(self.fixed) != set(
            game.names
        ):
            raise ValueError("learners and fixed must cover every seat exactly once")
        self.pool: dict[str, list[_Entry]] = {}
        for role in sorted(set(game.roles.values())):
            entries = [
                _Entry(f"baseline:{n}", role, p, "baseline")
                for n, p in game.baselines(role).items()
            ]
            entries.append(_Entry("random", role, _RandomPolicy(f"league/{role}"), "random"))
            self.pool[role] = entries
        self.iteration = 0
        self.history: list[Record] = []

    def _beats(self, name: str, agent: Agent, seat: str, entry: _Entry) -> float:
        game = self.game
        rest = {n: self.fixed.get(n) or game.default_policy(n) for n in game.names}
        runs = play(
            game,
            {**rest, name: agent.policy(), seat: entry.policy},
            episodes=self.eval_episodes,
            seed=self.seed + 6_000_000,
        )
        if game.roles[name] == game.roles[seat]:
            wins = sum(r.returns[seat] > r.returns[name] for r in runs)
        else:
            wins = sum(r.returns[seat] > 0.0 for r in runs)
        return wins / len(runs)

    def opponent_weights(self, name: str, seat: str) -> dict[str, float]:
        """PFSP weights of the pool of ``seat``'s role against learner ``name`` (normalised)."""
        entries = self.pool[self.game.roles[seat]]
        raw = [max(self._beats(name, self.learners[name], seat, e), self.floor) ** self.power
               for e in entries]  # fmt: skip
        total = sum(raw)
        return {e.name: w / total for e, w in zip(entries, raw, strict=True)}

    def step(self) -> Record:
        """One iteration: PFSP training for every learner, then add snapshots to the pool."""
        game, k = self.game, self.iteration
        record: Record = {"iteration": k + 1, "players": {}}
        added: list[_Entry] = []
        quality: list[EpisodeResult] = []
        for index, name in enumerate(self.learners):
            opponents: dict[str, Policy] = dict(self.fixed)
            weights_by_seat: dict[str, dict[str, float]] = {}
            for seat in self.learners:
                if seat == name:
                    continue
                weights = self.opponent_weights(name, seat)
                weights_by_seat[seat] = weights
                entries = self.pool[game.roles[seat]]
                opponents[seat] = PolicyMixture(
                    [e.policy for e in entries],
                    [weights[e.name] for e in entries],
                    salt=f"league/{name}/{seat}",
                )
            hub = _Hub(
                game, {name: self.learners[name]}, opponents,
                seed=self.seed + 7919 * (k * len(self.learners) + index),
            )  # fmt: skip
            hub.run(self.episodes, {name: self.seed + 31 * k + index})
            quality.extend(hub.episodes)
            record["players"][name] = {
                "weights": weights_by_seat,
                "return": _mean([e.returns[name] for e in hub.episodes]),
            }
            snap = _frozen(self.learners[name])
            added.append(
                _Entry(f"{name}@{k + 1}", game.roles[name], snap.policy(), "snapshot", name)
            )
        for entry in added:
            self.pool[entry.role].append(entry)
        record["pool"] = {r: len(v) for r, v in self.pool.items()}
        record["training_quality"] = market_quality(quality)
        self.iteration += 1
        self.history.append(record)
        return record

    def run(
        self, iterations: int, callback: Callable[[Record], None] | None = None
    ) -> list[Record]:
        _int("iterations", iterations)
        for _ in range(iterations):
            record = self.step()
            if callback is not None:
                callback(record)
        return self.history

    def ratings(self, role: str, *, episodes: int = 4, seed: int | None = None) -> RatingReport:
        """Rate every pool entry of ``role`` (needs two seats of that role in the game)."""
        seats = tuple(n for n, r in self.game.roles.items() if r == role)
        if len(seats) < 2:
            raise ValueError(f"rating role {role!r} needs two seats of that role in the game")
        policies = {e.name: e.policy for e in self.pool[role]}
        others = {n: self.fixed.get(n) or self.game.default_policy(n) for n in self.game.names
                  if n not in seats[:2]}  # fmt: skip
        return rate_policies(
            self.game,
            (seats[0], seats[1]),
            policies,
            others=others,
            episodes=episodes,
            seed=self.seed + 8_000_000 if seed is None else seed,
        )


# ---------------------------------------------------------------------------- CTDE
def _softmax(logits: Sequence[float], mask: Sequence[bool] | None) -> list[float]:
    allowed = [i for i in range(len(logits)) if mask is None or mask[i]]
    if not allowed:
        raise ValueError("action mask allows no action")
    top = max(logits[i] for i in allowed)
    exps = [math.exp(logits[i] - top) if i in allowed else 0.0 for i in range(len(logits))]
    total = sum(exps)
    return [e / total for e in exps]


class SoftmaxActor:
    """Decentralised linear softmax policy over the agent's own scaled observation.

    ``pi(a | o) ~ exp(w_a . phi(u))`` with ``phi = [1, u]`` (``degree=2`` adds ``u^2``) and
    ``u`` the observation scaled to ``[-1, 1]`` by the space bounds; masked actions get
    probability zero.
    ``act`` follows the :class:`~vietquant.rl.agents.Agent` convention and ``policy()`` is the
    greedy evaluator policy.  JSON round-trip through ``to_dict``/``from_dict``.
    """

    name = "ctde_actor"

    def __init__(self, observation_space: Box, action_space: Discrete, *, degree: int = 1) -> None:
        if not isinstance(observation_space, Box) or not observation_space.bounded:
            raise ValueError("observation_space must be a bounded Box")
        if not isinstance(action_space, Discrete):
            raise ValueError("action_space must be Discrete")
        if degree not in (1, 2):
            raise ValueError("degree must be 1 or 2")
        self.observation_space, self.action_space, self.degree = (
            observation_space,
            action_space,
            degree,
        )
        self._low, self._high = list(observation_space.low), list(observation_space.high)
        self.n_features = 1 + observation_space.shape[0] * degree
        self.weights = [[0.0] * self.n_features for _ in range(action_space.n)]

    def scaled(self, observation: Sequence[float]) -> list[float]:
        """The observation mapped to ``[-1, 1]`` per dimension (clipped)."""
        if len(observation) != len(self._low):
            raise ValueError(f"observation must have {len(self._low)} values")
        out = []
        for x, lo, hi in zip(observation, self._low, self._high, strict=True):
            u = 0.0 if hi == lo else 2.0 * (x - lo) / (hi - lo) - 1.0
            out.append(min(max(u, -1.0), 1.0))
        return out

    def features(self, observation: Sequence[float]) -> list[float]:
        u = self.scaled(observation)
        return [1.0, *u, *(x * x for x in u)] if self.degree == 2 else [1.0, *u]

    def probabilities(
        self, phi: Sequence[float], mask: Sequence[bool] | None = None
    ) -> list[float]:
        return _softmax(
            [sum(w * f for w, f in zip(row, phi, strict=True)) for row in self.weights], mask
        )

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
        rng: random.Random | None = None,
    ) -> int:
        probs = self.probabilities(self.features(observation), mask)
        if explore:
            if rng is None:
                raise ValueError("explore=True needs an rng")
            return rng.choices(range(len(probs)), probs)[0]
        return probs.index(max(probs))

    def policy(self) -> Policy:
        def policy(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> int:
            return self.act(observation, None if info is None else info.get("action_mask"))

        return policy

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.name,
            "degree": self.degree,
            "low": self._low,
            "high": self._high,
            "n_actions": self.action_space.n,
            "weights": [list(row) for row in self.weights],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SoftmaxActor:
        try:
            if data["type"] != cls.name:
                raise ValueError(f"data holds a {data['type']!r}, not a {cls.name!r}")
            actor = cls(
                Box(tuple(data["low"]), tuple(data["high"])),
                Discrete(int(data["n_actions"])),
                degree=int(data["degree"]),
            )
            weights = [[float(x) for x in row] for row in data["weights"]]
        except (KeyError, TypeError) as exc:
            raise ValueError("malformed actor data") from exc
        if len(weights) != actor.action_space.n or any(len(r) != actor.n_features for r in weights):
            raise ValueError("malformed actor data: weight shape does not match")
        actor.weights = weights
        return actor


class CentralisedCriticTrainer:
    """Centralised baseline, decentralised actors (CTDE) for a parallel multi-agent environment.

    Each learner ``i`` has a :class:`SoftmaxActor` on its own observation ``o_i`` and a linear
    value head ``V_i(x) = v_i . [1, x]`` on the *joint* scaled observation ``x = (u_1, ..., u_n)``
    that exists only during training.  Per episode, with discounted returns
    ``G_{i,t} = sum_k gamma^k r_{i,t+k}``, the Monte-Carlo actor-critic update is

    ``w_i += lr_a * mean_t[ (A_{i,t} / s_i) * grad log pi_i(a_t | o_t) + beta * grad H(pi_i) ]``
    with ``A_{i,t} = G_{i,t} - V_i(x_t)`` (evaluated before the critic update), ``s_i`` the episode
    standard deviation of the advantages when ``normalize`` and entropy weight ``beta``, and the
    critic is fitted by normalised LMS: ``v_i += lr_c (G - V_i(x)) psi / (psi . psi)``.  The
    baseline ignores agent ``i``'s own action, so the gradient is unbiased (Sutton et al. 2000);
    ``critic="local"`` replaces ``x`` by ``u_i`` for an ablation.  This is the COMA / MADDPG
    information structure (Foerster et al. 2018; Lowe et al. 2017) with a linear critic and without
    the counterfactual baseline.  Records report ``critic_mse`` and the uncentered
    ``critic_r2``
    ``= 1 - mse / mean(G^2)`` per agent (0 for the zero critic).

    ``env`` is any parallel environment (``possible_agents``, ``observation_spaces``,
    ``action_spaces``, ``reset(seed)``, ``step(actions)``, mask in ``infos[name]["action_mask"]``),
    e.g. a :class:`MarketGame`'s ``env``.  ``fixed`` policies drive the other agents.
    """

    def __init__(
        self,
        env: Any,
        *,
        agents: Sequence[str] | None = None,
        fixed: Mapping[str, Policy] | None = None,
        gamma: float = 0.99,
        actor_lr: float = 0.2,
        critic_lr: float = 0.3,
        entropy: float = 0.01,
        critic: str = "central",
        degree: int = 1,
        normalize: bool = True,
        seed: int = 0,
    ) -> None:
        self.env = env
        self.agents = tuple(env.possible_agents if agents is None else agents)
        self.fixed = dict(fixed or {})
        if not self.agents or not set(self.agents) <= set(env.possible_agents):
            raise ValueError("agents must be a non-empty subset of the environment's agents")
        if set(self.agents) | set(self.fixed) != set(env.possible_agents) or set(self.agents) & set(
            self.fixed
        ):
            raise ValueError("every non-learning agent needs a fixed policy")
        self.gamma = _real("gamma", gamma, 0.0, 1.0)
        self.actor_lr = _real("actor_lr", actor_lr, 1e-12)
        self.critic_lr = _real("critic_lr", critic_lr, 1e-12, 1.0)
        self.entropy = _real("entropy", entropy, 0.0)
        if critic not in ("central", "local"):
            raise ValueError("critic must be 'central' or 'local'")
        self.critic = critic
        self.normalize = bool(normalize)
        self.seed = _int("seed", seed, -(2**31))
        self.actors = {
            n: SoftmaxActor(env.observation_spaces[n], env.action_spaces[n], degree=degree)
            for n in self.agents
        }
        self._order = tuple(env.possible_agents)
        size = 1 + sum(env.observation_spaces[n].shape[0] for n in self._order)
        if critic == "local":
            self._critic_size = {n: 1 + env.observation_spaces[n].shape[0] for n in self.agents}
        else:
            self._critic_size = dict.fromkeys(self.agents, size)
        self.value_weights = {n: [0.0] * self._critic_size[n] for n in self.agents}
        self.episodes_done = 0
        self._rng = random.Random(self.seed)

    def _psi(self, name: str, observations: Mapping[str, Sequence[float]]) -> list[float]:
        if self.critic == "local":
            return [1.0, *self.actors[name].scaled(observations[name])]
        out = [1.0]
        for n in self._order:
            space = self.env.observation_spaces[n]
            low, high = space.low, space.high
            out.extend(
                min(max(0.0 if hi == lo else 2.0 * (x - lo) / (hi - lo) - 1.0, -1.0), 1.0)
                for x, lo, hi in zip(observations[n], low, high, strict=True)
            )
        return out

    def train_episode(self, *, seed: int | None = None) -> Record:
        """Play one episode with sampled actions, update critics and actors; returns a record."""
        env, rng = self.env, self._rng
        observations, infos = env.reset(seed=seed)
        _start_episode(self.fixed, self.episodes_done)
        trace: dict[str, list[tuple[list[float], list[float], int, Sequence[bool] | None]]] = {
            n: [] for n in self.agents
        }
        rewards: dict[str, list[float]] = {n: [] for n in self.agents}
        done = False
        while not done:
            actions: dict[str, int] = {}
            for name in self._order:
                if name in self.actors:
                    actor = self.actors[name]
                    mask = infos[name].get("action_mask")
                    action = actor.act(observations[name], mask, explore=True, rng=rng)
                    trace[name].append(
                        (
                            actor.features(observations[name]),
                            self._psi(name, observations),
                            action,
                            mask,
                        )
                    )
                    actions[name] = action
                else:
                    actions[name] = self.fixed[name](observations[name], infos[name])
            observations, step_rewards, terminated, truncated, infos = env.step(actions)
            for name in self.agents:
                rewards[name].append(step_rewards[name])
            done = all(terminated.values()) or all(truncated.values())
        record: Record = {
            "episode": self.episodes_done,
            "returns": {n: sum(r) for n, r in rewards.items()},
            "critic_r2": {},
            "critic_mse": {},
        }
        for name in self.agents:
            mse, r2 = self._update(name, trace[name], rewards[name])
            record["critic_mse"][name], record["critic_r2"][name] = mse, r2
        self.episodes_done += 1
        return record

    def _update(
        self,
        name: str,
        steps: Sequence[tuple[list[float], list[float], int, Sequence[bool] | None]],
        rewards: Sequence[float],
    ) -> tuple[float, float]:
        actor, v = self.actors[name], self.value_weights[name]
        returns = [0.0] * len(rewards)
        running = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            running = rewards[t] + self.gamma * running
            returns[t] = running
        values = [sum(w * x for w, x in zip(v, psi, strict=True)) for _, psi, _, _ in steps]
        advantages = [g - b for g, b in zip(returns, values, strict=True)]
        mse = statistics.fmean(a * a for a in advantages)
        second = statistics.fmean(g * g for g in returns)
        scale = 1.0
        if self.normalize:
            spread = math.sqrt(mse)
            scale = spread if spread > 1e-8 else 1.0
        n = len(steps)
        grad = [[0.0] * actor.n_features for _ in range(actor.action_space.n)]
        for (phi, _, action, mask), adv in zip(steps, advantages, strict=True):
            probs = actor.probabilities(phi, mask)
            entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
            for b, p in enumerate(probs):
                if p == 0.0:
                    continue
                coef = (adv / scale) * ((1.0 if b == action else 0.0) - p)
                coef += self.entropy * (-p * (math.log(p) + entropy))
                row = grad[b]
                for j, f in enumerate(phi):
                    row[j] += coef * f
        for b, row in enumerate(actor.weights):
            for j in range(actor.n_features):
                row[j] += self.actor_lr * grad[b][j] / n
        for (_, psi, _, _), g in zip(steps, returns, strict=True):
            error = g - sum(w * x for w, x in zip(v, psi, strict=True))
            step = self.critic_lr * error / sum(x * x for x in psi)
            for j, x in enumerate(psi):
                v[j] += step * x
        return mse, (1.0 - mse / second if second > 1e-12 else 0.0)

    def learn(
        self, episodes: int, *, seed: int, callback: Callable[[Record], None] | None = None
    ) -> list[Record]:
        """Train ``episodes`` episodes; the first uses ``reset(seed)`` and the rest advance it."""
        _int("episodes", episodes)
        records = []
        for index in range(episodes):
            record = self.train_episode(seed=seed if index == 0 else None)
            records.append(record)
            if callback is not None:
                callback(record)
        return records

    def policies(self) -> dict[str, Policy]:
        """Greedy decentralised policies (they use only each agent's own observation)."""
        return {n: a.policy() for n, a in self.actors.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "ctde_trainer",
            "actors": {n: a.to_dict() for n, a in self.actors.items()},
            "critics": {n: list(w) for n, w in self.value_weights.items()},
            "critic": self.critic,
            "episodes_done": self.episodes_done,
        }


# ---------------------------------------------------------------------------- results
@dataclass(slots=True)
class MARLResult:
    """Outcome of :func:`train_marl`.

    ``tables`` maps a name to a :class:`~vietquant.tables.Table`; ``summary`` holds scalars;
    ``agents`` the JSON snapshot of each learned policy.  :meth:`payload` is the dashboard shape:

    ``{"kind": "marl", "method", "title", "summary": {...}, "tables": {name: {"columns": [...],
    "rows": [[...], ...]}}, "series": {name: {"x": column, "y": [columns]}}}``.
    """

    method: str
    config: dict[str, Any]
    tables: dict[str, Table]
    summary: dict[str, Any]
    agents: dict[str, Any]

    _SERIES = {
        "training": ("iteration", ("spread_ticks", "depth_lots", "volatility_ticks")),
        "exploitability": ("iteration", ("exploitability", "nash_conv")),
    }

    def payload(self) -> dict[str, Any]:
        tables = {
            name: {"columns": list(t.columns), "rows": [list(r.values()) for r in t.rows()]}
            for name, t in self.tables.items()
        }
        series = {}
        for name, (x, ys) in self._SERIES.items():
            if name in self.tables:
                cols = self.tables[name].columns
                series[name] = {"x": x, "y": [y for y in ys if y in cols]}
        returns = [c for c in self.tables["training"].columns if c.startswith("return:")]
        series["returns"] = {"x": "iteration", "y": returns}
        return {
            "kind": "marl",
            "method": self.method,
            "title": f"Multi-agent RL ({self.method})",
            "summary": self.summary,
            "tables": tables,
            "series": series,
        }

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready: the config, summary, tables (column-oriented) and agent snapshots."""
        return {
            "method": self.method,
            "config": self.config,
            "summary": self.summary,
            "tables": {n: t.to_dict() for n, t in self.tables.items()},
            "agents": self.agents,
        }


_CONFIG_KEYS = frozenset(
    {"market", "agents", "method", "seed", "episodes", "iterations", "eval_episodes", "options"}
)
_METHODS = ("independent", "fictitious_play", "league", "ctde")
_OPTION_KEYS = {
    "independent": frozenset(),
    "fictitious_play": frozenset(),
    "league": frozenset({"power", "floor", "rating_episodes"}),
    "ctde": frozenset(
        {"gamma", "actor_lr", "critic_lr", "entropy", "critic", "degree", "normalize"}
    ),
}


@dataclass(slots=True)
class _Seat:
    name: str
    role: str
    kind: str  # "learner" | "fixed"
    algo: str
    params: dict[str, Any]


def _parse_agents(config: Mapping[str, Any], method: str) -> list[_Seat]:
    raw = config.get("agents")
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("agents must be a non-empty mapping of seat -> {role, agent, params}")
    seats: list[_Seat] = []
    for name, spec in raw.items():
        if not isinstance(spec, Mapping) or set(spec) - {"role", "agent", "params"}:
            raise ValueError(f"agents[{name!r}] must be a mapping with role, agent, params")
        role = spec.get("role", "market_maker")
        algo = spec.get("agent", "baseline:" + _DEFAULT_BASELINE.get(str(role), "quote_touch"))
        params = spec.get("params", {})
        if not isinstance(algo, str) or not isinstance(params, Mapping):
            raise ValueError(f"agents[{name!r}]: agent must be a string and params a mapping")
        if algo == "random" or algo.startswith("baseline:"):
            kind = "fixed"
        elif method == "ctde":
            if algo != "ctde":
                raise ValueError(
                    f"agents[{name!r}]: method 'ctde' needs agent 'ctde' or a fixed one"
                )
            kind = "learner"
        else:
            agent_class(algo)  # ValueError naming the options when unknown
            kind = "learner"
        seats.append(_Seat(str(name), str(role), kind, algo, dict(params)))
    if not any(s.kind == "learner" for s in seats):
        raise ValueError("agents needs at least one learner (an Agent name or 'ctde')")
    return seats


def _fixed_policy(game: MarketGame, seat: _Seat) -> Policy:
    if seat.algo == "random":
        return _RandomPolicy(f"fixed/{seat.name}")
    name = seat.algo.removeprefix("baseline:")
    baselines = game.baselines(seat.role)
    if name not in baselines:
        raise ValueError(
            f"agents[{seat.name!r}]: unknown baseline {name!r}; use {sorted(baselines)}"
        )
    return baselines[name]


def _make_learner(game: MarketGame, seat: _Seat, seed: int) -> Agent:
    params = {"seed": seed, **seat.params}
    try:
        return make_agent(seat.algo, game.probe(seat.role), **params)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"agents[{seat.name!r}]: {exc}") from exc


def _row_quality(prefix: Mapping[str, Any], results: Sequence[EpisodeResult]) -> dict[str, Any]:
    return {**prefix, **market_quality(results)}


def train_marl(config: Mapping[str, Any]) -> MARLResult:
    """Train and evaluate multi-agent learners on the agent-based market from a JSON config.

    Keys (all validated; unknown keys raise ``ValueError``):

    * ``market``: configuration of :class:`~vietquant.rl.multiagent.MultiAgentMarketEnv`
      (``horizon_s``, ``warmup_s``, ``population``, ``fundamental``, ...);
    * ``agents``: ``{seat: {"role": "market_maker"|"trader", "agent": name, "params": {...}}}``
      where ``agent`` is a :mod:`vietquant.rl.agents` name (``q_learning``, ``linear_q``,
      ``reinforce``, ... or ``sb3:*`` with the ``[drl]`` extra) for a learner, ``"ctde"`` (method
      ``ctde``), ``"baseline:<name>"`` (see :func:`vietquant.rl.multiagent.baseline_policies`) or
      ``"random"`` for a fixed seat;
    * ``method``: ``independent`` | ``fictitious_play`` | ``league`` | ``ctde``;
    * ``iterations`` (default 5) rounds of ``episodes`` (default 20) training episodes per learner,
      ``eval_episodes`` (default 8) greedy episodes after each round, ``seed`` (default 0);
    * ``options``: method specific (``league``: ``power``, ``floor``, ``rating_episodes``;
      ``ctde``: ``gamma``, ``actor_lr``, ``critic_lr``, ``entropy``, ``critic``, ``degree``,
      ``normalize``).

    Tables of the result: ``training`` (per round: greedy return of each learner and the market
    quality), ``evaluation`` (final policies vs the baselines in each seat), ``market_quality`` and
    ``welfare`` (learned policies vs every learner idle and vs reference baselines), plus
    ``exploitability`` and ``payoff`` (fictitious play), ``league_ratings`` (league) and
    ``critic`` (ctde).  Learning is only judged against the seat's baselines: a learner that does
    not beat them has learned nothing useful.
    """
    check_keys(config, _CONFIG_KEYS)
    method = config.get("method", "independent")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {list(_METHODS)}")
    seed = config_number(config, "seed", 0, 0, 2**31 - 1, integer=True)
    episodes = config_number(config, "episodes", 20, 1, 10**7, integer=True)
    iterations = config_number(config, "iterations", 5, 1, 10**5, integer=True)
    eval_episodes = config_number(config, "eval_episodes", 8, 2, 10**5, integer=True)
    options = config.get("options", {})
    if not isinstance(options, Mapping):
        raise ValueError("options must be a mapping")
    extra = sorted(set(options) - _OPTION_KEYS[method])
    if extra:
        raise ValueError(f"unknown options {extra} for method {method!r}")
    market = config.get("market", {})
    if not isinstance(market, Mapping):
        raise ValueError("market must be a mapping")
    seats = _parse_agents(config, method)
    game = MarketGame({s.name: s.role for s in seats}, market)
    runner = _Runner(game, seats, method, seed, episodes, iterations, eval_episodes, options)
    return runner.run(dict(config))


class _Runner:
    """State and tables of one :func:`train_marl` run."""

    def __init__(
        self,
        game: MarketGame,
        seats: list[_Seat],
        method: str,
        seed: int,
        episodes: int,
        iterations: int,
        eval_episodes: int,
        options: Mapping[str, Any],
    ) -> None:
        self.game, self.seats, self.method = game, seats, method
        self.seed, self.episodes, self.iterations = seed, episodes, iterations
        self.eval_episodes, self.options = eval_episodes, dict(options)
        self.eval_seed = seed + 1_000_000
        self.learners = [s for s in seats if s.kind == "learner"]
        self.fixed = {s.name: _fixed_policy(game, s) for s in seats if s.kind == "fixed"}
        self.training: list[dict[str, Any]] = []
        self.extra: dict[str, Table] = {}
        self.summary: dict[str, Any] = {}
        self.policies: dict[str, Policy] = {}
        self.agents_json: dict[str, Any] = {}

    # ---- evaluation helpers --------------------------------------------------------------
    def _eval(self, policies: Mapping[str, Policy]) -> list[EpisodeResult]:
        return play(self.game, policies, episodes=self.eval_episodes, seed=self.eval_seed)

    def _row(self, index: int, policies: Mapping[str, Policy], **extra: Any) -> None:
        results = self._eval(policies)
        row: dict[str, Any] = {"iteration": index, "episodes": index * self.episodes}
        for s in self.learners:
            row[f"return:{s.name}"] = _mean_return(results, s.name)
        row.update(market_quality(results))
        row.update(extra)
        self.training.append(row)

    # ---- methods -------------------------------------------------------------------------
    def run(self, config: dict[str, Any]) -> MARLResult:
        getattr(self, f"_run_{self.method}")()
        return self._finish(config)

    def _agents(self) -> dict[str, Agent]:
        return {s.name: _make_learner(self.game, s, self.seed + 101 * k)
                for k, s in enumerate(self.learners)}  # fmt: skip

    def _run_independent(self) -> None:
        learners = self._agents()
        for it in range(self.iterations):
            train_independent(
                self.game, learners, episodes=self.episodes,
                seed=self.seed + 997 * it, fixed=self.fixed,
            )  # fmt: skip
            self.policies = {**self.fixed, **{n: a.policy() for n, a in learners.items()}}
            self._row(it + 1, self.policies)
        self.agents_json = {n: a.to_dict() for n, a in learners.items()}
        self.summary["episodes_per_learner"] = self.episodes * self.iterations

    def _run_fictitious_play(self) -> None:
        learners = self._agents()
        fsp = FictitiousSelfPlay(
            self.game, learners, fixed=self.fixed, seed=self.seed, episodes=self.episodes,
            eval_episodes=self.eval_episodes,
        )  # fmt: skip
        expl: list[dict[str, Any]] = []
        for it in range(self.iterations):
            record = fsp.step()
            averages = {n: fsp.average_policy(n) for n in learners}
            self.policies = {**self.fixed, **averages}
            self._row(it + 1, self.policies, exploitability=record["exploitability"])
            expl.append(
                {
                    "iteration": it + 1,
                    "exploitability": record["exploitability"],
                    "nash_conv": record["nash_conv"],
                    **{f"gain:{n}": p["gain"] for n, p in record["players"].items()},
                }
            )
        self.extra["exploitability"] = _table(expl, "exploitability")
        self.agents_json = {n: fsp.snapshots[n] for n in learners}
        self.summary["final_exploitability"] = expl[-1]["exploitability"]
        self.summary["first_exploitability"] = expl[0]["exploitability"]
        self._payoff(
            {n: fsp.population(n) for n in learners},
            {n: fsp.labels[n][1:] for n in learners},
        )

    def _run_league(self) -> None:
        learners = self._agents()
        league = League(
            self.game, learners, fixed=self.fixed, seed=self.seed, episodes=self.episodes,
            eval_episodes=self.eval_episodes,
            power=self.options.get("power", 1.0), floor=self.options.get("floor", 0.05),
        )  # fmt: skip
        for it in range(self.iterations):
            league.step()
            self.policies = {**self.fixed, **{n: a.policy() for n, a in learners.items()}}
            self._row(it + 1, self.policies)
        self.agents_json = {n: a.to_dict() for n, a in learners.items()}
        rating_episodes = int(self.options.get("rating_episodes", 4))
        tables = []
        for role in sorted(set(self.game.roles.values())):
            if sum(r == role for r in self.game.roles.values()) < 2:
                continue
            table = league.ratings(role, episodes=rating_episodes).to_table()
            tables.append(
                Table({"role": [role] * len(table), **table.to_dict()}, name="league_ratings")
            )
        if tables:
            merged: dict[str, list[object]] = {}
            for t in tables:
                for key, values in t.to_dict().items():
                    merged.setdefault(key, []).extend(values)
            self.extra["league_ratings"] = Table(merged, name="league_ratings")
            self.summary["league_top"] = merged["policy"][0]
        self.summary["pool_sizes"] = {r: len(v) for r, v in league.pool.items()}

    def _run_ctde(self) -> None:
        names = [s.name for s in self.learners]
        opts = {k: v for k, v in self.options.items()}
        trainer = CentralisedCriticTrainer(
            self.game.env, agents=names, fixed=self.fixed, seed=self.seed, **opts
        )
        r2: list[dict[str, Any]] = []
        for it in range(self.iterations):
            records = trainer.learn(self.episodes, seed=self.seed + 997 * it)
            self.policies = {**self.fixed, **trainer.policies()}
            self._row(it + 1, self.policies)
            r2.append(
                {"iteration": it + 1,
                 **{f"critic_mse:{n}": statistics.fmean(r["critic_mse"][n] for r in records)
                    for n in names}}
            )  # fmt: skip
        self.extra["critic"] = _table(r2, "critic")
        self.agents_json = {n: a.to_dict() for n, a in trainer.actors.items()}

    # ---- shared tables ---------------------------------------------------------------------
    def _payoff(
        self, populations: Mapping[str, Mapping[str, Policy]], learned: Mapping[str, Sequence[str]]
    ) -> None:
        """Empirical game of the first two learner seats: history + baselines vs the same."""
        if len(self.learners) < 2:
            return
        a, b = self.learners[0], self.learners[1]
        pops = {}
        for seat in (a, b):
            pop = dict(populations[seat.name])
            pop.update({f"baseline:{n}": p for n, p in self.game.baselines(seat.role).items()})
            pops[seat.name] = pop
        others = {s.name: self.fixed.get(s.name) or self.game.default_policy(s.name)
                  for s in self.seats if s.name not in (a.name, b.name)}  # fmt: skip
        egame = empirical_game(
            self.game, a.name, b.name, pops[a.name], pops[b.name], others=others,
            episodes=max(2, self.eval_episodes // 2), seed=self.eval_seed,
        )  # fmt: skip
        self.extra["payoff"] = egame.to_table()
        row_idx = [egame.row_names.index(n) for n in learned[a.name]]
        col_idx = [egame.col_names.index(n) for n in learned[b.name]]
        sub = [[egame.row_payoff[i][j] for j in col_idx] for i in row_idx]
        subc = [[egame.col_payoff[i][j] for j in col_idx] for i in row_idx]
        trace = fictitious_play_matrix(sub, subc, 200)
        self.summary["empirical_game_fp_exploitability"] = trace.exploitability[-1]

    def _finish(self, config: dict[str, Any]) -> MARLResult:
        game = self.game
        policies = self.policies
        results = self._eval(policies)
        evaluation: list[dict[str, Any]] = []
        for s in self.learners:
            own = [r.returns[s.name] for r in results]
            row = {
                "seat": s.name, "role": s.role, "policy": s.algo,
                "mean_return": _mean(own), "se_return": _se(own),
                "mean_pnl": _mean([r.pnl[s.name] for r in results]),
                "mean_final_inventory": _mean([r.inventory[s.name] for r in results]),
            }  # fmt: skip
            evaluation.append(row)
            for bname, bpolicy in game.baselines(s.role).items():
                alt = self._eval({**policies, s.name: bpolicy})
                values = [r.returns[s.name] for r in alt]
                paired = [a - b for a, b in zip(own, values, strict=True)]
                evaluation.append(
                    {"seat": s.name, "role": s.role, "policy": f"baseline:{bname}",
                     "mean_return": _mean(values), "se_return": _se(values),
                     "mean_pnl": _mean([r.pnl[s.name] for r in alt]),
                     "mean_final_inventory": _mean([r.inventory[s.name] for r in alt]),
                     "learned_minus_policy": _mean(paired), "paired_se": _se(paired)}
                )  # fmt: skip
        scenarios: dict[str, dict[str, Policy]] = {
            "learned": dict(policies),
            "learners_idle": {
                **policies,
                **{s.name: game.idle_policy(s.name) for s in self.learners},
            },
            "baselines": {
                **policies,
                **{s.name: game.default_policy(s.name) for s in self.learners},
            },
        }
        quality_rows, welfare_rows = [], []
        for label, pol in scenarios.items():
            runs = results if label == "learned" else self._eval(pol)
            quality_rows.append(_row_quality({"scenario": label}, runs))
            for kind, value in welfare_split(runs).items():
                welfare_rows.append({"scenario": label, "participant": kind, "mean_pnl": value})
        tables = {
            "training": _table(self.training, "training"),
            "evaluation": _table(evaluation, "evaluation"),
            "market_quality": _table(quality_rows, "market_quality"),
            "welfare": _table(welfare_rows, "welfare"),
            **self.extra,
        }
        self.summary.update(
            {
                "method": self.method,
                "learners": [s.name for s in self.learners],
                "learned_return": {r["seat"]: r["mean_return"] for r in evaluation
                                   if not r["policy"].startswith("baseline:")},
                "spread_ticks": quality_rows[0]["spread_ticks"],
            }
        )  # fmt: skip
        return MARLResult(self.method, config, tables, self.summary, self.agents_json)


def _table(rows: Sequence[Mapping[str, Any]], name: str) -> Table:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    return Table({k: [r.get(k) for r in rows] for k in keys}, name=name)
