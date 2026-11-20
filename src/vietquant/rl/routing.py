"""Smart order routing: send child orders to the venue that executes them most cheaply.

**Model.**  A parent order is worked as ``n_orders`` child orders of ``child_size`` units, one
per step.  There are ``K`` venues, each with

* ``fee_bps`` (negative = maker rebate) and ``latency_ms``, both public;
* a *hidden* ``fill_prob`` (the chance that the slice finds hidden liquidity), ``adverse_bps``
  (the price moves against a filled slice by this much: adverse selection) and a visible
  ``depth`` (units that can fill at once) with ``impact_bps`` charged on the filled fraction of
  the depth.

A slice of size ``s`` sent to venue ``v`` fills ``min(s, depth)`` with probability
``p_eff = fill_prob * exp(-latency_ms / latency_decay_ms)`` (slow venues lose the liquidity
they advertised) and otherwise not at all.  Per unit filled it costs ``fee + adverse + impact *
filled / depth`` basis points plus zero-mean latency noise ``latency_noise * sqrt(latency_ms) *
z``; every unit not filled costs ``miss_penalty_bps`` (the opportunity cost of chasing the
price afterwards).  The hidden ``fill_prob`` (logit scale) and ``adverse_bps`` (log scale) of
every venue follow random walks with step ``drift``, so the best venue changes over an episode:
the problem is a non-stationary contextual bandit.

* **Action.**  ``actions="venue"``: an index ``0 .. K-1``.  ``actions="split"``: weights in
  ``[0, 1]^K``, normalised to shares of the child order (all zeros sends nothing).
* **Reward.**  ``-cost`` in basis points of the child notional, ``cost = sum(units * bps) /
  child_size`` over fees, adverse selection, impact, latency noise and missed units.
* **Observation.**  Per venue ``fee_bps``, ``latency_ms`` and the agent's own running
  estimates ``est_fill`` (EWMA of "did my slice fill") and ``est_cost`` (EWMA of the realised
  per-unit cost of fills), updated only for venues it actually used; plus ``time_left``.  The
  hidden parameters never appear in observations *or* ``info``.
* **Info.**  Cost components in bps of the child notional (``fee_cost``, ``adverse_cost``,
  ``impact_cost``, ``latency_cost``, ``miss_cost``; they sum to ``cost_bps``), ``filled``,
  ``missed``, ``expected_cost_bps`` of the chosen action under the true parameters,
  ``oracle_cost_bps`` of the best action, ``regret_step`` (their difference, pseudo-regret
  without sampling noise) and cumulative ``regret``.

**Baselines** (``baseline_policies(env)``): ``cheapest_fee`` (lowest fee, the naive rule),
``round_robin``, ``greedy`` (uses only the observation: lowest ``est_fill * est_cost +
(1 - est_fill) * miss``), ``oracle`` (reads the true parameters; the best single venue, or an
approximate 200-step greedy water-filling split which is also compared with each single venue)
and ``uniform`` in split mode.  The oracle's ``regret`` is zero by construction in venue mode.

Config keys (``OrderRoutingEnv.from_config``): ``venues`` (list of mappings with ``name``,
``fee_bps``, ``latency_ms``, ``fill_prob``, ``adverse_bps``, ``depth``, ``impact_bps``),
``n_orders``, ``child_size``, ``miss_penalty_bps``, ``drift``, ``latency_decay_ms``,
``latency_noise``, ``est_rate``, ``actions``, ``seed``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from vietquant.rl.core import Action, Env, Info, Observation, StepResult
from vietquant.rl.spaces import Box, Discrete

_SEED_STRIDE = 1_000_003
_MAX_VENUES = 16
_COST_CLIP = (-100.0, 1000.0)
_WATERFILL_STEPS = 200
_CONFIG_KEYS = frozenset(
    {
        "venues",
        "n_orders",
        "child_size",
        "miss_penalty_bps",
        "drift",
        "latency_decay_ms",
        "latency_noise",
        "est_rate",
        "actions",
        "seed",
    }
)
_VENUE_KEYS = frozenset(
    {"name", "fee_bps", "latency_ms", "fill_prob", "adverse_bps", "depth", "impact_bps"}
)
DEFAULT_VENUES: tuple[dict[str, Any], ...] = (
    {
        "name": "lit",
        "fee_bps": 0.30,
        "latency_ms": 1.0,
        "fill_prob": 0.95,
        "adverse_bps": 0.8,
        "depth": 3.0,
        "impact_bps": 2.0,
    },
    {
        "name": "maker_rebate",
        "fee_bps": -0.20,
        "latency_ms": 2.0,
        "fill_prob": 0.60,
        "adverse_bps": 2.0,
        "depth": 2.0,
        "impact_bps": 1.0,
    },
    {
        "name": "dark",
        "fee_bps": 0.10,
        "latency_ms": 5.0,
        "fill_prob": 0.35,
        "adverse_bps": 0.2,
        "depth": 4.0,
        "impact_bps": 0.5,
    },
    {
        "name": "alt_lit",
        "fee_bps": 0.00,
        "latency_ms": 3.0,
        "fill_prob": 0.80,
        "adverse_bps": 1.2,
        "depth": 2.5,
        "impact_bps": 1.5,
    },
)


def _number(
    name: str, value: object, low: float, high: float = math.inf, *, open_low: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or (number <= low if open_low else number < low) or number > high:
        raise ValueError(f"{name} must be a number {'>' if open_low else '>='} {low} and <= {high}")
    return number


class _Venue:
    """Mutable hidden state of one venue plus its public fields."""

    __slots__ = ("adverse", "depth", "fee", "impact", "latency", "logit", "name", "p0", "a0")

    def __init__(self, spec: Mapping[str, Any], index: int) -> None:
        if not isinstance(spec, Mapping):
            raise ValueError(f"venues[{index}] must be a mapping")
        unknown = sorted(set(spec) - _VENUE_KEYS)
        if unknown:
            raise ValueError(f"venues[{index}]: unknown keys {unknown}")
        where = f"venues[{index}]"
        self.name = str(spec.get("name", f"venue{index}"))
        self.fee = _number(f"{where}.fee_bps", spec.get("fee_bps", 0.0), -50.0, 50.0)
        self.latency = _number(f"{where}.latency_ms", spec.get("latency_ms", 1.0), 0.0, 1e4)
        fill = _number(f"{where}.fill_prob", spec.get("fill_prob", 0.8), 0.0, 1.0, open_low=True)
        if fill >= 1.0:
            fill = 1.0 - 1e-9
        self.p0 = fill
        self.a0 = _number(f"{where}.adverse_bps", spec.get("adverse_bps", 1.0), 0.0, 1e3)
        self.depth = _number(f"{where}.depth", spec.get("depth", 1.0), 0.0, 1e9, open_low=True)
        self.impact = _number(f"{where}.impact_bps", spec.get("impact_bps", 0.0), 0.0, 1e3)
        self.reset()

    def reset(self) -> None:
        self.logit = math.log(self.p0 / (1.0 - self.p0))
        self.adverse = self.a0


class OrderRoutingEnv(Env):
    """Route child orders across venues with drifting hidden quality; see the module doc."""

    id: ClassVar[str] = "vietquant/OrderRouting-v0"

    def __init__(
        self,
        *,
        venues: Sequence[Mapping[str, Any]] = DEFAULT_VENUES,
        n_orders: int = 50,
        child_size: float = 4.0,
        miss_penalty_bps: float = 3.0,
        drift: float = 0.05,
        latency_decay_ms: float = 20.0,
        latency_noise: float = 0.05,
        est_rate: float = 0.2,
        actions: str = "venue",
        seed: int = 0,
    ) -> None:
        if not isinstance(venues, Sequence) or isinstance(venues, str):
            raise ValueError("venues must be a list of mappings")
        if not 2 <= len(venues) <= _MAX_VENUES:
            raise ValueError(f"venues must hold between 2 and {_MAX_VENUES} entries")
        self._venues = [_Venue(spec, i) for i, spec in enumerate(venues)]
        names = [v.name for v in self._venues]
        if len(set(names)) != len(names):
            raise ValueError("venues must have unique names")
        self.k = len(self._venues)
        if (
            isinstance(n_orders, bool)
            or not isinstance(n_orders, int)
            or not 1 <= n_orders <= 10**6
        ):
            raise ValueError("n_orders must be an integer in [1, 1000000]")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        self.n_orders = n_orders
        self.child_size = _number("child_size", child_size, 0.0, 1e9, open_low=True)
        self.miss_penalty = _number("miss_penalty_bps", miss_penalty_bps, 0.0, 1e3)
        self.drift = _number("drift", drift, 0.0, 2.0)
        self.latency_decay = _number("latency_decay_ms", latency_decay_ms, 0.0, 1e9, open_low=True)
        self.latency_noise = _number("latency_noise", latency_noise, 0.0, 10.0)
        self.est_rate = _number("est_rate", est_rate, 0.0, 1.0, open_low=True)
        if actions not in ("venue", "split"):
            raise ValueError("actions must be 'venue' or 'split'")
        self.actions = actions
        self.seed = seed
        names_obs: list[str] = []
        for v in self._venues:
            names_obs += [f"{v.name}_fee_bps", f"{v.name}_latency_ms"]
            names_obs += [f"{v.name}_est_fill", f"{v.name}_est_cost"]
        names_obs.append("time_left")
        self.observation_names = tuple(names_obs)
        low, high = [], []
        for _ in self._venues:
            low += [-50.0, 0.0, 0.0, _COST_CLIP[0]]
            high += [50.0, 1e4, 1.0, _COST_CLIP[1]]
        self.observation_space = Box(tuple([*low, 0.0]), tuple([*high, 1.0]))
        if actions == "venue":
            self.action_space: Discrete | Box = Discrete(self.k)
            self.action_names = tuple(names)
        else:
            self.action_space = Box.uniform(0.0, 1.0, self.k)
            self.action_names = tuple(f"w_{n}" for n in names)
        self._seed = seed
        self._episode = 0
        self._rng = random.Random(0)
        self._t = n_orders
        self._est_fill = [0.5] * self.k
        self._est_cost = [v.fee for v in self._venues]
        self._regret = 0.0
        self._cost = 0.0

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> OrderRoutingEnv:
        """Build from a JSON-ready mapping; unknown keys and invalid values raise ``ValueError``."""
        if not isinstance(config, Mapping):
            raise ValueError("config must be a mapping")
        unknown = sorted(set(config) - _CONFIG_KEYS)
        if unknown:
            raise ValueError(f"unknown config keys {unknown}; allowed: {sorted(_CONFIG_KEYS)}")
        return cls(**dict(config))

    # -- hidden state (for baselines and analysis) -----------------------------------
    def fill_probability(self, index: int) -> float:
        """True current ``p_eff`` (latency-adjusted fill probability) of venue ``index``."""
        v = self._venues[index]
        p = 1.0 / (1.0 + math.exp(-v.logit))
        return p * math.exp(-v.latency / self.latency_decay)

    def venue_state(self) -> list[dict[str, float | str]]:
        """True current parameters of every venue (hidden from the agent)."""
        return [
            {
                "name": v.name,
                "fee_bps": v.fee,
                "latency_ms": v.latency,
                "fill_prob": 1.0 / (1.0 + math.exp(-v.logit)),
                "effective_fill_prob": self.fill_probability(i),
                "adverse_bps": v.adverse,
                "depth": v.depth,
                "impact_bps": v.impact,
            }
            for i, v in enumerate(self._venues)
        ]

    def expected_slice_cost(self, index: int, size: float) -> float:
        """Expected cost (bps x units) of sending ``size`` units to venue ``index`` now."""
        if size <= 0.0:
            return 0.0
        v = self._venues[index]
        p = self.fill_probability(index)
        f = min(size, v.depth)
        fill_cost = f * (v.fee + v.adverse + v.impact * f / v.depth)
        return p * fill_cost + self.miss_penalty * (size - p * f)

    def expected_cost_bps(self, sizes: Sequence[float]) -> float:
        """Expected per-unit cost (bps of the child notional) of a split of the child order."""
        total = sum(self.expected_slice_cost(i, s) for i, s in enumerate(sizes))
        total += self.miss_penalty * max(self.child_size - sum(sizes), 0.0)
        return total / self.child_size

    def oracle_sizes(self) -> list[float]:
        """Best split under the true current parameters (single venue or 200-step water-filling)."""
        best: list[float] | None = None
        best_cost = math.inf
        for i in range(self.k):
            sizes = [0.0] * self.k
            sizes[i] = self.child_size
            cost = self.expected_cost_bps(sizes)
            if cost < best_cost:
                best, best_cost = sizes, cost
        if self.actions == "venue":
            assert best is not None
            return best
        chunk = self.child_size / _WATERFILL_STEPS
        sizes = [0.0] * self.k
        for _ in range(_WATERFILL_STEPS):
            marginal = [
                self.expected_slice_cost(i, sizes[i] + chunk)
                - self.expected_slice_cost(i, sizes[i])
                for i in range(self.k)
            ]
            i = min(range(self.k), key=marginal.__getitem__)
            if marginal[i] >= self.miss_penalty * chunk:
                break  # leaving the rest unsent is cheaper than any slice
            sizes[i] += chunk
        if self.expected_cost_bps(sizes) < best_cost:
            return sizes
        assert best is not None
        return best

    # -- Env API ----------------------------------------------------------------------
    def _observe(self) -> Observation:
        out: list[float] = []
        for i, v in enumerate(self._venues):
            cost = min(max(self._est_cost[i], _COST_CLIP[0]), _COST_CLIP[1])
            out += [v.fee, v.latency, self._est_fill[i], cost]
        out.append((self.n_orders - self._t) / self.n_orders)
        return tuple(float(x) for x in out)

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        if seed is not None:
            self._seed, self._episode = seed, 0
        self._rng = random.Random(self._seed * _SEED_STRIDE + self._episode)
        self._episode += 1
        for v in self._venues:
            v.reset()
        self._t = 0
        self._est_fill = [0.5] * self.k
        self._est_cost = [v.fee for v in self._venues]
        self._regret = self._cost = 0.0
        return self._observe(), {"step": 0}

    def _sizes(self, action: Action) -> list[float]:
        if isinstance(self.action_space, Discrete):
            if not self.action_space.contains(action):
                raise ValueError(f"action must be an int in [0, {self.k - 1}]")
            sizes = [0.0] * self.k
            sizes[action] = self.child_size  # type: ignore[index]
            return sizes
        if not isinstance(action, Sequence) or len(action) != self.k:
            raise ValueError(f"action must be a sequence of {self.k} weights")
        weights = []
        for w in action:
            if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w):
                raise ValueError("weights must be finite numbers")
            weights.append(min(max(float(w), 0.0), 1.0))
        total = sum(weights)
        if total == 0.0:
            return [0.0] * self.k
        return [self.child_size * w / total for w in weights]

    def step(self, action: Action) -> StepResult:
        if self._t >= self.n_orders:
            raise RuntimeError("episode is over; call reset()")
        sizes = self._sizes(action)
        expected = self.expected_cost_bps(sizes)
        oracle = self.expected_cost_bps(self.oracle_sizes())
        fee_c = adv_c = imp_c = lat_c = 0.0
        filled_total = 0.0
        rate = self.est_rate
        for i, size in enumerate(sizes):
            if size <= 0.0:
                continue
            v = self._venues[i]
            hit = self._rng.random() < self.fill_probability(i)
            noise = self._rng.gauss(0.0, 1.0)
            filled = min(size, v.depth) if hit else 0.0
            self._est_fill[i] += rate * ((1.0 if hit else 0.0) - self._est_fill[i])
            if filled > 0.0:
                impact = v.impact * filled / v.depth
                lat = self.latency_noise * math.sqrt(v.latency) * noise
                fee_c += filled * v.fee
                adv_c += filled * v.adverse
                imp_c += filled * impact
                lat_c += filled * lat
                filled_total += filled
                realised = v.fee + v.adverse + impact + lat
                self._est_cost[i] += rate * (realised - self._est_cost[i])
        missed = self.child_size - filled_total
        miss_c = self.miss_penalty * missed
        scale = 1.0 / self.child_size
        fee_c, adv_c, imp_c, lat_c, miss_c = (
            x * scale for x in (fee_c, adv_c, imp_c, lat_c, miss_c)
        )
        cost = fee_c + adv_c + imp_c + lat_c + miss_c
        self._cost += cost
        self._regret += expected - oracle
        for v in self._venues:  # the hidden quality of every venue drifts
            if self.drift > 0.0:
                v.logit += self.drift * self._rng.gauss(0.0, 1.0)
                v.logit = min(max(v.logit, -4.0), 4.0)
                v.adverse = min(
                    max(v.adverse * math.exp(self.drift * self._rng.gauss(0.0, 1.0)), 0.01), 50.0
                )
        self._t += 1
        done = self._t >= self.n_orders
        info: Info = {
            "step": self._t,
            "cost_bps": cost,
            "fee_cost": fee_c,
            "adverse_cost": adv_c,
            "impact_cost": imp_c,
            "latency_cost": lat_c,
            "miss_cost": miss_c,
            "filled": filled_total,
            "missed": missed,
            "expected_cost_bps": expected,
            "oracle_cost_bps": oracle,
            "regret_step": expected - oracle,
            "regret": self._regret,
            "total_cost_bps": self._cost,
        }
        return self._observe(), float(-cost), done, False, info


def baseline_policies(env: OrderRoutingEnv) -> dict[str, Any]:
    """``cheapest_fee``, ``round_robin``, ``greedy`` (observation only), ``oracle`` (true
    parameters) and, in split mode, ``uniform``; ``policy(observation, info=None)`` callables."""
    k, n = env.k, env.n_orders
    split = env.actions == "split"

    def pick(index: int) -> Any:
        if not split:
            return index
        return tuple(1.0 if i == index else 0.0 for i in range(k))

    def cheapest_fee(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
        fees = [observation[4 * i] for i in range(k)]
        return pick(min(range(k), key=fees.__getitem__))

    def round_robin(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
        step = n - round(observation[-1] * n)
        return pick(step % k)

    def greedy(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
        scores = []
        for i in range(k):
            fill, cost = observation[4 * i + 2], observation[4 * i + 3]
            scores.append(fill * cost + (1.0 - fill) * env.miss_penalty)
        return pick(min(range(k), key=scores.__getitem__))

    def oracle(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
        sizes = env.oracle_sizes()
        if not split:
            return max(range(k), key=sizes.__getitem__)
        return tuple(s / env.child_size for s in sizes)

    out: dict[str, Any] = {
        "cheapest_fee": cheapest_fee,
        "round_robin": round_robin,
        "greedy": greedy,
        "oracle": oracle,
    }
    if split:
        out["uniform"] = lambda observation, info=None: (1.0,) * k
    return out


__all__ = ["DEFAULT_VENUES", "OrderRoutingEnv", "baseline_policies"]
