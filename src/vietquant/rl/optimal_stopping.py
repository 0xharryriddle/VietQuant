"""American and Bermudan option exercise as an optimal-stopping problem.

Task.  The agent holds an American (or Bermudan) option on an underlying that follows
``vietquant.synth`` GBM or Heston (full-truncation Euler) dynamics under the risk-neutral drift
``rate - dividend``.  On each of ``n_dates + 1`` equally spaced dates ``t_j = j T / n_dates``
(``j = 0..n_dates``) it chooses to *continue* or *exercise*; exercise is allowed on the
dates ``j`` that are multiples of ``exercise_every`` and always at maturity (``exercise_every=1``
is American on the grid; larger values are Bermudan).  At maturity the option is exercised if
it still lives (the "continue" action is masked there), so ``never`` is the European option.

Reward.  ``exp(-rate t_j) * max(K - S_j, 0)`` (put; ``max(S_j - K, 0)`` for a call) on
the exercise date and 0 before; the episode then terminates.  The expected return of the optimal
policy is therefore the option price, and any policy's mean return is a *lower bound* on it up to
Monte Carlo error.  ``info`` reports ``spot``, ``intrinsic``, ``exercised``, ``payoff``,
``discounted_payoff``, ``step`` and (Heston) ``variance``.

Observation (causal, at the decision date): ``time_to_maturity`` (fraction left),
``moneyness`` (``S / K`` clipped to [0, 10]), ``can_exercise`` (0/1) and, for Heston, ``variance``
(clipped to [0, 4]).  Actions: ``0`` continue, ``1`` exercise; ``action_mask()`` forbids the
disallowed one.

Baselines (:func:`baseline_policies`): ``lsm`` -- the Longstaff & Schwartz (2001) regression rule
fitted on independent training paths (``vietquant.derivatives.lsm_fit``); ``binomial_boundary``
-- exercise when the spot crosses the Cox-Ross-Rubinstein tree's optimal exercise boundary
(GBM only); ``exercise_immediately`` and ``never``.  :func:`binomial_price` and
:func:`european_price` give the reference prices (GBM).

Limits.  Discrete exercise grid (prices approach the continuous-exercise American price as
``n_dates`` grows); one underlying; Heston has no analytic reference price here, only LSM.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from vietquant.derivatives.pricing import bs_price, crr_tree, lsm_fit, payoff
from vietquant.rl.core import Env
from vietquant.rl.hedging import _choice, _num
from vietquant.rl.market_making import check_keys
from vietquant.rl.spaces import Box, Discrete

_SEED_STRIDE = 1_000_003
_CONFIG_KEYS = frozenset(
    {
        "kind", "s0", "strike", "maturity", "rate", "dividend", "model", "sigma", "v0",
        "kappa", "theta", "xi", "rho", "n_dates", "exercise_every", "seed",
    }
)  # fmt: skip
_HESTON = {"v0": 0.04, "kappa": 1.5, "theta": 0.04, "xi": 0.5, "rho": -0.7}
CONTINUE, EXERCISE = 0, 1

Policy = Callable[..., Any]


class AmericanOptionEnv(Env):
    """Continue-or-exercise decisions on an American/Bermudan option; see the module docstring."""

    id: ClassVar[str] = "vietquant/AmericanOption-v0"

    def __init__(
        self,
        *,
        kind: str = "put",
        s0: float = 100.0,
        strike: float = 100.0,
        maturity: float = 1.0,
        rate: float = 0.06,
        dividend: float = 0.0,
        model: str = "gbm",
        sigma: float | None = None,
        v0: float | None = None,
        kappa: float | None = None,
        theta: float | None = None,
        xi: float | None = None,
        rho: float | None = None,
        n_dates: int = 50,
        exercise_every: int = 1,
        seed: int = 0,
    ) -> None:
        self.kind = _choice("kind", kind, ("call", "put"))
        self.s0 = _num("s0", s0, 0.0, 1e9, low_open=True)
        self.strike = _num("strike", strike, 0.0, 1e9, low_open=True)
        self.maturity = _num("maturity", maturity, 0.0, 100.0, low_open=True)
        self.rate = _num("rate", rate, -1.0, 1.0)
        self.dividend = _num("dividend", dividend, 0.0, 1.0)
        self.model = _choice("model", model, ("gbm", "heston"))
        self.n_dates = _num("n_dates", n_dates, 1, 100_000, integer=True)
        self.exercise_every = _num("exercise_every", exercise_every, 1, self.n_dates, integer=True)
        seed = _num("seed", seed, 0, 2**32 - 1, integer=True)
        given = {"v0": v0, "kappa": kappa, "theta": theta, "xi": xi, "rho": rho}
        if self.model == "heston":
            if sigma is not None:
                raise ValueError("sigma does not apply to model='heston' (use v0/theta)")
            h = {k: given[k] if given[k] is not None else _HESTON[k] for k in _HESTON}
            self.v0 = _num("v0", h["v0"], 0.0, 100.0)
            self.kappa = _num("kappa", h["kappa"], 0.0, 1e3, low_open=True)
            self.theta = _num("theta", h["theta"], 0.0, 100.0, low_open=True)
            self.xi = _num("xi", h["xi"], 0.0, 100.0)
            self.rho = _num("rho", h["rho"], -1.0, 1.0)
            self.sigma = math.sqrt(self.theta)
        else:
            for name, value in given.items():
                if value is not None:
                    raise ValueError(f"{name} only applies to model='heston'")
            self.sigma = _num("sigma", 0.2 if sigma is None else sigma, 0.0, 10.0, low_open=True)
        self.dt = self.maturity / self.n_dates
        self.exercise_dates = tuple(
            j for j in range(self.n_dates + 1) if j % self.exercise_every == 0 or j == self.n_dates
        )
        self._allowed = frozenset(self.exercise_dates)

        names = ["time_to_maturity", "moneyness", "can_exercise"]
        high = [1.0, 10.0, 1.0]
        if self.model == "heston":
            names.append("variance")
            high.append(4.0)
        self.observation_names = tuple(names)
        self.observation_space = Box((0.0,) * len(names), tuple(high))
        self.action_space = Discrete(2)
        self.action_names = ("continue", "exercise")

        self._base_seed = seed
        self._episode = 0
        self._path: list[float] = []
        self._var: list[float] = []
        self._i = 0
        self._done = True

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> AmericanOptionEnv:
        """Build from a JSON-ready mapping; every key is optional.

        ``kind`` (``"put"``), ``s0`` / ``strike`` (100), ``maturity`` (years, 1), ``rate``
        (0.06), ``dividend`` (0), ``model`` (``"gbm"`` | ``"heston"``), ``sigma`` (0.2; GBM),
        Heston ``v0 kappa theta xi rho``, ``n_dates`` (50 steps), ``exercise_every`` (1 =
        American; ``k`` = Bermudan on every ``k``-th date) and ``seed``.  Unknown keys and
        invalid values raise ``ValueError``.
        """
        check_keys(config, _CONFIG_KEYS)
        return cls(**dict(config))

    # ------------------------------------------------------------------ helpers
    def simulate(
        self, n_paths: int, rng: random.Random
    ) -> tuple[list[list[float]], list[list[float]] | None]:
        """``n_paths`` independent price (and variance) paths of the env's model."""
        from vietquant.synth import gbm_paths, heston_paths

        drift = self.rate - self.dividend
        if self.model == "gbm":
            return gbm_paths(self.s0, drift, self.sigma, self.dt, self.n_dates, n_paths, rng), None
        prices, variances = heston_paths(
            self.s0, self.v0, self.kappa, self.theta, self.xi, self.rho, drift,
            self.dt, self.n_dates, n_paths, rng,
        )  # fmt: skip
        return prices, variances

    def _intrinsic(self, spot: float) -> float:
        return payoff(self.kind, spot, self.strike)  # type: ignore[arg-type]

    def _observation(self) -> tuple[float, ...]:
        obs = [
            1.0 - self._i / self.n_dates,
            min(max(self._path[self._i] / self.strike, 0.0), 10.0),
            1.0 if self._i in self._allowed else 0.0,
        ]
        if self._var:
            obs.append(min(max(self._var[self._i], 0.0), 4.0))
        return tuple(float(x) for x in obs)

    def action_mask(self) -> tuple[bool, ...] | None:
        if self._done:
            return None
        return (self._i != self.n_dates, self._i in self._allowed)

    # ------------------------------------------------------------------ API
    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[tuple[float, ...], dict[str, Any]]:
        if options:
            raise ValueError("reset options are not supported")
        if seed is not None:
            self._base_seed = _num("seed", seed, -(2**63), 2**63, integer=True)
            self._episode = 0
        elif self._path:
            self._episode += 1
        rng = random.Random(self._base_seed * _SEED_STRIDE + self._episode)
        prices, variances = self.simulate(1, rng)
        self._path = prices[0]
        self._var = variances[0] if variances else []
        self._i = 0
        self._done = False
        return self._observation(), {"spot": self._path[0], "step": 0}

    def step(self, action: Any) -> tuple[tuple[float, ...], float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("episode finished; call reset()")
        if not self.action_space.contains(action):
            raise ValueError("action must be 0 (continue) or 1 (exercise)")
        mask = self.action_mask()
        assert mask is not None
        if not mask[action]:
            raise ValueError(
                f"action {self.action_names[action]!r} is not allowed at date {self._i}"
            )
        i = self._i
        spot = self._path[i]
        exercise = action == EXERCISE
        intrinsic = self._intrinsic(spot)
        info: dict[str, Any] = {
            "step": i,
            "time": i * self.dt,
            "spot": spot,
            "intrinsic": intrinsic,
            "exercised": exercise,
            "payoff": intrinsic if exercise else 0.0,
            "discounted_payoff": 0.0,
        }
        if self._var:
            info["variance"] = self._var[i]
        reward = 0.0
        if exercise:
            reward = math.exp(-self.rate * i * self.dt) * intrinsic
            info["discounted_payoff"] = reward
            self._done = True
        else:
            self._i = i + 1
        return self._observation(), float(reward), self._done, False, info


# ---------------------------------------------------------------------------------- references
def _require_gbm(env: AmericanOptionEnv, what: str) -> None:
    if env.model != "gbm":
        raise ValueError(f"{what} needs model='gbm'")


def european_price(env: AmericanOptionEnv) -> float:
    """Black-Scholes price of the same option held to maturity (GBM)."""
    _require_gbm(env, "european_price")
    return bs_price(
        env.s0,
        env.strike,
        env.maturity,
        env.rate,
        env.sigma,
        env.dividend,
        env.kind,  # type: ignore[arg-type]
    )


def binomial_price(env: AmericanOptionEnv, *, steps_per_date: int = 10) -> float:
    """CRR price of the env's option on a tree of ``n_dates * steps_per_date`` steps."""
    return _tree(env, steps_per_date).price


def _tree(env: AmericanOptionEnv, steps_per_date: int) -> Any:
    _require_gbm(env, "the binomial reference")
    m = _num("steps_per_date", steps_per_date, 1, 10_000, integer=True)
    return crr_tree(
        env.s0, env.strike, env.maturity, env.rate, env.sigma, env.dividend, env.kind,  # type: ignore[arg-type]
        steps=env.n_dates * m, style="bermudan",
        exercise_steps=[j * m for j in env.exercise_dates],
    )  # fmt: skip


def _step_of(env: AmericanOptionEnv, observation: Sequence[float]) -> int:
    return round((1.0 - observation[0]) * env.n_dates)


def baseline_policies(
    env: AmericanOptionEnv,
    *,
    n_train: int = 4000,
    degree: int = 3,
    steps_per_date: int = 10,
    seed: int = 12345,
) -> dict[str, Policy]:
    """Reference exercise rules for ``env`` as ``policy(observation, info=None) -> 0 | 1``.

    ``lsm`` is fitted once here on ``n_train`` training paths drawn from ``seed`` (independent of
    any evaluation seed >= 0 used with ``env.reset``, which draw from the env's own stream).
    ``binomial_boundary`` exists for GBM only.
    """
    if not isinstance(env, AmericanOptionEnv):
        raise ValueError("baseline_policies needs an AmericanOptionEnv")
    n_train = _num("n_train", n_train, 10, 10**7, integer=True)
    paths, variances = env.simulate(n_train, random.Random(seed))
    model = lsm_fit(
        paths, env.strike, env.rate, env.dt, env.kind,  # type: ignore[arg-type]
        degree=degree, exercise_steps=env.exercise_dates, variances=variances,
    )  # fmt: skip

    def decide(allowed: bool, wanted: bool) -> int:
        return EXERCISE if allowed and wanted else CONTINUE

    def lsm(observation: Sequence[float], info: Any = None) -> int:
        step = _step_of(env, observation)
        spot = observation[1] * env.strike
        variance = observation[3] if env.model == "heston" else None
        return decide(
            observation[2] > 0.5 or step == env.n_dates,
            model.should_exercise(step, spot, variance),
        )

    def exercise_immediately(observation: Sequence[float], info: Any = None) -> int:
        return decide(observation[2] > 0.5, True)

    def never(observation: Sequence[float], info: Any = None) -> int:
        return CONTINUE if _step_of(env, observation) < env.n_dates else EXERCISE

    out: dict[str, Policy] = {
        "lsm": lsm,
        "exercise_immediately": exercise_immediately,
        "never": never,
    }
    if env.model == "gbm":
        boundary = _tree(env, steps_per_date).boundary
        m = steps_per_date

        def binomial_boundary(observation: Sequence[float], info: Any = None) -> int:
            step = _step_of(env, observation)
            if step == env.n_dates:
                return EXERCISE
            level = boundary[step * m]
            if observation[2] < 0.5 or level is None:
                return CONTINUE
            spot = observation[1] * env.strike
            return decide(True, spot <= level if env.kind == "put" else spot >= level)

        out["binomial_boundary"] = binomial_boundary
    return out
