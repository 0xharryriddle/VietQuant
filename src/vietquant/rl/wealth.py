"""Wealth-management environment: Merton consumption-investment and goal-based investing.

An investor with wealth ``W`` allocates between one risky asset and a risk-free asset (rate
``r``) over ``horizon`` years, in ``steps_per_year`` decisions per year
(``dt = 1 / steps_per_year``).
The risky asset is a geometric Brownian motion drawn with :func:`vietquant.synth.gbm_paths`
(``dS / S = mu dt + sigma dW``; ``mu`` is the *total* expected return), or, with ``regimes``, a
Markov regime-switching model (Hamilton 1989) via :func:`vietquant.synth.regime_switching_returns`
whose regime is hidden from the agent.  This is the setting of Merton (1969, 1971) and, for the
goal mode, of Browne (1999) and goal-based wealth management (Das, Ostrov, Radhakrishnan and
Srivastav, 2018).

Timeline.  At step ``k`` the agent sees the observation, picks the action, consumes (if enabled)
at the start of the period, invests the rest, and the period's return is then realised::

    C_k      = min(rate_k * W_k * dt, W_k)                  consumed amount, flow c_k = C_k / dt
    W_{k+1}  = (W_k - C_k) * ((1 - f_k) e^{r dt} + f_k e^{R_k})     R_k = log S_{k+1}/S_k

with leverage borrowed at ``r`` (``f > 1``) and shorting paying ``r`` (``f < 0``).  Wealth that
reaches zero (possible only with leverage or shorting) ends the episode (``terminated``) and is
evaluated at a tiny floor (``1e-6`` of initial wealth).

Actions (continuous, clipped to the box): ``risky_fraction`` in ``[0, max_leverage]`` (or
``[-max_leverage, max_leverage]`` with ``allow_short``) and, when ``consume`` is on,
``consumption_rate`` in ``[0, max_consumption_rate]`` (fraction of wealth per year).

Observation: ``time_remaining`` (1 -> 0), ``wealth_ratio`` (``W / W_0``, clipped to [0, 100]) and
``last_return`` (previous period's log return of the risky asset, clipped to +-1; 0 at the
start).  The expected return, volatility and regime are *not* observed: a learner has to infer
them from experience, an analytic policy receives them through :func:`baseline_policies`.

Rewards (``u(x) = x^{1-gamma} / (1-gamma)``, ``log x`` for ``gamma = 1``):

* ``mode="utility"``: ``reward_k = e^{-rho t_k} u(c_k) dt`` for the consumption flow when
  ``consume`` is on (``c`` floored at ``1e-4 W_0`` per year so that the utility is finite), and
  at the end ``bequest * e^{-rho T} u(W_T)``.  The episode return is the discounted CRRA
  expected-utility objective of Merton (1971).
* ``mode="goal"``: ``1`` at the end if ``W_T >= target * W_0``, else ``0``.  The mean return is
  the probability of reaching the goal.

``info`` reports ``wealth``, ``consumption`` (amount), ``consumption_rate``, ``fraction``,
``risky_return`` (log), ``regime`` (index of the period that just ended, -1 without regimes),
``flow_utility``, ``bequest_utility``, ``discount``, ``goal_reached`` and ``ruined``; the
reward is ``flow_utility + bequest_utility`` (utility mode) or ``goal_reached`` at the end.

Reference solutions (GBM case, no regimes):

* :func:`merton_fraction` ``(mu - r) / (gamma sigma^2)`` is optimal for every horizon.
* :func:`merton_consumption_rate` gives the finite-horizon optimal consumption rate
  ``1 / k(t)`` with ``k' = nu k - 1``, ``k(T) = bequest^{1/gamma}``,
  ``nu = (rho - (1-gamma) m) / gamma``, ``m = r + (mu-r)^2 / (2 gamma sigma^2)``
  (Merton 1971; Bodie, Merton and Samuelson 1992).
* :meth:`WealthEnv.expected_utility` is the exact expected terminal utility of a
  constant-mix policy with the env's discrete rebalancing (``consume=False``), so the
  Merton policy can be checked against the exact objective.
* :func:`goal_probability` / :func:`goal_fraction` are Browne's (1999) value and optimal
  risky amount for maximising the probability of reaching the goal (needs leverage;
  continuous-time, so discrete rebalancing is slightly sub-optimal).

Limits: no taxes, trading costs, labour income or inflation; a single risky asset; consumption
is taken at the start of each period (an ``O(dt)`` discretisation error against continuous-time
formulas); with regimes the baselines use the stationary mixture's moments, which is only a
heuristic.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from vietquant.rl.core import Action, Env, Info, Observation, StepResult
from vietquant.rl.spaces import Box
from vietquant.rl.trading import check_flag, check_int, check_keys, check_number

_CONFIG_KEYS = {
    "mu",
    "sigma",
    "r",
    "gamma",
    "horizon",
    "steps_per_year",
    "initial_wealth",
    "mode",
    "consume",
    "rho",
    "bequest",
    "max_consumption_rate",
    "max_leverage",
    "allow_short",
    "target",
    "regimes",
    "seed",
}
_REGIME_KEYS = {"mus", "sigmas", "transition"}
_SEED_STRIDE = 1_000_003
_WEALTH_FLOOR = 1e-6
_FLOW_FLOOR = 1e-4
OBSERVATION_NAMES = ("time_remaining", "wealth_ratio", "last_return")

Policy = Callable[..., Action]


# ------------------------------------------------------------------ closed forms


def utility(x: float, gamma: float) -> float:
    """CRRA utility ``x^{1-gamma}/(1-gamma)`` (``log x`` when ``gamma == 1``), ``x > 0``."""
    return math.log(x) if gamma == 1.0 else x ** (1.0 - gamma) / (1.0 - gamma)


def merton_fraction(mu: float, r: float, sigma: float, gamma: float) -> float:
    """Merton's optimal risky fraction ``(mu - r) / (gamma sigma^2)`` (Merton 1969)."""
    if sigma <= 0.0 or gamma <= 0.0:
        raise ValueError("sigma and gamma must be positive")
    return (mu - r) / (gamma * sigma * sigma)


def merton_consumption_rate(
    time_left: float,
    mu: float,
    r: float,
    sigma: float,
    gamma: float,
    rho: float,
    bequest: float = 1.0,
) -> float:
    """Optimal consumption as a fraction of wealth per year, ``1 / k(time_left)``.

    Finite-horizon CRRA consumption-investment with discount ``rho`` and bequest weight
    ``bequest`` (Merton 1971).  ``math.inf`` where ``k`` vanishes (``bequest = 0`` at ``T``).
    """
    m = r + (mu - r) ** 2 / (2.0 * gamma * sigma * sigma)
    nu = (rho - (1.0 - gamma) * m) / gamma
    k_end = bequest ** (1.0 / gamma)
    if abs(nu) < 1e-10:
        k = k_end + time_left
    else:
        k = 1.0 / nu + (k_end - 1.0 / nu) * math.exp(-nu * time_left)
    return math.inf if k <= 1e-12 else 1.0 / k


def _normal_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _normal_ppf(p: float) -> float:
    """Inverse standard normal CDF by bisection (accurate to ~1e-15)."""
    p = min(max(p, 1e-300), 1.0 - 1e-16)
    lo, hi = -40.0, 40.0
    for _ in range(100):  # bisection is plenty: tails are hit at |x| < 38
        mid = 0.5 * (lo + hi)
        if _normal_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def goal_probability(
    wealth: float, target: float, time_left: float, mu: float, r: float, sigma: float
) -> float:
    """Browne's (1999) maximal probability of reaching ``target`` by the horizon.

    ``Phi(Phi^{-1}(W / b) + |theta| sqrt(tau))`` with ``b = target e^{-r tau}`` the discounted
    target, ``theta = (mu - r) / sigma``, ``tau`` the time left; 1 once ``W >= b``.
    Requires unlimited leverage and, when ``mu < r``, short selling: the optimal bet is then
    short (:func:`goal_fraction`), so only the size of ``theta`` matters.
    """
    b = target * math.exp(-r * time_left)
    if wealth >= b:
        return 1.0
    if wealth <= 0.0:
        return 0.0
    theta = abs(mu - r) / sigma
    return _normal_cdf(_normal_ppf(wealth / b) + theta * math.sqrt(time_left))


def goal_fraction(
    wealth: float, target: float, time_left: float, mu: float, r: float, sigma: float
) -> float:
    """Browne's optimal risky *fraction* of wealth for the goal-reaching problem.

    The optimal risky amount is ``sign(mu - r) b phi(z) / (sigma sqrt(tau))`` with
    ``z = Phi^{-1}(W / b)`` (Browne 1999, Thm 1 with constant coefficients): long when the
    asset drifts above the rate, short below it; 0 once the discounted target is covered.
    """
    b = target * math.exp(-r * time_left)
    if wealth >= b or wealth <= 0.0 or time_left <= 0.0:
        return 0.0
    z = _normal_ppf(wealth / b)
    side = math.copysign(1.0, mu - r)
    return side * b * _normal_pdf(z) / (sigma * math.sqrt(time_left) * wealth)


def _stationary(transition: Sequence[Sequence[float]]) -> list[float]:
    k = len(transition)
    pi = [1.0 / k] * k
    for _ in range(5000):
        new = [sum(pi[i] * transition[i][j] for i in range(k)) for j in range(k)]
        if max(abs(a - b) for a, b in zip(new, pi, strict=True)) < 1e-13:
            return new
        pi = new
    return pi


def _regimes(spec: object) -> dict[str, list[Any]] | None:
    if spec is None:
        return None
    spec = check_keys(spec, _REGIME_KEYS, "regimes")
    if set(spec) != _REGIME_KEYS:
        raise ValueError("regimes needs mus, sigmas and transition")
    mus, sigmas, transition = spec["mus"], spec["sigmas"], spec["transition"]
    for name, seq in (("mus", mus), ("sigmas", sigmas), ("transition", transition)):
        if isinstance(seq, (str, bytes)) or not isinstance(seq, Sequence) or len(seq) < 2:
            raise ValueError(f"regimes.{name} must be a list with at least two regimes")
    k = len(mus)
    if len(sigmas) != k or len(transition) != k:
        raise ValueError("regimes.mus, sigmas and transition must have one entry per regime")
    mu_list = [check_number(v, "regimes.mus entry", -2.0, 2.0) for v in mus]
    sigma_list = [check_number(v, "regimes.sigmas entry", 1e-4, 3.0) for v in sigmas]
    rows = []
    for row in transition:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) != k:
            raise ValueError("regimes.transition must be a square matrix")
        values = [check_number(v, "regimes.transition entry", 0.0, 1.0) for v in row]
        if abs(sum(values) - 1.0) > 1e-9:
            raise ValueError("regimes.transition rows must sum to 1")
        rows.append(values)
    return {"mus": mu_list, "sigmas": sigma_list, "transition": rows}


# ------------------------------------------------------------------ environment


class WealthEnv(Env):
    """Consumption-investment and goal-based wealth management (see the module docstring)."""

    id: ClassVar[str] = "vietquant/Wealth-v0"
    observation_names = OBSERVATION_NAMES

    def __init__(
        self,
        *,
        mu: float = 0.08,
        sigma: float = 0.2,
        r: float = 0.02,
        gamma: float = 3.0,
        horizon: float = 10.0,
        steps_per_year: int = 12,
        initial_wealth: float = 1.0,
        mode: str = "utility",
        consume: bool = False,
        rho: float = 0.03,
        bequest: float = 1.0,
        max_consumption_rate: float = 5.0,
        max_leverage: float = 1.0,
        allow_short: bool = False,
        target: float = 1.5,
        regimes: Mapping[str, Any] | None = None,
        seed: int = 0,
    ) -> None:
        self.mu = check_number(mu, "mu", -1.0, 2.0)
        self.sigma = check_number(sigma, "sigma", 1e-4, 3.0)
        self.r = check_number(r, "r", -0.5, 1.0)
        self.gamma = check_number(gamma, "gamma", 0.05, 100.0)
        self.horizon = check_number(horizon, "horizon", 1e-3, 200.0)
        self.steps_per_year = check_int(steps_per_year, "steps_per_year", 1, 1000)
        self.n_steps = max(1, round(self.horizon * self.steps_per_year))
        self.dt = self.horizon / self.n_steps
        self.initial_wealth = check_number(initial_wealth, "initial_wealth", 1e-6, 1e12)
        if mode not in ("utility", "goal"):
            raise ValueError("mode must be 'utility' or 'goal'")
        self.mode = mode
        self.consume = check_flag(consume, "consume")
        if self.consume and mode == "goal":
            raise ValueError("consume is only available in utility mode")
        self.rho = check_number(rho, "rho", 0.0, 1.0)
        self.bequest = check_number(bequest, "bequest", 0.0, 1e6)
        self.max_consumption_rate = check_number(
            max_consumption_rate, "max_consumption_rate", 1e-6, 1e3
        )
        if self.consume and self.max_consumption_rate * self.dt > 1.0:
            raise ValueError("max_consumption_rate * dt must not exceed 1")
        self.max_leverage = check_number(max_leverage, "max_leverage", 1.0, 100.0)
        self.allow_short = check_flag(allow_short, "allow_short")
        self.target = check_number(target, "target", 1e-6, 1e6)
        self.regimes = _regimes(regimes)
        self.seed = check_int(seed, "seed", 0, 2**63 - 1)
        low = -self.max_leverage if self.allow_short else 0.0
        if self.consume:
            self.action_space = Box((low, 0.0), (self.max_leverage, self.max_consumption_rate))
            self.action_names = ("risky_fraction", "consumption_rate")
        else:
            self.action_space = Box((low,), (self.max_leverage,))
            self.action_names = ("risky_fraction",)
        self.observation_space = Box((0.0, 0.0, -1.0), (1.0, 100.0, 1.0))
        self._base_seed = self.seed
        self._episode = 0
        self._active = False
        self._k = 0
        self._wealth = self.initial_wealth
        self._log_returns: list[float] = []
        self._states: list[int] = []
        self._last_return = 0.0

    # ---- construction ---------------------------------------------------------------
    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> WealthEnv:
        """Build from a JSON-ready mapping; keys (all optional) are the constructor arguments.

        ``mu``, ``sigma``, ``r``, ``gamma``, ``horizon``, ``steps_per_year``,
        ``initial_wealth``, ``mode`` (``"utility"``/``"goal"``), ``consume``, ``rho``,
        ``bequest``, ``max_consumption_rate``, ``max_leverage``, ``allow_short``, ``target``,
        ``regimes`` (``{"mus": [...], "sigmas": [...], "transition": [[...]]}`` with annual
        parameters), ``seed``.  Unknown keys and invalid values raise ``ValueError``.
        """
        return cls(**dict(check_keys(config, _CONFIG_KEYS)))

    # ---- moments for baselines ------------------------------------------------------
    @property
    def effective_moments(self) -> tuple[float, float]:
        """``(mu, sigma)`` the baselines assume: exact for GBM, stationary mixture with regimes."""
        if self.regimes is None:
            return self.mu, self.sigma
        pi = _stationary(self.regimes["transition"])
        mus, sigmas = self.regimes["mus"], self.regimes["sigmas"]
        mean = sum(p * m for p, m in zip(pi, mus, strict=True))
        second = sum(p * (s * s + m * m) for p, m, s in zip(pi, mus, sigmas, strict=True))
        return mean, math.sqrt(max(second - mean * mean, 1e-12))

    def expected_utility(self, fraction: float) -> float:
        """Exact expected reward of the constant risky fraction ``fraction`` (GBM, no consumption).

        ``bequest * e^{-rho T} * E[u(W_T)]`` with ``W_T = W_0 prod G_k`` and iid one-period
        gross returns ``G = (1-f) e^{r dt} + f S_{k+1}/S_k``, integrated numerically over the
        normal shock (Simpson, 4001 nodes).  ``0 <= fraction <= 1`` (no ruin) and
        ``mode="utility"``, ``consume=False``, no regimes.
        """
        if self.mode != "utility" or self.consume or self.regimes is not None:
            raise ValueError("expected_utility needs utility mode, consume=False and no regimes")
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction must be in [0, 1]")
        drift = (self.mu - 0.5 * self.sigma**2) * self.dt
        vol = self.sigma * math.sqrt(self.dt)
        grow = math.exp(self.r * self.dt)
        power = 1.0 - self.gamma
        n, bound = 4000, 10.0
        h = 2.0 * bound / n
        total = 0.0
        for i in range(n + 1):
            z = -bound + i * h
            g = (1.0 - fraction) * grow + fraction * math.exp(drift + vol * z)
            f = math.log(g) if self.gamma == 1.0 else g**power
            weight = 1 if i in (0, n) else (4 if i % 2 else 2)
            total += weight * f * _normal_pdf(z)
        per_step = total * h / 3.0  # E[log G] or E[G^{1-gamma}]
        w0 = self.initial_wealth
        if self.gamma == 1.0:
            value = math.log(w0) + self.n_steps * per_step
        else:
            value = w0**power * per_step**self.n_steps / power
        return self.bequest * math.exp(-self.rho * self.horizon) * value

    # ---- dynamics -------------------------------------------------------------------
    def _draw(self, rng: random.Random) -> None:
        from vietquant.synth import gbm_paths, regime_switching_returns

        n, dt = self.n_steps, self.dt
        if self.regimes is None:
            path = gbm_paths(1.0, self.mu, self.sigma, dt, n, 1, rng)[0]
            self._log_returns = [math.log(b / a) for a, b in zip(path, path[1:], strict=False)]
            self._states = [-1] * n
            return
        mus = [
            (m - 0.5 * s * s) * dt
            for m, s in zip(self.regimes["mus"], self.regimes["sigmas"], strict=True)
        ]
        sigmas = [s * math.sqrt(dt) for s in self.regimes["sigmas"]]
        returns, states = regime_switching_returns(
            mus, sigmas, self.regimes["transition"], n, 1, rng
        )
        self._log_returns, self._states = returns[0], states[0]

    def _observe(self) -> Observation:
        return (
            max(0.0, 1.0 - self._k / self.n_steps),
            min(max(self._wealth / self.initial_wealth, 0.0), 100.0),
            min(max(self._last_return, -1.0), 1.0),
        )

    def _info(self, **extra: Any) -> Info:
        info: Info = {
            "step": self._k,
            "time": self._k * self.dt,
            "wealth": float(self._wealth),
            "consumption": 0.0,
            "consumption_rate": 0.0,
            "fraction": 0.0,
            "risky_return": 0.0,
            "regime": -1,
            "flow_utility": 0.0,
            "bequest_utility": 0.0,
            "discount": 1.0,
            "goal_reached": False,
            "ruined": False,
        }
        info.update(extra)
        return info

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        if seed is not None:
            self._base_seed = check_int(seed, "seed", -(2**63), 2**63 - 1)
            self._episode = 0
        rng = random.Random(self._base_seed * _SEED_STRIDE + self._episode)
        self._episode += 1
        self._draw(rng)
        self._k = 0
        self._wealth = self.initial_wealth
        self._last_return = 0.0
        self._active = True
        return self._observe(), self._info()

    def _parse(self, action: Action) -> tuple[float, float]:
        space = self.action_space
        assert isinstance(space, Box)
        if isinstance(action, (str, bytes)) or not isinstance(action, Sequence):
            raise ValueError("action must be a sequence of floats")
        if len(action) != space.shape[0]:
            raise ValueError(f"action must have {space.shape[0]} component(s)")
        values = []
        for v, lo, hi in zip(action, space.low, space.high, strict=True):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError("action components must be finite numbers")
            values.append(min(max(float(v), lo), hi))
        return values[0], values[1] if self.consume else 0.0

    def step(self, action: Action) -> StepResult:
        if not self._active:
            raise RuntimeError("call reset() before step()")
        fraction, rate = self._parse(action)
        k, dt = self._k, self.dt
        wealth = self._wealth
        discount = math.exp(-self.rho * k * dt)
        spend = min(rate * wealth * dt, wealth)
        flow = spend / dt
        flow_utility = 0.0
        if self.consume:
            flow_utility = (
                discount * utility(max(flow, _FLOW_FLOOR * self.initial_wealth), self.gamma) * dt
            )
        log_return = self._log_returns[k]
        growth = (1.0 - fraction) * math.exp(self.r * dt) + fraction * math.exp(log_return)
        next_wealth = max((wealth - spend) * growth, 0.0)
        floor = _WEALTH_FLOOR * self.initial_wealth
        ruined = next_wealth <= floor
        if ruined:
            next_wealth = floor
        self._wealth = next_wealth
        self._k = k + 1
        self._last_return = log_return
        done = ruined or self._k >= self.n_steps
        bequest_utility = 0.0
        goal_reached = False
        reward = flow_utility
        if done:
            if self.mode == "goal":
                goal_reached = (not ruined) and next_wealth >= self.target * self.initial_wealth
                reward = 1.0 if goal_reached else 0.0
            else:
                end_discount = math.exp(-self.rho * self._k * dt)
                bequest_utility = self.bequest * end_discount * utility(next_wealth, self.gamma)
                reward += bequest_utility
            self._active = False
        info = self._info(
            consumption=float(spend),
            consumption_rate=float(rate),
            fraction=float(fraction),
            risky_return=float(log_return),
            regime=int(self._states[k]),
            flow_utility=float(flow_utility),
            bequest_utility=float(bequest_utility),
            discount=float(discount),
            goal_reached=goal_reached,
            ruined=ruined,
        )
        return self._observe(), float(reward), done, False, info


# ------------------------------------------------------------------ baseline policies


def baseline_policies(env: WealthEnv) -> dict[str, Policy]:
    """Reference policies ``policy(observation, info=None) -> action`` for ``env``.

    * ``merton`` – Merton fraction ``(mu - r)/(gamma sigma^2)`` (clipped to the action box) and,
      with ``consume``, the optimal consumption rate; the exact optimum for GBM without
      regimes (utility mode).
    * ``constant_mix`` – half of wealth in the risky asset; ``sixty_forty`` – 60% risky;
      ``all_cash`` – nothing risky; ``all_risky`` – the largest allowed fraction.
    * ``browne_goal`` (goal mode only) – Browne's (1999) goal-reaching policy, clipped to the
      leverage limit.

    Every utility-mode baseline consumes with the Merton rate, so they differ in allocation only.
    """
    if not isinstance(env, WealthEnv):
        raise ValueError("baseline_policies needs a WealthEnv")
    space = env.action_space
    assert isinstance(space, Box)
    lo, hi = space.low[0], space.high[0]
    mu, sigma = env.effective_moments

    def action(fraction: float, observation: Sequence[float]) -> Action:
        fraction = min(max(fraction, lo), hi)
        if not env.consume:
            return (fraction,)
        rate = merton_consumption_rate(
            observation[0] * env.horizon, mu, env.r, sigma, env.gamma, env.rho, env.bequest
        )
        return (fraction, min(rate, env.max_consumption_rate))

    def constant(fraction: float) -> Policy:
        return lambda observation, info=None: action(fraction, observation)

    policies: dict[str, Policy] = {
        "merton": constant(merton_fraction(mu, env.r, sigma, env.gamma)),
        "constant_mix": constant(0.5),
        "sixty_forty": constant(0.6),
        "all_cash": constant(0.0),
        "all_risky": constant(hi),
    }
    if env.mode == "goal":

        def browne(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Action:
            fraction = goal_fraction(
                observation[1] * env.initial_wealth,
                env.target * env.initial_wealth,
                observation[0] * env.horizon,
                mu,
                env.r,
                sigma,
            )
            return action(fraction, observation)

        policies["browne_goal"] = browne
    return policies
