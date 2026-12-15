"""Reward shaping for financial RL: online risk-adjusted rewards and a wrapper that applies them.

A *shaper* turns the period return ``R_t`` of the environment (and, if needed, its ``info``)
into a training reward.  Each is an online estimator with ``reset()`` and
``shaper(period_return, info=None, prev_equity=None) -> float``; all are pure Python and use
only data up to ``t`` (causal).

* :class:`DifferentialSharpe` -- Moody & Saffell (2001), *Learning to trade via direct
  reinforcement*, the first-order change of an exponentially weighted Sharpe ratio.
* :class:`DifferentialDownsideDeviation` -- the same construction for the Sortino ratio
  (downside deviation), Moody & Saffell (2001) section on the differential Sortino ratio.
* :class:`LogReturn`, :class:`SimpleReturn` -- ``log(1 + R)`` (Kelly / log utility) and ``R``.
* :class:`UtilityIncrement` -- ``u(W_t) - u(W_{t-1})`` for CRRA (``u = (W^(1-g) - 1)/(1-g)``,
  log at ``g = 1``; Arrow 1965, Pratt 1964) or CARA (``u = (1 - exp(-a W))/a``) utility.
* :class:`DrawdownPenalty` -- ``R - coef * (increase of the drawdown)`` (or its level).
* :class:`CVaRPenalty` -- ``R - coef * max(q - R, 0) / alpha`` with ``q`` the running
  ``alpha``-quantile of past returns: the per-step Rockafellar & Uryasev (2000) term whose
  expectation is the expected shortfall.
* :class:`CostAware` -- gross return minus ``cost_weight`` times costs.

:class:`RewardWrapper` replaces an environment's reward by one of these, computing the period
return from the environment's own ``info`` (``equity`` for ``Trading``/``Portfolio``,
``pnl_change`` for ``MarketMaking``, else the original reward) and reporting the original
reward in ``info["original_reward"]``.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from vietquant.plugins import PluginError, Registry
from vietquant.rl.core import Action, Env, Info, Observation, StepResult, Wrapper

_EPS = 1e-12


def _number(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    open_low: bool = False,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
    if minimum is not None and (x <= minimum if open_low else x < minimum):
        raise ValueError(f"{name} must be {'>' if open_low else '>='} {minimum}")
    if maximum is not None and x > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return x


def cara_utility(wealth: float, risk_aversion: float) -> float:
    """Constant absolute risk aversion utility ``(1 - exp(-a w)) / a`` (``w`` if ``a == 0``)."""
    a = _number("risk_aversion", risk_aversion, minimum=0.0)
    if a == 0.0:
        return float(wealth)
    return -math.expm1(-a * wealth) / a


def crra_utility(wealth: float, risk_aversion: float) -> float:
    """Constant relative risk aversion utility ``(w^(1-g) - 1) / (1 - g)``; ``log w`` at ``g = 1``.

    Needs ``wealth > 0``; ``risk_aversion = 0`` is risk neutral (``w - 1``).
    """
    g = _number("risk_aversion", risk_aversion, minimum=0.0)
    if not wealth > 0.0:
        raise ValueError("CRRA utility needs positive wealth")
    if g == 1.0:
        return math.log(wealth)
    return (wealth ** (1.0 - g) - 1.0) / (1.0 - g)


class Shaper:
    """Base class: a causal, resettable map from a period return to a reward."""

    name: ClassVar[str] = ""
    #: ``info`` keys the shaper reads besides the period return.
    needs: ClassVar[tuple[str, ...]] = ()

    def reset(self) -> None:
        """Forget the episode (called by the wrapper at every ``reset``)."""

    def __call__(
        self,
        period_return: float,
        info: Mapping[str, Any] | None = None,
        prev_equity: float | None = None,
    ) -> float:
        raise NotImplementedError

    def params(self) -> dict[str, Any]:
        return {}


class SimpleReturn(Shaper):
    """The period return itself (the benchmark every shaped reward is compared with)."""

    name = "return"

    def __call__(self, period_return: float, info: Any = None, prev_equity: Any = None) -> float:
        return period_return


class LogReturn(Shaper):
    """``log(1 + R)``: its sum is the log growth of wealth (Kelly criterion; CRRA with g = 1).

    Returns at or below ``-1`` (ruin) are floored at ``log(floor)`` so the reward stays finite.
    """

    name = "log_return"

    def __init__(self, floor: float = 1e-6) -> None:
        self.floor = _number("floor", floor, minimum=0.0, open_low=True, maximum=1.0)

    def __call__(self, period_return: float, info: Any = None, prev_equity: Any = None) -> float:
        return math.log(max(1.0 + period_return, self.floor))

    def params(self) -> dict[str, Any]:
        return {"floor": self.floor}


class DifferentialSharpe(Shaper):
    """Differential Sharpe ratio (Moody & Saffell 2001).

    With exponential moving estimates ``A_t = A_{t-1} + eta (R_t - A_{t-1})`` of the first and
    ``B_t = B_{t-1} + eta (R_t^2 - B_{t-1})`` of the second moment, the Sharpe ratio is
    ``S_t = A_t / sqrt(B_t - A_t^2)``.  Its first-order sensitivity to the latest return,
    ``D_t = dS_t / d eta |_{eta=0}``, is

        ``D_t = (B_{t-1} dA_t - A_{t-1} dB_t / 2) / (B_{t-1} - A_{t-1}^2)^(3/2)``,

    with ``dA_t = R_t - A_{t-1}`` and ``dB_t = R_t^2 - B_{t-1}``, evaluated *before* the
    estimates are updated, so ``D_t`` uses only information up to ``t``.  Summed over time it
    rewards a rising Sharpe ratio, giving a dense, risk-adjusted reward.  The reward is 0
    while the variance estimate is degenerate (the first step, or constant returns).
    ``eta`` is the adaptation rate (``~ 1 / memory``).  Estimates are not carried across
    episodes (``reset``).  Limits: it is a *local* measure and ignores the autocorrelation of
    ``D_t``; very small variance makes it large (use ``clip`` to bound it).
    """

    name = "dsr"

    def __init__(self, eta: float = 0.01, clip: float | None = None) -> None:
        self.eta = _number("eta", eta, minimum=0.0, open_low=True, maximum=1.0)
        self.clip = None if clip is None else _number("clip", clip, minimum=0.0, open_low=True)
        self.a = self.b = 0.0

    def reset(self) -> None:
        self.a = self.b = 0.0

    def sharpe(self) -> float:
        """The current exponentially weighted Sharpe ratio estimate (0 if degenerate).

        An online, per-step estimate for reward shaping (decay ``eta``), not the Sharpe of a
        return series: that is :func:`vietquant.analytics.sharpe_ratio` (``None`` when flat).
        A reward has to be a number at every step, so the degenerate case is 0.0 here.
        """
        var = self.b - self.a * self.a
        return self.a / math.sqrt(var) if var > _EPS else 0.0

    def __call__(self, period_return: float, info: Any = None, prev_equity: Any = None) -> float:
        r = period_return
        da, db = r - self.a, r * r - self.b
        var = self.b - self.a * self.a
        d = 0.0
        if var > _EPS:
            d = (self.b * da - 0.5 * self.a * db) / var**1.5
            if self.clip is not None:
                d = max(-self.clip, min(self.clip, d))
        self.a += self.eta * da
        self.b += self.eta * db
        return d

    def params(self) -> dict[str, Any]:
        return {"eta": self.eta, "clip": self.clip}


class DifferentialDownsideDeviation(Shaper):
    """Differential Sortino ratio (Moody & Saffell 2001): the DSR with downside deviation.

    ``DD_t^2 = DD_{t-1}^2 + eta (min(R_t, 0)^2 - DD_{t-1}^2)`` replaces the variance, the
    ratio is ``S_t = A_t / DD_t`` and

        ``D_t = (DD_{t-1}^2 dA_t - A_{t-1} d(DD^2)_t / 2) / DD_{t-1}^3``.

    Only losses enlarge the denominator, so upside volatility is not penalised.  The reward is 0
    until a loss has been observed (``DD = 0``).
    """

    name = "dsr_downside"

    def __init__(self, eta: float = 0.01, clip: float | None = None) -> None:
        self.eta = _number("eta", eta, minimum=0.0, open_low=True, maximum=1.0)
        self.clip = None if clip is None else _number("clip", clip, minimum=0.0, open_low=True)
        self.a = self.dd2 = 0.0

    def reset(self) -> None:
        self.a = self.dd2 = 0.0

    def sortino(self) -> float:
        """The current exponentially weighted Sortino ratio estimate (0 if degenerate)."""
        return self.a / math.sqrt(self.dd2) if self.dd2 > _EPS else 0.0

    def __call__(self, period_return: float, info: Any = None, prev_equity: Any = None) -> float:
        r = period_return
        da = r - self.a
        d_dd2 = min(r, 0.0) ** 2 - self.dd2
        d = 0.0
        if self.dd2 > _EPS:
            d = (self.dd2 * da - 0.5 * self.a * d_dd2) / self.dd2**1.5
            if self.clip is not None:
                d = max(-self.clip, min(self.clip, d))
        self.a += self.eta * da
        self.dd2 += self.eta * d_dd2
        return d

    def params(self) -> dict[str, Any]:
        return {"eta": self.eta, "clip": self.clip}


class UtilityIncrement(Shaper):
    """``u(W_t) - u(W_{t-1})`` of a CRRA or CARA utility of wealth.

    ``kind="crra"``: relative wealth compounds, ``W_t = W_{t-1} (1 + R_t)`` from
    ``initial_wealth``; ``risk_aversion`` is the coefficient ``g`` (``g = 1`` is log utility,
    ``0`` risk neutral).  ``kind="cara"``: wealth accumulates additively,
    ``W_t = W_{t-1} + R_t``, and ``risk_aversion`` is ``a`` in ``(1 - exp(-a W)) / a`` (so ``a``
    is per unit of ``initial_wealth``).  The sum of rewards is ``u(W_T) - u(W_0)``, so the
    return maximised is the utility of final wealth.  CRRA wealth is floored at ``floor`` after
    ruin to keep the reward finite.
    """

    name = "utility"

    def __init__(
        self,
        kind: str = "crra",
        risk_aversion: float = 1.0,
        initial_wealth: float = 1.0,
        floor: float = 1e-6,
    ) -> None:
        if kind not in ("crra", "cara"):
            raise ValueError("kind must be 'crra' or 'cara'")
        self.kind = kind
        self.risk_aversion = _number("risk_aversion", risk_aversion, minimum=0.0)
        self.initial_wealth = _number("initial_wealth", initial_wealth, minimum=0.0, open_low=True)
        self.floor = _number("floor", floor, minimum=0.0, open_low=True)
        self.wealth = self.initial_wealth

    def reset(self) -> None:
        self.wealth = self.initial_wealth

    def _u(self, wealth: float) -> float:
        if self.kind == "crra":
            return crra_utility(max(wealth, self.floor), self.risk_aversion)
        return cara_utility(wealth, self.risk_aversion)

    def __call__(self, period_return: float, info: Any = None, prev_equity: Any = None) -> float:
        before = self.wealth
        self.wealth = (
            before * (1.0 + period_return) if self.kind == "crra" else before + period_return
        )
        return self._u(self.wealth) - self._u(before)

    def params(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "risk_aversion": self.risk_aversion,
            "initial_wealth": self.initial_wealth,
            "floor": self.floor,
        }


class DrawdownPenalty(Shaper):
    """``R_t - coef * (DD_t - DD_{t-1})``: the return minus a charge on new drawdown.

    ``DD_t = 1 - W_t / max_s W_s`` is the drawdown of compounded wealth.  ``mode="increase"``
    charges only the *change* in drawdown (so the sum over an episode is
    ``sum R - coef * DD_T``); ``mode="level"`` charges ``coef * DD_t`` every period, which
    also punishes staying underwater.
    """

    name = "drawdown"

    def __init__(self, coef: float = 1.0, mode: str = "increase") -> None:
        self.coef = _number("coef", coef, minimum=0.0)
        if mode not in ("increase", "level"):
            raise ValueError("mode must be 'increase' or 'level'")
        self.mode = mode
        self.wealth = self.peak = 1.0
        self.dd = 0.0

    def reset(self) -> None:
        self.wealth = self.peak = 1.0
        self.dd = 0.0

    def __call__(self, period_return: float, info: Any = None, prev_equity: Any = None) -> float:
        self.wealth = max(self.wealth * (1.0 + period_return), 0.0)
        self.peak = max(self.peak, self.wealth)
        dd = 1.0 - self.wealth / self.peak
        charge = dd - self.dd if self.mode == "increase" else dd
        self.dd = dd
        return period_return - self.coef * charge

    def params(self) -> dict[str, Any]:
        return {"coef": self.coef, "mode": self.mode}


class CVaRPenalty(Shaper):
    """``R_t - coef * max(q - R_t, 0) / alpha`` with ``q`` the running lower ``alpha``-quantile.

    ``q`` is the empirical quantile (lower interpolation) of the last ``window`` *previous*
    returns, so the penalty uses no information from ``t`` itself; until ``min_obs`` returns
    exist the penalty is 0.  ``E[max(q - R, 0)] / alpha`` is the expected shortfall below the
    quantile, the second term of the Rockafellar & Uryasev (2000) representation
    ``CVaR_alpha = q - E[(q - R)^+] / alpha`` (of the loss tail of ``R``), so a policy trained on
    this reward is pushed to cut tail losses.  :meth:`var` and :meth:`cvar` report the current
    estimates (VaR ``= -q`` in return terms, CVaR as the mean of the returns ``<= q``).
    """

    name = "cvar"

    def __init__(
        self, alpha: float = 0.05, coef: float = 1.0, window: int = 250, min_obs: int = 20
    ) -> None:
        self.alpha = _number("alpha", alpha, minimum=0.0, open_low=True, maximum=1.0)
        self.coef = _number("coef", coef, minimum=0.0)
        if (
            isinstance(window, bool)
            or not isinstance(window, int)
            or isinstance(min_obs, bool)
            or not isinstance(min_obs, int)
            or not 2 <= min_obs <= window
        ):
            raise ValueError("window and min_obs must be ints with 2 <= min_obs <= window")
        self.window, self.min_obs = window, min_obs
        self._history: deque[float] = deque(maxlen=window)

    def reset(self) -> None:
        self._history.clear()

    def quantile(self) -> float | None:
        """The running lower ``alpha``-quantile of returns, ``None`` before ``min_obs``."""
        if len(self._history) < self.min_obs:
            return None
        ordered = sorted(self._history)
        return ordered[max(math.ceil(self.alpha * len(ordered)) - 1, 0)]

    def var(self) -> float | None:
        q = self.quantile()
        return None if q is None else -q

    def cvar(self) -> float | None:
        """Mean return of the worst observations (``<= q``), ``None`` before ``min_obs``."""
        q = self.quantile()
        if q is None:
            return None
        tail = [r for r in self._history if r <= q]
        return sum(tail) / len(tail)

    def __call__(self, period_return: float, info: Any = None, prev_equity: Any = None) -> float:
        q = self.quantile()
        penalty = 0.0 if q is None else max(q - period_return, 0.0) / self.alpha
        self._history.append(period_return)
        return period_return - self.coef * penalty

    def params(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "coef": self.coef,
            "window": self.window,
            "min_obs": self.min_obs,
        }


class CostAware(Shaper):
    """Gross return minus ``cost_weight`` times the trading cost, both per unit of equity.

    Reads ``info["pnl"]`` (the gross profit of the step) and ``info["cost"]`` (money paid), as
    ``Trading`` and ``Portfolio`` report them, and the previous equity: ``reward = (pnl -
    cost_weight * cost) / equity_prev``.  ``cost_weight = 1`` is the net return (what the
    environment's own equity moves by); ``> 1`` is an extra turnover penalty (a regulariser
    against over-trading), ``0`` ignores costs.
    """

    name = "cost_aware"
    needs = ("pnl", "cost")

    def __init__(self, cost_weight: float = 1.0) -> None:
        self.cost_weight = _number("cost_weight", cost_weight, minimum=0.0)

    def __call__(
        self,
        period_return: float,
        info: Mapping[str, Any] | None = None,
        prev_equity: float | None = None,
    ) -> float:
        if info is None or prev_equity is None:
            raise ValueError("cost_aware needs info with 'pnl' and 'cost' and the previous equity")
        for key in self.needs:
            if key not in info:
                raise ValueError(
                    f"cost_aware needs info[{key!r}]; this environment does not report it"
                )
        if prev_equity <= 0.0:
            return 0.0
        return (float(info["pnl"]) - self.cost_weight * float(info["cost"])) / prev_equity

    def params(self) -> dict[str, Any]:
        return {"cost_weight": self.cost_weight}


SHAPERS: dict[str, type[Shaper]] = {
    "return": SimpleReturn,
    "log_return": LogReturn,
    "dsr": DifferentialSharpe,
    "dsr_downside": DifferentialDownsideDeviation,
    "utility": UtilityIncrement,
    "crra": UtilityIncrement,
    "cara": UtilityIncrement,
    "drawdown": DrawdownPenalty,
    "cvar": CVaRPenalty,
    "cost_aware": CostAware,
}


def _is_shaper(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, Shaper)


def _builtins() -> dict[str, type[Shaper]]:
    return SHAPERS


#: The ``reward_shapers`` slot: every reward name ``make_shaper`` and ``RewardWrapper`` accept.
shapers: Registry[type[Shaper]] = Registry(
    "reward shaper",
    "vietquant.reward_shapers",
    _is_shaper,
    "a vietquant.rl.rewards.Shaper subclass: __init__ takes its parameters as keywords, "
    "__call__(period_return, info=None, prev_equity=None) returns the reward as a float, "
    "reset() forgets the episode",
    _builtins,
    usage="make_shaper(N, **params); RewardWrapper(env, reward=N, **params); "
    "shaped_returns(returns, reward=N)",
)


def make_shaper(reward: str, **params: Any) -> Shaper:
    """Build a shaper by name (``SHAPERS`` plus plugged-in ones, see ``shapers``);
    ``crra``/``cara`` preset ``kind`` of ``utility``."""
    try:
        cls = shapers.get(reward)
    except PluginError:
        if isinstance(reward, str) and reward in shapers.known():
            raise
        raise ValueError(f"unknown reward {reward!r}; choose from {shapers.names()}") from None
    if reward in ("crra", "cara"):
        params = {"kind": reward, **params}
    try:
        return cls(**params)
    except TypeError as exc:
        raise ValueError(f"reward {reward!r}: {exc}") from exc


class RewardWrapper(Wrapper):
    """Replace the reward of ``env`` by a shaped one computed from its ``info``.

    ``reward`` is a name in ``SHAPERS`` (``"dsr"``, ``"dsr_downside"``, ``"log_return"``,
    ``"return"``, ``"crra"``, ``"cara"``, ``"drawdown"``, ``"cvar"``, ``"cost_aware"``) and
    ``params`` its parameters.  The period return fed to the shaper comes from ``source``:

    * ``"equity"`` -- ``equity_t / equity_{t-1} - 1`` (``Trading``, ``Portfolio``),
    * ``"pnl_change"`` -- the PnL increment (``MarketMaking``; absolute, not relative),
    * ``"reward"`` -- the environment's own reward,
    * ``"auto"`` (default) -- the first of those that the environment reports.

    ``info`` keeps every original key and adds ``original_reward`` (the environment's reward),
    ``period_return``, ``shaped_reward`` and ``reward_source``.  The shaper is reset at every
    ``reset``; the wrapper adds no randomness, so ``check_env`` determinism is preserved.
    Shaping changes what is *optimised*, not what happened: evaluate on the original reward
    (``original_reward``) or on equity when comparing agents.
    """

    def __init__(
        self, env: Env, reward: str = "dsr", *, source: str = "auto", **params: Any
    ) -> None:
        super().__init__(env)
        if source not in ("auto", "equity", "pnl_change", "reward"):
            raise ValueError("source must be 'auto', 'equity', 'pnl_change' or 'reward'")
        self.reward_name = reward
        self.source = source
        self.shaper = make_shaper(reward, **params)
        self._equity: float | None = None

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        observation, info = self.env.reset(seed=seed, options=options)
        self.shaper.reset()
        equity = info.get("equity")
        self._equity = float(equity) if isinstance(equity, (int, float)) else None
        return observation, info

    def _period_return(self, reward: float, info: Info) -> tuple[float, str]:
        source = self.source
        if source == "auto":
            if self._equity is not None and "equity" in info:
                source = "equity"
            elif "pnl_change" in info:
                source = "pnl_change"
            else:
                source = "reward"
        if source == "equity":
            if "equity" not in info or self._equity is None:
                raise ValueError("source='equity' needs the environment to report info['equity']")
            prev = self._equity
            return (info["equity"] / prev - 1.0 if prev > 0.0 else 0.0), source
        if source == "pnl_change":
            if "pnl_change" not in info:
                raise ValueError("source='pnl_change' needs info['pnl_change']")
            return float(info["pnl_change"]), source
        return float(reward), source

    def step(self, action: Action) -> StepResult:
        observation, reward, terminated, truncated, info = self.env.step(action)
        period, source = self._period_return(reward, info)
        shaped = float(self.shaper(period, info, self._equity))
        if "equity" in info and isinstance(info["equity"], (int, float)):
            self._equity = float(info["equity"])
        info = {
            **info,
            "original_reward": float(reward),
            "period_return": float(period),
            "shaped_reward": shaped,
            "reward_source": source,
        }
        return observation, shaped, terminated, truncated, info


def shaped_returns(returns: Sequence[float], reward: str = "dsr", **params: Any) -> list[float]:
    """Apply a shaper to a return series (one episode): handy for inspection and tests."""
    shaper = make_shaper(reward, **params)
    return [float(shaper(float(r))) for r in returns]
