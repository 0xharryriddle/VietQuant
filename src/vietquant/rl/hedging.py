"""Deep-hedging environment: hedge a short option book with the underlying (Buehler et al. 2019).

Task.  The agent has sold ``options`` (a call/put, or a portfolio of them, all expiring at
``maturity``) and received the ``premium``.  At each of ``n_steps`` equally spaced dates it
chooses its holding of the underlying (and, with ``hedge_option=True``, of an at-the-money
call with the same maturity), trading at the price it has just observed.  The underlying
follows ``vietquant.synth`` GBM, Heston (full-truncation Euler) or Merton jump-diffusion with
drift ``drift`` (default ``rate``: risk-neutral, so a frictionless hedger earns zero on
average).  Trading the underlying costs ``cost`` x |trade| x price; trading the hedge option
costs ``option_cost`` x |trade| x option price.  At maturity the option book settles in cash
and the stock hedge is unwound (paying ``cost`` again).

Accounting (exact, in time-``T`` money; ``cash`` earns ``rate``).  With ``N = sum |quantity|``
the wealth after step ``i`` is ``cash + shares * S + contracts * O`` and the *net* position is
wealth minus the mark ``V`` of the sold options.  The step PnL is the change of the net
position::

    pnl = option_value_change + hedge_pnl + carry - cost - unwind_cost + premium_edge

``option_value_change = -(V' - V)``, ``hedge_pnl = shares (S' - S) + contracts (O' - O)``,
``carry`` the interest on the post-trade cash, ``premium_edge = premium - V_0`` on step 0.
Marks ``V`` are model-implied (exact Black-Scholes for GBM, Merton's series for Merton,
Black-Scholes at the expected-average-variance volatility for Heston, which is an
approximation); they only shape the intermediate rewards.  Because ``V`` at maturity is the
payoff, the PnLs telescope: **cumulative pnl = terminal wealth - total payoff**, whatever the
marks.  ``info`` reports every component and, on the last step, ``terminal_pnl``,
``terminal_payoff`` and ``entropic_utility = -exp(-a terminal_pnl)``.

Actions.  ``action="continuous"``: ``(h,)`` (or ``(h, g)`` with ``hedge_option``), holdings
as fractions of ``N`` in ``hedge_range`` (default ``[-1, 1]``; a short call needs ``h`` in
``[0, 1]``).  ``action="discrete"``: an index into ``n_actions`` evenly spaced stock holdings
over ``hedge_range``.

Observation (all causal, at the decision date): ``time_to_maturity`` (fraction left),
``log_moneyness`` (``ln(S / K_1)`` clipped to [-1, 1]), ``hedge`` (current stock holding; also
``option_hedge``), optionally ``variance`` (``observe_variance``, Heston only; clipped to
[0, 4]) and ``bs_delta`` (``bs_delta_feature``: the portfolio delta per ``N`` under the
reference model, the frictionless benchmark).

Reward (``reward``): ``"pnl"`` is ``reward_scale * pnl`` per step; ``"mean_variance"`` is
``x - lambda x^2`` with ``x`` the scaled step pnl and ``lambda = risk_aversion`` (Kolm &
Ritter 2019, ``lambda = kappa / 2``); ``"entropic"`` is sparse: ``entropic_utility`` on the
last step (Buehler et al. 2019, exponential utility with ``utility_aversion``).

Baselines (:func:`baseline_policies`, all "policies" for ``compare_policies``):

* ``no_hedge`` -- never trades.
* ``bs_delta`` -- the portfolio's reference-model delta; exact in the frictionless GBM limit
  where the hedging error vanishes like ``1/sqrt(n_steps)`` (Boyle & Emanuel 1980).
* ``whalley_wilmott`` -- no-transaction band around the delta of half-width
  ``(3 exp(-r tau) c S Gamma^2 / (2 gamma))^(1/3)`` (Whalley & Wilmott 1997), trading to the
  nearest band edge; ``gamma`` is its risk aversion.
* ``leland`` -- delta at the Leland (1985) volatility ``sigma^2 (1 + sqrt(2/pi) 2c /
  (sigma sqrt(dt)))`` (round-trip cost ``2c``).
* ``delta_vega`` -- with ``hedge_option``: vega-neutral option position plus the delta of the
  remainder.

Evaluation helpers: :func:`terminal_pnls`, :func:`cvar`, :func:`entropic_risk`,
:func:`indifference_price` and :func:`evaluate_hedger`.

Limits.  One underlying, no dividends, no bid-ask spread beyond proportional costs, no
position or margin limits; Heston/Merton marks are model prices, not market quotes.  Results
describe a synthetic market only.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar

from vietquant.derivatives.pricing import (
    bs_delta,
    bs_gamma,
    bs_price,
    bs_vega,
    merton_delta,
    merton_gamma,
    merton_price,
    payoff,
)
from vietquant.rl.core import Env
from vietquant.rl.market_making import check_keys
from vietquant.rl.spaces import Box, Discrete

_SEED_STRIDE = 1_000_003
_CONFIG_KEYS = frozenset(
    {
        "model",
        "s0",
        "kind",
        "strike",
        "quantity",
        "options",
        "maturity",
        "n_steps",
        "rate",
        "drift",
        "sigma",
        "v0",
        "kappa",
        "theta",
        "xi",
        "rho",
        "jump_intensity",
        "jump_mean",
        "jump_std",
        "cost",
        "hedge_option",
        "hedge_strike",
        "option_cost",
        "action",
        "n_actions",
        "hedge_range",
        "reward",
        "risk_aversion",
        "utility_aversion",
        "premium",
        "observe_variance",
        "bs_delta_feature",
        "reward_scale",
        "seed",
    }
)
_HESTON_KEYS = ("v0", "kappa", "theta", "xi", "rho")
_MERTON_KEYS = ("jump_intensity", "jump_mean", "jump_std")
_HESTON_DEFAULTS = {"v0": 0.04, "kappa": 1.5, "theta": 0.04, "xi": 0.5, "rho": -0.7}
_MERTON_DEFAULTS = {"jump_intensity": 2.0, "jump_mean": -0.05, "jump_std": 0.1}
_REWARDS = ("pnl", "mean_variance", "entropic")


def _num(
    name: str,
    value: Any,
    low: float = -math.inf,
    high: float = math.inf,
    *,
    integer: bool = False,
    low_open: bool = False,
) -> Any:
    """Validate a finite number (or int) in ``[low, high]`` (``(low, high]`` if ``low_open``)."""
    kind = "an integer" if integer else "a number"
    if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
        raise ValueError(f"{name} must be {kind}")
    if not math.isfinite(value) or value > high or value < low or (low_open and value <= low):
        raise ValueError(f"{name} must be {kind} in {'(' if low_open else '['}{low}, {high}]")
    return value if integer else float(value)


def _choice(name: str, value: Any, allowed: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)}")
    return value


def _flag(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


class HedgingEnv(Env):
    """Hedge a short option book over discrete dates; see the module docstring."""

    id: ClassVar[str] = "vietquant/Hedging-v0"

    def __init__(
        self,
        *,
        model: str = "gbm",
        s0: float = 100.0,
        kind: str = "call",
        strike: float | None = None,
        quantity: float = 1.0,
        options: Sequence[Mapping[str, Any]] | None = None,
        maturity: float = 1.0 / 12.0,
        n_steps: int = 21,
        rate: float = 0.0,
        drift: float | None = None,
        sigma: float | None = None,
        v0: float | None = None,
        kappa: float | None = None,
        theta: float | None = None,
        xi: float | None = None,
        rho: float | None = None,
        jump_intensity: float | None = None,
        jump_mean: float | None = None,
        jump_std: float | None = None,
        cost: float = 0.0,
        hedge_option: bool = False,
        hedge_strike: float | None = None,
        option_cost: float = 0.0,
        action: str = "continuous",
        n_actions: int = 21,
        hedge_range: Sequence[float] = (-1.0, 1.0),
        reward: str = "pnl",
        risk_aversion: float = 1.0,
        utility_aversion: float = 1.0,
        premium: float | None = None,
        observe_variance: bool = False,
        bs_delta_feature: bool = False,
        reward_scale: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.model = _choice("model", model, ("gbm", "heston", "merton"))
        self.s0 = _num("s0", s0, 0.0, 1e9, low_open=True)
        self.maturity = _num("maturity", maturity, 0.0, 100.0, low_open=True)
        self.n_steps = _num("n_steps", n_steps, 1, 100_000, integer=True)
        self.rate = _num("rate", rate, -1.0, 1.0)
        self.drift = self.rate if drift is None else _num("drift", drift, -5.0, 5.0)
        self.cost = _num("cost", cost, 0.0, 1.0)
        self.option_cost = _num("option_cost", option_cost, 0.0, 1.0)
        self.hedge_option = _flag("hedge_option", hedge_option)
        self.reward_mode = _choice("reward", reward, _REWARDS)
        self.risk_aversion = _num("risk_aversion", risk_aversion, 0.0, 1e9)
        self.utility_aversion = _num("utility_aversion", utility_aversion, 0.0, 1e6, low_open=True)
        self.reward_scale = _num("reward_scale", reward_scale, 0.0, 1e9, low_open=True)
        self.observe_variance = _flag("observe_variance", observe_variance)
        self.bs_delta_feature = _flag("bs_delta_feature", bs_delta_feature)
        self.action_kind = _choice("action", action, ("continuous", "discrete"))
        self.dt = self.maturity / self.n_steps
        seed = _num("seed", seed, 0, 2**32 - 1, integer=True)

        given = {
            "v0": v0, "kappa": kappa, "theta": theta, "xi": xi, "rho": rho,
            "jump_intensity": jump_intensity, "jump_mean": jump_mean, "jump_std": jump_std,
        }  # fmt: skip
        for names, owner in ((_HESTON_KEYS, "heston"), (_MERTON_KEYS, "merton")):
            for name in names:
                if given[name] is not None and self.model != owner:
                    raise ValueError(f"{name} only applies to model={owner!r}")
        if sigma is not None and self.model == "heston":
            raise ValueError("sigma does not apply to model='heston' (use v0/theta)")
        if self.model == "heston":
            h = {k: given[k] if given[k] is not None else _HESTON_DEFAULTS[k] for k in _HESTON_KEYS}
            self.v0 = _num("v0", h["v0"], 0.0, 100.0)
            self.kappa = _num("kappa", h["kappa"], 0.0, 1e3, low_open=True)
            self.theta = _num("theta", h["theta"], 0.0, 100.0, low_open=True)
            self.xi = _num("xi", h["xi"], 0.0, 100.0)
            self.rho = _num("rho", h["rho"], -1.0, 1.0)
            self.sigma = math.sqrt(self.theta)
        else:
            default_sigma = 0.2 if self.model == "gbm" else 0.15
            self.sigma = _num("sigma", default_sigma if sigma is None else sigma, 0.0, 10.0,
                              low_open=True)  # fmt: skip
        if self.model == "merton":
            m = {k: given[k] if given[k] is not None else _MERTON_DEFAULTS[k] for k in _MERTON_KEYS}
            self.jump_intensity = _num("jump_intensity", m["jump_intensity"], 0.0, 1e3)
            self.jump_mean = _num("jump_mean", m["jump_mean"], -5.0, 5.0)
            self.jump_std = _num("jump_std", m["jump_std"], 0.0, 5.0)
        if self.observe_variance and self.model != "heston":
            raise ValueError("observe_variance needs model='heston'")

        if options is None:
            options = [
                {"kind": kind, "strike": self.s0 if strike is None else strike,
                 "quantity": quantity}
            ]  # fmt: skip
        elif strike is not None or kind != "call" or quantity != 1.0:
            raise ValueError("pass either options or kind/strike/quantity, not both")
        if isinstance(options, (str, bytes)) or not isinstance(options, Sequence) or not options:
            raise ValueError("options must be a non-empty list of mappings")
        book: list[tuple[str, float, float]] = []
        for spec in options:
            check_keys(spec, frozenset({"kind", "strike", "quantity"}))
            book.append(
                (
                    _choice("options.kind", spec.get("kind", "call"), ("call", "put")),
                    _num("options.strike", spec.get("strike", self.s0), 0.0, 1e9, low_open=True),
                    _num("options.quantity", spec.get("quantity", 1.0), -1e9, 1e9),
                )
            )
        self.options = tuple(book)
        self.notional = sum(abs(q) for _, _, q in self.options)
        if not self.notional > 0:
            raise ValueError("options.quantity must not all be zero")
        self.reference_strike = self.options[0][1]
        self.hedge_strike = self.s0 if hedge_strike is None else _num(
            "hedge_strike", hedge_strike, 0.0, 1e9, low_open=True
        )  # fmt: skip

        if (
            isinstance(hedge_range, (str, bytes))
            or not isinstance(hedge_range, Sequence)
            or len(hedge_range) != 2
        ):
            raise ValueError("hedge_range must be [low, high]")
        lo = _num("hedge_range[0]", hedge_range[0], -1.0, 1.0)
        hi = _num("hedge_range[1]", hedge_range[1], -1.0, 1.0)
        if not lo < hi:
            raise ValueError("hedge_range must have low < high")
        self.hedge_range = (lo, hi)
        self.n_actions = _num("n_actions", n_actions, 2, 10_001, integer=True)
        if self.action_kind == "discrete":
            if self.hedge_option:
                raise ValueError("action='discrete' cannot be combined with hedge_option")
            self.action_space: Discrete | Box = Discrete(self.n_actions)
            self.action_names = tuple(f"hold_{x:.4g}" for x in self.grid())
        elif self.hedge_option:
            self.action_space = Box((lo, lo), (hi, hi))
            self.action_names = ("stock_holding", "option_holding")
        else:
            self.action_space = Box((lo,), (hi,))
            self.action_names = ("stock_holding",)

        names = ["time_to_maturity", "log_moneyness", "hedge"]
        low = [0.0, -1.0, lo]
        high = [1.0, 1.0, hi]
        if self.hedge_option:
            names.append("option_hedge")
            low.append(lo)
            high.append(hi)
        if self.observe_variance:
            names.append("variance")
            low.append(0.0)
            high.append(4.0)
        if self.bs_delta_feature:
            names.append("bs_delta")
            low.append(-1.0)
            high.append(1.0)
        self.observation_names = tuple(names)
        self.observation_space = Box(tuple(low), tuple(high))

        self._base_seed = seed
        self._episode = 0
        self._path: list[float] = []
        self._var: list[float] = []
        self._i = 0
        self._done = True
        self._config: dict[str, Any] = {}

        value = self._book_value(0)
        self.premium = (
            value if premium is None else _num("premium", premium, -1e12, 1e12)
        )  # fmt: skip
        self._initial_value = value  # at s0; recomputed per episode for Heston (v0 fixed)
        self.premium_fv = self.premium * math.exp(self.rate * self.maturity)
        self._reset_state()

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> HedgingEnv:
        """Build from a JSON-ready mapping; every key is optional.

        ``model`` (``"gbm"`` | ``"heston"`` | ``"merton"``), ``s0`` (100), ``kind``/``strike``/
        ``quantity`` of a single short option (call, ``strike = s0``, 1) or ``options`` (list of
        such mappings; positive quantity = sold), ``maturity`` (years, 1/12), ``n_steps`` (21
        rebalancing dates), ``rate`` (0), ``drift`` (default ``rate``), ``sigma``; Heston
        ``v0 kappa theta xi rho``; Merton ``jump_intensity jump_mean jump_std``; ``cost``
        (proportional, 0), ``hedge_option`` / ``hedge_strike`` / ``option_cost``, ``action``
        (``"continuous"`` | ``"discrete"``), ``n_actions``, ``hedge_range``, ``reward``
        (``"pnl"`` | ``"mean_variance"`` | ``"entropic"``), ``risk_aversion``,
        ``utility_aversion``, ``premium`` (default: model value), ``observe_variance``,
        ``bs_delta_feature``, ``reward_scale``, ``seed``.  Unknown keys and invalid values raise
        ``ValueError``.
        """
        check_keys(config, _CONFIG_KEYS)
        return cls(**dict(config))

    def describe(self) -> dict[str, Any]:
        out = super().describe()
        out["params"] = {
            "model": self.model,
            "options": [list(o) for o in self.options],
            "maturity": self.maturity,
            "n_steps": self.n_steps,
            "cost": self.cost,
            "reward": self.reward_mode,
            "premium": self.premium,
        }
        return out

    def grid(self) -> list[float]:
        """The stock holdings of the discrete action grid."""
        lo, hi = self.hedge_range
        n = self.n_actions
        return [lo + (hi - lo) * j / (n - 1) for j in range(n)]

    # ------------------------------------------------------------------ pricing marks
    def _tau(self, index: int) -> float:
        return max(self.maturity - index * self.dt, 0.0)

    def _state_at(self, index: int) -> tuple[float, float | None]:
        if not self._path:
            return self.s0, self.v0 if self.model == "heston" else None
        return self._path[index], (self._var[index] if self._var else None)

    def _vol(self, tau: float, variance: float | None) -> float:
        """Black-Scholes-equivalent volatility used for the GBM/Heston marks."""
        if self.model == "heston" and variance is not None:
            v = max(variance, 0.0)
            x = self.kappa * tau
            vbar = self.theta + (v - self.theta) * ((1.0 - math.exp(-x)) / x if x > 1e-12 else 1.0)
            return math.sqrt(max(vbar, 1e-12))
        if self.model == "merton":
            return math.sqrt(
                self.sigma**2 + self.jump_intensity * (self.jump_mean**2 + self.jump_std**2)
            )
        return self.sigma

    def _option(
        self, kind: str, strike: float, spot: float, tau: float, variance: float | None,
        vol: float | None = None,
    ) -> tuple[float, float, float, float]:  # fmt: skip
        """``(price, delta, gamma, vega)`` of one option under the reference model."""
        if tau <= 0.0:
            return payoff(kind, spot, strike), 0.0, 0.0, 0.0  # type: ignore[arg-type]
        eq_vol = self._vol(tau, variance) if vol is None else vol
        vega = bs_vega(spot, strike, tau, self.rate, eq_vol, 0.0, kind)  # type: ignore[arg-type]
        if self.model == "merton" and vol is None:
            args = (self.sigma, self.jump_intensity, self.jump_mean, self.jump_std)
            return (
                merton_price(spot, strike, tau, self.rate, *args, 0.0, kind),  # type: ignore[arg-type]
                merton_delta(spot, strike, tau, self.rate, *args, 0.0, kind),  # type: ignore[arg-type]
                merton_gamma(spot, strike, tau, self.rate, *args, 0.0, kind),  # type: ignore[arg-type]
                vega,
            )
        return (
            bs_price(spot, strike, tau, self.rate, eq_vol, 0.0, kind),  # type: ignore[arg-type]
            bs_delta(spot, strike, tau, self.rate, eq_vol, 0.0, kind),  # type: ignore[arg-type]
            bs_gamma(spot, strike, tau, self.rate, eq_vol, 0.0, kind),  # type: ignore[arg-type]
            vega,
        )

    def _book_value(self, index: int) -> float:
        spot, var = self._state_at(index)
        tau = self._tau(index)
        return sum(
            q * self._option(kind, k, spot, tau, var)[0] for kind, k, q in self.options
        )  # fmt: skip

    def _hedge_option_price(self, index: int) -> float:
        spot, var = self._state_at(index)
        return self._option("call", self.hedge_strike, spot, self._tau(index), var)[0]

    def book_greeks(self, vol: float | None = None) -> dict[str, float]:
        """Value, delta, gamma and vega of the sold book at the current decision date.

        Per unit of underlying (delta, gamma) / of volatility (vega), summed with the sold
        quantities (not divided by the notional).  ``vol`` overrides the reference-model
        volatility with a Black-Scholes one.  Causal: uses the current state only.
        """
        spot, var = self._state_at(self._i)
        tau = self._tau(self._i)
        total = [0.0, 0.0, 0.0, 0.0]
        for kind, k, q in self.options:
            for j, x in enumerate(self._option(kind, k, spot, tau, var, vol)):
                total[j] += q * x
        return dict(zip(("value", "delta", "gamma", "vega"), total, strict=True))

    def hedge_option_greeks(self) -> dict[str, float]:
        """Price, delta, gamma, vega of one unit of the hedging option at the current date."""
        spot, var = self._state_at(self._i)
        parts = self._option("call", self.hedge_strike, spot, self._tau(self._i), var)
        return dict(zip(("value", "delta", "gamma", "vega"), parts, strict=True))

    def reference_vol(self) -> float:
        """The Black-Scholes-equivalent volatility of the reference model now."""
        return self._vol(self._tau(self._i), self._state_at(self._i)[1])

    # ------------------------------------------------------------------ API
    def _reset_state(self) -> None:
        self._cash = 0.0
        self._shares = 0.0
        self._contracts = 0.0
        self._cum_pnl = 0.0
        self._cum_cost = 0.0
        self._cum_turnover = 0.0
        self._value = 0.0

    def _simulate(self, rng: random.Random) -> None:
        from vietquant.synth import gbm_paths, heston_paths, merton_paths

        n, dt = self.n_steps, self.dt
        self._var = []
        if self.model == "gbm":
            self._path = gbm_paths(self.s0, self.drift, self.sigma, dt, n, 1, rng)[0]
        elif self.model == "heston":
            prices, variances = heston_paths(
                self.s0, self.v0, self.kappa, self.theta, self.xi, self.rho, self.drift,
                dt, n, 1, rng,
            )  # fmt: skip
            self._path, self._var = prices[0], variances[0]
        else:
            self._path = merton_paths(
                self.s0, self.drift, self.sigma, self.jump_intensity, self.jump_mean,
                self.jump_std, dt, n, 1, rng,
            )[0]  # fmt: skip

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[tuple[float, ...], dict[str, Any]]:
        if options:
            raise ValueError("reset options are not supported")
        if seed is not None:
            self._base_seed = _num("seed", seed, -(2**63), 2**63, integer=True)
            self._episode = 0
        else:
            self._episode += 1 if self._path else 0
        self._simulate(random.Random(self._base_seed * _SEED_STRIDE + self._episode))
        self._i = 0
        self._done = False
        self._reset_state()
        self._value = self._book_value(0)
        self._cash = self.premium
        return self._observation(), {
            "spot": self._path[0],
            "premium": self.premium,
            "option_value": self._value,
            "notional": self.notional,
        }

    def _observation(self) -> tuple[float, ...]:
        spot, var = self._state_at(self._i)
        lo, hi = self.hedge_range
        obs = [
            1.0 - self._i / self.n_steps,
            min(max(math.log(spot / self.reference_strike), -1.0), 1.0),
            min(max(self._shares / self.notional, lo), hi),
        ]
        if self.hedge_option:
            obs.append(min(max(self._contracts / self.notional, lo), hi))
        if self.observe_variance:
            obs.append(min(max(var if var is not None else 0.0, 0.0), 4.0))
        if self.bs_delta_feature:
            obs.append(min(max(self.book_greeks()["delta"] / self.notional, -1.0), 1.0))
        return tuple(float(x) for x in obs)

    def _parse_action(self, action: Any) -> tuple[float, float]:
        if isinstance(self.action_space, Discrete):
            if not self.action_space.contains(action):
                raise ValueError(f"action must be an int in [0, {self.action_space.n})")
            return self.grid()[action], 0.0
        if isinstance(action, (str, bytes)) or not isinstance(action, Sequence):
            raise ValueError("action must be a sequence of floats")
        if len(action) != self.action_space.shape[0]:
            raise ValueError(f"action must have {self.action_space.shape[0]} component(s)")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in action):
            raise ValueError("action components must be numbers")
        if not all(math.isfinite(x) for x in action):
            raise ValueError("action components must be finite")
        clipped = self.action_space.clip(action)
        return clipped[0], (clipped[1] if self.hedge_option else 0.0)

    def action_for_holding(self, stock: float, option: float = 0.0) -> Any:
        """The action closest to holding ``stock`` (and ``option``) as fractions of the notional."""
        if isinstance(self.action_space, Discrete):
            grid = self.grid()
            return min(range(len(grid)), key=lambda j: abs(grid[j] - stock))
        values = (stock, option) if self.hedge_option else (stock,)
        return self.action_space.clip(values)

    def step(self, action: Any) -> tuple[tuple[float, ...], float, bool, bool, dict[str, Any]]:
        if self._done:
            raise RuntimeError("episode finished; call reset()")
        h, g = self._parse_action(action)
        i = self._i
        spot, spot_next = self._path[i], self._path[i + 1]
        shares, contracts = h * self.notional, g * self.notional
        d_shares, d_contracts = shares - self._shares, contracts - self._contracts
        if self.hedge_option:
            opt, opt_next = self._hedge_option_price(i), self._hedge_option_price(i + 1)
        else:
            opt = opt_next = 0.0
        cost = self.cost * abs(d_shares) * spot + self.option_cost * abs(d_contracts) * opt
        cash = self._cash - d_shares * spot - d_contracts * opt - cost
        carry = cash * (math.exp(self.rate * self.dt) - 1.0)
        self._cash = cash + carry
        stock_pnl = shares * (spot_next - spot)
        option_pnl = contracts * (opt_next - opt)
        value_next = self._book_value(i + 1)
        option_value_change = -(value_next - self._value)
        final = i + 1 == self.n_steps
        unwind = self.cost * abs(shares) * spot_next if final else 0.0
        edge = self.premium - self._initial_value if i == 0 else 0.0
        pnl = option_value_change + stock_pnl + option_pnl + carry - cost - unwind + edge
        self._cum_pnl += pnl
        self._cum_cost += cost + unwind
        self._cum_turnover += abs(d_shares) / self.notional
        self._value = value_next
        self._shares, self._contracts = shares, contracts
        self._i = i + 1
        self._done = final

        scaled = pnl * self.reward_scale
        info: dict[str, Any] = {
            "step": i,
            "spot": spot_next,
            "hedge": h,
            "option_hedge": g,
            "trade": d_shares / self.notional,
            "option_value": value_next,
            "option_value_change": option_value_change,
            "hedge_pnl": stock_pnl + option_pnl,
            "stock_pnl": stock_pnl,
            "hedge_option_pnl": option_pnl,
            "carry": carry,
            "cost": cost + unwind,
            "unwind_cost": unwind,
            "premium_edge": edge,
            "pnl": pnl,
            "cumulative_pnl": self._cum_pnl,
            "cumulative_cost": self._cum_cost,
            "turnover": self._cum_turnover,
            "terminal_payoff": None,
            "terminal_pnl": None,
            "entropic_utility": None,
        }
        if self._var:
            info["variance"] = self._var[i + 1]
        reward = scaled
        if self.reward_mode == "mean_variance":
            reward = scaled - self.risk_aversion * scaled * scaled
        elif self.reward_mode == "entropic":
            reward = 0.0
        if final:
            total_payoff = sum(q * payoff(kind, spot_next, k) for kind, k, q in self.options)  # type: ignore[arg-type]
            info["terminal_payoff"] = total_payoff
            info["terminal_pnl"] = self._cum_pnl
            utility = -math.exp(min(-self.utility_aversion * self._cum_pnl, 700.0))
            info["entropic_utility"] = utility
            if self.reward_mode == "entropic":
                reward = utility
        return self._observation(), float(reward), final, False, info


# ---------------------------------------------------------------------------------- baselines
Policy = Callable[..., Any]


def baseline_policies(env: HedgingEnv, *, risk_aversion: float = 1.0) -> dict[str, Policy]:
    """Reference hedgers for ``env`` (see the module docstring), as ``policy(obs, info=None)``.

    They read the env's current causal state (call them between ``reset``/``step`` of the env
    they were built for).  ``risk_aversion`` is the Whalley-Wilmott ``gamma`` (per currency unit).
    """
    if not isinstance(env, HedgingEnv):
        raise ValueError("baseline_policies needs a HedgingEnv")
    gamma = _num("risk_aversion", risk_aversion, 0.0, 1e9, low_open=True)
    lo, hi = env.hedge_range

    def act(stock: float, option: float = 0.0) -> Any:
        return env.action_for_holding(min(max(stock, lo), hi), min(max(option, lo), hi))

    def no_hedge(observation: Sequence[float], info: Any = None) -> Any:
        return act(0.0)

    def bs_delta_policy(observation: Sequence[float], info: Any = None) -> Any:
        return act(env.book_greeks()["delta"] / env.notional)

    def whalley_wilmott(observation: Sequence[float], info: Any = None) -> Any:
        greeks = env.book_greeks()
        spot = env._state_at(env._i)[0]
        tau = env._tau(env._i)
        band = (
            3.0 * math.exp(-env.rate * tau) * env.cost * spot * greeks["gamma"] ** 2 / (2.0 * gamma)
        ) ** (1.0 / 3.0)
        centre = greeks["delta"]
        held = env._shares
        return act(min(max(held, centre - band), centre + band) / env.notional)

    def leland(observation: Sequence[float], info: Any = None) -> Any:
        sigma = env.reference_vol()
        factor = 1.0 + math.sqrt(2.0 / math.pi) * 2.0 * env.cost / (sigma * math.sqrt(env.dt))
        return act(env.book_greeks(vol=sigma * math.sqrt(factor))["delta"] / env.notional)

    out: dict[str, Policy] = {
        "no_hedge": no_hedge,
        "bs_delta": bs_delta_policy,
        "whalley_wilmott": whalley_wilmott,
        "leland": leland,
    }
    if env.hedge_option:

        def delta_vega(observation: Sequence[float], info: Any = None) -> Any:
            book, hedge = env.book_greeks(), env.hedge_option_greeks()
            contracts = book["vega"] / hedge["vega"] if hedge["vega"] > 1e-12 else 0.0
            contracts = min(max(contracts, lo * env.notional), hi * env.notional)
            stock = book["delta"] - contracts * hedge["delta"]
            return act(stock / env.notional, contracts / env.notional)

        out["delta_vega"] = delta_vega
    return out


# ---------------------------------------------------------------------------------- evaluation
def terminal_pnls(env: HedgingEnv, policy: Policy, *, episodes: int, seed: int) -> list[float]:
    """Terminal PnL of ``episodes`` episodes (``env.reset(seed=seed + i)``) under ``policy``."""
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive int")
    out = []
    for i in range(episodes):
        observation, info = env.reset(seed=seed + i)
        while True:
            observation, _, done, truncated, info = env.step(policy(observation, info))
            if done or truncated:
                out.append(float(info["terminal_pnl"]))
                break
    return out


def cvar(pnl: Sequence[float], alpha: float = 0.05) -> float:
    """Expected shortfall of the loss ``-pnl``: the mean of the worst ``alpha`` fraction.

    Empirical Rockafellar-Uryasev estimator with a fractional weight on the boundary
    observation, so it is exact for any ``alpha`` in ``(0, 1]``.
    """
    if not pnl:
        raise ValueError("pnl must be non-empty")
    alpha = _num("alpha", alpha, 0.0, 1.0, low_open=True)
    losses = sorted((-float(x) for x in pnl), reverse=True)
    tail = alpha * len(losses)
    whole = int(tail + 1e-12)
    frac = tail - whole
    total = sum(losses[:whole]) + (
        frac * losses[whole] if whole < len(losses) and frac > 1e-12 else 0.0
    )
    return total / tail


def entropic_risk(pnl: Sequence[float], risk_aversion: float = 1.0) -> float:
    """Entropic risk measure ``(1/a) ln E[exp(-a pnl)]`` (stable log-sum-exp)."""
    if not pnl:
        raise ValueError("pnl must be non-empty")
    a = _num("risk_aversion", risk_aversion, 0.0, 1e9, low_open=True)
    x = [-a * float(v) for v in pnl]
    top = max(x)
    return (top + math.log(sum(math.exp(v - top) for v in x) / len(x))) / a


def indifference_price(
    pnl: Sequence[float], premium_future_value: float, risk_aversion: float = 1.0
) -> float:
    """Writer's exponential-utility indifference price estimate (Buehler et al. 2019, sec. 4).

    ``pnl`` are terminal PnLs that include the premium (grown to maturity: pass
    ``premium_future_value = env.premium_fv``).  Removing it leaves ``X`` the hedged result of
    the liability; the price ``p`` solving ``rho_a(p + X) = rho_a(0) = 0`` is ``rho_a(X)``.
    """
    return entropic_risk([float(v) - premium_future_value for v in pnl], risk_aversion)


def evaluate_hedger(
    env: HedgingEnv,
    policy: Policy,
    *,
    episodes: int,
    seed: int,
    alpha: float = 0.05,
    risk_aversion: float = 1.0,
) -> dict[str, float]:
    """Summary of the terminal PnL distribution of ``policy`` on ``env``.

    Keys: ``mean_pnl``, ``std_pnl`` (sample), ``cvar`` (of the loss at ``alpha``),
    ``entropic_risk``, ``indifference_price``, ``mean_cost``, ``mean_turnover``.
    """
    values: list[float] = []
    costs: list[float] = []
    turnovers: list[float] = []
    for i in range(_num("episodes", episodes, 2, 10**9, integer=True)):
        observation, info = env.reset(seed=seed + i)
        while True:
            observation, _, done, truncated, info = env.step(policy(observation, info))
            if done or truncated:
                break
        values.append(float(info["terminal_pnl"]))
        costs.append(float(info["cumulative_cost"]))
        turnovers.append(float(info["turnover"]))
    n = len(values)
    mean = sum(values) / n
    return {
        "mean_pnl": mean,
        "std_pnl": math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)),
        "cvar": cvar(values, alpha),
        "entropic_risk": entropic_risk(values, risk_aversion),
        "indifference_price": indifference_price(values, env.premium_fv, risk_aversion),
        "mean_cost": sum(costs) / n,
        "mean_turnover": sum(turnovers) / n,
    }
