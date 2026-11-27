"""Closed-form market-making and execution components, as baselines and references.

These are the analytic agents of ``mbt_gym`` (Jerome, Sanchez-Betancourt, Savani and Herdegen,
2022) rebuilt on the standard library.  They need no training and give a benchmark that a
learned policy must beat.  Every function takes plain floats, is deterministic and raises
``ValueError`` on invalid input.

**Avellaneda-Stoikov market making** (Avellaneda and Stoikov, 2008, "High-frequency trading in a
limit order book", *Quantitative Finance* 8(3)).  A maker with exponential utility of risk
aversion ``gamma`` quotes around the mid ``s`` with volatility ``sigma`` (price units per
square-root second) over the remaining time ``tau = T - t``, and fills arrive at rate
``A exp(-k delta)`` at depth ``delta``::

    reservation  r = s - q gamma sigma^2 tau
    spread       delta_b + delta_a = gamma sigma^2 tau + (2 / gamma) ln(1 + gamma / k)
    bid = r - spread / 2,   ask = r + spread / 2

A long inventory ``q > 0`` lowers the reservation price, so the quotes lean toward selling.
:func:`as_quotes` and :class:`AvellanedaStoikov` return these; :func:`as_maker_policy` turns
them into a discrete policy for ``vietquant/MultiAgentMarket-v0``.

**Cartea-Jaimungal optimal execution** (Cartea, Jaimungal and Penalva, *Algorithmic and
High-Frequency Trading*, 2015, chapter 6).  Liquidate ``Q`` units by ``T`` at trading speed
``nu`` with a linear temporary impact ``k`` (cost ``k nu^2`` per unit time), a running penalty
``phi q^2`` on inventory and a terminal penalty ``alpha q_T^2`` on what is left.  Minimising the
total cost ``int_0^T (k nu^2 + phi q^2) dt + alpha q_T^2`` gives ``q'' = (phi / k) q`` with the
natural boundary ``k q'(T) = -alpha q(T)``.  With ``g = sqrt(phi / k)`` and
``rho = (alpha - k g) / (alpha + k g)`` (``rho = 1`` for ``alpha = inf``)::

    q(t)  = Q exp(-g t) (1 - rho exp(-2 g (T - t))) / (1 - rho exp(-2 g T))
    nu(t) = g q(t) (1 + rho exp(-2 g (T - t))) / (1 - rho exp(-2 g (T - t)))     (feedback form)

The constants are derived for this cost convention (the book's ``zeta`` equals ``1 / rho`` when
its impact cost is written this way); a discretised least-squares solution agrees with them in
the tests.  Permanent linear impact adds a path-independent cost and does not change the
schedule.  ``phi = 0`` gives a constant speed.

**Almgren-Chriss** (2000): the discrete trajectory, cost and efficient frontier already live in
:mod:`vietquant.rl.liquidation` (``ac_trajectory``, ``ac_cost_variance``, ``ac_frontier``) and are
re-exported here; :func:`ac_continuous` adds the continuous-time closed forms
``x(t) = X sinh(kappa (T - t)) / sinh(kappa T)`` with ``kappa = sqrt(lambda sigma^2 / eta)``.

Limits.  The Avellaneda-Stoikov quotes assume Brownian mid prices and exponential fill
intensities; in the agent-based market neither holds exactly, so the policy is a heuristic
baseline there.  Quotes are not rounded to the tick ladder, and no fee or inventory bound is
modelled by the formulas themselves.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.rl.liquidation import ac_cost_variance, ac_frontier, ac_trajectory

__all__ = [
    "ASQuotes",
    "AvellanedaStoikov",
    "CarteaJaimungalExecution",
    "ac_continuous",
    "ac_cost_variance",
    "ac_frontier",
    "ac_trajectory",
    "as_fill_intensity",
    "as_maker_policy",
    "as_optimal_spread",
    "as_quotes",
    "as_reservation_price",
]


def _finite(name: str, value: object, low: float = -math.inf, *, open_low: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out) or out < low or (open_low and out <= low):
        bound = f"> {low:g}" if open_low else f">= {low:g}"
        raise ValueError(f"{name} must be a finite number {bound}")
    return out


# ---------------------------------------------------------------------- Avellaneda-Stoikov
def as_reservation_price(
    mid: float, inventory: float, gamma: float, sigma: float, tau: float
) -> float:
    """``mid - inventory * gamma * sigma^2 * tau``: the price at which the maker is indifferent."""
    _finite("mid", mid)
    _finite("inventory", inventory)
    _finite("gamma", gamma, 0.0, open_low=True)
    _finite("sigma", sigma, 0.0)
    _finite("tau", tau, 0.0)
    return mid - inventory * gamma * sigma * sigma * tau


def as_optimal_spread(gamma: float, sigma: float, tau: float, k: float) -> float:
    """Total spread ``gamma sigma^2 tau + (2 / gamma) ln(1 + gamma / k)``."""
    _finite("gamma", gamma, 0.0, open_low=True)
    _finite("sigma", sigma, 0.0)
    _finite("tau", tau, 0.0)
    _finite("k", k, 0.0, open_low=True)
    return gamma * sigma * sigma * tau + 2.0 / gamma * math.log1p(gamma / k)


def as_fill_intensity(depth: float, a: float, k: float) -> float:
    """Arrival rate ``a * exp(-k * depth)`` of market orders that reach a quote at ``depth``."""
    _finite("depth", depth, 0.0)
    _finite("a", a, 0.0, open_low=True)
    _finite("k", k, 0.0, open_low=True)
    return a * math.exp(-k * depth)


@dataclass(frozen=True, slots=True)
class ASQuotes:
    """Quotes of one Avellaneda-Stoikov decision (same unit as the mid you passed)."""

    reservation: float
    spread: float
    bid: float
    ask: float
    bid_depth: float
    ask_depth: float


def as_quotes(
    mid: float, inventory: float, *, gamma: float, sigma: float, k: float, tau: float
) -> ASQuotes:
    """Optimal bid and ask around ``mid`` for ``inventory`` with ``tau`` time left.

    Depths are measured from the mid: ``bid_depth = mid - bid`` and ``ask_depth = ask - mid``;
    they sum to the spread and differ by ``2 * inventory * gamma * sigma^2 * tau``.
    """
    reservation = as_reservation_price(mid, inventory, gamma, sigma, tau)
    spread = as_optimal_spread(gamma, sigma, tau, k)
    bid, ask = reservation - spread / 2.0, reservation + spread / 2.0
    return ASQuotes(reservation, spread, bid, ask, mid - bid, ask - mid)


@dataclass(frozen=True, slots=True)
class AvellanedaStoikov:
    """An Avellaneda-Stoikov quoter for the horizon ``[0, horizon]``."""

    gamma: float
    sigma: float
    k: float
    horizon: float

    def __post_init__(self) -> None:
        _finite("gamma", self.gamma, 0.0, open_low=True)
        _finite("sigma", self.sigma, 0.0)
        _finite("k", self.k, 0.0, open_low=True)
        _finite("horizon", self.horizon, 0.0, open_low=True)

    def quotes(self, mid: float, inventory: float, t: float) -> ASQuotes:
        """Quotes at time ``t`` in ``[0, horizon]``."""
        if not 0.0 <= t <= self.horizon:
            raise ValueError("t must lie in [0, horizon]")
        return as_quotes(
            mid, inventory, gamma=self.gamma, sigma=self.sigma, k=self.k, tau=self.horizon - t
        )


# ----------------------------------------------------------------------- Cartea-Jaimungal
@dataclass(frozen=True, slots=True)
class CarteaJaimungalExecution:
    """Optimal liquidation of ``initial`` units over ``[0, horizon]`` (see the module docstring).

    ``k`` is the temporary impact, ``phi`` the running inventory penalty and ``alpha`` the
    terminal penalty (``math.inf`` forces ``q_T = 0``).  A negative ``initial`` acquires.
    """

    initial: float
    horizon: float
    k: float
    phi: float = 0.0
    alpha: float = math.inf

    def __post_init__(self) -> None:
        _finite("initial", self.initial)
        _finite("horizon", self.horizon, 0.0, open_low=True)
        _finite("k", self.k, 0.0, open_low=True)
        _finite("phi", self.phi, 0.0)
        if self.alpha != math.inf:
            _finite("alpha", self.alpha, 0.0)

    @property
    def rate(self) -> float:
        """``sqrt(phi / k)``, the inverse time scale of the schedule."""
        return math.sqrt(self.phi / self.k)

    @property
    def rho(self) -> float:
        """``(alpha - k g) / (alpha + k g)`` in ``[-1, 1]`` (1 for an infinite terminal penalty)."""
        g = self.rate
        if self.alpha == math.inf:
            return 1.0
        return (self.alpha - self.k * g) / (self.alpha + self.k * g) if g > 0 else 1.0

    def inventory(self, t: float) -> float:
        """Optimal inventory ``q*(t)`` for ``t`` in ``[0, horizon]``."""
        if not 0.0 <= t <= self.horizon:
            raise ValueError("t must lie in [0, horizon]")
        g, rho, big_t = self.rate, self.rho, self.horizon
        if g == 0.0:  # no running penalty: constant speed
            return self.initial - self.speed_at_start() * t
        num = 1.0 - rho * math.exp(-2.0 * g * (big_t - t))
        den = 1.0 - rho * math.exp(-2.0 * g * big_t)
        return self.initial * math.exp(-g * t) * num / den

    def speed_at_start(self) -> float:
        """Speed for ``phi = 0``: ``alpha Q / (k + alpha T)`` (``Q / T`` if alpha is inf)."""
        if self.alpha == math.inf:
            return self.initial / self.horizon
        return self.alpha * self.initial / (self.k + self.alpha * self.horizon)

    def speed(self, t: float, inventory: float) -> float:
        """Feedback trading speed ``nu*(t, q)`` (units per second, positive when selling)."""
        if not 0.0 <= t <= self.horizon:
            raise ValueError("t must lie in [0, horizon]")
        _finite("inventory", inventory)
        tau = self.horizon - t
        g = self.rate
        if g == 0.0:
            if self.alpha == math.inf:
                return inventory / tau if tau > 0 else (0.0 if inventory == 0 else math.inf)
            return self.alpha * inventory / (self.k + self.alpha * tau)
        e = math.exp(-2.0 * g * tau)
        den = 1.0 - self.rho * e
        if den == 0.0:
            return 0.0 if inventory == 0 else math.copysign(math.inf, inventory)
        return g * inventory * (1.0 + self.rho * e) / den

    def schedule(self, steps: int) -> list[float]:
        """Inventories ``q*(t_j)`` at ``steps + 1`` equally spaced times (``j = 0..steps``)."""
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be an integer >= 1")
        return [self.inventory(self.horizon * j / steps) for j in range(steps + 1)]


# ------------------------------------------------------------------ Almgren-Chriss (continuous)
def ac_continuous(
    shares: float,
    horizon: float,
    sigma: float,
    eta: float,
    risk_aversion: float,
    *,
    gamma: float = 0.0,
    epsilon: float = 0.0,
) -> dict[str, Any]:
    """Continuous-time Almgren-Chriss optimum for selling ``shares`` over ``horizon``.

    ``eta`` is the temporary impact (cost ``eta v^2`` per unit time), ``gamma`` the permanent
    impact, ``epsilon`` the half-spread cost per share, ``sigma`` the price volatility and
    ``risk_aversion`` the ``lambda`` of ``E + lambda Var``.  Returns ``kappa``, the callable
    ``holdings(t)``, ``expected_cost`` and ``variance`` of the optimal trajectory::

        E   = gamma X^2 / 2 + epsilon X + eta X^2 kappa [a / (cosh 2a - 1) + coth(a) / 2]
        Var = sigma^2 X^2 [coth(a) / (2 kappa) - T / (2 sinh^2 a)]

    with ``a = kappa T``.  ``risk_aversion = 0`` is the straight line (``E_temp = eta X^2 / T``,
    ``Var = sigma^2 X^2 T / 3``).
    """
    _finite("shares", shares)
    _finite("horizon", horizon, 0.0, open_low=True)
    _finite("sigma", sigma, 0.0)
    _finite("eta", eta, 0.0, open_low=True)
    _finite("risk_aversion", risk_aversion, 0.0)
    _finite("gamma", gamma, 0.0)
    _finite("epsilon", epsilon, 0.0)
    x, big_t = shares, horizon
    kappa = math.sqrt(risk_aversion * sigma * sigma / eta)
    base = 0.5 * gamma * x * x + epsilon * abs(x)
    if kappa * big_t < 1e-4:

        def line(t: float) -> float:
            return x * (big_t - t) / big_t

        holdings: Callable[[float], float] = line
        return {
            "kappa": kappa,
            "holdings": holdings,
            "expected_cost": base + eta * x * x / big_t,
            "variance": sigma * sigma * x * x * big_t / 3.0,
        }
    a = kappa * big_t
    q = math.exp(-2.0 * a)
    coth = (1.0 + q) / (1.0 - q)
    inv_sinh2 = 4.0 * q / (1.0 - q) ** 2  # 1 / sinh(a)^2
    temp = eta * x * x * kappa * (a * inv_sinh2 / 2.0 + coth / 2.0)
    variance = sigma * sigma * x * x * (coth / (2.0 * kappa) - big_t * inv_sinh2 / 2.0)

    def holdings(t: float) -> float:
        if not 0.0 <= t <= big_t:
            raise ValueError("t must lie in [0, horizon]")
        return x * math.exp(-kappa * t) * (1.0 - math.exp(-2.0 * kappa * (big_t - t))) / (1.0 - q)

    return {
        "kappa": kappa,
        "holdings": holdings,
        "expected_cost": base + temp,
        "variance": variance,
    }


# ---------------------------------------------------------------------------- env baselines
def as_maker_policy(
    env: Any,
    *,
    gamma: float,
    k: float,
    sigma_ticks: float,
    horizon_s: float | None = None,
    max_inventory: int | None = None,
    order_size: int | None = None,
) -> Callable[..., int]:
    """Avellaneda-Stoikov as a policy for a ``vietquant/MultiAgentMarket-v0`` market maker.

    The policy reads ``inventory_fraction``, ``time_remaining`` and ``spread_ticks`` from the
    observation, computes the optimal bid and ask depths in ticks (``sigma_ticks`` is the mid's
    volatility in ticks per square-root second, ``k`` in 1/ticks), and picks per side the style
    that is closest: ``improve`` if the optimal depth is more than half a tick inside the touch,
    ``touch`` if within half a tick, else ``back``; a side that would break ``max_inventory`` is
    ``none``.  ``horizon_s``, ``max_inventory`` and ``order_size`` default to the env's config
    (``60``, ``50`` and ``5`` when the config leaves them out).  Build it for the env it plays.
    """
    if getattr(env, "role", None) != "market_maker":
        raise ValueError("as_maker_policy needs a MultiAgentMarketEnv with role 'market_maker'")
    config = getattr(env, "config", {})
    horizon = _finite(
        "horizon_s",
        horizon_s if horizon_s is not None else config.get("horizon_s", 60.0),
        0.0,
        open_low=True,
    )
    cap = int(max_inventory if max_inventory is not None else config.get("max_inventory", 50))
    size = int(order_size if order_size is not None else config.get("order_size", 5))
    _finite("gamma", gamma, 0.0, open_low=True)
    _finite("k", k, 0.0, open_low=True)
    _finite("sigma_ticks", sigma_ticks, 0.0)
    names = tuple(env.action_names)
    index = {name: i for i, name in enumerate(names)}
    obs_names = tuple(env.observation_names)
    inv_at, time_at, spread_at = (
        obs_names.index("inventory_fraction"),
        obs_names.index("time_remaining"),
        obs_names.index("spread_ticks"),
    )

    def style(depth: float, half_spread: float) -> str:
        if depth < half_spread - 0.5:
            return "improve"
        return "touch" if depth <= half_spread + 0.5 else "back"

    def policy(observation: Sequence[float], info: Any = None) -> int:
        inventory = observation[inv_at] * cap
        tau = observation[time_at] * horizon
        quotes = as_quotes(0.0, inventory, gamma=gamma, sigma=sigma_ticks, k=k, tau=tau)
        half = observation[spread_at] / 2.0
        bid = "none" if inventory + size > cap else style(quotes.bid_depth, half)
        ask = "none" if -inventory + size > cap else style(quotes.ask_depth, half)
        return index[f"bid:{bid}/ask:{ask}"]

    return policy
