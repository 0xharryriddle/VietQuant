"""Almgren-Chriss closed forms on a discrete grid: the optimal trajectory, its cost and variance.

Model (Almgren & Chriss 2000): selling ``X`` shares in ``N`` steps of length ``tau`` with
linear permanent impact ``gamma``, linear temporary impact ``eta``, a fixed cost ``epsilon`` per
share and arithmetic price volatility ``sigma``.  The holdings that minimise
``E[cost] + lambda Var[cost]`` are ``x_j = X sinh(kappa (T - t_j)) / sinh(kappa T)`` with
``cosh(kappa tau) = 1 + lambda sigma^2 tau^2 / (2 eta_tilde)`` and
``eta_tilde = eta - gamma tau / 2``.

* :func:`ac_trajectory` -- the optimal holdings ``x_0 .. x_N``.
* :func:`ac_cost_variance` -- expected shortfall and its variance of any schedule.
* :func:`ac_kappa`, :func:`ac_eta_tilde`, :func:`sinh_ratio` -- the pieces, for the multi-asset
  solution in :mod:`vietquant.rl.liquidation`.

:mod:`vietquant.optimal.execution` builds the efficient frontier and the rounded schedules on
these; :mod:`vietquant.rl.liquidation` uses them as the benchmark of its environment.

References: R. Almgren and N. Chriss (2000), "Optimal execution of portfolio transactions",
*Journal of Risk* 3(2):5-39, doi:10.21314/JOR.2001.041.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = ["ac_cost_variance", "ac_eta_tilde", "ac_kappa", "ac_trajectory", "sinh_ratio"]


def sinh_ratio(a: float, b: float) -> float:
    """``sinh(a) / sinh(b)`` for ``0 <= a <= b``, ``b > 0``, without overflow."""
    if a <= 0.0:
        return 0.0
    return math.exp(a - b) * (-math.expm1(-2.0 * a)) / (-math.expm1(-2.0 * b))


def ac_kappa(eta_tilde: float, lam_q: float, tau: float) -> float:
    """Solve ``cosh(kappa tau) = 1 + lam_q tau^2 / (2 eta_tilde)`` (``lam_q = lambda sigma^2``)."""
    if lam_q <= 0.0:
        return 0.0
    return math.acosh(1.0 + 0.5 * lam_q * tau * tau / eta_tilde) / tau


def ac_eta_tilde(eta: float, gamma: float, tau: float) -> float:
    """Temporary impact net of half the permanent impact per step, ``eta - gamma tau / 2``."""
    out = eta - 0.5 * gamma * tau
    if out <= 0.0:
        raise ValueError("temporary impact must exceed gamma * tau / 2 (eta > gamma tau / 2)")
    return out


def ac_trajectory(
    shares: float,
    steps: int,
    horizon: float,
    sigma: float,
    eta: float,
    gamma: float,
    risk_aversion: float,
) -> list[float]:
    """Holdings ``x_0 .. x_N`` minimising ``E + lambda Var`` (Almgren & Chriss 2000, eq. 18).

    ``risk_aversion = 0`` returns the TWAP line.
    """
    tau = horizon / steps
    kappa = ac_kappa(ac_eta_tilde(eta, gamma, tau), risk_aversion * sigma * sigma, tau)
    if kappa == 0.0:
        return [shares * (steps - j) / steps for j in range(steps + 1)]
    big = kappa * horizon
    return [shares * sinh_ratio(kappa * (steps - j) * tau, big) for j in range(steps)] + [0.0]


def ac_cost_variance(
    holdings: Sequence[float],
    horizon: float,
    sigma: float,
    eta: float,
    gamma: float,
    epsilon: float,
) -> tuple[float, float]:
    """Expected shortfall and its variance of a liquidation schedule (any ``x_0 .. x_N``)."""
    steps = len(holdings) - 1
    tau = horizon / steps
    trades = [holdings[k - 1] - holdings[k] for k in range(1, steps + 1)]
    expected = (
        0.5 * gamma * holdings[0] ** 2
        + epsilon * sum(abs(n) for n in trades)
        + (eta - 0.5 * gamma * tau) / tau * sum(n * n for n in trades)
    )
    variance = sigma * sigma * tau * sum(x * x for x in holdings[1:])
    return expected, variance
