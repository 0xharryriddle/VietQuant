"""Dynamic trading with predictable returns and transaction costs (Gârleanu and Pedersen).

Gârleanu and Pedersen, "Dynamic trading with predictable returns and transaction costs",
*Journal of Finance* 68(6), 2309-2340, 2013, DOI 10.1111/jofi.12080.  An investor with risk
aversion ``gamma`` holds ``x_t`` (units of the price: shares, or weights when ``cov`` is the
covariance of returns), the price change has a conditional mean ``mu_t = B f_t`` that loads on
mean-reverting signals ``f_t``,

    f_{t+1} = (I - Phi) f_t + noise,   Phi = diag(phi_1, ..., phi_m),  0 <= phi_k <= 1,

(``phi_k`` is the alpha decay per period of signal ``k``: ``0`` a random-walk signal, ``1`` a
signal that is gone next period), the price change has covariance ``Sigma`` and trading ``dx``
costs ``1/2 dx' Lambda dx`` with ``Lambda`` positive definite (a multidimensional Kyle's lambda).
The investor maximises, with discount factor ``beta = 1 - rho`` per period,

    E sum_t beta^(t+1) (x_t' mu_t - gamma/2 x_t' Sigma x_t)
               - beta^t 1/2 (x_t - x_{t-1})' Lambda (x_t - x_{t-1}).

The value function is quadratic and the optimal policy is **trade partially towards the aim**::

    x_t = x_{t-1} + M (aim_t - x_{t-1}),    aim_t = N f_t

with ``M = (Lambda + beta S)^-1 beta S``, ``S = gamma Sigma + A`` and ``A`` (positive definite,
the curvature of the value function ``-1/2 x'A x``) the fixed point of the parallel sum
``A = Lambda || beta (gamma Sigma + A)``.  The aim portfolio is a weighted average of the current
and the expected future Markowitz portfolios (``N`` has a column per signal):

    N_k = S^-1 (Lambda + beta S - beta (1 - phi_k) Lambda)^-1 (Lambda + beta S) b_k

(``b_k`` the loading of signal ``k``).  With ``Lambda = lambda Sigma`` (cost proportional to risk)
everything is scalar: ``A = a Sigma`` where ``a`` is the positive root of
``beta a^2 + (lambda rho + gamma beta) a - lambda gamma beta = 0`` (the scalar closed form of the
paper, here derived independently),
the trading rate is ``a / lambda`` for every asset and the aim loading of signal ``k`` is
``(gamma Sigma)^-1 b_k`` times ``gamma / (gamma + a) (lambda + beta (gamma + a)) / (lambda (1 -
beta (1 - phi_k)) + beta (gamma + a))``.  For general ``Lambda`` the problem decouples in the basis
that diagonalises ``Sigma`` and ``Lambda`` together (``Sigma = C C'``, ``C^-1 Lambda C^-T = U Theta
U'``): each mode is the scalar problem with ``lambda = theta_i``, so the closed form is exact for
any ``Lambda`` and needs one Cholesky and one symmetric eigendecomposition.

Two principles follow (the paper's abstract): **aim in front of the target** (the aim weights the
expected future Markowitz portfolios, more for persistent signals) and **trade partially towards
the aim**, at a rate set by the cost of trading.  Costs ``lambda -> 0`` give the Markowitz
portfolio traded in one step; a large ``lambda`` slows the trade and, for a fast-decaying signal,
shrinks its aim towards zero faster than the aim of a persistent one.

Not modelled: the cost is quadratic, which approximates a square-root impact only locally;
signals are Gaussian AR(1); ``Sigma``, ``Lambda`` and ``B`` are constant; positions are
unconstrained, so short sales, leverage caps and lot sizes are the caller's.  All inputs are per
period of the rebalancing clock (``Sigma``, ``Lambda``, ``rho`` and ``phi`` per period).  Every
function uses only its arguments.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from vietquant.numerics import LinAlgError, cholesky, eigh, inv

__all__ = [
    "GPPolicy",
    "GPTrader",
    "gp_aim_portfolio",
    "gp_policy",
    "gp_trade_rate",
    "partial_adjust",
]

Matrix = list[list[float]]


def _num(name: str, value: object, low: float = -math.inf, *, open_low: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out) or out < low or (open_low and out <= low):
        bound = f"> {low:g}" if open_low else f">= {low:g}"
        raise ValueError(f"{name} must be a finite number {bound}")
    return out


def _vec(name: str, values: Sequence[float], n: int) -> list[float]:
    out = [_num(name, v) for v in values]
    if len(out) != n:
        raise ValueError(f"{name} must have {n} entries")
    return out


def _matrix(name: str, a: Sequence[Sequence[float]], rows: int, cols: int) -> Matrix:
    if len(a) != rows or any(len(r) != cols for r in a):
        raise ValueError(f"{name} must be a {rows} x {cols} matrix")
    return [[_num(name, v) for v in r] for r in a]


def _matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    cols = list(zip(*b, strict=True))
    return [[math.fsum(x * y for x, y in zip(row, col, strict=True)) for col in cols] for row in a]


def _transpose(a: Sequence[Sequence[float]]) -> Matrix:
    return [list(col) for col in zip(*a, strict=True)]


def _matvec(a: Sequence[Sequence[float]], x: Sequence[float]) -> list[float]:
    return [math.fsum(v * w for v, w in zip(row, x, strict=True)) for row in a]


def _check_primitives(risk_aversion: float, rho: float) -> tuple[float, float]:
    gamma = _num("risk_aversion", risk_aversion, 0.0, open_low=True)
    r = _num("rho", rho, 0.0)
    if r >= 1.0:
        raise ValueError("rho must lie in [0, 1)")
    return gamma, r


def _scalar_a(gamma: float, lam: float, rho: float) -> float:
    """Positive root of ``beta a^2 + (lam rho + gamma beta) a - lam gamma beta = 0``."""
    beta = 1.0 - rho
    b = lam * rho + gamma * beta
    return 2.0 * beta * lam * gamma / (b + math.sqrt(b * b + 4.0 * beta * beta * lam * gamma))


def gp_trade_rate(risk_aversion: float, cost: float, rho: float) -> float:
    """Fraction ``a / lambda`` of the distance to the aim that is traded each period when the
    cost matrix is ``Lambda = lambda Sigma`` (cost proportional to risk).

    ``a`` is the positive root of ``(1 - rho) a^2 + (lambda rho + gamma (1 - rho)) a - lambda
    gamma (1 - rho) = 0`` (Gârleanu and Pedersen 2013).  The rate lies in ``(0, 1)``: it falls
    as the cost ``lambda`` rises, rises with the risk aversion ``gamma`` and with ``rho``, and
    tends to 1 as ``lambda -> 0`` (trade to the aim at once).  All inputs are per period of the
    rebalancing clock; the rate is dimensionless.
    """
    gamma, r = _check_primitives(risk_aversion, rho)
    lam = _num("cost", cost, 0.0, open_low=True)
    return _scalar_a(gamma, lam, r) / lam


@dataclass(frozen=True, slots=True)
class GPPolicy:
    """The Gârleanu-Pedersen policy (see the module docstring).

    ``rate`` is ``M`` (``n x n``) in ``x_t = x_{t-1} + M (aim_t - x_{t-1})``; ``aim_loadings`` is
    ``N`` (``n x m``) in ``aim_t = N f_t``; ``markowitz_loadings`` is ``(gamma Sigma)^-1 B``, the
    zero-cost one-period portfolio ``N`` is compared with; ``curvature`` is ``A``, the (positive
    definite) curvature of the value function ``-1/2 x'A x``.
    """

    rate: Matrix
    aim_loadings: Matrix
    markowitz_loadings: Matrix
    curvature: Matrix
    risk_aversion: float
    rho: float

    @property
    def n_assets(self) -> int:
        return len(self.rate)

    @property
    def n_signals(self) -> int:
        return len(self.aim_loadings[0])

    def _signals(self, signals: Sequence[float]) -> list[float]:
        return _vec("signals", signals, self.n_signals)

    def aim(self, signals: Sequence[float]) -> list[float]:
        """The aim portfolio ``N f`` for the signal values ``f``."""
        return _matvec(self.aim_loadings, self._signals(signals))

    def markowitz(self, signals: Sequence[float]) -> list[float]:
        """The zero-cost, one-period mean-variance portfolio ``(gamma Sigma)^-1 B f``."""
        return _matvec(self.markowitz_loadings, self._signals(signals))

    def step(self, previous: Sequence[float], signals: Sequence[float]) -> list[float]:
        """The next position ``x_{t-1} + M (aim_t - x_{t-1})``."""
        prev = _vec("previous", previous, self.n_assets)
        gap = [a - p for a, p in zip(self.aim(signals), prev, strict=True)]
        return [p + m for p, m in zip(prev, _matvec(self.rate, gap), strict=True)]


def gp_policy(
    cov: Sequence[Sequence[float]],
    loadings: Sequence[Sequence[float]],
    decay: Sequence[float],
    *,
    risk_aversion: float,
    cost: float | Sequence[Sequence[float]],
    rho: float,
) -> GPPolicy:
    """Solve the Gârleanu-Pedersen problem in closed form.

    ``cov`` is the ``n x n`` covariance of the price changes (positive definite), ``loadings``
    the ``n x m`` matrix ``B`` of the expected price change on the ``m`` signals, ``decay`` the
    alpha decay ``phi_k`` in ``[0, 1]`` of each signal per period, ``risk_aversion`` ``gamma > 0``,
    ``rho`` in ``[0, 1)`` the discount rate per period and ``cost`` either a number ``lambda``
    (``Lambda = lambda Sigma``) or the ``n x n`` positive-definite matrix ``Lambda``.  Raises
    ``ValueError`` for a matrix that is not symmetric positive definite.
    """
    n = len(cov)
    if n < 1:
        raise ValueError("cov must not be empty")
    gamma, r = _check_primitives(risk_aversion, rho)
    sigma = _matrix("cov", cov, n, n)
    m = len(decay)
    if m < 1:
        raise ValueError("decay must not be empty")
    phi = [_num("decay", v, 0.0) for v in decay]
    if any(v > 1.0 for v in phi):
        raise ValueError("decay must lie in [0, 1]")
    b = _matrix("loadings", loadings, n, m)
    beta = 1.0 - r
    try:
        c = cholesky(sigma)
    except LinAlgError:
        raise ValueError("cov must be symmetric positive definite") from None
    c_inv = inv(c)
    if isinstance(cost, Mapping):
        raise ValueError("cost must be a number or a matrix")
    if isinstance(cost, int | float) and not isinstance(cost, bool):
        lam = _num("cost", cost, 0.0, open_low=True)
        theta = [lam] * n
        u = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    else:
        big_l = _matrix("cost", cost, n, n)
        for i in range(n):
            for j in range(i):
                if abs(big_l[i][j] - big_l[j][i]) > 1e-8 * (abs(big_l[i][i]) + abs(big_l[j][j])):
                    raise ValueError("cost must be symmetric")
        k = _matmul(_matmul(c_inv, big_l), _transpose(c_inv))
        k = [[0.5 * (k[i][j] + k[j][i]) for j in range(n)] for i in range(n)]
        try:
            theta, u = eigh(k)
        except LinAlgError as exc:
            raise ValueError(f"cost is not usable: {exc}") from None
        if min(theta) <= 0.0:
            raise ValueError("cost must be positive definite")
    t = _matmul(_transpose(c_inv), u)  # x = T y: T' Sigma T = I, T' Lambda T = diag(theta)
    t_inv = _matmul(_transpose(u), _transpose(c))
    a_mode = [_scalar_a(gamma, th, r) for th in theta]
    b_y = _matmul(_transpose(t), b)
    n_y = [
        [
            (theta[i] + beta * (gamma + a_mode[i]))
            / (
                (gamma + a_mode[i])
                * (theta[i] * (1.0 - beta * (1.0 - phi[k])) + beta * (gamma + a_mode[i]))
            )
            * b_y[i][k]
            for k in range(m)
        ]
        for i in range(n)
    ]
    rate_y = [a_mode[i] / theta[i] for i in range(n)]
    rate = _matmul([[t[i][j] * rate_y[j] for j in range(n)] for i in range(n)], t_inv)
    cu = _matmul(c, u)
    curvature = _matmul(
        [[cu[i][j] * a_mode[j] for j in range(n)] for i in range(n)], _transpose(cu)
    )
    return GPPolicy(
        rate=rate,
        aim_loadings=_matmul(t, n_y),
        markowitz_loadings=_matmul(t, [[v / gamma for v in row] for row in b_y]),
        curvature=curvature,
        risk_aversion=gamma,
        rho=r,
    )


def gp_aim_portfolio(
    signals: Sequence[float],
    loadings: Sequence[Sequence[float]],
    decay: Sequence[float],
    cov: Sequence[Sequence[float]],
    *,
    risk_aversion: float,
    cost: float | Sequence[Sequence[float]],
    rho: float,
) -> list[float]:
    """The aim portfolio for the signal values ``signals``: :func:`gp_policy` and
    :meth:`GPPolicy.aim` in one call (a weighted average of the current and expected future
    Markowitz portfolios; slower-decaying signals weigh more)."""
    return gp_policy(cov, loadings, decay, risk_aversion=risk_aversion, cost=cost, rho=rho).aim(
        signals
    )


class GPTrader:
    """A position that follows a :class:`GPPolicy`: :meth:`step` takes the latest signal values
    and moves ``M`` of the way to the aim.  ``initial`` is the starting position (zeros)."""

    def __init__(self, policy: GPPolicy, initial: Sequence[float] | None = None) -> None:
        self.policy = policy
        self._initial = (
            [0.0] * policy.n_assets
            if initial is None
            else _vec("initial", initial, policy.n_assets)
        )
        self.position = list(self._initial)

    def step(self, signals: Sequence[float]) -> list[float]:
        """Update and return the position for the signal values of this period."""
        self.position = self.policy.step(self.position, signals)
        return list(self.position)

    def reset(self) -> None:
        """Back to the initial position."""
        self.position = list(self._initial)


def partial_adjust(
    current: Mapping[str, float], target: Mapping[str, float], rate: float
) -> dict[str, float]:
    """Move ``rate`` of the way from ``current`` to ``target``: ``current + rate (target -
    current)`` per symbol (a missing symbol counts as 0; the union is returned).  ``rate`` in
    ``(0, 1]``; ``1`` returns ``target``.  The scalar-rate form of the Gârleanu-Pedersen
    trade (see :func:`gp_trade_rate`)."""
    r = _num("rate", rate, 0.0, open_low=True)
    if r > 1.0:
        raise ValueError("rate must lie in (0, 1]")
    names = sorted({*current, *target})
    return {
        s: float(current.get(s, 0.0)) + r * (float(target.get(s, 0.0)) - float(current.get(s, 0.0)))
        for s in names
    }
