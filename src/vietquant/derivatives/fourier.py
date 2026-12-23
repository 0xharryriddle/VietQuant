"""Characteristic-function option pricing: COS, Carr-Madan FFT and Lewis integral.

Pure Python (stdlib only).  Models are frozen dataclasses exposing the characteristic function
of the **log-return** ``x = ln(S_T / S_0)`` under the risk-neutral measure,

    ``model.cf(u, t=1.0, r=0.0, q=0.0) = E[exp(i u x)]``,

with the drift ``(r - q) t`` and the martingale (convexity) correction built in, so that
``cf(-1j, t, r, q) = exp((r - q) t)`` holds exactly.  ``model.cumulants(t, r, q)`` returns
``(c1, c2, c4)`` of ``x`` (used to size the COS truncation range).  Because ``x`` is the
log-return, ``cf`` does not depend on ``S_0``.

Models: :class:`BlackScholes`, :class:`Merton`, :class:`Kou`, :class:`Heston`,
:class:`Bates`, :class:`VarianceGamma`, :class:`NIG`, :class:`CGMY`.

Pricers (all take any model; calls are priced by put-call parity where noted):

* :func:`cos_price` -- Fang & Oosterlee (2008) cosine expansion, puts directly, calls by parity.
  The range ``[a, b]`` is ``c1 +- L sqrt(c2 + sqrt(c4))`` and is widened automatically until
  ``E[e^x]`` recovered from the cosine series equals ``e^{(r-q)t}`` and the density vanishes at
  both ends (see :func:`cos_grid`).
* :func:`carr_madan_price` -- Carr & Madan (1999) damped-call FFT with Simpson weights and
  cubic interpolation onto the requested strikes.
* :func:`lewis_price` -- Lewis (2001) single-integral formula by adaptive Gauss-Kronrod.
* :func:`cos_greeks` -- price, delta and gamma by analytic differentiation of the COS sum.

References
----------
* F. Fang, C. W. Oosterlee, "A novel pricing method for European options based on
  Fourier-cosine series expansions", SIAM J. Sci. Comput. 31(2), 826-848 (2008),
  doi:10.1137/080718061.
* P. Carr, D. Madan, "Option valuation using the fast Fourier transform", J. Comput. Finance
  2(4), 61-73 (1999), doi:10.21314/JCF.1999.043.
* A. Lewis, "A simple option formula for general jump-diffusion and other exponential Levy
  processes", SSRN 282110 (2001).
* S. Heston, Rev. Financ. Stud. 6(2), 327-343 (1993), doi:10.1093/rfs/6.2.327;
  H. Albrecher, P. Mayer, W. Schoutens, J. Tistaert, "The little Heston trap", Wilmott
  (Jan 2007), 83-92.
* D. Bates, Rev. Financ. Stud. 9(1), 69-107 (1996), doi:10.1093/rfs/9.1.69.
* R. Merton, J. Financ. Econ. 3, 125-144 (1976); S. Kou, Manag. Sci. 48(8), 1086-1101 (2002),
  doi:10.1287/mnsc.48.8.1086.166.
* D. Madan, P. Carr, E. Chang, Eur. Finance Rev. 2, 79-105 (1998) (variance gamma);
  O. Barndorff-Nielsen, Scand. J. Stat. 24, 1-13 (1997) (NIG);
  P. Carr, H. Geman, D. Madan, M. Yor, J. Bus. 75(2), 305-333 (2002) (CGMY).

Units: ``t`` in years, ``r`` and ``q`` continuously compounded annual rates, prices in the
units of ``s``.  Nothing here looks ahead; every function is a pure function of its inputs.
"""

from __future__ import annotations

import cmath
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from vietquant.derivatives.pricing import Kind
from vietquant.numerics.fft import fft
from vietquant.numerics.quadrature import quad

__all__ = [
    "NIG",
    "Bates",
    "BlackScholes",
    "CGMY",
    "CharacteristicModel",
    "CosGrid",
    "Heston",
    "Kou",
    "Merton",
    "VarianceGamma",
    "carr_madan_price",
    "cos_greeks",
    "cos_grid",
    "cos_price",
    "lewis_price",
]


class CharacteristicModel(Protocol):
    """Anything with a log-return characteristic function and cumulants."""

    def cf(self, u: complex, t: float = 1.0, r: float = 0.0, q: float = 0.0) -> complex: ...

    def cumulants(
        self, t: float = 1.0, r: float = 0.0, q: float = 0.0
    ) -> tuple[float, float, float]: ...


# ----------------------------------------------------------------------------- validation
def _pos(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be positive and finite, got {value!r}")


def _nonneg(name: str, value: float) -> None:
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f"{name} must be nonnegative and finite, got {value!r}")


def _real(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


def _check_time(t: float) -> None:
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError(f"t must be positive and finite, got {t!r}")


def _check_kind(kind: str) -> None:
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")


def _check_market(
    s: float, strikes: Sequence[float], t: float, r: float, q: float, kind: str
) -> None:
    _check_kind(kind)
    _pos("s", s)
    _check_time(t)
    _real("r", r)
    _real("q", q)
    if len(strikes) == 0:
        raise ValueError("strikes must be non-empty")
    for k in strikes:
        _pos("strike", k)


def _clog1p(z: complex) -> complex:
    """Accurate complex ``log(1 + z)`` (Kahan's trick); the stdlib has no ``log1p`` for complex."""
    w = 1.0 + z
    if w == 1.0:
        return z
    return cmath.log(w) * (z / (w - 1.0))


# --------------------------------------------------------------------------------- Levy models
class _Levy:
    """Exponential Levy model ``S_T = S_0 exp((r - q - omega) t + X_t)``.

    Subclasses give the characteristic exponent ``psi(u) = ln E exp(i u X_1)`` and the first,
    second and fourth cumulants of ``X_1``; ``omega = psi(-i)`` is the convexity correction.
    """

    def _psi(self, u: complex) -> complex:
        raise NotImplementedError

    def _moments(self) -> tuple[float, float, float]:
        raise NotImplementedError

    def _omega(self) -> float:
        return self._psi(-1j).real

    def cf(self, u: complex, t: float = 1.0, r: float = 0.0, q: float = 0.0) -> complex:
        """``E[exp(i u ln(S_T/S_0))]`` including drift and martingale correction."""
        _check_time(t)
        return cmath.exp(t * (1j * u * (r - q - self._omega()) + self._psi(u)))

    def cumulants(
        self, t: float = 1.0, r: float = 0.0, q: float = 0.0
    ) -> tuple[float, float, float]:
        """``(c1, c2, c4)`` of ``ln(S_T/S_0)`` in closed form."""
        _check_time(t)
        m1, m2, m4 = self._moments()
        return t * (r - q - self._omega() + m1), t * m2, t * m4


@dataclass(frozen=True)
class BlackScholes(_Levy):
    """Geometric Brownian motion with volatility ``sigma``."""

    sigma: float

    def __post_init__(self) -> None:
        _pos("sigma", self.sigma)

    def _psi(self, u: complex) -> complex:
        return -0.5 * self.sigma**2 * u * u

    def _moments(self) -> tuple[float, float, float]:
        return 0.0, self.sigma**2, 0.0


@dataclass(frozen=True)
class Merton(_Levy):
    """Merton (1976) jump diffusion; jump log-size ``N(mu_j, sigma_j^2)`` at rate ``lam``.

    Same parametrisation as :func:`vietquant.derivatives.pricing.merton_price`
    (``jump_intensity=lam``, ``jump_mean=mu_j``, ``jump_std=sigma_j``).
    """

    sigma: float
    lam: float
    mu_j: float
    sigma_j: float

    def __post_init__(self) -> None:
        _pos("sigma", self.sigma)
        _nonneg("lam", self.lam)
        _real("mu_j", self.mu_j)
        _nonneg("sigma_j", self.sigma_j)

    def _psi(self, u: complex) -> complex:
        jump = cmath.exp(1j * u * self.mu_j - 0.5 * self.sigma_j**2 * u * u) - 1.0
        return -0.5 * self.sigma**2 * u * u + self.lam * jump

    def _moments(self) -> tuple[float, float, float]:
        m, v = self.mu_j, self.sigma_j**2
        return (
            self.lam * m,
            self.sigma**2 + self.lam * (m * m + v),
            self.lam * (m**4 + 6.0 * m * m * v + 3.0 * v * v),
        )


@dataclass(frozen=True)
class Kou(_Levy):
    """Kou (2002) double-exponential jump diffusion.

    Jumps arrive at rate ``lam``; with probability ``p`` the log-jump is ``Exp(eta1)``
    (upward, needs ``eta1 > 1`` for ``E[S_T]`` to exist) and otherwise ``-Exp(eta2)``.
    """

    sigma: float
    lam: float
    p: float
    eta1: float
    eta2: float

    def __post_init__(self) -> None:
        _pos("sigma", self.sigma)
        _nonneg("lam", self.lam)
        if not (math.isfinite(self.p) and 0.0 <= self.p <= 1.0):
            raise ValueError(f"p must lie in [0, 1], got {self.p!r}")
        if not (math.isfinite(self.eta1) and self.eta1 > 1.0):
            raise ValueError(f"eta1 must exceed 1, got {self.eta1!r}")
        _pos("eta2", self.eta2)

    def _psi(self, u: complex) -> complex:
        up = self.p * self.eta1 / (self.eta1 - 1j * u)
        dn = (1.0 - self.p) * self.eta2 / (self.eta2 + 1j * u)
        return -0.5 * self.sigma**2 * u * u + self.lam * (up + dn - 1.0)

    def _moments(self) -> tuple[float, float, float]:
        def jm(n: int) -> float:
            f = math.factorial(n)
            return self.p * f / self.eta1**n + (1.0 - self.p) * (-1.0) ** n * f / self.eta2**n

        return self.lam * jm(1), self.sigma**2 + self.lam * jm(2), self.lam * jm(4)


@dataclass(frozen=True)
class VarianceGamma(_Levy):
    """Variance gamma (Madan-Carr-Chang 1998): ``X = theta G + sigma W(G)``.

    ``G`` is a gamma subordinator with mean ``t`` and variance ``nu t``.

    Needs ``1 - theta nu - sigma^2 nu / 2 > 0`` (finite ``E[S_T]``).
    """

    sigma: float
    theta: float
    nu: float

    def __post_init__(self) -> None:
        _pos("sigma", self.sigma)
        _real("theta", self.theta)
        _pos("nu", self.nu)
        if 1.0 - self.theta * self.nu - 0.5 * self.sigma**2 * self.nu <= 0.0:
            raise ValueError("variance gamma needs 1 - theta*nu - sigma^2*nu/2 > 0")

    def _psi(self, u: complex) -> complex:
        w = 1.0 - 1j * u * self.theta * self.nu + 0.5 * self.sigma**2 * self.nu * u * u
        return -cmath.log(w) / self.nu

    def _moments(self) -> tuple[float, float, float]:
        s2, th, nu = self.sigma**2, self.theta, self.nu
        return (
            th,
            s2 + nu * th * th,
            3.0 * (s2 * s2 * nu + 4.0 * s2 * th * th * nu * nu + 2.0 * th**4 * nu**3),
        )


@dataclass(frozen=True)
class NIG(_Levy):
    """Normal inverse Gaussian (Barndorff-Nielsen 1997).

    Needs ``alpha > |beta + 1|`` and ``delta > 0`` (``E[S_T]`` finite)."""

    alpha: float
    beta: float
    delta: float

    def __post_init__(self) -> None:
        _pos("alpha", self.alpha)
        _real("beta", self.beta)
        _pos("delta", self.delta)
        if self.alpha <= abs(self.beta):
            raise ValueError("NIG needs alpha > |beta|")
        if self.alpha <= abs(self.beta + 1.0):
            raise ValueError("NIG needs alpha > |beta + 1| so that E[S_T] is finite")

    def _psi(self, u: complex) -> complex:
        gamma = math.sqrt(self.alpha**2 - self.beta**2)
        return self.delta * (gamma - cmath.sqrt(self.alpha**2 - (self.beta + 1j * u) ** 2))

    def _moments(self) -> tuple[float, float, float]:
        a, b, d = self.alpha, self.beta, self.delta
        g = math.sqrt(a * a - b * b)
        return d * b / g, d * a * a / g**3, 3.0 * d * a * a * (a * a + 4.0 * b * b) / g**7


@dataclass(frozen=True)
class CGMY(_Levy):
    """CGMY / KoBoL tempered stable process (Carr-Geman-Madan-Yor 2002).

    Levy density ``C exp(-G|x|)/|x|^(1+Y)`` for ``x<0`` and ``C exp(-M x)/x^(1+Y)`` for
    ``x>0``.  Needs ``C, G > 0``, ``M > 1``, ``0 < Y < 2`` and ``Y != 1``.
    """

    c: float
    g: float
    m: float
    y: float

    def __post_init__(self) -> None:
        _pos("c", self.c)
        _pos("g", self.g)
        if not (math.isfinite(self.m) and self.m > 1.0):
            raise ValueError(f"m must exceed 1, got {self.m!r}")
        if not (math.isfinite(self.y) and 0.0 < self.y < 2.0) or self.y == 1.0:
            raise ValueError(f"y must lie in (0, 2) and differ from 1, got {self.y!r}")

    def _psi(self, u: complex) -> complex:
        c, g, m, y = self.c, self.g, self.m, self.y
        return c * math.gamma(-y) * ((m - 1j * u) ** y - m**y + (g + 1j * u) ** y - g**y)

    def _moments(self) -> tuple[float, float, float]:
        c, g, m, y = self.c, self.g, self.m, self.y

        def kap(n: int) -> float:
            return c * math.gamma(n - y) * (m ** (y - n) + (-1.0) ** n * g ** (y - n))

        return kap(1), kap(2), kap(4)


# ------------------------------------------------------------------------------ Heston, Bates
def _heston_exponent(
    v0: float, kappa: float, theta: float, sigma: float, rho: float, u: complex, t: float
) -> tuple[complex, complex]:
    """Heston ``ln phi`` without the ``i u (r-q) t`` drift, and ``d ln phi / d v0``.

    Albrecher et al. "little trap" form.  ``beta - d`` is computed as
    ``-sigma^2 (u^2 + i u) / (beta + d)`` when ``Re beta >= 0`` (no cancellation, accurate for
    small ``sigma``) and the logarithm uses :func:`_clog1p`.
    """
    s2 = sigma * sigma
    beta = kappa - 1j * rho * sigma * u
    w = u * u + 1j * u
    d = cmath.sqrt(beta * beta + s2 * w)
    if beta.real >= 0.0:
        qq = -w / (beta + d)  # (beta - d) / sigma^2
    else:
        qq = (beta - d) / s2
    g = s2 * qq / (beta + d)
    e = cmath.exp(-d * t)
    ge = g * e
    log_term = _clog1p(-ge) - _clog1p(-g)
    d_v0 = qq * (1.0 - e) / (1.0 - ge)
    return kappa * theta * (qq * t - 2.0 / s2 * log_term) + v0 * d_v0, d_v0


@dataclass(frozen=True)
class Heston:
    """Heston (1993) stochastic volatility ``dv = kappa (theta - v) dt + sigma sqrt(v) dW2``.

    ``v0`` initial variance, ``kappa`` mean-reversion speed, ``theta`` long-run variance,
    ``sigma`` vol of vol, ``rho`` spot/variance correlation.
    """

    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float

    def __post_init__(self) -> None:
        _nonneg("v0", self.v0)
        _pos("kappa", self.kappa)
        _pos("theta", self.theta)
        _pos("sigma", self.sigma)
        if not (math.isfinite(self.rho) and -1.0 < self.rho < 1.0):
            raise ValueError(f"rho must lie in (-1, 1), got {self.rho!r}")

    def _log_cf(self, u: complex, t: float) -> tuple[complex, complex]:
        return _heston_exponent(self.v0, self.kappa, self.theta, self.sigma, self.rho, u, t)

    def cf(self, u: complex, t: float = 1.0, r: float = 0.0, q: float = 0.0) -> complex:
        """``E[exp(i u ln(S_T/S_0))]`` (drift ``(r-q) t`` included; martingale by construction)."""
        _check_time(t)
        return cmath.exp(1j * u * (r - q) * t + self._log_cf(u, t)[0])

    def cf_dv0(self, u: complex, t: float = 1.0, r: float = 0.0, q: float = 0.0) -> complex:
        """``d cf / d v0`` (the CF is ``exp(v0 D(u) + ...)``, so this is ``cf * D``)."""
        _check_time(t)
        log_cf, d_v0 = self._log_cf(u, t)
        return cmath.exp(1j * u * (r - q) * t + log_cf) * d_v0

    def cumulants(
        self, t: float = 1.0, r: float = 0.0, q: float = 0.0
    ) -> tuple[float, float, float]:
        """``(c1, c2, c4)`` from the Taylor coefficients of the cumulant generating function.

        ``ln cf(-i z)`` is analytic near ``z = 0`` (inside the moment-explosion point); its Taylor
        coefficients are recovered with a 32-point discrete Fourier transform on a circle, ``c_n =
        n! a_n``.  The radius starts at ``0.05 / max(1, sqrt(t))`` and is halved until ``c1``
        equals its exact value ``(r-q) t - E[int v]/2`` (+ jump drift for Bates) and ``c2`` is
        stable between two radii; this catches circles that cross the explosion point.
        ``c1`` is returned in closed form.  (The closed-form ``c2`` printed in Fang & Oosterlee
        2008, Table 11, is wrong and can go negative, so it is not used.)
        """
        _check_time(t)
        mean = self._mean_log(t, r, q)
        radius = 0.05 / max(1.0, math.sqrt(t))
        prev = None
        for _ in range(24):
            c = _taylor_cumulants(lambda u: self.cf(u, t, r, q), radius)
            if (
                abs(c[0] - mean) <= 1e-8 * max(1.0, abs(mean))
                and prev is not None
                and abs(c[1] - prev[1]) <= 1e-6 * abs(c[1])
            ):
                return mean, c[1], c[2]
            prev = c
            radius *= 0.5
        raise ValueError("Heston cumulants did not stabilise (moment explosion too close to 0)")

    def _mean_log(self, t: float, r: float, q: float) -> float:
        """Exact ``E[ln(S_T/S_0)] = (r-q) t - E[integrated variance] / 2``."""
        mean_var = (
            self.theta * t + (self.v0 - self.theta) * (1.0 - math.exp(-self.kappa * t)) / self.kappa
        )
        return (r - q) * t - 0.5 * mean_var


@dataclass(frozen=True)
class Bates(Heston):
    """Bates (1996): Heston plus independent Merton jumps.

    Jumps arrive at rate ``lam`` with log-size ``N(mu_j, sigma_j^2)``."""

    lam: float
    mu_j: float
    sigma_j: float

    def __post_init__(self) -> None:
        Heston.__post_init__(self)
        _nonneg("lam", self.lam)
        _real("mu_j", self.mu_j)
        _nonneg("sigma_j", self.sigma_j)

    def _mean_log(self, t: float, r: float, q: float) -> float:
        kbar = math.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1.0
        return Heston._mean_log(self, t, r, q) + self.lam * t * (self.mu_j - kbar)

    def _log_cf(self, u: complex, t: float) -> tuple[complex, complex]:
        log_cf, d_v0 = Heston._log_cf(self, u, t)
        kbar = math.exp(self.mu_j + 0.5 * self.sigma_j**2) - 1.0
        jump = cmath.exp(1j * u * self.mu_j - 0.5 * self.sigma_j**2 * u * u) - 1.0 - 1j * u * kbar
        return log_cf + t * self.lam * jump, d_v0


def _taylor_cumulants(cf, radius: float, points: int = 32) -> tuple[float, float, float]:
    """``(c1, c2, c4)`` of a distribution from its CF via the Cauchy / DFT formula."""
    zs = [radius * cmath.exp(2j * math.pi * j / points) for j in range(points)]
    gs = [cmath.log(cf(-1j * z)) for z in zs]  # ln E exp(z x)

    def coef(n: int) -> float:
        acc = sum(g * cmath.exp(-2j * math.pi * j * n / points) for j, g in enumerate(gs))
        return (acc / (points * radius**n)).real

    return coef(1), 2.0 * coef(2), 24.0 * coef(4)


# ------------------------------------------------------------------------------------ COS
@dataclass(frozen=True)
class CosGrid:
    """Truncation range and cosine-series terms of the density of ``x = ln(S_T/S_0)``.

    ``terms[k] = cf(u_k) exp(-i u_k a)`` with ``u_k = k pi / (b - a)`` and the ``k = 0`` term
    halved (the ``Sigma'`` of Fang & Oosterlee), so sums are plain.
    """

    a: float
    b: float
    n: int
    L: float
    u: tuple[float, ...]
    terms: tuple[complex, ...]
    mgf_defect: float
    moment_defect: float
    series_defect: float


def _chi_psi(uk: float, a: float, b: float, c: float, d: float) -> tuple[float, float]:
    """Fang-Oosterlee ``chi_k(c, d)`` and ``psi_k(c, d)`` for ``u_k = k pi/(b-a)``."""
    ed, ec = math.exp(d), math.exp(c)
    if uk == 0.0:
        return ed - ec, d - c
    sd, cd = math.sin(uk * (d - a)), math.cos(uk * (d - a))
    sc, cc = math.sin(uk * (c - a)), math.cos(uk * (c - a))
    chi = (cd * ed - cc * ec + uk * (sd * ed - sc * ec)) / (1.0 + uk * uk)
    return chi, (sd - sc) / uk


def _square_moment(uk: float, a: float, b: float) -> float:
    """``int_a^b x^2 cos(u_k (x - a)) dx`` in closed form (``u_k = k pi / (b - a)``)."""
    if uk == 0.0:
        return (b**3 - a**3) / 3.0
    # antiderivative of x^2 cos(u(x-a)): x^2 sin/u + 2x cos/u^2 - 2 sin/u^3 ; sin(u(b-a)) = 0
    return 2.0 * b * math.cos(uk * (b - a)) / uk**2 - 2.0 * a / uk**2


def cos_grid(
    model: CharacteristicModel,
    t: float,
    r: float = 0.0,
    q: float = 0.0,
    *,
    n: int = 256,
    L: float = 12.0,
    tol: float = 1e-10,
    max_widen: int = 8,
) -> CosGrid:
    """Build the COS grid for one expiry, widening the range until it is self-consistent.

    The range is ``c1 +- L sqrt(c2 + sqrt(c4))``.  Two tail-mass estimates are computed from the
    cosine series itself: ``|E[e^x] - e^{(r-q)t}| e^{-b} / e^{(r-q)t}`` (the mass beyond ``b``
    weighted by ``e^x >= e^b``; a lost right tail breaks the martingale property) and
    ``|E[x^2] - c2 - c1^2| / min(a^2, b^2)`` (mass beyond either end weighted by ``x^2``).
    The grid is accepted when both are at most ``tol`` (``CosGrid.mgf_defect`` and
    ``CosGrid.moment_defect``).  ``|cf|`` over the last eight terms (``CosGrid.series_defect``,
    the size of the discarded coefficients; the put price error is about ``2e-5 K`` times it)
    must be at most ``1e3 tol``.  While the series has not converged only ``n`` doubles (the range
    defects are meaningless then); once it has, a failing range check also grows ``L`` by 1.5.
    After ``max_widen`` rounds ``ValueError`` is raised if the range check still fails, and a
    ``RuntimeWarning`` is issued if only the series is unconverged.  ``ValueError`` is also
    raised, before ``exp`` can overflow, when the upper end ``b`` exceeds 700.
    The cumulants come from ``model.cumulants``, so the range depends on ``t, r, q`` but not on
    the strike.  Densities with a cusp (variance gamma at short
    maturity) need a larger ``n`` than the default for 1e-8 accuracy.
    """
    _check_time(t)
    _real("r", r)
    _real("q", q)
    if n < 8 or not (math.isfinite(L) and L > 0.0) or tol <= 0.0:
        raise ValueError("cos_grid needs n >= 8, L > 0 and tol > 0")
    c1, c2, c4 = model.cumulants(t, r, q)
    width = math.sqrt(max(c2, 0.0) + math.sqrt(max(c4, 0.0)))
    if not (math.isfinite(c1) and width > 0.0):
        raise ValueError("model cumulants are not finite or the variance is zero")
    target = math.exp((r - q) * t)
    for attempt in range(max_widen + 1):
        a, b = c1 - L * width, c1 + L * width
        if b > 700.0:
            raise ValueError(
                f"COS range upper end {b:.0f} would overflow exp(b); the model has too heavy a "
                "right tail for this maturity (reduce L or t)"
            )
        span = b - a
        us = tuple(k * math.pi / span for k in range(n))
        terms = [model.cf(u, t, r, q) * cmath.exp(-1j * u * a) for u in us]
        terms[0] *= 0.5
        mgf = 0.0
        sec = 0.0
        for u, f in zip(us, terms, strict=True):
            mgf += f.real * _chi_psi(u, a, b, a, b)[0]
            sec += f.real * _square_moment(u, a, b)
        mgf *= 2.0 / span
        sec *= 2.0 / span
        mgf_defect = abs(mgf - target) / target * math.exp(-b)
        moment_defect = abs(sec - (c2 + c1 * c1)) / max(min(a * a, b * b), 1e-12)
        series_defect = max(abs(f) for f in terms[-8:])
        if not all(map(math.isfinite, (mgf_defect, moment_defect, series_defect))):
            raise ValueError("characteristic function is not finite on the COS grid")
        range_ok = mgf_defect <= tol and moment_defect <= tol
        series_ok = series_defect <= 1e3 * tol
        grid = CosGrid(a, b, n, L, us, tuple(terms), mgf_defect, moment_defect, series_defect)
        if range_ok and series_ok:
            return grid
        if attempt == max_widen:
            break
        n *= 2
        if series_ok:  # the range defects are only meaningful once the series has converged
            L *= 1.5
    if not range_ok:
        raise ValueError(
            f"COS range check failed (E[e^x] defect {mgf_defect:.2e}, E[x^2] defect "
            f"{moment_defect:.2e}, series defect {series_defect:.2e}); the model may lack the "
            "required exponential moment, n may be too small, or tol is too tight; lewis_price "
            "integrates without a truncation range"
        )
    warnings.warn(
        f"COS series not converged: |cf| at the last terms is {series_defect:.2e} > {1e3 * tol:.0e}"
        f" with n={grid.n}; raise n (densities with a cusp converge algebraically)",
        RuntimeWarning,
        stacklevel=2,
    )
    return grid


def _cos_put(
    grid: CosGrid,
    s: float,
    k: float,
    disc: float,
    terms: Sequence[complex] | None = None,
) -> tuple[float, float, float]:
    """Undiscounted-by-dividend put value, ``dP/dS`` and ``d2P/dS2`` from a COS grid.

    ``disc = e^{-rt}``.  With ``d = clip(ln(K/S), a, b)`` the payoff coefficients are
    ``V_k = 2/(b-a) [K psi_k(a,d) - S chi_k(a,d)]``; ``dV_k/dS = -2/(b-a) chi_k(a,d)`` and, for
    ``a < d < b``, ``d2V_k/dS2 = 2/(b-a) cos(u_k (d-a)) K / S^2``.  ``terms`` overrides the
    CF terms (used for ``d/dv0``).
    """
    a, b = grid.a, grid.b
    span = b - a
    d = min(max(math.log(k / s), a), b)
    inside = a < math.log(k / s) < b
    price = delta = gamma = 0.0
    use = grid.terms if terms is None else terms
    for uk, f in zip(grid.u, use, strict=True):
        chi, psi = _chi_psi(uk, a, b, a, d)
        re = f.real
        price += re * (k * psi - s * chi)
        delta -= re * chi
        if inside:
            gamma += re * math.cos(uk * (d - a))
    scale = 2.0 / span * disc
    return price * scale, delta * scale, gamma * scale * k / (s * s)


def cos_price(
    model: CharacteristicModel,
    s: float,
    strikes: Sequence[float],
    t: float,
    r: float = 0.0,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    n: int = 256,
    L: float = 12.0,
    tol: float = 1e-10,
) -> list[float]:
    """European option prices by the COS method (Fang & Oosterlee 2008), one per strike.

    ``s`` spot, ``strikes`` in the same units, ``t`` years, ``r``/``q`` continuous rates.
    Puts are summed directly and calls follow from put-call parity
    ``C = P + s e^{-qt} - K e^{-rt}`` (the direct call sum loses digits to ``e^b`` growth).
    One characteristic-function pass serves all strikes.  See :func:`cos_grid` for ``n``,
    ``L`` (start values; both grow automatically) and ``tol``.  No look-ahead.
    """
    _check_market(s, strikes, t, r, q, kind)
    grid = cos_grid(model, t, r, q, n=n, L=L, tol=tol)
    disc = math.exp(-r * t)
    out: list[float] = []
    for k in strikes:
        put = _cos_put(grid, s, k, disc)[0]
        out.append(put if kind == "put" else put + s * math.exp(-q * t) - k * disc)
    return out


def cos_greeks(
    model: CharacteristicModel,
    s: float,
    strike: float,
    t: float,
    r: float = 0.0,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    n: int = 256,
    L: float = 12.0,
    tol: float = 1e-10,
) -> tuple[float, float, float]:
    """``(price, delta, gamma)`` by analytic differentiation of the COS sum in ``s``.

    The spot enters only through the payoff coefficients, so no finite differences are needed.
    ``delta = dV/dS`` and ``gamma = d2V/dS2`` (``gamma`` is identical for calls and puts).
    """
    _check_market(s, [strike], t, r, q, kind)
    grid = cos_grid(model, t, r, q, n=n, L=L, tol=tol)
    disc = math.exp(-r * t)
    put, dput, gamma = _cos_put(grid, s, strike, disc)
    if kind == "put":
        return put, dput, gamma
    return put + s * math.exp(-q * t) - strike * disc, dput + math.exp(-q * t), gamma


# ------------------------------------------------------------------------------- Carr-Madan
def _interp4(xs0: float, h: float, ys: Sequence[float], x: float) -> float:
    """Cubic Lagrange interpolation on the uniform grid ``xs0 + h j``."""
    pos = (x - xs0) / h
    j = min(max(int(math.floor(pos)) - 1, 0), len(ys) - 4)
    f = pos - j
    w = (
        -(f - 1.0) * (f - 2.0) * (f - 3.0) / 6.0,
        f * (f - 2.0) * (f - 3.0) / 2.0,
        -f * (f - 1.0) * (f - 3.0) / 2.0,
        f * (f - 1.0) * (f - 2.0) / 6.0,
    )
    return sum(wi * ys[j + i] for i, wi in enumerate(w))


def carr_madan_price(
    model: CharacteristicModel,
    s: float,
    strikes: Sequence[float],
    t: float,
    r: float = 0.0,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    alpha: float = 1.5,
    n: int = 65536,
    eta: float = 0.1,
) -> list[float]:
    """Carr-Madan (1999) FFT prices: damped call ``e^{alpha k} C(k)`` transformed on ``n`` nodes.

    ``alpha > 0`` is the damping exponent (needs ``E[(S_T/S_0)^{alpha+1}] < inf``, otherwise
    the characteristic function is not finite and ``ValueError`` is raised), ``eta`` the
    frequency spacing (integration range ``[0, n eta]``, Simpson weights) and the log-strike
    spacing is ``2 pi / (n eta)``.  ``n`` must be a power of two for speed but any length works.
    Log-strikes ``ln(K/s)`` are interpolated cubically; strikes outside the grid raise.
    Puts by parity.  Errors against :func:`lewis_price` are below ``1e-8 s`` for the
    defaults (log-strike spacing 0.001, Simpson error grows with ``eta``); use
    :func:`cos_price` when more is needed.
    """
    _check_market(s, strikes, t, r, q, kind)
    if not (math.isfinite(alpha) and alpha > 0.0 and eta > 0.0 and n >= 16):
        raise ValueError("carr_madan_price needs alpha > 0, eta > 0 and n >= 16")
    moment = model.cf(-1j * (alpha + 1.0), t, r, q)  # E[(S_T/S_0)^(alpha+1)]
    floor = math.exp((alpha + 1.0) * (r - q) * t)  # Jensen lower bound
    if not (
        cmath.isfinite(moment)
        and moment.real >= floor * (1.0 - 1e-9)
        and abs(moment.imag) <= 1e-8 * moment.real
    ):
        raise ValueError(f"moment of order {alpha + 1:g} does not exist: reduce alpha")
    lam = 2.0 * math.pi / (n * eta)
    b = 0.5 * n * lam
    disc = math.exp(-r * t)
    sig = []
    for j in range(n):
        v = j * eta
        w = (eta / 3.0) * (3.0 + (-1.0) ** (j + 1) - (1.0 if j == 0 else 0.0))
        z = v - (alpha + 1.0) * 1j
        den = alpha * alpha + alpha - v * v + 1j * (2.0 * alpha + 1.0) * v
        val = disc * model.cf(z, t, r, q) / den
        if not (math.isfinite(val.real) and math.isfinite(val.imag)):
            raise ValueError("characteristic function not finite: reduce alpha")
        sig.append(cmath.exp(1j * b * v) * val * w)
    spec = fft(sig)
    ks = [-b + lam * m for m in range(n)]
    calls = [math.exp(-alpha * ks[m]) / math.pi * spec[m].real for m in range(n)]
    out: list[float] = []
    for k in strikes:
        lk = math.log(k / s)
        if not (ks[1] <= lk <= ks[-2]):
            raise ValueError(f"strike {k} outside the FFT log-strike grid; increase n or eta")
        call = s * _interp4(ks[0], lam, calls, lk)
        out.append(call if kind == "call" else call - s * math.exp(-q * t) + k * disc)
    return out


# ------------------------------------------------------------------------------------ Lewis
def lewis_price(
    model: CharacteristicModel,
    s: float,
    strikes: Sequence[float],
    t: float,
    r: float = 0.0,
    q: float = 0.0,
    kind: Kind = "call",
    *,
    abs_tol: float = 1e-9,
    rel_tol: float = 1e-10,
    max_intervals: int = 20000,
) -> list[float]:
    """Lewis (2001) single-integral prices, one adaptive quadrature per strike.

    ``C = e^{-rt} [F - sqrt(F K) / pi * int_0^inf Re(e^{i u X} phi~(u - i/2)) / (u^2 + 1/4) du]``
    with ``F = s e^{(r-q)t}``, ``X = ln(F/K)`` and ``phi~`` the CF of ``ln(S_T/F)``.  The
    contour ``Im u = -1/2`` only needs ``E[sqrt(S_T/F)] < inf``, so it works where the
    Carr-Madan damping exponent would be too large.  The integral runs to the first power of
    two ``U`` (at most ``1e6``) where the integrand envelope is below ``1e-15``.  Slowly decaying
    oscillatory integrands (variance gamma with ``t/nu`` near 0) need many intervals;
    ``QuadratureError`` (a ``ValueError``) is raised if ``max_intervals`` is exhausted, in which
    case use :func:`cos_price`.  Puts by parity.
    """
    _check_market(s, strikes, t, r, q, kind)
    fwd = s * math.exp((r - q) * t)
    disc = math.exp(-r * t)
    drift = (r - q) * t
    # integration limit: first power of two where the integrand envelope is below 1e-15
    upper = 4.0
    while (
        upper < 1e6
        and max(abs(model.cf(w - 0.5j, t, r, q)) / (w * w + 0.25) for w in (upper, 1.37 * upper))
        > 1e-15
    ):
        upper *= 2.0
    out: list[float] = []
    for k in strikes:
        x = math.log(fwd / k)

        def integrand(u: float, x: float = x) -> float:
            w = u - 0.5j
            phi = model.cf(w, t, r, q) * cmath.exp(-1j * w * drift)
            return (cmath.exp(1j * u * x) * phi).real / (u * u + 0.25)

        integral = quad(
            integrand, 0.0, upper, abs_tol=abs_tol, rel_tol=rel_tol, max_intervals=max_intervals
        )
        call = disc * (fwd - math.sqrt(fwd * k) / math.pi * integral)
        out.append(call if kind == "call" else call - s * math.exp(-q * t) + k * disc)
    return out
