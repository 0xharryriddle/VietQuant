"""Copulas: bivariate families, Gaussian/t in any dimension, fitting, selection, pairs signals.

Bivariate families (``Copula``): Gaussian, Student-t, Clayton, Gumbel, Frank and Joe, with
the 90/180/270 degree rotations for Clayton, Gumbel and Joe (180 = survival copula).  Every
copula offers ``cdf``, ``pdf``/``logpdf``, the conditional distribution functions
(h-functions) and their inverses, seeded sampling, Kendall's tau and Spearman's rho, and tail
dependence coefficients.  Fitting is canonical maximum likelihood (CML) on pseudo-observations
``rank / (n + 1)`` with AIC/BIC selection (``select_copula``).  ``EllipticalCopula`` covers
Gaussian and t copulas in ``d >= 2`` dimensions.  ``bvn_cdf`` / ``bvt_cdf`` / ``mvn_cdf`` /
``mvt_cdf`` are the normal and t distribution functions used by the elliptical families.

Conventions (rotation 0): ``C(u, v)``, density ``c``, and the h-function
``P(U <= u | V = v) = dC/dv``.  ``Copula.cond_cdf(u, v, given=2)`` is ``P(U1 <= u | U2 = v)``
and ``given=1`` is ``P(U2 <= v | U1 = u)``.  Rotation 90 is ``C(u, v) = v - C0(1 - u, v)`` and
rotation 270 is ``C(u, v) = u - C0(u, 1 - v)`` (VineCopula convention), so they carry negative
dependence; ``theta`` stays positive for them.  Frank's ``theta`` may have either sign.

Everything here is a whole-sample estimator (fitting uses all the data given) except
``copula_pairs_signals``, whose trading-window signals are causal given the formation window.

References
----------
* Sklar, A. (1959). Fonctions de répartition à n dimensions et leurs marges.
* Joe, H. (1997). *Multivariate Models and Dependence Concepts*. Chapman & Hall.
* Nelsen, R. (2006). *An Introduction to Copulas*, 2nd ed. Springer. (Frank tau/rho via Debye
  functions; Archimedean conditional inversion.)
* Genest, C., Ghoudi, K., Rivest, L.-P. (1995). A semiparametric estimation procedure of
  dependence parameters in multivariate families of distributions. Biometrika 82, 543-552.
* Genz, A. (2004). Numerical computation of rectangular bivariate and trivariate normal and
  t probabilities. Statistics and Computing 14, 251-260. DOI 10.1023/B:STCO.0000035304.20635.31.
* Genz, A. (1992). Numerical computation of multivariate normal probabilities. J. Comput.
  Graph. Statist. 1, 141-149.  Genz, A., Bretz, F. (2002). Comparison of methods for the
  computation of multivariate t probabilities. J. Comput. Graph. Statist. 11, 950-971.
* Demarta, S., McNeil, A. (2005). The t copula and related copulas. Int. Stat. Rev. 73, 111-129.
* Marshall, A., Olkin, I. (1988). Families of multivariate distributions. JASA 83, 834-841.
* Liew, R. Q., Wu, Y. (2013). Pairs trading: a copula approach. J. Derivatives & Hedge Funds
  19, 12-30.  Xie, W., Liew, R. Q., Wu, Y., Zou, X. (2016). Pairs trading with copulas.
  J. Trading 11(3), 41-52.
"""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from vietquant.numerics import (
    brentq,
    cholesky,
    det,
    gauss_legendre,
    inv,
    normal_cdf,
    normal_ppf,
    normal_sf,
    quad,
)
from vietquant.stats._validate import finite_series, int_at_least, is_flat, same_length
from vietquant.stats.distributions import t_sf

_TWO_PI = 2.0 * math.pi
_EULER_GAMMA = 0.5772156649015329
_FAMILIES = ("gaussian", "t", "clayton", "gumbel", "frank", "joe")
_ROTATABLE = ("clayton", "gumbel", "joe")
_THETA_MAX = 100.0
_TINY = 1e-300
_NU_GAUSSIAN = 1e7  # bvt_cdf returns the normal cdf from here on (|T - N| < 1e-7)


# --------------------------------------------------------------------------------------
# Student-t and bivariate / multivariate normal and t distribution functions
# --------------------------------------------------------------------------------------
def t_cdf(x: float, nu: float) -> float:
    """Student-t distribution function ``P(T <= x)`` (``nu > 0`` degrees of freedom).

    Uses ``t_sf(-x)`` so the lower tail keeps full relative precision.
    """
    return t_sf(-x, nu)


def t_pdf(x: float, nu: float) -> float:
    """Student-t density with ``nu > 0`` degrees of freedom."""
    if not nu > 0:
        raise ValueError(f"nu must be positive, got {nu!r}")
    return math.exp(_t_logpdf(x, nu))


def _t_logpdf(x: float, nu: float) -> float:
    return (
        math.lgamma((nu + 1.0) / 2.0)
        - math.lgamma(nu / 2.0)
        - 0.5 * math.log(nu * math.pi)
        - 0.5 * (nu + 1.0) * math.log1p(x * x / nu)
    )


def t_ppf(p: float, nu: float) -> float:
    """Student-t quantile function for ``0 < p < 1`` and ``nu > 0`` degrees of freedom.

    Safeguarded Newton iteration from a Cornish-Fisher start; accurate to about 1e-12
    relative in the tails.
    """
    if not nu > 0:
        raise ValueError(f"nu must be positive, got {nu!r}")
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be strictly between 0 and 1, got {p!r}")
    if p == 0.5:
        return 0.0
    if p > 0.5:
        return -t_ppf(1.0 - p, nu)
    z = normal_ppf(p)
    z3, z5, z7 = z**3, z**5, z**7
    x = (
        z
        + (z3 + z) / (4.0 * nu)
        + (5.0 * z5 + 16.0 * z3 + 3.0 * z) / (96.0 * nu * nu)
        + (3.0 * z7 + 19.0 * z5 + 17.0 * z3 - 15.0 * z) / (384.0 * nu**3)
    )
    if nu < 4.0 or not math.isfinite(x) or x >= 0.0:
        x = -1.0 / max(p, 1e-300) ** (1.0 / nu) if nu < 4.0 and p < 0.25 else min(z, -0.1)
    lo, hi = -math.inf, 0.0
    for _ in range(200):
        f = t_sf(-x, nu) - p
        if f > 0.0:
            hi = min(hi, x)
        else:
            lo = max(lo, x)
        dens = math.exp(_t_logpdf(x, nu))
        xn = x - f / dens if dens > 0.0 else math.nan
        if not math.isfinite(xn) or xn <= lo or xn >= hi:
            xn = 0.5 * (lo + hi) if lo > -math.inf else x - max(1.0, abs(x))
        if abs(xn - x) <= 1e-14 * max(1.0, abs(x)):
            return xn
        x = xn
    return x


@lru_cache(maxsize=8)
def _gl(n: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    x, w = gauss_legendre(n)
    return tuple(x), tuple(w)


def _bvnu(h: float, k: float, r: float) -> float:
    """``P(X > h, Y > k)`` for standard bivariate normal with correlation ``r`` (Genz 2004)."""
    if h == math.inf or k == math.inf:
        return 0.0
    if h == -math.inf:
        return 1.0 if k == -math.inf else normal_sf(k)
    if k == -math.inf:
        return normal_sf(h)
    ar = abs(r)
    x, w = _gl(6 if ar < 0.3 else 12 if ar < 0.75 else 20)
    hk = h * k
    bvn = 0.0
    if ar < 0.925:
        hs = 0.5 * (h * h + k * k)
        asr = math.asin(r)
        for xi, wi in zip(x, w, strict=True):
            sn = math.sin(0.5 * asr * (xi + 1.0))
            bvn += wi * math.exp((sn * hk - hs) / (1.0 - sn * sn))
        return bvn * asr / (4.0 * math.pi) + normal_cdf(-h) * normal_cdf(-k)
    if r < 0.0:
        k, hk = -k, -hk
    if ar < 1.0:
        as_ = (1.0 - r) * (1.0 + r)
        a = math.sqrt(as_)
        bs = (h - k) ** 2
        c = (4.0 - hk) / 8.0
        d = (12.0 - hk) / 16.0
        asr = -0.5 * (bs / as_ + hk)
        if asr > -100.0:
            bvn = (
                a
                * math.exp(asr)
                * (1.0 - c * (bs - as_) * (1.0 - d * bs / 5.0) / 3.0 + c * d * as_ * as_ / 5.0)
            )
        if -hk < 100.0:
            b = math.sqrt(bs)
            bvn -= (
                math.exp(-0.5 * hk)
                * math.sqrt(_TWO_PI)
                * normal_cdf(-b / a)
                * b
                * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0)
            )
        a *= 0.5
        for xi, wi in zip(x, w, strict=True):
            xs = (a * (xi + 1.0)) ** 2
            rs = math.sqrt(1.0 - xs)
            asr = -0.5 * (bs / xs + hk)
            if asr > -100.0:
                bvn += (
                    a
                    * wi
                    * math.exp(asr)
                    * (
                        math.exp(-hk * (1.0 - rs) / (2.0 * (1.0 + rs))) / rs
                        - (1.0 + c * xs * (1.0 + d * xs))
                    )
                )
        bvn = -bvn / _TWO_PI
    if r > 0.0:
        return bvn + normal_cdf(-max(h, k))
    bvn = -bvn
    if k > h:
        bvn += normal_cdf(k) - normal_cdf(h)
    return bvn


def bvn_cdf(x: float, y: float, rho: float) -> float:
    """Bivariate standard normal ``P(X <= x, Y <= y)`` with correlation ``rho`` (Genz 2004).

    Gauss-Legendre algorithm of Drezner-Wesolowsky / Genz (6, 12 or 20 nodes by ``|rho|``);
    absolute accuracy about 1e-15. ``x`` and ``y`` may be infinite; ``|rho| <= 1``.
    """
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"rho must lie in [-1, 1], got {rho!r}")
    if math.isnan(x) or math.isnan(y):
        raise ValueError("x and y must not be NaN")
    return min(1.0, max(0.0, _bvnu(-x, -y, rho)))


def bvt_cdf(x: float, y: float, rho: float, nu: float) -> float:
    """Bivariate Student-t ``P(X <= x, Y <= y)`` with correlation ``rho`` and ``nu > 0`` dof.

    Uses the scale-mixture representation ``T = Z / sqrt(W / nu)`` with ``W ~ chi2(nu)``
    (Genz and Bretz 2002): ``E_s[Phi2(x s, y s; rho)]``, integrated adaptively over the
    chi-density of ``s`` (panels centred on its mode with width ~ ``1 / sqrt(2 nu)``) with
    ``bvn_cdf`` inside.  Absolute accuracy about 1e-9 for ``nu >= 1``.  For ``nu >= 1e7`` the
    normal ``bvn_cdf`` is returned (the t and normal cdfs differ by less than 1e-7 there);
    ``nu = inf`` is the Gaussian case.
    """
    if not nu > 0:
        raise ValueError(f"nu must be positive, got {nu!r}")
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"rho must lie in [-1, 1], got {rho!r}")
    if x == -math.inf or y == -math.inf:
        return 0.0
    if nu >= _NU_GAUSSIAN:
        return bvn_cdf(x, y, rho)
    if x == math.inf:
        return t_cdf(y, nu) if y < math.inf else 1.0
    if y == math.inf:
        return t_cdf(x, nu)
    log_norm = math.log(2.0) + 0.5 * nu * math.log(0.5 * nu) - math.lgamma(0.5 * nu)

    def integrand(s: float) -> float:
        if s <= 0.0:
            return 0.0
        return math.exp(log_norm + (nu - 1.0) * math.log(s) - 0.5 * nu * s * s) * bvn_cdf(
            x * s, y * s, rho
        )

    mode = math.sqrt(max(nu - 1.0, 0.0) / nu)
    sd = 1.0 / math.sqrt(2.0 * nu)  # sd of s = sqrt(chi2_nu / nu) for large nu
    width = 6.0 / math.sqrt(nu) + 1.0
    raw = [0.0, mode - 10.0 * sd, mode, mode + 10.0 * sd, mode + width, mode + 4.0 * width]
    if nu > 1.0:
        raw.append(max(mode, 0.05))
    edges = sorted({e for e in raw if e >= 0.0})
    total = sum(quad(integrand, a, b, abs_tol=1e-13, rel_tol=1e-11) for a, b in _pairs(edges))
    total += quad(integrand, edges[-1], math.inf, abs_tol=1e-13, rel_tol=1e-11)
    return min(1.0, max(0.0, total))


def _pairs(edges: list[float]) -> list[tuple[float, float]]:
    return [(a, b) for a, b in zip(edges, edges[1:], strict=False) if b > a]


_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71)


def _mv_prob(
    lower: list[float],
    upper: list[float],
    corr: Sequence[Sequence[float]],
    n: int,
    shifts: int,
    seed: int,
    nu: float | None,
) -> tuple[float, float]:
    """Genz (1992) separation-of-variables estimator with randomised Richtmyer lattice."""
    m = len(upper)
    chol = cholesky(corr)
    if nu is None and m == 2:
        r = corr[0][1]
        pa = bvn_cdf(upper[0], upper[1], r) - bvn_cdf(lower[0], upper[1], r)
        pb = bvn_cdf(upper[0], lower[1], r) - bvn_cdf(lower[0], lower[1], r)
        return pa - pb, 0.0
    rng = random.Random(seed)
    dim = m - 1 + (1 if nu is not None else 0)
    root = [math.sqrt(_PRIMES[j % len(_PRIMES)]) for j in range(max(dim, 1))]
    estimates: list[float] = []
    for _ in range(shifts):
        delta = [rng.random() for _ in range(max(dim, 1))]
        acc = 0.0
        for i in range(1, n + 1):
            w = [abs(2.0 * ((i * root[j] + delta[j]) % 1.0) - 1.0) for j in range(max(dim, 1))]
            scale = 1.0
            if nu is not None:
                scale = math.sqrt(2.0 * rng.gammavariate(0.5 * nu, 1.0) / nu)
            y: list[float] = []
            f = 1.0
            for j in range(m):
                s = sum(chol[j][q] * y[q] for q in range(j))
                lo = lower[j] * scale
                hi = upper[j] * scale
                d = 0.0 if lo == -math.inf else normal_cdf((lo - s) / chol[j][j])
                e = 1.0 if hi == math.inf else normal_cdf((hi - s) / chol[j][j])
                f *= max(e - d, 0.0)
                if f == 0.0:
                    break
                if j < m - 1:
                    q = d + w[j] * (e - d)
                    y.append(normal_ppf(min(max(q, 1e-300), 1.0 - 1e-16)))
            acc += f
        estimates.append(acc / n)
    mean = sum(estimates) / shifts
    if shifts < 2:
        return mean, math.nan
    var = sum((e - mean) ** 2 for e in estimates) / (shifts - 1)
    return mean, 3.0 * math.sqrt(var / shifts)


def _check_corr(corr: Sequence[Sequence[float]]) -> list[list[float]]:
    d = len(corr)
    if d < 1 or any(len(row) != d for row in corr):
        raise ValueError("corr must be a square matrix")
    out = [[float(v) for v in row] for row in corr]
    for i in range(d):
        if abs(out[i][i] - 1.0) > 1e-9:
            raise ValueError("corr must have a unit diagonal")
        for j in range(i):
            if abs(out[i][j] - out[j][i]) > 1e-9:
                raise ValueError("corr must be symmetric")
    try:
        cholesky(out)
    except Exception as exc:
        raise ValueError("corr must be positive definite") from exc
    return out


def mvn_cdf(
    upper: Sequence[float],
    corr: Sequence[Sequence[float]],
    *,
    lower: Sequence[float] | None = None,
    n: int = 1000,
    shifts: int = 10,
    seed: int = 0,
) -> tuple[float, float]:
    """Multivariate normal rectangle probability ``P(lower < X <= upper)``, ``X ~ N(0, corr)``.

    Returns ``(estimate, error)`` where ``error`` is a 3-sigma Monte Carlo error over
    ``shifts`` random shifts of an ``n``-point Richtmyer lattice (Genz 1992); the bivariate case
    is exact (``error = 0``, Genz 2004).  Deterministic for a given ``seed``.
    """
    corr_m = _check_corr(corr)
    up = [float(v) for v in upper]
    lo = [-math.inf] * len(up) if lower is None else [float(v) for v in lower]
    if len(up) != len(corr_m) or len(lo) != len(up):
        raise ValueError("upper, lower and corr must have the same dimension")
    int_at_least(n, "n")
    int_at_least(shifts, "shifts")
    if len(up) == 1:
        a = 0.0 if lo[0] == -math.inf else normal_cdf(lo[0])
        b = 1.0 if up[0] == math.inf else normal_cdf(up[0])
        return b - a, 0.0
    return _mv_prob(lo, up, corr_m, n, shifts, seed, None)


def mvt_cdf(
    upper: Sequence[float],
    corr: Sequence[Sequence[float]],
    nu: float,
    *,
    n: int = 1000,
    shifts: int = 10,
    seed: int = 0,
) -> tuple[float, float]:
    """Multivariate Student-t ``P(X <= upper)`` with scatter ``corr`` and ``nu`` dof.

    Monte Carlo over the chi-square mixing variable combined with the Genz lattice for the
    normal part; returns ``(estimate, 3-sigma error)``.  For the bivariate case use the
    deterministic ``bvt_cdf``.
    """
    if not nu > 0:
        raise ValueError(f"nu must be positive, got {nu!r}")
    corr_m = _check_corr(corr)
    up = [float(v) for v in upper]
    if len(up) != len(corr_m):
        raise ValueError("upper and corr must have the same dimension")
    int_at_least(n, "n")
    int_at_least(shifts, "shifts")
    if len(up) == 1:
        return t_cdf(up[0], nu), 0.0
    return _mv_prob([-math.inf] * len(up), up, corr_m, n, shifts, seed, nu)


# --------------------------------------------------------------------------------------
# Special functions for Kendall tau / Spearman rho maps
# --------------------------------------------------------------------------------------
def _digamma(x: float) -> float:
    acc = 0.0
    while x < 10.0:
        acc -= 1.0 / x
        x += 1.0
    inv2 = 1.0 / (x * x)
    return (
        acc
        + math.log(x)
        - 0.5 / x
        - inv2 * (1.0 / 12 - inv2 * (1.0 / 120 - inv2 * (1.0 / 252 - inv2 / 240)))
    )


def debye(order: int, x: float) -> float:
    """Debye function ``D_k(x) = (k / x^k) * int_0^x t^k / (e^t - 1) dt`` for ``k`` in {1, 2}.

    Defined for ``x != 0`` (``D_k(-x) = D_k(x) + k x / (k + 1)``) with ``D_k(0) = 1``.
    """
    if order not in (1, 2):
        raise ValueError("debye order must be 1 or 2")
    if x == 0.0:
        return 1.0
    if x < 0.0:
        return debye(order, -x) + order * (-x) / (order + 1.0)

    def g(t: float) -> float:
        if t < 1e-8:
            return 1.0 - 0.5 * t if order == 1 else t * (1.0 - 0.5 * t)
        return t**order / math.expm1(t)

    return order / x**order * quad(g, 0.0, x, abs_tol=1e-14, rel_tol=1e-12)


# --------------------------------------------------------------------------------------
# Base (rotation 0) family functions
# --------------------------------------------------------------------------------------
def _unit(u: float, name: str, *, closed: bool = False) -> float:
    ok = 0.0 <= u <= 1.0 if closed else 0.0 < u < 1.0
    if isinstance(u, bool) or not ok:
        rng = "[0, 1]" if closed else "(0, 1)"
        raise ValueError(f"{name} must lie in {rng}, got {u!r}")
    return float(u)


def _clayton_logsum(u: float, v: float, th: float) -> float:
    a, b = -th * math.log(u), -th * math.log(v)
    m = max(a, b)
    return m + math.log1p(math.exp(min(a, b) - m) - math.exp(-m))


def _gumbel_t(x: float, y: float, th: float) -> float:
    m, lo = max(x, y), min(x, y)
    if m == 0.0:
        return 0.0
    return m * (1.0 + (lo / m) ** th) ** (1.0 / th)


def _frank_pos_d(u: float, v: float, th: float) -> float:
    a, b = math.exp(-th * u), math.exp(-th * v)
    return a * -math.expm1(-th * (1.0 - u)) + b * -math.expm1(-th * u)


def _logaddexp(a: float, b: float) -> float:
    m = max(a, b)
    return m + math.log1p(math.exp(min(a, b) - m))


def _joe_log_s(u: float, v: float, th: float) -> float:
    """``log(a + b - a b)`` with ``a = (1 - u)^th``, ``b = (1 - v)^th``, kept in logs.

    Both powers underflow for large ``theta`` near ``(1, 1)``; with ``hi = max(log a, log b)``,
    ``s = e^hi (1 + e^(lo - hi) (1 - e^hi))`` stays finite there.
    """
    la, lb = th * math.log1p(-u), th * math.log1p(-v)
    hi, lo = max(la, lb), min(la, lb)
    return hi + math.log1p(math.exp(lo - hi) * -math.expm1(hi))


def _cdf0(fam: str, u: float, v: float, th: float, nu: float | None) -> float:
    if u <= 0.0 or v <= 0.0:
        return 0.0
    if u >= 1.0:
        return v
    if v >= 1.0:
        return u
    if fam == "gaussian":
        return bvn_cdf(normal_ppf(u), normal_ppf(v), th)
    if fam == "t":
        assert nu is not None
        return bvt_cdf(t_ppf(u, nu), t_ppf(v, nu), th, nu)
    if fam == "clayton":
        return math.exp(-_clayton_logsum(u, v, th) / th)
    if fam == "gumbel":
        return math.exp(-_gumbel_t(-math.log(u), -math.log(v), th))
    if fam == "frank":
        if th < 0.0:
            return u - _cdf0("frank", u, 1.0 - v, -th, None)
        return -math.log1p(math.expm1(-th * u) * math.expm1(-th * v) / math.expm1(-th)) / th
    return -math.expm1(_joe_log_s(u, v, th) / th)


def _logpdf0(fam: str, u: float, v: float, th: float, nu: float | None) -> float:
    if fam == "gaussian":
        x, y = normal_ppf(u), normal_ppf(v)
        s = 1.0 - th * th
        return -0.5 * math.log(s) - (th * th * (x * x + y * y) - 2.0 * th * x * y) / (2.0 * s)
    if fam == "t":
        assert nu is not None
        x, y = t_ppf(u, nu), t_ppf(v, nu)
        return _t_copula_logpdf_xy(x, y, th, nu)
    if fam == "clayton":
        return (
            math.log1p(th)
            - (1.0 + th) * (math.log(u) + math.log(v))
            - (2.0 + 1.0 / th) * _clayton_logsum(u, v, th)
        )
    if fam == "gumbel":
        x, y = -math.log(u), -math.log(v)
        t = _gumbel_t(x, y, th)
        return (
            -t
            + x
            + y
            + (th - 1.0) * (math.log(x) + math.log(y))
            - 2.0 * (th - 1.0) * math.log(t)
            + math.log1p((th - 1.0) / t)
        )
    if fam == "frank":
        if th < 0.0:
            return _logpdf0("frank", u, 1.0 - v, -th, None)
        d = _frank_pos_d(u, v, th)
        return math.log(th * -math.expm1(-th)) - th * (u + v) - 2.0 * math.log(d)
    log_s = _joe_log_s(u, v, th)
    return (
        (th - 1.0) * (math.log1p(-u) + math.log1p(-v))
        + (1.0 / th - 2.0) * log_s
        + math.log(th - 1.0 + math.exp(log_s))
    )


def _t_copula_logpdf_xy(x: float, y: float, rho: float, nu: float) -> float:
    s = 1.0 - rho * rho
    q = (x * x - 2.0 * rho * x * y + y * y) / (nu * s)
    joint = (
        math.lgamma(0.5 * nu + 1.0)
        - math.lgamma(0.5 * nu)
        - math.log(nu * math.pi)
        - 0.5 * math.log(s)
        - (0.5 * nu + 1.0) * math.log1p(q)
    )
    return joint - _t_logpdf(x, nu) - _t_logpdf(y, nu)


def _d2(fam: str, u: float, v: float, th: float, nu: float | None) -> float:
    """``P(U <= u | V = v)`` for the unrotated family."""
    if fam == "gaussian":
        return normal_cdf((normal_ppf(u) - th * normal_ppf(v)) / math.sqrt(1.0 - th * th))
    if fam == "t":
        assert nu is not None
        x, y = t_ppf(u, nu), t_ppf(v, nu)
        z = (x - th * y) / math.sqrt((nu + y * y) * (1.0 - th * th) / (nu + 1.0))
        return t_cdf(z, nu + 1.0)
    if fam == "clayton":
        return math.exp(-(th + 1.0) * math.log(v) - (1.0 + 1.0 / th) * _clayton_logsum(u, v, th))
    if fam == "gumbel":
        x, y = -math.log(u), -math.log(v)
        t = _gumbel_t(x, y, th)
        return math.exp(-t + y + (th - 1.0) * (math.log(y) - math.log(t)))
    if fam == "frank":
        if th < 0.0:
            return _d2("frank", u, 1.0 - v, -th, None)
        d = _frank_pos_d(u, v, th)
        return math.exp(-th * v) * -math.expm1(-th * u) / d
    log_s = _joe_log_s(u, v, th)
    return math.exp((1.0 / th - 1.0) * log_s + (th - 1.0) * math.log1p(-v)) * -math.expm1(
        th * math.log1p(-u)
    )


def _d2inv(fam: str, p: float, v: float, th: float, nu: float | None) -> float:
    """``u`` with ``P(U <= u | V = v) = p`` for the unrotated family."""
    if fam == "gaussian":
        return normal_cdf(normal_ppf(p) * math.sqrt(1.0 - th * th) + th * normal_ppf(v))
    if fam == "t":
        assert nu is not None
        y = t_ppf(v, nu)
        x = th * y + t_ppf(p, nu + 1.0) * math.sqrt((nu + y * y) * (1.0 - th * th) / (nu + 1.0))
        return t_cdf(x, nu)
    if fam == "clayton":
        a = math.expm1(-th / (1.0 + th) * math.log(p))
        if a <= 0.0:
            return 1.0
        m = math.log(a) - th * math.log(v)  # log of (p^(-th/(1+th)) - 1) v^(-th)
        log_inner = max(m, 0.0) + math.log1p(math.exp(-abs(m)))
        return math.exp(-log_inner / th)
    if fam == "frank":
        if th < 0.0:
            return _d2inv("frank", p, 1.0 - v, -th, None)
        # u = -log((b (1 - p) + p e^-th) / (b (1 - p) + p)) / th with b = e^(-th v), in logs:
        # the direct form cancels to 0 or below once b underflows (theta above about 38)
        quiet = -th * v + math.log1p(-p)
        log_p = math.log(p)
        u = -(_logaddexp(quiet, log_p - th) - _logaddexp(quiet, log_p)) / th
        return min(max(u, 0.0), 1.0)
    lo, hi = 1e-15, 1.0 - 1e-15
    flo, fhi = _d2(fam, lo, v, th, nu) - p, _d2(fam, hi, v, th, nu) - p
    if flo >= 0.0:
        return lo
    if fhi <= 0.0:
        return hi
    return brentq(lambda a: _d2(fam, a, v, th, nu) - p, lo, hi, xtol=1e-14)


# --------------------------------------------------------------------------------------
# Copula class
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Copula:
    """A bivariate copula: ``family``, parameter ``theta`` (``rho`` for gaussian/t), rotation.

    ``family`` is one of ``gaussian``, ``t``, ``clayton``, ``gumbel``, ``frank``, ``joe``.
    ``nu`` (degrees of freedom, ``> 0``) is required for ``t``.  ``rotation`` in
    ``{0, 90, 180, 270}`` is available for clayton/gumbel/joe.  Parameter ranges: gaussian/t
    ``|rho| < 1``; clayton ``theta > 0``; gumbel, joe ``theta >= 1``; frank ``theta != 0``
    (``|theta| <= 100``).
    """

    family: str
    theta: float
    nu: float | None = None
    rotation: int = 0

    def __post_init__(self) -> None:
        fam, th = self.family, self.theta
        if fam not in _FAMILIES:
            raise ValueError(f"family must be one of {_FAMILIES}, got {fam!r}")
        if isinstance(th, bool) or not isinstance(th, int | float) or not math.isfinite(th):
            raise ValueError(f"theta must be a finite number, got {th!r}")
        if self.rotation not in (0, 90, 180, 270):
            raise ValueError(f"rotation must be 0, 90, 180 or 270, got {self.rotation!r}")
        if self.rotation != 0 and fam not in _ROTATABLE:
            raise ValueError(f"rotation is only supported for {_ROTATABLE}, not {fam!r}")
        if fam in ("gaussian", "t") and not -1.0 < th < 1.0:
            raise ValueError(f"{fam} copula needs |rho| < 1, got {th!r}")
        if fam == "t":
            if self.nu is None or not (0.0 < self.nu < math.inf):
                raise ValueError(
                    "t copula needs a finite nu > 0 (use the gaussian family for nu = inf)"
                )
        elif self.nu is not None:
            raise ValueError(f"nu is only valid for the t copula, not {fam!r}")
        if fam == "clayton" and not 0.0 < th <= _THETA_MAX:
            raise ValueError(f"clayton needs 0 < theta <= {_THETA_MAX}, got {th!r}")
        if fam in ("gumbel", "joe") and not 1.0 <= th <= _THETA_MAX:
            raise ValueError(f"{fam} needs 1 <= theta <= {_THETA_MAX}, got {th!r}")
        if fam == "frank" and (th == 0.0 or abs(th) > _THETA_MAX):
            raise ValueError(f"frank needs theta != 0 and |theta| <= {_THETA_MAX}, got {th!r}")
        object.__setattr__(self, "theta", float(th))

    @property
    def n_params(self) -> int:
        """Number of free parameters (2 for t, else 1)."""
        return 2 if self.family == "t" else 1

    # -- distribution --------------------------------------------------------------
    def cdf(self, u: float, v: float) -> float:
        """Copula ``C(u, v) = P(U1 <= u, U2 <= v)`` for ``u, v`` in ``[0, 1]``."""
        u, v = _unit(u, "u", closed=True), _unit(v, "v", closed=True)
        f, th, nu = self.family, self.theta, self.nu
        rot = self.rotation
        if rot == 0:
            return _cdf0(f, u, v, th, nu)
        if rot == 180:
            return u + v - 1.0 + _cdf0(f, 1.0 - u, 1.0 - v, th, nu)
        if rot == 90:
            return v - _cdf0(f, 1.0 - u, v, th, nu)
        return u - _cdf0(f, u, 1.0 - v, th, nu)

    def logpdf(self, u: float, v: float) -> float:
        """Log copula density at ``u, v`` in ``(0, 1)``."""
        u, v = _unit(u, "u"), _unit(v, "v")
        return self._logpdf(u, v)

    def _logpdf(self, u: float, v: float) -> float:
        rot = self.rotation
        if rot == 180:
            u, v = 1.0 - u, 1.0 - v
        elif rot == 90:
            u = 1.0 - u
        elif rot == 270:
            v = 1.0 - v
        return _logpdf0(self.family, u, v, self.theta, self.nu)

    def pdf(self, u: float, v: float) -> float:
        """Copula density ``c(u, v)`` at ``u, v`` in ``(0, 1)``."""
        return math.exp(self.logpdf(u, v))

    def loglik(self, u: Sequence[float], v: Sequence[float]) -> float:
        """Sum of log densities over pseudo-observations ``(u_i, v_i)`` in ``(0, 1)``."""
        us, vs = _pair(u, v)
        return math.fsum(self._logpdf(a, b) for a, b in zip(us, vs, strict=True))

    def cond_cdf(self, u: float, v: float, given: int = 2) -> float:
        """Conditional distribution (h-function).

        ``given=2``: ``P(U1 <= u | U2 = v)``; ``given=1``: ``P(U2 <= v | U1 = u)``.
        Both arguments are always ``(u, v)`` in ``(0, 1)``.
        """
        u, v = _unit(u, "u"), _unit(v, "v")
        if given not in (1, 2):
            raise ValueError("given must be 1 or 2")
        f, th, nu, rot = self.family, self.theta, self.nu, self.rotation
        if rot == 0:
            return _d2(f, u, v, th, nu) if given == 2 else _d2(f, v, u, th, nu)
        if rot == 180:
            if given == 2:
                return 1.0 - _d2(f, 1.0 - u, 1.0 - v, th, nu)
            return 1.0 - _d2(f, 1.0 - v, 1.0 - u, th, nu)
        if rot == 90:
            if given == 2:
                return 1.0 - _d2(f, 1.0 - u, v, th, nu)
            return _d2(f, v, 1.0 - u, th, nu)
        if given == 2:
            return _d2(f, u, 1.0 - v, th, nu)
        return 1.0 - _d2(f, 1.0 - v, u, th, nu)

    def cond_ppf(self, p: float, w: float, given: int = 2) -> float:
        """Inverse h-function.

        ``given=2``: the ``u`` with ``P(U1 <= u | U2 = w) = p``; ``given=1``: the ``v`` with
        ``P(U2 <= v | U1 = w) = p``.
        """
        p, w = _unit(p, "p"), _unit(w, "w")
        if given not in (1, 2):
            raise ValueError("given must be 1 or 2")
        f, th, nu, rot = self.family, self.theta, self.nu, self.rotation
        q = 1.0 - p
        if rot == 0:
            return _d2inv(f, p, w, th, nu)
        if rot == 180:
            return 1.0 - _d2inv(f, q, 1.0 - w, th, nu)
        if rot == 90:
            if given == 2:
                return 1.0 - _d2inv(f, q, w, th, nu)
            return _d2inv(f, p, 1.0 - w, th, nu)
        if given == 2:
            return _d2inv(f, p, 1.0 - w, th, nu)
        return 1.0 - _d2inv(f, q, w, th, nu)

    # -- sampling ------------------------------------------------------------------
    def sample(self, n: int, seed: int = 0) -> tuple[list[float], list[float]]:
        """Draw ``n`` pairs ``(u, v)``; returns two lists.  Seeded, so reproducible.

        Marshall-Olkin frailty for Clayton (gamma) and Gumbel (positive stable); the
        elliptical families use their stochastic representation; Frank and Joe use conditional
        inversion.  Rotations transform the base sample.
        """
        int_at_least(n, "n")
        rng = random.Random(seed)
        f, th = self.family, self.theta
        us: list[float] = []
        vs: list[float] = []
        for _ in range(n):
            a, b = self._draw0(rng, f, th)
            us.append(a)
            vs.append(b)
        rot = self.rotation
        if rot == 180:
            return [1.0 - a for a in us], [1.0 - b for b in vs]
        if rot == 90:
            return [1.0 - a for a in us], vs
        if rot == 270:
            return us, [1.0 - b for b in vs]
        return us, vs

    def _draw0(self, rng: random.Random, f: str, th: float) -> tuple[float, float]:
        eps = 1e-15
        if f == "gaussian":
            z1, z2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
            return normal_cdf(z1), normal_cdf(th * z1 + math.sqrt(1.0 - th * th) * z2)
        if f == "t":
            assert self.nu is not None
            z1, z2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
            s = math.sqrt(self.nu / (2.0 * rng.gammavariate(0.5 * self.nu, 1.0)))
            x, y = z1 * s, (th * z1 + math.sqrt(1.0 - th * th) * z2) * s
            return t_cdf(x, self.nu), t_cdf(y, self.nu)
        if f == "clayton":
            if th > 20.0:
                # gamma(1/theta) underflows; Gamma(a) = Gamma(a + 1) U^(1/a), kept in logs
                a = 1.0 / th
                log_g = math.log(rng.gammavariate(a + 1.0, 1.0)) + th * math.log(
                    max(rng.random(), _TINY)
                )
                e1, e2 = rng.expovariate(1.0), rng.expovariate(1.0)
                out = []
                for e in (e1, e2):
                    m = math.log(max(e, _TINY)) - log_g
                    log1p_term = max(m, 0.0) + math.log1p(math.exp(-abs(m)))
                    out.append(math.exp(-log1p_term / th))
                return out[0], out[1]
            g = rng.gammavariate(1.0 / th, 1.0)
            e1, e2 = rng.expovariate(1.0), rng.expovariate(1.0)
            return (1.0 + e1 / g) ** (-1.0 / th), (1.0 + e2 / g) ** (-1.0 / th)
        if f == "gumbel":
            alpha = 1.0 / th
            if th == 1.0:
                log_s = 0.0
            else:
                # positive stable frailty (Kanter), in logs: sin(theta_u)^(1/alpha) underflows
                # and the last power overflows for large theta
                theta_u = rng.uniform(0.0, math.pi)
                w = rng.expovariate(1.0)
                log_s = (
                    math.log(math.sin(alpha * theta_u))
                    - math.log(math.sin(theta_u)) / alpha
                    + (1.0 - alpha)
                    / alpha
                    * (math.log(math.sin((1.0 - alpha) * theta_u)) - math.log(w))
                )
            e1, e2 = rng.expovariate(1.0), rng.expovariate(1.0)
            return (
                math.exp(-math.exp(alpha * (math.log(e1) - log_s))),
                math.exp(-math.exp(alpha * (math.log(e2) - log_s))),
            )
        v = min(max(rng.random(), eps), 1.0 - eps)
        p = min(max(rng.random(), eps), 1.0 - eps)
        return _d2inv(f, p, v, th, None), v

    # -- dependence measures -------------------------------------------------------
    def kendall_tau(self) -> float:
        """Kendall's tau implied by the parameters (closed form; negative for 90/270)."""
        return param_to_kendall_tau(self.family, self.theta, self.rotation)

    def spearman_rho(self) -> float:
        """Spearman's rho: closed form for Gaussian and Frank, else ``12 int int C - 3``.

        The t copula uses a 96x96 Gauss-Legendre rule on the density (absolute error about
        1e-3); the Archimedean families integrate ``C`` (about 1e-6).
        """
        f, th = self.family, self.theta
        if f == "gaussian":
            return 6.0 / math.pi * math.asin(0.5 * th)
        if f == "frank":
            a = abs(th)
            rho = 1.0 - 12.0 / a * (debye(1, a) - debye(2, a))
            return rho if th > 0 else -rho
        if f == "t":
            n = 96
            x, w = gauss_legendre(n)
            nodes = [0.5 * (1.0 - math.cos(math.pi * 0.5 * (xi + 1.0))) for xi in x]
            jac = [
                0.25 * math.pi * math.sin(math.pi * 0.5 * (xi + 1.0)) * wi
                for xi, wi in zip(x, w, strict=True)
            ]
            assert self.nu is not None
            xs = [t_ppf(u, self.nu) for u in nodes]
            tot = 0.0
            for i, xi in enumerate(xs):
                for j, yj in enumerate(xs):
                    lp = _t_copula_logpdf_xy(xi, yj, th, self.nu)
                    tot += jac[i] * jac[j] * nodes[i] * nodes[j] * math.exp(lp)
            return 12.0 * tot - 3.0
        n = 64
        x, w = gauss_legendre(n, 0.0, 1.0)
        base = Copula(f, th, None, 0)
        tot = math.fsum(
            wi * wj * base.cdf(xi, xj)
            for xi, wi in zip(x, w, strict=True)
            for xj, wj in zip(x, w, strict=True)
        )
        rho = 12.0 * tot - 3.0
        return -rho if self.rotation in (90, 270) else rho

    def tail_dependence(self) -> tuple[float, float]:
        """``(lower, upper)`` tail dependence ``lim P(U2 <= q | U1 <= q)`` at the ``(0,0)`` and
        ``(1,1)`` corners.

        t: ``2 t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho)))`` both tails; Clayton lower
        ``2^(-1/theta)``; Gumbel/Joe upper ``2 - 2^(1/theta)``; Gaussian and Frank zero.
        Rotation 180 swaps the tails; 90/270 put the dependence in the anti-diagonal corners
        and return ``(0, 0)``.
        """
        f, th = self.family, self.theta
        if f == "t":
            assert self.nu is not None
            lam = 2.0 * t_cdf(-math.sqrt((self.nu + 1.0) * (1.0 - th) / (1.0 + th)), self.nu + 1.0)
            return lam, lam
        lower = upper = 0.0
        if f == "clayton":
            lower = 2.0 ** (-1.0 / th)
        elif f in ("gumbel", "joe"):
            upper = 2.0 - 2.0 ** (1.0 / th)
        if self.rotation == 180:
            return upper, lower
        if self.rotation in (90, 270):
            return 0.0, 0.0
        return lower, upper

    def aic(self, u: Sequence[float], v: Sequence[float]) -> float:
        """Akaike information criterion ``2 k - 2 loglik`` on pseudo-observations."""
        return 2.0 * self.n_params - 2.0 * self.loglik(u, v)


# --------------------------------------------------------------------------------------
# Kendall tau <-> parameter
# --------------------------------------------------------------------------------------
def _joe_tau(th: float) -> float:
    if abs(th - 2.0) < 1e-6:
        return 2.0 - math.pi**2 / 6.0
    psi2 = 1.0 - _EULER_GAMMA
    return 1.0 + 2.0 / (2.0 - th) * (psi2 - _digamma(2.0 / th + 1.0))


def _frank_tau(th: float) -> float:
    if th == 0.0:
        return 0.0
    a = abs(th)
    tau = 1.0 - 4.0 / a * (1.0 - debye(1, a))
    return tau if th > 0 else -tau


def param_to_kendall_tau(family: str, theta: float, rotation: int = 0) -> float:
    """Kendall's tau as a function of the copula parameter.

    Gaussian/t: ``2 asin(rho) / pi``; Clayton ``theta / (theta + 2)``; Gumbel
    ``1 - 1 / theta``; Frank ``1 - 4 (1 - D1(theta)) / theta`` (Debye); Joe
    ``1 + 2 (psi(2) - psi(2/theta + 1)) / (2 - theta)``.  Rotations 90/270 negate it.
    """
    Copula(family, theta, 6.0 if family == "t" else None, rotation)
    if family in ("gaussian", "t"):
        tau = 2.0 / math.pi * math.asin(theta)
    elif family == "clayton":
        tau = theta / (theta + 2.0)
    elif family == "gumbel":
        tau = 1.0 - 1.0 / theta
    elif family == "frank":
        tau = _frank_tau(theta)
    else:
        tau = _joe_tau(theta)
    return -tau if rotation in (90, 270) else tau


def kendall_tau_to_param(family: str, tau: float, rotation: int = 0) -> float:
    """Invert Kendall's tau to the copula parameter (``rho`` for gaussian/t).

    ``tau`` is the tau of the rotated copula, so 90/270 need ``tau < 0`` and rotation 0/180
    of Clayton/Gumbel/Joe need ``tau > 0``.  Frank accepts either sign.
    """
    if family not in _FAMILIES:
        raise ValueError(f"family must be one of {_FAMILIES}, got {family!r}")
    if not -1.0 < tau < 1.0:
        raise ValueError(f"tau must lie in (-1, 1), got {tau!r}")
    if family in ("gaussian", "t"):
        return math.sin(0.5 * math.pi * tau)
    if family == "frank":
        if tau == 0.0:
            raise ValueError("frank copula is independence at tau = 0")
        s = 1.0 if tau > 0 else -1.0
        a = abs(tau)
        hi = _THETA_MAX
        if _frank_tau(hi) < a:
            raise ValueError(f"|tau| = {a!r} needs |theta| > {_THETA_MAX}")
        return s * brentq(lambda t: _frank_tau(t) - a, 1e-6, hi, xtol=1e-13)
    sign_ok = tau < 0 if rotation in (90, 270) else tau > 0
    if not sign_ok:
        raise ValueError(f"tau = {tau!r} has the wrong sign for rotation {rotation}")
    a = abs(tau)
    if family == "clayton":
        return 2.0 * a / (1.0 - a)
    if family == "gumbel":
        return 1.0 / (1.0 - a)
    if _joe_tau(_THETA_MAX) < a:
        raise ValueError(f"|tau| = {a!r} needs theta > {_THETA_MAX}")
    return brentq(lambda t: _joe_tau(t) - a, 1.0 + 1e-9, _THETA_MAX, xtol=1e-13)


# --------------------------------------------------------------------------------------
# Sample statistics and pseudo-observations
# --------------------------------------------------------------------------------------
def _pair(u: Sequence[float], v: Sequence[float]) -> tuple[list[float], list[float]]:
    us = finite_series(u, "u", minimum=2)
    vs = finite_series(v, "v", minimum=2)
    same_length(u=us, v=vs)
    for a in us + vs:
        if not 0.0 < a < 1.0:
            raise ValueError("pseudo-observations must lie strictly inside (0, 1)")
    return us, vs


def _average_ranks(x: list[float]) -> list[float]:
    order = sorted(range(len(x)), key=x.__getitem__)
    ranks = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pseudo_observations(x: Sequence[float]) -> list[float]:
    """Pseudo-observations ``rank_i / (n + 1)`` (ties get average ranks); values in ``(0, 1)``.

    Whole-sample transform (each value depends on the entire sample).
    """
    xs = finite_series(x, "x", minimum=2)
    n = len(xs)
    return [r / (n + 1.0) for r in _average_ranks(xs)]


def spearman_rho_sample(x: Sequence[float], y: Sequence[float]) -> float:
    """Sample Spearman rank correlation (Pearson correlation of average ranks)."""
    xs, ys = finite_series(x, "x", minimum=2), finite_series(y, "y", minimum=2)
    same_length(x=xs, y=ys)
    if is_flat(xs) or is_flat(ys):  # ranks would order its rounding noise
        raise ValueError("a series is constant; rank correlation is undefined")
    rx, ry = _average_ranks(xs), _average_ranks(ys)
    n = len(rx)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx == 0 or syy == 0:
        raise ValueError("a series is constant; rank correlation is undefined")
    return sxy / math.sqrt(sxx * syy)


def _count_inversions(a: list[float]) -> int:
    n = len(a)
    if n < 2:
        return 0
    buf = a[:]
    tmp = a[:]
    inv_count = 0
    width = 1
    while width < n:
        for lo in range(0, n, 2 * width):
            mid, hi = min(lo + width, n), min(lo + 2 * width, n)
            i, j, k = lo, mid, lo
            while i < mid and j < hi:
                if buf[j] < buf[i]:
                    tmp[k] = buf[j]
                    inv_count += mid - i
                    j += 1
                else:
                    tmp[k] = buf[i]
                    i += 1
                k += 1
            tmp[k:hi] = buf[i:mid] if i < mid else buf[j:hi]
        buf, tmp = tmp, buf
        width *= 2
    return inv_count


def kendall_tau(x: Sequence[float], y: Sequence[float]) -> float:
    """Sample Kendall tau-b in ``O(n log n)`` (Knight 1966), ties handled."""
    xs, ys = finite_series(x, "x", minimum=2), finite_series(y, "y", minimum=2)
    same_length(x=xs, y=ys)
    if is_flat(xs) or is_flat(ys):  # ranks would order its rounding noise
        raise ValueError("a series is constant; Kendall tau is undefined")
    n = len(xs)
    order = sorted(range(n), key=lambda i: (xs[i], ys[i]))
    xo = [xs[i] for i in order]
    yo = [ys[i] for i in order]

    def tie_pairs(seq: list[float]) -> int:
        total = run = 0
        for i in range(1, len(seq) + 1):
            if i < len(seq) and seq[i] == seq[i - 1]:
                run += 1
            else:
                total += run * (run + 1) // 2
                run = 0
        return total

    joint = 0
    run = 0
    for i in range(1, n + 1):
        if i < n and xo[i] == xo[i - 1] and yo[i] == yo[i - 1]:
            run += 1
        else:
            joint += run * (run + 1) // 2
            run = 0
    n0 = n * (n - 1) // 2
    n1 = tie_pairs(xo)
    n2 = tie_pairs(sorted(ys))
    swaps = _count_inversions(yo)
    denom = math.sqrt((n0 - n1) * (n0 - n2))
    if denom == 0:
        raise ValueError("a series is constant; Kendall tau is undefined")
    return (n0 - n1 - n2 + joint - 2 * swaps) / denom


# --------------------------------------------------------------------------------------
# Fitting and selection
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class CopulaFit:
    """Result of canonical maximum likelihood.

    ``se`` holds standard errors from the numerical observed information (parameter order:
    ``theta`` or ``(rho, nu)``); entries are NaN if the Hessian is not positive definite.
    Ignoring the estimation of the margins, they are the usual pseudo-likelihood SEs and
    understate the true sampling error.
    """

    copula: Copula
    loglik: float
    aic: float
    bic: float
    n: int
    se: tuple[float, ...]


def _golden_max(f, lo: float, hi: float, tol: float = 1e-9) -> tuple[float, float]:
    gr = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = lo, hi
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol * (1.0 + abs(a) + abs(b)):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)
    x = 0.5 * (a + b)
    return x, f(x)


def _grid_golden(f, lo: float, hi: float, points: int = 25) -> tuple[float, float]:
    """Maximise a unimodal-ish ``f`` on ``[lo, hi]``: grid scan then golden refinement."""
    xs = [lo + (hi - lo) * i / (points - 1) for i in range(points)]
    fs = [f(x) for x in xs]
    i = max(range(points), key=fs.__getitem__)
    a, b = xs[max(i - 1, 0)], xs[min(i + 1, points - 1)]
    x, fx = _golden_max(f, a, b)
    return (x, fx) if fx >= fs[i] else (xs[i], fs[i])


def _fit_1d(family: str, rot: int, us: list[float], vs: list[float]) -> tuple[Copula, float]:
    def make(par: float) -> Copula:
        return Copula(family, par, None, rot)

    def ll_of(par: float) -> float:
        try:
            val = make(par).loglik(us, vs)
        except (ValueError, OverflowError, ZeroDivisionError):
            return -1e300
        return val if math.isfinite(val) else -1e300

    if family == "gaussian":
        x, fx = _grid_golden(lambda a: ll_of(math.tanh(a)), -3.5, 3.5)
        return make(math.tanh(x)), fx
    if family == "frank":
        best: tuple[float, float] | None = None
        for sgn in (1.0, -1.0):
            x, fx = _grid_golden(
                lambda a, s=sgn: ll_of(s * math.exp(a)), math.log(1e-3), math.log(_THETA_MAX)
            )
            if best is None or fx > best[1]:
                best = (sgn * math.exp(x), fx)
        assert best is not None
        return make(best[0]), best[1]
    if family == "clayton":
        x, fx = _grid_golden(lambda a: ll_of(math.exp(a)), math.log(1e-3), math.log(_THETA_MAX))
        return make(math.exp(x)), fx
    x, fx = _grid_golden(
        lambda a: ll_of(1.0 + math.exp(a)), math.log(1e-4), math.log(_THETA_MAX - 1.0)
    )
    return make(1.0 + math.exp(x)), fx


def _fit_t(us: list[float], vs: list[float]) -> tuple[Copula, float]:
    """Profile ML for the t copula: for each ``nu`` maximise over ``rho`` (ppf computed once)."""
    cache: dict[float, tuple[float, float]] = {}

    def profile(nu: float) -> tuple[float, float]:
        if nu in cache:
            return cache[nu]
        xs = [t_ppf(a, nu) for a in us]
        ys = [t_ppf(b, nu) for b in vs]

        def ll(a: float) -> float:
            r = math.tanh(a)
            return math.fsum(_t_copula_logpdf_xy(x, y, r, nu) for x, y in zip(xs, ys, strict=True))

        a, fa = _grid_golden(ll, -3.5, 3.5, points=15)
        cache[nu] = (math.tanh(a), fa)
        return cache[nu]

    grid = [2.5, 3.5, 5.0, 8.0, 14.0, 25.0, 50.0, 100.0]
    vals = [profile(nu)[1] for nu in grid]
    i = max(range(len(grid)), key=vals.__getitem__)
    lo, hi = math.log(grid[max(i - 1, 0)]), math.log(grid[min(i + 1, len(grid) - 1)])
    lx, fx = _golden_max(lambda a: profile(round(math.exp(a), 6))[1], lo, hi, tol=2e-4)
    nu = round(math.exp(lx), 6)
    rho, fnu = profile(nu)
    if fnu < vals[i]:
        nu = grid[i]
        rho, fnu = profile(nu)
    return Copula("t", rho, nu), fnu


def _hessian_se(cop: Copula, us: list[float], vs: list[float]) -> tuple[float, ...]:
    th, nu = cop.theta, cop.nu

    def build(p: Sequence[float]) -> Copula | None:
        try:
            return Copula(cop.family, p[0], p[1] if len(p) > 1 else None, cop.rotation)
        except ValueError:
            return None

    p0 = [th] if nu is None else [th, nu]
    steps = [max(1e-4, 1e-3 * abs(v)) for v in p0]
    if cop.family in ("gumbel", "joe"):
        steps[0] = min(steps[0], 0.5 * max(th - 1.0, 1e-6))
    if cop.family in ("gaussian", "t"):
        steps[0] = min(steps[0], 0.5 * (1.0 - abs(th)))
    if nu is not None:
        steps[1] = min(steps[1], 0.4 * max(nu - 0.5, 1e-3))

    def f(p: Sequence[float]) -> float:
        c = build(p)
        if c is None:
            raise ValueError("outside parameter space")
        return c.loglik(us, vs)

    k = len(p0)
    try:
        f0 = f(p0)
        hess = [[0.0] * k for _ in range(k)]
        for i in range(k):
            pp, pm = p0[:], p0[:]
            pp[i] += steps[i]
            pm[i] -= steps[i]
            hess[i][i] = (f(pp) - 2.0 * f0 + f(pm)) / steps[i] ** 2
            for j in range(i):
                a = p0[:]
                a[i] += steps[i]
                a[j] += steps[j]
                b = p0[:]
                b[i] += steps[i]
                b[j] -= steps[j]
                c = p0[:]
                c[i] -= steps[i]
                c[j] += steps[j]
                d = p0[:]
                d[i] -= steps[i]
                d[j] -= steps[j]
                hess[i][j] = hess[j][i] = (f(a) - f(b) - f(c) + f(d)) / (4.0 * steps[i] * steps[j])
        cov = inv([[-h for h in row] for row in hess])
        if any(cov[i][i] <= 0 for i in range(k)):
            raise ValueError("information matrix not positive definite")
        return tuple(math.sqrt(cov[i][i]) for i in range(k))
    except Exception:
        return tuple(math.nan for _ in range(k))


def fit_copula(
    u: Sequence[float],
    v: Sequence[float],
    family: str,
    rotation: int = 0,
    *,
    method: str = "mle",
) -> CopulaFit:
    """Fit one bivariate copula family to pseudo-observations ``u, v`` in ``(0, 1)``.

    ``method="mle"``: canonical maximum likelihood (Genest-Ghoudi-Rivest 1995), by grid scan
    plus golden-section search (profile over ``nu`` for t, ``nu`` in ``[2.5, 100]``).
    ``method="itau"``: invert the sample Kendall tau (``nu = 6`` for t; no likelihood search).
    Use ``pseudo_observations`` to build ``u, v`` from raw data.  Whole-sample estimator.
    """
    if family not in _FAMILIES:
        raise ValueError(f"family must be one of {_FAMILIES}, got {family!r}")
    if method not in ("mle", "itau"):
        raise ValueError("method must be 'mle' or 'itau'")
    if rotation not in (0, 90, 180, 270) or (rotation and family not in _ROTATABLE):
        raise ValueError(f"rotation {rotation!r} is not available for {family!r}")
    us, vs = _pair(u, v)
    n = len(us)
    if method == "itau":
        par = kendall_tau_to_param(family, kendall_tau(us, vs), rotation)
        cop = Copula(family, par, 6.0 if family == "t" else None, rotation)
        ll = cop.loglik(us, vs)
    elif family == "t":
        cop, ll = _fit_t(us, vs)
    else:
        cop, ll = _fit_1d(family, rotation, us, vs)
    k = cop.n_params
    return CopulaFit(
        copula=cop,
        loglik=ll,
        aic=2.0 * k - 2.0 * ll,
        bic=k * math.log(n) - 2.0 * ll,
        n=n,
        se=_hessian_se(cop, us, vs),
    )


_DEFAULT_CANDIDATES: tuple[tuple[str, int], ...] = (
    ("gaussian", 0),
    ("t", 0),
    ("frank", 0),
    ("clayton", 0),
    ("clayton", 90),
    ("clayton", 180),
    ("clayton", 270),
    ("gumbel", 0),
    ("gumbel", 90),
    ("gumbel", 180),
    ("gumbel", 270),
    ("joe", 0),
    ("joe", 90),
    ("joe", 180),
    ("joe", 270),
)


def select_copula(
    u: Sequence[float],
    v: Sequence[float],
    candidates: Sequence[tuple[str, int]] | None = None,
    *,
    criterion: str = "aic",
) -> list[CopulaFit]:
    """Fit every ``(family, rotation)`` candidate and return the fits sorted best-first.

    ``criterion`` is ``"aic"`` or ``"bic"``.  Default candidates are all six families with all
    rotations of Clayton/Gumbel/Joe (rotations whose sign contradicts the sample tau are
    still fitted, they simply score badly).
    """
    if criterion not in ("aic", "bic"):
        raise ValueError("criterion must be 'aic' or 'bic'")
    cands = _DEFAULT_CANDIDATES if candidates is None else tuple(candidates)
    if not cands:
        raise ValueError("candidates must not be empty")
    fits = [fit_copula(u, v, fam, rot) for fam, rot in cands]
    fits.sort(key=lambda r: getattr(r, criterion))
    return fits


# --------------------------------------------------------------------------------------
# Elliptical copulas in d dimensions
# --------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class EllipticalCopula:
    """Gaussian (``nu is None``) or Student-t (``nu > 0``) copula with correlation ``corr``."""

    corr: tuple[tuple[float, ...], ...]
    nu: float | None = None

    def __post_init__(self) -> None:
        m = _check_corr(self.corr)
        if len(m) < 2:
            raise ValueError("corr must be at least 2x2")
        if self.nu is not None and not self.nu > 0:
            raise ValueError(f"nu must be positive, got {self.nu!r}")
        object.__setattr__(self, "corr", tuple(tuple(r) for r in m))

    @property
    def dim(self) -> int:
        """Dimension of the copula."""
        return len(self.corr)

    def logpdf(self, u: Sequence[float]) -> float:
        """Log copula density at ``u in (0, 1)^d``."""
        d = self.dim
        if len(u) != d:
            raise ValueError(f"u must have length {d}")
        for a in u:
            _unit(a, "u component")
        r_inv = inv(self.corr)
        logdet = math.log(det(self.corr))
        if self.nu is None:
            z = [normal_ppf(a) for a in u]
            q = sum(z[i] * r_inv[i][j] * z[j] for i in range(d) for j in range(d))
            return -0.5 * logdet - 0.5 * (q - sum(a * a for a in z))
        nu = self.nu
        x = [t_ppf(a, nu) for a in u]
        q = sum(x[i] * r_inv[i][j] * x[j] for i in range(d) for j in range(d))
        joint = (
            math.lgamma(0.5 * (nu + d))
            - math.lgamma(0.5 * nu)
            - 0.5 * d * math.log(nu * math.pi)
            - 0.5 * logdet
            - 0.5 * (nu + d) * math.log1p(q / nu)
        )
        return joint - sum(_t_logpdf(a, nu) for a in x)

    def loglik(self, data: Sequence[Sequence[float]]) -> float:
        """Sum of log densities over rows of pseudo-observations."""
        return math.fsum(self.logpdf(row) for row in data)

    def sample(self, n: int, seed: int = 0) -> list[list[float]]:
        """``n`` seeded draws; each row has ``dim`` uniforms."""
        int_at_least(n, "n")
        rng = random.Random(seed)
        chol = cholesky(self.corr)
        d = self.dim
        out: list[list[float]] = []
        for _ in range(n):
            z = [rng.gauss(0.0, 1.0) for _ in range(d)]
            x = [sum(chol[i][j] * z[j] for j in range(i + 1)) for i in range(d)]
            if self.nu is None:
                out.append([normal_cdf(a) for a in x])
            else:
                s = math.sqrt(self.nu / (2.0 * rng.gammavariate(0.5 * self.nu, 1.0)))
                out.append([t_cdf(a * s, self.nu) for a in x])
        return out

    def cdf(self, u: Sequence[float], *, n: int = 1000, shifts: int = 10, seed: int = 0) -> float:
        """``C(u)`` through the normal / t distribution function (``mvn_cdf`` / ``mvt_cdf``;
        exact for ``d = 2``, Monte Carlo ``(n, shifts, seed)`` otherwise)."""
        if len(u) != self.dim:
            raise ValueError(f"u must have length {self.dim}")
        for a in u:
            _unit(a, "u component", closed=True)
        if any(a == 0.0 for a in u):
            return 0.0
        if self.nu is None:
            up = [normal_ppf(a) if a < 1.0 else math.inf for a in u]
            return mvn_cdf(up, self.corr, n=n, shifts=shifts, seed=seed)[0]
        up = [t_ppf(a, self.nu) if a < 1.0 else math.inf for a in u]
        if self.dim == 2:
            return bvt_cdf(up[0], up[1], self.corr[0][1], self.nu)
        return mvt_cdf(up, self.corr, self.nu, n=n, shifts=shifts, seed=seed)[0]


def _data_matrix(data: Sequence[Sequence[float]]) -> list[list[float]]:
    rows = [finite_series(r, "row") for r in data]
    if len(rows) < 3:
        raise ValueError("need at least 3 observations")
    d = len(rows[0])
    if d < 2 or any(len(r) != d for r in rows):
        raise ValueError("data must be an n x d matrix with d >= 2")
    for r in rows:
        for a in r:
            _unit(a, "pseudo-observation")
    return rows


def _nearest_corr(m: list[list[float]]) -> list[list[float]]:
    """Shrink towards the identity until positive definite (keeps a unit diagonal)."""
    lam = 0.0
    d = len(m)
    while True:
        cand = [
            [m[i][j] * (1.0 - lam) + (lam if i == j else 0.0) for j in range(d)] for i in range(d)
        ]
        try:
            cholesky(cand)
            return cand
        except Exception:
            lam = lam * 2.0 if lam else 1e-6
            if lam > 1.0:
                raise ValueError("cannot make correlation matrix positive definite") from None


def fit_gaussian_copula(data: Sequence[Sequence[float]]) -> tuple[EllipticalCopula, float]:
    """Gaussian copula from pseudo-observations (rows): correlation of the normal scores.

    Returns ``(copula, loglik)``.  The normal-scores correlation is the usual closed-form
    estimator; it is within ``O(1/n)`` of the exact maximiser, which has to respect the unit
    diagonal.  Whole-sample estimator.
    """
    rows = _data_matrix(data)
    d, n = len(rows[0]), len(rows)
    z = [[normal_ppf(a) for a in r] for r in rows]
    mean = [sum(r[j] for r in z) / n for j in range(d)]
    cov = [
        [sum((r[i] - mean[i]) * (r[j] - mean[j]) for r in z) / n for j in range(d)]
        for i in range(d)
    ]
    corr = [[cov[i][j] / math.sqrt(cov[i][i] * cov[j][j]) for j in range(d)] for i in range(d)]
    cop = EllipticalCopula(tuple(tuple(r) for r in _nearest_corr(corr)), None)
    return cop, cop.loglik(rows)


def fit_t_copula(
    data: Sequence[Sequence[float]], nu_grid: Sequence[float] | None = None
) -> tuple[EllipticalCopula, float]:
    """Student-t copula from pseudo-observations (rows): Kendall-tau inversion plus ML for nu.

    The correlation matrix is ``sin(pi tau / 2)`` (Demarta and McNeil 2005; made positive
    definite by shrinkage if needed) and ``nu`` maximises the likelihood over ``nu_grid``
    (default 2.5 ... 100) followed by a golden-section refinement.  Returns
    ``(copula, loglik)``.  Whole-sample estimator.
    """
    rows = _data_matrix(data)
    d = len(rows[0])
    cols = [[r[j] for r in rows] for j in range(d)]
    corr = [[1.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i):
            corr[i][j] = corr[j][i] = math.sin(0.5 * math.pi * kendall_tau(cols[i], cols[j]))
    corr = _nearest_corr(corr)

    def ll(nu: float) -> float:
        return EllipticalCopula(tuple(tuple(r) for r in corr), nu).loglik(rows)

    grid = list(nu_grid) if nu_grid is not None else [2.5, 4.0, 6.0, 10.0, 20.0, 50.0, 100.0]
    if not grid or any(not g > 0 for g in grid):
        raise ValueError("nu_grid must contain positive values")
    vals = [ll(g) for g in grid]
    i = max(range(len(grid)), key=vals.__getitem__)
    if nu_grid is None and 0 < i < len(grid) - 1:
        lx, fx = _golden_max(
            lambda a: ll(math.exp(a)), math.log(grid[i - 1]), math.log(grid[i + 1]), 1e-3
        )
        if fx > vals[i]:
            return EllipticalCopula(tuple(tuple(r) for r in corr), math.exp(lx)), fx
    return EllipticalCopula(tuple(tuple(r) for r in corr), grid[i]), vals[i]


# --------------------------------------------------------------------------------------
# Copula pairs trading (Liew-Wu 2013; Xie et al. 2016)
# --------------------------------------------------------------------------------------
def mispricing_index(
    copula: Copula, u: Sequence[float], v: Sequence[float]
) -> tuple[list[float], list[float]]:
    """Mispricing indices ``MI_1|2 = P(U1 <= u | U2 = v) - 0.5`` and ``MI_2|1`` per bar.

    ``u, v`` are the marginal probability-integral transforms of the two returns.  Each value
    lies in ``(-0.5, 0.5)``; ``MI_1|2`` strongly negative says asset 1 is cheap relative to
    asset 2.  Uses only the pair observed at the same bar (causal) given a fixed copula.
    """
    us, vs = _pair(u, v)
    return (
        [copula.cond_cdf(a, b, 2) - 0.5 for a, b in zip(us, vs, strict=True)],
        [copula.cond_cdf(a, b, 1) - 0.5 for a, b in zip(us, vs, strict=True)],
    )


def cumulative_mispricing_index(mi: Sequence[float], reset_on_cross: bool = True) -> list[float]:
    """Running sum of mispricing indices (Xie et al. 2016); with ``reset_on_cross`` the sum
    restarts from the current value whenever it changes sign.  Causal."""
    out: list[float] = []
    total = 0.0
    for m in finite_series(mi, "mi", minimum=0):
        new = total + m
        if reset_on_cross and total != 0.0 and new * total < 0.0:
            new = m
        total = new
        out.append(total)
    return out


@dataclass(frozen=True, slots=True)
class CopulaPairsSignals:
    """Output of ``copula_pairs_signals`` for the trading window (one entry per bar).

    ``position`` is ``+1`` (long asset 1 / short asset 2), ``-1`` (opposite) or ``0`` and is
    the position to hold *after* the bar's close, decided with data up to that bar.
    """

    fit: CopulaFit
    mi_1_given_2: list[float]
    mi_2_given_1: list[float]
    position: list[int]


def copula_pairs_signals(
    returns_1: Sequence[float],
    returns_2: Sequence[float],
    formation: int,
    *,
    entry: float = 0.45,
    exit_level: float = 0.0,
    candidates: Sequence[tuple[str, int]] | None = None,
) -> CopulaPairsSignals:
    """Copula pairs-trading signals: fit on a formation window, trade the rest.

    Formation window (first ``formation`` bars): empirical marginals from the sample, a copula
    chosen by AIC among ``candidates``.  Trading bars: the value ``x_t`` is transformed with
    the *formation* empirical CDF (rank / (n + 1), no look-ahead), the mispricing indices
    ``MI_1|2, MI_2|1`` are computed from the fitted conditional probabilities, and the
    position follows Liew and Wu (2013) with the Xie et al. (2016) mispricing-index scale:
    go long 1 / short 2 when ``MI_1|2 <= -entry`` and ``MI_2|1 >= entry``; short 1 / long 2
    on the mirror image (default ``entry=0.45`` equals the 5% / 95% conditional probability
    rule); exit when both indices have crossed ``exit_level`` back (``MI_1|2 >= exit_level``
    and ``MI_2|1 <= exit_level`` for a long).  ``returns_*`` are per-bar returns; the output
    covers bars ``formation..n-1``.
    """
    r1 = finite_series(returns_1, "returns_1", minimum=20)
    r2 = finite_series(returns_2, "returns_2", minimum=20)
    n = same_length(returns_1=r1, returns_2=r2)
    int_at_least(formation, "formation", 20)
    if formation >= n:
        raise ValueError("formation must be smaller than the series length")
    if not 0.0 < entry < 0.5:
        raise ValueError("entry must lie in (0, 0.5)")
    f1, f2 = sorted(r1[:formation]), sorted(r2[:formation])
    u_form = pseudo_observations(r1[:formation])
    v_form = pseudo_observations(r2[:formation])
    fit = select_copula(u_form, v_form, candidates)[0]

    def ecdf(sorted_sample: list[float], x: float) -> float:
        k = bisect_right(sorted_sample, x)
        return min(
            max(k / (formation + 1.0), 0.5 / (formation + 1.0)), 1.0 - 0.5 / (formation + 1.0)
        )

    u_t = [ecdf(f1, x) for x in r1[formation:]]
    v_t = [ecdf(f2, x) for x in r2[formation:]]
    mi1, mi2 = mispricing_index(fit.copula, u_t, v_t)
    pos: list[int] = []
    cur = 0
    for a, b in zip(mi1, mi2, strict=True):
        if cur == 0:
            if a <= -entry and b >= entry:
                cur = 1
            elif a >= entry and b <= -entry:
                cur = -1
        elif cur == 1 and a >= exit_level and b <= exit_level:
            cur = 0
        elif cur == -1 and a <= exit_level and b >= exit_level:
            cur = 0
        pos.append(cur)
    return CopulaPairsSignals(fit, mi1, mi2, pos)


__all__ = [
    "Copula",
    "CopulaFit",
    "CopulaPairsSignals",
    "EllipticalCopula",
    "bvn_cdf",
    "bvt_cdf",
    "copula_pairs_signals",
    "cumulative_mispricing_index",
    "debye",
    "fit_copula",
    "fit_gaussian_copula",
    "fit_t_copula",
    "kendall_tau",
    "kendall_tau_to_param",
    "mispricing_index",
    "mvn_cdf",
    "mvt_cdf",
    "param_to_kendall_tau",
    "pseudo_observations",
    "select_copula",
    "spearman_rho_sample",
    "t_cdf",
    "t_pdf",
    "t_ppf",
]
