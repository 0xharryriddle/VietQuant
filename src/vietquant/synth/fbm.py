"""Exact fractional Gaussian noise / fractional Brownian motion and Hurst estimators (stdlib).

Fractional Gaussian noise (fGn) with Hurst exponent ``H`` in (0, 1) is the stationary Gaussian
sequence with autocovariance (Mandelbrot and Van Ness, *SIAM Review* 10(4), 1968)

    γ(k) = (|k + 1|^{2H} − 2|k|^{2H} + |k − 1|^{2H}) / 2,

and fractional Brownian motion (fBm) is its cumulative sum.  Three *exact* samplers:

* ``"davies-harte"`` -- circulant embedding (Davies and Harte, *Biometrika* 74(1), 1987; Wood
  and Chan, *J. Comput. Graph. Statist.* 3(4), 1994).  ``O(n log n)`` per FFT; each complex FFT
  yields two independent paths.  The embedding is non-negative definite for every ``H`` in
  (0, 1) (Craigmile, *J. Time Ser. Anal.* 24, 2003) but the eigenvalues are checked; a
  negative one raises :class:`CirculantEmbeddingError` unless ``fallback=True``, in which case
  the Cholesky sampler is used and a :class:`RuntimeWarning` is emitted.
* ``"cholesky"`` -- Cholesky factor of the Toeplitz covariance, ``O(n³)``.
* ``"hosking"`` -- Durbin–Levinson recursion (Hosking, *Water Resour. Res.* 20(12), 1984),
  ``O(n²)`` per path.

Hurst estimators for increments (fGn) or levels (fBm):

* :func:`hurst_aggregated_variance` -- slope of ``log Var(block mean)`` against ``log m``
  (``= 2H − 2``; Beran, *Statistics for Long-Memory Processes*, 1994).
* :func:`hurst_whittle` -- Gaussian Whittle MLE with the exact fGn spectral density by series
  (Whittle 1953; Fox and Taqqu, *Ann. Statist.* 14(2), 1986; Paxson, *Comput. Commun. Rev.*
  27(5), 1997 for the truncated series), with the asymptotic standard error.
* Gatheral–Jaisson–Rosenbaum (2018) smoothness/variogram estimator on log-volatility:
  :func:`vietquant.synth.rough.roughness_exponent` (already implemented there, not duplicated);
  DFA: ``vietquant.stats.directional.hurst_exponent(x, method="dfa")``.

All samplers use a seeded ``random.Random`` (equal inputs give equal outputs).  Paths are
path-major ``list[list[float]]`` with column 0 equal to ``0``.
"""

from __future__ import annotations

import math
import random
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul

from vietquant.numerics import LinAlgError, cholesky, fft

Paths = list[list[float]]
_METHODS = ("davies-harte", "cholesky", "hosking")


class CirculantEmbeddingError(ValueError):
    """Davies–Harte circulant embedding has a negative eigenvalue (cannot sample exactly)."""


def _hurst(value: object, name: str = "hurst") -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not 0.0 < value < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1, got {value!r}")
    return float(value)


def _count(value: object, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def fgn_autocovariance(hurst: float, n_lags: int) -> list[float]:
    """Exact fGn autocovariance ``γ(0..n_lags-1)`` for unit-time increments of unit-variance fBm.

    Dimensionless (increments of standard fBm over a step of length 1); scale by ``dt^{2H}`` for
    a step ``dt``.  No look-ahead concept (a deterministic function of ``H``).
    """
    h = _hurst(hurst)
    _count(n_lags, "n_lags")
    two_h = 2.0 * h
    return [
        0.5 * ((k + 1.0) ** two_h - 2.0 * k**two_h + abs(k - 1.0) ** two_h) for k in range(n_lags)
    ]


def _circulant_eigenvalues(gamma: Sequence[float], n: int) -> list[float]:
    """Eigenvalues of the ``2n`` circulant embedding of ``γ(0..n)`` (needs ``len(gamma) = n+1``)."""
    first_row = list(gamma) + list(reversed(gamma[1:n]))
    lam = [z.real for z in fft(first_row)]
    return lam


def circulant_min_eigenvalue(hurst: float, n: int) -> float:
    """Smallest eigenvalue of the Davies–Harte embedding for ``n`` steps (≥ 0 for all ``H``)."""
    gamma = fgn_autocovariance(hurst, _count(n, "n") + 1)
    return min(_circulant_eigenvalues(gamma, n))


def _davies_harte(
    n: int, h: float, n_paths: int, rng: random.Random, fallback: bool
) -> list[list[float]] | None:
    gamma = fgn_autocovariance(h, n + 1)
    lam = _circulant_eigenvalues(gamma, n)
    m = 2 * n
    tol = 1e-10 * max(lam)
    if min(lam) < -tol:
        msg = (
            f"Davies-Harte embedding has a negative eigenvalue ({min(lam):.3e}) for "
            f"H={h}, n={n}; use method='cholesky' or 'hosking', or pass fallback=True"
        )
        if not fallback:
            raise CirculantEmbeddingError(msg)
        warnings.warn(msg + "; falling back to Cholesky", RuntimeWarning, stacklevel=3)
        return None
    scale = [math.sqrt(max(v, 0.0) / m) for v in lam]
    out: list[list[float]] = []
    gauss = rng.gauss
    while len(out) < n_paths:
        w = [complex(gauss(0.0, 1.0), gauss(0.0, 1.0)) * s for s in scale]
        x = fft(w)
        out.append([z.real for z in x[:n]])
        if len(out) < n_paths:
            out.append([z.imag for z in x[:n]])
    return out


def _cholesky_fgn(n: int, h: float, n_paths: int, rng: random.Random) -> list[list[float]]:
    gamma = fgn_autocovariance(h, n)
    cov = [[gamma[abs(i - j)] for j in range(n)] for i in range(n)]
    try:
        low = cholesky(cov)
    except LinAlgError as exc:  # pragma: no cover - fGn covariance is positive definite
        raise ValueError(f"fGn covariance is not numerically positive definite: {exc}") from exc
    out = []
    for _ in range(n_paths):
        z = [rng.gauss(0.0, 1.0) for _ in range(n)]
        out.append([sum(map(mul, low[i][: i + 1], z[: i + 1])) for i in range(n)])
    return out


def _hosking(n: int, h: float, n_paths: int, rng: random.Random) -> list[list[float]]:
    gamma = fgn_autocovariance(h, n)
    # Durbin-Levinson: rows[t][i] = phi_{t, t-i} so that the predictor is dot(rows[t], x[:t]).
    rows: list[list[float]] = [[]]
    sd = [math.sqrt(gamma[0])]
    var = gamma[0]
    phi: list[float] = []
    for t in range(1, n):
        num = gamma[t] - sum(map(mul, phi, gamma[t - 1 : 0 : -1]))
        k = num / var
        phi = [p - k * q for p, q in zip(phi, reversed(phi), strict=True)] + [k]
        var *= 1.0 - k * k
        if var <= 0.0:  # pragma: no cover - not reachable for H in (0, 1)
            raise ValueError("Durbin-Levinson variance collapsed; fGn is numerically singular")
        rows.append(phi[::-1])
        sd.append(math.sqrt(var))
    out = []
    for _ in range(n_paths):
        x: list[float] = []
        for t in range(n):
            mean = sum(map(mul, rows[t], x)) if t else 0.0
            x.append(mean + sd[t] * rng.gauss(0.0, 1.0))
        out.append(x)
    return out


def fgn_paths(
    n_steps: int,
    n_paths: int,
    rng: random.Random,
    *,
    hurst: float,
    method: str = "davies-harte",
    fallback: bool = False,
) -> Paths:
    """``n_paths`` independent fGn samples of length ``n_steps`` (unit step, unit-variance fBm).

    ``method`` is ``"davies-harte"``, ``"cholesky"`` or ``"hosking"`` (all exact).  With
    ``davies-harte`` a negative circulant eigenvalue raises :class:`CirculantEmbeddingError`;
    ``fallback=True`` instead switches to Cholesky with a :class:`RuntimeWarning`.  ``H = ½``
    gives i.i.d. standard normals.  Increments over a step ``dt`` scale by ``dt^H``.
    """
    n = _count(n_steps, "n_steps")
    p = _count(n_paths, "n_paths")
    h = _hurst(hurst)
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if method == "davies-harte":
        res = _davies_harte(n, h, p, rng, fallback)
        return res if res is not None else _cholesky_fgn(n, h, p, rng)
    if method == "cholesky":
        return _cholesky_fgn(n, h, p, rng)
    return _hosking(n, h, p, rng)


def fbm_paths(
    n_steps: int,
    n_paths: int,
    rng: random.Random,
    *,
    hurst: float,
    horizon: float = 1.0,
    method: str = "davies-harte",
    fallback: bool = False,
) -> Paths:
    """Fractional Brownian motion on ``[0, horizon]`` at ``n_steps`` equal steps.

    ``Var(B_t) = t^{2H}`` (``t`` in the units of ``horizon``).  Returns ``n_paths`` paths of
    ``n_steps + 1`` values, column 0 equal to 0.  See :func:`fgn_paths` for ``method``.
    """
    if isinstance(horizon, bool) or not math.isfinite(horizon) or horizon <= 0.0:
        raise ValueError("horizon must be a positive finite number")
    h = _hurst(hurst)
    scale = (horizon / n_steps) ** h if n_steps > 0 else 1.0
    noise = fgn_paths(n_steps, n_paths, rng, hurst=h, method=method, fallback=fallback)
    paths = []
    for inc in noise:
        level = [0.0]
        acc = 0.0
        for v in inc:
            acc += v * scale
            level.append(acc)
        paths.append(level)
    return paths


# ------------------------------------------------------------------------------ estimators


def _slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    sxx = math.fsum((x - mx) ** 2 for x in xs)
    return math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx


def _finite(x: Sequence[float], name: str, minimum: int) -> list[float]:
    out = [float(v) for v in x]
    if len(out) < minimum:
        raise ValueError(f"{name} needs at least {minimum} observations, got {len(out)}")
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name} must be finite")
    return out


def hurst_aggregated_variance(
    increments: Sequence[float], *, min_block: int = 2, n_sizes: int = 12
) -> float:
    """Hurst exponent of fGn-like **increments** by the aggregated-variance method.

    For block sizes ``m`` (geometric from ``min_block`` to ``n // 10``) the sample variance of
    non-overlapping block means scales as ``m^{2H−2}``; ``H = 1 + slope / 2``.  Whole-sample
    (looks at the full series).  Biased low for ``H`` near 1 in short samples.
    """
    x = _finite(increments, "increments", 50)
    _count(min_block, "min_block", 1)
    n = len(x)
    hi = n // 10
    if hi < 2 * min_block:
        raise ValueError("series too short for the requested min_block")
    sizes = sorted(
        {round(min_block * (hi / min_block) ** (k / (n_sizes - 1))) for k in range(n_sizes)}
    )
    log_m: list[float] = []
    log_v: list[float] = []
    for m in sizes:
        k = n // m
        means = [math.fsum(x[i * m : (i + 1) * m]) / m for i in range(k)]
        mu = math.fsum(means) / k
        v = math.fsum((b - mu) ** 2 for b in means) / (k - 1)
        if v > 0.0:
            log_m.append(math.log(m))
            log_v.append(math.log(v))
    if len(log_m) < 3:
        raise ValueError("increments are (nearly) constant; Hurst exponent is undefined")
    return 1.0 + 0.5 * _slope(log_m, log_v)


def fgn_spectral_density(freq: float, hurst: float, *, terms: int = 20) -> float:
    """Spectral density of unit-variance fGn at angular frequency ``freq`` in (0, π].

    ``f(λ) = 2 sin(πH) Γ(2H+1) (1 − cos λ) Σ_{j∈Z} |2πj + λ|^{−2H−1}``, normalised so that
    ``γ(k) = (1/π) ∫_0^π cos(kλ) f(λ) dλ`` (``f ≡ 1`` at ``H = ½``; Beran's density times
    ``2π``).  The series is summed over ``|j| ≤ terms`` plus a midpoint-rule integral for the
    tails (Paxson 1997).
    """
    h = _hurst(hurst)
    if not 0.0 < freq <= math.pi:
        raise ValueError("freq must be in (0, pi]")
    a = 2.0 * h + 1.0
    s = freq**-a
    two_pi = 2.0 * math.pi
    for j in range(1, terms + 1):
        s += (two_pi * j + freq) ** -a + (two_pi * j - freq) ** -a
    edge = two_pi * (terms + 0.5)
    s += ((edge + freq) ** (1.0 - a) + (edge - freq) ** (1.0 - a)) / (two_pi * (a - 1.0))
    return 2.0 * math.sin(math.pi * h) * math.gamma(a) * (1.0 - math.cos(freq)) * s


@dataclass(frozen=True, slots=True)
class WhittleFit:
    """``hurst`` MLE, asymptotic ``stderr``, and the profiled spectral scale ``sigma2``.

    ``sigma2`` multiplies :func:`fgn_spectral_density` (``≈ 1/(2π)`` for unit-variance noise).
    """

    hurst: float
    stderr: float
    sigma2: float


def hurst_whittle(increments: Sequence[float], *, tol: float = 1e-6) -> WhittleFit:
    """Gaussian Whittle MLE of ``H`` from fGn **increments** (whole-sample).

    Minimises ``log(mean(I_j / f_j)) + mean(log f_j)`` over ``H ∈ (0.01, 0.99)`` where ``I_j`` is
    the periodogram at the Fourier frequencies and ``f_j`` the fGn spectral density; the scale
    ``σ²`` is profiled out.  ``stderr`` is the asymptotic ``sqrt(4π / (n ∫ (∂ log f/∂H)²))``
    (Fox and Taqqu 1986).  The mean is removed first.
    """
    x = _finite(increments, "increments", 64)
    n = len(x)
    mu = math.fsum(x) / n
    centred = [v - mu for v in x]
    spec = fft(centred)
    n_freq = (n - 1) // 2
    lams = [2.0 * math.pi * j / n for j in range(1, n_freq + 1)]
    per = [abs(spec[j]) ** 2 / (2.0 * math.pi * n) for j in range(1, n_freq + 1)]
    if max(per) <= 0.0:
        raise ValueError("increments are constant; Hurst exponent is undefined")

    def logf(h: float) -> list[float]:
        return [math.log(fgn_spectral_density(lam, h)) for lam in lams]

    def objective(h: float) -> float:
        lf = logf(h)
        q = math.fsum(i * math.exp(-v) for i, v in zip(per, lf, strict=True)) / n_freq
        return math.log(q) + math.fsum(lf) / n_freq

    lo, hi = 0.01, 0.99
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = hi - phi * (hi - lo), lo + phi * (hi - lo)
    fc, fd = objective(c), objective(d)
    while hi - lo > tol:
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = objective(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = objective(d)
    h_hat = 0.5 * (lo + hi)
    lf = logf(h_hat)
    sigma2 = math.fsum(i * math.exp(-v) for i, v in zip(per, lf, strict=True)) / n_freq
    h_up, h_dn = min(h_hat + 1e-4, 0.999), max(h_hat - 1e-4, 0.001)
    up, dn = logf(h_up), logf(h_dn)
    deriv = [(u - d) / (h_up - h_dn) for u, d in zip(up, dn, strict=True)]
    mean_d = math.fsum(deriv) / n_freq  # profiling out the scale centres the score
    integral = 2.0 * (2.0 * math.pi / n) * math.fsum((v - mean_d) ** 2 for v in deriv)
    stderr = math.sqrt(4.0 * math.pi / (n * integral))
    return WhittleFit(h_hat, stderr, sigma2)


__all__ = [
    "CirculantEmbeddingError",
    "WhittleFit",
    "circulant_min_eigenvalue",
    "fbm_paths",
    "fgn_autocovariance",
    "fgn_paths",
    "fgn_spectral_density",
    "hurst_aggregated_variance",
    "hurst_whittle",
]
