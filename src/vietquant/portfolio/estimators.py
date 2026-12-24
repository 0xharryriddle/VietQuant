"""Covariance and expected-return estimators beyond :mod:`~vietquant.portfolio.covariance`.

Pure Python (stdlib only), matrices are ``list[list[float]]``, returns are ``T x N`` row
matrices (newest row last).  Covariance: :func:`semicovariance`, :func:`oas_covariance`,
:func:`ledoit_wolf_shrinkage` (single-factor, constant-correlation or identity target),
:func:`nearest_psd` / :func:`nearest_correlation`, Marchenko-Pastur
:func:`denoise_covariance` and :func:`detone_covariance`, :func:`gerber_covariance`,
:func:`graphical_lasso` and :func:`regime_adjusted_covariance`.  Expected returns:
:func:`ew_mean`, :func:`capm_returns`, :func:`james_stein_mean`.

:func:`estimate_covariance_ext` dispatches by name over these and the base estimators.
Nothing here edits :mod:`~vietquant.portfolio.covariance`; the optimiser strategies keep using its
``estimate_covariance``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.numerics.linalg import (
    LinAlgError,
    check_square,
    eigh,
    inv_spd,
    matvec,
    require_numpy,
)
from vietquant.plugins import PluginError, Registry
from vietquant.portfolio.covariance import (
    corr_to_cov,
    cov_to_corr,
    ddof_scale,
    estimate_covariance,
    ewma_covariance,
    ledoit_wolf,
    sample_covariance,
)

Matrix = list[list[float]]

__all__ = [
    "COVARIANCE_METHODS_EXT",
    "DenoisedCovariance",
    "capm_returns",
    "covariance_estimators",
    "denoise_covariance",
    "detone_covariance",
    "estimate_covariance_ext",
    "ew_mean",
    "gerber_covariance",
    "graphical_lasso",
    "james_stein_mean",
    "ledoit_wolf_shrinkage",
    "marchenko_pastur_edges",
    "marchenko_pastur_pdf",
    "nearest_correlation",
    "nearest_psd",
    "oas_covariance",
    "regime_adjusted_covariance",
    "semicovariance",
]

COVARIANCE_METHODS_EXT = (
    "sample",
    "ewma",
    "ledoit_wolf",
    "ledoit_wolf_identity",
    "ledoit_wolf_single_factor",
    "oas",
    "semicovariance",
    "denoised",
    "detoned",
    "gerber",
    "graphical_lasso",
    "regime_adjusted",
)


def _rows(returns: Sequence[Sequence[float]], minimum: int = 2) -> list[list[float]]:
    rows = [[float(v) for v in r] for r in returns]
    if len(rows) < minimum:
        raise ValueError(f"need at least {minimum} return rows, got {len(rows)}")
    width = len(rows[0]) if rows else 0
    if width == 0 or any(len(r) != width for r in rows):
        raise ValueError("returns must be a rectangular T x N matrix with N >= 1")
    if not all(math.isfinite(v) for r in rows for v in r):
        raise ValueError("returns must be finite")
    return rows


def _cols(rows: list[list[float]]) -> list[list[float]]:
    return [list(c) for c in zip(*rows, strict=True)]


def _centered_cols(rows: list[list[float]]) -> list[list[float]]:
    out = []
    for c in _cols(rows):
        m = math.fsum(c) / len(c)
        out.append([v - m for v in c])
    return out


def _gram(cols: list[list[float]], scale: float) -> Matrix:
    n = len(cols)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            v = math.fsum(a * b for a, b in zip(cols[i], cols[j], strict=True)) * scale
            out[i][j] = out[j][i] = v
    return out


def _symmetrize(a: Sequence[Sequence[float]]) -> Matrix:
    n = len(a)
    return [[0.5 * (a[i][j] + a[j][i]) for j in range(n)] for i in range(n)]


def _recompose(
    values: Sequence[float], vectors: Sequence[Sequence[float]], backend: str = "python"
) -> Matrix:
    """``V diag(values) V'``."""
    if backend == "numpy":
        np = require_numpy()
        v = np.asarray(vectors, dtype=float)
        return ((v * np.asarray(values, dtype=float)) @ v.T).tolist()
    n = len(values)
    out = [[0.0] * n for _ in range(n)]
    for k in range(n):
        lam = values[k]
        if lam == 0.0:
            continue
        for i in range(n):
            vi = vectors[i][k] * lam
            for j in range(i, n):
                out[i][j] += vi * vectors[j][k]
    for i in range(n):
        for j in range(i):
            out[i][j] = out[j][i]
    return out


# ----------------------------------------------------------------------------------------
# Covariance estimators
# ----------------------------------------------------------------------------------------


def semicovariance(
    returns: Sequence[Sequence[float]],
    benchmark: float | Sequence[float] = 0.0,
    *,
    ddof: int = 0,
) -> Matrix:
    """Downside semicovariance ``(1/T) Σ_t min(r_ti - b_i, 0) · min(r_tj - b_j, 0)``.

    ``benchmark`` is a scalar or per-asset return below which a period counts as downside
    (``0`` by default; pass the sample mean for the classic below-mean semivariance).  The divisor
    is ``T`` (as in PyPortfolioOpt; ``ddof=1`` divides by ``T - 1``, the registry's scale), so a
    return set with no value below the benchmark has a zero matrix.  The result is positive
    semi-definite (a Gram matrix).
    """
    rows = _rows(returns, 1)
    n = len(rows[0])
    b = (
        [float(benchmark)] * n
        if isinstance(benchmark, int | float)
        else [float(v) for v in benchmark]
    )
    if len(b) != n:
        raise ValueError("benchmark must be a scalar or one value per asset")
    down = [[min(v - b[i], 0.0) for i, v in enumerate(r)] for r in rows]
    return _gram(_cols(down), ddof_scale(len(rows), ddof) / len(rows))


def oas_covariance(returns: Sequence[Sequence[float]], *, ddof: int = 0) -> tuple[Matrix, float]:
    """Oracle Approximating Shrinkage (Chen, Wiesel, Eldar, Hero 2010) and its intensity.

    ``S`` is the ``1/T`` sample covariance, ``μ = tr S / N``, ``α = tr(S²)/N²`` (mean squared
    entry); ``δ = min(1, (α + μ²) / ((T + 1)(α - μ²/N)))`` (the form scikit-learn uses, which
    drops the paper's ``2/N`` terms) and the estimate is ``(1 - δ) S + δ μ I``.  ``δ`` falls to 0
    as ``T`` grows when the true covariance is not spherical, so the estimate tends to ``S``.
    ``ddof=1`` multiplies the matrix by ``T / (T - 1)`` (the registry's scale; ``δ`` is
    unchanged).  Returns ``(cov, delta)``.
    """
    rows = _rows(returns)
    t, n = len(rows), len(rows[0])
    s = _gram(_centered_cols(rows), 1.0 / t)
    mu = sum(s[i][i] for i in range(n)) / n
    alpha = sum(s[i][j] ** 2 for i in range(n) for j in range(n)) / (n * n)
    num = alpha + mu * mu
    den = (t + 1.0) * (alpha - mu * mu / n)
    delta = 1.0 if den <= 0.0 else min(num / den, 1.0)
    scale = ddof_scale(t, ddof)
    out = [[scale * ((1.0 - delta) * s[i][j] + (delta * mu if i == j else 0.0)) for j in range(n)]
           for i in range(n)]  # fmt: skip
    return out, delta


def ledoit_wolf_shrinkage(
    returns: Sequence[Sequence[float]],
    target: str = "single_factor",
    *,
    market: Sequence[float] | None = None,
    ddof: int = 0,
) -> tuple[Matrix, float]:
    """Ledoit-Wolf shrinkage towards ``single_factor``, ``constant_correlation`` or ``identity``.

    ``single_factor`` is the Ledoit-Wolf (2003) single-index target ``F = σ_m² β β' + diag(ε)``
    with the optimal intensity of their ``covMarket`` estimator; the market return is the
    cross-sectional mean of the assets unless ``market`` (a length-``T`` series) is given.  The
    other two targets forward to :func:`~vietquant.portfolio.covariance.ledoit_wolf`.  Returns
    ``((1-δ) S + δ F, δ)`` with ``S`` the ``1/T`` sample covariance; ``ddof=1`` multiplies the
    matrix by ``T / (T - 1)`` (the registry's scale; ``δ`` is unchanged).
    """
    if target in ("identity", "constant_correlation"):
        if market is not None:
            raise ValueError("market is only used by the single_factor target")
        return ledoit_wolf(returns, target, ddof=ddof)
    if target != "single_factor":
        raise ValueError("target must be 'single_factor', 'constant_correlation' or 'identity'")
    rows = _rows(returns)
    t, n = len(rows), len(rows[0])
    scale = ddof_scale(t, ddof)
    cols = _centered_cols(rows)
    if market is None:
        xm = [math.fsum(cols[i][k] for i in range(n)) / n for k in range(t)]
    else:
        if len(market) != t:
            raise ValueError("market must have one value per return row")
        m0 = math.fsum(float(v) for v in market) / t
        xm = [float(v) - m0 for v in market]
    s = _gram(cols, 1.0 / t)
    covm = [math.fsum(cols[i][k] * xm[k] for k in range(t)) / t for i in range(n)]
    varm = math.fsum(v * v for v in xm) / t
    if varm <= 0.0:
        raise ValueError("market series has zero variance")
    prior = [[covm[i] * covm[j] / varm for j in range(n)] for i in range(n)]
    for i in range(n):
        prior[i][i] = s[i][i]
    c = sum((s[i][j] - prior[i][j]) ** 2 for i in range(n) for j in range(n))
    if c <= 0.0:
        return [[scale * v for v in row] for row in prior], 1.0
    y = [[cols[i][k] ** 2 for i in range(n)] for k in range(t)]  # t x n
    z = [[cols[i][k] * xm[k] for i in range(n)] for k in range(t)]
    p_ = sum(sum(r) ** 2 for r in y) / t - sum(s[i][j] ** 2 for i in range(n) for j in range(n))
    rdiag = sum(v * v for r in y for v in r) / t - sum(s[i][i] ** 2 for i in range(n))
    v1 = [[math.fsum(y[k][i] * z[k][j] for k in range(t)) / t - covm[i] * s[i][j]
           for j in range(n)] for i in range(n)]  # fmt: skip
    roff1 = (
        sum(v1[i][j] * covm[j] for i in range(n) for j in range(n)) / varm
        - sum(v1[i][i] * covm[i] for i in range(n)) / varm
    )
    v3 = [[math.fsum(z[k][i] * z[k][j] for k in range(t)) / t - varm * s[i][j]
           for j in range(n)] for i in range(n)]  # fmt: skip
    roff3 = (
        sum(v3[i][j] * covm[i] * covm[j] for i in range(n) for j in range(n)) / varm**2
        - sum(v3[i][i] * covm[i] ** 2 for i in range(n)) / varm**2
    )
    r = rdiag + 2.0 * roff1 - roff3
    delta = max(0.0, min(1.0, (p_ - r) / c / t))
    out = [
        [scale * ((1.0 - delta) * s[i][j] + delta * prior[i][j]) for j in range(n)]
        for i in range(n)
    ]
    return out, delta


def nearest_psd(
    cov: Sequence[Sequence[float]],
    method: str = "spectral",
    *,
    epsilon: float = 0.0,
    backend: str = "python",
) -> Matrix:
    """Nearest positive semi-definite matrix.

    ``spectral`` (default): symmetrise and clip eigenvalues below ``epsilon`` up to ``epsilon``;
    this is the Frobenius-nearest PSD matrix (``epsilon = 0``).  ``diag``: add ``epsilon - λ_min``
    to the diagonal when ``λ_min < epsilon`` (PyPortfolioOpt's fix; not Frobenius-nearest, keeps
    the off-diagonals).  ``higham``: Higham's (2002) nearest *correlation* matrix of the implied
    correlation, rescaled by the original volatilities (unit-diagonal projection, so the
    variances survive).  ``epsilon`` must be nonnegative.  ``backend="numpy"`` runs the
    eigen-decomposition and the recomposition with NumPy (``fast`` extra) for large matrices; the
    default ``"python"`` is dependency-free and deterministic.
    """
    n = check_square(cov, "cov")
    if not (math.isfinite(epsilon) and epsilon >= 0):
        raise ValueError("epsilon must be nonnegative and finite")
    a = _symmetrize(cov)
    if method == "higham":
        vols = [math.sqrt(a[i][i]) if a[i][i] > 0 else 0.0 for i in range(n)]
        if any(v <= 0 for v in vols):
            raise ValueError("higham needs positive diagonal entries")
        corr = [[a[i][j] / (vols[i] * vols[j]) for j in range(n)] for i in range(n)]
        return corr_to_cov(nearest_correlation(corr, epsilon=epsilon, backend=backend), vols)
    values, vectors = eigh(a, backend=backend)
    if method == "spectral":
        return _recompose([max(v, epsilon) for v in values], vectors, backend)
    if method == "diag":
        shift = max(0.0, epsilon - values[0])
        return [[a[i][j] + (shift if i == j else 0.0) for j in range(n)] for i in range(n)]
    raise ValueError("method must be 'spectral', 'diag' or 'higham'")


def nearest_correlation(
    corr: Sequence[Sequence[float]],
    *,
    epsilon: float = 0.0,
    tol: float = 1e-12,
    max_iter: int = 500,
    backend: str = "python",
) -> Matrix:
    """Higham's alternating projections (with Dykstra's correction) to the nearest correlation
    matrix: unit diagonal, eigenvalues at least ``epsilon``, Frobenius distance minimal.
    ``backend="numpy"`` uses NumPy for the eigen-decompositions (``fast`` extra)."""
    n = check_square(corr, "corr")
    y = _symmetrize(corr)
    ds = [[0.0] * n for _ in range(n)]
    for _ in range(max_iter):
        r = [[y[i][j] - ds[i][j] for j in range(n)] for i in range(n)]
        values, vectors = eigh(r, backend=backend)
        x = _recompose([max(v, epsilon) for v in values], vectors, backend)
        ds = [[x[i][j] - r[i][j] for j in range(n)] for i in range(n)]
        new = [row[:] for row in x]
        for i in range(n):
            new[i][i] = 1.0
        change = max(abs(new[i][j] - y[i][j]) for i in range(n) for j in range(n))
        y = new
        if change <= tol:
            break
    return _symmetrize(y)


def marchenko_pastur_edges(n_assets: int, n_obs: int, sigma2: float = 1.0) -> tuple[float, float]:
    """Edges ``σ² (1 ∓ √(N/T))²`` of the Marchenko-Pastur law of the eigenvalues of the sample
    correlation matrix of ``N`` iid series of length ``T`` (``σ²`` the noise variance)."""
    if n_assets < 1 or n_obs < 1:
        raise ValueError("n_assets and n_obs must be positive")
    if not (math.isfinite(sigma2) and sigma2 > 0):
        raise ValueError("sigma2 must be positive and finite")
    root = math.sqrt(n_assets / n_obs)
    return sigma2 * (1.0 - root) ** 2, sigma2 * (1.0 + root) ** 2


def marchenko_pastur_pdf(x: float, n_assets: int, n_obs: int, sigma2: float = 1.0) -> float:
    """Marchenko-Pastur density ``T/N · √((λ+ - x)(x - λ-)) / (2π σ² x)`` (0 outside the edges)."""
    lo, hi = marchenko_pastur_edges(n_assets, n_obs, sigma2)
    if not lo < x < hi or x <= 0:
        return 0.0
    q = n_obs / n_assets
    return q * math.sqrt((hi - x) * (x - lo)) / (2.0 * math.pi * sigma2 * x)


@dataclass(frozen=True, slots=True)
class DenoisedCovariance:
    """Result of :func:`denoise_covariance`.

    ``cov`` / ``corr`` are the cleaned matrices, ``n_signal`` the number of eigenvalues above the
    Marchenko-Pastur upper edge ``lambda_max`` for the fitted noise variance ``sigma2``;
    ``eigenvalues`` are the sample correlation eigenvalues, descending.
    """

    cov: Matrix
    corr: Matrix
    n_signal: int
    sigma2: float
    lambda_max: float
    eigenvalues: tuple[float, ...]


def denoise_covariance(
    returns: Sequence[Sequence[float]] | None = None,
    *,
    cov: Sequence[Sequence[float]] | None = None,
    n_obs: int | None = None,
    method: str = "constant",
    alpha: float = 0.5,
    sigma2: float | None = None,
    backend: str = "python",
) -> DenoisedCovariance:
    """Marchenko-Pastur denoising of the correlation matrix (López de Prado 2018).

    Give ``returns`` (``T x N``) or a covariance ``cov`` with the observation count ``n_obs``.
    The noise variance ``σ²`` is fitted by the iteration of Laloux et al.: the eigenvalues of the
    correlation matrix above ``λ+ = σ²(1 + √(N/T))²`` are signal and ``σ²`` is the mean of the
    rest (so the trace stays ``N``); iterate until the signal count is stable.  ``sigma2`` fixes it.

    ``method="constant"`` replaces every noise eigenvalue by their average.
    ``method="target_shrink"`` keeps the signal part ``C_s``, and rebuilds
    ``C = C_s + α C_n + (1 - α) diag(C_n)`` from the noise part ``C_n`` (``alpha`` in ``[0, 1]``).
    The correlation is renormalised to a unit diagonal and rescaled by the original volatilities.
    For iid data no eigenvalue exceeds the edge, so ``constant`` returns (almost surely) the
    identity correlation.  ``backend="numpy"`` runs the eigen-decomposition and recomposition
    with NumPy (``fast`` extra) for large ``N``; ``"python"`` (default) is dependency-free.
    """
    if method not in ("constant", "target_shrink"):
        raise ValueError("method must be 'constant' or 'target_shrink'")
    if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    if (returns is None) == (cov is None):
        raise ValueError("give exactly one of returns or cov")
    if returns is not None:
        rows = _rows(returns)
        n_obs = len(rows)
        cov = sample_covariance(rows)
    if n_obs is None or n_obs < 2:
        raise ValueError("n_obs (the number of observations) is required with cov")
    assert cov is not None
    n = check_square(cov, "cov")
    corr, vols = cov_to_corr(cov)
    values, vectors = eigh(corr, backend=backend)
    order = list(range(n - 1, -1, -1))
    lam = [values[k] for k in order]
    vec = [[vectors[i][k] for k in order] for i in range(n)]
    ratio = math.sqrt(n / n_obs)
    if sigma2 is None:
        s2, k = 1.0, -1
        for _ in range(100):
            hi = s2 * (1.0 + ratio) ** 2
            count = sum(1 for v in lam if v > hi)
            if count == n or count == k:
                break
            k = count
            s2 = max((n - sum(lam[:count])) / (n - count), 1e-12)
    else:
        if not (math.isfinite(sigma2) and sigma2 > 0):
            raise ValueError("sigma2 must be positive and finite")
        s2 = float(sigma2)
    hi = s2 * (1.0 + ratio) ** 2
    k = sum(1 for v in lam if v > hi)
    if k == n:
        return DenoisedCovariance([list(map(float, r)) for r in cov], corr, k, s2, hi, tuple(lam))
    if method == "constant":
        noise = sum(lam[k:]) / (n - k)
        new_lam = lam[:k] + [noise] * (n - k)
        denoised = _recompose(new_lam, vec, backend)
    else:
        signal = _recompose(lam[:k] + [0.0] * (n - k), vec, backend)
        noise_part = _recompose([0.0] * k + lam[k:], vec, backend)
        denoised = [
            [
                signal[i][j] + (alpha * noise_part[i][j] if i != j else noise_part[i][i])
                for j in range(n)
            ]
            for i in range(n)
        ]
    out_corr, _ = cov_to_corr(denoised)
    return DenoisedCovariance(corr_to_cov(out_corr, vols), out_corr, k, s2, hi, tuple(lam))


def detone_covariance(
    cov: Sequence[Sequence[float]],
    n_components: int = 1,
    *,
    rescale: bool = True,
    backend: str = "python",
) -> Matrix:
    """Remove the market component(s): subtract the ``n_components`` largest eigen-components
    from the correlation matrix (López de Prado 2020, "detoning") and rescale by the volatilities.

    With ``rescale=True`` (default) the detoned correlation is renormalised to a unit diagonal;
    with ``False`` the diagonal keeps what is left of the variance.  The result is singular
    (rank ``N - n_components``), meant for clustering and the hierarchical allocators, not for
    inversion.  ``backend="numpy"`` uses NumPy for the eigen-decomposition (``fast`` extra).
    """
    n = check_square(cov, "cov")
    if isinstance(n_components, bool) or not (1 <= n_components < n):
        raise ValueError("n_components must satisfy 1 <= n_components < N")
    corr, vols = cov_to_corr(cov)
    values, vectors = eigh(corr, backend=backend)
    keep = [0.0] * (n - n_components) + list(values[n - n_components :])
    market = _recompose(keep, vectors, backend)
    detoned = [[corr[i][j] - market[i][j] for j in range(n)] for i in range(n)]
    if rescale:
        detoned, _ = cov_to_corr(detoned)
    return corr_to_cov(detoned, vols)


def gerber_covariance(
    returns: Sequence[Sequence[float]],
    threshold: float = 0.5,
    *,
    psd: bool = True,
    backend: str = "python",
) -> Matrix:
    """Gerber statistic covariance (Gerber, Markowitz, Ernst, Miao 2022): the paper's initial
    statistic ``(U - D)/(U + D)``, here on demeaned returns.  The paper's experiments use its
    second variant, ``(U - D)/(T - n_NN)``, on raw returns, so numbers differ from theirs.

    Thresholds are ``±threshold · σ_i`` on the demeaned returns.  Per pair, ``U`` counts periods
    where both assets exceed their threshold in the same direction and ``D`` periods where they do
    so in opposite directions; the co-movement is ``g_ij = (U - D) / (U + D)`` (0 if neither
    occurs) and ``Σ = diag(σ) G diag(σ)``.  Periods inside the thresholds carry no information
    and are ignored, which damps outliers.  ``threshold = 0`` makes ``g`` the average product of
    signs.  ``G`` is not guaranteed positive semi-definite; ``psd=True`` replaces it by the
    nearest correlation matrix (Higham; ``backend`` as in :func:`nearest_correlation`).
    """
    if not (math.isfinite(threshold) and threshold >= 0):
        raise ValueError("threshold must be nonnegative and finite")
    rows = _rows(returns)
    n = len(rows[0])
    cols = _centered_cols(rows)
    t = len(rows)
    vols = [math.sqrt(math.fsum(v * v for v in c) / (t - 1)) for c in cols]
    codes = []
    for i, c in enumerate(cols):
        cut = threshold * vols[i]
        codes.append([1 if v >= cut and vols[i] > 0 else -1 if v <= -cut and vols[i] > 0 else 0
                      for v in c])  # fmt: skip
    g = [[1.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            up = down = 0
            for a, b in zip(codes[i], codes[j], strict=True):
                if a and b:
                    if a == b:
                        up += 1
                    else:
                        down += 1
            g[i][j] = g[j][i] = (up - down) / (up + down) if up + down else 0.0
    if psd:
        g = nearest_correlation(g, backend=backend)
    return corr_to_cov(g, vols)


def graphical_lasso(
    cov: Sequence[Sequence[float]],
    alpha: float,
    *,
    max_iter: int = 200,
    tol: float = 1e-8,
    inner_iter: int = 500,
) -> tuple[Matrix, Matrix]:
    """Sparse inverse covariance by the graphical lasso (Friedman, Hastie, Tibshirani 2008).

    Maximises ``log det Θ - tr(S Θ) - α ‖Θ‖₁,offdiag`` (the diagonal is not penalised, as in
    scikit-learn's ``graphical_lasso``) by block coordinate descent over columns of the working
    covariance ``W`` with a coordinate-descent lasso inside; ``W`` keeps the diagonal of ``S``.
    Returns ``(W, Θ)``: at the optimum ``W = Θ⁻¹``, ``|W_ij - S_ij| ≤ α`` off the diagonal and
    equality with sign ``Θ_ij`` where ``Θ_ij ≠ 0``.  ``alpha = 0`` gives ``(S, S⁻¹)``; a large
    ``alpha`` gives a diagonal ``Θ``.  Cost is ``O(max_iter · N⁴)``: intended for small ``N``
    (tens).  Converges when the largest entry change of ``W`` in a sweep is at most ``tol``
    times the largest variance (so the stop does not depend on the units of the returns).
    """
    n = check_square(cov, "cov")
    if not (math.isfinite(alpha) and alpha >= 0):
        raise ValueError("alpha must be nonnegative and finite")
    s = _symmetrize(cov)
    if any(s[i][i] <= 0 for i in range(n)):
        raise ValueError("cov needs a positive diagonal")
    if n == 1:
        return [[s[0][0]]], [[1.0 / s[0][0]]]
    w = [row[:] for row in s]
    betas = [[0.0] * (n - 1) for _ in range(n)]
    stop = tol * max(s[i][i] for i in range(n))
    for _ in range(max_iter):
        change = 0.0
        for j in range(n):
            idx = [i for i in range(n) if i != j]
            w11 = [[w[a][b] for b in idx] for a in idx]
            s12 = [s[a][j] for a in idx]
            beta = betas[j]
            for _ in range(inner_iter):
                step = 0.0
                for k in range(n - 1):
                    r = s12[k] - sum(w11[k][m] * beta[m] for m in range(n - 1) if m != k)
                    new = math.copysign(max(abs(r) - alpha, 0.0), r) / w11[k][k]
                    step = max(step, abs(new - beta[k]))
                    beta[k] = new
                if step <= tol * 1e-3:
                    break
            w12 = matvec(w11, beta)
            for pos, a in enumerate(idx):
                change = max(change, abs(w[a][j] - w12[pos]))
                w[a][j] = w[j][a] = w12[pos]
        if change <= stop:
            break
    theta = [[0.0] * n for _ in range(n)]
    for j in range(n):
        idx = [i for i in range(n) if i != j]
        w12 = [w[a][j] for a in idx]
        tjj = 1.0 / (w[j][j] - sum(w12[p] * betas[j][p] for p in range(n - 1)))
        theta[j][j] = tjj
        for p, a in enumerate(idx):
            theta[a][j] = -betas[j][p] * tjj
    return w, _symmetrize(theta)


def regime_adjusted_covariance(
    returns: Sequence[Sequence[float]],
    halflife: float = 30.0,
    *,
    regime_halflife: float | None = None,
    warmup: int | None = None,
) -> tuple[Matrix, float]:
    """Exponentially weighted covariance scaled by a volatility-regime multiplier.

    The zero-mean EW covariance ``Σ_t = λ Σ_{t-1} + (1 - λ) r_t r_t'`` (``λ = 0.5^(1/halflife)``)
    is run over the data.  For every period after ``warmup`` (default ``max(N, 10)``, the
    initial ``Σ`` is the mean outer product of those rows) the one-step forecast gives the bias
    statistic ``B_t² = mean_i (r_ti / σ_ti)²``; the multiplier ``m²`` is the EW average of ``B_t²``
    with half-life ``regime_halflife`` (default ``halflife``).  ``m² > 1`` after a volatility
    spike (forecasts were too low), ``< 1`` in a calm spell.  Returns ``(m² Σ_T, m²)``.
    """
    rows = _rows(returns, 3)
    t, n = len(rows), len(rows[0])
    if not (math.isfinite(halflife) and halflife > 0):
        raise ValueError("halflife must be positive and finite")
    rh = halflife if regime_halflife is None else regime_halflife
    if not (math.isfinite(rh) and rh > 0):
        raise ValueError("regime_halflife must be positive and finite")
    w0 = max(n, 10) if warmup is None else warmup
    if isinstance(w0, bool) or not (1 <= w0 < t):
        raise ValueError("warmup must satisfy 1 <= warmup < T")
    lam = 0.5 ** (1.0 / halflife)
    lam_r = 0.5 ** (1.0 / rh)
    sig = [[math.fsum(rows[k][i] * rows[k][j] for k in range(w0)) / w0 for j in range(n)]
           for i in range(n)]  # fmt: skip
    num = den = 0.0
    for k in range(w0, t):
        r = rows[k]
        stat = 0.0
        used = 0
        for i in range(n):
            if sig[i][i] > 0:
                stat += r[i] * r[i] / sig[i][i]
                used += 1
        if used:
            num = lam_r * num + (1.0 - lam_r) * stat / used
            den = lam_r * den + (1.0 - lam_r)
        for i in range(n):
            for j in range(i, n):
                v = lam * sig[i][j] + (1.0 - lam) * r[i] * r[j]
                sig[i][j] = sig[j][i] = v
    m2 = num / den if den > 0 else 1.0
    return [[m2 * v for v in row] for row in sig], m2


def _ledoit_wolf(returns: Sequence[Sequence[float]], **options: Any) -> Matrix:
    return estimate_covariance(returns, "ledoit_wolf", **options)


def _ledoit_wolf_identity(returns: Sequence[Sequence[float]], **options: Any) -> Matrix:
    return estimate_covariance(returns, "ledoit_wolf_identity", **options)


def _ledoit_wolf_single_factor(returns: Sequence[Sequence[float]], **options: Any) -> Matrix:
    options.setdefault("ddof", 1)
    return ledoit_wolf_shrinkage(returns, "single_factor", **options)[0]


def _oas(returns: Sequence[Sequence[float]], **options: Any) -> Matrix:
    extra = sorted(set(options) - {"ddof"})
    if extra:
        raise ValueError(f"oas takes only the option ddof, got {extra}")
    return oas_covariance(returns, ddof=options.get("ddof", 1))[0]


def _semicovariance(returns: Sequence[Sequence[float]], **options: Any) -> Matrix:
    options.setdefault("ddof", 1)
    return semicovariance(returns, **options)


def _denoised(returns: Sequence[Sequence[float]], **options: Any) -> Matrix:
    kind = options.pop("denoise_method", "constant")
    return denoise_covariance(returns, method=str(kind), **options).cov


def _detoned(returns: Sequence[Sequence[float]], **options: Any) -> Matrix:
    return detone_covariance(sample_covariance(returns), **options)


def _graphical_lasso(returns: Sequence[Sequence[float]], **options: Any) -> Matrix:
    alpha = float(options.pop("alpha", 0.1))
    return graphical_lasso(sample_covariance(returns), alpha, **options)[0]


def _regime_adjusted(returns: Sequence[Sequence[float]], **options: Any) -> Matrix:
    return regime_adjusted_covariance(returns, **options)[0]


Estimator = Callable[..., Matrix]

_BUILTIN_ESTIMATORS: dict[str, Estimator] = {
    "sample": sample_covariance,
    "ewma": ewma_covariance,
    "ledoit_wolf": _ledoit_wolf,
    "ledoit_wolf_identity": _ledoit_wolf_identity,
    "ledoit_wolf_single_factor": _ledoit_wolf_single_factor,
    "oas": _oas,
    "semicovariance": _semicovariance,
    "denoised": _denoised,
    "detoned": _detoned,
    "gerber": gerber_covariance,
    "graphical_lasso": _graphical_lasso,
    "regime_adjusted": _regime_adjusted,
}

covariance_estimators: Registry[Estimator] = Registry(
    "covariance estimator",
    "vietquant.covariance_estimators",
    callable,
    "a callable estimator(returns, **options) -> covariance matrix: returns[t][i] is the "
    "return of asset i in period t (newest last), the result an N x N list of rows of floats",
    lambda: _BUILTIN_ESTIMATORS,
    usage='estimate_covariance_ext(returns, method=N, **options); config "covariance": N of '
    "optimized_portfolio and of a pipeline weigh step; apply_weights(multi, ..., covariance=N)",
)


def estimate_covariance_ext(
    returns: Sequence[Sequence[float]], method: str = "sample", **options: float | str
) -> Matrix:
    """Covariance by name over the :data:`covariance_estimators` slot (the built-ins are
    :data:`COVARIANCE_METHODS_EXT`); ``options`` go to the estimator
    (``lam`` for ``ewma``, ``benchmark`` for ``semicovariance``, ``threshold`` for ``gerber``,
    ``alpha`` for ``graphical_lasso``, ``halflife`` for ``regime_adjusted``, ``n_components``
    for ``detoned``, ``method`` is not forwarded to ``denoised`` — use ``denoise_method``).

    Names: ``ledoit_wolf`` shrinks towards the **constant-correlation** target,
    ``ledoit_wolf_identity`` towards a scaled identity (scikit-learn's ``LedoitWolf`` at
    ``ddof=0``) and ``ledoit_wolf_single_factor`` towards the single-index target.  Scale: the
    built-ins are on the unbiased ``1/(T - 1)`` scale of ``sample`` (``sample``, ``gerber``,
    ``denoised``, ``detoned``, ``graphical_lasso`` natively; ``ledoit_wolf*``, ``oas`` and
    ``semicovariance`` default their ``ddof`` option to 1, ``ddof=0`` gives the ``1/T`` scale of
    the papers).  ``ewma`` and ``regime_adjusted`` are normalised weighted averages."""
    try:
        estimator = covariance_estimators.get(method)
    except PluginError:
        if method in covariance_estimators.known():
            raise
        raise ValueError(
            f"unknown covariance method {method!r}; choose from "
            f"{tuple(covariance_estimators.names())}"
        ) from None
    return estimator(returns, **options)


def _no_options(method: str, options: dict[str, Any]) -> None:
    if options:
        raise ValueError(f"{method} takes no options, got {sorted(options)}")


# ----------------------------------------------------------------------------------------
# Expected returns
# ----------------------------------------------------------------------------------------


def ew_mean(
    returns: Sequence[Sequence[float]],
    *,
    span: float | None = None,
    halflife: float | None = None,
) -> list[float]:
    """Exponentially weighted mean return per asset, newest row last.

    Weights ``∝ (1 - a)^(T-1-t)``, normalised, with ``a = 2 / (span + 1)`` or
    ``a = 1 - 0.5^(1/halflife)`` (pandas ``ewm(adjust=True)``).  Give one of ``span`` (> 1) or
    ``halflife`` (> 0); with neither the plain mean is returned.
    """
    rows = _rows(returns, 1)
    if span is not None and halflife is not None:
        raise ValueError("give span or halflife, not both")
    t = len(rows)
    if span is not None:
        if not (math.isfinite(span) and span > 1):
            raise ValueError("span must be greater than 1")
        decay = 1.0 - 2.0 / (span + 1.0)
    elif halflife is not None:
        if not (math.isfinite(halflife) and halflife > 0):
            raise ValueError("halflife must be positive and finite")
        decay = 0.5 ** (1.0 / halflife)
    else:
        decay = 1.0
    weights = [decay ** (t - 1 - k) for k in range(t)]
    total = math.fsum(weights)
    return [math.fsum(w * v for w, v in zip(weights, c, strict=True)) / total for c in _cols(rows)]


def capm_returns(
    returns: Sequence[Sequence[float]], market: Sequence[float], risk_free: float = 0.0
) -> list[float]:
    """CAPM expected return per period: ``rf + β_i (mean(market) - rf)`` with
    ``β_i = cov(r_i, market) / var(market)`` (``rf`` is a per-period rate)."""
    rows = _rows(returns)
    if len(market) != len(rows):
        raise ValueError("market must have one value per return row")
    m = [float(v) for v in market]
    mean_m = math.fsum(m) / len(m)
    var_m = math.fsum((v - mean_m) ** 2 for v in m)
    if var_m <= 0:
        raise ValueError("market series has zero variance")
    out = []
    for c in _cols(rows):
        mean_c = math.fsum(c) / len(c)
        beta = math.fsum((a - mean_c) * (b - mean_m) for a, b in zip(c, m, strict=True)) / var_m
        out.append(risk_free + beta * (mean_m - risk_free))
    return out


def james_stein_mean(
    returns: Sequence[Sequence[float]], target: str | float = "min_variance"
) -> list[float]:
    """Bayes-Stein / James-Stein shrinkage of the sample means (Jorion 1986).

    ``μ_BS = (1 - w) μ̂ + w μ₀ 1`` with ``w = (N + 2) / ((N + 2) + T (μ̂ - μ₀)' Σ⁻¹ (μ̂ - μ₀))``,
    ``Σ`` the unbiased sample covariance (scaled by ``(T-1)/(T-N-2)`` when ``T > N + 2``).
    ``target="min_variance"`` uses the minimum-variance portfolio's mean ``μ₀ = 1'Σ⁻¹μ̂ / 1'Σ⁻¹1``;
    ``"grand_mean"`` the cross-sectional average of ``μ̂``; a number fixes ``μ₀``.
    """
    rows = _rows(returns, 3)
    t, n = len(rows), len(rows[0])
    mu = [math.fsum(c) / t for c in _cols(rows)]
    if n == 1:
        return mu
    cov = sample_covariance(rows)
    if t > n + 2:
        scale = (t - 1.0) / (t - n - 2.0)
        cov = [[scale * v for v in r] for r in cov]
    try:
        inv = inv_spd(cov)
    except LinAlgError:
        raise ValueError("sample covariance is singular; need more rows than assets") from None
    if isinstance(target, str):
        if target == "min_variance":
            ones = matvec(inv, [1.0] * n)
            mu0 = sum(a * b for a, b in zip(ones, mu, strict=True)) / sum(ones)
        elif target == "grand_mean":
            mu0 = sum(mu) / n
        else:
            raise ValueError("target must be 'min_variance', 'grand_mean' or a number")
    else:
        mu0 = float(target)
    d = [v - mu0 for v in mu]
    quad = sum(a * b for a, b in zip(d, matvec(inv, d), strict=True))
    w = (n + 2.0) / ((n + 2.0) + t * quad)
    return [(1.0 - w) * v + w * mu0 for v in mu]
