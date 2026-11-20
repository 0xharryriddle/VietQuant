"""Out-of-sample factor residuals and Ornstein–Uhlenbeck signals for statistical arbitrage.

Residual construction follows Avellaneda and Lee ("Statistical arbitrage in the US equities
market", *Quantitative Finance* 10(7), 2010) as used by Guijarro-Ordonez, Pelger and Zanotti
("Deep Learning Statistical Arbitrage", *Management Science* 72(9), 2026):

* at bar ``t`` the correlation matrix of the last ``window`` returns gives ``K`` eigenvectors
  ``v_k``; the *eigenportfolio* ``k`` holds ``v_{ik} / σ_i`` of asset ``i`` (``σ_i`` its
  window volatility), so its returns ``F_k`` are uncorrelated in the window;
* loadings ``β_{ik} = Cov(r_i, F_k) / Var(F_k)`` over the same window;
* the composition matrix ``Φ_t = I − β Ω`` (``Ω`` the ``K × N`` eigenportfolio weights) maps
  asset returns to residual returns, and the residual of bar ``t + 1`` is ``Φ_t r_{t+1}``,
  i.e. it uses loadings estimated *before* that return (out of sample).

A residual allocation ``w^ε`` held over ``(t, t + 1]`` is the asset portfolio ``Φ_t' w^ε``.

:func:`ou_signals` fits an AR(1) to the cumulative residual of the last ``lookback`` bars, as in
Avellaneda and Lee's s-score: with ``X_{l+1} = a + b X_l + e``, the equilibrium is ``m = a / (1
− b)``, the stationary std ``σ_eq = sd(e) / sqrt(1 − b²)``, ``s = (X_L − m) / σ_eq`` and the
half-life ``−ln 2 / ln b`` (bars).  ``b`` outside ``(0, 1)`` means no usable mean reversion:
``s = 0`` and the half-life is ``inf``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from vietquant.portfolio._linalg import jacobi_eigh

Matrix = list[list[float]]


def _composition(window: Sequence[Sequence[float]], n_factors: int) -> Matrix:
    """``Φ = I − β Ω`` from the returns of one window (rows = bars)."""
    t, n = len(window), len(window[0])
    means = [math.fsum(r[i] for r in window) / t for i in range(n)]
    dev = [[r[i] - means[i] for i in range(n)] for r in window]
    sds = [math.sqrt(math.fsum(d[i] * d[i] for d in dev) / (t - 1)) for i in range(n)]
    if n_factors == 0:
        return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    if min(sds) <= 0.0:
        raise ValueError("an asset has zero variance in the estimation window")
    corr = [
        [math.fsum(d[i] * d[j] for d in dev) / ((t - 1) * sds[i] * sds[j]) for j in range(n)]
        for i in range(n)
    ]
    _, vectors = jacobi_eigh(corr)
    top = list(range(n - 1, n - 1 - n_factors, -1))  # eigenvalues ascend
    omega = [[vectors[i][k] / sds[i] for i in range(n)] for k in top]
    factors = [
        [math.fsum(w * r for w, r in zip(row, bar, strict=True)) for row in omega] for bar in window
    ]
    f_means = [math.fsum(f[k] for f in factors) / t for k in range(n_factors)]
    f_dev = [[f[k] - f_means[k] for k in range(n_factors)] for f in factors]
    f_var = [math.fsum(f[k] ** 2 for f in f_dev) for k in range(n_factors)]
    beta = [
        [
            math.fsum(d[i] * f[k] for d, f in zip(dev, f_dev, strict=True)) / f_var[k]
            if f_var[k] > 0
            else 0.0
            for k in range(n_factors)
        ]
        for i in range(n)
    ]
    return [
        [
            (1.0 if i == j else 0.0) - math.fsum(beta[i][k] * omega[k][j] for k in range(n_factors))
            for j in range(n)
        ]
        for i in range(n)
    ]


def pca_residuals(
    returns: Sequence[Sequence[float]],
    *,
    n_factors: int = 2,
    window: int = 120,
    refit_every: int = 1,
) -> tuple[list[list[float] | None], list[Matrix | None]]:
    """Out-of-sample residual returns and composition matrices for a ``T × N`` return matrix.

    ``compositions[t]`` is ``Φ_t`` estimated from bars ``t − window + 1 .. t`` (re-estimated every
    ``refit_every`` bars, held in between); ``residuals[t + 1] = Φ_t r_{t+1}``.  Both are
    ``None`` until a full window is available.
    """
    rows = [[float(v) for v in r] for r in returns]
    if not rows or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("returns must be a non-empty rectangular matrix")
    if not all(math.isfinite(v) for r in rows for v in r):
        raise ValueError("returns must be finite")
    n = len(rows[0])
    if isinstance(n_factors, bool) or not isinstance(n_factors, int) or not 0 <= n_factors < n:
        raise ValueError(f"n_factors must be an integer in [0, {n - 1}]")
    if isinstance(window, bool) or not isinstance(window, int) or window < max(3, n_factors + 2):
        raise ValueError("window must be an integer of at least max(3, n_factors + 2) bars")
    if isinstance(refit_every, bool) or not isinstance(refit_every, int) or refit_every < 1:
        raise ValueError("refit_every must be a positive integer")
    comps: list[Matrix | None] = [None] * len(rows)
    resid: list[list[float] | None] = [None] * len(rows)
    current: Matrix | None = None
    for t in range(window - 1, len(rows)):
        if current is None or (t - window + 1) % refit_every == 0:
            current = _composition(rows[t - window + 1 : t + 1], n_factors)
        comps[t] = current
        if t + 1 < len(rows):
            r = rows[t + 1]
            resid[t + 1] = [
                math.fsum(p * x for p, x in zip(row, r, strict=True)) for row in current
            ]
    return resid, comps


def ou_signals(cumulative: Sequence[float], *, half_life_cap: float = 1e6) -> tuple[float, float]:
    """``(s_score, half_life)`` of one cumulative-residual window (see the module docstring)."""
    xs = [float(v) for v in cumulative]
    if len(xs) < 4:
        return 0.0, math.inf
    prev, nxt = xs[:-1], xs[1:]
    n = len(prev)
    mx, my = math.fsum(prev) / n, math.fsum(nxt) / n
    sxx = math.fsum((x - mx) ** 2 for x in prev)
    if sxx <= 1e-30:
        return 0.0, math.inf
    b = math.fsum((x - mx) * (y - my) for x, y in zip(prev, nxt, strict=True)) / sxx
    if not 0.0 < b < 1.0:
        return 0.0, math.inf
    a = my - b * mx
    resid = [y - a - b * x for x, y in zip(prev, nxt, strict=True)]
    var_e = math.fsum(e * e for e in resid) / max(n - 2, 1)
    sigma_eq = math.sqrt(var_e / (1.0 - b * b))
    if sigma_eq <= 0.0:
        return 0.0, math.inf
    m = a / (1.0 - b)
    return (xs[-1] - m) / sigma_eq, min(-math.log(2.0) / math.log(b), half_life_cap)


def residual_signals(
    residuals: Sequence[Sequence[float] | None], *, lookback: int = 30
) -> list[tuple[list[float], list[float]] | None]:
    """Per bar the s-scores and half-lives of every asset over the last ``lookback`` residuals.

    ``None`` until ``lookback`` residuals exist.  The cumulative residual starts at ``0`` at the
    beginning of each window, so a bar's signal uses residuals up to that bar only.
    """
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 5:
        raise ValueError("lookback must be an integer >= 5")
    out: list[tuple[list[float], list[float]] | None] = []
    for t in range(len(residuals)):
        window = residuals[max(0, t - lookback + 1) : t + 1]
        if len(window) < lookback or any(r is None for r in window):
            out.append(None)
            continue
        n = len(window[0])  # type: ignore[arg-type]
        scores, lives = [], []
        for i in range(n):
            total, path = 0.0, []
            for r in window:
                total += r[i]  # type: ignore[index]
                path.append(total)
            s, h = ou_signals(path)
            scores.append(s)
            lives.append(h)
        out.append((scores, lives))
    return out


__all__ = ["ou_signals", "pca_residuals", "residual_signals"]
