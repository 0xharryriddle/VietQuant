"""Covariance estimators from return matrices (stdlib only).

Inputs are ``(names, rows)`` pairs (see :func:`as_returns`): ``rows[t][i]`` is the return of
asset ``i`` in period ``t``.  All estimators are per-period covariances; scale by the number
of periods per year yourself.

Divisor convention.  The estimators registered in ``covariance_estimators`` share one scale:
sums of cross-products are divided by ``T - 1`` (``ddof=1``, what :func:`sample_covariance`
does).  The shrinkage and semicovariance functions follow their papers and default to ``ddof=0``
(``1/T``, the scikit-learn and PyPortfolioOpt scale) when called directly; ``ddof=1`` multiplies
the whole result by ``T / (T - 1)`` and leaves the shrinkage intensity unchanged, and the
registry passes ``ddof=1`` unless the caller says otherwise.  :func:`ewma_covariance` is a
normalised weighted average and has no divisor.

* :func:`sample_covariance` – unbiased (``ddof=1``) sample covariance.
* :func:`ewma_covariance` – RiskMetrics exponentially weighted moving covariance,
  ``S = sum_t w_t r_t r_t'`` with ``w_t ∝ λ^(T-1-t)`` normalised to one (zero-mean convention
  unless ``demean=True``).
* :func:`ledoit_wolf` – linear shrinkage ``(1-δ) S + δ F`` towards an identity-scaled or a
  constant-correlation target with the *analytic* intensity of Ledoit & Wolf (2004, 2003);
  ``S`` is the ``1/n`` sample covariance used in those papers.  Limits: assumes i.i.d.
  observations; the constant-correlation intensity is the plug-in estimate and may be clipped
  to ``[0, 1]``.

Registry names and their shrinkage targets: ``ledoit_wolf`` is the **constant-correlation**
target (Ledoit & Wolf 2003); ``ledoit_wolf_identity`` is the scaled-identity target of
``sklearn.covariance.LedoitWolf`` (equal to it at ``ddof=0``); ``ledoit_wolf_single_factor`` is
the single-index target.  The name ``ledoit_wolf`` is kept because stored configurations use it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from operator import mul
from typing import Any

from vietquant.numerics.linalg import Matrix, check_covariance, check_square
from vietquant.stats._validate import is_flat
from vietquant.tables import Table

__all__ = [
    "as_returns",
    "corr_to_cov",
    "correlation",
    "cov_to_corr",
    "estimate_covariance",
    "ewma_covariance",
    "ledoit_wolf",
    "mean_returns",
    "returns_from_prices",
    "sample_covariance",
]

COVARIANCE_METHODS = ("sample", "ewma", "ledoit_wolf", "ledoit_wolf_identity")


def as_returns(
    data: Table | Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    columns: Sequence[str] | None = None,
) -> tuple[tuple[str, ...], list[list[float]]]:
    """Normalise a return table / column mapping / row matrix to ``(names, rows)``.

    A :class:`~vietquant.tables.Table` uses ``columns`` or, by default, every column whose
    values are all real numbers (so ``ts`` and ``symbol`` columns are skipped).  Missing or
    non-finite values raise ``ValueError`` naming the column.
    """
    if isinstance(data, Table):
        mapping: Mapping[str, Sequence[Any]] = {c: data[c] for c in data.columns}
        if columns is None:
            columns = [c for c in data.columns if _numeric(mapping[c])]
    elif isinstance(data, Mapping):
        mapping = data
        if columns is None:
            columns = list(mapping)
    else:
        rows = [list(map(float, r)) for r in data]
        if not rows or not rows[0]:
            raise ValueError("returns must be a nonempty matrix")
        width = len(rows[0])
        for t, r in enumerate(rows):
            if len(r) != width:
                raise ValueError(f"returns row {t} has {len(r)} values, expected {width}")
            if not all(math.isfinite(v) for v in r):
                raise ValueError(f"returns row {t} contains a non-finite value")
        if columns is not None and len(columns) != width:
            raise ValueError("columns must match the matrix width")
        names = tuple(columns) if columns is not None else tuple(f"x{i}" for i in range(width))
        return names, rows
    columns = list(columns)
    if not columns:
        raise ValueError("no numeric return columns found")
    missing = [c for c in columns if c not in mapping]
    if missing:
        raise ValueError(f"unknown return columns: {', '.join(map(str, missing))}")
    length = {len(mapping[c]) for c in columns}
    if len(length) != 1:
        raise ValueError("return columns must have equal length")
    values: list[list[float]] = []
    for c in columns:
        col: list[float] = []
        for v in mapping[c]:
            if v is None or isinstance(v, bool) or not isinstance(v, int | float):
                raise ValueError(f"column {c!r} has a missing or non-numeric value")
            if not math.isfinite(v):
                raise ValueError(f"column {c!r} has a non-finite value")
            col.append(float(v))
        values.append(col)
    rows = [[col[t] for col in values] for t in range(length.pop())]
    return tuple(columns), rows


def _numeric(values: Sequence[object]) -> bool:
    return len(values) > 0 and all(
        isinstance(v, int | float) and not isinstance(v, bool) for v in values
    )


def returns_from_prices(
    prices: Sequence[Sequence[float]], *, log: bool = False
) -> list[list[float]]:
    """Simple (or log) period returns from a price matrix; output has one row fewer."""
    rows = [list(map(float, r)) for r in prices]
    if len(rows) < 2:
        raise ValueError("need at least two price rows")
    out = []
    for t in range(1, len(rows)):
        row = []
        for i, (a, b) in enumerate(zip(rows[t - 1], rows[t], strict=True)):
            if not (a > 0 and b > 0 and math.isfinite(a) and math.isfinite(b)):
                raise ValueError(f"prices must be positive and finite (row {t}, column {i})")
            row.append(math.log(b / a) if log else b / a - 1.0)
        out.append(row)
    return out


def _rows(returns: Sequence[Sequence[float]], minimum: int = 2) -> list[list[float]]:
    rows = [list(map(float, r)) for r in returns]
    if len(rows) < minimum:
        raise ValueError(f"need at least {minimum} return observations, got {len(rows)}")
    width = len(rows[0])
    if width == 0 or any(len(r) != width for r in rows):
        raise ValueError("returns must be a rectangular nonempty matrix")
    if not all(math.isfinite(v) for r in rows for v in r):
        raise ValueError("returns contain a non-finite value")
    return rows


def _columns(rows: list[list[float]]) -> list[list[float]]:
    return [list(c) for c in zip(*rows, strict=True)]


def mean_returns(returns: Sequence[Sequence[float]]) -> list[float]:
    """Per-asset arithmetic mean."""
    rows = _rows(returns, 1)
    return [math.fsum(c) / len(rows) for c in _columns(rows)]


def _centered(cols: list[list[float]]) -> list[list[float]]:
    return [[v - m for v in c] for c in cols for m in [math.fsum(c) / len(c)]]


def _gram(cols: list[list[float]], scale: float) -> Matrix:
    p = len(cols)
    out = [[0.0] * p for _ in range(p)]
    for i in range(p):
        ci = cols[i]
        for j in range(i, p):
            out[i][j] = out[j][i] = sum(map(mul, ci, cols[j])) * scale
    return out


def sample_covariance(returns: Sequence[Sequence[float]], *, ddof: int = 1) -> Matrix:
    """Sample covariance with divisor ``T - ddof`` (default unbiased)."""
    rows = _rows(returns)
    check_ddof(ddof)
    return _gram(_centered(_columns(rows)), 1.0 / (len(rows) - ddof))


def ewma_covariance(
    returns: Sequence[Sequence[float]], lam: float = 0.94, *, demean: bool = False
) -> Matrix:
    """RiskMetrics EWMA covariance, newest row last.

    ``lam`` is the decay factor (0.94 daily, 0.97 monthly in RiskMetrics).  Weights are
    normalised, so the estimate is a proper weighted average even for short samples.
    """
    if not (isinstance(lam, int | float) and 0.0 < lam < 1.0):
        raise ValueError("lam must satisfy 0 < lam < 1")
    rows = _rows(returns)
    t = len(rows)
    raw = [lam ** (t - 1 - k) for k in range(t)]
    total = math.fsum(raw)
    w = [x / total for x in raw]
    cols = _columns(rows)
    if demean:
        cols = [
            [v - m for v in c]
            for c in cols
            for m in [math.fsum(a * b for a, b in zip(w, c, strict=True))]
        ]
    weighted = [[a * b for a, b in zip(w, c, strict=True)] for c in cols]
    p = len(cols)
    out = [[0.0] * p for _ in range(p)]
    for i in range(p):
        for j in range(i, p):
            out[i][j] = out[j][i] = sum(map(mul, weighted[i], cols[j]))
    return out


def check_ddof(ddof: int) -> int:
    """Validate the divisor offset (0: ``1/T``, 1: ``1/(T-1)``)."""
    if isinstance(ddof, bool) or ddof not in (0, 1):
        raise ValueError("ddof must be 0 or 1")
    return ddof


def ddof_scale(n: int, ddof: int) -> float:
    """Factor turning a ``1/n`` covariance into a ``1/(n - ddof)`` one."""
    check_ddof(ddof)
    if ddof and n < 2:
        raise ValueError("ddof=1 needs at least 2 observations")
    return n / (n - ddof)


def ledoit_wolf(
    returns: Sequence[Sequence[float]], target: str = "constant_correlation", *, ddof: int = 0
) -> tuple[Matrix, float]:
    """Ledoit–Wolf shrinkage covariance and its intensity ``δ``.

    ``target="identity"``: ``F = (tr S / p) I`` (Ledoit & Wolf 2004; the target of
    ``sklearn.covariance.LedoitWolf``).
    ``target="constant_correlation"``: ``F`` keeps the sample variances and replaces every
    correlation by the average sample correlation (Ledoit & Wolf 2003).
    Returns ``((1-δ) S + δ F, δ)`` with ``S`` the ``1/T`` sample covariance; ``ddof=1`` scales
    the matrix by ``T / (T - 1)`` (the scale of :func:`sample_covariance`; ``δ`` is unchanged).
    """
    if target not in ("identity", "constant_correlation"):
        raise ValueError("target must be 'identity' or 'constant_correlation'")
    rows = _rows(returns)
    n = len(rows)
    scale = ddof_scale(n, ddof)
    raw = _columns(rows)
    if target == "constant_correlation" and len(raw) > 1 and any(is_flat(c) for c in raw):
        # a cash asset whose returns are constant up to rounding: its correlations are noise
        raise ValueError("constant_correlation target needs every asset to have positive variance")
    cols = _centered(raw)
    p = len(cols)
    s = _gram(cols, 1.0 / n)
    out, delta = (
        _lw_identity(rows, s, n, p) if target == "identity"
        else _lw_constant_correlation(cols, s, n, p)
    )  # fmt: skip
    if scale != 1.0:
        out = [[v * scale for v in row] for row in out]
    return out, delta


def _lw_identity(rows: list[list[float]], s: Matrix, n: int, p: int) -> tuple[Matrix, float]:
    mu = sum(s[i][i] for i in range(p)) / p
    delta = (sum(v * v for r in s for v in r) - p * mu * mu) / p
    if delta <= 0.0:
        return [r[:] for r in s], 0.0
    means = [math.fsum(c) / n for c in _columns(rows)]
    sq_norms = [sum((v - m) ** 2 for v, m in zip(r, means, strict=True)) for r in rows]
    frob_s = sum(v * v for r in s for v in r)
    beta = (math.fsum(q * q for q in sq_norms) / n - frob_s) / (n * p)
    shrink = max(0.0, min(beta, delta)) / delta
    out = [
        [(1.0 - shrink) * s[i][j] + (shrink * mu if i == j else 0.0) for j in range(p)]
        for i in range(p)
    ]
    return out, shrink


def _lw_constant_correlation(
    cols: list[list[float]], s: Matrix, n: int, p: int
) -> tuple[Matrix, float]:
    if p < 2:
        return [r[:] for r in s], 0.0
    var = [s[i][i] for i in range(p)]
    if min(var) <= 0.0:
        raise ValueError("constant_correlation target needs every asset to have positive variance")
    sd = [math.sqrt(v) for v in var]
    rbar = sum(s[i][j] / (sd[i] * sd[j]) for i in range(p) for j in range(p) if i != j) / (
        p * (p - 1)
    )
    target = [[var[i] if i == j else rbar * sd[i] * sd[j] for j in range(p)] for i in range(p)]
    sq = [[v * v for v in c] for c in cols]
    cube = [[v * v * v for v in c] for c in cols]
    phi = 0.0  # sum_ij pi_ij,  pi_ij = Var(sqrt(n) s_ij)
    pi_diag = 0.0
    cross = 0.0  # sum_{i != j} sqrt(s_jj / s_ii) * theta_{ii,ij}
    for i in range(p):
        for j in range(p):
            pi = sum(map(mul, sq[i], sq[j])) / n - s[i][j] ** 2
            phi += pi
            if i == j:
                pi_diag += pi
            else:
                theta = sum(map(mul, cube[i], cols[j])) / n - var[i] * s[i][j]
                cross += sd[j] / sd[i] * theta
    rho = pi_diag + rbar * cross
    gamma = sum((s[i][j] - target[i][j]) ** 2 for i in range(p) for j in range(p))
    if gamma <= 0.0:
        return target, 1.0
    shrink = max(0.0, min(1.0, (phi - rho) / gamma / n))
    out = [[(1.0 - shrink) * s[i][j] + shrink * target[i][j] for j in range(p)] for i in range(p)]
    return out, shrink


def estimate_covariance(
    returns: Sequence[Sequence[float]], method: str = "sample", **options: float | str
) -> Matrix:
    """Dispatch by name: ``sample`` (``ddof``, default 1), ``ewma`` (``lam``, ``demean``),
    ``ledoit_wolf`` (**constant-correlation** target; ``ddof``, default 1) and
    ``ledoit_wolf_identity`` (scaled-identity target, the one scikit-learn's ``LedoitWolf``
    uses at ``ddof=0``; ``ddof``, default 1).  A name switched off in the
    ``covariance_estimators`` slot is refused."""
    if method in COVARIANCE_METHODS:
        from vietquant.portfolio.estimators import covariance_estimators

        covariance_estimators.require_enabled(method)
    if method == "sample":
        return sample_covariance(returns, **options)  # type: ignore[arg-type]
    if method == "ewma":
        return ewma_covariance(returns, **options)  # type: ignore[arg-type]
    if method in ("ledoit_wolf", "ledoit_wolf_identity"):
        extra = sorted(set(options) - {"ddof"})
        if extra:
            raise ValueError(f"{method} takes only the option ddof, got {extra}")
        target = "constant_correlation" if method == "ledoit_wolf" else "identity"
        return ledoit_wolf(returns, target, ddof=options.get("ddof", 1))[0]  # type: ignore[arg-type]
    raise ValueError(f"unknown covariance method {method!r}; choose from {COVARIANCE_METHODS}")


def cov_to_corr(cov: Sequence[Sequence[float]]) -> tuple[Matrix, list[float]]:
    """``(correlation, volatilities)``; a zero-variance asset gets zero off-diagonals."""
    n = check_covariance(cov)
    vols = [math.sqrt(cov[i][i]) for i in range(n)]
    corr = [
        [
            1.0
            if i == j
            else (cov[i][j] / (vols[i] * vols[j]) if vols[i] > 0 and vols[j] > 0 else 0.0)
            for j in range(n)
        ]
        for i in range(n)
    ]
    return corr, vols


def corr_to_cov(corr: Sequence[Sequence[float]], vols: Sequence[float]) -> Matrix:
    """``diag(vols) · corr · diag(vols)``."""
    n = check_square(corr, "corr")
    if len(vols) != n:
        raise ValueError("vols must have one entry per asset")
    if any(not (math.isfinite(v) and v >= 0) for v in vols):
        raise ValueError("vols must be finite and nonnegative")
    return [[corr[i][j] * vols[i] * vols[j] for j in range(n)] for i in range(n)]


def correlation(returns: Sequence[Sequence[float]]) -> Matrix:
    """Sample correlation matrix of a return matrix."""
    return cov_to_corr(sample_covariance(returns))[0]
