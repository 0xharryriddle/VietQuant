"""Does a new factor add pricing information beyond a zoo of existing ones? (stdlib only)

Feng, Giglio and Xiu, "Taming the Factor Zoo: A Test of New Factors", *Journal of Finance*
75(3), 2020.  With ``N`` test assets, a candidate factor ``g`` and ``p`` control factors
``h`` (possibly ``p`` close to or above ``N``), the cross-sectional model is

    E[R_i] = γ₀ + Cov(R_i, g) λ_g + Cov(R_i, h)' λ_h

and the question is whether the risk price (SDF loading) ``λ_g`` is non-zero once the right
controls are in.  Picking controls by a single LASSO of average returns on ``Cov(R, h)``
omits controls that are correlated with ``g`` but weakly priced, which biases ``λ̂_g``.
Double selection (Belloni, Chernozhukov and Hansen 2014) takes the union of

1. the controls a LASSO of average returns ``r̄`` on ``Cov(R, h)`` selects, and
2. the controls a LASSO of ``Cov(R, g)`` on ``Cov(R, h)`` selects,

then runs OLS of ``r̄`` on ``[1, Cov(R, g), Cov(R, h_selected)]``.  Every candidate factor is
tested on its own against the same controls.  ``naive_risk_price`` is the OLS estimate
without any control, for contrast.

Penalties: by default each LASSO picks its penalty by K-fold cross-validation over test assets
(:func:`~vietquant.stats.lasso.lasso_cv`).  Inference (``inference=``):

* ``"asymptotic"`` (default) — the paper's Theorem 2.  With ``ẑ_t = g_t − η̃ h_t`` (the part
  of the demeaned candidate not spanned by the controls a *time-series* LASSO of ``g`` on
  ``h`` selects, its penalty cross-validated over contiguous blocks of periods, ``η̃``
  refitted by OLS) and the SDF residual ``u_t = 1 − λ̂'v_t`` over the
  demeaned factors ``v_t = (g_t, h_t)``,

      Π̂ = Σ̂_z⁻² [ (1/T) Σ_t u_t² ẑ_t² + (2/T) Σ_{k=1..q} (1 − k/(q+1)) Σ_t u_t u_{t−k} ẑ_t ẑ_{t−k} ]

  and ``se(λ̂_g) = √(Π̂ / T)``; intervals and p-values are normal.  ``q`` (``lags``) defaults
  to ``⌊4 (T/100)^{2/9}⌋``.
* ``"bootstrap"`` — a **moving-block bootstrap over time periods** that re-estimates the
  moments and reruns both selections with the penalties fixed; percentile intervals.

Results are for the moments and periods given; a factor that "adds information" here has not
been shown to be tradable.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from vietquant.numerics.linalg import LinAlgError, solve
from vietquant.portfolio.covariance import as_returns
from vietquant.stats._validate import int_at_least, is_flat
from vietquant.stats.distributions import normal_ppf, normal_sf
from vietquant.stats.lasso import lasso, lasso_cv
from vietquant.tables import Table

Matrix = list[list[float]]


@dataclass(frozen=True, slots=True)
class FactorZooResult:
    """One row per candidate factor in ``table``.

    Columns: ``factor, risk_price, naive_risk_price, se, t_stat, pvalue, ci_low, ci_high,
    n_selected, selected, penalty_returns, penalty_factor, n_selected_series,
    penalty_series``.  ``selected`` lists the controls in the union (``;``-separated);
    ``n_selected_series`` / ``penalty_series`` describe the time-series LASSO behind the
    asymptotic variance (``None`` under the bootstrap).  ``n_boot_ok`` counts bootstrap draws
    whose OLS was solvable (empty under ``"asymptotic"``).
    """

    table: Table
    n_periods: int
    n_assets: int
    n_controls: int
    n_boot: int
    n_boot_ok: dict[str, int]
    inference: str = "bootstrap"
    lags: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_periods": self.n_periods,
            "n_assets": self.n_assets,
            "n_controls": self.n_controls,
            "n_boot": self.n_boot,
            "inference": self.inference,
            "lags": self.lags,
            "factors": list(self.table.rows()),
        }


def _moments(assets: Matrix, factors: Matrix, rows: Sequence[int]) -> tuple[list[float], Matrix]:
    """Average asset returns and the ``N × K`` covariance of assets with factors over ``rows``."""
    t = len(rows)
    n, k = len(assets[0]), len(factors[0])
    a_mean = [math.fsum(assets[s][i] for s in rows) / t for i in range(n)]
    f_mean = [math.fsum(factors[s][j] for s in rows) / t for j in range(k)]
    f_dev = [[factors[s][j] - f_mean[j] for j in range(k)] for s in rows]
    a_dev = [[assets[s][i] - a_mean[i] for i in range(n)] for s in rows]
    cov = [
        [sum(a_dev[u][i] * f_dev[u][j] for u in range(t)) / (t - 1) for j in range(k)]
        for i in range(n)
    ]
    return a_mean, cov


def _ols(y: Sequence[float], columns: Sequence[Sequence[float]]) -> list[float]:
    """OLS of ``y`` on ``[1, columns...]``; returns ``[intercept, coefs...]``."""
    design = [[1.0, *(c[i] for c in columns)] for i in range(len(y))]
    p = len(design[0])
    if len(y) <= p:
        raise LinAlgError("not enough test assets for the selected regressors")
    xtx = [[sum(r[a] * r[b] for r in design) for b in range(p)] for a in range(p)]
    xty = [sum(r[a] * v for r, v in zip(design, y, strict=True)) for a in range(p)]
    return solve(xtx, xty)


def _column(matrix: Matrix, j: int) -> list[float]:
    return [row[j] for row in matrix]


def _select(
    r_bar: Sequence[float], cov_g: Sequence[float], cov_h: Matrix, pen_r: float, pen_g: float
) -> list[int]:
    first = lasso(cov_h, r_bar, pen_r).selected
    second = lasso(cov_h, cov_g, pen_g).selected
    return sorted(set(first) | set(second))


def default_lags(t: int) -> int:
    """Newey–West rule of thumb ``⌊4 (T/100)^{2/9}⌋`` (at least 0)."""
    return max(0, int(math.floor(4.0 * (t / 100.0) ** (2.0 / 9.0))))


def _asymptotic_se(
    g: Sequence[float],
    h_dev: Matrix,
    lam_g: float,
    lam_h: dict[int, float],
    pen_series: float,
    lags: int,
) -> tuple[float | None, list[int]]:
    """FGX Theorem 2 standard error of ``λ̂_g`` for one candidate (``g`` already demeaned)."""
    t = len(g)
    series_sel = list(lasso(h_dev, g, pen_series).selected) if h_dev and h_dev[0] else []
    z = list(g)
    if series_sel:
        xtx = [[math.fsum(r[a] * r[b] for r in h_dev) for b in series_sel] for a in series_sel]
        xty = [math.fsum(r[a] * v for r, v in zip(h_dev, g, strict=True)) for a in series_sel]
        try:
            eta = solve(xtx, xty)
        except LinAlgError:
            return None, series_sel
        z = [
            v - sum(e * r[a] for e, a in zip(eta, series_sel, strict=True))
            for v, r in zip(g, h_dev, strict=True)
        ]
    sigma_z = math.fsum(v * v for v in z) / t
    if sigma_z <= 0:
        return None, series_sel
    u = [
        1.0 - lam_g * g[s] - math.fsum(c * h_dev[s][k] for k, c in lam_h.items()) for s in range(t)
    ]
    e = [u[s] * z[s] for s in range(t)]
    pi = math.fsum(v * v for v in e) / t
    for k in range(1, min(lags, t - 1) + 1):
        weight = 1.0 - k / (lags + 1.0)
        pi += 2.0 * weight * math.fsum(e[s] * e[s - k] for s in range(k, t)) / t
    pi /= sigma_z * sigma_z
    if pi <= 0:
        return None, series_sel
    return math.sqrt(pi / t), series_sel


def double_selection(
    test_assets: object,
    candidates: object,
    controls: object,
    *,
    penalty_returns: float | None = None,
    penalty_factor: float | None = None,
    folds: int = 5,
    inference: str = "asymptotic",
    lags: int | None = None,
    penalty_series: float | None = None,
    n_boot: int = 200,
    block: int = 12,
    level: float = 0.95,
    seed: int = 0,
) -> FactorZooResult:
    """Test each candidate factor against ``controls`` by double-selection LASSO.

    ``test_assets``, ``candidates`` and ``controls`` are anything
    :func:`~vietquant.portfolio.as_returns` accepts (Table, column mapping or ``T × K`` row
    matrix) with the same ``T`` periods in the same order; factors are return spreads per
    period.  ``penalty_returns`` / ``penalty_factor`` fix the step-1 / step-2 LASSO penalties
    (on standardised covariances); ``None`` cross-validates them.  A control that is constant up
    to rounding (a risk-free rate: its values span at most ``1e-9`` of their size) has no
    covariance with anything and is never selected.

    ``inference="asymptotic"`` uses the FGX Theorem 2 variance with a Newey–West window of
    ``lags`` periods (``None``: :func:`default_lags`) and a time-series LASSO of each candidate
    on the controls whose penalty is ``penalty_series`` (``None``: cross-validated over
    ``folds`` contiguous blocks of periods, so serial dependence does not favour a small
    penalty).  ``inference="bootstrap"`` draws ``n_boot`` moving-block resamples of ``block``
    periods instead.  ``inference="none"`` skips standard errors.
    """
    a_names, assets = as_returns(test_assets)  # type: ignore[arg-type]
    g_names, cands = as_returns(candidates)  # type: ignore[arg-type]
    h_names, ctrls = as_returns(controls)  # type: ignore[arg-type]
    t = len(assets)
    if len(cands) != t or len(ctrls) != t:
        raise ValueError("test_assets, candidates and controls must have the same periods")
    if t < 3:
        raise ValueError("need at least 3 periods")
    int_at_least(folds, "folds", 2)
    if len(a_names) < 2 * folds:
        raise ValueError(f"need at least {2 * max(folds, 2)} test assets")
    if set(g_names) & set(h_names):
        raise ValueError("a candidate factor cannot also be a control")
    if inference not in {"asymptotic", "bootstrap", "none"}:
        raise ValueError("inference must be 'asymptotic', 'bootstrap' or 'none'")
    int_at_least(n_boot, "n_boot", 0)
    int_at_least(block, "block", 1)
    if block > t:
        raise ValueError("block must not exceed the number of periods")
    if lags is not None:
        int_at_least(lags, "lags", 0)
    if not 0.5 < level < 1.0:
        raise ValueError("level must be in (0.5, 1)")
    q = default_lags(t) if lags is None else lags
    if inference != "bootstrap":
        n_boot = 0
    flat = {k for k in range(len(h_names)) if is_flat([r[k] for r in ctrls])}
    if flat:  # constant up to rounding (a risk-free rate): no deviations, so no covariance
        ctrls = [[0.0 if k in flat else v for k, v in enumerate(r)] for r in ctrls]
    factors = [g + h for g, h in zip(cands, ctrls, strict=True)]
    d = len(g_names)
    everything = list(range(t))
    r_bar, cov = _moments(assets, factors, everything)
    cov_h = [row[d:] for row in cov]
    pen_r = (
        penalty_returns
        if penalty_returns is not None
        else lasso_cv(cov_h, r_bar, folds=folds, seed=seed).penalty
    )
    rng = random.Random(seed)
    draws: list[list[int]] = []
    for _ in range(n_boot):
        sample: list[int] = []
        while len(sample) < t:
            start = rng.randrange(t - block + 1)
            sample.extend(range(start, start + block))
        draws.append(sample[:t])
    boot_moments = [_moments(assets, factors, rows) for rows in draws]
    columns: dict[str, list[Any]] = {
        "factor": [],
        "risk_price": [],
        "naive_risk_price": [],
        "se": [],
        "t_stat": [],
        "pvalue": [],
        "ci_low": [],
        "ci_high": [],
        "n_selected": [],
        "selected": [],
        "penalty_returns": [],
        "penalty_factor": [],
        "n_selected_series": [],
        "penalty_series": [],
    }
    h_mean = [math.fsum(r[k] for r in ctrls) / t for k in range(len(h_names))]
    h_dev = [[v - m for v, m in zip(r, h_mean, strict=True)] for r in ctrls]
    ok: dict[str, int] = {}
    for j, name in enumerate(g_names):
        cov_g = _column(cov, j)
        pen_g = (
            penalty_factor
            if penalty_factor is not None
            else lasso_cv(cov_h, cov_g, folds=folds, seed=seed).penalty
        )
        chosen = _select(r_bar, cov_g, cov_h, pen_r, pen_g)
        try:
            estimate = _ols(r_bar, [cov_g, *(_column(cov_h, k) for k in chosen)])[1]
            naive = _ols(r_bar, [cov_g])[1]
        except LinAlgError as exc:
            raise ValueError(f"OLS for {name!r} is not identified: {exc}") from None
        stats: list[float] = []
        for b_rbar, b_cov in boot_moments:
            b_h = [row[d:] for row in b_cov]
            b_g = _column(b_cov, j)
            b_sel = _select(b_rbar, b_g, b_h, pen_r, pen_g)
            try:
                stats.append(_ols(b_rbar, [b_g, *(_column(b_h, k) for k in b_sel)])[1])
            except LinAlgError:
                continue
        ok[name] = len(stats)
        se = t_stat = pvalue = lo = hi = pen_s = None
        n_series: int | None = None
        if inference == "asymptotic":
            g_mean = math.fsum(r[j] for r in cands) / t
            g_dev = [r[j] - g_mean for r in cands]
            if penalty_series is not None:
                pen_s = penalty_series
            elif h_names and t >= 2 * folds:
                pen_s = lasso_cv(h_dev, g_dev, folds=folds, shuffle=False).penalty
            else:
                pen_s = 0.0
            coefs = _ols(r_bar, [cov_g, *(_column(cov_h, k) for k in chosen)])
            lam_h = {k: c for k, c in zip(chosen, coefs[2:], strict=True)}
            se, series_sel = _asymptotic_se(g_dev, h_dev, estimate, lam_h, pen_s, q)
            n_series = len(series_sel)
            if se is not None and se > 0:
                half = normal_ppf(0.5 + level / 2.0) * se
                lo, hi = estimate - half, estimate + half
                t_stat = estimate / se
                pvalue = 2.0 * normal_sf(abs(t_stat))
        elif len(stats) >= 2:
            mean = math.fsum(stats) / len(stats)
            se = math.sqrt(math.fsum((v - mean) ** 2 for v in stats) / (len(stats) - 1))
            stats.sort()
            tail = (1.0 - level) / 2.0
            lo = stats[min(len(stats) - 1, int(math.floor(tail * len(stats))))]
            hi = stats[min(len(stats) - 1, int(math.ceil((1.0 - tail) * len(stats))) - 1)]
            if se > 0:
                t_stat = estimate / se
                pvalue = 2.0 * normal_sf(abs(t_stat))
        columns["factor"].append(name)
        columns["risk_price"].append(estimate)
        columns["naive_risk_price"].append(naive)
        columns["se"].append(se)
        columns["t_stat"].append(t_stat)
        columns["pvalue"].append(pvalue)
        columns["ci_low"].append(lo)
        columns["ci_high"].append(hi)
        columns["n_selected"].append(len(chosen))
        columns["selected"].append(";".join(h_names[k] for k in chosen))
        columns["penalty_returns"].append(pen_r)
        columns["penalty_factor"].append(pen_g)
        columns["n_selected_series"].append(n_series)
        columns["penalty_series"].append(pen_s)
    return FactorZooResult(
        Table(columns, name="factor_zoo"),
        t,
        len(a_names),
        len(h_names),
        n_boot,
        ok if inference == "bootstrap" else {},
        inference,
        q if inference == "asymptotic" else None,
    )


__all__ = ["FactorZooResult", "default_lags", "double_selection"]
