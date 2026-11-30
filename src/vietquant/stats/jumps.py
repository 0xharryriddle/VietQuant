"""Jump tests for high-frequency returns.

Inputs are intraday log returns, either one flat sequence or a list of continuous segments
(see :func:`vietquant.stats.realized.session_segments`); no statistic ever uses a pair/window
that straddles a segment gap.  All functions are whole-sample statistics; the Lee-Mykland and
ABD tests use only past returns for the volatility scale (LM) or the whole day (ABD).  Flagged
indices refer to the concatenation of the segments (0-based).

References
----------
* Barndorff-Nielsen & Shephard (2006), "Econometrics of testing for jumps in financial
  economics using bipower variation", J. Financial Econometrics 4(1):1-30.
* Huang & Tauchen (2005), "The relative contribution of jumps to total price variance",
  J. Financial Econometrics 3(4):456-499 (ratio statistic, max adjustment).
* Lee & Mykland (2008), "Jumps in financial markets: a new nonparametric test and jump
  dynamics", Rev. Financial Studies 21(6):2535-2563, doi:10.1093/rfs/hhm056.
* Ait-Sahalia & Jacod (2009), "Testing for jumps in a discretely observed process",
  Annals of Statistics 37(1):184-222, doi:10.1214/07-AOS568.
* Andersen, Bollerslev & Dobrev (2007), "No-arbitrage semi-martingale restrictions for
  continuous-time volatility models subject to leverage effects, jumps and i.i.d. noise:
  theory and testable distributional implications", J. Econometrics 138(1):125-180.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.stats._validate import int_at_least, open_unit
from vietquant.stats.distributions import normal_cdf, normal_ppf, normal_sf
from vietquant.stats.realized import (
    MU1,
    _count,
    _return_segments,
    bipower_variation,
    quad_power_quarticity,
    realized_variance,
    tripower_quarticity,
)

#: Asymptotic variance constant of (RV-BV)/RV: pi^2/4 + pi - 5 = 0.6090
THETA_BNS = math.pi**2 / 4.0 + math.pi - 5.0


@dataclass(frozen=True)
class JumpTestResult:
    """Outcome of a jump test.

    ``statistic`` is the test statistic (for Lee-Mykland / ABD the maximum standardised
    statistic), ``p_value`` its (family-wise where applicable) p-value under no jumps,
    ``reject`` whether no-jump is rejected at ``alpha`` and ``flagged`` the 0-based indices of
    returns flagged as jumps (empty for tests that cannot locate jumps).
    """

    test: str
    statistic: float
    p_value: float
    alpha: float
    reject: bool
    flagged: tuple[int, ...]
    n: int


# --------------------------------------------------------------------------------------
# BNS / Huang-Tauchen ratio test
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RatioJumpTestResult(JumpTestResult):
    """:class:`JumpTestResult` plus the ingredients of the ratio statistic."""

    rv: float = 0.0
    bv: float = 0.0
    quarticity: float = 0.0
    quarticity_method: str = ""


def bns_ratio_test(
    returns: object,
    *,
    alpha: float = 0.05,
    quarticity: Literal["tripower", "quadpower"] = "tripower",
) -> RatioJumpTestResult:
    """Barndorff-Nielsen-Shephard / Huang-Tauchen max-adjusted ratio jump test.

    ``Z = sqrt(n) (RV-BV)/RV / sqrt(theta max(1, Q/BV^2))`` with ``theta = pi^2/4+pi-5`` and
    ``Q`` the tripower (default) or quad-power quarticity; ``Z -> N(0,1)`` under no jumps.
    One-sided: reject for large ``Z`` (``p = 1 - Phi(Z)``).  Cannot locate jumps
    (``flagged`` empty).  ``n`` is the total number of returns of all segments.  Apply to
    noise-robust returns at ~5-minute (or 1-tick-subsampled) frequency; microstructure
    noise biases BV down and inflates ``Z``.
    """
    open_unit(alpha, "alpha")
    if quarticity not in ("tripower", "quadpower"):
        raise ValueError("quarticity must be 'tripower' or 'quadpower'")
    rs = _return_segments(returns)
    n = _count(rs)
    rv = realized_variance(rs)
    if rv <= 0:
        raise ValueError("realized variance is zero")
    bv = bipower_variation(rs)
    if quarticity == "tripower":
        q = tripower_quarticity(rs)
    else:
        q = quad_power_quarticity(rs)
    if bv <= 0:
        raise ValueError("bipower variation is zero; statistic undefined")
    z = math.sqrt(n) * (rv - bv) / rv / math.sqrt(THETA_BNS * max(1.0, q / (bv * bv)))
    p = normal_sf(z)
    return RatioJumpTestResult(
        test="bns_ratio",
        statistic=z,
        p_value=p,
        alpha=alpha,
        reject=p < alpha,
        flagged=(),
        n=n,
        rv=rv,
        bv=bv,
        quarticity=q,
        quarticity_method=quarticity,
    )


# --------------------------------------------------------------------------------------
# Lee-Mykland
# --------------------------------------------------------------------------------------


def lee_mykland_window(obs_per_day: float) -> int:
    """Lee-Mykland window ``K = ceil(sqrt(252 * obs_per_day))``.

    Reproduces the paper's table: 16 (daily), 78 (hourly, 24 obs/day), 110 (30 min),
    156 (15 min), 270 (5 min, 288 obs/day).
    """
    if not obs_per_day > 0:
        raise ValueError("obs_per_day must be positive")
    return math.ceil(math.sqrt(252.0 * obs_per_day))


def lee_mykland_beta_star(alpha: float) -> float:
    """``beta* = -ln(-ln(1-alpha))``: ``P(max-statistic > beta*) = alpha`` (4.6001 at 1%)."""
    open_unit(alpha, "alpha")
    return -math.log(-math.log1p(-alpha))


def lee_mykland_constants(n: int) -> tuple[float, float]:
    """``(C_n, S_n)`` of Lee & Mykland (2008) for ``n`` tested observations.

    ``C_n = sqrt(2 ln n)/c - (ln pi + ln ln n)/(2 c sqrt(2 ln n))``,
    ``S_n = 1/(c sqrt(2 ln n))``, ``c = sqrt(2/pi)``.  Requires ``n >= 3``.
    """
    int_at_least(n, "n", 3)
    ln_n = math.log(n)
    root = math.sqrt(2.0 * ln_n)
    c_n = root / MU1 - (math.log(math.pi) + math.log(ln_n)) / (2.0 * MU1 * root)
    s_n = 1.0 / (MU1 * root)
    return c_n, s_n


@dataclass(frozen=True)
class LeeMyklandResult(JumpTestResult):
    """Lee-Mykland result with per-return diagnostics.

    ``statistics[i]`` is ``L(i) = r_i / sigma_hat_i`` (``None`` when fewer than ``window - 1``
    past returns exist in the segment); ``jump_stats[i]`` is ``(|L| - C_n)/S_n``;
    ``threshold`` is ``beta*``.  The scalar ``statistic`` is ``max jump_stats``.
    """

    window: int = 0
    c_n: float = 0.0
    s_n: float = 0.0
    threshold: float = 0.0
    statistics: tuple[float | None, ...] = ()
    jump_stats: tuple[float | None, ...] = ()


def lee_mykland_test(
    returns: object,
    *,
    alpha: float = 0.01,
    window: int | None = None,
    obs_per_day: float | None = None,
    n_obs: int | None = None,
) -> LeeMyklandResult:
    """Lee & Mykland (2008) intraday jump test; locates jumps.

    ``L(i) = r_i / sigma_hat_i`` with ``sigma_hat_i^2 = (1/(K-2)) sum_{j=i-K+2}^{i-1}
    |r_j||r_{j-1}|`` (bipower over the ``K-1`` returns *before* ``i``; causal).  Jump at ``i``
    if ``(|L(i)| - C_n)/S_n > beta*``.  ``window`` ``K`` defaults to
    :func:`lee_mykland_window` of ``obs_per_day`` (returns per trading day, e.g. 288 for
    24h 5-minute bars); if neither is given, ``obs_per_day`` is the mean segment length, so
    for a flat multi-day series always pass ``obs_per_day``.  The window counts observations
    and never crosses a segment gap: with sessions split at lunch, ``K`` (e.g. 239 for 225
    returns/day) usually exceeds a session and the test raises; pass a smaller ``window`` or
    do not split at lunch.  The first
    ``K-1`` returns of each segment are untestable.  ``n_obs`` (default total returns) is the
    ``n`` in ``C_n, S_n``.  A zero-vol window with a nonzero return gives an infinite
    statistic.  ``p_value`` is the family-wise Gumbel p-value of the largest statistic.
    Remove intraday seasonality first; auctions and the lunch gap must be excluded (segments).
    """
    open_unit(alpha, "alpha")
    rs = _return_segments(returns)
    n = _count(rs)
    if window is not None and obs_per_day is not None:
        raise ValueError("give window or obs_per_day, not both")
    if window is not None:
        k = window
    else:
        k = lee_mykland_window(obs_per_day if obs_per_day is not None else n / len(rs))
    int_at_least(k, "window", 3)
    c_n, s_n = lee_mykland_constants(n_obs if n_obs is not None else n)
    beta = lee_mykland_beta_star(alpha)
    stats: list[float | None] = []
    jstats: list[float | None] = []
    flagged: list[int] = []
    idx = 0
    for s in rs:
        a = [abs(v) for v in s]
        prods = [0.0] + [a[j] * a[j - 1] for j in range(1, len(a))]
        for i, r in enumerate(s):
            if i < k - 1:
                stats.append(None)
                jstats.append(None)
            else:
                # returns i-K+1 .. i-1 -> products j = i-K+2 .. i-1
                var = sum(prods[i - k + 2 : i]) / (k - 2)
                if var > 0:
                    lval = r / math.sqrt(var)
                    xi = (abs(lval) - c_n) / s_n
                elif r == 0:
                    lval, xi = 0.0, (0.0 - c_n) / s_n
                else:
                    lval, xi = math.copysign(math.inf, r), math.inf
                stats.append(lval)
                jstats.append(xi)
                if xi > beta:
                    flagged.append(idx)
            idx += 1
    tested = [v for v in jstats if v is not None]
    if not tested:
        raise ValueError(
            f"window {k} leaves no testable return: every segment has at most {k - 1} returns; "
            "pass a smaller window, or join sessions (e.g. across the lunch break) into longer "
            "segments"
        )
    xmax = max(tested)
    p = 0.0 if xmax == math.inf else -math.expm1(-math.exp(-xmax))
    return LeeMyklandResult(
        test="lee_mykland",
        statistic=xmax,
        p_value=p,
        alpha=alpha,
        reject=bool(flagged),
        flagged=tuple(flagged),
        n=n,
        window=k,
        c_n=c_n,
        s_n=s_n,
        threshold=beta,
        statistics=tuple(stats),
        jump_stats=tuple(jstats),
    )


# --------------------------------------------------------------------------------------
# Ait-Sahalia - Jacod power-variation ratio
# --------------------------------------------------------------------------------------


def _abs_moment(p: float) -> float:
    """``M_p = E|N(0,1)|^p = 2^{p/2} Gamma((p+1)/2) / sqrt(pi)``."""
    return 2.0 ** (p / 2.0) * math.gamma((p + 1.0) / 2.0) / math.sqrt(math.pi)


def _joint_abs_moment(p: float, k: int) -> float:
    """``E[|U|^p |U + sqrt(k-1) V|^p]``, ``U, V`` iid N(0,1).

    ``= k^{p/2} (2^p/pi) Gamma((p+1)/2)^2 2F1(-p/2, -p/2; 1/2; 1/k)`` (correlation^2 = 1/k).
    """
    z = 1.0 / k
    a = -p / 2.0
    term, total = 1.0, 1.0
    for j in range(0, 2000):
        term *= (a + j) ** 2 / ((0.5 + j) * (j + 1.0)) * z
        total += term
        if term == 0.0 or abs(term) < 1e-17 * abs(total):
            break
    else:  # pragma: no cover - ratio z <= 1/2 converges geometrically
        raise ArithmeticError("hypergeometric series did not converge")
    return k ** (p / 2.0) * 2.0**p / math.pi * math.gamma((p + 1.0) / 2.0) ** 2 * total


def aj_variance_constant(p: float, k: int) -> float:
    """Asymptotic-variance constant ``N(p,k)`` of Ait-Sahalia & Jacod (2009, Thm. 1)::

        N(p,k) = M_p^-2 [ k^{p-2}(1+k) M_{2p} + k^{p-2}(k-1) M_p^2 - 2 k^{p/2-1} M_{k,p} ],

    ``M_p = E|N(0,1)|^p`` and ``M_{k,p} = E[|U|^p |U + sqrt(k-1) V|^p]``.
    """
    if not p > 2:
        raise ValueError("p must exceed 2")
    int_at_least(k, "k", 2)
    mp, m2p = _abs_moment(p), _abs_moment(2.0 * p)
    mkp = _joint_abs_moment(p, k)
    return (
        k ** (p - 2.0) * (1.0 + k) * m2p
        + k ** (p - 2.0) * (k - 1.0) * mp * mp
        - 2.0 * k ** (p / 2.0 - 1.0) * mkp
    ) / (mp * mp)


@dataclass(frozen=True)
class PowerVariationRatioResult(JumpTestResult):
    """Ait-Sahalia-Jacod result: ``ratio = B(p,k Delta)/B(p,Delta)`` vs ``null_ratio``."""

    p: float = 4.0
    k: int = 2
    ratio: float = 0.0
    null_ratio: float = 0.0


def aj_power_variation_test(
    returns: object, *, p: float = 4.0, k: int = 2, alpha: float = 0.05
) -> PowerVariationRatioResult:
    """Ait-Sahalia & Jacod (2009) power-variation ratio test for jumps.

    ``S = B(p, k Delta) / B(p, Delta)`` with ``B(p, Delta) = sum |r_i|^p`` and
    ``B(p, k Delta)`` the same on non-overlapping sums of ``k`` consecutive returns (within a
    segment; trailing ``n mod k`` returns of each segment dropped from both).  Under no jumps
    ``S -> k^{p/2-1}`` (2 for ``p=4, k=2``); with jumps ``S -> 1``.
    ``Z = (S - k^{p/2-1}) / sqrt(N(p,k) A(2p)/A(p)^2)`` with ``A(q) = B(q, Delta)/E|N(0,1)|^q``
    is ``N(0,1)`` under no jumps; reject for **small** ``Z`` (``p_value = Phi(Z)``).  Cannot
    locate jumps.  The variance estimate uses ``B(2p)``, which one very large jump inflates:
    power against a single big jump on top of diffusion is low, power against many jumps or
    jump-dominated paths is good.
    """
    open_unit(alpha, "alpha")
    c = aj_variance_constant(p, k)
    rs = _return_segments(returns)
    _count(rs)
    b_p = b_2p = b_pk = 0.0
    used = 0
    for s in rs:
        m = len(s) // k
        if m == 0:
            continue
        used += m * k
        for i in range(m):
            blk = s[i * k : (i + 1) * k]
            b_pk += abs(sum(blk)) ** p
            for v in blk:
                av = abs(v)
                b_p += av**p
                b_2p += av ** (2.0 * p)
    if used == 0 or b_p <= 0:
        raise ValueError("not enough nonzero returns for the power-variation ratio")
    s_ratio = b_pk / b_p
    null = k ** (p / 2.0 - 1.0)
    # V = N(p,k) A(2p)/A(p)^2 with A(q) = B(q)/M_q  (so that V = N/n for constant volatility)
    var = c * _abs_moment(p) ** 2 / _abs_moment(2.0 * p) * b_2p / (b_p * b_p)
    z = (s_ratio - null) / math.sqrt(var)
    pval = normal_cdf(z)
    return PowerVariationRatioResult(
        test="aj_power_variation",
        statistic=z,
        p_value=pval,
        alpha=alpha,
        reject=pval < alpha,
        flagged=(),
        n=used,
        p=p,
        k=k,
        ratio=s_ratio,
        null_ratio=null,
    )


# --------------------------------------------------------------------------------------
# Andersen-Bollerslev-Dobrev intraday threshold test
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ABDResult(JumpTestResult):
    """ABD result: ``z_scores[i] = r_i / scale_i`` and the Sidak ``threshold`` on ``|z|``."""

    z_scores: tuple[float, ...] = ()
    threshold: float = 0.0


def abd_intraday_test(
    returns: object,
    *,
    alpha: float = 0.05,
    periodicity: Sequence[float] | None = None,
) -> ABDResult:
    """Andersen-Bollerslev-Dobrev (2007) intraday jump test; locates jumps.

    Standardises each return by the day's bipower-variation volatility,
    ``z_i = (r_i / f_i) / sqrt(BV / n)``, where BV is computed on the standardised returns
    ``r_i / f_i`` and ``f_i`` is an optional intraday periodicity factor (``periodicity``, one
    per return, rescaled to mean square 1; default all 1); flags
    ``|z_i| > Phi^-1(1 - beta/2)``, ``beta = 1 - (1-alpha)^{1/n}`` (Sidak control of the
    family-wise error at ``alpha``).  ``p_value`` is the Sidak-adjusted p-value of
    ``max |z|``.  The scale uses the whole sample (not causal); jumps inflate BV slightly,
    making the test conservative.
    """
    open_unit(alpha, "alpha")
    rs = _return_segments(returns)
    n = _count(rs)
    flat = [r for s in rs for r in s]
    if periodicity is None:
        f = [1.0] * n
    else:
        if len(periodicity) != n:
            raise ValueError("periodicity must have one factor per return")
        raw = [float(v) for v in periodicity]
        if any(not (v > 0 and math.isfinite(v)) for v in raw):
            raise ValueError("periodicity factors must be positive and finite")
        norm = math.sqrt(sum(v * v for v in raw) / n)
        f = [v / norm for v in raw]
    std = [r / fi for r, fi in zip(flat, f, strict=True)]
    std_segs: list[list[float]] = []
    pos = 0
    for s in rs:
        std_segs.append(std[pos : pos + len(s)])
        pos += len(s)
    bv = bipower_variation(std_segs)  # BV of the periodicity-standardised returns
    if bv <= 0:
        raise ValueError("bipower variation is zero; statistic undefined")
    sd = math.sqrt(bv / n)
    z = [v / sd for v in std]
    beta = -math.expm1(math.log1p(-alpha) / n)
    thr = normal_ppf(1.0 - beta / 2.0)
    zmax = max(abs(v) for v in z)
    p_single = 2.0 * normal_sf(zmax)
    p = -math.expm1(n * math.log1p(-p_single)) if p_single < 1.0 else 1.0
    flagged = tuple(i for i, v in enumerate(z) if abs(v) > thr)
    return ABDResult(
        test="abd_intraday",
        statistic=zmax,
        p_value=p,
        alpha=alpha,
        reject=bool(flagged),
        flagged=flagged,
        n=n,
        z_scores=tuple(z),
        threshold=thr,
    )
