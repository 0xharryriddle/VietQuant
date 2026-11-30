"""Hedge-fund signals and portfolio weights on return panels (stdlib only, causal).

Every function maps a *panel* ``dict[str, list[float | None]]`` of simple periodic returns
(shared timeline, ``None`` = no observation) to per-date outputs.  Output element ``t`` uses
data through index ``t`` only; weights decided at ``t`` earn the return of ``t + 1`` (see
:func:`backtest_weights`).  Whole-sample choices are labelled LOOK-AHEAD in their docstrings.

Returns are assumed *excess* of the financing rate where that matters (futures, swaps, FX
forwards); spot equity or crypto returns carry no financing adjustment unless the caller
supplies one.

Sources:

* Moskowitz, Ooi, Pedersen (2012), "Time series momentum", J. Financial Economics 104(2):
  228-250: 12-month sign, 40% vol target, EWMA vol with centre of mass 60 days, annualised with 261.
* Hurst, Ooi, Pedersen (2017), "A century of evidence on trend-following investing",
  J. Portfolio Management 44(1): 15-29: 1/3/12-month look-backs, positions aggregated and
  scaled to a 10% ex-ante *portfolio* volatility.
* Jegadeesh, Titman (1993), J. Finance 48(1): 65-91: cross-sectional momentum (12-1 skip).
* Frazzini, Pedersen (2014), J. Financial Economics 111(1): 1-25, Eq. 16: rank weights
  ``w = k (z - mean z)``, ``k = 2 / sum |z - mean z|``.
* Koijen, Moskowitz, Pedersen, Vrugt (2018), "Carry", J. Financial Economics 127(2): 197-225:
  carry ``C = (S - F) / F`` (Eq. 6; Eq. 4 scales by ``X`` and equals Eq. 6 for ``X = F``),
  FX ``C = (r* - r) / (1 + r)`` (Eq. 7, r domestic).
* Asness, Moskowitz, Pedersen (2013), "Value and momentum everywhere", J. Finance 68(3):
  929-985: non-equity value = average price 4.5-5.5 years ago over current price.
* Asness, Frazzini, Pedersen (2012), FAJ 68(1): 47-59; Maillard, Roncalli, Teiletche (2010),
  J. Portfolio Management 36(4): 60-70: inverse-vol and equal-risk-contribution parity.
* Moreira, Muir (2017), "Volatility-managed portfolios", J. Finance 72(4): 1611-1644.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from vietquant.portfolio.optimize import risk_parity

Panel = Mapping[str, Sequence[float | None]]
Weights = dict[str, float]

__all__ = [
    "RiskParityWeights",
    "VolManaged",
    "WeightBacktest",
    "backtest_weights",
    "carry_weights",
    "cross_sectional_momentum",
    "ewma_decay",
    "ewma_volatility",
    "fx_carry",
    "futures_carry",
    "rank_weights",
    "realised_variance",
    "risk_parity_weights",
    "rolling_risk_parity",
    "sample_covariance",
    "trailing_return",
    "trend_weights",
    "tsmom_weights",
    "value_scores",
    "value_weights",
    "vol_managed",
]


# ----------------------------------------------------------------------------- validation


def _positive(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not value > 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _int_at_least(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _series(values: Sequence[float | None], name: str) -> list[float | None]:
    out: list[float | None] = []
    for v in values:
        if v is None:
            out.append(None)
            continue
        if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
            raise ValueError(f"{name} must hold finite numbers or None")
        out.append(float(v))
    return out


def _returns(values: Sequence[float | None], name: str) -> list[float | None]:
    out = _series(values, name)
    if any(v is not None and v <= -1.0 for v in out):
        raise ValueError(f"{name} must hold simple returns greater than -1")
    return out


def _panel(panel: Panel, name: str = "returns", *, simple: bool = True) -> tuple[list[str], int]:
    if not isinstance(panel, Mapping) or not panel:
        raise ValueError(f"{name} must be a non-empty mapping of symbol to series")
    lengths = {len(v) for v in panel.values()}
    if len(lengths) != 1:
        raise ValueError(f"{name} series must share one length")
    for symbol, values in panel.items():
        (_returns if simple else _series)(values, f"{name}[{symbol!r}]")
    return list(panel), lengths.pop()


def _check_gross(gross: float) -> float:
    return _positive(gross, "gross")


# ----------------------------------------------------------------------------- volatility


def ewma_decay(center_of_mass: float) -> float:
    """Decay ``delta = com / (1 + com)`` of an exponential window with centre of mass ``com``.

    Weights ``(1 - delta) delta**i`` have mean age ``sum i (1 - delta) delta**i = delta/(1 - delta)
    = com`` (MOP 2012: com = 60 days gives delta = 60/61 = 0.983607).
    """
    com = _positive(center_of_mass, "center_of_mass")
    return com / (1.0 + com)


def ewma_volatility(
    returns: Sequence[float | None],
    center_of_mass: float = 60.0,
    annualisation: float = 261.0,
    min_periods: int = 20,
    demean: bool = True,
) -> list[float | None]:
    """Annualised exponentially weighted volatility, causal (MOP 2012).

    Element ``t`` is ``sqrt(annualisation * sum_i w_i (r_{t-i} - rbar)**2)`` with weights
    ``w_i = delta**i / sum_j delta**j`` over the observations through ``t``
    (``delta = com / (1 + com)``) and ``rbar`` their weighted mean (``demean=False`` uses 0).
    Over an infinite history the weights equal the MOP ``(1 - delta) delta**i``.  ``None``
    observations are skipped (the last estimate is carried); the output is ``None`` until
    ``min_periods`` observations exist.
    Units: ``returns`` per period, ``annualisation`` periods per year (261 in MOP, 252 daily).
    Index ``t`` includes the return of ``t``, so it may size the position held over ``t + 1``.
    """
    delta = ewma_decay(center_of_mass)
    scale = _positive(annualisation, "annualisation")
    _int_at_least(min_periods, "min_periods", 2 if demean else 1)
    data = _returns(returns, "returns")
    a = b = c = 0.0
    seen = 0
    last: float | None = None
    out: list[float | None] = []
    for r in data:
        if r is not None:
            a = delta * a + 1.0
            b = delta * b + r
            c = delta * c + r * r
            seen += 1
            if seen >= min_periods:
                mean = b / a if demean else 0.0
                last = math.sqrt(scale * max(c / a - mean * mean, 0.0))
        out.append(last)
    return out


def realised_variance(
    returns: Sequence[float | None], window: int = 21, min_periods: int | None = None
) -> list[float | None]:
    """Rolling sample variance (ddof 1, per period) of the last ``window`` returns, causal.

    ``None`` until ``min_periods`` (default ``window``) observations lie in the window.
    Moreira-Muir use the realised variance of the month from daily returns (``window=21``).
    """
    _int_at_least(window, "window", 2)
    need = window if min_periods is None else _int_at_least(min_periods, "min_periods", 2)
    if need > window:
        raise ValueError("min_periods must not exceed window")
    data = _returns(returns, "returns")
    out: list[float | None] = []
    for t in range(len(data)):
        chunk = [v for v in data[max(0, t - window + 1) : t + 1] if v is not None]
        if len(chunk) < need:
            out.append(None)
            continue
        mean = sum(chunk) / len(chunk)
        out.append(sum((v - mean) ** 2 for v in chunk) / (len(chunk) - 1))
    return out


# ----------------------------------------------------------------------------- return signals


def trailing_return(
    returns: Sequence[float | None], lookback: int, skip: int = 0
) -> list[float | None]:
    """Compounded return over ``lookback`` periods ending ``skip`` periods before ``t``.

    Element ``t`` is ``prod_{s=t-skip-lookback+1}^{t-skip} (1 + r_s) - 1``; ``None`` when the
    window is incomplete or holds a missing observation.  ``skip=21`` with 12 months gives the
    classic 12-1 momentum window (use ``lookback=231``).
    """
    _int_at_least(lookback, "lookback")
    _int_at_least(skip, "skip", 0)
    data = _returns(returns, "returns")
    logs = [0.0]
    missing = [0]
    for v in data:
        logs.append(logs[-1] + (math.log1p(v) if v is not None else 0.0))
        missing.append(missing[-1] + (v is None))
    out: list[float | None] = []
    for t in range(len(data)):
        end = t - skip + 1
        start = end - lookback
        if start < 0 or missing[end] != missing[start]:
            out.append(None)
        else:
            out.append(math.expm1(logs[end] - logs[start]))
    return out


def _sign(x: float) -> float:
    return (x > 0) - (x < 0)


class _EwmaCov:
    """Pairwise exponentially weighted (demeaned) covariance, updated one date at a time."""

    def __init__(self, names: Sequence[str], delta: float) -> None:
        self.names, self.delta = list(names), delta
        self.state: dict[tuple[str, str], list[float]] = {}  # [a, sum_i, sum_j, sum_ij, n]

    def update(self, row: Mapping[str, float | None]) -> None:
        d = self.delta
        for i, si in enumerate(self.names):
            xi = row[si]
            if xi is None:
                continue
            for sj in self.names[i:]:
                xj = row[sj]
                if xj is None:
                    continue
                st = self.state.setdefault((si, sj), [0.0, 0.0, 0.0, 0.0, 0.0])
                st[0] = d * st[0] + 1.0
                st[1] = d * st[1] + xi
                st[2] = d * st[2] + xj
                st[3] = d * st[3] + xi * xj
                st[4] += 1.0

    def matrix(self, names: Sequence[str], min_periods: int) -> list[list[float]] | None:
        out = [[0.0] * len(names) for _ in names]
        for i, si in enumerate(names):
            for j in range(i, len(names)):
                st = self.state.get((si, names[j])) or self.state.get((names[j], si))
                if st is None or st[4] < min_periods:
                    return None
                out[i][j] = out[j][i] = st[3] / st[0] - (st[1] / st[0]) * (st[2] / st[0])
        return out


def trend_weights(
    returns: Panel,
    lookbacks: Sequence[int] = (21, 63, 252),
    vol_target: float = 0.10,
    center_of_mass: float = 60.0,
    annualisation: float = 261.0,
    min_periods: int = 20,
    max_leverage: float | None = None,
    target: Literal["portfolio", "instrument"] = "portfolio",
) -> list[Weights]:
    """Multi-lookback trend weights (Hurst-Ooi-Pedersen 2017), one dict per date, causal.

    For each instrument with all look-back returns and an EWMA volatility ``sigma_i`` at ``t``::

        signal_i = mean_k sign(R_k)        # R_k = compounded return over lookbacks[k] periods
        raw_i    = signal_i / sigma_i / N  # equal risk per instrument, N = active instruments

    ``target="portfolio"`` (default, HOP): the positions are aggregated and scaled so that the
    ex-ante annualised volatility of the book is ``vol_target`` (HOP: 10%), using the
    exponentially weighted covariance (same centre of mass, ``annualisation``) of the active
    instruments through ``t``: ``w = raw * vol_target / sqrt(annualisation * raw' S raw)``.
    ``max_leverage`` then caps the gross exposure ``sum |w|``.  ``target="instrument"``: each
    instrument is sized to ``vol_target`` on its own, ``w_i = signal_i * vol_target / sigma_i / N``
    (MOP style); ``max_leverage`` caps ``vol_target / sigma_i``.  Default look-backs are 1/3/12
    months in trading days.  Dates with no active instrument (or, for ``portfolio``, a flat book
    or an incomplete covariance) give ``{}`` / zero weights.
    """
    names, n = _panel(returns)
    look = tuple(_int_at_least(k, "lookbacks") for k in lookbacks)
    if not look:
        raise ValueError("lookbacks must not be empty")
    goal = _positive(vol_target, "vol_target")
    if max_leverage is not None:
        _positive(max_leverage, "max_leverage")
    if target not in ("portfolio", "instrument"):
        raise ValueError("target must be 'portfolio' or 'instrument'")
    scale = _positive(annualisation, "annualisation")
    vols = {
        s: ewma_volatility(returns[s], center_of_mass, annualisation, min_periods) for s in names
    }
    trails = {s: [trailing_return(returns[s], k) for k in look] for s in names}
    cov = _EwmaCov(names, ewma_decay(center_of_mass)) if target == "portfolio" else None
    out: list[Weights] = []
    for t in range(n):
        if cov is not None:
            cov.update({s: returns[s][t] for s in names})
        active: dict[str, float] = {}
        for s in names:
            sigma = vols[s][t]
            rs = [tr[t] for tr in trails[s]]
            if sigma is None or sigma <= 0 or any(r is None for r in rs):
                continue
            signal = sum(_sign(r) for r in rs) / len(rs)  # type: ignore[arg-type]
            if target == "instrument":
                lev = goal / sigma
                if max_leverage is not None:
                    lev = min(lev, max_leverage)
                active[s] = signal * lev
            else:
                active[s] = signal / sigma
        count = len(active)
        if not count:
            out.append({})
            continue
        raw = {s: w / count for s, w in active.items()}
        if cov is not None:
            keys = list(raw)
            mat = cov.matrix(keys, min_periods)
            var = (
                None
                if mat is None
                else scale
                * sum(
                    raw[a] * mat[i][j] * raw[b]
                    for i, a in enumerate(keys)
                    for j, b in enumerate(keys)
                )
            )
            if var is None or not var > 0:
                raw = dict.fromkeys(raw, 0.0)
            else:
                factor = goal / math.sqrt(var)
                gross = factor * sum(abs(w) for w in raw.values())
                if max_leverage is not None and gross > max_leverage:
                    factor *= max_leverage / gross
                raw = {s: w * factor for s, w in raw.items()}
        out.append(raw)
    return out


def tsmom_weights(
    returns: Panel,
    lookback: int = 252,
    vol_target: float = 0.40,
    center_of_mass: float = 60.0,
    annualisation: float = 261.0,
    min_periods: int = 20,
    max_leverage: float | None = None,
) -> list[Weights]:
    """Time-series momentum weights (MOP 2012): sign of the 12-month return, 40% vol target.

    ``w_i = sign(R_{t-lookback, t}) * vol_target / sigma_i / N`` with ``sigma_i`` the EWMA
    volatility (centre of mass 60, annualisation 261) and ``N`` the instruments active at ``t``;
    weights held one period earn ``w_i * r_{t+1}``.  The 40% target is *per instrument* (MOP),
    unlike :func:`trend_weights`'s portfolio default.  A -3% 12-month return gives
    ``-(0.40 / sigma)`` before the ``1/N`` split.  Causal.  Same arguments as
    :func:`trend_weights` with one look-back and ``target="instrument"``.
    """
    return trend_weights(
        returns,
        (lookback,),
        vol_target,
        center_of_mass,
        annualisation,
        min_periods,
        max_leverage,
        "instrument",
    )


def rank_weights(scores: Mapping[str, float | None], gross: float = 2.0) -> Weights:
    """Rank-centred long/short weights (Frazzini-Pedersen 2014, Eq. 16).

    ``z`` = rank of the score (1 = lowest; ties share the average rank), ``w = k (z - mean z)``
    with ``k = gross / sum |z - mean z|`` so ``sum |w| = gross`` (``gross=2``: long 1, short 1;
    weights sum to zero).  Symbols scoring ``None`` are dropped; fewer than two distinct scores
    give all-zero weights.  Five assets: deviations -2..2 and ``k = 1/3`` give
    ``-2/3, -1/3, 0, 1/3, 2/3``.
    """
    g = _check_gross(gross)
    items = [(s, float(v)) for s, v in scores.items() if v is not None]
    if any(not math.isfinite(v) for _, v in items):
        raise ValueError("scores must be finite or None")
    items.sort(key=lambda kv: (kv[1], kv[0]))
    ranks: dict[str, float] = {}
    i = 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and items[j + 1][1] == items[i][1]:
            j += 1
        for s, _ in items[i : j + 1]:
            ranks[s] = (i + j) / 2.0 + 1.0
        i = j + 1
    if not ranks:
        return {}
    mean = sum(ranks.values()) / len(ranks)
    dev = {s: z - mean for s, z in ranks.items()}
    total = sum(abs(d) for d in dev.values())
    if total == 0:
        return dict.fromkeys(dev, 0.0)
    k = g / total
    return {s: k * d for s, d in dev.items()}


def _rank_panel(
    scores: Mapping[str, Sequence[float | None]], n: int, gross: float
) -> list[Weights]:
    return [rank_weights({s: v[t] for s, v in scores.items()}, gross) for t in range(n)]


def cross_sectional_momentum(
    returns: Panel, lookback: int = 252, skip: int = 21, gross: float = 2.0
) -> list[Weights]:
    """Cross-sectional momentum weights, 12-1 style (Jegadeesh-Titman 1993), causal.

    Score ``= prod_{s=t-lookback+1}^{t-skip} (1 + r_s) - 1`` (the last ``skip`` periods are
    skipped); weights by :func:`rank_weights` (dollar neutral, ``sum |w| = gross``).
    """
    _int_at_least(lookback, "lookback")
    _int_at_least(skip, "skip", 0)
    if skip >= lookback:
        raise ValueError("skip must be smaller than lookback")
    names, n = _panel(returns)
    scores = {s: trailing_return(returns[s], lookback - skip, skip) for s in names}
    return _rank_panel(scores, n, gross)


# ----------------------------------------------------------------------------- carry


def futures_carry(spot: float, future: float, days: float | None = None) -> float:
    """Futures carry ``C = (S - F) / F`` (KMPV 2018, Eq. 6): return if prices stay put.

    ``days`` is the time to the futures' maturity; when given the carry is annualised by
    ``365 / days`` so that contracts of different maturity compare.  ``S = 100, F = 98`` and
    ``days = 365`` give +2.0408% (backwardation, long earns the roll); ``F > S`` is negative carry.
    Equity-index, commodity and bond futures differ only in what ``F`` embeds (dividends,
    convenience yield, coupons); bond roll-down is not included.
    """
    s = _positive(spot, "spot")
    f = _positive(future, "future")
    carry = (s - f) / f
    if days is None:
        return carry
    return carry * 365.0 / _positive(days, "days")


def fx_carry(spot: float, r_dom: float, r_for: float) -> float:
    """FX carry of a long position in the foreign currency, ``(S - F) / F`` (KMPV 2018, Eq. 7).

    ``spot`` is the domestic price of one foreign unit (USD per EUR); the covered-parity
    forward is ``F = S (1 + r_dom) / (1 + r_for)`` with simple same-tenor rates, so
    ``C = (r_for - r_dom) / (1 + r_dom)`` ~ foreign minus domestic rate (``r`` in Eq. 7 is the
    domestic rate).  ``S = 1.10``, ``r_USD = 5%``, ``r_EUR = 4%`` give
    ``-0.01 / 1.05 = -0.95238%`` (long EUR pays carry).
    Rates are decimals over one common tenor (annual for annual carry), above -100%.
    """
    s = _positive(spot, "spot")
    for name, r in (("r_dom", r_dom), ("r_for", r_for)):
        if isinstance(r, bool) or not isinstance(r, int | float) or not r > -1:
            raise ValueError(f"{name} must be a finite rate above -100%")
    forward = s * (1.0 + r_dom) / (1.0 + r_for)
    return (s - forward) / forward


def carry_weights(
    carry: Panel, mode: Literal["rank", "sign"] = "rank", gross: float = 2.0
) -> list[Weights]:
    """Weights from a supplied carry panel (``None`` = unknown), causal if ``carry`` is.

    ``mode="rank"``: cross-sectional, dollar neutral, by :func:`rank_weights` (high carry long).
    ``mode="sign"``: time-series carry, ``w_i = gross * sign(C_i) / N`` over the ``N`` instruments
    with a carry value.  The panel holds KMPV carry per instrument, e.g. from
    :func:`futures_carry` / :func:`fx_carry`; no look-ahead is added here.
    """
    if mode not in ("rank", "sign"):
        raise ValueError("mode must be 'rank' or 'sign'")
    g = _check_gross(gross)
    names, n = _panel(carry, "carry", simple=False)
    if mode == "rank":
        return _rank_panel({s: carry[s] for s in names}, n, g)
    out: list[Weights] = []
    for t in range(n):
        known = {s: carry[s][t] for s in names if carry[s][t] is not None}
        out.append({s: g * _sign(c) / len(known) for s, c in known.items()})  # type: ignore[arg-type]
    return out


# ----------------------------------------------------------------------------- value


def value_scores(
    returns: Panel, years: float = 5.0, periods_per_year: int = 252
) -> dict[str, list[float | None]]:
    """AMP (2013) non-equity value score: ``ln(mean price 4.5-5.5 years ago / price now)``.

    Prices are the cumulated return index (``None`` returns count as 0; the index starts at the
    first observation).  The window is ``years +/- 0.5`` years back (centred on ``years``, i.e. a
    5-year reversal); the score is ``None`` until the whole window exists.  High score = cheap.
    Causal: index ``t`` uses data through ``t``.
    """
    y = _positive(years, "years")
    ppy = _int_at_least(periods_per_year, "periods_per_year")
    names, _ = _panel(returns)
    back = round(y * ppy)
    half = max(1, round(0.5 * ppy))
    out: dict[str, list[float | None]] = {}
    for s in names:
        data = _returns(returns[s], f"returns[{s!r}]")
        index: list[float | None] = []
        level: float | None = None
        for r in data:
            if level is None:
                level = 1.0 if r is not None else None
            elif r is not None:
                level *= 1.0 + r
            index.append(level)
        col: list[float | None] = []
        for t, p in enumerate(index):
            lo, hi = t - back - half, t - back + half
            if p is None or lo < 0:
                col.append(None)
                continue
            window = index[lo : hi + 1]
            col.append(None if None in window else math.log(sum(window) / len(window) / p))  # type: ignore[arg-type]
        out[s] = col
    return out


def value_weights(
    returns: Panel, years: float = 5.0, periods_per_year: int = 252, gross: float = 2.0
) -> list[Weights]:
    """Cross-sectional value weights: :func:`rank_weights` of :func:`value_scores` (causal)."""
    scores = value_scores(returns, years, periods_per_year)
    n = len(next(iter(scores.values())))
    return _rank_panel(scores, n, gross)


# ----------------------------------------------------------------------------- risk parity


def sample_covariance(columns: Sequence[Sequence[float]]) -> list[list[float]]:
    """Sample covariance (ddof 1) of equal-length return columns, one per asset."""
    k = len(columns)
    if k == 0 or len({len(c) for c in columns}) != 1 or len(columns[0]) < 2:
        raise ValueError("columns must be equal length with at least 2 observations")
    m = len(columns[0])
    means = [sum(c) / m for c in columns]
    dev = [[v - means[i] for v in columns[i]] for i in range(k)]
    return [
        [sum(a * b for a, b in zip(dev[i], dev[j], strict=True)) / (m - 1) for j in range(k)]
        for i in range(k)
    ]


@dataclass(frozen=True)
class RiskParityWeights:
    """Risk-parity result: ``weights`` (levered), ``unlevered`` (sum to 1), ``leverage``.

    ``volatility`` is the annualised vol of ``weights``; ``capped`` flags that
    ``max_leverage`` bound the leverage.
    """

    weights: Weights
    unlevered: Weights
    leverage: float
    volatility: float
    capped: bool


def risk_parity_weights(
    cov: Sequence[Sequence[float]],
    names: Sequence[str],
    method: Literal["inverse_vol", "erc"] = "inverse_vol",
    target_vol: float | None = None,
    max_leverage: float = 3.0,
    periods_per_year: float = 252.0,
) -> RiskParityWeights:
    """Inverse-vol or equal-risk-contribution weights with a portfolio vol target and cap.

    ``cov`` is the per-period covariance.  ``inverse_vol``: ``w_i ~ 1/sigma_i`` (Asness et al.
    2012); ``erc``: ``w_i (Sw)_i`` equal (Maillard et al. 2010) via
    :func:`vietquant.portfolio.risk_parity`.  Unlevered weights sum to 1; with ``target_vol``
    (annualised) they are scaled by ``min(max_leverage, target_vol / sigma_p)``, ``sigma_p``
    the annualised volatility of the unlevered portfolio.  Example: sigma 10%/20%, rho 0 give
    ``w = (2/3, 1/3)``, ``sigma_p = 9.428%`` and leverage ``1.0607`` for a 10% target.
    Without ``target_vol`` the leverage is 1.
    """
    n = len(names)
    if n == 0 or len(set(names)) != n or len(cov) != n or any(len(row) != n for row in cov):
        raise ValueError("cov must be square with one unique name per row")
    ppy = _positive(periods_per_year, "periods_per_year")
    cap = _positive(max_leverage, "max_leverage")
    if target_vol is not None:
        _positive(target_vol, "target_vol")
    if method == "inverse_vol":
        if any(not cov[i][i] > 0 for i in range(n)):
            raise ValueError("cov needs positive variances")
        inv = [1.0 / math.sqrt(cov[i][i]) for i in range(n)]
        w = [v / sum(inv) for v in inv]
    elif method == "erc":
        w = list(risk_parity(cov, names=list(names)).weights)
    else:
        raise ValueError("method must be 'inverse_vol' or 'erc'")
    var = sum(w[i] * cov[i][j] * w[j] for i in range(n) for j in range(n))
    vol = math.sqrt(max(var, 0.0) * ppy)
    lev, capped = 1.0, False
    if target_vol is not None:
        if vol <= 0:
            raise ValueError("cov gives a zero-volatility portfolio")
        lev = target_vol / vol
        if lev > cap:
            lev, capped = cap, True
    return RiskParityWeights(
        weights={s: lev * x for s, x in zip(names, w, strict=True)},
        unlevered=dict(zip(names, w, strict=True)),
        leverage=lev,
        volatility=vol * lev,
        capped=capped,
    )


def rolling_risk_parity(
    returns: Panel,
    window: int = 252,
    method: Literal["inverse_vol", "erc"] = "inverse_vol",
    target_vol: float | None = 0.10,
    max_leverage: float = 3.0,
    periods_per_year: float = 252.0,
) -> list[Weights]:
    """Risk-parity weights per date from the sample covariance of the last ``window`` returns.

    Instruments with a missing value or zero variance in the window are left out; dates with
    no eligible instrument give ``{}``.  Causal (window ends at ``t``).
    """
    _int_at_least(window, "window", 3)
    names, n = _panel(returns)
    out: list[Weights] = []
    for t in range(n):
        if t + 1 < window:
            out.append({})
            continue
        cols: dict[str, list[float]] = {}
        for s in names:
            chunk = returns[s][t - window + 1 : t + 1]
            if None in chunk:
                continue
            col = [float(v) for v in chunk]  # type: ignore[arg-type]
            if max(col) > min(col):
                cols[s] = col
        if not cols:
            out.append({})
            continue
        cov = sample_covariance(list(cols.values()))
        res = risk_parity_weights(
            cov, list(cols), method, target_vol, max_leverage, periods_per_year
        )
        out.append(res.weights)
    return out


# ----------------------------------------------------------------------------- vol management


@dataclass(frozen=True)
class VolManaged:
    """Moreira-Muir managed series: ``exposure[t]`` (``c / variance[t]``, held over ``t + 1``),
    ``returns[t] = exposure[t-1] * r[t]`` (``None`` while undefined) and the scale ``c`` used
    (a list for ``expanding``, else one float)."""

    exposure: list[float | None]
    returns: list[float | None]
    c: float | list[float | None]
    calibration: str


class _Moments:
    """Welford running variance."""

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1))


def vol_managed(
    returns: Sequence[float | None],
    variance: Sequence[float | None],
    c: float | None = None,
    calibration: Literal["expanding", "insample", "fixed"] = "expanding",
    min_periods: int = 20,
    max_leverage: float | None = None,
) -> VolManaged:
    """Volatility-managed overlay ``f_{t+1}^sigma = (c / sigma2_t) f_{t+1}`` (Moreira-Muir 2017).

    ``variance[t]`` is a causal variance estimate through ``t`` (e.g. :func:`realised_variance`),
    in the units of ``returns``.  ``c`` makes managed and unmanaged volatility equal over the
    calibration sample (``std(f) / std(f / sigma2_lag)``):

    * ``"expanding"`` (default, causal): ``c_t`` from observations through ``t`` only, after
      ``min_periods`` of them.
    * ``"insample"`` (LOOK-AHEAD): one ``c`` from the whole sample, the paper's convention;
      managed vol over the sample equals unmanaged vol exactly (``max_leverage=None``).
    * ``"fixed"``: the given ``c`` (required); with constant variance the managed series is
      ``c f / sigma2``.

    ``max_leverage`` caps the exposure at ``[-cap, cap]`` after scaling (calibration ignores it).
    """
    f = _returns(returns, "returns")
    v = _series(variance, "variance")
    if len(f) != len(v):
        raise ValueError("returns and variance must share one length")
    if any(x is not None and x <= 0 for x in v):
        raise ValueError("variance must be positive")
    if calibration not in ("expanding", "insample", "fixed"):
        raise ValueError("calibration must be 'expanding', 'insample' or 'fixed'")
    if calibration == "fixed":
        if c is None:
            raise ValueError("c is required for fixed calibration")
        _positive(c, "c")
    elif c is not None:
        raise ValueError("c may only be given with calibration='fixed'")
    _int_at_least(min_periods, "min_periods", 2)
    if max_leverage is not None:
        _positive(max_leverage, "max_leverage")
    n = len(f)

    pairs: list[tuple[float, float] | None] = [None] * n  # (r_s, r_s / variance[s-1])
    for s in range(1, n):
        if f[s] is not None and v[s - 1] is not None:
            pairs[s] = (f[s], f[s] / v[s - 1])  # type: ignore[operator, arg-type]

    def _ratio(raw: _Moments, base: _Moments) -> float | None:
        if raw.n < max(min_periods, 2) or base.n < 2:
            return None
        spread = raw.std()
        return base.std() / spread if spread > 0 else None

    scale: list[float | None]
    if calibration == "fixed":
        scale = [c] * n
        c_out: float | list[float | None] = float(c)  # type: ignore[arg-type]
    elif calibration == "insample":
        base, raw = _Moments(), _Moments()
        for p in pairs:
            if p is not None:
                base.add(p[0])
                raw.add(p[1])
        const = _ratio(raw, base)
        if const is None:
            raise ValueError("not enough data (or zero variance) to calibrate c")
        scale = [const] * n
        c_out = const
    else:
        base, raw = _Moments(), _Moments()
        scale = []
        for p in pairs:
            if p is not None:
                base.add(p[0])
                raw.add(p[1])
            scale.append(_ratio(raw, base))
        c_out = scale

    exposure: list[float | None] = []
    for t in range(n):
        if scale[t] is None or v[t] is None:
            exposure.append(None)
            continue
        e = scale[t] / v[t]  # type: ignore[operator]
        if max_leverage is not None:
            e = max(-max_leverage, min(max_leverage, e))
        exposure.append(e)
    managed: list[float | None] = [None]
    for t in range(1, n):
        e, r = exposure[t - 1], f[t]
        managed.append(None if e is None or r is None else e * r)
    return VolManaged(exposure[:n], managed[:n], c_out, calibration)


# ----------------------------------------------------------------------------- backtest


@dataclass(frozen=True)
class WeightBacktest:
    """Per-date results of :func:`backtest_weights` (all lists have one entry per date).

    ``returns`` are net simple returns of the book (``gross_returns - costs -
    financing_costs``); ``turnover[t] = sum |target - drifted weight|`` at the rebalance on date
    ``t`` (0 when held).  ``gross_exposure`` / ``net_exposure`` are the weights held *into* the
    next date.
    """

    returns: list[float]
    gross_returns: list[float]
    costs: list[float]
    financing_costs: list[float]
    turnover: list[float]
    gross_exposure: list[float]
    net_exposure: list[float]


def backtest_weights(
    returns: Panel,
    weights_by_date: Sequence[Mapping[str, float] | None],
    cost_bps: float = 0.0,
    financing: float = 0.0,
    periods_per_year: float = 252.0,
) -> WeightBacktest:
    """Backtest per-date target weights on a return panel (weights at ``t`` earn ``r_{t+1}``).

    ``weights_by_date[t]`` is the target (fractions of equity) decided at the close of ``t``, or
    ``None`` to hold the existing units, in which case weights drift with returns.  On date ``t``:

    1. the weights held from ``t - 1`` earn ``R_t = sum w_i r_{i,t}`` (``None`` returns count 0);
       financing ``financing / periods_per_year * max(0, sum w_i - 1)`` is charged (an annual
       rate on net exposure above 100% of equity; keep ``financing=0`` for margined futures,
       FX or perps, whose financing is in the excess return);
    2. weights drift to ``w_i (1 + r_i) / (1 + R_t - financing_t)``;
    3. if a target is given, turnover ``sum |target - drifted|`` (fractions of the equity reached
       in step 1) costs ``cost_bps / 1e4`` per unit of turnover, charged on date ``t``
       (``costs[t]`` is that cost over equity at the start of ``t``) and the target is held.

    The first date trades from flat.  Instruments missing from a target are closed.
    """
    names, n = _panel(returns)
    if len(weights_by_date) != n:
        raise ValueError("weights_by_date must have one entry per date")
    bps = float(cost_bps)
    if not (math.isfinite(bps) and bps >= 0):
        raise ValueError("cost_bps must be a nonnegative finite number")
    rate = float(financing)
    if not math.isfinite(rate):
        raise ValueError("financing must be finite")
    ppy = _positive(periods_per_year, "periods_per_year")
    known = set(names)
    for t, w in enumerate(weights_by_date):
        if w is None:
            continue
        for s, x in w.items():
            if s not in known:
                raise ValueError(f"weights_by_date[{t}] names unknown symbol {s!r}")
            if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
                raise ValueError(f"weights_by_date[{t}][{s!r}] must be finite")
    held: dict[str, float] = {}
    res: dict[str, list[float]] = {
        k: []
        for k in (
            "returns",
            "gross_returns",
            "costs",
            "financing_costs",
            "turnover",
            "gross_exposure",
            "net_exposure",
        )
    }
    for t in range(n):
        gross = 0.0
        step: dict[str, float] = {}
        for s, w in held.items():
            r = returns[s][t]
            step[s] = 0.0 if r is None else float(r)
            gross += w * step[s]
        fin = rate / ppy * max(0.0, sum(held.values()) - 1.0)
        growth = 1.0 + gross - fin
        if not growth > 0:
            raise ValueError(f"equity is wiped out on date {t}")
        drifted = {s: w * (1.0 + step[s]) / growth for s, w in held.items()}
        target = weights_by_date[t]
        turnover = 0.0
        if target is not None:
            keys = set(drifted) | set(target)
            turnover = sum(abs(target.get(s, 0.0) - drifted.get(s, 0.0)) for s in keys)
            drifted = {s: float(x) for s, x in target.items() if x != 0}
        held = drifted
        cost = bps / 1e4 * turnover * growth
        res["gross_returns"].append(gross)
        res["costs"].append(cost)
        res["financing_costs"].append(fin)
        res["returns"].append(gross - fin - cost)
        res["turnover"].append(turnover)
        res["gross_exposure"].append(sum(abs(x) for x in held.values()))
        res["net_exposure"].append(sum(held.values()))
    return WeightBacktest(**res)
