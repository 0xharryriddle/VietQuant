"""Cross-sectional factor construction: Fama-French sorts, momentum, BAB and QMJ.

Everything is built from a *characteristics panel* (:class:`CharacteristicsPanel`): returns,
market capitalisation, book-to-market, operating profitability, investment and an exchange
flag for NYSE breakpoints. All maths are plain floats and stdlib-only.

Conventions
-----------
* ``dates`` is a strictly increasing list of ``datetime.date`` (month-ends for the monthly
  sorts). ``returns[a][i]`` is the simple return of asset ``a`` over the period *ending* at
  ``dates[i]``; every characteristic at index ``j`` is the value *known at* ``dates[j]``.
* A portfolio held over the period ending at ``dates[i]`` is formed at ``dates[f]`` with
  ``f < i`` (``f = i - 1`` for monthly rebalancing; the latest June date before ``i`` for
  annual June rebalancing). Factor value ``i`` therefore uses returns through ``i`` and
  characteristics through ``i - 1`` only: the series is causal and ``None`` while no
  portfolio can be formed.
* Value weights are the formation-date market cap, drifted by the realised returns between
  formation and the holding period (buy-and-hold), then renormalised over the members that
  have a return. Equal weights drift the same way from ``1``.
* Percent vs fraction: all returns/spreads are simple fractions, never percent.

Point-in-time discipline (no look-ahead, no survivorship)
---------------------------------------------------------
The panel must be built as of each formation date by the caller: market equity at June of
year t (not later), book equity from the fiscal year ending in t-1 (so that it was public at
June t), prices/returns of assets that later delisted must stay in the panel up to delisting
with the delisting return included. A ``None`` return on a member in a holding period drops
that member and renormalises the weights (it is *not* treated as zero), so a supplier that
omits delisting returns introduces survivorship bias that this module cannot detect.
Breakpoints are computed per formation date from the same cross-section (NYSE stocks only by
default, as in the Fama-French library).

Look-ahead audit: no function here uses data after the formation index; sample-wide
statistics are never used.

Sources
-------
* Fama & French (1993), "Common risk factors in the returns on stocks and bonds", JFE 33(1):3-56.
* Fama & French (2015), "A five-factor asset pricing model", JFE 116(1):1-22.
* Carhart (1997), "On persistence in mutual fund performance", J. Finance 52(1):57-82.
* Frazzini & Pedersen (2014), "Betting against beta", JFE 111(1):1-25, Eqs. 14-17.
* Asness, Frazzini & Pedersen (2019), "Quality minus junk", Rev. Accounting Studies 24(1):34-112.
* Novy-Marx & Velikov (2022), "Betting against betting against beta", JFE 143(1):80-106
  (critique).
"""

from __future__ import annotations

import bisect
import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

_T = TypeVar("_T")

__all__ = [
    "BABPortfolio",
    "BABResult",
    "CharacteristicsPanel",
    "FamaFrenchResult",
    "SortResult",
    "TwoByThreeResult",
    "bab_betas",
    "bab_factor",
    "bab_portfolio",
    "characteristic_sort",
    "fama_french_factors",
    "long_short_spread",
    "momentum_factor",
    "momentum_signal",
    "month_end_indices",
    "qmj_factor",
    "quality_score",
    "quality_series",
    "quantile",
    "rank_zscore",
    "shrunk_beta",
    "size_sort_factor",
    "ts_beta",
    "two_by_three_spreads",
]

Series = list["float | None"]
_SIZE_LABELS = ("S", "B")
_BUCKET_LABELS = ("Low", "Mid", "High")
SIX_PORTFOLIOS = tuple(f"{s}/{b}" for s in _SIZE_LABELS for b in _BUCKET_LABELS)


# --------------------------------------------------------------------------- helpers
def _finite(x: float) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def quantile(values: Sequence[float], p: float) -> float:
    """Linear-interpolation quantile (Hyndman-Fan type 7) of ``values`` at ``p`` in [0, 1]."""
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    xs = sorted(values)
    if not xs:
        raise ValueError("values must be non-empty")
    h = (len(xs) - 1) * p
    if abs(h - round(h)) < 1e-9:  # exact order statistic: avoid float noise at ties
        h = float(round(h))
    lo = math.floor(h)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (h - lo) * (xs[hi] - xs[lo])


def _mean(xs: Sequence[float]) -> float:
    return math.fsum(xs) / len(xs)


def _at(table: Mapping[str, Sequence[_T]], asset: str, j: int) -> _T | None:
    s = table.get(asset)
    return None if s is None else s[j]


# --------------------------------------------------------------------------- panel
@dataclass(frozen=True)
class CharacteristicsPanel:
    """Characteristics panel on one date list (see the module docstring for conventions).

    ``returns`` defines the asset universe. Characteristic tables may omit assets (treated
    as ``None``). ``exchange[a][j]`` is the listing exchange at ``dates[j]`` (``"NYSE"``
    marks the breakpoint universe). Units: returns fractions; market cap in any positive
    currency unit (only ratios matter); book-to-market, profitability, investment as the
    supplier defines them (investment: asset growth, low = conservative).
    """

    dates: list[dt.date]
    returns: dict[str, list[float | None]]
    market_cap: dict[str, list[float | None]]
    book_to_market: dict[str, list[float | None]] = field(default_factory=dict)
    operating_profitability: dict[str, list[float | None]] = field(default_factory=dict)
    investment: dict[str, list[float | None]] = field(default_factory=dict)
    exchange: dict[str, list[str | None]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.dates)
        if n == 0:
            raise ValueError("dates must be non-empty")
        if any(b <= a for a, b in zip(self.dates, self.dates[1:], strict=False)):
            raise ValueError("dates must be strictly increasing")
        if not self.returns:
            raise ValueError("returns must contain at least one asset")
        tables = {
            "returns": self.returns,
            "market_cap": self.market_cap,
            "book_to_market": self.book_to_market,
            "operating_profitability": self.operating_profitability,
            "investment": self.investment,
            "exchange": self.exchange,
        }
        for name, table in tables.items():
            for a, s in table.items():
                if len(s) != n:
                    raise ValueError(f"{name}[{a!r}] has length {len(s)}, expected {n}")
                if name != "returns" and a not in self.returns:
                    raise ValueError(f"{name} has asset {a!r} missing from returns")
                if name == "exchange":
                    continue
                for v in s:
                    if v is None:
                        continue
                    if not _finite(v):
                        raise ValueError(f"{name}[{a!r}] contains a non-finite value")
                    if name == "returns" and v < -1.0:
                        raise ValueError(f"returns[{a!r}] has a return below -100%")
                    if name == "market_cap" and v <= 0.0:
                        raise ValueError(f"market_cap[{a!r}] must be positive or None")

    @property
    def assets(self) -> list[str]:
        return list(self.returns)


# --------------------------------------------------------------------------- engine
def _validate_rebalance(rebalance: str, rebalance_month: int) -> None:
    if rebalance not in ("monthly", "june"):
        raise ValueError(f"rebalance must be 'monthly' or 'june', got {rebalance!r}")
    if not 1 <= rebalance_month <= 12:
        raise ValueError("rebalance_month must be in 1..12")


def _formation_indices(
    dates: Sequence[dt.date], rebalance: str, rebalance_month: int
) -> list[int | None]:
    """Formation index per holding period ``i`` (strictly before ``i``) or ``None``."""
    out: list[int | None] = []
    last: int | None = None
    for i in range(len(dates)):
        if rebalance == "monthly":
            out.append(i - 1 if i >= 1 else None)
        else:
            out.append(last)
            if dates[i].month == rebalance_month:
                last = i
    return out


def _held_return(
    panel: CharacteristicsPanel,
    f: int,
    i: int,
    assets: Sequence[str],
    weighting: str,
) -> float | None:
    num = den = 0.0
    for a in assets:
        r = panel.returns[a][i]
        if r is None:
            continue
        w = 1.0
        if weighting == "value":
            cap = _at(panel.market_cap, a, f)
            if cap is None:  # never: the sorts draw members from assets with a cap at f
                continue
            w = cap
        for k in range(f + 1, i):
            rk = panel.returns[a][k]
            if rk is not None:
                w *= 1.0 + rk
        num += w * r
        den += w
    return num / den if den > 0.0 else None


def _run_sorts(
    panel: CharacteristicsPanel,
    assign,
    labels: Sequence[str],
    weighting: str,
    rebalance: str,
    rebalance_month: int,
) -> tuple[dict[str, Series], dict[str, list[int]]]:
    if weighting not in ("value", "equal"):
        raise ValueError(f"weighting must be 'value' or 'equal', got {weighting!r}")
    _validate_rebalance(rebalance, rebalance_month)
    n = len(panel.dates)
    forms = _formation_indices(panel.dates, rebalance, rebalance_month)
    cache: dict[int, dict[str, list[str]]] = {}
    series: dict[str, Series] = {lab: [None] * n for lab in labels}
    counts: dict[str, list[int]] = {lab: [0] * n for lab in labels}
    for i, f in enumerate(forms):
        if f is None:
            continue
        if f not in cache:
            cache[f] = assign(f)
        for lab in labels:
            members = cache[f].get(lab, [])
            counts[lab][i] = len(members)
            series[lab][i] = _held_return(panel, f, i, members, weighting)
    return series, counts


def _check_characteristic(
    panel: CharacteristicsPanel, characteristic: Mapping[str, Sequence[float | None]]
) -> None:
    """Reject wrong lengths and NaN/inf values (``None`` = missing is allowed)."""
    for a, s in characteristic.items():
        if len(s) != len(panel.dates):
            raise ValueError(f"characteristic[{a!r}] has length {len(s)}")
        for j, v in enumerate(s):
            if v is not None and not _finite(v):
                raise ValueError(f"characteristic[{a!r}][{j}] is not finite ({v!r})")


def _sample(
    panel: CharacteristicsPanel,
    characteristic: Mapping[str, Sequence[float | None]],
    f: int,
    require_positive: bool,
) -> list[tuple[str, float, float, str | None]]:
    rows = []
    for a in panel.returns:
        cap = _at(panel.market_cap, a, f)
        x = _at(characteristic, a, f)
        if cap is None or x is None or cap <= 0.0:
            continue
        if require_positive and x <= 0.0:
            continue
        rows.append((a, cap, x, _at(panel.exchange, a, f)))
    return rows


def _reference(
    rows: list[tuple[str, float, float, str | None]],
    breakpoints: str,
    nyse_label: str,
    date: dt.date,
) -> list[tuple[str, float, float, str | None]]:
    if breakpoints == "all":
        ref = rows
    elif breakpoints == "nyse":
        ref = [r for r in rows if r[3] == nyse_label]
    else:
        raise ValueError(f"breakpoints must be 'nyse' or 'all', got {breakpoints!r}")
    if not ref:
        raise ValueError(f"no {breakpoints} reference assets for breakpoints at {date}")
    return ref


# --------------------------------------------------------------------------- 2x3 sorts
@dataclass(frozen=True)
class TwoByThreeResult:
    """Six size x characteristic portfolios and the derived spreads.

    ``portfolios`` keys: ``S/Low S/Mid S/High B/Low B/Mid B/High`` (S = size <= breakpoint).
    ``smb`` = mean(small three) - mean(big three); ``spread`` = high - low
    = 0.5*(S/High + B/High) - 0.5*(S/Low + B/Low).
    """

    dates: list[dt.date]
    portfolios: dict[str, Series]
    smb: Series
    spread: Series
    counts: dict[str, list[int]]


def two_by_three_spreads(portfolios: Mapping[str, float]) -> tuple[float, float]:
    """``(smb, high_minus_low)`` from the six portfolio returns (Fama-French 2x3 formulas)."""
    missing = [k for k in SIX_PORTFOLIOS if k not in portfolios]
    if missing:
        raise ValueError(f"portfolios is missing {missing}")
    p = portfolios
    smb = (p["S/Low"] + p["S/Mid"] + p["S/High"]) / 3.0 - (
        p["B/Low"] + p["B/Mid"] + p["B/High"]
    ) / 3.0
    spread = 0.5 * (p["S/High"] + p["B/High"]) - 0.5 * (p["S/Low"] + p["B/Low"])
    return smb, spread


def size_sort_factor(
    panel: CharacteristicsPanel,
    characteristic: Mapping[str, Sequence[float | None]],
    *,
    weighting: str = "value",
    breakpoints: str = "nyse",
    rebalance: str = "monthly",
    rebalance_month: int = 6,
    require_positive: bool = False,
    lower: float = 0.3,
    upper: float = 0.7,
    nyse_label: str = "NYSE",
) -> TwoByThreeResult:
    """Independent 2x3 sort on size (median) and ``characteristic`` (30/70 breakpoints).

    ``characteristic[a][j]`` must be known at ``dates[j]``. Breakpoints come from the NYSE
    stocks (``breakpoints='nyse'``, needs ``panel.exchange``) or all stocks of the sample at
    each formation date; size uses the same reference set. ``require_positive`` drops
    non-positive characteristic values (Fama-French drop negative book equity). A stock is
    Small if cap <= size median, Low if x <= lower quantile, High if x > upper quantile.
    ``rebalance='june'`` forms portfolios once per year at ``rebalance_month`` and holds
    them 12 months; ``'monthly'`` re-sorts every period. Causal: see the module docstring.
    """
    if not 0.0 < lower < upper < 1.0:
        raise ValueError("need 0 < lower < upper < 1")
    _check_characteristic(panel, characteristic)

    def assign(f: int) -> dict[str, list[str]]:
        rows = _sample(panel, characteristic, f, require_positive)
        if not rows:
            return {}
        ref = _reference(rows, breakpoints, nyse_label, panel.dates[f])
        size_bp = quantile([r[1] for r in ref], 0.5)
        lo_bp = quantile([r[2] for r in ref], lower)
        hi_bp = quantile([r[2] for r in ref], upper)
        out: dict[str, list[str]] = {k: [] for k in SIX_PORTFOLIOS}
        for a, cap, x, _ in rows:
            s = "S" if cap <= size_bp else "B"
            b = "Low" if x <= lo_bp else ("High" if x > hi_bp else "Mid")
            out[f"{s}/{b}"].append(a)
        return out

    port, counts = _run_sorts(panel, assign, SIX_PORTFOLIOS, weighting, rebalance, rebalance_month)
    n = len(panel.dates)
    smb: Series = [None] * n
    spread: Series = [None] * n
    for i in range(n):
        vals = {k: port[k][i] for k in SIX_PORTFOLIOS}
        if all(v is not None for v in vals.values()):
            smb[i], spread[i] = two_by_three_spreads(vals)  # type: ignore[arg-type]
    return TwoByThreeResult(list(panel.dates), port, smb, spread, counts)


@dataclass(frozen=True)
class FamaFrenchResult:
    """Fama-French factor series (fractions) plus the underlying 2x3 sorts.

    ``factors`` keys: ``HML`` (B/M), ``RMW`` (profitability), ``CMA`` (conservative minus
    aggressive investment), ``SMB_BM``/``SMB_OP``/``SMB_INV`` (size spread of each sort)
    and ``SMB`` (mean of the available size spreads, the five-factor definition).
    """

    dates: list[dt.date]
    factors: dict[str, Series]
    sorts: dict[str, TwoByThreeResult]


def fama_french_factors(
    panel: CharacteristicsPanel,
    *,
    factors: Sequence[str] = ("HML", "RMW", "CMA"),
    rebalance: str = "june",
    breakpoints: str = "nyse",
    weighting: str = "value",
    rebalance_month: int = 6,
    nyse_label: str = "NYSE",
) -> FamaFrenchResult:
    """Fama-French 2x3 factors SMB, HML, RMW, CMA (Fama & French 1993, 2015).

    * HML = 0.5(SH + BH) - 0.5(SL + BL) on book-to-market (non-positive B/M dropped);
    * RMW = 0.5(SR + BR) - 0.5(SW + BW) on operating profitability (high = robust);
    * CMA = 0.5(SC + BC) - 0.5(SA + BA) on investment (low = conservative C);
    * SMB = mean of the small-minus-big spreads of the sorts requested (1/3 each for the
      five-factor SMB; pass ``factors=('HML',)`` for the three-factor SMB).

    Defaults follow the Fama-French library: size median and 30/70 breakpoints from NYSE
    stocks, independent sorts, value weights, annual rebalance in June (book equity of the
    fiscal year ending in t-1 and June-t market equity must be supplied in the panel as of
    June t). Units are simple fractions per period. Causal (see module docstring).
    """
    spec = {
        "HML": ("book_to_market", "SMB_BM", True, 1.0),
        "RMW": ("operating_profitability", "SMB_OP", False, 1.0),
        "CMA": ("investment", "SMB_INV", False, -1.0),
    }
    unknown = [f for f in factors if f not in spec]
    if unknown or not factors or len(set(factors)) != len(factors):
        raise ValueError(f"factors must be a non-empty unique subset of {list(spec)}")
    out: dict[str, Series] = {}
    sorts: dict[str, TwoByThreeResult] = {}
    smbs = []
    for name in factors:
        attr, smb_name, positive, sign = spec[name]
        table = getattr(panel, attr)
        if not table:
            raise ValueError(f"panel.{attr} is empty but {name} was requested")
        res = size_sort_factor(
            panel,
            table,
            weighting=weighting,
            breakpoints=breakpoints,
            rebalance=rebalance,
            rebalance_month=rebalance_month,
            require_positive=positive,
            nyse_label=nyse_label,
        )
        sorts[name] = res
        out[name] = [None if v is None else sign * v for v in res.spread]
        out[smb_name] = res.smb
        smbs.append(res.smb)
    n = len(panel.dates)
    out["SMB"] = [
        None if any(s[i] is None for s in smbs) else _mean([s[i] for s in smbs])  # type: ignore[misc]
        for i in range(n)
    ]
    return FamaFrenchResult(list(panel.dates), out, sorts)


# --------------------------------------------------------------------------- momentum
def momentum_signal(
    returns: Mapping[str, Sequence[float | None]], *, lookback: int = 12, skip: int = 1
) -> dict[str, Series]:
    """Prior-return signal (Jegadeesh-Titman / Carhart "12-2"): compounded return.

    At index ``j`` the signal compounds ``returns[j-lookback+1 .. j-skip]`` (default 12
    months back, skipping the most recent month ``j``: 11 returns, the French ``12_2``
    window for a portfolio held in month ``j+1``). ``None`` unless every return in the
    window exists. Uses data through ``j`` only.
    """
    if lookback < 1 or skip < 0 or lookback <= skip:
        raise ValueError("need lookback >= 1, skip >= 0 and lookback > skip")
    out: dict[str, Series] = {}
    for a, r in returns.items():
        s: Series = [None] * len(r)
        for j in range(lookback - 1, len(r)):
            window = r[j - lookback + 1 : j - skip + 1]
            if any(v is None for v in window):
                continue
            g = 1.0
            for v in window:
                g *= 1.0 + v  # type: ignore[operator]
            s[j] = g - 1.0
        out[a] = s
    return out


def momentum_factor(
    panel: CharacteristicsPanel,
    *,
    lookback: int = 12,
    skip: int = 1,
    weighting: str = "value",
    breakpoints: str = "nyse",
    nyse_label: str = "NYSE",
) -> TwoByThreeResult:
    """Carhart UMD: 2x3 size x prior-return sort, ``spread`` = 0.5(SU+BU) - 0.5(SD+BD).

    Re-sorted every period (monthly data). Winners are the top 30% of prior 12-2 return
    (NYSE breakpoints by default). Causal.
    """
    sig = momentum_signal(panel.returns, lookback=lookback, skip=skip)
    return size_sort_factor(
        panel,
        sig,
        weighting=weighting,
        breakpoints=breakpoints,
        rebalance="monthly",
        nyse_label=nyse_label,
    )


# --------------------------------------------------------------------------- generic sorts
@dataclass(frozen=True)
class SortResult:
    """``n_portfolios`` characteristic-sorted portfolios (index 0 = lowest) and the spread."""

    dates: list[dt.date]
    portfolios: list[Series]
    spread: Series
    counts: list[list[int]]


def long_short_spread(long: Sequence[float | None], short: Sequence[float | None]) -> Series:
    """Elementwise ``long - short`` of two aligned return series (``None`` propagates)."""
    if len(long) != len(short):
        raise ValueError("long and short must have the same length")
    return [None if a is None or b is None else a - b for a, b in zip(long, short, strict=True)]


def characteristic_sort(
    panel: CharacteristicsPanel,
    characteristic: Mapping[str, Sequence[float | None]],
    *,
    n_portfolios: int = 10,
    weighting: str = "value",
    breakpoints: str = "all",
    rebalance: str = "monthly",
    rebalance_month: int = 6,
    nyse_label: str = "NYSE",
) -> SortResult:
    """One-dimensional sort into ``n_portfolios`` (e.g. deciles) with a top-minus-bottom spread.

    Breakpoints are the ``k/n`` quantiles (type 7) of the reference set (all stocks or NYSE
    only) at each formation date; a stock falls in bucket ``#(breakpoints < x)``, so ties
    at a breakpoint go to the lower bucket. ``weighting`` is ``'equal'`` or ``'value'``
    (formation-date market cap). ``characteristic[a][j]`` must be known at ``dates[j]``;
    assets without a characteristic or market cap are excluded. Causal.
    """
    if n_portfolios < 2:
        raise ValueError("n_portfolios must be >= 2")
    _check_characteristic(panel, characteristic)
    labels = [str(k) for k in range(n_portfolios)]

    def assign(f: int) -> dict[str, list[str]]:
        rows = _sample(panel, characteristic, f, False)
        if not rows:
            return {}
        ref = _reference(rows, breakpoints, nyse_label, panel.dates[f])
        vals = [r[2] for r in ref]
        bps = [quantile(vals, k / n_portfolios) for k in range(1, n_portfolios)]
        out: dict[str, list[str]] = {lab: [] for lab in labels}
        for a, _, x, _e in rows:
            out[str(bisect.bisect_left(bps, x))].append(a)
        return out

    port, counts = _run_sorts(panel, assign, labels, weighting, rebalance, rebalance_month)
    series = [port[lab] for lab in labels]
    return SortResult(
        list(panel.dates),
        series,
        long_short_spread(series[-1], series[0]),
        [counts[lab] for lab in labels],
    )


# --------------------------------------------------------------------------- QMJ
def rank_zscore(values: Mapping[str, float | None]) -> dict[str, float | None]:
    """Cross-sectional z-score of ranks (Asness-Frazzini-Pedersen ``z(x)``).

    Ranks ascending (ties share the average rank), ``z = (rank - mean rank) / std of ranks``
    with the population standard deviation; all-equal inputs give zeros. ``None`` stays
    ``None``. Raises ``ValueError`` if no value is available.
    """
    items = [(a, v) for a, v in values.items() if v is not None]
    if not items:
        raise ValueError("values has no available entries")
    for a, v in items:
        if not _finite(v):  # type: ignore[arg-type]
            raise ValueError(f"values[{a!r}] is not finite")
    items.sort(key=lambda kv: kv[1])  # type: ignore[arg-type, return-value]
    ranks: dict[str, float] = {}
    i = 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and items[j + 1][1] == items[i][1]:
            j += 1
        for k in range(i, j + 1):
            ranks[items[k][0]] = (i + j) / 2.0 + 1.0
        i = j + 1
    mu = _mean(list(ranks.values()))
    sd = math.sqrt(_mean([(r - mu) ** 2 for r in ranks.values()]))
    out: dict[str, float | None] = {a: None for a in values}
    for a, r in ranks.items():
        out[a] = 0.0 if sd == 0.0 else (r - mu) / sd
    return out


def _rank_zscore_or_none(values: Mapping[str, float | None]) -> dict[str, float | None]:
    """:func:`rank_zscore`, but an entirely missing cross-section stays all-``None``."""
    if all(v is None for v in values.values()):
        return dict(values)
    return rank_zscore(values)


def quality_score(
    components: Mapping[str, Mapping[str, float | None]],
    groups: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, float | None]:
    """QMJ-style composite of user-supplied quality components at one date.

    ``components[name][asset]`` are higher-is-better measures (sign them first: e.g. use
    negative beta/leverage/volatility for safety). Per AFP (2019): each component is
    z-scored on ranks; the z's of a group (profitability, growth, safety, payout, ...;
    ``groups`` maps group name -> component names, default one group per component) are
    averaged over the available ones and z-scored again; the quality score is the z of the
    sum of group z's. An asset needs at least one measure per group, else ``None``.
    Uses only the cross-section passed in.
    """
    if not components:
        raise ValueError("components must be non-empty")
    if groups is None:
        groups = {k: [k] for k in components}
    z = {name: _rank_zscore_or_none(c) for name, c in components.items()}
    assets = list(next(iter(components.values())))
    for name, c in components.items():
        if list(c) != assets and set(c) != set(assets):
            raise ValueError(f"components[{name!r}] has a different asset set")
    group_z: list[dict[str, float | None]] = []
    for g, members in groups.items():
        if not members:
            raise ValueError(f"group {g!r} is empty")
        unknown = [m for m in members if m not in components]
        if unknown:
            raise ValueError(f"group {g!r} references unknown components {unknown}")
        raw: dict[str, float | None] = {}
        for a in assets:
            avail = [z[m][a] for m in members if z[m][a] is not None]
            raw[a] = _mean(avail) if avail else None  # type: ignore[arg-type]
        group_z.append(_rank_zscore_or_none(raw))
    total: dict[str, float | None] = {}
    for a in assets:
        parts = [gz[a] for gz in group_z]
        total[a] = None if any(p is None for p in parts) else math.fsum(parts)  # type: ignore[arg-type]
    return _rank_zscore_or_none(total)


def quality_series(
    components: Mapping[str, Mapping[str, Sequence[float | None]]],
    groups: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Series]:
    """Apply :func:`quality_score` at every date; ``components[name][asset][j]``.

    Dates with no data, or where no asset has every group, give ``None`` scores; invalid
    input (non-finite values, unknown groups) raises ``ValueError``. Each date uses its own
    cross-section only (causal if the inputs are point-in-time).
    """
    if not components:
        raise ValueError("components must be non-empty")
    first = next(iter(components.values()))
    assets = list(first)
    n = len(next(iter(first.values())))
    out: dict[str, Series] = {a: [None] * n for a in assets}
    for j in range(n):
        slice_j = {name: {a: c[a][j] for a in assets} for name, c in components.items()}
        if all(v is None for c in slice_j.values() for v in c.values()):
            continue
        sc = quality_score(slice_j, groups)
        for a in assets:
            out[a][j] = sc[a]
    return out


def qmj_factor(
    panel: CharacteristicsPanel,
    quality: Mapping[str, Sequence[float | None]],
    **kwargs,
) -> TwoByThreeResult:
    """QMJ: 2x3 size x quality sort, ``spread`` = 0.5(SQ+BQ) - 0.5(SJ+BJ) (quality - junk).

    ``quality`` from :func:`quality_series`; keyword arguments go to
    :func:`size_sort_factor` (defaults: NYSE breakpoints, value weights, monthly rebalance).
    """
    return size_sort_factor(panel, quality, **kwargs)


# --------------------------------------------------------------------------- BAB
def ts_beta(sigma_asset: float, sigma_market: float, rho: float) -> float:
    """Time-series beta ``rho * sigma_i / sigma_m`` (Frazzini-Pedersen Eq. 14)."""
    if sigma_asset <= 0.0 or sigma_market <= 0.0:
        raise ValueError("sigma_asset and sigma_market must be positive")
    if not -1.0 <= rho <= 1.0:
        raise ValueError("rho must be in [-1, 1]")
    return rho * sigma_asset / sigma_market


def shrunk_beta(beta_ts: float, shrinkage: float = 0.6, prior_beta: float = 1.0) -> float:
    """``w * beta_ts + (1 - w) * prior`` (Frazzini-Pedersen Eq. 15; w = 0.6, prior = 1)."""
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0, 1]")
    return shrinkage * beta_ts + (1.0 - shrinkage) * prior_beta


def _log_returns(
    r: Sequence[float | None], name: str, start: int = 0, t: int | None = None
) -> Series:
    """Log returns of ``r[start:t+1]`` padded with ``None`` before ``start``."""
    out: Series = [None] * start
    for v in r[start : None if t is None else t + 1]:
        if v is None:
            out.append(None)
            continue
        if not _finite(v) or v <= -1.0:
            raise ValueError(f"{name} contains a return <= -100% or a non-finite value")
        out.append(math.log1p(v))
    return out


def _stdev(xs: Sequence[float]) -> float:
    m = _mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    mx, my = _mean(x), _mean(y)
    sxx = math.fsum((a - mx) ** 2 for a in x)
    syy = math.fsum((b - my) ** 2 for b in y)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def _overlap_sums(lr: Sequence[float | None], lo: int, t: int, h: int) -> Series:
    """h-day overlapping sums ending at k in [lo+h-1, t]; ``None`` if any day missing."""
    out: Series = [None] * (t + 1)
    for k in range(lo + h - 1, t + 1):
        w = lr[k - h + 1 : k + 1]
        if all(v is not None for v in w):
            out[k] = math.fsum(w)  # type: ignore[arg-type]
    return out


def _check_beta_params(
    vol_window: int, corr_window: int, min_vol_obs: int, min_corr_obs: int, h: int
) -> None:
    if vol_window < 2 or corr_window < 2 or h < 1:
        raise ValueError("vol_window, corr_window must be >= 2 and corr_horizon >= 1")
    if not 2 <= min_vol_obs <= vol_window:
        raise ValueError("min_vol_obs must be in [2, vol_window]")
    if not 3 <= min_corr_obs <= corr_window - h + 1:
        raise ValueError("min_corr_obs must be in [3, corr_window - corr_horizon + 1]")


def bab_betas(
    returns: Mapping[str, Sequence[float | None]],
    market: Sequence[float | None],
    t: int,
    *,
    vol_window: int = 252,
    corr_window: int = 1260,
    min_vol_obs: int = 120,
    min_corr_obs: int = 750,
    corr_horizon: int = 3,
    shrinkage: float = 0.6,
    prior_beta: float = 1.0,
) -> dict[str, float | None]:
    """Ex-ante shrunk betas at index ``t`` (Frazzini & Pedersen 2014, Eqs. 14-15).

    ``returns`` and ``market`` are *daily simple (excess) returns* on one index; log
    returns are taken internally. Volatilities: sample std of the last ``vol_window`` daily
    log returns (>= ``min_vol_obs`` required) for the asset and the market separately.
    Correlation: Pearson correlation of overlapping ``corr_horizon``-day (default 3) log
    returns over the last ``corr_window`` days (default 5 years), needing at least
    ``min_corr_obs`` valid overlapping observations of both series. ``beta_ts = rho *
    sigma_i / sigma_m``; ``beta = shrinkage * beta_ts + (1 - shrinkage) * prior_beta``.
    Uses data through ``t`` only (causal); ``None`` for assets with insufficient data. The
    defaults are the paper's daily settings; pass 12/36-month-style parameters for monthly
    data.
    """
    _check_beta_params(vol_window, corr_window, min_vol_obs, min_corr_obs, corr_horizon)
    if not 0 <= t < len(market):
        raise ValueError("t must index market")
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0, 1]")
    vlo = max(0, t - vol_window + 1)
    clo = max(0, t - corr_window + 1)
    lm = _log_returns(market, "market", min(vlo, clo), t)
    mvol = [v for v in lm[vlo:] if v is not None]
    if len(mvol) < min_vol_obs:
        return {a: None for a in returns}
    sigma_m = _stdev(mvol)
    m3 = _overlap_sums(lm, clo, t, corr_horizon)
    out: dict[str, float | None] = {}
    for a, r in returns.items():
        if len(r) <= t:
            raise ValueError(f"returns[{a!r}] is shorter than t + 1")
        la = _log_returns(r, f"returns[{a!r}]", min(vlo, clo), t)
        avol = [v for v in la[vlo:] if v is not None]
        if len(avol) < min_vol_obs or sigma_m <= 0.0:
            out[a] = None
            continue
        sigma_i = _stdev(avol)
        a3 = _overlap_sums(la, clo, t, corr_horizon)
        pairs = [(x, y) for x, y in zip(a3, m3, strict=True) if x is not None and y is not None]
        if len(pairs) < min_corr_obs or sigma_i <= 0.0:
            out[a] = None
            continue
        rho = _pearson([p[0] for p in pairs], [p[1] for p in pairs])
        if rho is None:
            out[a] = None
            continue
        out[a] = shrunk_beta(rho * sigma_i / sigma_m, shrinkage, prior_beta)
    return out


@dataclass(frozen=True)
class BABPortfolio:
    """BAB portfolio at one formation date (Frazzini-Pedersen Eqs. 16-17).

    ``low_weights``/``high_weights`` are the rank weights (each sums to 1);
    ``beta_low``/``beta_high`` their weighted betas; ``long`` = low_weights / beta_low and
    ``short`` = high_weights / beta_high are the levered legs of the self-financing factor
    (long ``1/beta_low`` of the low-beta portfolio, short ``1/beta_high`` of the high-beta
    one, financed at the risk-free rate). ``ex_ante_beta`` = sum(long*beta) - sum(short*beta)
    is zero by construction.
    """

    low_weights: dict[str, float]
    high_weights: dict[str, float]
    beta_low: float
    beta_high: float
    long: dict[str, float]
    short: dict[str, float]
    ex_ante_beta: float


def bab_portfolio(betas: Mapping[str, float | None]) -> BABPortfolio:
    """Rank-weighted BAB legs from the cross-section of ex-ante betas (Eq. 16).

    ``z`` = rank of beta (ascending, ties share the average rank), ``k = 2 / sum|z - zbar|``,
    ``w_H = k (z - zbar)+``, ``w_L = k (z - zbar)-`` so each leg sums to 1. Raises
    ``ValueError`` if fewer than two distinct betas exist or a leg has a non-positive beta
    (the 1/beta leverage would be undefined).
    """
    avail = {a: b for a, b in betas.items() if b is not None}
    for a, b in avail.items():
        if not _finite(b):  # type: ignore[arg-type]
            raise ValueError(f"betas[{a!r}] is not finite")
    if len(avail) < 2:
        raise ValueError("need at least two assets with betas")
    ranks = rank_average(avail)
    zbar = _mean(list(ranks.values()))
    dev = {a: ranks[a] - zbar for a in avail}
    total = math.fsum(abs(d) for d in dev.values())
    if total == 0.0:
        raise ValueError("betas must not all be tied")
    k = 2.0 / total
    low = {a: k * -d for a, d in dev.items() if d < 0.0}
    high = {a: k * d for a, d in dev.items() if d > 0.0}
    beta_low = math.fsum(w * avail[a] for a, w in low.items())  # type: ignore[operator]
    beta_high = math.fsum(w * avail[a] for a, w in high.items())  # type: ignore[operator]
    if beta_low <= 0.0 or beta_high <= 0.0:
        raise ValueError("beta_low and beta_high must be positive")
    long = {a: w / beta_low for a, w in low.items()}
    short = {a: w / beta_high for a, w in high.items()}
    ex_ante = math.fsum(w * avail[a] for a, w in long.items()) - math.fsum(  # type: ignore[operator]
        w * avail[a]
        for a, w in short.items()  # type: ignore[operator]
    )
    return BABPortfolio(low, high, beta_low, beta_high, long, short, ex_ante)


def rank_average(values: Mapping[str, float]) -> dict[str, float]:
    """Ascending ranks 1..n, ties share the average rank."""
    items = sorted(values.items(), key=lambda kv: kv[1])
    ranks: dict[str, float] = {}
    i = 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and items[j + 1][1] == items[i][1]:
            j += 1
        for k in range(i, j + 1):
            ranks[items[k][0]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def month_end_indices(dates: Sequence[dt.date]) -> list[int]:
    """Indices of the last listed date of each calendar month (the final date included)."""
    out = []
    for i, d in enumerate(dates):
        if i == len(dates) - 1 or (dates[i + 1].year, dates[i + 1].month) != (d.year, d.month):
            out.append(i)
    return out


@dataclass(frozen=True)
class BABResult:
    """BAB factor per holding period (formation ``formation_dates[m]`` close to
    ``period_end_dates[m]`` close). Entries are ``None`` where the cross-section was too
    thin or degenerate. ``factor`` = ``(r_L - rf)/beta_L - (r_H - rf)/beta_H``."""

    formation_dates: list[dt.date]
    period_end_dates: list[dt.date]
    factor: Series
    long_return: Series
    short_return: Series
    beta_low: Series
    beta_high: Series
    ex_ante_beta: Series
    n_assets: list[int]
    portfolios: list[BABPortfolio | None]


def bab_factor(
    dates: Sequence[dt.date],
    returns: Mapping[str, Sequence[float | None]],
    market: Sequence[float | None],
    risk_free: Sequence[float] | None = None,
    *,
    rebalance_indices: Sequence[int] | None = None,
    min_assets: int = 2,
    vol_window: int = 252,
    corr_window: int = 1260,
    min_vol_obs: int = 120,
    min_corr_obs: int = 750,
    corr_horizon: int = 3,
    shrinkage: float = 0.6,
    prior_beta: float = 1.0,
) -> BABResult:
    """Betting-against-beta factor (Frazzini & Pedersen 2014) from daily returns.

    At each rebalance index (default: last trading day of every calendar month) betas are
    estimated from data through that day (:func:`bab_betas`), rank-weighted
    (:func:`bab_portfolio`) and held buy-and-hold until the next rebalance. Per period:

        r_L = sum w_L R_j,  r_H = sum w_H R_j  (R_j = compounded asset return over the period)
        BAB = (r_L - R_f)/beta_L - (r_H - R_f)/beta_H

    ``risk_free`` is the daily simple risk-free rate (default 0); pass excess-return series
    consistently if ``returns`` are already excess (then leave ``risk_free`` unset). A
    ``None`` daily asset return counts as 0 within the holding period (supplier must
    include delisting returns). Periods with fewer than ``min_assets`` valid betas, tied
    betas or a non-positive leg beta are ``None``. The final index only closes the last
    period. If the last date is not a true month-end the last period is partial.
    """
    n = len(dates)
    if len(market) != n or any(len(r) != n for r in returns.values()):
        raise ValueError("returns and market must be aligned with dates")
    if risk_free is not None and len(risk_free) != n:
        raise ValueError("risk_free must be aligned with dates")
    if min_assets < 2:
        raise ValueError("min_assets must be >= 2")
    idx = list(rebalance_indices) if rebalance_indices is not None else month_end_indices(dates)
    if (
        len(idx) < 2
        or any(b <= a for a, b in zip(idx, idx[1:], strict=False))
        or idx[0] < 0
        or idx[-1] >= n
    ):
        raise ValueError("rebalance_indices must be >= 2 strictly increasing valid indices")
    kw = {
        "vol_window": vol_window,
        "corr_window": corr_window,
        "min_vol_obs": min_vol_obs,
        "min_corr_obs": min_corr_obs,
        "corr_horizon": corr_horizon,
        "shrinkage": shrinkage,
        "prior_beta": prior_beta,
    }
    m = len(idx) - 1
    res = BABResult(
        [dates[i] for i in idx[:-1]],
        [dates[i] for i in idx[1:]],
        [None] * m,
        [None] * m,
        [None] * m,
        [None] * m,
        [None] * m,
        [None] * m,
        [0] * m,
        [None] * m,
    )
    for p in range(m):
        t0, t1 = idx[p], idx[p + 1]
        betas = bab_betas(returns, market, t0, **kw)  # type: ignore[arg-type]
        res.n_assets[p] = sum(b is not None for b in betas.values())
        if res.n_assets[p] < min_assets:
            continue
        try:
            port = bab_portfolio(betas)
        except ValueError:
            continue
        period: dict[str, float] = {}
        for a in set(port.low_weights) | set(port.high_weights):
            g = 1.0
            for v in returns[a][t0 + 1 : t1 + 1]:
                g *= 1.0 + (0.0 if v is None else v)
            period[a] = g - 1.0
        rf = 0.0
        if risk_free is not None:
            g = 1.0
            for v in risk_free[t0 + 1 : t1 + 1]:
                g *= 1.0 + v
            rf = g - 1.0
        r_l = math.fsum(w * period[a] for a, w in port.low_weights.items())
        r_h = math.fsum(w * period[a] for a, w in port.high_weights.items())
        res.factor[p] = (r_l - rf) / port.beta_low - (r_h - rf) / port.beta_high
        res.long_return[p] = r_l
        res.short_return[p] = r_h
        res.beta_low[p] = port.beta_low
        res.beta_high[p] = port.beta_high
        res.ex_ante_beta[p] = port.ex_ante_beta
        res.portfolios[p] = port
    return res
