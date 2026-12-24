"""Global-markets data layer for a fund: FX translation, calendar alignment, continuous futures,
a seeded synthetic multi-asset universe and a Kenneth French Data Library parser.

Conventions: a *panel* is ``dict[str, list[float | None]]`` over one shared ``timestamps`` list of
daily close stamps, 22:00 UTC of each date (:func:`day_ns`; the bar close stamp used by
:class:`~vietquant.data.bars.MarketData`); ``None`` = no observation.  Returns are simple periodic
returns; the first element of a return series is ``None``.

(a) **FX translation.**  With ``fx`` = units of *base* currency per one unit of *local* currency,
``P_base = P_local * fx`` and hence, exactly,

    (1 + r_base) = (1 + r_local) * (1 + r_fx)           [identity; no log approximation]
    r_base = r_local + r_fx + r_local * r_fx             [the cross term is not zero]

(b) **Calendar alignment.**  Equities and futures trade on a 5-day calendar, crypto on a 7-day
one.  :func:`align_series` forward-fills a series onto a timeline with an explicit
:class:`FillPolicy` (maximum staleness in calendar days) and returns a ``stale`` flag per value;
fills use the past only.  A stale value is *not* an observation: :func:`panel_returns` returns
``None`` on stale days and the multi-day return over the gap on the next real observation.
:func:`compound_to_timeline` compounds a finer calendar's returns onto a coarser timeline.

(c) **Continuous futures** are stitched by :func:`vietquant.data.continuous.continuous_series`;
:func:`quarterly_expiry` gives CME last trading days in exchange business days (weekdays on which
the NYSE is open, so Good Friday and Juneteenth are skipped) for equity-index (third Friday),
FX (second business day before the third Wednesday) and Treasury (ZN/ZB: seventh business day
preceding the last business day of the month; ZF/ZT: the last business day) quarterly cycles.
:func:`first_position_day` gives the start of a Treasury contract's delivery period, and
:func:`continuous_front` rolls a Treasury contract before it.  An exchange's ad hoc change to a
date is not known here: pass ``ContractSeries(expiry=...)`` for it.

(d) **Synthetic global universe** (:func:`synthetic_global_universe`): a five-factor model
(equity, rates, commodity, USD weakness, crypto) with product-specific loadings, a two-state Markov
regime (calm / stress: volatility multiplied, loadings shifted towards risk-off, negative equity
drift) normalised so the *unconditional* volatility equals the target, futures carry, FX rate
differentials and crypto funding.  Targets are annual volatilities (252 days; 365 for crypto
perps).  The annualised carry ``(S - F) / S`` of a back-adjusted futures series is earned in its
price (Koijen, Moskowitz, Pedersen, Vrugt 2018, J. Financial Economics 127(2)); FX spot and perps
earn their carry/funding as cash flows outside the price.

(e) **Kenneth French Data Library** CSV parser (:func:`parse_french_csv`) and an optional
downloader (:func:`download_french`).  The data are copyrighted by Kenneth R. French and must not
be redistributed; they are *not* shipped here and tests use a synthetic file in the same layout.
The library moved from CRSP's legacy (SIZ/FIZ) files to CRSP's Flat File Format 2.0 (CIZ) around
the January 2025 update: monthly returns became compounded daily returns, so history differs
slightly from pre-2025 downloads.  Pin the download date when you reproduce results.  Source:
https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html.
"""

from __future__ import annotations

import calendar as _calendar
import io
import math
import random
import re
import urllib.request
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Decimal
from pathlib import Path
from typing import TYPE_CHECKING

from vietquant.backtest.financing import FundingSchedule
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.continuous import (
    ContinuousSeries,
    ContractBar,
    ContractSeries,
    continuous_series,
)
from vietquant.fund import universe as _universe
from vietquant.markets.base import MarketRules
from vietquant.markets.futures import (
    contract_symbol,
    parse_contract_symbol,
    third_friday,
)
from vietquant.markets.holidays import WEDNESDAY, nth_weekday
from vietquant.markets.us import is_nyse_holiday

if TYPE_CHECKING:
    from vietquant.backtest.config import BacktestConfig

Panel = dict[str, list[float | None]]
D = Decimal


#: The one daily clock of the module's bars: 22:00 UTC.  It is at or after the close of every
#: catalogue venue (NYSE 16:00 New York = 20:00/21:00 UTC, CME Globex 16:00 Chicago = 21:00/22:00
#: UTC, the 17:00 New York FX roll = 21:00/22:00 UTC, whichever side of DST) and inside the same
#: calendar date in New York, Chicago and UTC, so the bar engine dates each member's bar on its
#: own trading date (a 00:00 UTC stamp put every New York and Chicago bar on the previous day).
#: The perps' synthetic day ends at the same instant.  A venue east of UTC+2 would need another
#: clock; the catalogue has none.
CLOSE_UTC = time(22, 0)


def day_ns(day: date) -> int:
    """The bar stamp of ``day``: :data:`CLOSE_UTC` (22:00 UTC) of that date, in nanoseconds."""
    return to_ns(datetime.combine(day, CLOSE_UTC, tzinfo=UTC))


# ---------------------------------------------------------------- (a) FX translation


def simple_returns(prices: Sequence[float | None]) -> list[float | None]:
    """``p[t] / p[t-1] - 1``; ``None`` at index 0 and wherever either price is ``None``."""
    out: list[float | None] = [None]
    for prev, cur in zip(prices, prices[1:], strict=False):
        out.append(None if prev is None or cur is None else cur / prev - 1.0)
    return out if prices else []


def to_base_prices(local: Sequence[float | None], fx: Sequence[float | None]) -> list[float | None]:
    """``local * fx`` with ``fx`` in base currency per unit of local currency."""
    if len(local) != len(fx):
        raise ValueError("local and fx must have the same length")
    return [None if p is None or f is None else p * f for p, f in zip(local, fx, strict=True)]


def to_base_returns(
    r_local: Sequence[float | None], r_fx: Sequence[float | None]
) -> list[float | None]:
    """``(1 + r_local)(1 + r_fx) - 1`` where ``r_fx`` is the return of the base value of one
    local unit (``fx`` in base per local).  Exact; ``None`` propagates."""
    if len(r_local) != len(r_fx):
        raise ValueError("r_local and r_fx must have the same length")
    return [
        None if a is None or b is None else (1.0 + a) * (1.0 + b) - 1.0
        for a, b in zip(r_local, r_fx, strict=True)
    ]


def local_returns_from_base(
    r_base: Sequence[float | None], r_fx: Sequence[float | None]
) -> list[float | None]:
    """Inverse of :func:`to_base_returns`: ``(1 + r_base) / (1 + r_fx) - 1``."""
    if len(r_base) != len(r_fx):
        raise ValueError("r_base and r_fx must have the same length")
    out: list[float | None] = []
    for a, b in zip(r_base, r_fx, strict=True):
        if a is not None and b is not None and 1.0 + b <= 0.0:
            raise ValueError("r_fx must be greater than -1")
        out.append(None if a is None or b is None else (1.0 + a) / (1.0 + b) - 1.0)
    return out


def base_per_local(
    quotes: Sequence[float | None], pair: str, local: str, base: str
) -> list[float | None]:
    """Convert a market pair quote series into *base per one local unit*.

    ``pair`` is ``"EURUSD"``-style (base currency first, quote second: price = quote units per
    one base unit).  ``local="EUR", base="USD"`` on EURUSD returns the quotes; ``local="JPY",
    base="USD"`` on USDJPY returns ``1 / quote``."""
    cleaned = pair.strip().upper().replace("/", "")
    if len(cleaned) != 6 or not cleaned.isalpha():
        raise ValueError(f"pair {pair!r} must be two 3-letter currency codes")
    p_base, p_quote = cleaned[:3], cleaned[3:]
    loc, bas = local.upper(), base.upper()
    if (p_base, p_quote) == (loc, bas):
        return list(quotes)
    if (p_base, p_quote) == (bas, loc):
        out: list[float | None] = []
        for q in quotes:
            if q is not None and not q > 0:
                raise ValueError("quotes must be positive")
            out.append(None if q is None else 1.0 / q)
        return out
    raise ValueError(f"pair {pair!r} does not connect {local} and {base}")


def fx_identity_error(local_prices: Sequence[float | None], fx: Sequence[float | None]) -> float:
    """Largest ``|(1 + r_base) - (1 + r_local)(1 + r_fx)|`` over the series, where ``r_base`` is
    computed from the translated prices.  Zero up to floating rounding (about 1e-16)."""
    base = to_base_prices(local_prices, fx)
    r_b, r_l, r_f = simple_returns(base), simple_returns(local_prices), simple_returns(fx)
    worst = 0.0
    for b, loc, f in zip(r_b, r_l, r_f, strict=True):
        if b is None or loc is None or f is None:
            continue
        worst = max(worst, abs((1.0 + b) - (1.0 + loc) * (1.0 + f)))
    return worst


# ---------------------------------------------------------------- (b) calendar alignment


@dataclass(frozen=True, slots=True)
class FillPolicy:
    """Forward-fill at most ``max_staleness_days`` calendar days after the last real observation
    (0 = never fill).  3 covers Friday -> Monday; 4 also a Monday holiday."""

    max_staleness_days: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_staleness_days, bool)
            or not isinstance(self.max_staleness_days, int)
            or self.max_staleness_days < 0
        ):
            raise ValueError("max_staleness_days must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class AlignedPanel:
    """``values`` on ``timestamps``; ``stale[k][i]`` is True where the value is a forward fill;
    ``age_days[k][i]`` = calendar days since the last real observation (0 on observed days,
    ``None`` before the first observation)."""

    timestamps: tuple[int, ...]
    values: Panel
    stale: dict[str, list[bool]]
    age_days: dict[str, list[int | None]]


def align_series(
    series: Mapping[str, tuple[Sequence[int], Sequence[float | None]]],
    policy: FillPolicy,
    timeline: Sequence[int] | None = None,
) -> AlignedPanel:
    """Align ``name -> (timestamps, values)`` onto ``timeline`` (default: the union of all
    stamps), forward-filling per ``policy``.  Causal: value at ``t`` uses stamps ``<= t`` only.
    Observations before the series' first stamp stay ``None``; a ``None`` input value is a
    missing observation (it is filled like a gap)."""
    stamps = (
        sorted({t for ts, _ in series.values() for t in ts}) if timeline is None else list(timeline)
    )
    if any(b <= a for a, b in zip(stamps, stamps[1:], strict=False)):
        raise ValueError("timeline must be strictly increasing")
    limit = policy.max_staleness_days
    values: Panel = {}
    stale: dict[str, list[bool]] = {}
    ages: dict[str, list[int | None]] = {}
    for name, (ts, vals) in series.items():
        if len(ts) != len(vals):
            raise ValueError(f"{name}: timestamps and values differ in length")
        if any(b <= a for a, b in zip(ts, ts[1:], strict=False)):
            raise ValueError(f"{name}: timestamps must be strictly increasing")
        out: list[float | None] = []
        flags: list[bool] = []
        age_out: list[int | None] = []
        j = 0
        last_t: int | None = None
        last_v: float | None = None
        for t in stamps:
            while j < len(ts) and ts[j] <= t:
                if vals[j] is not None:
                    last_t, last_v = ts[j], vals[j]
                j += 1
            if last_t is None:
                out.append(None)
                flags.append(False)
                age_out.append(None)
                continue
            age = (t - last_t) // NS_PER_DAY
            age_out.append(age)
            if age == 0:
                out.append(last_v)
                flags.append(False)
            elif age <= limit:
                out.append(last_v)
                flags.append(True)
            else:
                out.append(None)
                flags.append(False)
        values[name] = out
        stale[name] = flags
        ages[name] = age_out
    return AlignedPanel(tuple(stamps), values, stale, ages)


def panel_returns(panel: AlignedPanel) -> Panel:
    """Simple returns of aligned *prices* that never treat a fill as an observation: ``None`` on
    stale or missing days; on a real observation the return over the gap since the previous real
    observation (so no return is lost and none is invented)."""
    out: Panel = {}
    for name, vals in panel.values.items():
        flags = panel.stale[name]
        last: float | None = None
        rets: list[float | None] = []
        for v, is_stale in zip(vals, flags, strict=True):
            if v is None or is_stale:
                rets.append(None)
                continue
            rets.append(None if last is None else v / last - 1.0)
            last = v
        out[name] = rets
    return out


def compound_to_timeline(
    timestamps: Sequence[int], returns: Sequence[float | None], timeline: Sequence[int]
) -> list[float | None]:
    """Compound a finer calendar's returns onto the coarser ``timeline`` (e.g. a 7-day crypto
    series onto weekdays): the value at ``timeline[k]`` is the product of ``1 + r`` over stamps in
    ``(timeline[k-1], timeline[k]]`` minus one; ``None`` if that window has no observation or the
    first timeline stamp (no earlier boundary).  Missing returns inside a window void it."""
    if len(timestamps) != len(returns):
        raise ValueError("timestamps and returns must have the same length")
    if not timeline:
        return []
    out: list[float | None] = [None]
    j = 0
    while j < len(timestamps) and timestamps[j] <= timeline[0]:
        j += 1
    for hi in timeline[1:]:  # , timeline[1:], strict=False):
        acc, count, bad = 1.0, 0, False
        while j < len(timestamps) and timestamps[j] <= hi:
            r = returns[j]
            if r is None:
                bad = True
            else:
                acc *= 1.0 + r
                count += 1
            j += 1
        out.append(None if bad or count == 0 else acc - 1.0)
    return out


# ---------------------------------------------------------------- (c) continuous futures


def _business_day(day: date) -> bool:
    """An exchange business day: a weekday on which the NYSE is open (Good Friday, Juneteenth and
    the other NYSE holidays are not business days for CME equity-index and Treasury futures)."""
    return day.weekday() < 5 and not is_nyse_holiday(day)


def _shift_business_days(day: date, n: int) -> date:
    """``n`` business-day steps (negative = earlier), skipping weekends and NYSE holidays."""
    step = 1 if n > 0 else -1
    for _ in range(abs(n)):
        day += timedelta(days=step)
        while not _business_day(day):
            day += timedelta(days=step)
    return day


def _business_day_on_or_before(day: date) -> date:
    while not _business_day(day):
        day -= timedelta(days=1)
    return day


#: Treasury roots whose last trading day is the last business day of the contract month (CBOT
#: rulebook chapters 20 and 21); the other Treasury roots stop seven business days before it.
_LAST_BUSINESS_DAY_ROOTS = frozenset({"ZF", "ZT"})


def quarterly_expiry(root: str, year: int, month: int) -> date:
    """Last trading day of a CME quarterly contract, counted in exchange business days (weekdays
    on which the NYSE is open):

    * equity index (ES NQ RTY YM): third Friday of the month, or the business day before when
      it is a holiday (ESM6 stops on Thursday 2026-06-18 because 19 June is Juneteenth; ESH8 on
      2008-03-20, before Good Friday: CME advisory Q2008-056);
    * FX (6E 6J 6B 6A 6C): second business day before the third Wednesday of the month;
    * Treasuries: ZN and ZB the seventh business day preceding the last business day of the
      month; ZF and ZT the last business day of the month.

    Other sectors raise ``ValueError``.  Use ``ContractSeries(expiry=...)`` for other products
    or for an exchange's ad hoc change."""
    spec = _universe.future_spec(root)
    if not 1 <= month <= 12:
        raise ValueError("month must be 1..12")
    if spec.sector == "equity_index":
        return _business_day_on_or_before(third_friday(year, month))
    if spec.sector == "fx":
        return _shift_business_days(nth_weekday(year, month, WEDNESDAY, 3), -2)
    if spec.sector == "rates":
        last = _business_day_on_or_before(date(year, month, _calendar.monthrange(year, month)[1]))
        return last if spec.root in _LAST_BUSINESS_DAY_ROOTS else _shift_business_days(last, -7)
    raise ValueError(f"no expiry rule for sector {spec.sector!r}; pass expiry explicitly")


def first_position_day(root: str, year: int, month: int) -> date | None:
    """First day a short may declare its intention to deliver on a physically delivered CME
    contract, or ``None`` when the contract has no delivery period before its last trading day.

    Treasury futures (ZN ZB ZF ZT): the second business day before the first business day of the
    delivery month (CME, *The Treasury Futures Delivery Process*); a long still open at the close
    of that day can be assigned delivery, so :func:`continuous_front` leaves the contract before
    it.  Equity-index futures settle in cash and FX futures deliver after their last trading day:
    ``None``."""
    spec = _universe.future_spec(root)
    if not 1 <= month <= 12:
        raise ValueError("month must be 1..12")
    if spec.sector != "rates":
        return None
    first = date(year, month, 1)
    while not _business_day(first):
        first += timedelta(days=1)
    return _shift_business_days(first, -2)


def quarterly_contracts(root: str, first_year: int, last_year: int) -> list[tuple[str, date]]:
    """``(symbol, expiry)`` for the H/M/U/Z cycle (months of the root's spec), e.g. ``("ESZ6",
    date(2026, 12, 18))``, symbols with one-digit years."""
    spec = _universe.future_spec(root)
    return [
        (contract_symbol(spec.root, y, m), quarterly_expiry(spec.root, y, m))
        for y in range(first_year, last_year + 1)
        for m in spec.months
    ]


def make_contract_series(
    symbol: str, bars: Iterable[ContractBar], *, decade: int = 2020
) -> ContractSeries:
    """A :class:`ContractSeries` for a Globex symbol such as ``"ESZ6"`` with its expiry from
    :func:`quarterly_expiry`."""
    root, year, month = parse_contract_symbol(symbol, decade=decade)
    return ContractSeries(symbol, quarterly_expiry(root, year, month), tuple(bars))


def continuous_front(
    contracts: Iterable[ContractSeries],
    *,
    roll: str = "expiry",
    days_before: int = 1,
    adjust: str = "difference",
) -> ContinuousSeries:
    """Stitch contracts with :func:`vietquant.data.continuous.continuous_series` (see its roll
    and adjustment rules).  ``adjust="difference"`` gives the PnL-faithful series for a
    multiplier book; ``"ratio"`` the percentage-faithful one.

    A contract named with the CME symbol of a physically delivered root (``"ZNH4"``) is never
    held into its delivery period: the stitch ends it on the business day before its
    :func:`first_position_day` (the last close a long may hold without being assigned
    delivery), so the ``"expiry"`` rule rolls ``days_before`` sessions before that day and the
    volume and open-interest rules roll by it.  ZNH4 (first position day 2024-02-28) is left by
    2024-02-27 instead of near its last trading day, 2024-03-19.  Other symbols keep their
    ``expiry``."""
    return continuous_series(
        [_before_delivery(c) for c in contracts],
        roll=roll,
        days_before=days_before,
        adjust=adjust,
    )


def _before_delivery(contract: ContractSeries) -> ContractSeries:
    """``contract`` ending on the business day before its first position day, when it has one
    before its expiry (CME symbols of physically delivered roots); else ``contract`` itself."""
    try:
        root, _, month = parse_contract_symbol(contract.symbol)
        first = first_position_day(root, contract.expiry.year, month)
    except ValueError:  # not a CME symbol of a catalogued root: no delivery calendar known
        return contract
    if first is None or first > contract.expiry:
        return contract
    return replace(contract, expiry=_shift_business_days(first, -1))


def continuous_to_bars(series: ContinuousSeries, symbol: str) -> list[Bar]:
    """Engine bars (:func:`day_ns` stamps) of a stitched series.  Signed prices are not
    supported: ``Bar`` refuses a price at or below zero, which ``adjust="difference"`` can give
    far from the live contract; stitch such a chain with ``adjust="ratio"``."""
    return [
        Bar(symbol, day_ns(r.day), r.open, r.high, r.low, r.close, r.volume) for r in series.rows
    ]


def _snap(value: float, tick: Decimal, rounding: str = ROUND_HALF_EVEN) -> Decimal:
    steps = (D(value) / tick).to_integral_value(rounding=rounding)
    return max(steps, D(1)) * tick


def synthetic_contract_chain(
    root: str,
    seed: int,
    start: date,
    periods: int,
    *,
    spot0: float = 100.0,
    annual_vol: float = 0.15,
    carry: float = 0.03,
    lifetime_days: int = 200,
) -> list[ContractSeries]:
    """Seeded quarterly contract chain with ``F(t, T) = S_t * exp(-carry * (T - t) / 365)``.

    ``carry`` is the annualised ``(S - F) / S`` (negative = contango, positive = backwardation),
    ``S`` a driftless geometric walk on weekdays (``annual_vol``, 252 days).  Contracts of the
    root's cycle trade on weekdays during the ``lifetime_days`` before their expiry (bars exist
    only inside ``[start, start + periods days)``).  Roots need a :func:`quarterly_expiry` rule.
    """
    spec = _universe.future_spec(root)
    if periods < 2 or lifetime_days < 1 or not spot0 > 0 or not annual_vol >= 0:
        raise ValueError("periods >= 2, lifetime_days >= 1, spot0 > 0 and annual_vol >= 0 needed")
    rng = random.Random(f"{seed}/chain/{spec.root}")
    days = [start + timedelta(days=k) for k in range(periods)]
    days = [d for d in days if d.weekday() < 5]
    sd = annual_vol / math.sqrt(252)
    spot: dict[date, float] = {}
    s = spot0
    for d in days:
        s *= math.exp(sd * rng.gauss(0.0, 1.0) - 0.5 * sd * sd)
        spot[d] = s
    out: list[ContractSeries] = []
    for sym, expiry in quarterly_contracts(spec.root, days[0].year, days[-1].year + 1):
        window = [d for d in days if expiry - timedelta(days=lifetime_days) <= d <= expiry]
        if len(window) < 3:
            continue
        bars: list[ContractBar] = []
        prev: Decimal | None = None
        for d in window:
            fut = spot[d] * math.exp(-carry * (expiry - d).days / 365.0)
            close = _snap(fut, spec.tick)
            open_ = close if prev is None else prev
            high = _snap(float(max(open_, close)) * 1.0005, spec.tick, ROUND_CEILING)
            low = _snap(float(min(open_, close)) * 0.9995, spec.tick, ROUND_FLOOR)
            dte = (expiry - d).days
            vol = D(int(1000 + 100000 * math.exp(-(((dte - 45) / 40.0) ** 2))))
            bars.append(
                ContractBar(
                    d, open_, max(high, open_, close), min(low, open_, close), close, vol, vol
                )
            )
            prev = close
        out.append(ContractSeries(sym, expiry, tuple(bars)))
    if not out:
        raise ValueError("no contract trades inside the requested window")
    return out


# ---------------------------------------------------------------- (d) synthetic global universe

FACTORS = ("equity", "rates", "commodity", "usd", "crypto")
_NF = len(FACTORS)


def _pairs(text: str, cast: type = float) -> dict[str, float]:
    """``"A=1 B=2"`` -> ``{"A": 1.0, "B": 2.0}`` (compact parameter tables)."""
    return {k: cast(v) for k, v in (item.split("=") for item in text.split())}


#: Symbols sharing an underlying share idiosyncratic noise (so ES ~ SPY, BTC ~ BTCUSDT).
UNDERLYING: dict[str, str] = {
    k: str(v)
    for k, v in _pairs(
        "ES=SPX SPY=SPX NQ=NDX QQQ=NDX RTY=RUT IWM=RUT ZB=ZB TLT=ZB GC=GOLD GLD=GOLD "
        "BTC=BTC MBT=BTC BTCUSDT=BTC ETH=ETH ETHUSDT=ETH 6E=EUR EURUSD=EUR 6B=GBP GBPUSD=GBP "
        "6A=AUD AUDUSD=AUD 6C=CAD 6J=JPY NZDUSD=NZD",
        str,
    ).items()
}

#: Annual volatility targets by underlying (long-run orders of magnitude, not estimates).
ANNUAL_VOL: dict[str, float] = _pairs(
    "SPX=.16 NDX=.21 RUT=.22 YM=.15 ZT=.025 ZF=.045 ZN=.065 ZB=.12 IEF=.07 CL=.35 NG=.50 "
    "GOLD=.15 SI=.28 HG=.25 ZC=.25 ZS=.20 ZW=.30 EUR=.08 JPY=.09 GBP=.09 AUD=.10 CAD=.07 "
    "NZD=.11 BTC=.60 ETH=.75 SOLUSDT=.90 EFA=.16 EEM=.18 VNM=.22 DBC=.17"
)

#: Representative start prices (by underlying, or by symbol for ETFs); the level is irrelevant
#: to returns.
START_PRICE: dict[str, float] = _pairs(
    "SPX=5000 NDX=18000 RUT=2000 YM=40000 ZT=103 ZF=108 ZN=110 ZB=120 IEF=95 CL=70 NG=3 "
    "GOLD=2500 SI=30 HG=4.5 ZC=450 ZS=1000 ZW=550 EUR=1.08 JPY=.0067 GBP=1.27 AUD=.66 CAD=.73 "
    "NZD=.60 BTC=60000 ETH=3000 SOLUSDT=150 EFA=80 EEM=42 VNM=14 DBC=22 "
    "SPY=500 QQQ=440 IWM=200 TLT=90 GLD=230"
)

_Load = tuple[float, float, float, float, float]


def _loadings_table(text: str) -> dict[str, tuple[_Load, _Load]]:
    """Rows ``NAME calm-x5 | stress-x5`` -> ``{NAME: (calm, stress)}``."""
    out: dict[str, tuple[_Load, _Load]] = {}
    for row in text.strip().splitlines():
        name, rest = row.split(None, 1)
        calm, stress = (tuple(float(x) for x in half.split()) for half in rest.split("|"))
        out[name] = (calm, stress)  # type: ignore[assignment]
    return out


# (calm | stress) loadings on (equity, rates, commodity, usd-weakness, crypto); sum of squares < 1.
_LOADINGS = _loadings_table(
    """
SPX     .90 0 0 0 0      | .95 0 0 0 0
NDX     .88 0 0 0 0      | .93 0 0 0 0
RUT     .85 0 0 0 0      | .92 0 0 0 0
YM      .90 0 0 0 0      | .95 0 0 0 0
EFA     .80 0 0 -.20 0   | .88 0 0 -.20 0
EEM     .75 0 0 -.20 0   | .85 0 0 -.20 0
VNM     .65 0 0 -.15 0   | .78 0 0 -.15 0
ZT      -.10 .85 0 0 0   | -.30 .80 0 0 0
ZF      -.10 .85 0 0 0   | -.30 .80 0 0 0
ZN      -.10 .85 0 0 0   | -.30 .80 0 0 0
ZB      -.10 .85 0 0 0   | -.30 .80 0 0 0
IEF     -.10 .85 0 0 0   | -.30 .80 0 0 0
CL      .20 0 .70 0 0    | .40 0 .65 0 0
NG      .05 0 .35 0 0    | .15 0 .30 0 0
DBC     .25 0 .75 0 0    | .40 0 .70 0 0
GOLD    0 .15 .25 .30 0  | -.05 .20 .25 .30 0
SI      .05 0 .45 .30 0  | .10 0 .45 .30 0
HG      .30 0 .50 .15 0  | .45 0 .45 .15 0
ZC      .05 0 .35 .10 0  | .10 0 .35 .10 0
ZS      .05 0 .35 .10 0  | .10 0 .35 .10 0
ZW      .05 0 .35 .10 0  | .10 0 .35 .10 0
EUR     .10 0 0 .75 0    | .20 0 0 .70 0
GBP     .20 0 0 .70 0    | .30 0 0 .65 0
AUD     .30 0 .15 .65 0  | .50 0 .15 .55 0
NZD     .30 0 .10 .65 0  | .50 0 .10 .55 0
CAD     .25 0 .25 .55 0  | .40 0 .25 .50 0
JPY     -.10 0 0 .55 0   | -.30 0 0 .50 0
BTC     .30 0 0 0 .85    | .50 0 0 0 .80
ETH     .30 0 0 0 .88    | .50 0 0 0 .82
SOLUSDT .30 0 0 0 .80    | .50 0 0 0 .75
"""
)

#: Annual short-rate means per currency (decimal); the OU path has stationary sd ``RATE_SD``.
RATE_MEAN: dict[str, float] = _pairs(
    "USD=.040 EUR=.020 JPY=.005 GBP=.040 AUD=.038 CAD=.030 NZD=.035"
)
RATE_SD = 0.010
#: Equity-index dividend yields q: carry = q - r_USD (cost-of-carry, ``(S - F) / S``).
DIV_YIELD: dict[str, float] = _pairs("SPX=.013 NDX=.007 RUT=.013 YM=.018")
#: (mean, stationary sd) of the annualised carry ``(S - F) / S`` for non-formula roots.
CARRY_PARAMS: dict[str, tuple[float, float]] = {
    k: (float(m), float(sd))
    for k, (m, sd) in (
        (item.split("=")[0], item.split("=")[1].split(","))
        for item in (
            "ZT=.002,.004 ZF=.006,.004 ZN=.010,.004 ZB=.015,.005 CL=-.03,.08 NG=-.10,.15 "
            "SI=0,.01 HG=-.02,.06 ZC=-.04,.06 ZS=-.02,.06 ZW=-.05,.06 BTC=-.08,.04 ETH=-.08,.04"
        ).split()
    )
}
GOLD_CONVENIENCE = 0.003  # carry_GC = convenience - r_USD (storage and lease net)

DEFAULT_SYMBOLS = ("ES", "NQ", "ZN", "ZB", "CL", "GC", "6E", "6J", "BTCUSDT", "ETHUSDT")
FUNDING_MEAN, FUNDING_PHI, FUNDING_BETA, FUNDING_SD = 0.0003, 0.9, 0.01, 0.00005
_CARRY_PHI = math.exp(-1.0 / 40.0)
_RATE_PHI = math.exp(-1.0 / 250.0)
_MAX_NEG_RETURN = -0.9


def underlying(symbol: str) -> str:
    return UNDERLYING.get(symbol, symbol)


def _loadings(symbol: str) -> tuple[_Load, _Load]:
    u = underlying(symbol)
    try:
        calm, stress = _LOADINGS[u]
    except KeyError:
        raise ValueError(f"no factor loadings for {symbol!r}") from None
    return calm, stress


@dataclass(frozen=True, slots=True)
class RegimeSpec:
    """Two-state Markov regime.  Stress multiplies volatility by ``vol_mult``, uses the stress
    loadings and shifts the equity factor by ``eq_drift_z`` standard deviations per day.  Scales
    are normalised so ``p_calm * c_calm**2 + p_stress * c_stress**2 = 1`` (unconditional
    volatility = target)."""

    p_stay_calm: float = 0.99
    p_stay_stress: float = 0.95
    vol_mult: float = 2.0
    eq_drift_z: float = -0.10

    def __post_init__(self) -> None:
        if not (0.0 < self.p_stay_calm < 1.0 and 0.0 < self.p_stay_stress < 1.0):
            raise ValueError("p_stay_calm and p_stay_stress must be in (0, 1)")
        if not self.vol_mult >= 1.0:
            raise ValueError("vol_mult must be >= 1")

    @property
    def p_stress(self) -> float:
        leave_calm, leave_stress = 1.0 - self.p_stay_calm, 1.0 - self.p_stay_stress
        return leave_calm / (leave_calm + leave_stress)

    @property
    def scales(self) -> tuple[float, float]:
        p = self.p_stress
        calm = 1.0 / math.sqrt((1.0 - p) + p * self.vol_mult**2)
        return calm, calm * self.vol_mult


def target_correlation(a: str, b: str, regime: RegimeSpec | None = None) -> float:
    """Unconditional correlation implied by the generator for symbols ``a`` and ``b``:
    ``sum_s p_s c_s**2 (L_a,s . L_b,s)`` (``1`` for a shared underlying).  The small equity
    drift of the stress state is ignored."""
    if underlying(a) == underlying(b):
        return 1.0
    la, lb = _loadings(a), _loadings(b)
    if regime is None:
        return sum(x * y for x, y in zip(la[0], lb[0], strict=True))
    p = regime.p_stress
    c0, c1 = regime.scales
    calm = sum(x * y for x, y in zip(la[0], lb[0], strict=True))
    stress = sum(x * y for x, y in zip(la[1], lb[1], strict=True))
    return (1 - p) * c0 * c0 * calm + p * c1 * c1 * stress


@dataclass(frozen=True, slots=True, eq=False)
class GlobalUniverse:
    """Synthetic global book.  ``data`` and ``instruments`` feed ``run_backtest``;
    ``markets`` (symbol -> rules) feed ``BacktestConfig(markets=...)`` (or call
    :meth:`backtest_config`).  Panels share ``timestamps`` (days on which any member trades;
    ``None`` = member closed):

    * ``carry``: annualised carry ``(S - F) / S`` of futures and FX spot, known at the close of
      ``t``; futures (``carry_in_price``) earn it inside their price from ``t`` to the next bar,
      FX spot earns it only as a cash rollover (not in the price);
    * ``funding``: perp funding per *day* (sum of three 8h rates; positive = longs pay), set at
      the close of ``t`` and accruing over ``(t, t + 1 day]``; see :func:`funding_schedules`;
    * ``rates``: annual short rates by currency, every timestamp;
    * ``returns``: the unrounded generated simple returns (bars are tick-snapped);
    * ``regimes``: 0 calm / 1 stress per timestamp.
    """

    data: MarketData
    instruments: dict[str, Instrument]
    markets: dict[str, MarketRules]
    carry: Panel
    funding: Panel
    rates: Panel
    timestamps: tuple[int, ...]
    returns: Panel
    regimes: tuple[int, ...]
    vol_targets: dict[str, float]
    carry_in_price: frozenset[str]
    regime: RegimeSpec | None = None

    def backtest_config(self, **overrides: object) -> BacktestConfig:
        """``BacktestConfig`` with ``markets`` and the futures lifecycle (daily variation
        settlement of margined symbols); ``overrides`` replace any field."""
        from vietquant.backtest.config import BacktestConfig
        from vietquant.backtest.futures_lifecycle import FuturesConfig

        fields: dict[str, object] = {"markets": dict(self.markets), "futures": FuturesConfig()}
        fields.update(overrides)
        return BacktestConfig(**fields)  # type: ignore[arg-type]


def funding_schedules(universe: GlobalUniverse) -> dict[str, FundingSchedule]:
    """Engine funding schedules (8h, aligned to 00:00 UTC) from the daily ``funding`` panel: the
    rate set at close ``t`` is paid in three equal settlements at the next three 8-hour marks
    of UTC (for the 22:00 UTC close: 00:00, 08:00 and 16:00 UTC of the next day), the instants
    at which :class:`~vietquant.backtest.financing.FundingSchedule` settles."""
    step = 8 * 3600 * 10**9
    out: dict[str, FundingSchedule] = {}
    for symbol, series in universe.funding.items():
        rates: dict[int, Decimal] = {}
        for t, f in zip(universe.timestamps, series, strict=True):
            if f is None:
                continue
            third = D(repr(f / 3.0))
            first = (t // step + 1) * step
            for k in (0, 1, 2):
                rates[first + k * step] = third
        out[symbol] = FundingSchedule(rates=rates)
    return out


def _trades(symbol: str, day: date) -> bool:
    """A slot of the generated path: every day for perps, Monday to Friday for the rest."""
    return True if symbol in _universe.PERPS else day.weekday() < 5


def _ou(rng: random.Random, n: int, mean: float, sd: float, phi: float) -> list[float]:
    innov = sd * math.sqrt(1.0 - phi * phi)
    x = mean + sd * rng.gauss(0.0, 1.0)
    out = [x]
    for _ in range(n - 1):
        x = mean + phi * (x - mean) + innov * rng.gauss(0.0, 1.0)
        out.append(x)
    return out


def synthetic_global_universe(
    seed: int,
    start: date,
    periods: int,
    symbols: Sequence[str] = DEFAULT_SYMBOLS,
    *,
    etfs: Sequence[str] = (),
    annual_vol: Mapping[str, float] | None = None,
    regime: RegimeSpec | None = RegimeSpec(),
    start_prices: Mapping[str, float] | None = None,
    base_volume: float = 1e5,
) -> GlobalUniverse:
    """Seeded daily bars for catalogue ``symbols`` (+ ``etfs``) over ``periods`` *calendar* days
    from ``start`` (UTC).  The path of a member is drawn on every weekday (every day for perps);
    a day that is not a trade date of its venue (``markets[symbol].calendar.is_trade_date``: CME
    Globex books its holiday sessions on the next business day, the NYSE for ETFs, FX Monday to
    Friday, crypto every day) has no bar, and its move shows in the next bar's return, so the
    other bars keep their draws.  Bar ``i`` closes at 22:00 UTC of its
    date (:func:`day_ns`), so each member's venue dates it on that date; open = previous close,
    so the first bar is flat.

    Model (per day ``t``, member ``i`` of underlying ``u`` in state ``s``)::

        r_t = sigma / sqrt(A) * c_s * (L . z_t + sqrt(1 - |L|^2) * e_t) + carry_(t-1) / A

    with ``A`` = 252 (365 for perps), ``z_t`` five independent factor shocks (the equity factor
    shifted by ``regime.eq_drift_z`` in stress), ``e`` idiosyncratic noise shared per underlying,
    ``c_s`` the regime scale (``regime=None`` disables regimes: ``c = 1``, calm loadings).  The
    carry term applies to ``carry_in_price`` members only.  Every random stream is derived from
    ``(seed, name)`` so a member's path does not depend on which other members are requested.
    Deterministic per seed.
    """
    if isinstance(periods, bool) or not isinstance(periods, int) or periods < 3:
        raise ValueError("periods must be an integer >= 3")
    names = [*symbols, *etfs]
    if not names or len(set(names)) != len(names):
        raise ValueError("symbols must be nonempty and unique")
    instruments, rule_map, members = _universe.build_universe(names)
    vols = {
        s: float((annual_vol or {}).get(s, ANNUAL_VOL.get(underlying(s), math.nan))) for s in names
    }
    for s, v in vols.items():
        if not v >= 0.0 or math.isnan(v):
            raise ValueError(f"annual_vol[{s!r}] must be a nonnegative number")
    prices0 = {
        s: float(
            (start_prices or {}).get(
                s, START_PRICE.get(s, START_PRICE.get(underlying(s), math.nan))
            )
        )
        for s in names
    }
    for s, p in prices0.items():
        if not p > 0.0:
            raise ValueError(f"start_prices[{s!r}] must be positive")

    grid = [start + timedelta(days=k) for k in range(periods)]
    n = len(grid)
    # factors and regimes
    rng_f = random.Random(f"{seed}/factors")
    rng_r = random.Random(f"{seed}/regime")
    state: list[int] = []
    s_now = 0
    for _ in grid:
        if regime is not None:
            stay = regime.p_stay_calm if s_now == 0 else regime.p_stay_stress
            if rng_r.random() >= stay:
                s_now = 1 - s_now
        state.append(s_now)
    z: list[tuple[float, ...]] = []
    for k in range(n):
        shock = [rng_f.gauss(0.0, 1.0) for _ in range(_NF)]
        if regime is not None and state[k] == 1:
            shock[0] += regime.eq_drift_z
        z.append(tuple(shock))
    scales = (1.0, 1.0) if regime is None else regime.scales

    # short rates for every currency a member needs (+ USD)
    ccys = {"USD"} | {_universe.FX_FOREIGN[s] for s in names if s in _universe.FX_FOREIGN}
    rate_path: dict[str, list[float]] = {}
    for c in sorted(ccys):
        mean = RATE_MEAN[c]
        raw = _ou(random.Random(f"{seed}/rate/{c}"), n, mean, RATE_SD, _RATE_PHI)
        rate_path[c] = [max(v, -0.005) for v in raw]

    ts_all: list[int | None] = [None] * n
    returns_g: dict[str, list[float | None]] = {}
    carry_g: dict[str, list[float | None]] = {}
    funding_g: dict[str, list[float | None]] = {}
    price_g: dict[str, list[float | None]] = {}
    closed_g: dict[str, set[int]] = {s: set() for s in names}  # slots the venue does not trade
    in_price: set[str] = set()
    for sym in names:
        mem = members[sym]
        u = underlying(sym)
        calm_l, stress_l = _loadings(sym)
        resid = []
        for load in (calm_l, stress_l):
            ss = sum(x * x for x in load)
            if not ss < 1.0:
                raise ValueError(f"loadings of {sym!r} have sum of squares >= 1")
            resid.append(math.sqrt(1.0 - ss))
        ann = 365.0 if sym in _universe.PERPS else 252.0
        sd = vols[sym] / math.sqrt(ann)
        rng_e = random.Random(f"{seed}/idio/{u}")
        eps = [rng_e.gauss(0.0, 1.0) for _ in range(n)]
        rng_c = random.Random(f"{seed}/carry/{sym}")
        carries_in_price = mem.kind == "future"
        has_carry = mem.kind in ("future",) or sym in _universe.FX_MAJORS
        if carries_in_price:
            in_price.add(sym)
        ou_noise = _ou(rng_c, n, 0.0, 1.0, _CARRY_PHI)  # unit-sd path, scaled per model
        rets: list[float | None] = [None] * n
        px: list[float | None] = [None] * n
        car: list[float | None] = [None] * n
        fund: list[float | None] = [None] * n
        price = prices0[sym]
        carry_prev = 0.0
        fund_prev = FUNDING_MEAN
        fund_rng = random.Random(f"{seed}/funding/{sym}")
        first = True
        for k, day in enumerate(grid):
            if not _trades(sym, day):
                continue
            s = state[k]
            load = stress_l if s else calm_l
            common = sum(a * b for a, b in zip(load, z[k], strict=True))
            if first:
                first = False
            else:
                r = sd * scales[s] * (common + resid[s] * eps[k])
                if carries_in_price:
                    r += carry_prev / ann
                r = max(r, _MAX_NEG_RETURN)
                rets[k] = r
                price *= 1.0 + r
            px[k] = price
            if has_carry:
                carry_prev = _carry_value(sym, u, mem.kind, ou_noise[k], rate_path, k)
                car[k] = carry_prev
            if sym in _universe.PERPS:
                r_now = rets[k] or 0.0
                fund_prev = max(
                    -0.003,
                    min(
                        0.003,
                        FUNDING_MEAN
                        + FUNDING_PHI * (fund_prev - FUNDING_MEAN)
                        + FUNDING_BETA * r_now
                        + FUNDING_SD * fund_rng.gauss(0.0, 1.0),
                    ),
                )
                fund[k] = fund_prev
        calendar = rule_map[sym].calendar
        growth, opened = 1.0, False
        for k, day in enumerate(grid):
            if px[k] is None:
                continue
            if not calendar.is_trade_date(day):  # no bar; its return compounds into the next
                growth *= 1.0 + (rets[k] or 0.0)
                px[k] = rets[k] = car[k] = fund[k] = None
                closed_g[sym].add(k)
                continue
            ts_all[k] = day_ns(day)
            if not opened:
                opened, rets[k] = True, None
            elif growth != 1.0:
                rets[k] = (1.0 + (rets[k] or 0.0)) * growth - 1.0
            growth = 1.0
        returns_g[sym], price_g[sym], carry_g[sym], funding_g[sym] = rets, px, car, fund

    keep = [k for k in range(n) if ts_all[k] is not None]
    timestamps = tuple(ts for ts in ts_all if ts is not None)

    def pick(series: list[float | None]) -> list[float | None]:
        return [series[k] for k in keep]

    bars: list[Bar] = []
    for sym in names:
        rng_b = random.Random(f"{seed}/bars/{sym}")
        tick = instruments[sym].tick_size
        sd_day = vols[sym] / math.sqrt(365.0 if sym in _universe.PERPS else 252.0)
        prev_close: Decimal | None = None
        for k in range(n):
            if k in closed_g[sym]:  # spend the closed slot's draws: later bars keep their own
                rng_b.gauss(0.0, 1.0)
                rng_b.gauss(0.0, 1.0)
                continue
            p = price_g[sym][k]
            if p is None:
                continue
            close = _snap(p, tick)
            open_ = close if prev_close is None else prev_close
            wick = abs(rng_b.gauss(0.0, 1.0)) * 0.5 * sd_day
            high = max(
                _snap(float(max(open_, close)) * (1.0 + wick), tick, ROUND_CEILING), open_, close
            )
            low = min(
                _snap(float(min(open_, close)) * (1.0 - wick), tick, ROUND_FLOOR), open_, close
            )
            r = returns_g[sym][k]
            activity = 0.0 if r is None else min(abs(r) / sd_day, 6.0) if sd_day else 0.0
            vol = D(
                max(1, int(base_volume * math.exp(0.3 * rng_b.gauss(0.0, 1.0) + 0.5 * activity)))
            )
            bars.append(Bar(sym, ts_all[k], open_, high, low, close, vol))  # type: ignore[arg-type]
            prev_close = close

    rates_panel: Panel = {c: pick(list(v)) for c, v in rate_path.items()}  # type: ignore[arg-type]
    return GlobalUniverse(
        data=MarketData.from_bars(bars),
        instruments=instruments,
        markets=rule_map,
        carry={s: pick(v) for s, v in carry_g.items() if any(x is not None for x in v)},
        funding={s: pick(v) for s, v in funding_g.items() if any(x is not None for x in v)},
        rates=rates_panel,
        timestamps=timestamps,
        returns={s: pick(v) for s, v in returns_g.items()},
        regimes=tuple(state[k] for k in keep),
        vol_targets=vols,
        carry_in_price=frozenset(in_price),
        regime=regime,
    )


def _carry_value(
    sym: str, u: str, kind: str, noise: float, rates: Mapping[str, list[float]], k: int
) -> float:
    """Annualised ``(S - F) / S`` of ``sym`` at grid day ``k`` (``noise`` is a unit-sd OU draw)."""
    usd = rates["USD"][k]
    if sym in _universe.FX_FOREIGN:
        return rates[_universe.FX_FOREIGN[sym]][k] - usd + 0.002 * noise
    if u in DIV_YIELD:
        return DIV_YIELD[u] - usd + 0.003 * noise
    if u == "GOLD":
        return GOLD_CONVENIENCE - usd + 0.002 * noise
    mean, sd = CARRY_PARAMS[u]
    return mean + sd * noise


# ---------------------------------------------------------------- (e) Kenneth French library

FRENCH_SENTINELS = (-99.99, -999.0)
FRENCH_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
_FRENCH_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]*")
_PERIOD = re.compile(r"\d{4}(\d{2}(\d{2})?)?")
_MAX_DOWNLOAD = 50_000_000


@dataclass(frozen=True, slots=True)
class FrenchBlock:
    """One table of a French CSV: ``frequency`` in ``daily | monthly | annual``; ``periods`` as
    printed (YYYYMMDD / YYYYMM / YYYY); ``dates`` the period end; ``data[column]`` aligned with
    ``periods`` (``None`` = missing sentinel).  Values are decimals when parsed with
    ``to_decimal=True`` (percent / 100)."""

    title: str
    frequency: str
    columns: tuple[str, ...]
    periods: tuple[int, ...]
    dates: tuple[date, ...]
    data: dict[str, list[float | None]]


@dataclass(frozen=True, slots=True)
class FrenchFile:
    preamble: tuple[str, ...]
    blocks: tuple[FrenchBlock, ...]
    footer: tuple[str, ...] = field(default=())

    def block(self, frequency: str, index: int = 0) -> FrenchBlock:
        found = [b for b in self.blocks if b.frequency == frequency]
        if index >= len(found):
            raise ValueError(f"no {frequency} block number {index}")
        return found[index]


def _period_end(period: str, line_no: int) -> tuple[str, date]:
    try:
        if len(period) == 8:
            return "daily", date(int(period[:4]), int(period[4:6]), int(period[6:]))
        if len(period) == 6:
            y, m = int(period[:4]), int(period[4:])
            return "monthly", date(y, m, _calendar.monthrange(y, m)[1])
        return "annual", date(int(period), 12, 31)
    except ValueError:
        raise ValueError(f"line {line_no}: invalid period {period!r}") from None


def _number(token: str, line_no: int) -> float | None:
    token = token.strip()
    if not token:
        return None
    try:
        v = float(token)
    except ValueError:
        raise ValueError(f"line {line_no}: not a number: {token!r}") from None
    return None if any(abs(v - s) < 1e-9 for s in FRENCH_SENTINELS) else v


def _is_data_row(fields: list[str]) -> bool:
    return len(fields) >= 2 and _PERIOD.fullmatch(fields[0]) is not None


def parse_french_csv(text: str, *, to_decimal: bool = True) -> FrenchFile:
    """Parse a Kenneth French Data Library CSV (the layout of ``F-F_Research_Data_Factors``).

    Layout: free-text preamble, then blocks of ``[title line] / header line (leading comma,
    column names) / data rows / blank line``; periods are ``YYYYMMDD`` (daily), ``YYYYMM``
    (monthly) or ``YYYY`` (annual), values percent.  The missing sentinels ``-99.99`` and
    ``-999`` become ``None``; ``to_decimal`` divides by 100.  Non-numeric cells, ragged rows and
    invalid dates raise ``ValueError`` naming the line.  Text after the last block (copyright
    footer) is kept in ``footer`` and the preamble in ``preamble``.  Limits: only comma-separated
    layouts; the fixed-width ``.txt`` files are not supported."""
    lines = text.splitlines()
    rows = [[c.strip() for c in ln.split(",")] for ln in lines]
    blocks: list[FrenchBlock] = []
    preamble: list[str] = []
    footer: list[str] = []
    prev_end = 0  # first line not yet consumed by a block
    i = 0
    while i < len(lines):
        if not _is_data_row(rows[i]):
            i += 1
            continue
        start = i
        while i < len(lines) and _is_data_row(rows[i]):
            i += 1
        # header: nearest non-blank line above the data, with >= 2 cells
        h = start - 1
        while h >= prev_end and not lines[h].strip():
            h -= 1
        if h < prev_end or len(rows[h]) < 2:
            raise ValueError(f"line {start + 1}: data rows without a header line")
        columns = tuple(c for c in rows[h][1:])
        if not all(columns):
            raise ValueError(f"line {h + 1}: empty column name in header")
        # title: contiguous non-blank text lines directly above the header
        t = h - 1
        title_lines: list[str] = []
        while t >= prev_end and lines[t].strip() and not _is_data_row(rows[t]):
            title_lines.append(lines[t].strip())
            t -= 1
        title = " ".join(reversed(title_lines))
        gap_text = [ln.strip() for ln in lines[prev_end : t + 1] if ln.strip()]
        if not blocks:
            preamble = gap_text
        periods: list[int] = []
        dates: list[date] = []
        data: dict[str, list[float | None]] = {c: [] for c in columns}
        freq = ""
        for ln in range(start, i):
            cells = rows[ln]
            if len(cells) - 1 != len(columns):
                raise ValueError(
                    f"line {ln + 1}: {len(cells) - 1} values but {len(columns)} columns"
                )
            f, end = _period_end(cells[0], ln + 1)
            if freq and f != freq:
                raise ValueError(f"line {ln + 1}: mixed period lengths in one block")
            freq = f
            periods.append(int(cells[0]))
            dates.append(end)
            for c, tok in zip(columns, cells[1:], strict=True):
                v = _number(tok, ln + 1)
                data[c].append(None if v is None else (v / 100.0 if to_decimal else v))
        blocks.append(FrenchBlock(title, freq, columns, tuple(periods), tuple(dates), data))
        prev_end = i
    if not blocks:
        raise ValueError("no data block found")
    footer = [ln.strip() for ln in lines[prev_end:] if ln.strip()]
    return FrenchFile(tuple(preamble), tuple(blocks), tuple(footer))


def format_french_csv(file: FrenchFile, *, decimals: int = 2, from_decimal: bool = True) -> str:
    """Write ``file`` in the French layout (percent with ``decimals`` places, ``-99.99`` for
    ``None``), so ``parse_french_csv(format_french_csv(f))`` returns ``f`` up to the printed
    precision.  Used for synthetic fixtures; do not use it to redistribute library data."""
    out: list[str] = [*file.preamble, ""]
    for block in file.blocks:
        if block.title:
            out.append(block.title)
        out.append("," + ",".join(block.columns))
        for idx, period in enumerate(block.periods):
            cells = []
            for c in block.columns:
                v = block.data[c][idx]
                cells.append(
                    "-99.99" if v is None else f"{(v * 100.0 if from_decimal else v):.{decimals}f}"
                )
            out.append(f"{period}," + ",".join(cells))
        out.append("")
    out.extend(file.footer)
    return "\n".join(out) + "\n"


def download_french(
    dataset: str,
    cache_dir: str | Path,
    *,
    timeout: float = 30.0,
    refresh: bool = False,
    base_url: str = FRENCH_BASE_URL,
) -> Path:
    """Fetch ``<base_url><dataset>_CSV.zip`` once into ``cache_dir/<dataset>.csv`` and return the
    path.  **Network is used only here**, only when the cache file is absent or ``refresh`` is
    true; one request, hard ``timeout`` seconds, at most 50 MB, no retries.  ``dataset`` is a
    library file stem such as ``"F-F_Research_Data_Factors"`` or
    ``"F-F_Research_Data_Factors_daily"``.

    Licence: the data belong to Kenneth R. French and may be used for research, not
    redistributed; keep the cache out of version control.  The library changed methodology
    (CRSP CIZ) around the January 2025 update; record the download date."""
    if not _FRENCH_NAME.fullmatch(dataset):
        raise ValueError("dataset must be a file stem of letters, digits, '_' and '-'")
    if not base_url.startswith("https://"):
        raise ValueError("base_url must be an https URL")
    if not timeout > 0:
        raise ValueError("timeout must be positive")
    target = Path(cache_dir) / f"{dataset}.csv"
    if target.exists() and not refresh:
        return target
    request = urllib.request.Request(
        f"{base_url}{dataset}_CSV.zip", headers={"User-Agent": "vietquant-fund/1.0"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read(_MAX_DOWNLOAD + 1)
    if len(payload) > _MAX_DOWNLOAD:
        raise ValueError("download exceeds 50 MB")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = [m for m in archive.namelist() if m.lower().endswith((".csv", ".txt"))]
        if not members:
            raise ValueError("archive holds no .csv or .txt member")
        if archive.getinfo(members[0]).file_size > _MAX_DOWNLOAD:
            raise ValueError("archive member exceeds 50 MB")
        content = archive.read(members[0])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


def load_french(
    dataset: str, cache_dir: str | Path, *, to_decimal: bool = True, **download: object
) -> FrenchFile:
    """:func:`download_french` (cached) then :func:`parse_french_csv`."""
    path = download_french(dataset, cache_dir, **download)  # type: ignore[arg-type]
    return parse_french_csv(path.read_text(encoding="latin-1"), to_decimal=to_decimal)
