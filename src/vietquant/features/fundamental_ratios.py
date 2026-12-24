"""Point-in-time fundamental ratios over a :class:`~vietquant.data.fundamentals.FundamentalStore`.

Every function takes ``(store, symbol, at)`` and uses **only what was announced by ``at``**
(the same visibility rule as :meth:`FundamentalStore.asof`: a record is visible once
``available_at <= at`` and, per period, the latest visible announcement wins), so a ratio is
``None`` until the statements it needs exist and it never changes at ``at`` because of a later
restatement.  Fields are the item ids of :mod:`vietquant.data.vas` (``IS_NET_INCOME``,
``BS_EQUITY``, ...).  Amounts are exact ``Decimal`` and so are the results.

Conventions
-----------
* Flow items (income statement, cash flow) are stored as **discrete quarters** keyed by the
  calendar quarter end (31 Mar, 30 Jun, 30 Sep, 31 Dec).  Vietnamese statements are often
  cumulative year-to-date: convert with :func:`ytd_to_quarterly` first.
* ``ttm`` is the sum of the four most recent consecutive visible quarters ending at the latest
  visible period of that field; fewer than four -> ``None``.
* Ratios are anchored on the **period** of their numerator (the latest quarter visible for it);
  balance-sheet items are read for exactly that period, never a later one.  ``average=True``
  averages the balance at the period end and four quarters earlier (``None`` if the earlier one
  is not visible); ``average=False`` uses the period-end balance.
* ``pe``/``pb`` take the market price and the share count explicitly; no price or share count
  is taken from the store.  ``P/E = price x shares / TTM net income`` and
  ``P/B = price x shares / equity``, hence ``P/E = P/B / ROE`` with ``average=False`` (identity
  used in the tests).

Filing lags
-----------
When an upstream feed carries only the fiscal period, :func:`statement_available_at` and
:func:`build_records` assume the statement became public at the **legal deadline** in force at
the period end, taken from the dated rules of :mod:`vietquant.data.vn_disclosure` (MoF Circulars
52/2012/TT-BTC from 2012-06-01, 155/2015/TT-BTC from 2016-01-01 and 96/2020/TT-BTC from
2021-01-01, read in their texts; the consolidated 10/VBHN-BTC of 2026 keeps the 2021 figures):
quarterly statements within **20 days** of quarter end (30 days for a parent company or
accounting unit with subsidiary units from 2021), a reviewed half-year report within 45 days (60
for parents from 2021), the audited annual statements within **90 days** of year end.  The
deadline is a conservative, look-ahead-safe availability (filings are normally earlier), but
companies do file late and the actual announcement dates should replace these defaults whenever a
feed has them.  :class:`FilingLags` overrides the dated rules with fixed day counts; public
companies that are neither listed nor large-scale owe only the annual statement (use
``vn_disclosure.statement_deadline(..., full_disclosure=False)``).
"""

from __future__ import annotations

import calendar
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from vietquant.data import vn_disclosure as _disclosure
from vietquant.data.fundamentals import FundamentalRecord, FundamentalStore

_TZ = ZoneInfo("Asia/Ho_Chi_Minh")

SOURCES: dict[str, str] = {
    "tt96_appendix_iii": "https://accgroup.vn/phu-luc-iii-thong-tu-96-2020-tt-btc",
    "tt96_consolidated": (
        "https://vbpl.vn/van-ban/chi-tiet/van-ban-hop-nhat-so-10-vbhn-btc-thong-tu-so-96-2020-"
        "tt-btc-huong-dan-cong-bo-thong-tin-tren-thi-truong-chung-khoan--"
        "7c7664b0-6950-11f1-9474-abb30e0b2ffb"
    ),
}


# --- availability ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FilingLags:
    """Days after period end by which a statement is public (Circular 96/2020/TT-BTC art. 14)."""

    quarterly: int = 20
    quarterly_parent: int = 30
    reviewed: int = 45
    annual_audited: int = 90

    def __post_init__(self) -> None:
        for name in ("quarterly", "quarterly_parent", "reviewed", "annual_audited"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


DEFAULT_LAGS = FilingLags()
KINDS = ("quarterly", "reviewed", "annual_audited")


def statement_available_at(
    period_end: date,
    kind: str = "quarterly",
    *,
    parent: bool = False,
    lags: FilingLags | None = None,
) -> datetime:
    """End of the legal filing deadline (23:59:59 Vietnam time) for a statement of
    ``period_end``: ``kind`` is ``"quarterly"``, ``"reviewed"`` (a reviewed half-year report; 45
    days, 60 for ``parent`` companies from 2021) or ``"annual_audited"`` (90 days).

    By default the deadline of the circular in force at ``period_end`` is used
    (:mod:`vietquant.data.vn_disclosure`: 52/2012, 155/2015, 96/2020; ``RulebookDateError``
    before 2012-06-01).  Passing ``lags`` overrides every deadline with those fixed day counts.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    if lags is None:
        got = _disclosure.statement_available_at(
            period_end,
            "semiannual_reviewed" if kind == "reviewed" else kind,
            parent=parent,
        )
        assert got is not None  # full_disclosure=True always has a deadline for these kinds
        return got
    days = {
        "quarterly": lags.quarterly_parent if parent else lags.quarterly,
        "reviewed": lags.reviewed,
        "annual_audited": lags.annual_audited,
    }[kind]
    deadline = period_end + timedelta(days=days)
    return datetime(deadline.year, deadline.month, deadline.day, 23, 59, 59, tzinfo=_TZ)


def build_records(
    rows: Iterable[tuple[str, str, date, Decimal]],
    *,
    kind: str = "quarterly",
    parent: bool = False,
    lags: FilingLags | None = None,
    revision: str = "",
) -> list[FundamentalRecord]:
    """``(symbol, field, period, value)`` rows -> records available at the default deadline,
    marked ``pit="estimated"``: the deadline stands in for an announcement date the feed
    did not give."""
    return [
        FundamentalRecord(
            symbol,
            field,
            period,
            value,
            statement_available_at(period, kind, parent=parent, lags=lags),
            revision,
            "estimated",
        )
        for symbol, field, period, value in rows
    ]


# --- period arithmetic ----------------------------------------------------------------------------


def _quarter_end(d: date, quarters: int) -> date:
    """The calendar quarter end ``quarters`` after (negative: before) the quarter end of ``d``."""
    index = d.year * 12 + (d.month - 1) + 3 * quarters
    year, month = divmod(index, 12)
    month += 1
    return date(year, month, calendar.monthrange(year, month)[1])


def _is_quarter_end(d: date) -> bool:
    return d.month in (3, 6, 9, 12) and d.day == calendar.monthrange(d.year, d.month)[1]


def ytd_to_quarterly(ytd: dict[date, Decimal]) -> dict[date, Decimal]:
    """Cumulative year-to-date flows (keyed by quarter end) -> discrete quarters:
    ``Q1 = YTD1``, ``Qn = YTDn - YTD(n-1)`` within a year; a quarter whose previous quarter of
    the same year is missing is dropped (it cannot be separated)."""
    out: dict[date, Decimal] = {}
    for period, value in sorted(ytd.items()):
        if not _is_quarter_end(period):
            raise ValueError(f"{period} is not a calendar quarter end")
        if period.month == 3:
            out[period] = value
        else:
            prev = _quarter_end(period, -1)
            if prev in ytd:
                out[period] = value - ytd[prev]
    return out


def _visible(store: FundamentalStore, symbol: str, field: str, at: datetime) -> dict[date, Decimal]:
    """Period -> value of the latest announcement visible at ``at`` (the ``asof`` rule)."""
    if at.tzinfo is None or at.utcoffset() is None:
        raise ValueError("at must be timezone-aware")
    out: dict[date, Decimal] = {}
    for record in store.history(symbol, field):  # ordered by available_at
        if record.available_at <= at:
            out[record.period] = record.value
    return out


def _latest(visible: dict[date, Decimal]) -> date | None:
    return max(visible) if visible else None


# --- building blocks ------------------------------------------------------------------------------


def latest_period(store: FundamentalStore, symbol: str, field: str, at: datetime) -> date | None:
    """Period end of the newest statement of ``field`` visible at ``at``."""
    return _latest(_visible(store, symbol, field, at))


def ttm(
    store: FundamentalStore, symbol: str, field: str, at: datetime, *, period: date | None = None
) -> Decimal | None:
    """Trailing-twelve-month sum of a discrete-quarter flow ``field`` visible at ``at``.

    Ends at ``period`` when given (it must be visible), else at the latest visible period.
    ``None`` unless all four consecutive quarters are visible."""
    return _ttm(_visible(store, symbol, field, at), period)


def _ttm(visible: dict[date, Decimal], period: date | None) -> Decimal | None:
    end = period if period is not None else _latest(visible)
    if end is None:
        return None
    total = Decimal(0)
    for k in range(4):
        q = _quarter_end(end, -k)
        if q not in visible:
            return None
        total += visible[q]
    return total


def balance(
    store: FundamentalStore,
    symbol: str,
    field: str,
    at: datetime,
    *,
    period: date | None = None,
    quarters_back: int = 0,
) -> Decimal | None:
    """Balance-sheet ``field`` for ``period`` (default: the latest visible one) shifted back by
    ``quarters_back`` quarters; ``None`` when that period is not visible at ``at``."""
    visible = _visible(store, symbol, field, at)
    end = period if period is not None else _latest(visible)
    if end is None:
        return None
    return visible.get(_quarter_end(end, -quarters_back) if quarters_back else end)


def _ratio(num: Decimal | None, den: Decimal | None) -> Decimal | None:
    if num is None or den is None or den == 0:
        return None
    return num / den


def _anchor(
    store: FundamentalStore, symbol: str, flow: str, at: datetime
) -> tuple[date, Decimal] | None:
    """Latest period with a visible TTM of ``flow`` and that TTM."""
    visible = _visible(store, symbol, flow, at)
    for period in sorted(visible, reverse=True):
        value = _ttm(visible, period)
        if value is not None:
            return period, value
    return None


def _average_balance(
    store: FundamentalStore, symbol: str, field: str, at: datetime, period: date, average: bool
) -> Decimal | None:
    end = balance(store, symbol, field, at, period=period)
    if end is None or not average:
        return end
    start = balance(store, symbol, field, at, period=period, quarters_back=4)
    return None if start is None else (end + start) / 2


# --- profitability --------------------------------------------------------------------------------


def _return_on(
    store: FundamentalStore,
    symbol: str,
    at: datetime,
    flow: str,
    base: str,
    average: bool,
) -> Decimal | None:
    anchor = _anchor(store, symbol, flow, at)
    if anchor is None:
        return None
    period, income = anchor
    return _ratio(income, _average_balance(store, symbol, base, at, period, average))


def roe(
    store: FundamentalStore,
    symbol: str,
    at: datetime,
    *,
    income_field: str = "IS_NET_INCOME_PARENT",
    equity_field: str = "BS_EQUITY",
    average: bool = True,
) -> Decimal | None:
    """Return on equity: TTM ``income_field`` / (average) ``equity_field``.

    ``IS_NET_INCOME_PARENT`` over ``BS_EQUITY`` mixes parent income with total equity; pass
    ``equity_field`` of the parent's equity if your feed has it."""
    return _return_on(store, symbol, at, income_field, equity_field, average)


def roa(
    store: FundamentalStore,
    symbol: str,
    at: datetime,
    *,
    income_field: str = "IS_NET_INCOME",
    assets_field: str = "BS_TOTAL_ASSETS",
    average: bool = True,
) -> Decimal | None:
    """Return on assets: TTM ``income_field`` / (average) ``assets_field``."""
    return _return_on(store, symbol, at, income_field, assets_field, average)


def _margin(
    store: FundamentalStore, symbol: str, at: datetime, numerator: str, revenue: str
) -> Decimal | None:
    anchor = _anchor(store, symbol, numerator, at)
    if anchor is None:
        return None
    period, num = anchor
    return _ratio(num, ttm(store, symbol, revenue, at, period=period))


def gross_margin(
    store: FundamentalStore, symbol: str, at: datetime, *, revenue_field: str = "IS_NET_REVENUE"
) -> Decimal | None:
    """TTM gross profit / TTM net revenue."""
    return _margin(store, symbol, at, "IS_GROSS_PROFIT", revenue_field)


def operating_margin(
    store: FundamentalStore, symbol: str, at: datetime, *, revenue_field: str = "IS_NET_REVENUE"
) -> Decimal | None:
    """TTM operating profit / TTM net revenue."""
    return _margin(store, symbol, at, "IS_OPERATING_PROFIT", revenue_field)


def net_margin(
    store: FundamentalStore,
    symbol: str,
    at: datetime,
    *,
    income_field: str = "IS_NET_INCOME",
    revenue_field: str = "IS_NET_REVENUE",
) -> Decimal | None:
    """TTM profit after tax / TTM net revenue."""
    return _margin(store, symbol, at, income_field, revenue_field)


# --- leverage and liquidity -----------------------------------------------------------------------


def _same_period_ratio(
    store: FundamentalStore, symbol: str, at: datetime, num: str, den: str
) -> Decimal | None:
    visible_num = _visible(store, symbol, num, at)
    visible_den = _visible(store, symbol, den, at)
    for period in sorted(visible_num, reverse=True):
        if period in visible_den:
            return _ratio(visible_num[period], visible_den[period])
    return None


def debt_to_equity(store: FundamentalStore, symbol: str, at: datetime) -> Decimal | None:
    """Total liabilities / equity at the latest period where both are visible."""
    return _same_period_ratio(store, symbol, at, "BS_LIABILITIES", "BS_EQUITY")


def leverage(store: FundamentalStore, symbol: str, at: datetime) -> Decimal | None:
    """Equity multiplier: total assets / equity."""
    return _same_period_ratio(store, symbol, at, "BS_TOTAL_ASSETS", "BS_EQUITY")


def current_ratio(store: FundamentalStore, symbol: str, at: datetime) -> Decimal | None:
    """Current assets / current liabilities (DN template)."""
    return _same_period_ratio(store, symbol, at, "BS_CURRENT_ASSETS", "BS_CURRENT_LIABILITIES")


def interest_coverage(store: FundamentalStore, symbol: str, at: datetime) -> Decimal | None:
    """TTM (profit before tax + interest expense) / TTM interest expense."""
    anchor = _anchor(store, symbol, "IS_INTEREST_EXPENSE", at)
    if anchor is None:
        return None
    period, interest = anchor
    pbt = ttm(store, symbol, "IS_PROFIT_BEFORE_TAX", at, period=period)
    return None if pbt is None else _ratio(pbt + interest, interest)


def nim(
    store: FundamentalStore,
    symbol: str,
    at: datetime,
    *,
    earning_assets_field: str = "BS_TOTAL_ASSETS",
    average: bool = True,
) -> Decimal | None:
    """Net interest margin (TCTD): TTM net interest income / (average) earning assets.

    The statements carry no interest-earning-assets line, so the default denominator is total
    assets, a *proxy* that understates NIM; feed your own series through ``earning_assets_field``
    for the exact definition."""
    return _return_on(store, symbol, at, "IS_NET_INTEREST_INCOME", earning_assets_field, average)


# --- valuation ------------------------------------------------------------------------------------


def eps_ttm(
    store: FundamentalStore,
    symbol: str,
    at: datetime,
    *,
    shares: Decimal | int | str | None = None,
    income_field: str = "IS_NET_INCOME_PARENT",
) -> Decimal | None:
    """TTM earnings per share: ``TTM income / shares`` when ``shares`` is given, else the sum of
    the last four quarterly ``IS_EPS_BASIC`` values (which ignores share-count changes)."""
    if shares is None:
        return ttm(store, symbol, "IS_EPS_BASIC", at)
    return _ratio(ttm(store, symbol, income_field, at), Decimal(str(shares)))


def pe(
    store: FundamentalStore,
    symbol: str,
    at: datetime,
    *,
    price: Decimal | int | str,
    shares: Decimal | int | str,
    income_field: str = "IS_NET_INCOME_PARENT",
) -> Decimal | None:
    """Price / earnings: ``price x shares / TTM income``; ``None`` when TTM income is missing
    or not positive (a negative P/E is not meaningful)."""
    income = ttm(store, symbol, income_field, at)
    if income is None or not income > 0:
        return None
    return Decimal(str(price)) * Decimal(str(shares)) / income


def pb(
    store: FundamentalStore,
    symbol: str,
    at: datetime,
    *,
    price: Decimal | int | str,
    shares: Decimal | int | str,
    equity_field: str = "BS_EQUITY",
) -> Decimal | None:
    """Price / book: ``price x shares / equity`` at the latest visible period; ``None`` when
    equity is missing or not positive."""
    visible = _visible(store, symbol, equity_field, at)
    latest = _latest(visible)
    if latest is None or not visible[latest] > 0:
        return None
    return Decimal(str(price)) * Decimal(str(shares)) / visible[latest]


def fundamentals_snapshot(
    store: FundamentalStore,
    symbol: str,
    at: datetime,
    *,
    price: Decimal | int | str | None = None,
    shares: Decimal | int | str | None = None,
) -> dict[str, Decimal | None]:
    """Every ratio above that the store can supply at ``at`` (valuation only when both
    ``price`` and ``shares`` are given), keyed by name."""
    out: dict[str, Decimal | None] = {
        "roe": roe(store, symbol, at),
        "roa": roa(store, symbol, at),
        "gross_margin": gross_margin(store, symbol, at),
        "operating_margin": operating_margin(store, symbol, at),
        "net_margin": net_margin(store, symbol, at),
        "debt_to_equity": debt_to_equity(store, symbol, at),
        "leverage": leverage(store, symbol, at),
        "current_ratio": current_ratio(store, symbol, at),
    }
    if price is not None and shares is not None:
        out["pe"] = pe(store, symbol, at, price=price, shares=shares)
        out["pb"] = pb(store, symbol, at, price=price, shares=shares)
    return out


def ratio_series(
    store: FundamentalStore,
    symbol: str,
    times: Sequence[datetime],
    name: str = "roe",
) -> list[Decimal | None]:
    """Ratio ``name`` (``roe``, ``roa``, ``gross_margin``, ``operating_margin``, ``net_margin``,
    ``debt_to_equity``, ``leverage``, ``current_ratio``) at each decision time in ``times``."""
    funcs = {
        "roe": roe,
        "roa": roa,
        "gross_margin": gross_margin,
        "operating_margin": operating_margin,
        "net_margin": net_margin,
        "debt_to_equity": debt_to_equity,
        "leverage": leverage,
        "current_ratio": current_ratio,
    }
    if name not in funcs:
        raise ValueError(f"name must be one of {sorted(funcs)}")
    return [funcs[name](store, symbol, t) for t in times]


__all__ = [
    "DEFAULT_LAGS",
    "KINDS",
    "SOURCES",
    "FilingLags",
    "balance",
    "build_records",
    "current_ratio",
    "debt_to_equity",
    "eps_ttm",
    "fundamentals_snapshot",
    "gross_margin",
    "interest_coverage",
    "latest_period",
    "leverage",
    "net_margin",
    "nim",
    "operating_margin",
    "pb",
    "pe",
    "ratio_series",
    "roa",
    "roe",
    "statement_available_at",
    "ttm",
    "ytd_to_quarterly",
]
