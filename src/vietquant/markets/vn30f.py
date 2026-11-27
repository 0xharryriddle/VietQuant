"""VN30 index-futures lifecycle: settlement prices, expiry, position limits, margin.

What this module encodes, and where each rule was read (all read 2026-11-27):

* **Final settlement price (FSP)** - VSDC clearing rules, Decision 12/QD-HDTV (2023), art. 22,
  as summarised at thuvienphapluat.vn (:data:`SOURCES` ``vsdc_settlement``) and in the HNX
  contract specification (``vpbanks_vn30f``, term 18): the plain arithmetic mean of the VN30
  index over the **last 30 minutes** of the last trading day (15 minutes of continuous
  matching, 14:15-14:30, plus the 15-minute closing call, 14:30-14:45), **after dropping the 3
  highest and 3 lowest index values of the continuous session**, rounded to two decimals.
  :func:`final_settlement_price`.
* **Daily settlement price (DSP)** - the same decision, annex 8 item 1: the volume-weighted
  average price of the day's trades **excluding opening-call (ATO) trades and negotiated
  trades**, two decimals; if the traded prices cannot be used VSDC may substitute the
  theoretical price or another price approved by the SSC.  Only that first item of annex 8
  was read, so any further window or filter in the annex is **[unverified]**.
  :func:`daily_settlement_price`.
* **Variation margin** - Circular 58/2021/TT-BTC art. 9 (via the same page): daily P&L is
  ``settlement - previous settlement`` for carried positions, ``settlement - trade price`` for
  positions opened that day, ``trade price - previous settlement`` for carried positions closed
  that day; on the last trading day the FSP replaces the DSP.  The cash-flow identity used by
  :func:`variation_margin` reproduces all four cases.
* **Last trading day / final settlement day** - contract spec terms 14-15: the third Thursday of
  the contract month (previous trading day if closed) and the next business day.
* **Position limits** - ``vpbanks_vn30f`` section II.3: fewer than 5,000 contracts per account
  for individuals, fewer than 10,000 for institutions and fewer than 20,000 for professional
  securities investors.  Whether the limit is on the net position or on each direction is not
  stated: :func:`check_position_limit` applies it to the absolute net position **[unverified]**.
* **Margin** - initial margin ``IM = multiplier x contracts x price x rate``; maintenance
  ``MR = IM + variation-margin loss + delivery margin``; collateral-usage thresholds 80% (safe),
  90% (top-up) and 100% (action) (VSDC, via ``vpbanks_vn30f``).  The rate is set by VSDC and
  announced on the 1st, 10th and 20th of each month, at least two business days before it
  applies.  Only the 17% rate effective 2025-10-10 (Yuanta) is sourced in this repository, so
  the dated schedule :data:`VN30F_IM_SCHEDULE` has that one entry; pass your own history to
  :func:`vn30f_margin_rulebook`.  Brokers apply their own margin on top **[unverified]**.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from decimal import ROUND_HALF_UP, Decimal
from typing import NamedTuple
from zoneinfo import ZoneInfo

from vietquant.markets.base import MarketRules, TradingCalendar
from vietquant.markets.rulebook import Rulebook, RuleVersion
from vietquant.markets.vn import (
    SOURCES as VN_SOURCES,
)
from vietquant.markets.vn import (
    VN30F_MARGIN,
    vn30f,
    vn30f_expiry,
    vn30f_symbol,
)

SOURCES: dict[str, str] = {
    "vsdc_settlement": (
        "https://thuvienphapluat.vn/chinh-sach-phap-luat-moi/vn/ho-tro-phap-luat/tai-chinh/60819/"
        "quy-dinh-ve-gia-thanh-toan-cuoi-ngay-va-gia-thanh-toan-cuoi-cung-cua-hop-dong-tuong-lai-"
        "trong-giao-dich-chung-khoan-phai-sinh"
    ),  # VSDC Decision 12/QD-HDTV (2023) art. 22 + annex 8; Circular 58/2021/TT-BTC art. 9
    "vpbanks_vn30f": VN_SOURCES["vpbanks_vn30f"],  # contract spec, limits, margin thresholds
    "yuanta_vn30f_margin_tax": VN_SOURCES["yuanta_vn30f_margin_tax"],  # IM 17% from 2025-10-10
}

_TZ = ZoneInfo("Asia/Ho_Chi_Minh")

#: Last 30 minutes of the last trading day: 15 min continuous + 15 min closing call.
FSP_WINDOW_START = time(14, 15)
FSP_CONTINUOUS_END = time(14, 30)
FSP_WINDOW_END = time(14, 45)
#: Index values dropped from each end of the continuous part.
FSP_TRIM = 3
#: ``Decimal`` places of settlement prices (VSDC rounds to two decimals).
SETTLEMENT_DIGITS = 2

#: Position limit per account, as a strict upper bound (the spec says "under N contracts").
POSITION_LIMITS: dict[str, int] = {
    "individual": 5_000,
    "institution": 10_000,
    "professional": 20_000,
}
#: Collateral-usage thresholds (VSDC): safe below the first, top-up from the second, action
#: from the third.
MARGIN_USAGE_THRESHOLDS = (Decimal("0.80"), Decimal("0.90"), Decimal("1.00"))
#: Dated initial-margin schedule with the sources each entry was read in.
VN30F_IM_SCHEDULE: tuple[tuple[date, Decimal, tuple[str, ...]], ...] = (
    (
        date(2025, 10, 10),
        VN30F_MARGIN,
        (SOURCES["yuanta_vn30f_margin_tax"], SOURCES["vpbanks_vn30f"]),
    ),
)


def _dec(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal | int | float | str):
        raise TypeError(f"{name} must be a number")
    out = Decimal(str(value)) if isinstance(value, float) else Decimal(value)
    if not out.is_finite():
        raise ValueError(f"{name} must be finite")
    return out


def _round(value: Decimal, digits: int | None) -> Decimal:
    if digits is None:
        return value
    return value.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)


# --- final settlement price ----------------------------------------------------------------------


def _clock(stamp: datetime | time, day: date | None) -> time | None:
    """Venue-local time of day of ``stamp``, or ``None`` if it is on another day than ``day``."""
    if isinstance(stamp, datetime):
        local = stamp.astimezone(_TZ) if stamp.tzinfo is not None else stamp
        if day is not None and local.date() != day:
            return None
        return local.time()
    if isinstance(stamp, time):
        return stamp
    raise TypeError("tick timestamps must be datetime or time")


def final_settlement_price(
    ticks: Iterable[tuple[datetime | time, Decimal | int | float | str]],
    *,
    day: date | None = None,
    window_start: time = FSP_WINDOW_START,
    continuous_end: time = FSP_CONTINUOUS_END,
    window_end: time = FSP_WINDOW_END,
    trim: int = FSP_TRIM,
    digits: int | None = SETTLEMENT_DIGITS,
) -> Decimal:
    """Final settlement price of a VN30F contract from the VN30 index tape of its last day.

    ``ticks`` are ``(timestamp, index_value)``; a timestamp is a ``datetime`` (aware ones are
    read in Asia/Ho_Chi_Minh; ``day`` keeps only that date) or a venue-local ``time``.
    Values with ``window_start <= t < continuous_end`` are the continuous-session values; those
    with ``continuous_end <= t <= window_end`` are the closing-call values.  The ``trim``
    highest and ``trim`` lowest *continuous* values are dropped (ties are interchangeable, the
    result does not depend on which equal value goes), and the result is the simple mean of
    everything that remains, rounded half-up to ``digits`` decimals (``None``: exact).

    Raises ``ValueError`` when the continuous part has no more than ``2 * trim`` values or the
    closing part is empty, because VSDC's definition then cannot be applied.
    """
    if isinstance(trim, bool) or not isinstance(trim, int) or trim < 0:
        raise ValueError("trim must be a nonnegative integer")
    if not window_start < continuous_end <= window_end:
        raise ValueError("need window_start < continuous_end <= window_end")
    continuous: list[Decimal] = []
    closing: list[Decimal] = []
    for stamp, value in ticks:
        t = _clock(stamp, day)
        if t is None or not window_start <= t <= window_end:
            continue
        v = _dec(value, "index value")
        if not v > 0:
            raise ValueError("index values must be positive")
        (continuous if t < continuous_end else closing).append(v)
    if len(continuous) <= 2 * trim:
        raise ValueError(
            f"need more than {2 * trim} continuous-session index values in "
            f"[{window_start}, {continuous_end}), got {len(continuous)}"
        )
    if not closing:
        raise ValueError(f"no closing-call index value in [{continuous_end}, {window_end}]")
    continuous.sort()
    kept = continuous[trim : len(continuous) - trim] + closing
    return _round(sum(kept, Decimal(0)) / len(kept), digits)


class SettlementTrade(NamedTuple):
    """A VN30F trade for :func:`daily_settlement_price`."""

    price: Decimal | int | float | str
    volume: int
    opening_auction: bool = False
    negotiated: bool = False


def daily_settlement_price(
    trades: Iterable[SettlementTrade | tuple],
    *,
    fallback: Decimal | int | float | str | None = None,
    digits: int | None = SETTLEMENT_DIGITS,
) -> Decimal:
    """Daily settlement price: volume-weighted mean price, excluding ATO and negotiated trades.

    Source: VSDC Decision 12/QD-HDTV (2023) annex 8 item 1 (see the module docstring; the rest
    of the annex is **[unverified]**).  When no usable trade remains VSDC may use the
    theoretical price: pass it as ``fallback``, else ``ValueError``.
    """
    total_value = Decimal(0)
    total_volume = 0
    for raw in trades:
        trade = SettlementTrade(*raw)
        if isinstance(trade.volume, bool) or not isinstance(trade.volume, int) or trade.volume <= 0:
            raise ValueError("trade volume must be a positive integer")
        price = _dec(trade.price, "price")
        if not price > 0:
            raise ValueError("trade price must be positive")
        if trade.opening_auction or trade.negotiated:
            continue
        total_value += price * trade.volume
        total_volume += trade.volume
    if not total_volume:
        if fallback is None:
            raise ValueError("no continuous or closing trade to settle on; pass fallback=")
        return _round(_dec(fallback, "fallback"), digits)
    return _round(total_value / total_volume, digits)


def variation_margin(
    previous_position: int,
    previous_settlement: Decimal | int | str,
    settlement: Decimal | int | str,
    fills: Iterable[tuple[int, Decimal | int | str]] = (),
    *,
    multiplier: Decimal | int = Decimal(100_000),
) -> Decimal:
    """Variation margin (VND, positive = gain) of one day for one contract.

    ``previous_position`` is the signed position carried in (valued at ``previous_settlement``,
    already settled), ``fills`` are the day's ``(signed_quantity, price)`` trades and
    ``settlement`` the day's DSP (or the FSP on the last trading day).  The result is the
    cash-flow identity ``q_end * settlement - q_prev * previous_settlement - sum(q_i * p_i)``
    times the multiplier, which equals the Circular 58/2021 cases: carried positions earn
    ``settlement - previous settlement``, positions opened that day ``settlement - price``,
    carried positions closed that day ``price - previous settlement`` and same-day round trips
    ``exit - entry``.
    """
    prev_s, today = _dec(previous_settlement, "previous_settlement"), _dec(settlement, "settlement")
    end = previous_position
    cash = Decimal(0)
    for quantity, price in fills:
        if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity == 0:
            raise ValueError("fill quantity must be a nonzero integer")
        end += quantity
        cash += quantity * _dec(price, "fill price")
    return (end * today - previous_position * prev_s - cash) * _dec(multiplier, "multiplier")


# --- contract lifecycle --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Vn30fContract:
    """One contract month with its legacy/KRX codes and key dates."""

    year: int
    month: int
    symbol: str
    krx_symbol: str
    last_trading_day: date
    final_settlement_date: date


def _calendar() -> TradingCalendar:
    from vietquant.markets import get_market

    return get_market("vn.vn30f").calendar


def vn30f_contract(year: int, month: int, calendar: TradingCalendar | None = None) -> Vn30fContract:
    """Codes, last trading day (third Thursday, rolled back if closed) and final settlement
    day (the next business day) of the ``year``/``month`` contract (contract spec terms 14-15)."""
    cal = calendar or _calendar()
    last = vn30f_expiry(year, month, cal)
    return Vn30fContract(
        year,
        month,
        vn30f_symbol(year, month, "legacy"),
        vn30f_symbol(year, month, "krx"),
        last,
        cal.next_trading_day(last),
    )


def trading_days_to_expiry(
    on: date, year: int, month: int, calendar: TradingCalendar | None = None
) -> int:
    """Trading days from ``on`` (exclusive) to the contract's last trading day (inclusive);
    0 on the last day, negative after it."""
    cal = calendar or _calendar()
    last = vn30f_expiry(year, month, cal)
    if on <= last:
        return len(cal.trading_days(on, last)) - (1 if cal.is_trading_day(on) else 0)
    return -(len(cal.trading_days(last, on)) - (1 if cal.is_trading_day(last) else 0))


# --- position limits and margin ------------------------------------------------------------------


def position_limit(investor_type: str) -> int:
    """Strict upper bound of contracts per account: 5,000 / 10,000 / 20,000 for
    ``"individual"`` / ``"institution"`` / ``"professional"`` investors."""
    try:
        return POSITION_LIMITS[investor_type]
    except KeyError:
        raise ValueError(f"investor_type must be one of {sorted(POSITION_LIMITS)}") from None


def check_position_limit(investor_type: str, position: int) -> str | None:
    """Why a position of ``position`` contracts breaches the limit, or ``None``.

    The spec says holdings must be *under* the number, so a net position of exactly the limit is
    refused.  Treating the limit as one on the absolute net position is **[unverified]**.
    """
    limit = position_limit(investor_type)
    if abs(position) >= limit:
        return f"|position| {abs(position)} must be below the {investor_type} limit of {limit}"
    return None


def initial_margin(
    price: Decimal | int | str,
    contracts: int,
    rate: Decimal | str | float = VN30F_MARGIN,
    multiplier: Decimal | int = Decimal(100_000),
) -> Decimal:
    """``IM = multiplier x contracts x price x rate`` in VND (``price`` is the last trade price,
    or the settlement price at end of day)."""
    r = _dec(rate, "rate")
    if not Decimal(0) < r <= 1:
        raise ValueError("rate must be in (0, 1]")
    return _dec(multiplier, "multiplier") * abs(contracts) * _dec(price, "price") * r


def maintenance_margin(
    initial: Decimal | int,
    variation_loss: Decimal | int = 0,
    delivery_margin: Decimal | int = 0,
) -> Decimal:
    """``MR = IM + variation-margin loss + delivery margin`` (``variation_loss`` >= 0 is the
    day's net loss; gains do not reduce it)."""
    loss, dm = _dec(variation_loss, "variation_loss"), _dec(delivery_margin, "delivery_margin")
    if loss < 0 or dm < 0:
        raise ValueError("variation_loss and delivery_margin must be nonnegative")
    return _dec(initial, "initial") + loss + dm


def margin_usage(required: Decimal | int, collateral: Decimal | int) -> Decimal:
    """Collateral usage ``required / collateral`` (``Infinity`` when collateral is not positive)."""
    req, col = _dec(required, "required"), _dec(collateral, "collateral")
    if col <= 0:
        return Decimal("Infinity")
    return req / col


def margin_status(usage: Decimal | float) -> str:
    """``"safe"`` below 80% usage, ``"warning"`` from 80%, ``"top_up"`` from 90% and
    ``"liquidate"`` from 100% (VSDC thresholds; the exact boundary semantics are
    **[unverified]**)."""
    u = _dec(usage, "usage") if not isinstance(usage, Decimal) else usage
    safe, top_up, act = MARGIN_USAGE_THRESHOLDS
    if u < safe:
        return "safe"
    if u < top_up:
        return "warning"
    if u < act:
        return "top_up"
    return "liquidate"


def vn30f_margin_rulebook(
    schedule: Sequence[tuple[date, Decimal | str, Sequence[str]]] | None = None,
    *,
    base: MarketRules | None = None,
) -> Rulebook:
    """Rulebook of ``vn.vn30f`` with one version per initial-margin change.

    Each entry is ``(effective_date, rate, sources)``; the default is
    :data:`VN30F_IM_SCHEDULE` (a single sourced entry, 17% from 2025-10-10, so dates before it
    raise ``RulebookDateError``: add earlier entries yourself with their sources).  A version
    changes ``margin`` and the income-tax part of ``fees.commission_bps``, which is
    ``10 bps x rate / 2``; everything else is ``base`` (default: the current profile).
    """
    rules = base or vn30f()
    entries = VN30F_IM_SCHEDULE if schedule is None else tuple(schedule)
    versions = []
    for effective, rate, sources in entries:
        r = _dec(rate, "rate")
        if not Decimal(0) < r <= 1:
            raise ValueError("rate must be in (0, 1]")
        fees = replace(rules.fees, commission_bps=Decimal(10) * r / 2)
        versions.append(
            RuleVersion(
                effective,
                replace(rules, margin=r, fees=fees),
                tuple(sources),
                f"initial margin {r:.2%} (VSDC rate; income tax 0.1% x rate / 2 per fill)",
            )
        )
    return Rulebook(rules.id, versions)


__all__ = [
    "FSP_TRIM",
    "MARGIN_USAGE_THRESHOLDS",
    "POSITION_LIMITS",
    "SOURCES",
    "VN30F_IM_SCHEDULE",
    "SettlementTrade",
    "Vn30fContract",
    "check_position_limit",
    "daily_settlement_price",
    "final_settlement_price",
    "initial_margin",
    "maintenance_margin",
    "margin_status",
    "margin_usage",
    "position_limit",
    "trading_days_to_expiry",
    "variation_margin",
    "vn30f_contract",
    "vn30f_margin_rulebook",
]
