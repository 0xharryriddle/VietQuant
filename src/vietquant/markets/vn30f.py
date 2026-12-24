"""VN30 index-futures lifecycle: settlement prices, expiry, position limits, margin.

What this module encodes, and where each rule was read (read 2026-11-27 unless stated):

* **Final settlement price (FSP)** - VSDC clearing rules, Decision 26/QD-HDTV of 2025-04-16, art. 23
  (:data:`SOURCES` ``vsdc_qd26``; the same text was art. 22 of Decision 12/QD-HDTV of 2023-08-10,
  ``vsdc_qd12``) and the HNX contract specification (``vpbanks_vn30f``, term 18): the plain
  arithmetic mean of the VN30 index over the **last 30 minutes** of the last trading day (15
  minutes of continuous matching, 14:15-14:30, plus the 15-minute closing call, 14:30-14:45),
  **after dropping the 3 highest and 3 lowest index values of the continuous session**, rounded to
  two decimals.  :func:`final_settlement_price`.
* **Daily settlement price (DSP)** - Decision 26 art. 23(2): VSDC computes it from the HNX trade
  prices; when they cannot be used it may substitute the theoretical price or another price
  approved by the SSC.  The method itself (annex 6 of Decision 26, annex 8 of Decision 12) is **not
  in any public text found** (searched thuvienphapluat.vn, caselaw.vn, vbma.org.vn, vsd.vn: the
  annexes are not reproduced); the volume-weighted average excluding opening-call (ATO) and
  negotiated trades was read in the thuvienphapluat.vn summary of Decision 12 annex 8 item 1
  (``vsdc_settlement``, secondary) and could not be re-read, so the method is **[unverified]**
  against the annex.  :func:`daily_settlement_price`.
* **Variation margin** - Circular 58/2021/TT-BTC art. 9 (via the same page): daily P&L is
  ``settlement - previous settlement`` for carried positions, ``settlement - trade price`` for
  positions opened that day, ``trade price - previous settlement`` for carried positions closed
  that day; on the last trading day the FSP replaces the DSP.  The cash-flow identity used by
  :func:`variation_margin` reproduces all four cases.
* **Last trading day / final settlement day** - contract spec terms 14-15: the third Thursday of
  the contract month (previous trading day if closed) and the next business day.
* **Position limits** - VSDC decides a limit per account type (individual, institution,
  professional securities investor) and per contract, with SSC approval (Decision 26 art. 27(1),
  Decision 12 art. 26(1)); VN30: **fewer than 5,000 / 10,000 / 20,000 contracts** (HNX spec,
  ``vpbanks_vn30f`` II.3; SSI's VSDC parameter table updated 2026-11-02, ``ssi_vsdc_params``).
  **Counting rule** (Decision 26 art. 27(2), identical in Decision 12 art. 26(2)): for an ordinary
  account opposite positions of the same expiry month are netted and dropped, and the remaining
  quantities are *summed over the expiry months*; for an omnibus ("tai khoan giao dich tong")
  account each expiry month counts the larger of its long and short quantity, summed over months.
  :func:`position_count` implements both; :func:`check_position_limit` takes that count.
  **Action levels** (art. 29): 80% and 90% of the limit are warnings to the clearing member, 100%
  ("reaches the limit") suspends the account and orders the position reduced within 3 working days;
  reaching the limit is a breach, which is why the bound is strict.  :func:`position_limit_status`.
  Only the VN30/VN100 values are sourced; the notice period for a changed limit differs by regime
  (30 days under Decision 12, 2 working days under Decision 26): :func:`clearing_regime`.
* **Margin** - initial margin ``IM = multiplier x contracts x price x rate``; maintenance
  ``MR = IM + variation-margin loss + delivery margin``.  The rate is set by VSDC, re-determined on
  the 1st, 10th and 20th of each month and published at least two working days before it applies
  (Decision 26 art. 5(1.1)).  **Margin monitoring is dated**: under Decision 12 (in force
  2023-08-10 to 2025-05-04; art. 13, and the margin-account rule of art. 5) VSDC watched the
  *collateral usage ratio* with levels reached at **80% (level 1), 90% (level 2) and 100% (level
  3)**, and an account could open new positions only while below level 3; under Decision 26 art.
  13 (from the KRX go-live, 2025-05-05) the test is
  *collateral against required margin* (``MR``) at 09:30, 14:00 and 16:30, an account with
  collateral below ``MR`` being suspended from opening positions.  :data:`MARGIN_USAGE_THRESHOLDS`
  keeps the 80/90/100% levels (Decision 12 art. 13; broker pages still list them after KRX, e.g.
  ``vpbanks_vn30f``).  "Reached" means ``>=``, which is what :func:`margin_status` uses.  Decision
  26 art. 5 builds the requirement from a *risk margin* (the VSDC rate less a hedge offset), a
  *parallel margin* and a *minimum margin per expiry month* (annex 2, not public); the single flat
  rate used here omits the last two (SSI lists 0.52% parallel margin and a 31,535,680 VND minimum
  per VN30 contract at 2026-11-02, a broker table, not modelled).  **Dated VSDC rates** (read by
  the 2026-12-18 review): 13% -> 17% from 2022-12-15 (``vsdc_im_2022``, published 2022-12-12),
  17% from 2024-08-16 (``vsdc_im_2024``) and 17% for every listed VN30/VN100 contract from
  2026-12-18 (``vsdc_im_2026``, published 2026-12-16); the notices of 2025-05-16 and 2025-07-18
  were not read.  The default schedule :data:`VN30F_IM_SCHEDULE` holds the 2026-12-18 entry, the
  only one under the current (post-KRX) fees; pass your own history to
  :func:`vn30f_margin_rulebook`.  :func:`vn30f_rulebook` (``get_rulebook("vn.vn30f")``) records
  the earlier rates as versions that are **not simulable**: before the KRX go-live the fees
  included a VSDC position-management fee per contract per account per day (``vps_fees_2023``),
  which :class:`~vietquant.markets.base.FeeSchedule` cannot express, and after it the rate of
  the period is not documented.  Brokers apply their own margin on top **[unverified]**: no
  VSDC text sets it, each broker's table does.
* **KRX go-live 2025-05-05** (HOSE notice, ``hose_krx_notice``; HNX investor note of 2025-04-28,
  ``hnx_krx_derivatives``): contract codes keep nine characters but become ``41I1F8000`` style
  (listed contracts keep their old code until expiry; :func:`vn30f_contract` handles both); an
  account restricted by VSDC is restricted by market, product or contract according to the
  violation, and may still place orders with the ``close out`` parameter; ATO/ATC priority, the
  display of periodic auctions and MTL turning into a limit order apply as on the stock market;
  the VSDC overnight position fee (2,550 VND/contract/account/day) disappeared and a clearing fee
  of 2,550 VND per matched contract applies (VNDirect, ``vndirect_krx``).  The exchange (2,700)
  and VSDC clearing (2,550) rates per contract are the Ministry of Finance's price schedule,
  Decision 1541/QD-BTC of 2025-04-29 (``mof_fees_1541``; rates read by the 2026-12-23 review in
  a legal-database copy, the signed PDF is a scan), still in force: Circular 125/2026/TT-BTC
  (from 2026-10-06, ``mof_circular_125_2026``) art. 3(2) keeps "mức giá dịch vụ quy định tại
  Quyết định số 1541/QĐ-BTC ... cho đến khi Bộ trưởng Bộ Tài chính ban hành văn bản mới".  The
  same schedule's VSDC fee for managing margin assets (0.0024% a month, at least 100,000 and at
  most 1,600,000 VND per account) is not modelled: ``FeeSchedule`` charges per fill only.  The
  order types of VN30F are LO, ATO, ATC, MTL,
  MOK and MAK, the last three in continuous trading only (MBS spec in :mod:`vietquant.markets.vn`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, time
from decimal import ROUND_HALF_UP, Decimal
from typing import NamedTuple
from zoneinfo import ZoneInfo

from vietquant.markets.base import MarketRules, TradingCalendar
from vietquant.markets.rulebook import Rulebook, RulebookDateError, RuleVersion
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
    ),  # secondary summary of VSDC Decision 12/QD-HDTV (2023) art. 22 + annex 8; Circular 58/2021
    "vsdc_qd26": (
        "https://hethongphapluat.com/quyet-dinh-26-qd-hdtv-nam-2025-ve-quy-che-bu-tru-va-thanh-toan-"
        "giao-dich-chung-khoan-phai-sinh-tai-tong-cong-ty-luu-ky-va-bu-tru-chung-khoan-viet-nam.html"
    ),  # VSDC Decision 26/QD-HDTV, 2025-04-16: clearing rules, effective at the KRX go-live;
    # arts 5, 13, 23, 27-29 (text also at https://vbma.org.vn/storage/legal-documents/April2025/)
    "vsdc_qd12": (
        "https://caselaw.vn/van-ban-phap-luat/584743-quyet-dinh-so-12-qd-hdtv-ngay-10-08-2023-ve-"
        "quy-che-bu-tru-va-thanh-toan-giao-dich-chung-khoan-phai-sinh-tai-tong-cong-ty-luu-ky-va-"
        "bu-tru-chung-khoan-viet-nam"
    ),  # VSDC Decision 12/QD-HDTV, 2023-08-10, effective on signing, replaced by Decision 26;
    # arts 13, 22, 26-28 (replaced Decision 61/QD-VSD of 2022-05-16, text not read)
    "hnx_krx_derivatives": (
        "https://owa.hnx.vn/ftp//PORTALNEW/HEADER_IMAGES/20250428/"
        "Luu%20y%20NDT%20mot%20so%20quy%20dinh%20ve%20giao%20dich%20CKPS%20tren%20he%20thong%20moi.pdf"
    ),  # HNX, investor note on derivatives trading on the new (KRX) system, 2025-04-28
    "hose_krx_notice": "https://www.phs.vn/cms/assets/0009fc3a-37d5-46b7-8e9e-ad64a28dead8",
    # HOSE notice (copy hosted by PHS): the new IT system operates from 2025-05-05
    "vndirect_krx": (
        "https://support.vndirect.com.vn/hc/vi/articles/46212519665689"
    ),  # broker FAQ of the KRX changes, items 7-10
    "ssi_vsdc_params": (
        "https://www.ssi.com.vn/khach-hang-ca-nhan/"
        "thong-so-quan-ly-tai-khoan-giao-dich-chung-khoan-phai-sinh"
    ),  # broker table of VSDC parameters, updated 2026-11-02 (position limits, 17% risk margin)
    "vpbanks_vn30f": VN_SOURCES["vpbanks_vn30f"],  # contract spec, limits, margin thresholds
    "yuanta_vn30f_margin_tax": VN_SOURCES["yuanta_vn30f_margin_tax"],  # IM 17%, tax formula
    "mbs_vn30f": VN_SOURCES["mbs_vn30f"],  # contract spec (2025)
    "vps_derivative_fees": VN_SOURCES["vps_derivative_fees"],  # per-contract fees from 2025-05-05
    "pit_derivatives_2026": VN_SOURCES["pit_derivatives_2026"],  # Circular 87/2026, 2026-07-01
    "vsdc_im_2022": "https://vsdc.vn/vi/ad/155124",
    # VSDC news of 2022-12-12: initial margin 13% -> 17% from 2022-12-15
    "vsdc_im_2024": "https://vsdc.vn/vi/ad/173906",
    # VSDC table of 2024-08-14: 17% from 2024-08-16 (VN30F2409, 2410, 2412, 2503)
    "vsdc_im_2026": VN_SOURCES["vsdc_im_2026"],
    # VSDC table of 2026-12-16: 17% for every listed VN30/VN100 contract from 2026-12-18
    "vps_fees_2023": (
        "https://images.vps.com.vn/2024/files/vps-bieu-phi-giao-dich-chung-khoan-phai-sinh-b7bd.pdf"
    ),  # VPS schedule applied from 2023-04-03 (before KRX): exchange 2,700 VND per contract,
    # VSDC position management 2,550 VND per contract per account per day, collateral
    # management 0.0024% a month (100,000 - 1,600,000 VND)
    "mof_fees_1541": (
        "https://luatvietnam.vn/chung-khoan/quyet-dinh-1541qd-btc-2025-ban-hanh-muc-gia-dich-vu-"
        "chung-khoan-tai-so-giao-dich-chung-khoan-viet-nam-399323-d1.html"
    ),  # MoF Decision 1541/QD-BTC, 2025-04-29, effective on signing: exchange 2,700 and VSDC
    # clearing 2,550 VND per VN30F contract; margin-asset management 0.0024% a month
    # (100,000 - 1,600,000 VND)
    "mof_circular_125_2026": "https://lsu.vn/van-ban/thong-tu-125-2026-tt-btc-bo-tai-chinh",
    # MoF Circular 125/2026/TT-BTC, effective 2026-10-06, art. 3(2): the exchanges and VSDC keep
    # the prices of Decision 1541/QD-BTC until the Minister issues a new text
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
#: First date ``vn.vn30f`` is documented in full: the VSDC initial-margin table effective
#: 2026-12-18 (published 2026-12-16), under the post-KRX fees.
VN30F_EPOCH = date(2026, 12, 18)
#: Dated initial-margin schedule with the sources each entry was read in (entries that apply to
#: the current profile's fees; see the module docstring for the earlier VSDC rates).
VN30F_IM_SCHEDULE: tuple[tuple[date, Decimal, tuple[str, ...]], ...] = (
    (VN30F_EPOCH, VN30F_MARGIN, (SOURCES["vsdc_im_2026"],)),
)


@dataclass(frozen=True, slots=True)
class ClearingRegime:
    """One VSDC clearing rulebook for index futures, in force from ``effective``.

    ``position_limit_notice`` is how long before a new position limit applies VSDC must publish
    it; ``margin_monitoring`` is what the intraday margin test compares.  Both were read in the
    decision's own text (``sources``).
    """

    effective: date
    decision: str
    position_limit_notice: str
    margin_monitoring: str
    sources: tuple[str, ...]


#: Dated VSDC clearing rulebooks.  Decision 12 was effective on signing (2023-08-10) and replaced
#: Decision 61/QD-VSD of 2022-05-16 (not read, so nothing is encoded before 2023-08-10).  Decision
#: 26 (signed 2025-04-16) takes effect when the new HOSE IT system operates; HOSE announced
#: 2025-05-05 for that (:data:`SOURCES` ``hose_krx_notice``): the two facts are from two sources.
CLEARING_REGIMES: tuple[ClearingRegime, ...] = (
    ClearingRegime(
        date(2023, 8, 10),
        "12/QD-HDTV",
        "30 days",
        "collateral usage ratio, levels reached at 80% / 90% / 100%",
        (SOURCES["vsdc_qd12"],),
    ),
    ClearingRegime(
        date(2025, 5, 5),
        "26/QD-HDTV",
        "2 working days",
        "collateral against required margin (MR), checked at 09:30, 14:00 and 16:30",
        (SOURCES["vsdc_qd26"], SOURCES["hose_krx_notice"]),
    ),
)


def clearing_regime(on: date) -> ClearingRegime:
    """The VSDC clearing rulebook in force on ``on``; ``RulebookDateError`` before 2023-08-10."""
    found = None
    for regime in CLEARING_REGIMES:
        if regime.effective <= on:
            found = regime
    if found is None:
        raise RulebookDateError(
            f"{on}: no VSDC clearing rulebook encoded before {CLEARING_REGIMES[0].effective}"
        )
    return found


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

    Source: secondary summary of VSDC Decision 12/QD-HDTV (2023) annex 8 item 1 (see the module
    docstring: annex 6 of Decision 26 is not public, so the method is **[unverified]**).  When no
    usable trade remains VSDC may use the
    theoretical price: pass it as ``fallback``, else ``ValueError``.
    """
    total_value = Decimal(0)
    total_volume = 0
    for raw in trades:
        trade = raw if isinstance(raw, SettlementTrade) else SettlementTrade(*raw)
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
    """Why a position count of ``position`` contracts breaches the limit, or ``None``.

    ``position`` is the count defined by VSDC (:func:`position_count`): for a single expiry month
    it is the absolute net position.  Reaching the limit is already the top action level of
    Decision 26 art. 29 (Decision 12 art. 28), so a count equal to the limit is refused.
    """
    limit = position_limit(investor_type)
    if abs(position) >= limit:
        return f"|position| {abs(position)} must be below the {investor_type} limit of {limit}"
    return None


def position_count(
    positions: Mapping[object, tuple[int, int]],
    *,
    omnibus: bool = False,
) -> int:
    """Contracts VSDC counts against the limit, from ``{expiry_month: (long, short)}``.

    Ordinary account (Decision 26 art. 27(2)(a)): opposite positions of the same expiry month
    are netted and dropped, so a month counts ``|long - short|``, and the months are summed.
    Omnibus account (art. 27(2)(b)): a month counts ``max(long, short)``, summed over months.
    Both assume the contracts share the underlying and the multiplier (VN30 contracts do).
    """
    total = 0
    for month, (long, short) in positions.items():
        for name, qty in (("long", long), ("short", short)):
            if isinstance(qty, bool) or not isinstance(qty, int) or qty < 0:
                raise ValueError(f"{name} quantity of {month!r} must be a nonnegative integer")
        total += max(long, short) if omnibus else abs(long - short)
    return total


def position_limit_status(investor_type: str, count: int) -> str:
    """VSDC action level of a position ``count`` (Decision 26 art. 29; Decision 12 art. 28):
    ``"ok"`` below 80% of the limit, ``"warning1"`` from 80%, ``"warning2"`` from 90% (both only
    notify the clearing member) and ``"breach"`` from 100% (trading suspended, position to be
    reduced within 3 working days)."""
    limit = position_limit(investor_type)
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a nonnegative integer")
    if count >= limit:
        return "breach"
    if count * 10 >= limit * 9:
        return "warning2"
    if count * 10 >= limit * 8:
        return "warning1"
    return "ok"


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
    ``"liquidate"`` from 100%: VSDC levels 1, 2 and 3 are *reached* at 80%, 90% and 100%
    (Decision 12 art. 13, in force 2023-08-10 to 2025-05-04), hence ``>=``.  From 2025-05-05 VSDC
    tests collateral against the required margin instead (Decision 26 art. 13; see
    :func:`clearing_regime`); the labels are this module's."""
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
    :data:`VN30F_IM_SCHEDULE` (a single sourced entry, 17% from 2026-12-18, so dates before it
    raise ``RulebookDateError``: add earlier entries yourself with their sources).  A version
    changes ``margin`` and the income-tax part of ``fees.commission_bps``, which is
    ``10 bps x rate / 2``; everything else is ``base`` (default: the current profile), so an
    entry before the KRX go-live (2025-05-05) carries the post-KRX fees: the caller vouches for
    them.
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


_PRE_KRX_FEES = (
    "fees before the KRX go-live (2025-05-05): exchange fee 2,700 VND per contract, VSDC "
    "position-management fee 2,550 VND per contract per account per day and collateral-management "
    "fee 0.0024% a month (VPS schedule applied from 2023-04-03); FeeSchedule charges per fill "
    "only, so the period cannot be simulated"
)


def _record(latest: MarketRules, effective: date, margin: Decimal) -> MarketRules:
    note = (
        f"Historical vn.vn30f record from {effective}: VSDC initial margin {margin:.0%}. Not "
        "simulable (RuleVersion.unsupported); every other field is the current profile's."
    )
    return replace(latest, margin=margin, notes=(note,))


def vn30f_rulebook(latest: MarketRules) -> Rulebook:
    """``get_rulebook("vn.vn30f")``: the VSDC initial-margin history, ending at ``latest``.

    * 2022-12-15 (13% -> 17%) and 2024-08-16 (17%): the documented VSDC rates, recorded but
      **not simulable** (pre-KRX per-day position fee, :data:`SOURCES` ``vps_fees_2023``);
    * 2025-05-05 (KRX go-live: the per-fill clearing fee replaces the position fee): not
      simulable either, because the rate of the period is not documented (VSDC re-determines it
      on the 1st, 10th and 20th of each month; the notices of 2025-05-16 and 2025-07-18 were
      not read);
    * 2026-12-18 (:data:`VN30F_EPOCH`): the current profile, documented in full.

    Dates before 2022-12-15 raise :class:`RulebookDateError` and the three records
    :class:`~vietquant.markets.rulebook.RulebookCoverageError`, naming why; simulating today's
    rules on those dates is an explicit choice (``get_rulebook("vn.vn30f", policy="current")``).
    """
    s = SOURCES
    rate = Decimal("0.17")
    krx = (
        "the VSDC initial margin of the period is not documented: VSDC re-determines it on the "
        "1st, 10th and 20th of each month and the notices of 2025-05-16 and 2025-07-18 were not "
        "read",
    )
    return Rulebook(
        latest.id,
        [
            RuleVersion.partial(
                date(2022, 12, 15),
                _record(latest, date(2022, 12, 15), rate),
                ("margin",),
                (s["vsdc_im_2022"], s["vps_fees_2023"]),
                "VSDC initial margin 13% -> 17%",
                published=date(2022, 12, 12),
                unsupported=(_PRE_KRX_FEES,),
                simulable=False,
            ),
            RuleVersion.partial(
                date(2024, 8, 16),
                _record(latest, date(2024, 8, 16), rate),
                ("margin",),
                (s["vsdc_im_2024"], s["vps_fees_2023"]),
                "VSDC initial margin 17% (table of 2024-08-14)",
                published=date(2024, 8, 14),
                unsupported=(_PRE_KRX_FEES,),
                simulable=False,
            ),
            RuleVersion.partial(
                date(2025, 5, 5),
                replace(latest, notes=("Historical vn.vn30f record from 2025-05-05.",)),
                (),
                (s["hnx_krx_derivatives"], s["vndirect_krx"], s["vps_derivative_fees"]),
                "KRX go-live: a clearing fee of 2,550 VND per matched contract replaces the VSDC "
                "position-management fee",
                unsupported=krx,
                simulable=False,
            ),
            RuleVersion(
                VN30F_EPOCH,
                latest,
                (
                    s["vsdc_im_2026"],
                    s["vps_derivative_fees"],
                    s["mof_fees_1541"],
                    s["mof_circular_125_2026"],
                    s["pit_derivatives_2026"],
                    s["mbs_vn30f"],
                    s["vpbanks_vn30f"],
                ),
                "VSDC initial margin 17% for every listed contract (table effective 2026-12-18); "
                "per-contract fees after KRX; income tax 0.1% x price x multiplier x margin / 2 "
                "per fill (Circular 87/2026/TT-BTC)",
                published=date(2026, 12, 16),
            ),
        ],
        before=(
            "The VSDC initial margin was 13% until 2022-12-14 (VSDC notice of 2022-12-12); "
            "earlier VN30F history is not encoded."
        ),
    )


__all__ = [
    "CLEARING_REGIMES",
    "FSP_TRIM",
    "MARGIN_USAGE_THRESHOLDS",
    "POSITION_LIMITS",
    "SOURCES",
    "VN30F_EPOCH",
    "VN30F_IM_SCHEDULE",
    "ClearingRegime",
    "SettlementTrade",
    "Vn30fContract",
    "check_position_limit",
    "clearing_regime",
    "daily_settlement_price",
    "final_settlement_price",
    "initial_margin",
    "maintenance_margin",
    "margin_status",
    "margin_usage",
    "position_count",
    "position_limit",
    "position_limit_status",
    "trading_days_to_expiry",
    "variation_margin",
    "vn30f_contract",
    "vn30f_margin_rulebook",
    "vn30f_rulebook",
]
