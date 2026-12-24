"""Vietnam venue profiles as of December 2026: HOSE, HNX, UPCoM and the VN30 futures (VN30F).

``get_market("vn.hose")`` etc. return :class:`~vietquant.markets.base.MarketRules`.  All prices
are in **VND** (index points for VN30F).  Public data feeds often quote stock prices in
*thousands* of VND (``25.35`` means 25,350 VND); convert with :func:`to_vnd` before using these
rules, and :func:`from_vnd` to go back.

Rules per venue (each read in an exchange or broker/exchange summary on 2026-11-20; the keys
in brackets index :data:`SOURCES`, whose URLs are repeated in each profile's ``notes``):

* **HOSE** ``vn.hose`` [hose_rules, acbs_hnx_hose_upcom]: band +-7%; first listing day and
  return after a 25+ trading-day suspension +-20%; tick <10,000 VND 10, 10,000-49,950 VND 50,
  >=50,000 VND 100 (ETF/CW: 10); board lot 100, odd lots 1-99 on a separate board; max 500,000
  per board-lot order; ATO 09:00-09:15, continuous 09:15-11:30 and 13:00-14:30, ATC
  14:30-14:45 (no PLO); LO, ATO, ATC, MTL; T+2.  The unfilled part of an MTL order rests as a
  limit order one tick past its last fill, inside the band [hose_order_rules_2025]; the HNX and
  VN30F rules say the same [mbs_hnx_2025, mbs_vn30f].
* **HNX** ``vn.hnx`` [ssi_hnx, sbs_hnx, acbs_hnx_hose_upcom]: band +-10%, first day +-30%; tick
  100 VND; lot 100 / odd 1-99; continuous 09:00-11:30 and 13:00-14:30, ATC 14:30-14:45, PLO
  14:45-15:00; LO, MTL, MOK, MAK, ATC, PLO; T+2.  The share market's last session was
  2026-12-23: every listed share moved to HOSE (see below).
* **UPCoM** ``vn.upcom`` [vnx_upcom_2026, ssi_upcom, acbs_hnx_hose_upcom]: band +-15%, first day
  +-40%; tick 100 VND; lot 100 / odd 1-99; continuous 09:00-11:30 and 13:00-15:00; LO only; T+2.
  The wide band after a pause needs *more than* 25 trading days without a trade
  (``wide_band_after_days=26``); HOSE and HNX need 25 or more days of suspension.
* **VN30F** ``vn.vn30f`` [mbs_vn30f, vpbanks_vn30f, vsdc_im_2026, yuanta_vn30f_margin_tax]:
  band +-7% of the reference (previous settlement price); tick 0.1 point; multiplier 100,000 VND
  per point; max 500 contracts per order; ATO 08:45-09:00, continuous 09:00-11:30 and
  13:00-14:30, ATC 14:30-14:45; LO, ATO, ATC, MTL, MOK, MAK; daily mark-to-market; initial
  margin 17% (VSDC table effective 2026-12-18).
* **Stocks, all venues**: short selling not allowed; shares bought are sellable only after
  settlement; default costs 15 bps commission (broker default) and 10 bps sale tax (0.1%
  personal income tax).  **VN30F** costs: 7,250 VND per contract (exchange 2,700 + VSDC 2,550 +
  broker 2,000, VPS schedule) plus 0.85 bps income tax per fill [vps_derivative_fees,
  pit_derivatives_2026].

Honest limits: broker commissions, margins and per-contract broker fees are *broker-specific
defaults*, not exchange rules.  The caps on single orders for HNX and UPCoM were not stated in
the 2025-26 sources read, so ``max_order_quantity`` is ``None`` there.  Ex-rights-day bands and
negotiated (block) trades are not modelled; restricted-stock periodic auctions live in
:mod:`vietquant.markets.vn_status`, covered-warrant limits in :mod:`vietquant.markets.vn_cw`
and ETFs in :func:`hose_etf`.  All 299 HNX-listed shares move to HOSE: last HNX session
2026-12-23, suspended 2026-12-24/25, first HOSE session 2026-12-28 (VNX Decision 122/QD-SGDCKVN
of 2026-12-22).  ``vn.hnx`` describes the HNX share market up to its last session;
``get_rulebook("vn.hnx")`` refuses every order from 2026-12-24 (a ``suspended`` version), and a
mover across the date takes :func:`vietquant.markets.vn_history.hnx_to_hose`.  UPCoM and VN30F
stay on HNX.

These profiles are the *current* rules.  Dated changes read in sources (settlement, lot, odd-lot
board, order types, the HNX -> HOSE transfer) live in :mod:`vietquant.markets.vn_history` and are
served by ``get_rulebook``; ``get_market`` always returns the latest version.

Holidays and the lunar calendar live in :mod:`vietquant.markets.vn_calendar`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, time, timedelta
from decimal import Decimal

from vietquant.core.domain import Side
from vietquant.markets.base import (
    FeeSchedule,
    MarketRules,
    Phase,
    PriceBand,
    Session,
    TickLadder,
    TradingCalendar,
)
from vietquant.markets.vn_calendar import vn_trading_calendar

#: Where each rule comes from; keys are used in the profiles' notes.
SOURCES: dict[str, str] = {
    "hose_rules": (
        "https://staticfile.hsx.vn/Uploads/UploadDocuments/2453338/"
        "HTGD_Quy%20dinh%20can%20biet%20khi%20GDCK%20tren%20HOSE_T2.2026.pdf"
    ),  # HOSE, Feb 2026: sessions, lots, max order, ticks, +-7%/+-20%, order types, T+2
    "hose_order_rules_2025": (
        "https://staticfile.hsx.vn/Uploads/News/437a3bc734a845fc853283b0c627a593/20250429_20250429"
        "%20-%20HOSE%20-%20Quy%20dinh%20giao%20dich%20dang%20website%20HOSE.pdf"
    ),  # HOSE trading rules for the KRX go-live, 2025-04-29 (read 2026-12-22): section 1.1 the
    # call-auction price rule (a)-(d) with two worked examples, section 6 the recorded price of
    # ATO/ATC orders and the MTL remainder.  Article 22.2 of Decision 22/QD-HDTV of 2026-03-16
    # (vn_exchange_decision_22_2026) has the same wording (2026-12-18 review).
    "acbs_hnx_hose_upcom": "https://acbs.com.vn/acbsmedia/2026/09/Giao-dich-chung-khoanco-phieu-Trai-phieu.pdf",
    "ssi_hnx": "https://www.ssi.com.vn/khach-hang-ca-nhan/quy-dinh-giao-dich-tai-hnx",
    "mbs_hnx_2025": (
        "https://www.mbs.com.vn/files/uploads/2025/12/"
        "Quy-dinh-giao-dich-chung-khoan-co-so-HNX.3.12.2025.pdf"
    ),  # HNX trading rules, 2025-12-03 (read 2026-12-22): section 5.2, the MTL remainder
    "ssi_upcom": "https://www.ssi.com.vn/khach-hang-ca-nhan/quy-dinh-giao-dich-tai-upcom",
    "sbs_hnx": "https://sbsc.com.vn/ho-tro/quy-dinh-giao-dich-san-hnx",
    "mbs_vn30f": "https://www.mbs.com.vn/files/uploads/2025/05/1.-Quy-dinh-giao-dich-hdtl-csvn30.pdf",
    "vpbanks_vn30f": "https://hdsd.vpbanks.com.vn/phai-sinh/quy-dinh-giao-dich-phai-sinh/quy-dinh-ve-hdtl-chi-so-vn30",
    "yuanta_vn30f_margin_tax": (
        "https://support.yuanta.com.vn/support/hop-dong-tuong-lai/"
        "dieu-kien-dieu-khoan-giao-dich-chung-khoan-phai-sinh-25"
    ),  # IM 17%, personal income tax formula, position limits (read 2026-11; the page's
    # effective date is not verified)
    "vsdc_im_2026": "https://vsdc.vn/vi/ad/204054",
    # VSDC table published 2026-12-16: initial margin 17% for every listed VN30/VN100 contract
    # from 2026-12-18
    "vps_derivative_fees": (
        "https://images.vps.com.vn/2025/files/bieu-phi-giao-dich-chung-khoan-phai-sinh-05052025-cd8e.pdf"
    ),  # exchange 2,700 + VSDC clearing 2,550 + broker 2,000 VND/contract (<200 contracts/day)
    "pit_derivatives_2026": (
        "https://luatvietnam.vn/tin-van-ban-moi/"
        "tu-01-7-2026-thue-tncn-voi-chuyen-nhuong-chung-khoan-phai-sinh-la-01-moi-lan-chuyen-nhuong-186-110281-article.html"
    ),  # Circular 87/2026/TT-BTC, effective 2026-07-01
    "hnx_to_hose_2026": (
        "https://vietstock.vn/2026/11/"
        "co-phieu-hnx-chuyen-sang-hose-thong-nhat-bien-do-gia-nghien-cuu-giao-dich-xuyen-trua-143-1516078.htm"
    ),  # HNX stocks move to HOSE on 2026-12-28; T+0 under study
    "holidays": "https://vietstock.vn/2025/12/hose-thong-bao-lich-nghi-giao-dich-nam-2026-830-1379614.htm",
    "ssi_equity_rules": (
        "https://www.ssi.com.vn/khach-hang-ca-nhan/quy-dinh-giao-dich/quy-dinh-giao-dich-co-phieu"
    ),  # SSI, read 2026-11: negotiated minimums, PLO, odd-lot boards, no negotiated on a first day
    "vn_exchange_decision_22": (
        "https://dulieuphapluat.vn/van-ban/van-ban-moi/quyet-dinh-22qd-hdtv-nam-2025-ve-quy-che-"
        "niem-yet-va-giao-dich-chung-khoan-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-"
        "hanh-1222606.html"
    ),  # Vietnam Exchange Decision 22/QD-HDTV, 2025-04-18 (from 2025-05-05): annex III negotiated
    # minimums (HOSE 20,000, HNX 5,000), art. 24 negotiated limits, art. 32 odd lots, HNX hours.
    # Replaced on 2026-03-16 by Decision 22/QD-HDTV of that date (next keys); its annex III has
    # the same figures (2026-12-23 review).
    "vn_exchange_decision_22_2026": (
        "https://stream.vnx.vn/VNX//Legal/2026031816145088VNX.Quy-che-niem-yet_QD22.pdf"
    ),  # Vietnam Exchange Decision 22/QD-HDTV, 2026-03-16, effective on signing (scanned; art. 2
    # replaces the 2025 decision; pages 1-2 read by the 2026-12-18 review)
    "vn_exchange_decision_22_2026_text": (
        "https://hethongphapluat.com/quyet-dinh-22-qd-hdtv-nam-2026-ve-quy-che-niem-yet-va-giao-"
        "dich-chung-khoan-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-hanh.html"
    ),  # text of the same decision, annex III re-confirmed on 2026-12-23: HOSE hours, lot 100
    # (max 500,000), odd lot 1-99, ticks 10/50/100 (ETF/CW 10), +-7% / +-20%; HNX "Khớp lệnh
    # liên tục I trong giờ (lô chẵn/lô lẻ) | 09h00 - 11h30", ATC 14h30-14h45, after-hours
    # 14h45-15h00, negotiated from 5,000, +-10% / +-30%; the wide bands after a suspension "từ
    # hai mươi lăm (25) ngày giao dịch liên tiếp trở lên"
    "vnx_upcom_2026": (
        "https://hethongphapluat.com/quyet-dinh-23-qd-hdtv-nam-2026-ve-quy-che-dang-ky-va-quan-"
        "ly-giao-dich-chung-khoan-chua-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-"
        "hanh.html"
    ),  # Vietnam Exchange Decision 23/QD-HDTV, 2026-03-18, UPCoM rules, effective on signing:
    # art. 12 continuous matching 09h00-11h30 and 13h00-15h00; art. 19(2)(b) +-40% on the first
    # day back of a stock "không có giao dịch trên 25 ngày giao dịch liên tiếp" (more than 25)
}

#: Daily band after a first listing day or a long pause (``wide_band_after_days``; and the VN30F
#: first day).
FIRST_DAY_BAND_PCT: dict[str, Decimal] = {
    "vn.hose": Decimal("0.20"),
    "vn.hnx": Decimal("0.30"),
    "vn.upcom": Decimal("0.40"),
    "vn.vn30f": Decimal("0.07"),
}

#: Smallest negotiated (put-through) order in shares: HOSE 20,000, HNX 5,000 (SSI trading-rules
#: page, retrieved 2026-11, citing the exchange rules).  UPCoM sets no minimum there (the unit is
#: one share), so 1.  Negotiated prices must lie inside the day's band and are quoted in 1 VND
#: steps (``NEGOTIATED_TICK``); they are not allowed on a stock's first listing day or on its
#: first day back after a long pause (``wide_band_after_days``: 25 days on HOSE and HNX, more
#: than 25 on UPCoM), and do not set the closing price or move the indices.  Override per run
#: with ``NegotiatedBoard.min_quantity``.
NEGOTIATED_MIN_QUANTITY: dict[str, Decimal] = {
    "vn.hose": Decimal(20_000),
    "vn.hnx": Decimal(5_000),
    "vn.upcom": Decimal(1),
}
NEGOTIATED_TICK = Decimal(1)

_THOUSAND = Decimal(1000)
_UNITS = ("vnd", "thousand_vnd")
_ODD_LOT_NOTE = (
    "Odd lots (1-99 shares) trade on a separate board with LO only; an order is either a "
    "multiple of 100 or 1-99 shares (check_order enforces it)."
)


def _decimal(value: object, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal | int | str | float):
        raise ValueError(f"{name} must be a Decimal, int, str or float, got {type(value).__name__}")
    out = Decimal(repr(value)) if isinstance(value, float) else Decimal(value)
    if not out.is_finite():
        raise ValueError(f"{name} must be finite")
    return out


def to_vnd(price: Decimal | int | str | float, unit: str = "thousand_vnd") -> Decimal:
    """Price in VND from a feed quote; ``unit`` is ``"thousand_vnd"`` (default) or ``"vnd"``.

    Floats are converted through their shortest repr (``25.35`` -> 25350 exactly).
    """
    if unit not in _UNITS:
        raise ValueError(f"unit must be one of {_UNITS}, got {unit!r}")
    value = _decimal(price, "price")
    return value * _THOUSAND if unit == "thousand_vnd" else value


def from_vnd(price: Decimal | int | str, unit: str = "thousand_vnd") -> Decimal:
    """Inverse of :func:`to_vnd`."""
    if unit not in _UNITS:
        raise ValueError(f"unit must be one of {_UNITS}, got {unit!r}")
    value = _decimal(price, "price")
    return value / _THOUSAND if unit == "thousand_vnd" else value


@dataclass(frozen=True, slots=True)
class VNPriceBand(PriceBand):
    """Band with the Vietnamese tiny-price adjustment.

    When rounding to the tick grid leaves the ceiling or floor equal to the reference price, the
    ceiling becomes reference + one tick and the floor reference - one tick; if that floor would
    be zero or negative it stays at the reference (HOSE and UPCoM rulebooks, via ACBS).
    """

    def limits(self, reference: Decimal, ladder: TickLadder) -> tuple[Decimal, Decimal]:
        floor, ceiling = PriceBand.limits(self, reference, ladder)
        if ceiling <= reference:
            ceiling = reference + ladder.tick(reference)
        if floor >= reference:
            lowered = reference - ladder.tick(reference)
            floor = lowered if lowered > 0 else reference
        return floor, ceiling


@dataclass(frozen=True, slots=True)
class VNEquityRules(MarketRules):
    """Cash equities: board lots of 100 or odd lots of 1-99, whole shares only."""

    def check_order(
        self,
        side: Side,
        quantity: Decimal,
        price: Decimal | None,
        reference: Decimal | None,
        *,
        wide: bool = False,
    ) -> str | None:
        if quantity > 0:
            if quantity != quantity.to_integral_value():
                return f"quantity {quantity} must be a whole number of shares"
            if quantity > self.lot_size and quantity % self.lot_size != 0:
                return (
                    f"quantity {quantity} is neither a board lot (multiple of {self.lot_size}) "
                    f"nor an odd lot (1-{self.lot_size - 1})"
                )
        return MarketRules.check_order(self, side, quantity, price, reference, wide=wide)


#: Missed trading days after which a stock's first day back trades on the wide band: HOSE and HNX
#: "từ hai mươi lăm (25) ngày giao dịch liên tiếp trở lên" (Decision 22/QD-HDTV of 2026, annex
#: III), so 25 or more.
WIDE_BAND_AFTER_DAYS = 25
#: UPCoM: "không có giao dịch trên 25 ngày giao dịch liên tiếp" (Decision 23/QD-HDTV of 2026,
#: art. 19(2)(b); the same words in every UPCoM rulebook since 2019), so more than 25.
UPCOM_WIDE_BAND_AFTER_DAYS = 26


def _wide(market_id: str) -> VNPriceBand:
    return VNPriceBand(FIRST_DAY_BAND_PCT[market_id])


# --- tick ladders ------------------------------------------------------------------------------

#: HOSE stocks and closed-end funds: <10,000 -> 10; 10,000-49,950 -> 50; >=50,000 -> 100 VND.
HOSE_STOCK_TICKS = TickLadder(
    (
        (Decimal(0), Decimal(10)),
        (Decimal(10_000), Decimal(50)),
        (Decimal(50_000), Decimal(100)),
    )
)
#: HOSE ETFs and covered warrants: 10 VND at every price.
HOSE_ETF_TICKS = TickLadder.flat(10)
#: HNX and UPCoM stocks: 100 VND at every price (ETFs on HNX quote 1 VND; not modelled).
HNX_TICKS = TickLadder.flat(100)
#: VN30F: 0.1 index point.
VN30F_TICKS = TickLadder.flat("0.1")


# --- sessions ----------------------------------------------------------------------------------

_HOSE_SESSIONS = (
    Session(Phase.OPENING_AUCTION, time(9, 0), time(9, 15)),
    Session(Phase.CONTINUOUS, time(9, 15), time(11, 30)),
    Session(Phase.BREAK, time(11, 30), time(13, 0)),
    Session(Phase.CONTINUOUS, time(13, 0), time(14, 30)),
    Session(Phase.CLOSING_AUCTION, time(14, 30), time(14, 45)),
)
_HNX_SESSIONS = (
    Session(Phase.CONTINUOUS, time(9, 0), time(11, 30)),
    Session(Phase.BREAK, time(11, 30), time(13, 0)),
    Session(Phase.CONTINUOUS, time(13, 0), time(14, 30)),
    Session(Phase.CLOSING_AUCTION, time(14, 30), time(14, 45)),
    Session(Phase.POST_CLOSE, time(14, 45), time(15, 0)),
)
_UPCOM_SESSIONS = (
    Session(Phase.CONTINUOUS, time(9, 0), time(11, 30)),
    Session(Phase.BREAK, time(11, 30), time(13, 0)),
    Session(Phase.CONTINUOUS, time(13, 0), time(15, 0)),
)
_VN30F_SESSIONS = (
    Session(Phase.OPENING_AUCTION, time(8, 45), time(9, 0)),
    Session(Phase.CONTINUOUS, time(9, 0), time(11, 30)),
    Session(Phase.BREAK, time(11, 30), time(13, 0)),
    Session(Phase.CONTINUOUS, time(13, 0), time(14, 30)),
    Session(Phase.CLOSING_AUCTION, time(14, 30), time(14, 45)),
)

# --- fees --------------------------------------------------------------------------------------

#: Broker commission (15 bps incl. exchange/VSDC fees, typical retail range 15-35 bps) and the
#: 0.1% personal income tax on sale proceeds.
EQUITY_FEES = FeeSchedule(commission_bps=Decimal(15), sell_tax_bps=Decimal(10))
VN30F_MARGIN = Decimal("0.17")
#: Derivative income tax: 0.1% of price x multiplier x contracts x initial-margin rate / 2, per
#: fill on both sides (MoF dispatch 11133/BTC-CST of 2017; Circular 87/2026/TT-BTC from 2026-07-01).
VN30F_TAX_BPS = Decimal(10) * VN30F_MARGIN / 2
#: Exchange 2,700 + VSDC clearing 2,550 VND per contract (MoF Decision 1541/QD-BTC of 2025-04-29,
#: kept by Circular 125/2026/TT-BTC: :data:`vietquant.markets.vn30f.SOURCES`) + broker 2,000
#: (VPS, <200 contracts/day, a broker default).
VN30F_FEES = FeeSchedule(commission_bps=VN30F_TAX_BPS, per_contract=Decimal(7_250))


def _equity_notes(*extra: str) -> tuple[str, ...]:
    return (
        *extra,
        "Prices in VND; feeds quoting thousands of VND must go through vn.to_vnd().",
        "Settlement T+2; shares bought are usable only after settlement (before 13:00 on T+2): "
        "sell_unsettled=False. Intraday (T+0) trading is only under study: "
        + SOURCES["hnx_to_hose_2026"],
        "Short selling of cash equities is not allowed.",
        "Fees: 15 bps commission is a broker default; 10 bps sale tax is the 0.1% personal "
        "income tax. Holidays: vietquant.markets.vn_calendar (official lists 2023-2027).",
    )


def hose() -> MarketRules:
    """HOSE (Ho Chi Minh Stock Exchange) listed stocks and closed-end funds, as of 2026-11."""
    return VNEquityRules(
        id="vn.hose",
        name="HOSE (Ho Chi Minh Stock Exchange) stocks",
        currency="VND",
        calendar=vn_trading_calendar("vn.hose", _HOSE_SESSIONS),
        ticks=HOSE_STOCK_TICKS,
        lot_size=Decimal(100),
        odd_lot_allowed=True,
        band=VNPriceBand(Decimal("0.07")),
        settlement_days=2,
        sell_unsettled=False,
        allow_short=False,
        fees=EQUITY_FEES,
        order_types=("LO", "ATO", "ATC", "MTL"),
        mtl_rest_ticks=1,
        max_order_quantity=Decimal(500_000),
        wide_band=_wide("vn.hose"),
        wide_band_after_days=WIDE_BAND_AFTER_DAYS,
        notes=_equity_notes(
            f"HOSE rulebook summary (Feb 2026): {SOURCES['hose_rules']}",
            "Band +-7%; first listing day and return after a 25+ trading-day suspension +-20% "
            "(FIRST_DAY_BAND_PCT). Reference price = previous close. ETFs use hose_etf() "
            "(10 VND tick) and covered warrants vn_cw.hose_cw() (band from the underlying).",
            "Max 500,000 shares per board-lot order. " + _ODD_LOT_NOTE,
            "No PLO on HOSE: unmatched LO/ATC orders expire at 14:45 (ACBS: "
            + SOURCES["acbs_hnx_hose_upcom"]
            + ").",
        ),
    )


#: Id of the HOSE ETF profile (kept out of :data:`FIRST_DAY_BAND_PCT`, which is the set of
#: registered per-venue profiles).
HOSE_ETF_ID = "vn.hose.etf"


def hose_etf() -> MarketRules:
    """HOSE-listed ETFs: the HOSE stock rules with a 10 VND tick at every price.

    Source: HOSE rulebook (Feb 2026), sections 5-6: ETFs quote in 10 VND steps, trade within
    +-7% of the reference (+-20% on the first day or the first day back after a halt of 25+
    trading days), board lot 100, same order types and sessions as stocks.  Creation/redemption
    and the ETF's iNAV are not modelled.
    """
    return replace(
        hose(),
        id=HOSE_ETF_ID,
        name="HOSE (Ho Chi Minh Stock Exchange) ETFs",
        ticks=HOSE_ETF_TICKS,
        notes=(
            f"HOSE rulebook summary (Feb 2026), ETF rows: {SOURCES['hose_rules']}",
            "Tick 10 VND at all prices; band +-7%, first day +-20%; lot 100, odd lots 1-99.",
            "Settlement T+2, short selling not allowed, fees as for stocks (defaults).",
        ),
    )


def hnx() -> MarketRules:
    """HNX listed stocks up to their last HNX session, 2026-12-23.

    Every listed share moved to HOSE (first HOSE session 2026-12-28); no share stays on HNX.
    These are the rules of the last sessions; ``get_rulebook("vn.hnx")`` refuses every order
    from 2026-12-24, and :func:`vietquant.markets.vn_history.hnx_to_hose` follows a mover across
    the date."""
    return VNEquityRules(
        id="vn.hnx",
        name="HNX (Hanoi Stock Exchange) stocks",
        currency="VND",
        calendar=vn_trading_calendar("vn.hnx", _HNX_SESSIONS),
        ticks=HNX_TICKS,
        lot_size=Decimal(100),
        odd_lot_allowed=True,
        band=VNPriceBand(Decimal("0.10")),
        settlement_days=2,
        sell_unsettled=False,
        allow_short=False,
        fees=EQUITY_FEES,
        order_types=("LO", "MTL", "MOK", "MAK", "ATC", "PLO"),
        mtl_rest_ticks=1,
        max_order_quantity=None,
        wide_band=_wide("vn.hnx"),
        wide_band_after_days=WIDE_BAND_AFTER_DAYS,
        notes=_equity_notes(
            f"HNX rules (SSI): {SOURCES['ssi_hnx']}; {SOURCES['sbs_hnx']}; "
            f"{SOURCES['acbs_hnx_hose_upcom']}",
            "Band +-10%; first listing day / return after 25+ days +-30%. Reference = previous "
            "close. Tick 100 VND (ETFs 1 VND, not modelled).",
            "PLO (post-close limit order at the closing price) 14:45-15:00: board lots only, "
            "fills against a counter-order at the closing price, cancelled at 15:00, refused "
            "when no closing price was set (" + SOURCES["ssi_equity_rules"] + "). " + _ODD_LOT_NOTE,
            "No single-order cap found in the 2025-26 sources read: max_order_quantity=None.",
            "The HNX share market has ended: all 299 HNX-listed shares moved to HOSE (last HNX "
            "session 2026-12-23, suspended 2026-12-24/25, first HOSE session 2026-12-28; VNX "
            "Decision 122/QD-SGDCKVN of 2026-12-22). get_rulebook('vn.hnx') refuses every order "
            "from 2026-12-24: trade the stock on HOSE (vn.hose), or use "
            "vietquant.markets.vn_history.hnx_to_hose() for a run across the date (market id "
            "'vn.hnx->vn.hose' in a config). " + SOURCES["hnx_to_hose_2026"],
        ),
    )


def upcom() -> MarketRules:
    """UPCoM (unlisted public company market) stocks, as of 2026-11."""
    return VNEquityRules(
        id="vn.upcom",
        name="UPCoM (HNX unlisted public company market) stocks",
        currency="VND",
        calendar=vn_trading_calendar("vn.upcom", _UPCOM_SESSIONS),
        ticks=HNX_TICKS,
        lot_size=Decimal(100),
        odd_lot_allowed=True,
        band=VNPriceBand(Decimal("0.15")),
        settlement_days=2,
        sell_unsettled=False,
        allow_short=False,
        fees=EQUITY_FEES,
        order_types=("LO",),
        max_order_quantity=None,
        wide_band=_wide("vn.upcom"),
        wide_band_after_days=UPCOM_WIDE_BAND_AFTER_DAYS,
        reference_price="average",
        notes=_equity_notes(
            f"UPCoM rules: Vietnam Exchange Decision 23/QD-HDTV of 2026-03-18 "
            f"({SOURCES['vnx_upcom_2026']}); SSI: {SOURCES['ssi_upcom']}; "
            f"{SOURCES['acbs_hnx_hose_upcom']}",
            "Band +-15%; first day / return after more than 25 trading days without a trade "
            "(art. 19(2)(b): wide_band_after_days=26) / some ex-rights days +-40%. "
            "Reference = volume-weighted average of the previous day's continuous trades "
            "(reference_price='average'); the engines centre the band on the previous close "
            "instead, and a run that trades UPCoM says so in its warnings. "
            "Tick 100 VND; continuous matching 09:00-11:30 and 13:00-15:00 with LO only "
            "(Decision 23/QD-HDTV of 2026, art. 12).",
            _ODD_LOT_NOTE,
            "No single-order cap found in the 2025-26 sources read: max_order_quantity=None.",
        ),
    )


def vn30f() -> MarketRules:
    """VN30 index futures on HNX (cash settled, 100,000 VND per index point)."""
    return MarketRules(
        id="vn.vn30f",
        name="VN30 index futures (HNX derivatives market)",
        currency="VND",
        calendar=vn_trading_calendar("vn.vn30f", _VN30F_SESSIONS),
        ticks=VN30F_TICKS,
        lot_size=Decimal(1),
        odd_lot_allowed=False,
        band=VNPriceBand(Decimal("0.07")),
        settlement_days=1,
        sell_unsettled=True,
        allow_short=True,
        fees=VN30F_FEES,
        order_types=("LO", "ATO", "ATC", "MTL", "MOK", "MAK"),
        mtl_rest_ticks=1,
        max_order_quantity=Decimal(500),
        wide_band=_wide("vn.vn30f"),
        multiplier=Decimal(100_000),
        margin=VN30F_MARGIN,
        notes=(
            f"Contract spec (MBS, 2025): {SOURCES['mbs_vn30f']}; {SOURCES['vpbanks_vn30f']}",
            "Band +-7% of the reference (previous settlement price; theoretical price on the "
            "first day); tick 0.1 point; max 500 contracts per order; ATO 08:45-09:00, "
            "continuous 09:00-11:30 / 13:00-14:30, ATC 14:30-14:45; MTL/MOK/MAK only in "
            "continuous trading.",
            "Daily mark-to-market: variation margin is paid by 08:30 of the next day "
            "(settlement_days=1 describes that cash leg). Last trading day = third Thursday of "
            "the contract month (vn30f_expiry); final settlement the next business day.",
            f"Initial margin 17% (VSDC table effective 2026-12-18: {SOURCES['vsdc_im_2026']}; "
            f"broker summary: {SOURCES['yuanta_vn30f_margin_tax']}). VSDC revises the rate "
            "(get_rulebook('vn.vn30f') dates it); override margin if "
            "yours differs. Position limit 5,000 contracts (individuals); the bar engine "
            "enforces it when a futures config sets investor_type.",
            f"Fees: exchange 2,700 + VSDC clearing 2,550 VND per contract (MoF Decision "
            f"1541/QD-BTC, kept by Circular 125/2026/TT-BTC) + broker 2,000 VND per contract "
            f"(VPS, <200 contracts/day): {SOURCES['vps_derivative_fees']}. The fee schedule's "
            f"commission_bps carries the personal income tax, 0.1% x margin / 2 = 0.85 bps of "
            f"notional on every fill: {SOURCES['pit_derivatives_2026']}.",
            "Prices are index points, not VND; to_vnd() does not apply to them.",
        ),
    )


def price_limits(
    rules: MarketRules, reference: Decimal, *, first_day: bool = False
) -> tuple[Decimal, Decimal]:
    """``(floor, ceiling)`` for a Vietnamese profile; ``first_day`` selects the wide band.

    The wide band (``rules.wide_band``) applies on a stock's first listing day and on its first
    day back after ``rules.wide_band_after_days`` or more missed trading days (25 on HOSE and
    HNX, 26 on UPCoM); the bar engine applies it the same way.  Without ``first_day`` this is
    :meth:`MarketRules.limits`.
    """
    if rules.id not in FIRST_DAY_BAND_PCT and rules.id != HOSE_ETF_ID:
        raise ValueError(f"{rules.id!r} is not a Vietnamese profile")
    limits = rules.limits(reference, wide=first_day)
    if limits is None:
        raise ValueError(f"{rules.id!r} has no price band")
    return limits


# --- VN30F contract calendar and symbols ---------------------------------------------------------

_SHARED_CALENDAR: TradingCalendar | None = None
#: Year letters of the KRX-style codes: 2020 -> A ... 2039 -> W (20 letters, skipping I, O, U).
_YEAR_LETTERS = "ABCDEFGHJKLMNPQRSTVW"
_MONTH_CHARS = "123456789ABC"
_QUARTER_ENDS = (3, 6, 9, 12)


def _calendar() -> TradingCalendar:
    global _SHARED_CALENDAR
    if _SHARED_CALENDAR is None:
        _SHARED_CALENDAR = vn_trading_calendar("vn.vn30f", _VN30F_SESSIONS)
    return _SHARED_CALENDAR


def vn30f_expiry(year: int, month: int, calendar: TradingCalendar | None = None) -> date:
    """Last trading day: the third Thursday of the month, or the previous trading day if closed."""
    if not 1 <= month <= 12:
        raise ValueError("month must be 1..12")
    cal = calendar or _calendar()
    first = date(year, month, 1)
    thursday = first + timedelta(days=(3 - first.weekday()) % 7 + 14)
    for _ in range(10):
        if cal.is_trading_day(thursday):
            return thursday
        thursday -= timedelta(days=1)
    raise ValueError(f"no trading day found before {year}-{month:02d} third Thursday")


def vn30f_contract_months(
    on: date, calendar: TradingCalendar | None = None
) -> tuple[tuple[int, int], ...]:
    """Listed ``(year, month)`` contracts on ``on``: current, next, then the next two quarter-ends.

    After the current month's last trading day the current month is the next one.  Example:
    on 2026-11-20 (after the 2026-11-19 expiry) -> Dec-26, Jan-27, Mar-27, Jun-27.
    """
    year, month = on.year, on.month
    if on > vn30f_expiry(year, month, calendar):
        year, month = _add_month(year, month, 1)
    months = [(year, month), _add_month(year, month, 1)]
    cursor = months[1]
    while len(months) < 4:
        cursor = _add_month(*cursor, 1)
        if cursor[1] in _QUARTER_ENDS:
            months.append(cursor)
    return tuple(months)


def _add_month(year: int, month: int, n: int) -> tuple[int, int]:
    index = year * 12 + (month - 1) + n
    return index // 12, index % 12 + 1


def vn30f_symbol(year: int, month: int, style: str = "legacy") -> str:
    """Contract code: ``"legacy"`` -> ``VN30F2612``; ``"krx"`` -> ``41I1GC000`` (Dec 2026).

    The KRX-style code is ``4`` (derivative) ``1`` (futures) ``I1`` (VN30) + year letter
    (2020=A ... 2039=W) + month character (1-9, A=Oct, B=Nov, C=Dec) + ``000``.  The MBS
    contract sheet states the year range "2020 = A ... 2039 = W" but not every letter; the
    letters in between are A-W without I, O and U (20 letters for 20 years).  Published codes
    confirm 2025 = F (MBS example 41I1F6000), 2026 = G and 2027 = H (VSDC margin annex of
    2026-12-16, ``vsdc_im_2026``: 41I1GC000, 41I1H1000, 41I1H2000, 41I1H3000); the other
    letters follow from the rule and are not checked against an exchange code list.
    """
    if not 1 <= month <= 12:
        raise ValueError("month must be 1..12")
    if style == "legacy":
        if not 2000 <= year <= 2099:
            raise ValueError("legacy symbols cover years 2000-2099")
        return f"VN30F{year % 100:02d}{month:02d}"
    if style == "krx":
        if not 2020 <= year <= 2039:
            raise ValueError("KRX-style symbols cover years 2020-2039")
        return f"41I1{_YEAR_LETTERS[year - 2020]}{_MONTH_CHARS[month - 1]}000"
    raise ValueError("style must be 'legacy' or 'krx'")


def parse_vn30f_symbol(symbol: str) -> tuple[int, int]:
    """``(year, month)`` of a legacy (``VN30F2612``) or KRX-style (``41I1GC000``) code."""
    text = symbol.strip().upper()
    if text.startswith("VN30F") and len(text) == 9 and text[5:].isdigit():
        year, month = 2000 + int(text[5:7]), int(text[7:9])
        if 1 <= month <= 12:
            return year, month
    elif len(text) == 9 and text.startswith("41I1") and text.endswith("000"):
        letter, mchar = text[4], text[5]
        if letter in _YEAR_LETTERS and mchar in _MONTH_CHARS:
            return 2020 + _YEAR_LETTERS.index(letter), _MONTH_CHARS.index(mchar) + 1
    raise ValueError(f"not a VN30F contract symbol: {symbol!r}")
