"""Dated history of the Vietnamese venue rules, for :func:`vietquant.markets.get_rulebook`.

Only changes whose date and content were read in a source (URL in ``RuleVersion.sources``, read
2026-11-26) are encoded.  Every version is the current profile (:mod:`vietquant.markets.vn`) with
the fields that differ *at that date* replaced; fields a version does not mention are the current
profile's, **not verified for that era**.  That is why the books start where an official or
reputable document first fixes the whole rule set, and refuse earlier dates:

* ``vn.hose`` from 2016-09-12 (HOSE's own unit/tick sheet of that month fixes lot, tick ladder and
  order cap; the band of +-7% is in force since 2013-01-15);
* ``vn.hnx`` and ``vn.upcom`` from 2022-08-29 (the first dated change read that applies to them);
  ``vn.hnx`` ends with its last share session, 2026-12-23;
* ``vn.vn30f`` and ``us.equity``: their own books (:func:`vietquant.markets.vn30f.vn30f_rulebook`,
  :func:`vietquant.markets.us.equity_rulebook`).

========== ===========  ====================================================================
venue      effective    change
========== ===========  ====================================================================
vn.hose    2016-09-12   first version: lot 10, ticks 10/50/100 VND, cap 500,000, band +-7%,
                        shares sellable from T+3 (securities settle 16:30 on T+2)
vn.hose    2021-01-04   board lot 10 -> 100 (no odd-lot board yet)
vn.hose    2022-08-29   shares bought on T+0 sellable from T+2 afternoon (was T+3)
vn.hose    2022-09-12   odd-lot board 1-99 shares opens
vn.hose    2025-05-05   KRX go-live: market order ``MP`` becomes ``MTL`` (+ the effects below)
vn.hnx     2022-08-29   first version: sellable T+2 afternoon (before: T+3)
vn.hnx     2026-12-24   suspended: the shares stop trading before their move to HOSE
vn.hnx     2026-12-28   suspended: no share is listed on HNX (all 299 moved to HOSE)
vn.upcom   2022-08-29   first version: sellable T+2 afternoon (before: T+3); wide band after
                        more than 25 trading days without a trade
========== ===========  ====================================================================

**When bought shares become sellable** is a policy of the *trade date*, kept apart from the
versions (``Rulebook.at`` is unchanged): :func:`share_release` reads :data:`VN_SHARE_RELEASE` for
``vn.hose``, ``vn.hnx`` and ``vn.upcom`` and gives the release date and the local time from which
the shares are sellable.  The bar engine and the simulated venue lock each bought lot with it.

===========  =====  ===============  =============================================================
trades from  cycle  sellable from    why
===========  =====  ===============  =============================================================
2016-01-04   T+3    T+3, whole day   securities settle at 16:30 on T+2, after the close
2022-08-25   T+2    13:00 on T+2     cut-over: VSD Decisions 109/110 apply to settlements from
                                     2022-08-29, so trades of 2022-08-25 and 2022-08-26 (the T+3
                                     version is still in force) are its first T+2 trades
2022-08-29   T+2    13:00 on T+2     shares are allocated before 13:00 on T+2 and are sellable in
                                     that day's afternoon session
===========  =====  ===============  =============================================================

So shares bought on 2022-08-24 are sellable from 2022-08-29 (T+3), on 2022-08-25 from the
afternoon of 2022-08-29, on 2022-08-26 from the afternoon of 2022-08-30 and on 2022-08-29 from
the afternoon of 2022-08-31.  Daily bars cannot see a time of day: the release *date* applies.
Other venues, earlier trades and hand-made rules whose ``settlement_days`` is not the epoch's keep
the generic release (``settlement_days`` of the trade date's rules, from the start of the date).

Not encoded although sourced, and why: the 2013-01-15 band change (HOSE +-5% -> +-7%, HNX +-7% ->
+-10%) precedes the first fully documented rule set; the 2016-01-04 move of securities settlement
from T+3 at 09:00 to T+2 at 16:30 did not change the day shares become sellable (T+3 either way,
the engine's ``settlement_days`` models that day), and before 2016-09-12 HOSE used a 100/500/1000
VND tick ladder and a 19,990-share order cap with an unread lot size.  See ``docs/markets.md``
for the list of candidates that could not be verified.

**KRX go-live, 2025-05-05.**  HOSE's own notice fixes the date (``hose_krx_notice``); the Vietnam
Exchange's Decision 22/QD-HDTV of 2025-04-18 (``sgdcvn_qd22``, effective at that go-live, replacing
Decision 17/QD-HDTV of 2022-03-31) is the rulebook after it.  Order types and sessions it lists
(annex III): HOSE LO/ATO (09:00-09:15), LO/MTL (continuous), LO/ATC (14:30-14:45), no MOK/MAK;
HNX has no opening auction, trades LO/MTL/MOK/MAK from 09:00 to 14:30, LO/ATC 14:30-14:45 and
an after-hours session 14:45-15:00 (14:45-14:55 periodic, 14:55-15:00 continuous) with
"limit orders without price" (the old PLO); odd lots take limit orders only; round lots of a
stock restricted from trading go through 15-minute periodic auctions only.  Negotiated trades:
HOSE from 20,000 shares, HNX from 5,000 (annex III 1.1 and 2.1), not on a security's first day
and inside the day's band (art. 24).  Pre-KRX order sets are encoded only for HOSE
(``_PRE_KRX_HOSE_TYPES``); the pre-KRX HNX order set was not read, so HNX has one version.

**End of the HNX share market.**  Circular 57/2021/TT-BTC as amended by Circular 139/2025/TT-BTC
has HNX transfer the stocks of listing institutions to HOSE by 2026-12-31; VNX Decision
122/QD-SGDCKVN of 2026-12-22 and the HNX notice of that day move all 299 listed shares in one
batch (last HNX session 2026-12-23, suspended 2026-12-24/25, first HOSE session 2026-12-28).
No listed share stays on HNX, so ``get_rulebook("vn.hnx")`` ends: its versions of 2026-12-24
and 2026-12-28 are ``suspended`` and every engine refuses a share order on ``vn.hnx`` from
2026-12-24 with :func:`~vietquant.markets.rulebook.halt_reason`, naming the fix (the stock on
HOSE, or :func:`hnx_to_hose` for a run across the date).  ``get_market("vn.hnx")`` keeps the
rules of the last sessions.  UPCoM, bonds and VN30F futures stay with HNX and are unaffected.

:func:`hnx_to_hose` gives the symbol-level book of a mover: HNX rules up to 2026-12-23, the
suspension, then the first HOSE session (2026-12-28, HOSE notice of 2026-12-11) in board lots
by order matching only and full HOSE rules from 2026-12-29.

**What-if scenarios are not history.**  Short selling, securities lending and intraday (T+0)
trading are only *under study* by the Ministry of Finance (VietnamPlus 2026-10-06; VnEconomy
2025-11-12), so no :func:`~vietquant.markets.get_rulebook` version contains them.
:func:`scenario_rulebook` builds a separate book whose last version is a
:class:`ScenarioRuleVersion` (``scenario=True``, summary starting ``[SCENARIO - not law]``);
:func:`official_versions` returns only the real ones.  Every term of a scenario (borrow fee,
locate requirement) is an assumption **[unverified]**, not a rule: no circular, decree or
exchange text fixes a borrow fee or locate rule (searched 2026-11-27 for MoF drafts on short
selling, securities lending and T+0: only statements of intent by the Finance Minister and
press reports, none with a number).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, time
from decimal import Decimal
from typing import NamedTuple

from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import Rulebook, RuleVersion, venue_transfer

HISTORY_SOURCES: dict[str, str] = {
    "mbs_t2_2016": (
        "https://www.mbs.com.vn/vi/goc-truyen-thong/tin-tuc-mbs/"
        "thong-bao-dieu-chinh-chu-ky-thanh-toan-t-2-va-dieu-chinh-thoi-gian-giai-ngan"
    ),  # SSC notice 198/TB-UBCK, VSD 14029/VSD-TTBT: T+3 -> T+2 for trades from 2016-01-04
    "tbtc_t2_2015": (
        "https://thoibaotaichinhvietnam.vn/rut-ngan-chu-ky-thanh-toan-chung-khoan-ve-t2-tu-nam-2016-37988.html"
    ),  # settlement moves from 09:00 T+3 to 16:30 T+2 from 2016-01-01
    "hose_units_2016": (
        "https://staticfile.hsx.vn/Uploads/LocalFiles/7224f772fb924fe2af4b3536a5fb6018/"
        "20160909_20160905_Don%20vi%20giao%20dich,%20don%20vi%20yet%20gia%20092016.pdf"
    ),  # HOSE: lot 10, cap 500,000, ticks 10/50/100 VND (Sept 2016)
    "cafef_hose_2016": (
        "https://cafef.vn/hose-dieu-chinh-buoc-gia-xuong-10-dong-tang-khoi-luong-dat-lenh-len-"
        "500000-co-phieu-ke-tu-12-9-2016-20160825111002197.chn"
    ),  # effective 2016-09-12; old cap 19,990
    "vneconomy_ticks_2016": "https://vneconomy.vn/hsx-chia-nho-buoc-gia-co-hoi-giao-dich-trong-ngay-mo-rong.htm",
    "vietstock_hose_band_2013": (
        "https://vietstock.vn/2013/01/hose-thong-bao-tang-bien-do-giao-dich-len-7-tu-1501-143-254099.htm"
    ),  # HOSE +-5% -> +-7% from 2013-01-15
    "vietstock_band_2013": (
        "https://vietstock.vn/2013/01/thay-doi-bien-do-giao-dich-va-tac-dong-den-ttck-830-254005.htm"
    ),  # HOSE 5 -> 7, HNX 7 -> 10 from 2013-01-15
    "vnexpress_lot100_2021": (
        "https://vnexpress.net/hose-chinh-thuc-tang-lo-giao-dich-tu-10-len-100-chung-khoan-4214248.html"
    ),  # HOSE lot 10 -> 100 from 2021-01-04
    "baodautu_lot100_2021": (
        "https://baodautu.vn/hose-tang-lo-giao-dich-tu-10-len-100-co-phieu-tu-dau-nam-2021-d135847.html"
    ),
    "chinhphu_t2_2022": (
        "https://xaydungchinhsach.chinhphu.vn/"
        "chu-ky-thanh-toan-chung-khoan-chinh-thuc-rut-ngan-xuong-t2-119220829211822366.htm"
    ),  # from 2022-08-29 shares bought on T+0 can be sold in the afternoon of T+2 (was T+3)
    "vsd_t2_2022": "https://vsdc.vn/vi/ad/152750",
    # VSD notice 2022-08-19: settlement completes 11:00-11:30, securities are allocated before
    # 13:00 on T+2 and can be sold in the afternoon session (first T+2 settlement 2022-08-29).
    # VSDC replaced its clearing and settlement regulation by Decision 54/QD-HDTV of 2026-11-16;
    # that text could not be read (2026-12-23 review: the PDF gave no searchable text), so the
    # 13:00 cut-over is not re-confirmed after that date.  The T+2 cycle is: VSDC service page
    # https://vsdc.vn/vi/sd/XAz40d2Q-9j569TvBgLQaQ, "T+2 đối với giao dịch cổ phiếu".
    "congly_oddlot_2022": (
        "https://baove.congly.vn/tu-ngay-12-9-nha-dau-tu-duoc-giao-dich-co-phieu-le-tren-hose-275288.html"
    ),  # HOSE odd-lot board (1-99 shares) from 2022-09-12
    "phs_krx_2025": "https://www.phs.vn/tin-tuc/krx-chot-ngay-go-live-he-thong-moi-co-thay-doi-gi/6267422",
    "hose_krx_notice": "https://www.phs.vn/cms/assets/0009fc3a-37d5-46b7-8e9e-ad64a28dead8",
    # HOSE notice: the new IT system (KRX) operates from 2025-05-05
    "sgdcvn_qd22": (
        "https://dulieuphapluat.vn/van-ban/van-ban-moi/quyet-dinh-22qd-hdtv-nam-2025-ve-quy-che-"
        "niem-yet-va-giao-dich-chung-khoan-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-"
        "hanh-1222606.html"
    ),  # Vietnam Exchange Decision 22/QD-HDTV, 2025-04-18, effective at the KRX go-live: art. 17,
    # 30, 32, annex III (order types and sessions per exchange)
    "vndirect_krx": "https://support.vndirect.com.vn/hc/vi/articles/46212519665689",
    # broker FAQ of the KRX changes (items 1-8)
    "hnx_to_hose_2026": (
        "https://vietstock.vn/2026/11/"
        "co-phieu-hnx-chuyen-sang-hose-thong-nhat-bien-do-gia-nghien-cuu-giao-dich-xuyen-trua-143-1516078.htm"
    ),  # last HNX session 2026-12-23, first HOSE session 2026-12-28 (article of 2026-11-19)
    "hose_transfer_2026": (
        "https://staticfile.hsx.vn/Uploads/UploadDocuments/2520516/"
        "20261211%20-%20Bai%20viet%20cac%20quy%20dinh%20giao%20dich.pdf"
    ),  # HOSE notice 2026-12-11: first HOSE session 2026-12-28, reference = last HNX close,
    # order matching in board lots only (no odd lots, no negotiated trades); full rules after.
    # Table, first day: "Giá tham chiếu: Giá đóng cửa tại ngày giao dịch cuối cùng trên HNX";
    # "biên độ dao động giá, đơn vị yết giá: Tương tự các cổ phiếu đang giao dịch tại HOSE"
    # (re-read 2026-12-24), so +-7%, not the first-listing band
    "ssi_transfer_2026": (
        "https://www.ssi.com.vn/tin-tuc/tin-tuc-su-kien-ssi/"
        "thong-bao-chuyen-giao-dich-co-phieu-niem-yet-tu-hnx-sang-hose-tu-ngay-28122026"
    ),  # SSI notice 2026-12-15 (VNX notice of 2026-09-30): last HNX session 2026-12-23, no
    # trading 2026-12-24/25, band +-7% and round lots only on 2026-12-28
    "hnx_notice_vnx122_2026": (
        "https://web.stockbiz.vn/News/2026/12/22/1934746/"
        "hnx-thong-bao-ve-vie-c-chuye-n-co-phie-u-niem-ye-t-tu-so-giao-dich-chung-khoan-ha-noi-"
        "sang-so-giao-dich-chung-khoan-thanh-pho-ho-chi-minh.aspx"
    ),  # HNX notice of 2026-12-22 (copy), under VNX Decision 122/QD-SGDCKVN of 2026-12-22:
    # "chuyển 299 mã cổ phiếu niêm yết từ HNX sang HOSE ... Ngày giao dịch cuối cùng tại Sở
    # GDCK Hà Nội: Thứ Tư, ngày 23/12/2026"
    "chinhphu_transfer_2026": (
        "https://baochinhphu.vn/chuyen-niem-yet-co-phieu-tu-hnx-sang-hose-hoan-tat-giao-dich-"
        "tai-hnx-vao-ngay-23-12-2026-102261222172320516.htm"
    ),  # Government news, 2026-12-22, on VNX Decision 122: "tạm ngừng giao dịch trong hai ngày
    # 24/12/2026 và 25/12/2026 trước khi chính thức giao dịch tại HOSE vào ngày 28/12/2026"
    "mof_circular_139_2025": (
        "https://english.luatvietnam.vn/circular-no-139-2025-tt-btc-dated-december-30-2025-of-"
        "the-ministry-of-finance-amending-and-supplementing-a-number-of-articles-of-the-minister-"
        "of-fin-423158-doc1.html"
    ),  # MoF Circular 139/2025/TT-BTC (effective 2025-12-30) amending Circular 57/2021/TT-BTC:
    # "No later than December 31, 2026, the Hanoi Stock Exchange shall complete the transfer of
    # stocks of listing institutions from the Hanoi Stock Exchange to the Ho Chi Minh Stock
    # Exchange" (the legal basis: no listed share stays on HNX)
    "tbtc_all_shares_2026": (
        "https://thoibaotaichinhvietnam.vn/"
        "tu-ngay-28-12-toan-bo-co-phieu-niem-yet-tai-hnx-chuyen-sang-hose-207439.html"
    ),  # MoF newspaper, 2026-11-23: "ngày 23/12/2026 sẽ là ngày giao dịch cuối cùng của toàn bộ
    # cổ phiếu niêm yết tại HNX"; from 2026-12-28 "toàn bộ cổ phiếu niêm yết trên thị trường
    # chứng khoán Việt Nam sẽ được tổ chức giao dịch tập trung tại HOSE"; UPCoM, bonds and
    # derivatives stay with HNX
    "hnx_upcom_2019": (
        "https://hethongphapluat.com/quyet-dinh-634-qd-sgdhn-nam-2019-ve-quy-che-to-chuc-va-"
        "quan-ly-thi-truong-giao-dich-chung-khoan-chua-niem-yet-tai-so-giao-dich-chung-khoan-"
        "ha-noi.html"
    ),  # HNX Decision 634/QD-SGDHN, 2019-09-24, UPCoM rules: +-40% for a stock "không có giao
    # dịch trên hai lăm (25) phiên giao dịch liên tiếp"
    "vnx_upcom_2022": (
        "https://hethongphapluat.com/quyet-dinh-34-qd-hdtv-nam-2022-ve-quy-che-dang-ky-va-quan-"
        "ly-giao-dich-chung-khoan-chua-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-"
        "hanh.html"
    ),  # VNX Decision 34/QD-HDTV, 2022-11-16, art. 18(2)(b): same "trên 25 ngày giao dịch
    # liên tiếp"
    "vnx_upcom_2025": (
        "https://hethongphapluat.com/quyet-dinh-23-qd-hdtv-nam-2025-ve-quy-che-dang-ky-va-quan-"
        "ly-giao-dich-chung-khoan-chua-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-"
        "hanh.html"
    ),  # VNX Decision 23/QD-HDTV, 2025-04-18, from the KRX go-live: same wording
    "vnx_upcom_2026": (
        "https://hethongphapluat.com/quyet-dinh-23-qd-hdtv-nam-2026-ve-quy-che-dang-ky-va-quan-"
        "ly-giao-dich-chung-khoan-chua-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-"
        "hanh.html"
    ),  # VNX Decision 23/QD-HDTV, 2026-03-18, effective on signing, art. 19(2)(b): +-40% on the
    # "Ngày đầu tiên giao dịch trở lại của cổ phiếu không có giao dịch trên 25 ngày giao dịch
    # liên tiếp"; art. 12: continuous matching 09h00-11h30 and 13h00-15h00
}

#: First HOSE session of the 299 HNX stocks moving exchange (last HNX session 2026-12-23).
HNX_TO_HOSE_DATE = date(2026, 12, 28)
#: First day without HNX share trading: the movers are suspended on 2026-12-24 and 2026-12-25.
HNX_SUSPENDED_FROM = date(2026, 12, 24)
#: What a share order on ``vn.hnx`` should use instead, named in the refusal of every engine.
_HNX_FIX = (
    "trade the stock on HOSE (for example HOSE:SHS with vn.hose), or use "
    "vietquant.markets.vn_history.hnx_to_hose() for a run across the date (market id "
    '"vn.hnx->vn.hose" in a lab, MCP or node config)'
)
_HNX_FIX_VI = (
    "hãy giao dịch cổ phiếu trên HOSE (ví dụ HOSE:SHS với vn.hose), hoặc dùng "
    "vietquant.markets.vn_history.hnx_to_hose() cho một lần chạy qua ngày chuyển sàn (mã thị "
    'trường "vn.hnx->vn.hose" trong cấu hình lab, MCP hoặc node)'
)
#: Sources of the end of the HNX share market.
_HNX_END_SOURCES = (
    "hnx_notice_vnx122_2026",
    "chinhphu_transfer_2026",
    "mof_circular_139_2025",
    "tbtc_all_shares_2026",
    "hose_transfer_2026",
)

_S = HISTORY_SOURCES
#: Why UPCoM price limits are approximate in every engine (``RuleVersion.unsupported``).
_UPCOM_AVERAGE_REFERENCE = (
    "price band centred on the previous session's volume-weighted average matched price; the "
    "engines centre it on the previous close"
)
#: HOSE market-order type before KRX (renamed ``MTL`` on 2025-05-05).
_PRE_KRX_HOSE_TYPES = ("LO", "ATO", "ATC", "MP")


def _past(rules: MarketRules, effective: date, **changes: object) -> MarketRules:
    note = (
        f"Historical {rules.id} rules in force from {effective}; fields not changed here are the "
        "current profile's (see vietquant.markets.vn_history for what was verified)."
    )
    return replace(rules, notes=(note,), **changes)  # type: ignore[arg-type]


def hose_rulebook(latest: MarketRules) -> Rulebook:
    """HOSE from 2016-09-12; ``latest`` is the current profile (the 2025-05-05 version)."""
    v4 = _past(latest, date(2022, 9, 12), order_types=_PRE_KRX_HOSE_TYPES, mtl_rest_ticks=0)
    v3 = _past(v4, date(2022, 8, 29), odd_lot_allowed=False)
    v2 = _past(v3, date(2021, 1, 4), settlement_days=3)
    v1 = _past(v2, date(2016, 9, 12), lot_size=Decimal(10))
    return Rulebook(
        latest.id,
        [
            RuleVersion.partial(
                date(2016, 9, 12),
                v1,
                ("lot_size", "ticks", "max_order_quantity", "band", "settlement_days"),
                (
                    _S["hose_units_2016"],
                    _S["cafef_hose_2016"],
                    _S["vietstock_hose_band_2013"],
                    _S["chinhphu_t2_2022"],
                ),
                "first documented HOSE rule set: board lot 10, ticks 10/50/100 VND, order cap "
                "500,000, band +-7% (since 2013-01-15), shares sellable from T+3",
            ),
            RuleVersion.partial(
                date(2021, 1, 4),
                v2,
                ("lot_size", "odd_lot_allowed"),
                (_S["vnexpress_lot100_2021"], _S["baodautu_lot100_2021"]),
                "board lot 10 -> 100; sub-100 quantities have no board until 2022-09-12",
            ),
            RuleVersion.partial(
                date(2022, 8, 29),
                v3,
                ("settlement_days",),
                (_S["chinhphu_t2_2022"],),
                "shares bought on T+0 sellable in the afternoon of T+2 (was T+3): "
                "settlement_days 3 -> 2",
            ),
            RuleVersion.partial(
                date(2022, 9, 12),
                v4,
                ("odd_lot_allowed",),
                (_S["congly_oddlot_2022"],),
                "odd-lot board: 1-99 share limit orders accepted",
            ),
            RuleVersion(
                date(2025, 5, 5),
                latest,
                (
                    _S["hose_krx_notice"],
                    _S["sgdcvn_qd22"],
                    _S["vndirect_krx"],
                    _S["phs_krx_2025"],
                ),
                "KRX trading system go-live: market order MP renamed MTL (unfilled remainder "
                "becomes a limit order one tick from the last match); ATO/ATC no longer ahead of "
                "earlier ceiling/floor limits (see market.auction price_rule='vnx'); HOSE limit "
                "orders may be amended in continuous trading; odd lots also trade in the opening "
                "and closing auctions (limit price only); unfilled orders expire, not cancel",
            ),
        ],
    )


def hnx_rulebook(latest: MarketRules) -> Rulebook:
    """HNX stocks from 2022-08-29 to their last session, 2026-12-23 (before 2022-08-29 shares
    were sellable T+3).

    The 2022 source documents the settlement change only: every other field is the current
    profile's, ``carried`` (no dated HNX rule change is recorded), so ``policy="strict"`` refuses
    it.  The share market then ends (VNX Decision 122/QD-SGDCKVN of 2026-12-22, HNX notice of the
    same day, under Circular 57/2021/TT-BTC as amended by Circular 139/2025/TT-BTC): all 299
    listed shares move to HOSE, none stays.  Two ``suspended`` versions refuse every order: the
    suspension of 2026-12-24/25 and, from 2026-12-28, the market without shares.  Their rules
    are the last ones (``get_market("vn.hnx")``), so lots bought on 2026-12-22/23 still settle
    by them."""
    trading = RuleVersion.partial(
        date(2022, 8, 29),
        latest,
        ("settlement_days",),
        (_S["chinhphu_t2_2022"],),
        "first encoded HNX version: shares bought on T+0 sellable in the afternoon of "
        "T+2 (before: T+3, not encoded)",
    )
    sources = tuple(_S[key] for key in _HNX_END_SOURCES)
    return Rulebook(
        latest.id,
        [
            trading,
            replace(
                trading,
                effective=HNX_SUSPENDED_FROM,
                sources=sources,
                summary="HNX-listed shares are suspended on 2026-12-24 and 2026-12-25 between "
                f"their last HNX session (2026-12-23) and their first HOSE session "
                f"(2026-12-28); {_HNX_FIX}",
                published=date(2026, 12, 11),
                suspended=True,
                summary_vi="cổ phiếu niêm yết trên HNX tạm ngừng giao dịch ngày 24/12/2026 và "
                "25/12/2026, giữa phiên cuối cùng trên HNX (23/12/2026) và phiên đầu tiên trên "
                f"HOSE (28/12/2026); {_HNX_FIX_VI}",
            ),
            replace(
                trading,
                effective=HNX_TO_HOSE_DATE,
                sources=sources,
                summary="no share is listed on HNX any more: all 299 HNX-listed shares moved to "
                f"HOSE after the last HNX session of 2026-12-23; {_HNX_FIX}",
                published=date(2026, 12, 11),
                suspended=True,
                summary_vi="không còn cổ phiếu nào niêm yết trên HNX: toàn bộ 299 mã cổ phiếu "
                "niêm yết trên HNX đã chuyển sang HOSE sau phiên cuối cùng trên HNX ngày "
                f"23/12/2026; {_HNX_FIX_VI}",
            ),
        ],
    )


def upcom_rulebook(latest: MarketRules) -> Rulebook:
    """UPCoM stocks from 2022-08-29, as for HNX (settlement documented, every other field
    carried).  The band's reference is the previous session's average matched price
    (``reference_price="average"``), which bars do not carry: the engines take the previous close,
    so the version lists it in ``unsupported`` and a run that trades UPCoM warns.

    The wide band needs *more than* 25 trading days without a trade
    (``wide_band_after_days=26``) in every UPCoM rulebook since 2019: HNX Decision 634/QD-SGDHN
    (2019-09-24), VNX Decisions 34/QD-HDTV (2022-11-16), 23/QD-HDTV (2025-04-18) and
    23/QD-HDTV (2026-03-18), so that field is documented for the whole version."""
    return Rulebook(
        latest.id,
        [
            RuleVersion.partial(
                date(2022, 8, 29),
                latest,
                ("settlement_days", "wide_band_after_days"),
                (
                    _S["chinhphu_t2_2022"],
                    _S["hnx_upcom_2019"],
                    _S["vnx_upcom_2022"],
                    _S["vnx_upcom_2025"],
                    _S["vnx_upcom_2026"],
                ),
                "first encoded UPCoM version: shares bought on T+0 sellable in the afternoon of "
                "T+2 (before: T+3, not encoded)",
                unsupported=(_UPCOM_AVERAGE_REFERENCE,),
            )
        ],
    )


# --------------------------------------------------------------------------- settlement release

#: Venues whose bought shares are released by :data:`VN_SHARE_RELEASE` (stocks settled by VSD).
VN_STOCK_VENUES = ("vn.hose", "vn.hnx", "vn.upcom")


@dataclass(frozen=True, slots=True)
class ReleaseEpoch:
    """How shares bought on a Vietnamese stock venue from ``first_trade`` on become sellable.

    They are sellable ``days`` trading days after the trade date, from ``at`` (venue-local time)
    on that date, or for the whole date when ``at`` is ``None`` (they settled after the previous
    close).  ``cycle`` is the ``settlement_days`` of the rule version in force on those trade
    dates; rules whose ``settlement_days`` is neither ``cycle`` nor ``days`` (a hand-made what-if)
    are not covered by the epoch."""

    first_trade: date
    cycle: int
    days: int
    at: time | None
    sources: tuple[str, ...]
    summary: str


class ShareRelease(NamedTuple):
    """When the shares bought on one trade date become sellable: from ``at`` (venue-local) on
    ``day``, or all of ``day`` when ``at`` is ``None``.  ``days`` is the T+n behind it, ``venue``
    the rules id and ``epoch`` the documented epoch applied (``None``: the generic release)."""

    day: date
    at: time | None
    days: int
    venue: str
    epoch: ReleaseEpoch | None


#: Release epochs of ``vn.hose``, ``vn.hnx`` and ``vn.upcom``, by first trade date.
VN_SHARE_RELEASE: tuple[ReleaseEpoch, ...] = (
    ReleaseEpoch(
        date(2016, 1, 4),
        3,
        3,
        None,
        (_S["mbs_t2_2016"], _S["tbtc_t2_2015"]),
        "securities settle at 16:30 on T+2, after the close: sellable from the open of T+3",
    ),
    ReleaseEpoch(
        date(2022, 8, 25),
        3,
        2,
        time(13, 0),
        (_S["chinhphu_t2_2022"], _S["vsd_t2_2022"]),
        "cut-over: the T+2 cycle applies to settlements from 2022-08-29, so trades of "
        "2022-08-25 and 2022-08-26 (T+3 version still in force) receive the shares before 13:00 "
        "on T+2 and may sell them in that afternoon",
    ),
    ReleaseEpoch(
        date(2022, 8, 29),
        2,
        2,
        time(13, 0),
        (_S["chinhphu_t2_2022"], _S["vsd_t2_2022"]),
        "shares allocated before 13:00 on T+2: sellable in the afternoon session of T+2",
    ),
)


def release_epoch(rules: MarketRules, trade_day: date) -> ReleaseEpoch | None:
    """The :data:`VN_SHARE_RELEASE` epoch of shares bought on ``trade_day`` under ``rules`` (the
    rules in force that day), or ``None``: not a Vietnamese stock venue, shares sellable before
    they settle, a trade before 2016-01-04, or a ``settlement_days`` the epoch does not cover."""
    if rules.id not in VN_STOCK_VENUES or rules.sell_unsettled:
        return None
    found = None
    for epoch in VN_SHARE_RELEASE:
        if epoch.first_trade > trade_day:
            break
        found = epoch
    if found is None or rules.settlement_days not in (found.cycle, found.days):
        return None
    return found


def share_release(rules: MarketRules, trade_day: date) -> ShareRelease:
    """When shares bought on ``trade_day`` under ``rules`` (the trade date's rules) are sellable.

    A documented epoch (:func:`release_epoch`) fixes the cycle and the time of day.  Otherwise the
    rules' own ``settlement_days`` applies and the shares are sellable from the start of the
    release date: no release time is encoded for that venue or era.  Days are trade dates of the
    rules' calendar (spot FX: Friday plus two is Tuesday, as in ``fx.value_date``)."""
    epoch = release_epoch(rules, trade_day)
    days = rules.settlement_days if epoch is None else epoch.days
    day = rules.calendar.add_trade_dates(trade_day, days)
    return ShareRelease(day, None if epoch is None else epoch.at, days, rules.id, epoch)


def hnx_to_hose(symbol_id: str | None = None, on: date = HNX_TO_HOSE_DATE) -> Rulebook:
    """Rulebook of a stock listed on HNX that moves to HOSE on ``on`` (default 2026-12-28).

    HNX rules (band +-10%, 100 VND tick, PLO) apply up to the day before.  The first HOSE
    session follows HOSE's notice of 2026-12-11 (``hose_transfer_2026``; ``ssi_transfer_2026``):
    the reference is the last HNX close, the HOSE band +-7% (not the first-listing band), tick
    ladder and sessions apply, and only board lots trade, by order matching: the version sets
    ``odd_lot_allowed=False`` and ``matching_only=True``. The treatment of unfilled orders
    resting on the outgoing venue is not verified, so strict mode refuses the session.
    From the next HOSE trading day the HOSE rules apply in full.

    The book is per symbol, for the 299 movers; no listed share stays on HNX
    (``mof_circular_139_2025``, ``hnx_notice_vnx122_2026``), so ``get_rulebook("vn.hnx")``
    itself refuses every order from 2026-12-24.  The suspension of 2026-12-24/25 is taken from
    that book: the moving symbol does not trade even when the data has bars, and its orders,
    new ones too, wait for the first HOSE session (the HNX settlement calendar stays open).
    The book's own end from 2026-12-28 is dropped.  Use the book for every bar of a mover,
    before and after the date; configs name it ``"vn.hnx->vn.hose"`` (``get_rulebook``).
    That suspension belongs to the batch move of 2026-12-28: with another ``on`` (a what-if
    move) the book has no suspension, HNX rules apply up to the day before ``on``.
    ``symbol_id`` names the book (default ``"vn.hnx->vn.hose"``)."""
    from vietquant.markets import get_rulebook

    hnx = get_rulebook("vn.hnx")
    halt = (
        "the moving stock is suspended on 2026-12-24 and 2026-12-25, between its last HNX "
        "session and its first HOSE session"
    )
    halt_vi = (
        "cổ phiếu chuyển sàn tạm ngừng giao dịch ngày 24/12/2026 và 25/12/2026, giữa phiên "
        "cuối cùng trên HNX và phiên đầu tiên trên HOSE"
    )
    hnx = Rulebook(
        hnx.id,
        [
            replace(v, summary=halt, summary_vi=halt_vi) if v.effective == HNX_SUSPENDED_FROM else v
            for v in hnx.versions
            if on == HNX_TO_HOSE_DATE or not v.suspended
        ],
        strict=hnx.strict,
    )

    def first_session(landing: RuleVersion) -> RuleVersion:
        rules = landing.rules
        note = (
            "First HOSE session of a stock moved from HNX: order matching in board lots only (no "
            "odd lots, no negotiated trades): " + _S["hose_transfer_2026"]
        )
        return replace(
            landing,
            rules=replace(rules, odd_lot_allowed=False, notes=(*rules.notes, note)),
            summary="first HOSE session of a stock moved from HNX: board lots only, by order "
            "matching (odd lots and negotiated trades from the next session)",
            matching_only=True,
            unsupported=(*landing.unsupported, "carry-over of resting orders from HNX"),
        )

    return venue_transfer(
        hnx,
        get_rulebook("vn.hose"),
        on,
        id=symbol_id,
        sources=(_S["hose_transfer_2026"], _S["ssi_transfer_2026"], _S["hnx_notice_vnx122_2026"]),
        summary="stock moves from HNX to HOSE (last HNX session 2026-12-23)",
        published=date(2026, 12, 11),
        first_session=first_session,
    )


@dataclass(frozen=True, slots=True)
class ScenarioRuleVersion(RuleVersion):
    """A hypothetical rule change (``scenario=True``): a what-if study, never an official rule.

    ``terms`` are the scenario's assumptions that :class:`MarketRules` cannot hold, as
    ``(name, value)`` pairs (for example the borrow fee); read them with :meth:`term`.
    """

    scenario: bool = True
    terms: tuple[tuple[str, str], ...] = ()

    def term(self, name: str) -> str:
        for key, value in self.terms:
            if key == name:
                return value
        raise KeyError(name)


SCENARIO_SOURCES: dict[str, str] = {
    "vietnamplus_2026_10": (
        "https://www.vietnamplus.vn/chuyen-doi-va-hoan-thien-co-che-giao-dich-tren-thi-truong-"
        "chung-khoan-viet-nam-post1140412.vnp"
    ),  # MoF briefing 2026-10-06: intraday trading under study
    "vneconomy_short": "https://vneconomy.vn/nghien-cuu-cho-phep-ban-khong-co-kiem-soat.htm",
}
SCENARIOS = ("controlled_short", "t0", "controlled_short_t0")
_PREFIX = "[SCENARIO - not law] "


def official_versions(book: Rulebook) -> tuple[RuleVersion, ...]:
    """The versions of ``book`` that are real history (everything that is not a scenario)."""
    return tuple(v for v in book.versions if not getattr(v, "scenario", False))


def scenario_rulebook(
    name: str,
    base: Rulebook,
    *,
    effective: date,
    borrow_fee_apr: Decimal | str = Decimal("0.10"),
    locate_required: bool = True,
) -> Rulebook:
    """``base`` with a hypothetical change from ``effective`` on.

    ``name`` is ``"controlled_short"`` (``allow_short=True``), ``"t0"`` (``settlement_days=0`` and
    shares sellable on the day bought: ``sell_unsettled=True``) or ``"controlled_short_t0"``
    (both).  The hypothetical version starts from ``base``'s rules in force on ``effective``, and
    every later version of ``base`` stays, with the change applied; each keeps ``suspended`` and
    ``matching_only``, so a scenario does not reopen a market that ended (``vn.hnx`` from
    2026-12-24), and a suspended version keeps its summary, the reason engines give.
    ``borrow_fee_apr`` (default 10%, an illustrative placeholder **[unverified]**) and
    ``locate_required`` are recorded as terms for engines that model borrowing; use
    :func:`borrow_fee` for the accrual.  ``base`` itself is not modified and the registry's
    ``get_rulebook`` never contains scenarios.
    """
    if name not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    fee = Decimal(str(borrow_fee_apr))
    if fee < 0:
        raise ValueError("borrow_fee_apr must be nonnegative")
    changes: dict[str, object] = {}
    terms: list[tuple[str, str]] = []
    if "short" in name:
        changes["allow_short"] = True
        terms += [("borrow_fee_apr", str(fee)), ("locate_required", str(locate_required).lower())]
    if name.endswith("t0"):
        changes.update(settlement_days=0, sell_unsettled=True)
    note = (
        f"{_PREFIX}scenario {name!r} from {effective}: not an official rule (MoF is only "
        f"studying it): {SCENARIO_SOURCES['vietnamplus_2026_10']}"
    )
    what = f"{_PREFIX}{name}: " + ", ".join(f"{k}={v}" for k, v in changes.items())

    def hypothetical(source: RuleVersion, day: date, sources: tuple[str, ...]) -> RuleVersion:
        rules = replace(source.rules, notes=(note, *source.rules.notes), **changes)  # type: ignore[arg-type]
        return ScenarioRuleVersion(
            day,
            rules,
            (*sources, *SCENARIO_SOURCES.values()),
            f"{source.summary} ({what})" if source.suspended else what,
            True,
            tuple(terms),
            suspended=source.suspended,
            matching_only=source.matching_only,
            summary_vi=f"{source.summary_vi} ({what})" if source.summary_vi else "",
        )

    kept = [v for v in base.versions if v.effective < effective]
    later = [
        hypothetical(v, v.effective, v.sources) for v in base.versions if v.effective > effective
    ]
    first = hypothetical(base.at(effective), effective, ())
    return Rulebook(f"{base.id}+{name}", [*kept, first, *later])


def borrow_fee(
    short_value: Decimal | int | str, apr: Decimal | str, days: int, basis: int = 365
) -> Decimal:
    """Securities-borrow fee for ``days`` calendar days: ``short_value x apr x days / basis``."""
    if days < 0 or basis <= 0:
        raise ValueError("days must be nonnegative and basis positive")
    return Decimal(str(short_value)) * Decimal(str(apr)) * days / basis


__all__ = [
    "HISTORY_SOURCES",
    "SCENARIOS",
    "SCENARIO_SOURCES",
    "VN_SHARE_RELEASE",
    "VN_STOCK_VENUES",
    "ReleaseEpoch",
    "ScenarioRuleVersion",
    "ShareRelease",
    "borrow_fee",
    "official_versions",
    "release_epoch",
    "scenario_rulebook",
    "share_release",
    "HNX_SUSPENDED_FROM",
    "HNX_TO_HOSE_DATE",
    "hnx_rulebook",
    "hnx_to_hose",
    "hose_rulebook",
    "upcom_rulebook",
]
