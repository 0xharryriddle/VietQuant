"""Dated history of the Vietnamese venue rules, for :func:`vietquant.markets.get_rulebook`.

Only changes whose date and content were read in a source (URL in ``RuleVersion.sources``, read
2026-11-26) are encoded.  Every version is the current profile (:mod:`vietquant.markets.vn`) with
the fields that differ *at that date* replaced; fields a version does not mention are the current
profile's, **not verified for that era**.  That is why the books start where an official or
reputable document first fixes the whole rule set, and refuse earlier dates:

* ``vn.hose`` from 2016-09-12 (HOSE's own unit/tick sheet of that month fixes lot, tick ladder and
  order cap; the band of +-7% is in force since 2013-01-15);
* ``vn.hnx`` and ``vn.upcom`` from 2022-08-29 (the first dated change read that applies to them);
* ``vn.vn30f``: no dated change read, so it is a single version for all time.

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
vn.upcom   2022-08-29   first version: sellable T+2 afternoon (before: T+3)
========== ===========  ====================================================================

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

:func:`hnx_to_hose` gives the symbol-level book of a stock that moves from HNX to HOSE on the
announced date, 2026-12-28 (last HNX session 2026-12-23).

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
from datetime import date
from decimal import Decimal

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
    ),  # last HNX session 2026-12-23, first HOSE session 2026-12-28 (announced, 2026-11-19)
}

#: First HOSE session of the 299 HNX stocks moving exchange (last HNX session 2026-12-23).
HNX_TO_HOSE_DATE = date(2026, 12, 28)

_S = HISTORY_SOURCES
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
    v4 = _past(latest, date(2022, 9, 12), order_types=_PRE_KRX_HOSE_TYPES)
    v3 = _past(v4, date(2022, 8, 29), odd_lot_allowed=False)
    v2 = _past(v3, date(2021, 1, 4), settlement_days=3)
    v1 = _past(v2, date(2016, 9, 12), lot_size=Decimal(10))
    return Rulebook(
        latest.id,
        [
            RuleVersion(
                date(2016, 9, 12),
                v1,
                (
                    _S["hose_units_2016"],
                    _S["cafef_hose_2016"],
                    _S["vietstock_hose_band_2013"],
                    _S["chinhphu_t2_2022"],
                ),
                "first documented HOSE rule set: board lot 10, ticks 10/50/100 VND, order cap "
                "500,000, band +-7% (since 2013-01-15), shares sellable from T+3",
            ),
            RuleVersion(
                date(2021, 1, 4),
                v2,
                (_S["vnexpress_lot100_2021"], _S["baodautu_lot100_2021"]),
                "board lot 10 -> 100; sub-100 quantities have no board until 2022-09-12",
            ),
            RuleVersion(
                date(2022, 8, 29),
                v3,
                (_S["chinhphu_t2_2022"],),
                "shares bought on T+0 sellable in the afternoon of T+2 (was T+3): "
                "settlement_days 3 -> 2",
            ),
            RuleVersion(
                date(2022, 9, 12),
                v4,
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
                "earlier ceiling/floor limits (see market.auction priority='krx'); HOSE limit "
                "orders may be amended in continuous trading; odd lots also trade in the opening "
                "and closing auctions (limit price only); unfilled orders expire, not cancel",
            ),
        ],
    )


def hnx_rulebook(latest: MarketRules) -> Rulebook:
    """HNX stocks from 2022-08-29 (the current rules; before that date shares were sellable T+3)."""
    return Rulebook(
        latest.id,
        [
            RuleVersion(
                date(2022, 8, 29),
                latest,
                (_S["chinhphu_t2_2022"],),
                "first encoded HNX version: shares bought on T+0 sellable in the afternoon of "
                "T+2 (before: T+3, not encoded)",
            )
        ],
    )


def upcom_rulebook(latest: MarketRules) -> Rulebook:
    """UPCoM stocks from 2022-08-29, as for HNX."""
    return Rulebook(
        latest.id,
        [
            RuleVersion(
                date(2022, 8, 29),
                latest,
                (_S["chinhphu_t2_2022"],),
                "first encoded UPCoM version: shares bought on T+0 sellable in the afternoon of "
                "T+2 (before: T+3, not encoded)",
            )
        ],
    )


def hnx_to_hose(symbol_id: str | None = None, on: date = HNX_TO_HOSE_DATE) -> Rulebook:
    """Rulebook of a stock listed on HNX that moves to HOSE on ``on`` (default 2026-12-28).

    HNX rules (band +-10%, 100 VND tick, PLO) apply up to the day before, HOSE's (band +-7%,
    10/50/100 VND ladder, no PLO) from ``on``.  ``symbol_id`` names the book (default
    ``"vn.hnx->vn.hose"``)."""
    from vietquant.markets import get_rulebook

    return venue_transfer(
        get_rulebook("vn.hnx"),
        get_rulebook("vn.hose"),
        on,
        id=symbol_id,
        sources=(_S["hnx_to_hose_2026"],),
        summary=(
            "stock moves from HNX to HOSE: HOSE band, tick ladder, order types and sessions "
            "apply (announced 2026-11-19; last HNX session 2026-12-23)"
        ),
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
    """``base`` plus one hypothetical version from ``effective`` on.

    ``name`` is ``"controlled_short"`` (``allow_short=True``), ``"t0"`` (``settlement_days=0`` and
    shares sellable on the day bought: ``sell_unsettled=True``) or ``"controlled_short_t0"``
    (both).  The hypothetical version starts from ``base``'s rules in force on ``effective``.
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
    start = base.at(effective).rules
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
    rules = replace(start, notes=(note, *start.notes), **changes)  # type: ignore[arg-type]
    version = ScenarioRuleVersion(
        effective,
        rules,
        tuple(SCENARIO_SOURCES.values()),
        f"{_PREFIX}{name}: " + ", ".join(f"{k}={v}" for k, v in changes.items()),
        True,
        tuple(terms),
    )
    kept = [v for v in base.versions if v.effective < effective]
    return Rulebook(f"{base.id}+{name}", [*kept, version])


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
    "ScenarioRuleVersion",
    "borrow_fee",
    "official_versions",
    "scenario_rulebook",
    "HNX_TO_HOSE_DATE",
    "hnx_rulebook",
    "hnx_to_hose",
    "hose_rulebook",
    "upcom_rulebook",
]
