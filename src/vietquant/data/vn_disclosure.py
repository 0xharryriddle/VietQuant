"""Statutory deadlines for publishing Vietnamese financial statements, by rule version.

A statement of a period is *knowable* only once its issuer has published it.  When a feed gives
only the fiscal period, the legal deadline is a look-ahead-safe upper bound on the availability
time (issuers normally file earlier, some file late: replace the bound by the actual announcement
time whenever you have it).  The deadlines changed with the disclosure circular of the Ministry of
Finance (MoF); each version below was read in the circular's own text (read 2026-11-27):

=========== ================ ======== ========== ======== ============== =======
effective   circular         quarter  quarter,   reviewed half-year      annual
                             (days)   parent     quarter  reviewed       audited
=========== ================ ======== ========== ======== ============== =======
2012-06-01  52/2012/TT-BTC   20       45         -        45 (parent 60) 90
2016-01-01  155/2015/TT-BTC  20       20 (<= 30) -        45 (<= 60)     90
2021-01-01  96/2020/TT-BTC   20       30         45       45 (parent 60) 90
=========== ================ ======== ========== ======== ============== =======

* Days are counted from the end of the period.  A *reviewed* statement is due within 5 days of the
  auditor signing the review report and no later than the figure shown; quarterly statements
  are otherwise due at the "quarter" figure.  "Parent" means the issuer is a parent company or a
  higher-level accounting unit with subordinate accounting units (consolidated or combined
  statements).  "(<= 30)" / "(<= 60)": under Circular 155/2015 the deadline stays 20 / 45 days
  and the SSC may extend it to at most 30 / 60 days on the issuer's written request
  (art. 11(2)(b), 11(3)(b)); ``extended=True`` returns that maximum.  Circular 52/2012 art. 10
  carries a rule for requests as well, which was not read, so its extension is not encoded.
* The annual audited statement is due within 10 days of the auditor's signature and no later
  than 90 days after the fiscal year end, for **every public company** (art. 7(1) of 52/2012,
  art. 8(1) of 155/2015, art. 10(1) of 96/2020).  Half-year, quarterly and reviewed statements are
  due only from **listed companies and large-scale public companies** (art. 10 of 52/2012,
  art. 11 of 155/2015, art. 14 of 96/2020); for any other public company
  :func:`statement_deadline` returns ``None`` (no statutory deadline).  An extension of the
  annual deadline for consolidated statements (art. 8(1)(c) of 155/2015) was not read in full and
  is **[unverified]**.
* Circular 96/2020 took effect on 2021-01-01 and replaced 155/2015, with the transition that the
  statements of fiscal year 2020 stay under 155/2015 (transition clause quoted in the
  consolidated text); the version is therefore chosen by the **period end date**.  Circular
  52/2012 took effect 2012-06-01 (official gazette) and 155/2015 on 2016-01-01 (art. 36).  The
  consolidated text 10/VBHN-BTC of 2026-04-20 folds in Circulars 68/2024, 18/2025 and 08/2026 and
  keeps the figures above, so no later version is encoded.  Dates before 2012-06-01 are refused.
* Whether a deadline falling on a weekend or holiday moves to the next working day is not stated
  in those circulars (general civil-law rules may apply) **[unverified]**; the calendar day is
  used.
* Related: a listed stock is put under restriction when the audited annual or reviewed half-year
  statements are filed more than 45 days after the deadline (Decision 22/QD-HDTV art. 38).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from vietquant.markets.rulebook import RulebookDateError

_TZ = ZoneInfo("Asia/Ho_Chi_Minh")

SOURCES: dict[str, str] = {
    "tt52_2012": "https://lawplayer.com/vn/act/vn-vbpl-27404/section/chapter-2",
    # Circular 52/2012/TT-BTC (2012-04-05, effective 2012-06-01 per
    # https://congbao.chinhphu.vn/van-ban/thong-tu-so-52-2012-tt-btc-2129.htm): arts 7 and 10
    "tt155_2015": "https://lawplayer.com/vn/act/vn-vbpl-91233/section/chapter-3",
    # Circular 155/2015/TT-BTC (2015-10-06, effective 2016-01-01): arts 8 and 11
    "tt96_2020": (
        "http://static1.vietstock.vn/vietstock/2020/Thong-tu-so-96%20-huong-dan-CBTT-TTCK.pdf"
    ),
    # Circular 96/2020/TT-BTC (2020-11-16, effective 2021-01-01): arts 10 and 14
    "vbhn10_2026": (
        "https://vbpl.vn/van-ban/chi-tiet/van-ban-hop-nhat-so-10-vbhn-btc-thong-tu-so-96-2020-"
        "tt-btc-huong-dan-cong-bo-thong-tin-tren-thi-truong-chung-khoan--"
        "7c7664b0-6950-11f1-9474-abb30e0b2ffb"
    ),  # consolidated text 10/VBHN-BTC (2026-04-20); text read at hethongphapluat.com
}

KINDS = ("quarterly", "quarterly_reviewed", "semiannual_reviewed", "annual_audited")


@dataclass(frozen=True, slots=True)
class FilingRule:
    """Disclosure deadlines in days after period end, from ``effective`` (see the module doc).

    ``None`` means the circular sets no figure: ``quarterly_reviewed`` before 2021 has only the
    "5 days after the review report" limit, and an extension field is ``None`` where no
    extension was read.
    """

    effective: date
    circular: str
    quarterly: int
    quarterly_parent: int
    quarterly_reviewed: int | None
    semiannual_reviewed: int
    semiannual_reviewed_parent: int
    annual_audited: int
    quarterly_extended: int | None
    semiannual_extended: int | None
    sources: tuple[str, ...]


FILING_RULES: tuple[FilingRule, ...] = (
    FilingRule(
        date(2012, 6, 1), "52/2012/TT-BTC", 20, 45, None, 45, 60, 90, None, None,
        (SOURCES["tt52_2012"],),
    ),
    FilingRule(
        date(2016, 1, 1), "155/2015/TT-BTC", 20, 20, None, 45, 45, 90, 30, 60,
        (SOURCES["tt155_2015"],),
    ),
    FilingRule(
        date(2021, 1, 1), "96/2020/TT-BTC", 20, 30, 45, 45, 60, 90, None, None,
        (SOURCES["tt96_2020"], SOURCES["vbhn10_2026"]),
    ),
)  # fmt: skip


def filing_rule(period_end: date) -> FilingRule:
    """The disclosure rule governing a statement whose period ends on ``period_end``.

    Raises ``RulebookDateError`` before the first encoded version (2012-06-01).
    """
    found = None
    for rule in FILING_RULES:
        if rule.effective <= period_end:
            found = rule
    if found is None:
        raise RulebookDateError(
            f"{period_end}: no disclosure rule encoded before {FILING_RULES[0].effective}"
        )
    return found


def statement_deadline(
    period_end: date,
    kind: str = "quarterly",
    *,
    parent: bool = False,
    full_disclosure: bool = True,
    extended: bool = False,
) -> date | None:
    """Last day by which the statement of the period ending ``period_end`` must be public.

    ``kind``: ``"quarterly"`` (unreviewed quarterly statement), ``"quarterly_reviewed"`` (only
    from 2021; ``None`` before: there is no day figure), ``"semiannual_reviewed"`` or
    ``"annual_audited"``.  ``parent`` selects the longer deadline of parent companies and
    higher-level accounting units; ``full_disclosure=False`` is a public company that is neither
    listed nor large-scale (only the annual statement is due, anything else gives ``None``);
    ``extended=True`` adds the SSC extension of Circular 155/2015 where one exists.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    rule = filing_rule(period_end)
    if kind == "annual_audited":
        days: int | None = rule.annual_audited
    elif not full_disclosure:
        return None
    elif kind == "quarterly":
        days = rule.quarterly_parent if parent else rule.quarterly
        if extended and rule.quarterly_extended is not None:
            days = max(days, rule.quarterly_extended)
    elif kind == "quarterly_reviewed":
        days = rule.quarterly_reviewed
    else:
        days = rule.semiannual_reviewed_parent if parent else rule.semiannual_reviewed
        if extended and rule.semiannual_extended is not None:
            days = max(days, rule.semiannual_extended)
    return None if days is None else period_end + timedelta(days=days)


def statement_available_at(
    period_end: date,
    kind: str = "quarterly",
    *,
    parent: bool = False,
    full_disclosure: bool = True,
    extended: bool = False,
) -> datetime | None:
    """End of the statutory deadline (23:59:59 Vietnam time) of :func:`statement_deadline`, or
    ``None`` when there is none."""
    deadline = statement_deadline(
        period_end, kind, parent=parent, full_disclosure=full_disclosure, extended=extended
    )
    if deadline is None:
        return None
    return datetime(deadline.year, deadline.month, deadline.day, 23, 59, 59, tzinfo=_TZ)


__all__ = [
    "FILING_RULES",
    "KINDS",
    "SOURCES",
    "FilingRule",
    "filing_rule",
    "statement_available_at",
    "statement_deadline",
]
