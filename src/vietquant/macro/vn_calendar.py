"""GSO/NSO statistical release calendar as sourced data.

The Vietnam National Statistics Office (Cục Thống kê, formerly the General Statistics Office)
publishes a decision each year, "Lịch phổ biến thông tin thống kê", listing the day on which every
periodic indicator is released.  This module holds the dates for the indicators we read, taken
from these decisions (page: https://www.nso.gov.vn/lich-pho-bien-thong-tin/):

``1367/QĐ-CTK`` (16/12/2025)
    Calendar for 2026, https://www.nso.gov.vn/wp-content/uploads/2025/12/Quyet-dinh-ban-hanh-Lich-PBTTTL_Full.pdf
``03/QĐ-CTK`` (06/01/2026)
    Adjusts the January, February and March 2026 releases (and the Q1 quarterly ones) from the
    3rd to the 6th of the following month,
    https://www.nso.gov.vn/wp-content/uploads/2026/01/QD-03_Kem-phu-luc.pdf
``802/QĐ-CTK`` (30/10/2026)
    Calendar for 2027, https://www.nso.gov.vn/wp-content/uploads/2026/11/Lichphobienthongtinctk_2027.pdf

Reading the three documents row by row shows that every indicator below is scheduled for the same
day within one monthly release package (monthly data of month ``m`` come out in month ``m + 1``;
quarterly data come out with the package of the quarter's last month).  The table is therefore
keyed by month.  A period outside the documents (before December 2025 or after November 2027)
has no sourced date and :func:`release_instant` returns ``None`` so that the store estimates it.

Time of day: the documents give a date only.  :func:`release_instant` returns the *end* of the
release day in Indochina Time (UTC+7, 23:59:59), which cannot be earlier than the real release
(the NSO site published the October 2026 CPI at 09:01 ICT on the scheduled day, see
``posts/62845`` of its REST API).  The footnote ``(*)`` of every calendar says a date that
falls on a state holiday may move to the next working day; weekends and the exchange holidays of
:mod:`vietquant.markets.vn_calendar` (which include the statutory ones and any bridging days) are
therefore rolled forward here.  That matters: the 2027 calendar schedules 3 May and 3 September,
both closed days, and an instant on the scheduled day itself would precede the real release.
The real release can also precede the calendar (the December 2025 CPI was posted on 05/01/2026
for a scheduled 06/01/2026); an end-of-day bound is never earlier than the truth in that case.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta, timezone

from vietquant.macro.model import MacroError, period_frequency
from vietquant.markets.vn_calendar import vn_is_holiday

__all__ = [
    "INDICATORS",
    "SOURCES",
    "release_date",
    "release_decision",
    "release_instant",
]

#: Calendar decisions by number, with the document URL.
SOURCES: dict[str, str] = {
    "1367/QĐ-CTK": "https://www.nso.gov.vn/wp-content/uploads/2025/12/Quyet-dinh-ban-hanh-Lich-PBTTTL_Full.pdf",
    "03/QĐ-CTK": "https://www.nso.gov.vn/wp-content/uploads/2026/01/QD-03_Kem-phu-luc.pdf",
    "802/QĐ-CTK": "https://www.nso.gov.vn/wp-content/uploads/2026/11/Lichphobienthongtinctk_2027.pdf",
}

#: Indicator -> frequency of its period.  Names follow the calendar rows:
#: cpi = "Chỉ số giá tiêu dùng (CPI), chỉ số giá vàng, chỉ số giá Đô la Mỹ";
#: core_cpi = "Chỉ số lạm phát cơ bản"; iip = "Chỉ số sản xuất công nghiệp";
#: retail = "Doanh thu bán lẻ hàng hóa"; trade = "Trị giá hàng hóa xuất khẩu, nhập khẩu";
#: trade_balance = "Cán cân thương mại hàng hóa";
#: socio_report = "Báo cáo tình hình kinh tế - xã hội";
#: gdp = "Tổng sản phẩm trong nước (GDP)"; unemployment = "Tỷ lệ thất nghiệp".
INDICATORS: dict[str, str] = {
    "cpi": "M",
    "core_cpi": "M",
    "iip": "M",
    "retail": "M",
    "trade": "M",
    "trade_balance": "M",
    "socio_report": "M",
    "gdp": "Q",
    "unemployment": "Q",
}

#: (data month, release date, decision).  Later rows of the same month override earlier ones, which
#: is how 03/QĐ-CTK replaces three dates of 1367/QĐ-CTK.
_MONTH_RELEASES: tuple[tuple[str, str, str], ...] = (
    ("2025-12", "2026-01-06", "1367/QĐ-CTK"),
    ("2026-01", "2026-02-03", "1367/QĐ-CTK"),
    ("2026-02", "2026-03-03", "1367/QĐ-CTK"),
    ("2026-03", "2026-04-03", "1367/QĐ-CTK"),
    ("2026-04", "2026-05-03", "1367/QĐ-CTK"),
    ("2026-05", "2026-06-03", "1367/QĐ-CTK"),
    ("2026-06", "2026-07-03", "1367/QĐ-CTK"),
    ("2026-07", "2026-08-03", "1367/QĐ-CTK"),
    ("2026-08", "2026-09-03", "1367/QĐ-CTK"),
    ("2026-09", "2026-10-03", "1367/QĐ-CTK"),
    ("2026-10", "2026-11-03", "1367/QĐ-CTK"),
    ("2026-11", "2026-12-03", "1367/QĐ-CTK"),
    ("2026-01", "2026-02-06", "03/QĐ-CTK"),
    ("2026-02", "2026-03-06", "03/QĐ-CTK"),
    ("2026-03", "2026-04-06", "03/QĐ-CTK"),
    ("2026-12", "2027-01-03", "802/QĐ-CTK"),
    ("2027-01", "2027-02-03", "802/QĐ-CTK"),
    ("2027-02", "2027-03-03", "802/QĐ-CTK"),
    ("2027-03", "2027-04-03", "802/QĐ-CTK"),
    ("2027-04", "2027-05-03", "802/QĐ-CTK"),
    ("2027-05", "2027-06-03", "802/QĐ-CTK"),
    ("2027-06", "2027-07-03", "802/QĐ-CTK"),
    ("2027-07", "2027-08-03", "802/QĐ-CTK"),
    ("2027-08", "2027-09-03", "802/QĐ-CTK"),
    ("2027-09", "2027-10-03", "802/QĐ-CTK"),
    ("2027-10", "2027-11-03", "802/QĐ-CTK"),
    ("2027-11", "2027-12-03", "802/QĐ-CTK"),
)

_ICT = timezone(timedelta(hours=7))
_PACKAGES: dict[str, tuple[date, str]] = {
    month: (date.fromisoformat(when), decision) for month, when, decision in _MONTH_RELEASES
}


def _package_month(indicator: str, period: str) -> str | None:
    """The monthly package a period belongs to; ``None`` for unknown indicators or frequency."""
    freq = INDICATORS.get(indicator)
    if freq is None:
        return None
    kind = period_frequency(period)
    if kind != freq:
        raise MacroError(
            f"{indicator} is a {'monthly' if freq == 'M' else 'quarterly'} "
            f"indicator; got {period!r}"
        )
    if kind == "Q":
        return f"{period[:4]}-{3 * int(period[6]):02d}"
    return period


def release_date(indicator: str, period: str) -> date | None:
    """Calendar release date of ``indicator`` for ``period`` as in the decision, or ``None``.

    ``None`` means the indicator is unknown or no decision of ours covers the period.
    """
    month = _package_month(indicator, period)
    entry = _PACKAGES.get(month) if month else None
    return entry[0] if entry else None


def release_decision(indicator: str, period: str) -> str | None:
    """Number of the decision that sets :func:`release_date` (a key of :data:`SOURCES`)."""
    month = _package_month(indicator, period)
    entry = _PACKAGES.get(month) if month else None
    return entry[1] if entry else None


def release_instant(indicator: str, period: str) -> datetime | None:
    """Conservative instant (UTC) at which ``indicator`` for ``period`` is public, or ``None``.

    End of the release day, 23:59:59 ICT; a weekend or holiday rolls to the next working day (see
    the module docstring).  ``None`` for years without a sourced calendar or unknown indicators.
    """
    day = release_date(indicator, period)
    if day is None:
        return None
    while day.weekday() >= 5 or vn_is_holiday(day):
        day += timedelta(days=1)
    return datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=_ICT).astimezone(UTC)
