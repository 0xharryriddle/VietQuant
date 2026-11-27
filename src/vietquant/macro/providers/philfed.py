"""Philadelphia Fed Real-Time Data Set for Macroeconomists (RTDSM): a keyless ALFRED substitute.

Each variable is one xlsx workbook with the observation dates in column A (``1947:Q1`` or
``1947:01``) and one column per vintage, headed ``<VARIABLE><yy>Q<q>`` (quarterly vintages,
``CPI94Q3``) or ``<VARIABLE><yy>M<m>`` (monthly vintages, ``EMPLOY26M10``); ``#N/A`` marks a value
that did not exist in that vintage.  Files:
``https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/real-time-data/data-files/
xlsx/<file>.xlsx`` (the variable pages are listed at
https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-full-time-series-history).

Series code: the variable name, ``ROUTPUT``, ``NOUTPUT``, ``RCON``, ``P``, ``PCONX`` (core PCE
price index), ``CPI``, ``RUC`` (unemployment rate), ``M1``, ``M2``, ``EMPLOY`` (nonfarm payrolls).

Every non-missing (observation period, vintage) cell becomes a ``MacroPoint`` with
``pit="vintage"``, ``revision`` = the vintage label (``"2026Q4"``, ``"2026M10"``) and
``available_at`` = the vintage date.  ``fetch(code)`` returns the full history (one point per
period and vintage, ordered by period then vintage); ``fetch(code, vintage=t)`` returns, for each
period, the value of the latest vintage dated at or before ``t`` (what a researcher could see at
``t``).  The largest file (``EMPLOY``, 744 monthly vintages) gives about 390,000 points for the
full history; narrow ``start``/``end`` or pass ``vintage=``.

Vintage dates.  "The *vintage date* ... refers to the date on which the data were available to
the public" and each column "shows the entire time-series history ... that would have been
available ... at the vintage date shown in the column header"
(https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/documentation/gen_doc_nonNIPA.pdf,
read 2026-11-27).  Quarterly vintages are mid-quarter: "We tried to time the vintages as close as
possible to the 15th of the middle month of each quarter, and we do not incorporate the data of any
release published after the 15th" (same document; ``Q1`` = mid-February, ``Q2`` May, ``Q3``
August, ``Q4`` November; ``CPI94Q3`` = about 15 August 1994).  For the NIPA variables the general
notes (gen_doc_NIPA.pdf, same folder) only say "the middle month of each quarter (February, May,
August, and November)"; the 15th is used for them as well.  Monthly vintages (``M``) are dated the
15th of the month by analogy [unverified].  ``available_at`` is 23:59:59 America/New_York on that
day (conservative: the vintage is never treated as known earlier than its date).

Point in time caveat.  The data set was assembled after the fact; ``available_at`` is when the
agencies' data were public, not when this workbook was.  The pages state "All data are updated at
the end of each month", so a store that captures values stamps the capture time as well.

Terms: no licence is stated on the data pages; the Philadelphia Fed asks users to cite the data
set (Croushore and Stark, 2001, "A real-time data set for macroeconomists", Journal of
Econometrics 105) [unverified: the terms page was not reachable].
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import ClassVar
from zoneinfo import ZoneInfo

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_end
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["PhilFedProvider"]

_NAME = "philfed"
_BASE = (
    "https://www.philadelphiafed.org/-/media/frbp/assets/surveys-and-data/"
    "real-time-data/data-files/xlsx"
)
_PAGE = "https://www.philadelphiafed.org/surveys-and-data/real-time-data-research"
_DOCS = (
    "https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/"
    "real-time-data-set-for-macroeconomists"
)
_ET = ZoneInfo("America/New_York")
_LIMITER = RateLimiter(0.5)
_MAX_BODY = 20 * 1024 * 1024
_MAX_PART = 64 * 1024 * 1024  # EMPLOY's sheet is 33 MB of XML and grows with every vintage
_LICENSE = (
    "No licence stated on the data pages; cite the Philadelphia Fed Real-Time Data Set for "
    "Macroeconomists (Croushore and Stark 2001) [unverified]"
)
_DATE_ROW = re.compile(r"^(\d{4}):(?:Q([1-4])|(\d{2}))$")
_VINTAGE = re.compile(r"^(\d{2})([QM])(\d{1,2})$")

# File name, observation frequency, title, unit, scale, vintage frequency (units from the variable
# pages https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/<variable>).
_VARIABLES: dict[str, tuple[str, str, str, str, int]] = {
    "ROUTPUT": ("ROUTPUTQvQd", "Q", "Real GNP/GDP", "billions of real USD", 9),
    "NOUTPUT": ("NOUTPUTQvQd", "Q", "Nominal GNP/GDP", "billions of USD", 9),
    "RCON": ("rconqvqd", "Q", "Real personal consumption expenditures", "billions of real USD", 9),
    "P": ("PQvQd", "Q", "Price index for GNP/GDP", "index, base varies by vintage", 0),
    "PCONX": (
        "PCONXQvQd",
        "Q",
        "Core price index for personal consumption expenditures (core PCE)",
        "index, base varies by vintage",
        0,
    ),
    "CPI": ("cpiQvMd", "M", "Consumer price index", "index level", 0),
    "RUC": ("rucQvMd", "M", "Unemployment rate", "percent", 0),
    "M1": ("m1QvMd", "M", "M1 money stock", "billions of USD", 9),
    "M2": ("m2QvMd", "M", "M2 money stock", "billions of USD", 9),
    "EMPLOY": ("employMvMd", "M", "Nonfarm payroll employment", "thousands of employees", 3),
}
_NOTES = {
    "ROUTPUT": "Quarterly vintages 1965:Q4 to present.",
    "EMPLOY": "Monthly vintages from 1964:M12; the workbook is large (about 2 MB, 33 MB of XML).",
}


def _meta(code: str) -> SeriesMeta:
    _file, freq, title, unit, scale = _VARIABLES[code]
    notes = [
        "Every (period, vintage) is one point: revision = vintage label, available_at = the "
        "vintage date (15th of the vintage month, 23:59:59 New York time).",
        "vintage=t returns the latest vintage at or before t for each period.",
        "Seasonally adjusted per the variable page.",
    ]
    if code in _NOTES:
        notes.append(_NOTES[code])
    return SeriesMeta(
        provider=_NAME,
        code=code,
        title=f"{title} (Real-Time Data Set, all vintages)",
        frequency=freq,
        unit=unit,
        area="USA",
        concept="",
        seasonal="SA",
        scale=scale,
        source_url=f"{_PAGE}/{code.lower()}",
        license=_LICENSE,
        notes=tuple(notes),
    )


_CURATED = tuple(_meta(code) for code in _VARIABLES)


def vintage_date(label: str) -> date:
    """The 15th of the vintage month of a label such as ``94Q3`` or ``26M10``."""
    match = _VINTAGE.match(label)
    if match is None:
        raise AdapterError(f"{_NAME}: bad vintage label {label!r}")
    yy, kind, n = int(match.group(1)), match.group(2), int(match.group(3))
    year = 1900 + yy if yy >= 60 else 2000 + yy
    if kind == "Q":
        if not 1 <= n <= 4:
            raise AdapterError(f"{_NAME}: bad vintage quarter in {label!r}")
        return date(year, 3 * n - 1, 15)
    if not 1 <= n <= 12:
        raise AdapterError(f"{_NAME}: bad vintage month in {label!r}")
    return date(year, n, 15)


def vintage_instant(label: str) -> datetime:
    """The conservative ``available_at`` of a vintage label (end of the 15th, New York)."""
    return common.end_of_day(vintage_date(label), _ET)


def _period(label: str) -> str | None:
    match = _DATE_ROW.match(label.strip())
    if match is None:
        return None
    year, quarter, month = match.groups()
    if quarter:
        return f"{year}-Q{quarter}"
    if not 1 <= int(month) <= 12:
        return None
    return f"{year}-{month}"


def parse_workbook(
    body: bytes, code: str, *, start: str | None = None, end: str | None = None
) -> tuple[list[tuple[str, str, datetime]], dict[str, dict[str, Decimal]]]:
    """``(vintages, values)``: vintages as ``(column, label, instant)`` in time order and
    ``values[period][column]`` as ``Decimal`` for every non-missing cell."""
    what = f"{_NAME}: {code}"
    cells = common.Workbook(body, what, max_bytes=_MAX_BODY, max_part=_MAX_PART).sheet()
    if cells.get("A1", "").strip().upper() != "DATE":
        raise AdapterError(f"{what}: A1 is {cells.get('A1')!r}, expected 'DATE'")
    prefix = code
    vintages: dict[str, tuple[str, datetime]] = {}
    rows: dict[int, str] = {}
    for ref, text in cells.items():
        row = common.row_number(ref)
        column = common.col_letters(ref)
        if row == 1 and column != "A":
            head = text.strip()
            if not head.upper().startswith(prefix):
                raise AdapterError(f"{what}: header {head!r} does not start with {prefix}")
            label = head[len(prefix) :]
            vintages[column] = (label, vintage_instant(label))
        elif column == "A" and row > 1:
            period = _period(text)
            if period is not None and common.in_range(period, start, end):
                rows[row] = period
    if not vintages or not rows:
        raise AdapterError(f"{what}: workbook has no vintage columns or no observation rows")
    values: dict[str, dict[str, Decimal]] = {}
    for ref, text in cells.items():
        column = common.col_letters(ref)
        if column == "A" or column not in vintages:
            continue
        period = rows.get(common.row_number(ref))
        if period is None:
            continue
        number = common.finite_decimal(text)
        if number is not None:
            values.setdefault(period, {})[column] = number
    ordered = sorted(
        ((column, label, at) for column, (label, at) in vintages.items()),
        key=lambda v: (v[2], common.col_index(v[0])),
    )
    return ordered, values


class PhilFedProvider:
    """Philadelphia Fed Real-Time Data Set for Macroeconomists; no key."""

    info = MacroProviderInfo(
        name=_NAME,
        title="Philadelphia Fed Real-Time Data Set for Macroeconomists",
        coverage="US real and nominal GDP, price indexes, CPI, unemployment, M1, M2, payrolls "
        "with every historical vintage",
        areas=("USA",),
        requires_key=False,
        free_tier="keyless static xlsx files; no published rate limit; one request per 2 s",
        terms_url=_DOCS,
        docs_url=_DOCS,
        license=_LICENSE,
        env=(),
        vintages=True,
        verified=(
            "keyless fetch, 2026-11-27 (all ten variables from the live workbooks; ROUTPUT full "
            "history of 2020-Q1..Q2 and as-of vintage 2020-06-30)"
        ),
        notes=(
            "Code: ROUTPUT, NOUTPUT, RCON, P, PCONX (core PCE), CPI, RUC, M1, M2, EMPLOY.",
            "pit='vintage': revision = vintage label; available_at = the 15th of the vintage "
            "month, end of day New York time (documented as the vintage date).",
            "fetch(code) = full history (every period x vintage); fetch(code, vintage=t) = the "
            "latest vintage at or before t per period.",
            "Files are updated at the end of each month (variable pages).",
        ),
    )

    #: Only used for points without a vintage date, which this provider never emits;
    #: [unverified] the files are updated at the end of each month and a mid-quarter vintage
    #: becomes available there at the latest.
    publication_lag: ClassVar[Mapping[str, int]] = {"M": 45, "Q": 75}
    #: [unverified] polite: "All data are updated at the end of each month" (variable pages).
    min_interval_s: ClassVar[float] = 3600.0

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        return common.match_curated(query, _CURATED, limit)

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        name = code.strip().upper()
        if name not in _VARIABLES:
            raise AdapterError(
                f"{_NAME}: unknown variable {code!r}; known: {', '.join(_VARIABLES)}"
            )
        if vintage is not None and (vintage.tzinfo is None or vintage.utcoffset() is None):
            raise AdapterError(f"{_NAME}: vintage must be timezone-aware")
        common.check_range(start, end)
        file = _VARIABLES[name][0]
        url = f"{_BASE}/{file}.xlsx"
        raw = request(
            "GET",
            url,
            headers={"Accept": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"},
            timeout=60.0,
            limiter=_LIMITER,
        )
        vintages, values = parse_workbook(raw, name, start=start, end=end)
        cutoff = vintage.astimezone(UTC) if vintage is not None else None
        points: list[MacroPoint] = []
        for period, by_column in values.items():
            known = [
                (at, label, by_column[column])
                for column, label, at in vintages
                if column in by_column and (cutoff is None or at <= cutoff)
            ]
            if cutoff is not None:
                known = known[-1:]
            points.extend(
                MacroPoint(period, value, at, "vintage", label) for at, label, value in known
            )
        points.sort(
            key=lambda p: (period_end(p.period), p.available_at or datetime.min.replace(tzinfo=UTC))
        )
        warnings: list[str] = []
        if not points:
            warnings.append(
                "no observations in the requested window"
                if cutoff is None
                else "no vintage at or before the requested instant"
            )
        return FetchResult(
            _meta(name),
            tuple(points),
            common.citation(
                _NAME,
                f"/-/media/frbp/assets/surveys-and-data/real-time-data/data-files/xlsx/{file}.xlsx",
                {"vintage": cutoff.isoformat()} if cutoff else {},
                [raw],
            ),
            tuple(warnings),
        )
