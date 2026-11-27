"""Bank of Japan Time-Series Data Search API (keyless).

Source: https://www.stat-search.boj.or.jp/info/api_manual_en.pdf (API manual, read 2026-11-27).

* ``getMetadata?db=<DB>`` lists every series of one database; ``getDataCode`` returns values.
* Series code format used here: ``"<DB>/<SERIES_CODE>"``, for example ``"FM01/STRDCLUCON"``
  (uncollateralized overnight call rate, daily) or ``"FM08/FXERM07"`` (yen per US dollar, monthly).
  The BOJ API needs the database name next to the series code.
* Periods follow the series frequency: ``YYYYMMDD`` daily, ``YYYYMM`` monthly, ``YYYYQQ``
  quarterly (``QQ`` is 01-04), ``YYYYHH`` calendar half-year, ``YYYY`` calendar year.
  Fiscal-year series (``ANNUAL(MAR)``, ``SEMIANNUAL(SEP)``) are refused: the canonical period
  has no fiscal year, and labelling one as a calendar year would date its release too early.
  Weekly series are refused because the survey-date convention is not stated in the manual.
* Missing values are ``null`` in the API and are dropped.
"""

from __future__ import annotations

import re
from datetime import datetime

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroError, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

_BASE = "https://www.stat-search.boj.or.jp/api/v1"
_NOTICE = "https://www.stat-search.boj.or.jp/info/notice_en.html"

#: Databases (manual section II.3 (2)) scanned by ``search`` when the query names none.
#: The large ones (CO, FF, PR01, BP01) must be asked for by name: their metadata is megabytes.
_DEFAULT_DBS = ("IR01", "FM01", "FM02", "FM08", "FM09", "MD01", "MD02", "BS01")
_KNOWN_DBS = frozenset(
    """IR01 IR02 IR03 IR04 FM01 FM02 FM03 FM04 FM05 FM06 FM07 FM08 FM09 PS01 PS02 MD01 MD02 MD03
    MD04 MD05 MD06 MD07 MD08 MD09 MD10 MD11 MD12 MD13 MD14 LA01 LA02 LA03 LA04 LA05 BS01 BS02 FF
    OB01 OB02 CO PR01 PR02 PR03 PR04 PF01 PF02 BP01 DER BIS OT""".split()
)

_FREQUENCY = {"DAILY": "D", "MONTHLY": "M", "QUARTERLY": "Q", "SEMIANNUAL": "S", "ANNUAL": "A"}
_DB = re.compile(r"^[A-Z][A-Z0-9]{1,5}$")
_SERIES = re.compile(r"^[A-Za-z0-9_@.\-]{1,64}$")


def _split_code(code: str) -> tuple[str, str]:
    db, sep, series = code.partition("/")
    if not sep or not _DB.match(db) or not _SERIES.match(series):
        raise AdapterError(f"boj code {code!r} is not '<DB>/<SERIES_CODE>' (e.g. FM01/STRDCLUCON)")
    return db, series


def _canonical(frequency: str, raw: object) -> str:
    text = str(raw)
    if frequency == "D" and len(text) == 8:
        return f"{text[:4]}-{text[4:6]}-{text[6:]}"
    if frequency == "M" and len(text) == 6:
        return f"{text[:4]}-{text[4:]}"
    if frequency in ("Q", "S") and len(text) == 6:
        return f"{text[:4]}-{frequency}{int(text[4:])}"
    if frequency == "A" and len(text) == 4:
        return text
    raise AdapterError(f"boj: unexpected date {raw!r} for a {frequency} series")


class Boj:
    """Bank of Japan time-series data."""

    info = MacroProviderInfo(
        name="boj",
        title="Bank of Japan Time-Series Data Search",
        coverage=(
            "Japan: deposit and loan rates, money-market rates, FX, money stock, BOJ accounts, "
            "flow of funds, TANKAN, corporate goods and services price indices, balance of payments"
        ),
        areas=("JPN",),
        requires_key=False,
        free_tier=(
            "free, no key; the BOJ asks clients to avoid excessive access (no numeric limit "
            "published); at most 250 series and 60,000 data points per request"
        ),
        terms_url=_NOTICE,
        docs_url="https://www.stat-search.boj.or.jp/info/api_manual_en.pdf",
        license=(
            "BOJ notice section 1: copying and reproduction allowed with the Bank of Japan "
            "credited as source, except copying for commercial purposes"
        ),
        env=(),
        vintages=False,
        verified="keyless search and fetch (daily, monthly, quarterly series), 2026-11-27",
        notes=(
            "Code format '<DB>/<SERIES_CODE>', e.g. FM01/STRDCLUCON.",
            "search scans IR01, FM01, FM02, FM08, FM09, MD01, MD02, BS01 unless the query names "
            "databases (e.g. 'BP01 current account'); CO, FF, PR01, BP01 metadata is large.",
            "Fiscal-year and weekly series are refused (see module docstring).",
            "The API states only the last update of a series, not when each value appeared, so "
            "points carry no available_at; the store dates them from publication_lag.",
        ),
    )

    #: frequency letter -> days after period end before a value is normally public.
    publication_lag = {
        # Observed 2026-11-27: FM01 daily series ended 2026-11-25 with LAST_UPDATE 2026-11-27.
        "D": 3,
        # [unverified] conservative: the BOJ publishes a release schedule
        # (https://www.stat-search.boj.or.jp/index_en.html) but this table is by frequency only.
        "M": 45,
        # [unverified] conservative (balance of payments, flow of funds and TANKAN differ).
        "Q": 100,
        "S": 150,  # [unverified] conservative
        "A": 200,  # [unverified] conservative
    }

    def __init__(self, *, limiter: RateLimiter | None = None) -> None:
        self._limiter = limiter or RateLimiter(1.0)
        self._metadata: dict[str, list[dict]] = {}

    def __repr__(self) -> str:
        return "Boj()"

    def _get(self, endpoint: str, params: dict[str, str]) -> tuple[bytes, dict]:
        body = request("GET", f"{_BASE}/{endpoint}", params=params, limiter=self._limiter)
        data = common.decode_json(body, f"boj {endpoint}")
        if not isinstance(data, dict) or data.get("STATUS") != 200:
            message = data.get("MESSAGE") if isinstance(data, dict) else None
            raise AdapterError(f"boj {endpoint}: {message or 'unexpected response'}")
        return body, data

    def _database(self, db: str) -> list[dict]:
        if db not in self._metadata:
            _, data = self._get("getMetadata", {"format": "json", "lang": "en", "db": db})
            rows = data.get("RESULTSET")
            if not isinstance(rows, list):
                raise AdapterError(f"boj getMetadata {db}: no RESULTSET")
            self._metadata[db] = rows
        return self._metadata[db]

    @staticmethod
    def _meta(db: str, row: dict) -> SeriesMeta | None:
        frequency = _FREQUENCY.get(str(row.get("FREQUENCY", "")))
        code = row.get("SERIES_CODE")
        if frequency is None or not code:
            return None
        title = str(row.get("NAME_OF_TIME_SERIES", ""))
        lowered = title.lower()
        seasonal = (
            "SA" if "seasonally-adjusted" in lowered or "seasonally adjusted" in lowered else ""
        )
        unit, scale = common.split_unit(str(row.get("UNIT") or ""))
        notes = [f"BOJ database {db}"]
        if row.get("CATEGORY"):
            notes.append(f"category: {row['CATEGORY']}")
        if row.get("NOTES"):
            notes.append(str(row["NOTES"]))
        if row.get("LAST_UPDATE"):
            notes.append(f"last updated {row['LAST_UPDATE']}")
        return SeriesMeta(
            provider="boj",
            code=f"{db}/{code}",
            title=title,
            frequency=frequency,
            unit=unit,
            area="JPN",
            seasonal=seasonal,
            scale=scale,
            source_url="https://www.stat-search.boj.or.jp/index_en.html",
            license="BOJ notice: source credit required; no commercial copying",
            notes=tuple(notes),
        )

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        terms = common.query_words(query)
        named = [word.upper() for word in terms if word.upper() in _KNOWN_DBS]
        terms = [word for word in terms if word.upper() not in _KNOWN_DBS]
        found: list[SeriesMeta] = []
        for db in named or _DEFAULT_DBS:
            for row in self._database(db):
                meta = self._meta(db, row)
                if meta is None:
                    continue
                if common.matches(f"{meta.code} {meta.title}", terms):
                    found.append(meta)
                    if len(found) >= limit:
                        return found
        return found

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage("boj", vintage)
        common.check_range(start, end, ordered=False)
        db, series = _split_code(code)
        params = {"format": "json", "lang": "en", "db": db, "code": series}
        body, data = self._get("getDataCode", params)
        rows = data.get("RESULTSET")
        if not isinstance(rows, list) or not rows:
            raise AdapterError(f"boj: no series {code!r}")
        row = rows[0]
        label = str(row.get("FREQUENCY", ""))
        frequency = _FREQUENCY.get(label)
        if frequency is None:
            raise AdapterError(f"boj: series {code!r} has unsupported frequency {label!r}")
        meta = self._meta(db, row)
        values = row.get("VALUES") or {}
        dates, numbers = values.get("SURVEY_DATES"), values.get("VALUES")
        if (
            not isinstance(dates, list)
            or not isinstance(numbers, list)
            or len(dates) != len(numbers)
        ):
            raise AdapterError(f"boj: malformed VALUES for {code!r}")
        points: list[MacroPoint] = []
        for raw_date, raw_value in zip(dates, numbers, strict=True):
            value = common.to_decimal(raw_value)
            if value is None:
                continue
            period = _canonical(frequency, raw_date)
            if common.in_range(period, start, end):
                points.append(MacroPoint(period=period, value=value))
        warnings = []
        if data.get("NEXTPOSITION") is not None:
            warnings.append("response hit the API limit of 60,000 data points; series is truncated")
        if meta is None:  # pragma: no cover - frequency checked above
            raise MacroError(f"boj: no metadata for {code!r}")
        return FetchResult(
            meta=meta,
            points=tuple(points),
            citation=common.citation("boj", "/api/v1/getDataCode", params, [body]),
            warnings=tuple(warnings),
        )


__all__ = ["Boj"]
