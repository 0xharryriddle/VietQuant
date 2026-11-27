"""e-Stat, the portal of Japanese official statistics (API 3.0, key in ``ESTAT_APP_ID``).

Sources: https://www.e-stat.go.jp/api/en/api-info/api-spec (API 3.0 specification) and
https://www.e-stat.go.jp/estat/html/machine-readable-stats-format.pdf (time-axis code system).

e-Stat serves *tables*, not series: one ``statsDataId`` holds many series, one per combination
of the dimension codes ``tab`` (measure), ``cat01``..``cat15`` (classifications) and ``area``.

Series code format: ``"<statsDataId>[/<dim>=<code>]..."``, for example
``"0003427113/cat01=100/area=00000"``.  ``search`` finds tables (``getStatsList``); ``fetch``
pins the dimensions named in the code through ``cdTab``/``cdCatNN``/``cdArea`` and refuses to
guess when the remaining table still holds several series, listing the open dimensions and
a few of their codes.

Time codes are ten digits ``YYYY`` + ``0`` (calendar) or ``1`` (fiscal year) + half
(``0``/``1``/``2``) + ``MMMM`` (``0000`` year, ``0101`` January, ``0103`` January-March ...).
Calendar year, half-year, quarter and month codes map to canonical periods; fiscal-year codes
are dropped with a warning, because a fiscal period labelled as a calendar one would be dated
too early.  Special characters instead of numbers (``-``, ``x``, ``...``) are requested as
empty (``replaceSpChar=2``) and dropped.

This module was written against the specification and a synthetic fixture only: no app id was
available to exercise the live service.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError, credential
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta, period_frequency
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

_BASE = "https://api.e-stat.go.jp/rest/3.0/app/json"
_TERMS = "https://www.e-stat.go.jp/en/terms-of-use"
_ROOT = {"getStatsList": "GET_STATS_LIST", "getStatsData": "GET_STATS_DATA"}
_MAX_PAGES = 20
_ID = re.compile(r"^[0-9]{10}$")
_DIMS = ("tab", *(f"cat{n:02d}" for n in range(1, 16)), "area")
_DIM_CODE = re.compile(r"^[0-9A-Za-z_.\-]{1,32}$")
_PARAM = {
    "tab": "cdTab",
    "area": "cdArea",
    **{f"cat{n:02d}": f"cdCat{n:02d}" for n in range(1, 16)},
}
_QUARTER = {"0103": 1, "0406": 2, "0709": 3, "1012": 4}


def _split_code(code: str) -> tuple[str, dict[str, str]]:
    stats_id, *pins = code.split("/")
    selected: dict[str, str] = {}
    for pin in pins:
        dim, sep, value = pin.partition("=")
        if not sep or dim not in _DIMS or not _DIM_CODE.match(value) or dim in selected:
            raise AdapterError(f"estat_jp: bad dimension selector {pin!r} in {code!r}")
        selected[dim] = value
    if not _ID.match(stats_id):
        raise AdapterError(
            f"estat_jp code {code!r} must start with a 10-digit statsDataId "
            "(e.g. 0003427113/cat01=100/area=00000)"
        )
    return stats_id, selected


def _as_list(node: object) -> list:
    """e-Stat's JSON gives a bare object where XML would repeat an element once."""
    if node is None:
        return []
    return node if isinstance(node, list) else [node]


def _text(node: object) -> str:
    if isinstance(node, dict):
        return str(node.get("$", ""))
    return "" if node is None else str(node)


def time_period(code: str) -> str | None:
    """Canonical period of an e-Stat calendar time code; ``None`` for fiscal or odd codes."""
    if len(code) != 10 or not code.isdigit() or code[4] != "0":
        return None
    year, half, span = code[:4], code[5], code[6:]
    if span == "0000":
        if half == "0":
            return year
        return f"{year}-S{half}" if half in ("1", "2") else None
    if half != "0":
        return None
    first, last = span[:2], span[2:]
    if first == last and 1 <= int(first) <= 12:
        return f"{year}-{first}"
    if span in _QUARTER:
        return f"{year}-Q{_QUARTER[span]}"
    return None


def _cycle_frequency(cycle: str) -> tuple[str, bool]:
    """``(frequency, stated)`` from a table's English ``CYCLE`` text."""
    text = cycle.lower()
    for word, letter in (("month", "M"), ("quarter", "Q"), ("half", "S"), ("day", "D")):
        if word in text:
            return letter, True
    if "year" in text or "annual" in text:
        return "A", True
    return "A", False


def _result(node: dict, what: str) -> None:
    result = node.get("RESULT") or {}
    status = result.get("STATUS")
    if status not in (0, 1, "0", "1"):
        raise AdapterError(f"estat_jp {what}: status {status}: {result.get('ERROR_MSG')}")


class EstatJp:
    """e-Stat Japan official statistics."""

    info = MacroProviderInfo(
        name="estat_jp",
        title="e-Stat, portal site of official statistics of Japan",
        coverage=(
            "Japan: official statistics of all ministries (CPI, labour force, household survey, "
            "industrial production, national accounts, census, ...), national and regional"
        ),
        areas=("JPN",),
        requires_key=True,
        free_tier=(
            "free application ID from https://www.e-stat.go.jp/api (registration); up to 100,000 "
            "values per request, paged with NEXT_KEY"
        ),
        terms_url=_TERMS,
        docs_url="https://www.e-stat.go.jp/api/en/api-info/api-spec",
        license=(
            "Government of Japan Standard Terms of Use 2.0, compatible with CC BY 4.0: credit "
            f"e-Stat and the source statistics ({_TERMS})"
        ),
        env=("ESTAT_APP_ID",),
        vintages=False,
        verified="",
        notes=(
            "Not exercised live: no ESTAT_APP_ID was available; fixture-tested against the "
            "API 3.0 specification.",
            "Code format '<statsDataId>[/<dim>=<code>]...', e.g. 0003427113/cat01=100/area=00000.",
            "search returns tables; pin dimensions in the code until one series remains.",
            "Fiscal-year time codes are dropped (see module docstring).",
        ),
    )

    #: frequency letter -> days after period end before a value is normally public.
    publication_lag = {
        # [unverified] conservative: each survey has its own release calendar, listed per table
        # as OPEN_DATE in getStatsList; none of these figures is read from that calendar.
        "D": 3,
        "M": 60,
        "Q": 100,
        "S": 150,
        "A": 240,
    }

    def __init__(self, *, limiter: RateLimiter | None = None) -> None:
        self._limiter = limiter or RateLimiter(1.0)

    def __repr__(self) -> str:
        return "EstatJp()"

    def _get(self, service: str, params: dict[str, str | int]) -> tuple[bytes, dict]:
        full = {"appId": credential("ESTAT_APP_ID"), "lang": "E", **params}
        body = request("GET", f"{_BASE}/{service}", params=full, limiter=self._limiter)
        data = common.decode_json(body, f"estat_jp {service}")
        node = data.get(_ROOT[service]) if isinstance(data, dict) else None
        if not isinstance(node, dict):
            raise AdapterError(f"estat_jp {service}: unexpected response")
        _result(node, service)
        return body, node

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        _, node = self._get(
            "getStatsList", {"searchWord": " AND ".join(common.query_words(query)), "limit": limit}
        )
        tables = _as_list((node.get("DATALIST_INF") or {}).get("TABLE_INF"))
        found = []
        for table in tables[:limit]:
            stats_id = table.get("@id")
            if not stats_id:
                continue
            frequency, stated = _cycle_frequency(_text(table.get("CYCLE")))
            notes = [
                "table: pin dimensions with /<dim>=<code> until one series remains",
                f"survey date {_text(table.get('SURVEY_DATE'))}, "
                f"opened {_text(table.get('OPEN_DATE'))}, "
                f"updated {_text(table.get('UPDATED_DATE'))}",
            ]
            if not stated:
                notes.append(
                    f"cycle {_text(table.get('CYCLE'))!r} not recognised; frequency unverified"
                )
            found.append(
                SeriesMeta(
                    provider="estat_jp",
                    code=str(stats_id),
                    title=f"{_text(table.get('STATISTICS_NAME'))}: {_text(table.get('TITLE'))}",
                    frequency=frequency,
                    area="JPN",
                    source_url=f"https://www.e-stat.go.jp/en/stat-search/database?statdisp_id={stats_id}",
                    license="Government of Japan Standard Terms of Use 2.0 (CC BY 4.0 compatible)",
                    notes=tuple(notes),
                )
            )
        return found

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage("estat_jp", vintage)
        common.check_range(start, end, ordered=False)
        stats_id, selected = _split_code(code)
        params: dict[str, str | int] = {
            "statsDataId": stats_id,
            "metaGetFlg": "Y",
            "annotationGetFlg": "N",
            "explanationGetFlg": "N",
            "replaceSpChar": 2,
        }
        params.update({_PARAM[dim]: value for dim, value in selected.items()})
        bodies: list[bytes] = []
        values: list[dict] = []
        classes: dict[str, dict[str, dict]] = {}
        table_title = ""
        position: str | None = None
        for _ in range(_MAX_PAGES):
            page_params = dict(params)
            if position is not None:
                page_params["startPosition"] = position
            body, node = self._get("getStatsData", page_params)
            bodies.append(body)
            data = node.get("STATISTICAL_DATA") or {}
            if not classes:
                for obj in _as_list((data.get("CLASS_INF") or {}).get("CLASS_OBJ")):
                    classes[str(obj.get("@id"))] = {
                        str(c.get("@code")): c for c in _as_list(obj.get("CLASS"))
                    }
                table_inf = data.get("TABLE_INF") or {}
                table_title = (
                    f"{_text(table_inf.get('STATISTICS_NAME'))}: {_text(table_inf.get('TITLE'))}"
                )
            values.extend(_as_list((data.get("DATA_INF") or {}).get("VALUE")))
            position = (data.get("RESULT_INF") or {}).get("NEXT_KEY")
            if not position:
                break
        else:
            raise AdapterError(
                f"estat_jp: {code!r} spans more than {_MAX_PAGES} pages; pin more dimensions"
            )
        if not values:
            raise AdapterError(f"estat_jp: no values for {code!r}")

        open_dims = self._open_dimensions(values, classes)
        if open_dims:
            raise AdapterError(
                f"estat_jp: {code!r} still mixes several series; pin " + "; ".join(open_dims)
            )

        parsed: list[tuple[str, MacroPoint, str]] = []
        dropped_fiscal = 0
        for row in values:
            period = time_period(str(row.get("@time", "")))
            value = common.to_decimal(row.get("$"))
            if period is None:
                dropped_fiscal += 1
                continue
            if value is None:
                continue
            parsed.append(
                (
                    period_frequency(period),
                    MacroPoint(period=period, value=value),
                    str(row.get("@unit", "")),
                )
            )
        if not parsed:
            raise AdapterError(f"estat_jp: {code!r} has no calendar-period values")
        frequency = Counter(kind for kind, _, _ in parsed).most_common(1)[0][0]
        warnings = []
        mixed = sum(1 for kind, _, _ in parsed if kind != frequency)
        if mixed:
            warnings.append(f"{mixed} values of another frequency than {frequency} were dropped")
        if dropped_fiscal:
            warnings.append(
                f"{dropped_fiscal} values with fiscal-year or unrecognised time codes were dropped"
            )
        unit_text = Counter(unit for _, _, unit in parsed).most_common(1)[0][0]
        unit, scale = common.split_unit(unit_text)
        names = [
            _text(classes[dim][value].get("@name"))
            for dim, value in self._first_codes(values[0], classes)
        ]
        points = sorted(
            (
                point
                for kind, point, _ in parsed
                if kind == frequency and common.in_range(point.period, start, end)
            ),
            key=lambda point: point.period,
        )
        meta = SeriesMeta(
            provider="estat_jp",
            code=code,
            title=" / ".join([table_title, *names]),
            frequency=frequency,
            unit=unit,
            area="JPN",
            scale=scale,
            source_url=f"https://www.e-stat.go.jp/en/stat-search/database?statdisp_id={stats_id}",
            license="Government of Japan Standard Terms of Use 2.0 (CC BY 4.0 compatible)",
        )
        cite_params = {"statsDataId": stats_id, **{_PARAM[d]: v for d, v in selected.items()}}
        return FetchResult(
            meta=meta,
            points=tuple(points),
            citation=common.citation(
                "estat_jp", "/rest/3.0/app/json/getStatsData", cite_params, bodies
            ),
            warnings=tuple(warnings),
        )

    @staticmethod
    def _first_codes(row: dict, classes: dict[str, dict[str, dict]]) -> list[tuple[str, str]]:
        return [
            (dim, str(row[f"@{dim}"]))
            for dim in _DIMS
            if f"@{dim}" in row and str(row[f"@{dim}"]) in classes.get(dim, {})
        ]

    @staticmethod
    def _open_dimensions(values: list[dict], classes: dict[str, dict[str, dict]]) -> list[str]:
        out = []
        for dim in _DIMS:
            codes = sorted({str(row[f"@{dim}"]) for row in values if f"@{dim}" in row})
            if len(codes) > 1:
                sample = ", ".join(
                    f"{c}={_text(classes.get(dim, {}).get(c, {}).get('@name'))}" for c in codes[:4]
                )
                out.append(
                    f"{dim} ({len(codes)} values: {sample}{', ...' if len(codes) > 4 else ''})"
                )
        return out


__all__ = ["EstatJp", "time_period"]
