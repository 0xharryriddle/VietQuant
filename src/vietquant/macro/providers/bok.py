"""Bank of Korea ECOS Open API (key in ``BOK_ECOS_KEY``).

Source: https://ecos.bok.or.kr/api/ (ECOS developer guide).  Services used, all ``GET`` with the
key as a path segment: ``StatisticTableList``, ``StatisticItemList`` and ``StatisticSearch``.

Series code format: ``"<STAT_CODE>/<CYCLE>/<ITEM1>[/<ITEM2>[/<ITEM3>[/<ITEM4>]]]"``, for
example ``"722Y001/M/0101000"`` (Bank of Korea base rate, monthly) or ``"901Y009/M/0"``
(consumer price index, total).  ``CYCLE`` is ``A``, ``S``, ``Q``, ``M`` or ``D``.  Tables with
several item groups need one item code per group; a code that leaves a group open is refused
with the number of series it would mix.  Semi-monthly (``SM``) tables are not supported.

The key sits in the URL path, so it is stripped from every error message and never stored in
the citation or ``repr``.  The literal key ``sample`` works for at most ten rows per request.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError, credential
from vietquant.macro.model import (
    FetchResult,
    MacroPoint,
    SeriesMeta,
    period_end,
    period_start,
)
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

_BASE = "https://ecos.bok.or.kr/api"
_CYCLES = ("A", "S", "Q", "M", "D")
_STAT = re.compile(r"^[0-9A-Za-z]{3,12}$")
_ITEM = re.compile(r"^[0-9A-Za-z_.\-]{1,32}$")
_STAT_LIKE = re.compile(r"^(?:\d{3}[A-Za-z]\d{3}|\d{10})$")
_MAX_ROWS = 200_000
_MAX_TABLE_EXPANSION = 5

_FIRST = {"A": "1900", "S": "1900S1", "Q": "1900Q1", "M": "190001", "D": "19000101"}
_TIME = {
    "A": re.compile(r"^(\d{4})$"),
    "S": re.compile(r"^(\d{4})S([12])$"),
    "Q": re.compile(r"^(\d{4})Q([1-4])$"),
    "M": re.compile(r"^(\d{4})(\d{2})$"),
    "D": re.compile(r"^(\d{4})(\d{2})(\d{2})$"),
}


def _label(day: date, cycle: str) -> str:
    """ECOS request/response time label of the period of ``cycle`` that contains ``day``."""
    if cycle == "A":
        return f"{day.year}"
    if cycle == "S":
        return f"{day.year}S{1 if day.month <= 6 else 2}"
    if cycle == "Q":
        return f"{day.year}Q{(day.month - 1) // 3 + 1}"
    if cycle == "M":
        return f"{day.year}{day.month:02d}"
    return f"{day.year}{day.month:02d}{day.day:02d}"


def _canonical(cycle: str, text: str) -> str | None:
    match = _TIME[cycle].match(text)
    if match is None:
        return None
    parts = match.groups()
    if cycle == "A":
        return parts[0]
    if cycle in ("S", "Q"):
        return f"{parts[0]}-{cycle}{parts[1]}"
    return "-".join(parts)


def _split_code(code: str) -> tuple[str, str, list[str]]:
    parts = code.split("/")
    if len(parts) < 3 or len(parts) > 6 or parts[1] not in _CYCLES:
        raise AdapterError(
            f"bok code {code!r} is not '<STAT_CODE>/<A|S|Q|M|D>/<ITEM1>[/<ITEM2>...]' "
            "(e.g. 722Y001/M/0101000)"
        )
    stat, cycle, items = parts[0], parts[1], parts[2:]
    if not _STAT.match(stat) or not all(_ITEM.match(item) for item in items):
        raise AdapterError(f"bok code {code!r} has an invalid stat or item code")
    return stat, cycle, items


class Bok:
    """Bank of Korea ECOS statistics."""

    info = MacroProviderInfo(
        name="bok",
        title="Bank of Korea ECOS Open API",
        coverage=(
            "Korea: monetary and financial statistics, interest rates, exchange rates, prices, "
            "national accounts, balance of payments, business surveys"
        ),
        areas=("KOR",),
        requires_key=True,
        free_tier=(
            "free key from https://ecos.bok.or.kr (registration); the public key 'sample' "
            "returns at most 10 rows per request; daily call limits are not published "
            "[unverified]"
        ),
        terms_url="https://ecos.bok.or.kr/api/#/",
        docs_url="https://ecos.bok.or.kr/api/#/DevGuide/DevSpeciflist",
        license=(
            "[unverified] ECOS terms of use not retrievable as static text; credit the Bank "
            "of Korea and check https://ecos.bok.or.kr before redistributing"
        ),
        env=("BOK_ECOS_KEY",),
        vintages=False,
        verified=(
            "item search and monthly, quarterly and daily fetch with the public 'sample' key "
            "(10-row cap), 2026-11-27; a full key was not available"
        ),
        notes=(
            "Code format '<STAT_CODE>/<CYCLE>/<ITEM1>[/<ITEM2>...]', e.g. 722Y001/M/0101000.",
            "search lists tables by name (or items of a table when the query is a STAT_CODE such "
            "as 722Y001); it does not search item names across all tables.",
            "Values are stated in the unit and scale named by ECOS UNIT_NAME.",
        ),
    )

    #: frequency letter -> days after period end before a value is normally public.
    publication_lag = {
        # Observed 2026-11-27: 722Y001 daily series ended 2026-11-26 (StatisticItemList END_TIME).
        "D": 1,
        "M": 45,  # [unverified] conservative
        "Q": 100,  # [unverified] conservative
        "S": 150,  # [unverified] conservative
        "A": 210,  # [unverified] conservative
    }

    def __init__(self, *, limiter: RateLimiter | None = None, page_size: int = 10_000) -> None:
        if not 1 <= page_size <= 100_000:
            raise ValueError("page_size must be between 1 and 100000")
        self._limiter = limiter or RateLimiter(2.0)
        self._page_size = page_size
        self._tables: list[dict] | None = None

    def __repr__(self) -> str:
        return "Bok()"

    def _call(self, service: str, *segments: object) -> tuple[bytes, dict]:
        key = str(credential("BOK_ECOS_KEY"))
        url = "/".join([_BASE, service, key, "json", "en", *(str(s) for s in segments)])
        try:
            body = request("GET", url, limiter=self._limiter)
        except AdapterError as exc:
            raise AdapterError(str(exc).replace(key, "***")) from None
        data = common.decode_json(body, f"bok {service}")
        if not isinstance(data, dict):
            raise AdapterError(f"bok {service}: unexpected response")
        return body, data

    def _paged(
        self, service: str, tail: tuple[object, ...], *, max_rows: int = _MAX_ROWS
    ) -> tuple[list[bytes], list[dict]]:
        """All rows of a list service, page by page, at most ``max_rows`` of them."""
        bodies: list[bytes] = []
        rows: list[dict] = []
        first = 1
        while True:
            last = first + min(self._page_size, max_rows - len(rows)) - 1
            body, data = self._call(service, first, last, *tail)
            bodies.append(body)
            node = data.get(service)
            if node is None:
                result = data.get("RESULT") or {}
                if result.get("CODE") == "INFO-200":  # no data
                    return bodies, rows
                raise AdapterError(f"bok {service}: {result.get('CODE')} {result.get('MESSAGE')}")
            page = node.get("row") or []
            rows.extend(page)
            total = int(node.get("list_total_count") or 0)
            if len(rows) >= min(total, max_rows) or not page:
                if total > max_rows and max_rows == _MAX_ROWS:
                    raise AdapterError(
                        f"bok {service}: more than {_MAX_ROWS} rows; narrow the range"
                    )
                return bodies, rows[:max_rows]
            first = last + 1

    def _table_list(self) -> list[dict]:
        if self._tables is None:
            _, rows = self._paged("StatisticTableList", ())
            self._tables = rows
        return self._tables

    @staticmethod
    def _item_meta(row: dict, groups: int) -> SeriesMeta | None:
        cycle = row.get("CYCLE")
        if cycle not in _CYCLES:
            return None
        unit, scale = common.split_unit(str(row.get("UNIT_NAME") or ""))
        parent = row.get("P_ITEM_NAME")
        name = str(row.get("ITEM_NAME") or row.get("ITEM_CODE"))
        title = (
            f"{row.get('STAT_NAME')}: {parent} / {name}"
            if parent
            else f"{row.get('STAT_NAME')}: {name}"
        )
        notes = [f"data {row.get('START_TIME')} to {row.get('END_TIME')}"]
        if groups > 1:
            notes.append(f"table has {groups} item groups; add one item code per further group")
        return SeriesMeta(
            provider="bok",
            code=f"{row['STAT_CODE']}/{cycle}/{row['ITEM_CODE']}",
            title=title,
            frequency=cycle,
            unit=unit,
            area="KOR",
            scale=scale,
            source_url="https://ecos.bok.or.kr/",
            license="[unverified] credit the Bank of Korea",
            notes=tuple(notes),
        )

    def _items(self, stat: str, max_rows: int) -> list[SeriesMeta]:
        _, rows = self._paged("StatisticItemList", (stat,), max_rows=max_rows)
        groups = len({row.get("GRP_CODE") for row in rows})
        metas = [
            meta
            for row in rows
            if row.get("GRP_CODE") in (None, "Group1")
            if (meta := self._item_meta(row, groups)) is not None
        ]
        return metas

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        terms = common.query_words(query)
        if len(terms) == 1 and _STAT_LIKE.match(query.strip()):
            return self._items(query.strip(), limit)[:limit]
        found: list[SeriesMeta] = []
        expanded = 0
        for table in self._table_list():
            if table.get("SRCH_YN") != "Y":
                continue
            if not common.matches(f"{table.get('STAT_CODE')} {table.get('STAT_NAME')}", terms):
                continue
            found.extend(self._items(str(table["STAT_CODE"]), limit - len(found)))
            expanded += 1
            if len(found) >= limit or expanded >= _MAX_TABLE_EXPANSION:
                break
        return found[:limit]

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage("bok", vintage)
        common.check_range(start, end, ordered=False)
        stat, cycle, items = _split_code(code)
        low = _label(period_start(start), cycle) if start else _FIRST[cycle]
        high_day = period_end(end) if end else date(common.utcnow().year + 1, 12, 31)
        high = _label(high_day, cycle)
        tail = (stat, cycle, low, high, *items)
        bodies, rows = self._paged("StatisticSearch", tail)
        if not rows:
            raise AdapterError(f"bok: no data for {code!r} between {low} and {high}")
        combos = {tuple(row.get(f"ITEM_CODE{n}") for n in (1, 2, 3, 4)) for row in rows}
        if len(combos) > 1:
            raise AdapterError(
                f"bok: {code!r} matches {len(combos)} series; add the item codes of the other "
                "item groups (see search for the table's items)"
            )
        first = rows[0]
        names = [str(first[f"ITEM_NAME{n}"]) for n in (1, 2, 3, 4) if first.get(f"ITEM_NAME{n}")]
        unit, scale = common.split_unit(str(first.get("UNIT_NAME") or ""))
        meta = SeriesMeta(
            provider="bok",
            code=code,
            title=f"{first.get('STAT_NAME')}: {' / '.join(names)}",
            frequency=cycle,
            unit=unit,
            area="KOR",
            scale=scale,
            source_url="https://ecos.bok.or.kr/",
            license="[unverified] credit the Bank of Korea",
            notes=(f"ECOS table {stat}",),
        )
        points: list[MacroPoint] = []
        skipped = 0
        for row in rows:
            period = _canonical(cycle, str(row.get("TIME", "")))
            value: Decimal | None = common.to_decimal(row.get("DATA_VALUE"))
            if period is None:
                skipped += 1
                continue
            if value is None or not common.in_range(period, start, end):
                continue
            points.append(MacroPoint(period=period, value=value))
        points.sort(key=lambda point: point.period)
        warnings = (
            (f"{skipped} rows with a time label not in {cycle} format were dropped",)
            if skipped
            else ()
        )
        params = {"stat": stat, "cycle": cycle, "start": low, "end": high, "items": "/".join(items)}
        return FetchResult(
            meta=meta,
            points=tuple(points),
            citation=common.citation("bok", "/api/StatisticSearch", params, bodies),
            warnings=warnings,
        )


__all__ = ["Bok"]
