"""Swiss National Bank data portal (``data.snb.ch``), CSV cubes, keyless.

Endpoint ``https://data.snb.ch/api/cube/<cube>/data/csv/en[?dimSel=...]``.  A cube is a table
with one or more dimensions (``D0``, ``D1``); the CSV is semicolon separated and starts with a
header block (``"CubeId";"snboffzisa"``, ``"PublishingDate";"2026-11-23 09:00"``), a blank line,
then ``"Date";"D0";...;"Value"`` and one row per observation.  Empty ``Value`` cells are
missing data and are dropped.  ``PublishingDate`` is the last update of the whole cube, not of
a single observation, so it is reported in the citation notes and never used as an
availability time.  Dimension names are listed at ``/api/cube/<cube>/dimensions/en``.

Series code: ``<cube>/<selection>`` where selection is ``D0(item)[,D1(item)...]`` with one item
per dimension, for example ``snboffzisa/D0(LZ)`` (SNB policy rate) or
``devkum/D0(M0),D1(EUR1)`` (monthly average CHF per euro).  A selection that leaves more than
one series raises an error that lists the combinations.

Terms: the SNB data portal states its terms under the copyright notice of
https://www.snb.ch/en/services-and-data/statistics/data-portal; cite the SNB as the source.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from typing import ClassVar

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers._common import (
    bounds,
    check_size,
    check_vintage,
    citation,
    match_curated,
    parse_decimal,
    points_in_bounds,
)

__all__ = ["SnbProvider"]

_BASE = "https://data.snb.ch/api/cube"
_LIMITER = RateLimiter(1.0)
_TERMS = "https://www.snb.ch/en/services-and-data/statistics/data-portal"
_LICENSE = "Swiss National Bank copyright; cite the SNB as source (data portal terms)"
_CUBE = re.compile(r"^[A-Za-z0-9_]{3,40}$")
_ITEM = r"[A-Za-z0-9_]+\([A-Za-z0-9_.\-]+\)"
_SELECTION = re.compile(rf"^{_ITEM}(?:,{_ITEM})*$")
_DATE = re.compile(r"^(\d{4})(?:-(\d\d)(?:-(\d\d))?|-Q([1-4])|-[HS]([12]))?$")

_PAGE = "https://data.snb.ch/en/topics/snb/cube/"


def _meta(
    code: str, title: str, freq: str, unit: str, area: str, concept: str, scale: int = 0
) -> SeriesMeta:
    cube = code.partition("/")[0]
    return SeriesMeta(
        provider="snb",
        code=code,
        title=title,
        frequency=freq,
        unit=unit,
        area=area,
        concept=concept,
        scale=scale,
        source_url=f"{_PAGE}{cube}",
        license=_LICENSE,
    )


#: Curated; item names come from ``/api/cube/<cube>/dimensions/en`` (2026-11-27) and each cube
#: is described at ``https://data.snb.ch/en/topics/snb/cube/<cube>``.
_CURATED: tuple[SeriesMeta, ...] = (
    _meta("snboffzisa/D0(LZ)", "SNB policy rate", "M", "percent", "CHE", "policy_rate"),
    _meta(
        "snboffzisa/D0(H)",
        "ECB main refinancing rate (as listed by the SNB)",
        "M",
        "percent",
        "EA20",
        "policy_rate",
    ),
    _meta(
        "snboffzisa/D0(L0)",
        "Bank of England Bank rate (as listed by the SNB)",
        "M",
        "percent",
        "GBR",
        "policy_rate",
    ),
    _meta(
        "rendoblim/D0(10J)",
        "Swiss Confederation bond yield, 10 years, monthly",
        "M",
        "percent",
        "CHE",
        "gov_bond_10y",
    ),
    _meta("zimoma/D0(SARON)", "SARON, 1 day, monthly", "M", "percent", "CHE", "overnight_rate"),
    _meta(
        "devkum/D0(M0),D1(EUR1)",
        "CHF per 1 EUR, monthly average",
        "M",
        "CHF per EUR",
        "CHE",
        "",
    ),
    _meta(
        "devkum/D0(M0),D1(USD1)",
        "CHF per 1 USD, monthly average",
        "M",
        "CHF per USD",
        "CHE",
        "fx_usd",
    ),
    _meta(
        "devkum/D0(M0),D1(JPY100)",
        "CHF per 100 JPY, monthly average",
        "M",
        "CHF per 100 JPY",
        "CHE",
        "",
    ),
    _meta(
        "devkum/D0(M0),D1(CNY100)",
        "CHF per 100 CNY, monthly average",
        "M",
        "CHF per 100 CNY",
        "CHE",
        "",
    ),
)


def _period(text: str) -> tuple[str, str] | None:
    """``(canonical period, frequency)`` of an SNB ``Date`` cell."""
    match = _DATE.match(text)
    if match is None:
        return None
    year, month, day, quarter, half = match.groups()
    if day:
        return text, "D"
    if month:
        return f"{year}-{month}", "M"
    if quarter:
        return f"{year}-Q{quarter}", "Q"
    if half:
        return f"{year}-S{half}", "S"
    return year, "A"


def _parse(text: str) -> tuple[dict[str, str], list[str], list[list[str]]]:
    """``(header block, dimension names, rows)``; each row is ``[date, *dims, value]``."""
    rows = list(csv.reader(io.StringIO(text.lstrip("\ufeff")), delimiter=";"))
    block: dict[str, str] = {}
    i = 0
    while i < len(rows) and any(c.strip() for c in rows[i]):
        if len(rows[i]) >= 2:
            block[rows[i][0]] = rows[i][1]
        i += 1
    while i < len(rows) and not any(c.strip() for c in rows[i]):
        i += 1
    if i >= len(rows) or rows[i][:1] != ["Date"] or rows[i][-1:] != ["Value"]:
        raise AdapterError("snb: unexpected CSV layout (no 'Date;...;Value' header)")
    header = rows[i]
    return block, header[1:-1], [r for r in rows[i + 1 :] if len(r) == len(header)]


class SnbProvider:
    """SNB data portal cubes; no key."""

    info = MacroProviderInfo(
        name="snb",
        title="Swiss National Bank data portal",
        coverage="Swiss policy rate, money market and bond yields, exchange rates (CHF crosses)",
        areas=("CHE", "EA20", "GBR"),
        requires_key=False,
        free_tier="keyless; this client sends at most 1 request per second",
        terms_url=_TERMS,
        docs_url="https://data.snb.ch/en",
        license=_LICENSE,
        env=(),
        vintages=False,
        verified="keyless search and fetch, 2026-11-27",
        notes=(
            "Code: '<cube>/<D0(item)[,D1(item)]>', e.g. 'snboffzisa/D0(LZ)'.",
            "The CSV 'PublishingDate' is per cube, so it is recorded in the citation, not used "
            "as an availability time.",
        ),
    )

    #: [unverified] conservative.  The SNB updates monthly cubes in the first days of the
    #: following month and publishes policy-rate decisions on the day
    #: (https://www.snb.ch/en/services-and-data/statistics/data-portal).
    publication_lag: ClassVar[Mapping[str, int]] = {"D": 2, "M": 45, "Q": 90, "S": 120, "A": 180}

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        return match_curated(query, _CURATED, limit)

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        check_vintage("snb", vintage)
        cube, _, selection = code.partition("/")
        if not _CUBE.match(cube) or (selection and not _SELECTION.match(selection)):
            raise AdapterError(f"snb: code {code!r} is not '<cube>[/D0(item)[,D1(item)]]'")
        lo, hi = bounds(start, end)
        params = {"dimSel": selection} if selection else None
        raw = request(
            "GET",
            f"{_BASE}/{cube}/data/csv/en",
            params=params,
            headers={"Accept": "text/csv"},
            limiter=_LIMITER,
        )
        check_size(raw, "snb")
        block, dims, rows = _parse(raw.decode("utf-8-sig", "replace"))
        combos = {tuple(r[1:-1]) for r in rows}
        if len(combos) > 1:
            sample = ", ".join(
                "/".join(f"{d}={v}" for d, v in zip(dims, c, strict=True))
                for c in sorted(combos)[:5]
            )
            raise AdapterError(
                f"snb: {code!r} selects {len(combos)} series ({sample}, ...); "
                "choose one item per dimension"
            )
        observed: dict[str, Decimal] = {}
        kinds: set[str] = set()
        for row in rows:
            stamp = _period(row[0].strip())
            value = parse_decimal(row[-1])
            if stamp is None or value is None:
                continue
            observed[stamp[0]] = value
            kinds.add(stamp[1])
        if len(kinds) > 1:
            raise AdapterError(f"snb: mixed date frequencies {sorted(kinds)} in {code!r}")
        curated = next((m for m in _CURATED if m.code == code), None)
        freq = next(iter(kinds), curated.frequency if curated else "M")
        meta = (
            replace(curated, frequency=freq)
            if curated
            else SeriesMeta(
                provider="snb",
                code=code,
                title=f"SNB cube {cube} {selection}".strip(),
                frequency=freq,
                area="CHE",
                source_url=f"{_PAGE}{cube}",
                license=_LICENSE,
            )
        )
        points = points_in_bounds((MacroPoint(p, v) for p, v in observed.items()), lo, hi)
        notes = tuple(f"{k}: {v}" for k, v in block.items() if k == "PublishingDate")
        warnings = () if points else ("no observations in the requested range",)
        series_citation = citation(
            "snb", f"/api/cube/{cube}/data/csv/en", dict(params or {}), [raw], notes=notes
        )
        return FetchResult(meta, points, series_citation, warnings)
