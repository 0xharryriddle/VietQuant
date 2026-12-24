"""Federal Reserve Board Data Download Program (DDP): H.15, H.10, G.17, H.8 and Z.1, keyless.

One series per request, as CSV::

    https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15&series=<md5>&lastobs=&from=&to=
        &filetype=csv&label=include&layout=seriescolumn

``series`` is the MD5 hex digest of the series' *unique identifier* ``<REL>/<DATASET>/<NAME>``
(the ``Unique Identifier`` row of every DDP file; a one-series file has exactly that string, a
package hashes its identifiers joined by newlines, which reproduced the package hash of the
"Treasury Constant Maturities" package on 2026-11-27).  The DDP "Build Your Package" page was
retired on 2026-07-16 (https://www.federalreserve.gov/releases/h15/ banner), the ``Output.aspx``
download links still answered on 2026-11-27, so this provider is fragile to the Board changing
that URL scheme.

Series code: ``<REL>/<NAME>`` or ``<REL>/<DATASET>/<NAME>`` (the unique identifier itself), for
example ``H15/RIFSPFF_N.D`` (federal funds effective rate, daily), ``H15/RIFLGFCY10_N.B``
(10-year Treasury constant maturity), ``H10/RXI_N.B.JA`` (yen per dollar),
``G17/CAPUTL/CAPUTL.B50001.S`` (capacity utilisation), ``H8/B1001NCBAM`` (bank credit),
``Z1/FL154090005.Q`` (households' financial assets).  Without a dataset the curated list is
searched and otherwise the dataset is the release code, which is right for H.15, H.10, H.8 and
Z.1; G.17 datasets (``IP_MARKET_GROUPS``, ``IP_MAJOR_INDUSTRY_GROUPS``, ``CAPUTL`` ...) must be
given.  ``search`` finds codes: it ranks a curated list and, when the query names a release
(``"G17 durable"``), reads the series list of that release's preformatted DDP packages.

Periods follow the file: ``2026-11-18`` (daily and weekly), ``2026-10`` (monthly), ``2026Q2``
(quarterly), ``2025`` (annual).  Units and scale come from the ``Unit``, ``Currency`` and
``Multiplier`` header rows.  ``ND``/``NA``/empty cells are dropped.  Only the latest data is
served: no vintages (the G.17 had an annual revision on 2026-11-24 that superseded earlier
values, https://www.federalreserve.gov/releases/g17/).

Terms: "Unless otherwise indicated, information on Board's website is in the public domain and
may be copied and distributed without permission. Please cite to the Board as the source of the
information." (https://www.federalreserve.gov/disclaimer.htm, read 2026-11-27).

Request shape and rate limit.  The DDP answers an empty 200 body when a request is unwelcome.
Probed on 2026-11-27: a single series needs ``lastobs=&from=&to=`` (all observations; a
``from``/``to`` pair that is not wholly inside the data, one-sided bounds and a
percent-encoded date all returned an empty body, as did ``type=package`` on a single series)
and requests spaced 4 s apart in a batch were refused while single requests minutes apart were
not, so the limiter allows one request per 8 seconds and an empty body raises an error.  The
window is applied after the download (H.15 daily series are about 400 KB).
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import re
import time
from collections.abc import Mapping
from datetime import date, datetime
from typing import ClassVar

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import FetchResult, MacroPoint, SeriesMeta
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = ["FedProvider"]

_NAME = "fed"
_URL = "https://www.federalreserve.gov/datadownload/Output.aspx"
_CHOOSE = "https://www.federalreserve.gov/datadownload/Choose.aspx"
_LIMITER = RateLimiter(1 / 8)
_MAX_BYTES = 20 * 1024 * 1024
_TERMS = "https://www.federalreserve.gov/disclaimer.htm"
_DOCS = "https://www.federalreserve.gov/data.htm"
_LICENSE = (
    "Public domain unless otherwise indicated; may be copied and distributed without permission; "
    "cite the Board of Governors of the Federal Reserve System as the source "
    "(federalreserve.gov/disclaimer.htm)"
)
_RELEASES = {
    "H15": ("H.15 Selected Interest Rates", "https://www.federalreserve.gov/releases/h15/"),
    "H10": ("H.10 Foreign Exchange Rates", "https://www.federalreserve.gov/releases/h10/"),
    "G17": (
        "G.17 Industrial Production and Capacity Utilization",
        "https://www.federalreserve.gov/releases/g17/",
    ),
    "H8": (
        "H.8 Assets and Liabilities of Commercial Banks in the United States",
        "https://www.federalreserve.gov/releases/h8/",
    ),
    "Z1": (
        "Z.1 Financial Accounts of the United States",
        "https://www.federalreserve.gov/releases/z1/",
    ),
}
_IDENT = re.compile(r"^[A-Za-z0-9_.$-]+$")
_PACKAGE = re.compile(
    r'series=(?P<hash>[0-9a-f]{32})[^"]*type=package"[^>]*>\s*(?P<name>[^<\[]+?)\s*\[csv'
)
_MAX_PACKAGES = 3
_MAX_SEARCH_ROWS = 400
_ATTEMPTS = 2
_RETRY_WAIT_S = 10.0

# Publication lags, days after period end, per frequency.  Sources (read 2026-11-27, D and W
# re-read 2026-12-23):
# * D: H.10 daily rates are released weekly at 4:15 p.m. for the previous business week
#   (https://www.federalreserve.gov/releases/h10/); H.15 is posted every weekday.  In the H.10
#   release list (releaseDates.json, 2007-2026) the longest wait from a covered Monday to its
#   release is 11 days (2010-02-01, released 2010-02-12); since 2011 it is 9 (2024-08-07 and
#   2026-08-12 for the Mondays before), so 11.
# * W: H.8 for the week ending a Wednesday comes 9 days later on Fridays, 8 on Thursdays and 12
#   on the five Monday releases since 2010 (2014-12-29, 2020-12-21, 2020-12-28, 2021-06-21,
#   2025-12-29; https://www.federalreserve.gov/releases/h8/releaseDates.json), so 12.
# * M: G.17 monthly releases on the 15th-18th of the next month at 9:15 a.m., e.g. 2026-11-17
#   for October (https://www.federalreserve.gov/releases/g17/); H.15/H.10 monthly averages follow
#   their daily releases.  H.8 monthly levels are [unverified] within the same month, so 20.
# * Q: Z.1 for 2026:Q2 was released 2026-09-11, 73 days after quarter end
#   (https://www.federalreserve.gov/releases/z1/); other quarters are [unverified] similar, 85.
# * A: [unverified] annual Z.1 series follow the fourth-quarter release in March, 100.
_PUBLICATION_LAG = {"D": 11, "W": 12, "M": 20, "Q": 85, "A": 100}


#: Series name -> dataset of the curated series (filled by ``_series``).
_DATASET: dict[str, str] = {}


def _series(
    rel: str,
    dataset: str,
    name: str,
    title: str,
    freq: str,
    unit: str,
    *,
    scale: int = 0,
    concept: str = "",
    seasonal: str = "",
    note: str = "",
) -> SeriesMeta:
    ident = f"{rel}/{dataset}/{name}"
    _DATASET[name] = dataset
    return SeriesMeta(
        provider=_NAME,
        code=f"{rel}/{name}" if dataset == rel else ident,
        title=title,
        frequency=freq,
        unit=unit,
        area="USA",
        concept=concept,
        seasonal=seasonal,
        scale=scale,
        source_url=_RELEASES[rel][1],
        license=_LICENSE,
        notes=(f"DDP unique identifier {ident}", *([note] if note else [])),
    )


_H10_NOTE = (
    "H.10 convention: RXI$US series are US dollars per unit of foreign currency, RXI series are "
    "foreign currency units per US dollar (https://www.federalreserve.gov/releases/h10/)."
)
_TREASURY = (
    ("RIFLGFCM01_N.B", "1-month"),
    ("RIFLGFCM03_N.B", "3-month"),
    ("RIFLGFCM06_N.B", "6-month"),
    ("RIFLGFCY01_N.B", "1-year"),
    ("RIFLGFCY02_N.B", "2-year"),
    ("RIFLGFCY03_N.B", "3-year"),
    ("RIFLGFCY05_N.B", "5-year"),
    ("RIFLGFCY07_N.B", "7-year"),
    ("RIFLGFCY10_N.B", "10-year"),
    ("RIFLGFCY20_N.B", "20-year"),
    ("RIFLGFCY30_N.B", "30-year"),
)
_H10_PER_USD = (
    ("JA", "Japanese yen"),
    ("CA", "Canadian dollar"),
    ("CH", "Chinese yuan"),
    ("IN", "Indian rupee"),
    ("KO", "South Korean won"),
    ("MX", "Mexican peso"),
    ("SZ", "Swiss franc"),
    ("SI", "Singapore dollar"),
    ("TH", "Thai baht"),
    ("BZ", "Brazilian real"),
    ("HK", "Hong Kong dollar"),
    ("TA", "Taiwan dollar"),
)
_H10_USD_PER = (("EU", "euro"), ("UK", "British pound"), ("AL", "Australian dollar"))
_H8 = (
    ("B1001NCBAM", "Bank credit"),
    ("B1002NCBAM", "Securities in bank credit"),
    ("B1020NCBAM", "Loans and leases in bank credit"),
    ("B1023NCBAM", "Commercial and industrial loans"),
    ("B1026NCBAM", "Real estate loans"),
    ("B1029NCBAM", "Consumer loans"),
    ("B1151NCBAM", "Total assets"),
    ("B1058NCBAM", "Deposits"),
    ("B1152NCBAM", "Total liabilities"),
)
_G17 = (
    ("IP_MARKET_GROUPS", "IP.B50001.S", "Industrial production, total index", "IP"),
    ("IP_MAJOR_INDUSTRY_GROUPS", "IP.B00004.S", "Industrial production, manufacturing", "IP"),
    ("IP_MAJOR_INDUSTRY_GROUPS", "IP.G21.S", "Industrial production, mining", "IP"),
    (
        "IP_MAJOR_INDUSTRY_GROUPS",
        "IP.G2211A2.S",
        "Industrial production, electric and gas utilities",
        "IP",
    ),
    ("CAPUTL", "CAPUTL.B50001.S", "Capacity utilization, total index", "CU"),
    ("CAPUTL", "CAPUTL.B00004.S", "Capacity utilization, manufacturing", "CU"),
)
_Z1 = (
    ("FL154090005.Q", "Households and nonprofit organizations; total financial assets"),
    ("FL152090005.Q", "Households and nonprofit organizations; net worth"),
    ("FL384090005.Q", "Domestic nonfinancial sectors; total financial assets"),
    ("FL313161105.Q", "Federal government; total marketable Treasury securities; liability"),
)

#: Curated; every identifier appeared in a DDP file fetched on 2026-11-27 (a package header, or
#: for the Z.1 rows a one-series request that returned the description shown).
_CURATED: tuple[SeriesMeta, ...] = (
    _series(
        "H15",
        "H15",
        "RIFSPFF_N.D",
        "Federal funds effective rate, daily",
        "D",
        "percent per year",
    ),
    _series(
        "H15",
        "H15",
        "RIFSPFF_N.WW",
        "Federal funds effective rate, weekly average",
        "W",
        "percent per year",
    ),
    _series(
        "H15",
        "H15",
        "RIFSPFF_N.M",
        "Federal funds effective rate, monthly average",
        "M",
        "percent per year",
    ),
    _series(
        "H15",
        "H15",
        "RIFSPBLP_N.WW",
        "Bank prime loan rate, weekly average",
        "W",
        "percent per year",
    ),
    *(
        _series(
            "H15",
            "H15",
            name,
            f"Treasury constant maturity yield, {label}, daily",
            "D",
            "percent per year",
            concept="gov_bond_10y" if label == "10-year" else "",
        )
        for name, label in _TREASURY
    ),
    *(
        _series(
            "H10",
            "H10",
            f"RXI_N.B.{suffix}",
            f"{label} per US dollar, daily",
            "D",
            f"{label} per USD",
            concept="fx_usd",
            note=_H10_NOTE,
        )
        for suffix, label in _H10_PER_USD
    ),
    *(
        _series(
            "H10",
            "H10",
            f"RXI$US_N.B.{suffix}",
            f"US dollars per {label}, daily",
            "D",
            f"USD per {label}",
            note=_H10_NOTE,
        )
        for suffix, label in _H10_USD_PER
    ),
    _series(
        "H10",
        "H10",
        "JRXWTFB_N.B",
        "Nominal broad US dollar index, daily",
        "D",
        "index, 1997 Jan = 100",
    ),
    _series(
        "H10",
        "H10",
        "JRXWTFN_N.B",
        "Nominal advanced foreign economies US dollar index, daily",
        "D",
        "index, 1997 Jan = 100",
    ),
    _series(
        "H10",
        "H10",
        "JRXWTFO_N.B",
        "Nominal emerging market economies US dollar index, daily",
        "D",
        "index, 1997 Jan = 100",
    ),
    *(
        _series(
            "G17",
            dataset,
            name,
            f"{title}, seasonally adjusted, monthly",
            "M",
            "index, 2022 = 100" if kind == "IP" else "percent",
            seasonal="SA",
            concept="",
        )
        for dataset, name, title, kind in _G17
    ),
    *(
        _series(
            "H8",
            "H8",
            name,
            f"{label}, all commercial banks, seasonally adjusted, monthly",
            "M",
            "USD",
            scale=6,
            seasonal="SA",
        )
        for name, label in _H8
    ),
    *(_series("Z1", "Z1", name, f"{title}, quarterly", "Q", "USD", scale=6) for name, title in _Z1),
)
_BY_CODE = {m.code: m for m in _CURATED}


def _identifier(code: str) -> tuple[str, str, str]:
    """``(release, dataset, name)`` of a series code."""
    parts = code.strip().split("/")
    if len(parts) not in (2, 3):
        raise AdapterError(
            f"{_NAME}: code {code!r} is not '<REL>/<NAME>' or '<REL>/<DATASET>/<NAME>'"
        )
    rel = parts[0].upper()
    if rel not in _RELEASES:
        raise AdapterError(f"{_NAME}: unknown release {parts[0]!r}; known: {', '.join(_RELEASES)}")
    name = parts[-1]
    dataset = parts[1] if len(parts) == 3 else _DATASET.get(name, rel)
    if any(not _IDENT.match(part) or ".." in part for part in (name, dataset)):
        raise AdapterError(f"{_NAME}: bad characters in series code {code!r}")
    return rel, dataset, name


def _digest(ident: str) -> str:
    return hashlib.md5(ident.encode(), usedforsecurity=False).hexdigest()


def _unit(unit: str, currency: str) -> str:
    text = unit.replace(":_", " ").replace("_", " ").strip()
    if text.lower().startswith("percent"):
        return "percent"
    if text == "Currency":
        return currency if currency not in ("", "NA") else ""
    match = re.match(r"^Index (\d{4}(?: [A-Za-z]{3})?) 100$", text)
    return f"index, {match.group(1)} = 100" if match else text


def _scale(multiplier: str) -> int:
    text = multiplier.strip()
    return len(text) - 1 if re.fullmatch(r"10*", text) else 0


def _period(label: str) -> str | None:
    text = label.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text) or re.fullmatch(r"\d{4}-\d{2}", text):
        return text
    quarter = re.fullmatch(r"(\d{4})Q([1-4])", text)
    if quarter:
        return f"{quarter.group(1)}-Q{quarter.group(2)}"
    return text if re.fullmatch(r"\d{4}", text) else None


def _clean(text: str) -> str:
    return " ".join(text.split())


def _parse_file(body: bytes, what: str) -> tuple[dict[str, list[str]], list[list[str]]]:
    """Header rows by lower-cased label and the observation rows of a ``seriescolumn`` file."""
    common.check_size(body, what, _MAX_BYTES)
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise AdapterError(f"{what}: response is not UTF-8 text") from None
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or rows[0][:1] != ["Series Description"]:
        raise AdapterError(f"{what}: response is not a DDP CSV file")
    header: dict[str, list[str]] = {}
    data: list[list[str]] | None = None
    for row in rows:
        if not row:
            continue
        if data is not None:
            data.append(row)
            continue
        label = row[0].strip().rstrip(":").strip().lower()
        header[label] = row[1:]
        if label == "time period":
            data = []
    if data is None:
        raise AdapterError(f"{what}: DDP file has no 'Time Period' row")
    return header, data


def _fetch_text(rel: str, digest: str, params: Mapping[str, str], *, package: bool) -> bytes:
    query = {"rel": rel, "series": digest, "filetype": "csv", "label": "include"}
    query |= {"layout": "seriescolumn", **params}
    if package:  # a preformatted package hash; a single-series hash must not carry it
        query["type"] = "package"
    for attempt in range(_ATTEMPTS):
        raw = request("GET", _URL, params=query, headers={"Accept": "text/csv"}, limiter=_LIMITER)
        if raw.strip():
            return raw
        if attempt + 1 < _ATTEMPTS:
            time.sleep(_RETRY_WAIT_S)
    raise AdapterError(
        f"{_NAME}: empty response from the Data Download Program after {_ATTEMPTS} tries (it "
        "refuses some requests without a message; retry later) or the series does not exist"
    )


class FedProvider:
    """Federal Reserve Board Data Download Program (H.15, H.10, G.17, H.8, Z.1); no key."""

    info = MacroProviderInfo(
        name=_NAME,
        title="Federal Reserve Board Data Download Program",
        coverage="H.15 rates, H.10 FX, G.17 production, H.8 bank balance sheets, Z.1 accounts",
        areas=("USA",),
        requires_key=False,
        free_tier="keyless; no published rate limit, bursts get an empty body; one request per 8 s",
        terms_url=_TERMS,
        docs_url=_DOCS,
        license=_LICENSE,
        env=(),
        vintages=False,
        verified=(
            "keyless fetch and search, 2026-11-27 (H15 RIFSPFF_N.D and RIFLGFCY10_N.B, H10 "
            "RXI_N.B.JA, G17 CAPUTL.B50001.S, H8 B1001NCBAM, Z1 FL154090005.Q; search "
            "'g17 durable' read the live G.17 packages; the DDP refuses some requests with an "
            "empty body, which the client retries once)"
        ),
        notes=(
            "Code: '<REL>/<NAME>' or '<REL>/<DATASET>/<NAME>' (the DDP unique identifier), "
            "REL in H15, H10, G17, H8, Z1.",
            "search('<REL> <words>') reads the series list of that release's preformatted "
            "packages (G17 and H8 need the dataset in the code).",
            "Latest values only; the Board's 'Build Your Package' page was retired on "
            "2026-07-16, the Output.aspx links used here still worked on 2026-11-27.",
        ),
    )

    publication_lag: ClassVar[Mapping[str, int]] = _PUBLICATION_LAG
    #: [unverified] polite: releases are daily at best (H.15 at 4:15 p.m. ET); the Board states
    #: no limit but the DDP throttles bursts.
    min_interval_s: ClassVar[float] = 300.0

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        hits = common.match_curated(query, _CURATED, limit)
        words = common.query_words(query)
        releases = [r for r in _RELEASES if r.lower() in words]
        if len(hits) >= limit or not releases:
            return hits
        rest = [w for w in words if w not in {r.lower() for r in releases}]
        seen = {m.code for m in hits}
        for rel in releases[:1]:
            for meta in self._catalog(rel, rest):
                if meta.code not in seen and len(hits) < limit:
                    hits.append(meta)
                    seen.add(meta.code)
        return hits

    def _catalog(self, rel: str, words: list[str]) -> list[SeriesMeta]:
        """Series of the packages of ``rel`` whose name matches every word, read live."""
        page = request(
            "GET",
            _CHOOSE,
            params={"rel": rel},
            headers={"Accept": "text/html"},
            limiter=_LIMITER,
        )
        text = html.unescape(page[:_MAX_BYTES].decode("utf-8", "replace"))
        packages = [(m.group("hash"), _clean(m.group("name"))) for m in _PACKAGE.finditer(text)]
        matching = [p for p in packages if common.matches(p[1], words)]
        picked = matching + [p for p in packages if p not in matching]
        out: list[SeriesMeta] = []
        for digest, _label in picked[:_MAX_PACKAGES]:
            body = _fetch_text(rel, digest, {"lastobs": "1"}, package=True)
            header, data = _parse_file(body, f"{_NAME}: {rel} package")
            period = _period(data[0][0]) if data and data[0] else None
            freq = "A" if period and len(period) == 4 else "D"
            if period and "Q" in period:
                freq = "Q"
            elif period and len(period) == 7:
                freq = "M"
            idents = header.get("unique identifier", [])
            for i, ident in enumerate(idents[:_MAX_SEARCH_ROWS]):
                parts = ident.split("/")
                if len(parts) != 3 or parts[0] != rel:
                    continue
                descriptions = header.get("series description", [])
                title = _clean(descriptions[i]) if i < len(descriptions) else ""
                if words and not common.matches(f"{title} {ident}", words):
                    continue
                code = f"{rel}/{parts[2]}" if parts[1] == rel else ident
                out.append(self._meta(code, rel, parts[1], parts[2], header, i, title, freq))
            if out:
                break
        return out

    @staticmethod
    def _meta(
        code: str,
        rel: str,
        dataset: str,
        name: str,
        header: Mapping[str, list[str]],
        index: int,
        title: str,
        freq: str = "D",
    ) -> SeriesMeta:
        def cell(key: str) -> str:
            row = header.get(key, [])
            return row[index] if index < len(row) else ""

        lowered = title.lower()
        seasonal = (
            "NSA"
            if "n.s.a." in lowered or "not seasonally adjusted" in lowered
            else "SA"
            if "s.a." in lowered or "seasonally adjusted" in lowered
            else ""
        )
        return SeriesMeta(
            provider=_NAME,
            code=code,
            title=title or name,
            frequency=freq,
            unit=_unit(cell("unit"), cell("currency")),
            area="USA",
            seasonal=seasonal,
            scale=_scale(cell("multiplier")),
            source_url=_RELEASES[rel][1],
            license=_LICENSE,
            notes=(f"DDP unique identifier {rel}/{dataset}/{name}",),
        )

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        common.check_vintage(_NAME, vintage)
        rel, dataset, name = _identifier(code)
        lo, hi = common.bounds(start, end)
        ident = f"{rel}/{dataset}/{name}"
        digest = _digest(ident)
        # The DDP answers an empty body when ``from``/``to`` are not both inside the data or when
        # ``type=package`` is sent for a single series (probed 2026-11-27), so the whole series is
        # requested and the window is applied here.
        params = {"lastobs": "", "from": "", "to": ""}
        raw = _fetch_text(rel, digest, params, package=False)
        header, rows = _parse_file(raw, f"{_NAME}: {ident}")
        returned = header.get("unique identifier", [""])[0]
        if returned and returned != ident:
            raise AdapterError(f"{_NAME}: asked for {ident}, the file holds {returned!r}")
        points: list[MacroPoint] = []
        for row in rows:
            if len(row) < 2:
                continue
            period = _period(row[0])
            value = common.finite_decimal(row[1])
            if period is None or value is None:
                continue
            points.append(MacroPoint(period, value))
        warnings: list[str] = []
        canonical = f"{rel}/{name}" if dataset == rel else ident
        freq = _frequency(points)
        if freq is None:
            freq = _BY_CODE[canonical].frequency if canonical in _BY_CODE else "D"
            warnings.append("frequency assumed: fewer than two daily observations")
        points = list(common.points_in_bounds(points, lo, hi))
        title = (
            _clean(header["series description"][0]) if header.get("series description") else name
        )
        meta = _BY_CODE.get(canonical) or self._meta(
            canonical,
            rel,
            dataset,
            name,
            header,
            0,
            title,
            freq,
        )
        if not points:
            warnings.append("no observations in the requested window")
        return FetchResult(
            meta,
            tuple(points),
            common.citation(
                _NAME,
                "/datadownload/Output.aspx",
                {"rel": rel, "series": digest, "unique_identifier": ident, **params},
                [raw],
            ),
            tuple(warnings),
        )


def _frequency(points: list[MacroPoint]) -> str | None:
    if not points:
        return None
    first = points[0].period
    if len(first) == 4:
        return "A"
    if "Q" in first:
        return "Q"
    if len(first) == 7:
        return "M"
    days = [date.fromisoformat(p.period) for p in points]
    return common.infer_frequency(days) if len(days) > 1 else None
