"""A small stdlib SDMX REST client and the provider base class built on it.

Supported wire formats
----------------------
* SDMX 2.1 data URLs ``{base}/data/{flowRef}/{key}`` and SDMX 3.0 data URLs
  ``{base}/data/dataflow/{agency}/{id}/{version}/{key}``, with time filters as ``startPeriod`` /
  ``endPeriod`` (2.1) or ``c[TIME_PERIOD]=ge:..+le:..`` (3.0); see :class:`SdmxService`.
* SDMX-CSV 1.0 and 2.0 (header variants are handled by reading the columns that come before
  ``TIME_PERIOD`` as the series key), plus the SDMX-ML 2.1 *structure specific* data message for
  services that only offer XML (INSEE).
* Structure messages (dataflow lists, data structures, codelists) as SDMX-JSON 1.0 / 2.0 or
  SDMX-ML 2.1.

Series codes
------------
``"<agency>,<flow>,<version>/<key>"``.  ``agency`` and ``version`` may be dropped
(``"EXR/D.USD.EUR.SP00.A"``, ``"BIS,WS_CBPOL/D.US"``) when the provider has defaults; each
provider validates its own form (see its docstring).  A key must resolve to exactly one series.
Search without a full key returns dataflow templates whose key is the wildcard (``all`` for 2.1,
``*`` for 3.0); use :meth:`SdmxProvider.dimensions` and :meth:`SdmxProvider.codes` to build a key.

Parsing rules: values are exact ``Decimal``; empty, ``NaN`` and ``NA`` observations are dropped;
``TIME_PERIOD`` is normalised by :func:`normalise_period`; ``UNIT_MULT``/``SCALE`` become the
``scale`` of the metadata.  Bodies over ``SdmxService.max_bytes`` are refused after download
(the shared HTTP helper has no streaming), asking for a narrower key or period.
"""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError
from vietquant.macro.model import (
    FREQUENCIES,
    FetchResult,
    MacroError,
    MacroPoint,
    SeriesMeta,
    period_end,
    period_frequency,
    period_start,
)
from vietquant.macro.provider import MacroProviderInfo
from vietquant.macro.providers import _common as common

__all__ = [
    "Dimension",
    "Flow",
    "SdmxProvider",
    "SdmxService",
    "normalise_period",
    "parse_code",
    "parse_data",
    "parse_flows",
    "parse_structure",
]

MB = 1024 * 1024
_MISSING = {"", ".", "NAN", "NA", "N/A", "NULL", "NONE"}
_NOT_IDENTITY = {"DATAFLOW", "KEY", "ACTION", "LAST UPDATE", "LAST_UPDATE"}
_FREQ_COLUMNS = ("FREQ", "FREQUENCY", "BBK_STD_FREQ")
_AREA_COLUMNS = ("REF_AREA", "COUNTRY", "GEO", "JURISDICTION")
_SA = {"SA", "SCA", "S", "Y", "SWDA"}
_NSA = {"NSA", "N"}
_SEASONAL_COLUMNS = ("ADJUSTMENT", "S_ADJUSTMENT", "S_ADJ", "ADJUST_IND")
_FLOW_ID = re.compile(r"^[A-Za-z0-9_@.$\-]+$")
_AGENCY = re.compile(r"^[A-Za-z0-9_.\-]+$")
_VERSION = re.compile(r"^(?:latest|[+~]|\d+(?:\.\d+){0,2}(?:-[A-Za-z0-9.]+)?)$")
_KEY = re.compile(r"^[A-Za-z0-9_@+*.\-]+$")

_RE_YEAR = re.compile(r"^(\d{4})(?:-A1)?$")
_RE_HALF = re.compile(r"^(\d{4})-S([12])$")
_RE_QUARTER = re.compile(r"^(\d{4})-Q([1-4])$")
_RE_MONTH = re.compile(r"^(\d{4})-M?(\d{2})$")
_RE_WEEK = re.compile(r"^(\d{4})-W(\d{2})$")
_RE_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# --------------------------------------------------------------------------------------------
# periods


def normalise_period(raw: str) -> str:
    """Canonical period for an SDMX ``TIME_PERIOD`` (``2025``, ``2025-A1``, ``2025-S1``,
    ``2025-Q1``, ``2025-03``, ``2025-M03``, ``2025-W07`` -> last day of the ISO week,
    ``2025-03-14``).  Anything else (business-day or reporting forms) raises ``MacroError``."""
    text = raw.strip() if isinstance(raw, str) else ""
    if _RE_YEAR.match(text):
        return text[:4]
    if _RE_HALF.match(text) or _RE_QUARTER.match(text):
        return text
    if match := _RE_MONTH.match(text):
        if not 1 <= int(match.group(2)) <= 12:
            raise MacroError(f"unsupported TIME_PERIOD {raw!r}: month out of range")
        return f"{match.group(1)}-{match.group(2)}"
    if match := _RE_WEEK.match(text):
        try:
            return date.fromisocalendar(int(match.group(1)), int(match.group(2)), 7).isoformat()
        except ValueError:
            raise MacroError(f"unsupported TIME_PERIOD {raw!r}: invalid ISO week") from None
    if _RE_DAY.match(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            raise MacroError(f"unsupported TIME_PERIOD {raw!r}: invalid date") from None
        return text
    raise MacroError(f"unsupported TIME_PERIOD {raw!r}")


def _check_bound(value: str | None) -> str | None:
    if value is None:
        return None
    period_frequency(value)  # raises MacroError unless canonical
    return value


# --------------------------------------------------------------------------------------------
# service description and codes


@dataclass(frozen=True, slots=True)
class SdmxService:
    """Wire facts of one SDMX web service.

    ``path`` selects the data URL shape (``"2.1"`` flowRef or ``"3.0"`` ``data/dataflow/...``),
    ``time`` the time filter (``"2.1"`` ``startPeriod``/``endPeriod``, ``"3.0"``
    ``c[TIME_PERIOD]=ge:..+le:..`` with the caller's periods, or ``"3.0-date"`` the same with
    full dates, which the IMF needs).  ``data_accept`` is the ``Accept`` header and
    ``data_params`` fixed query parameters (for example ECB ``format=csvdata``).
    ``flows_path`` is relative to ``base``.  ``default_agency`` of ``""`` means the code must
    name the agency.
    """

    base: str
    path: str = "2.1"
    time: str = "2.1"
    data_format: str = "csv"
    data_accept: str = "application/vnd.sdmx.data+csv"
    data_params: Mapping[str, str] = field(default_factory=dict)
    structure_format: str = "json"
    structure_accept: str = "application/vnd.sdmx.structure+json"
    structure_prefix: str = ""
    flows_path: str = "dataflow/all"
    flows_params: Mapping[str, str] = field(default_factory=dict)
    default_agency: str = ""
    #: ``False`` for services (Bundesbank) whose data URL takes the bare flow id and whose
    #: structure URL has no version segment; the agency and version of a code are then ignored.
    versioned: bool = True
    default_version: str = "latest"
    wildcard: str = "all"
    per_second: float = 1.0
    max_bytes: int = 30 * MB
    structure_max_bytes: int = 64 * MB


def parse_code(code: str, service: SdmxService) -> tuple[str, str, str, str]:
    """``(agency, flow, version, key)`` from ``"[agency,]flow[,version]/key"``, validated."""
    flow_ref, sep, key = code.partition("/")
    if not sep or not key or "/" in key:
        raise MacroError(f"series code {code!r} is not '<flowRef>/<key>'")
    parts = flow_ref.split(",")
    if len(parts) == 1:
        agency, flow, version = service.default_agency, parts[0], ""
    elif len(parts) == 2:
        agency, flow, version = parts[0], parts[1], ""
    elif len(parts) == 3:
        agency, flow, version = parts
    else:
        raise MacroError(f"flow reference {flow_ref!r} has more than three parts")
    version = version or service.default_version
    if not agency:
        raise MacroError(f"series code {code!r} must name the agency: '<agency>,<flow>/<key>'")
    if not _AGENCY.match(agency):
        raise MacroError(f"invalid agency {agency!r} in {code!r}")
    if not _FLOW_ID.match(flow):
        raise MacroError(f"invalid dataflow id {flow!r} in {code!r}")
    if not _VERSION.match(version):
        raise MacroError(f"invalid dataflow version {version!r} in {code!r}")
    if not _KEY.match(key):
        raise MacroError(f"invalid SDMX key {key!r} in {code!r}")
    return agency, flow, version, key


def _quote(part: str) -> str:
    return urllib.parse.quote(part, safe="@.+*-_,")


def _version_for(service: SdmxService, version: str) -> str:
    """The version token the service understands for ``latest`` / ``+``."""
    if version in ("latest", "+"):
        return "+" if service.path == "3.0" else "latest"
    return version


# --------------------------------------------------------------------------------------------
# data parsing


@dataclass(slots=True)
class _Series:
    ident: tuple[str, ...]
    attrs: dict[str, str]
    obs: list[tuple[str, str, dict[str, str]]] = field(default_factory=list)


def _decode(raw: bytes) -> str:
    return raw.decode("utf-8-sig", "replace")


def _parse_csv(raw: bytes) -> list[_Series]:
    text = _decode(raw)
    first_line = text.split("\n", 1)[0]
    delimiter = ";" if first_line.count(";") > first_line.count(",") else ","
    rows = csv.reader(io.StringIO(text), delimiter=delimiter)
    try:
        header = [h.strip().upper() for h in next(rows)]
    except StopIteration:
        raise AdapterError("SDMX response is empty") from None
    if "TIME_PERIOD" not in header or "OBS_VALUE" not in header:
        raise AdapterError("response is not SDMX-CSV (no TIME_PERIOD and OBS_VALUE columns)")
    t_idx, v_idx = header.index("TIME_PERIOD"), header.index("OBS_VALUE")
    id_cols = [
        i
        for i in range(t_idx)
        if header[i] not in _NOT_IDENTITY and not header[i].startswith("STRUCTURE")
    ]
    series: dict[tuple[str, ...], _Series] = {}
    for row in rows:
        if len(row) <= max(t_idx, v_idx) or not row[t_idx].strip():
            continue
        ident = tuple(row[i] for i in id_cols)
        entry = series.get(ident)
        if entry is None:
            entry = series[ident] = _Series(ident, dict(zip(header, row, strict=False)))
        entry.obs.append((row[t_idx], row[v_idx], dict(zip(header, row, strict=False))))
    return list(series.values())


def _local(tag: str) -> str:
    return tag.rpartition("}")[2]


def _safe_xml(raw: bytes) -> ET.Element:
    head = raw[:4096].upper()
    if b"<!DOCTYPE" in head or b"<!ENTITY" in raw[:65536].upper():
        raise AdapterError("refusing XML with a DOCTYPE or entity declaration")
    try:
        return ET.fromstring(raw)
    except ET.ParseError as exc:
        raise AdapterError(f"invalid SDMX-ML response: {exc}") from None


def _parse_xml(raw: bytes) -> list[_Series]:
    root = _safe_xml(raw)
    out: list[_Series] = []
    for element in root.iter():
        if _local(element.tag) != "Series":
            continue
        attrs = {k.upper(): v for k, v in element.attrib.items()}
        ident = tuple(v for k, v in attrs.items() if k.startswith(("IDBANK", "REF_AREA")))
        entry = _Series(ident or (next(iter(attrs.values()), ""),), attrs)
        for child in element:
            if _local(child.tag) == "Obs":
                obs = {k.upper(): v for k, v in child.attrib.items()}
                if obs.get("TIME_PERIOD"):
                    entry.obs.append((obs["TIME_PERIOD"], obs.get("OBS_VALUE", ""), obs))
        if entry.obs:
            out.append(entry)
    return out


def _decimal(text: str) -> Decimal | None:
    cleaned = text.strip()
    if cleaned.upper() in _MISSING:
        return None
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        raise AdapterError(f"non-numeric OBS_VALUE {text[:40]!r}") from None
    if not value.is_finite():
        raise AdapterError(f"non-finite OBS_VALUE {text[:40]!r}")
    return value


def parse_data(raw: bytes, data_format: str) -> list[_Series]:
    """Series found in an SDMX-CSV (``"csv"``) or SDMX-ML structure specific (``"xml"``) body."""
    return _parse_csv(raw) if data_format == "csv" else _parse_xml(raw)


def _first(attrs: Mapping[str, str], names: tuple[str, ...]) -> str:
    for name in names:
        value = attrs.get(name, "").strip()
        if value:
            return value
    return ""


def _build_result(
    provider: str,
    series_list: list[_Series],
    code: str,
    flow_label: str,
    info: MacroProviderInfo,
    source_url: str,
    start: str | None,
    end: str | None,
) -> tuple[SeriesMeta, list[MacroPoint], list[str]]:
    if not series_list:
        raise AdapterError(f"{provider}: no observations for {code!r}")
    if len(series_list) > 1:
        shown = ", ".join(".".join(s.ident) or "?" for s in series_list[:5])
        more = "" if len(series_list) <= 5 else ", ..."
        raise AdapterError(
            f"{provider}: key of {code!r} matched {len(series_list)} series ({shown}{more}); "
            "give a full key with one code per dimension (see dimensions() and codes())"
        )
    series = series_list[0]
    warnings: list[str] = []
    values: dict[str, Decimal] = {}
    dropped = 0
    first_row: dict[str, str] = {}
    for period_raw, value_raw, row in series.obs:
        value = _decimal(value_raw)
        if value is None:
            dropped += 1
            continue
        period = normalise_period(period_raw)
        if period in values and values[period] != value:
            raise AdapterError(f"{provider}: conflicting values for {period} in {code!r}")
        values[period] = value
        first_row = first_row or row
    if dropped:
        warnings.append(f"dropped {dropped} missing observations")
    lo = period_start(start) if start else None
    hi = period_end(end) if end else None
    points: list[MacroPoint] = []
    for period in sorted(values, key=lambda p: (period_end(p), p)):
        if lo is not None and period_end(period) < lo:
            continue
        if hi is not None and period_start(period) > hi:
            continue
        points.append(MacroPoint(period, values[period]))
    if not points:
        raise AdapterError(f"{provider}: no observations for {code!r} in the requested window")
    attrs = {**series.attrs, **first_row}
    declared = _first(attrs, _FREQ_COLUMNS).upper()
    derived = period_frequency(points[0].period)
    frequency = "W" if declared == "W" and derived == "D" else derived
    if declared in FREQUENCIES and declared == derived:
        frequency = declared
    scale_text = _first(attrs, ("UNIT_MULT", "SCALE", "BBK_UNIT_MULT"))
    scale = 0
    if scale_text:
        if re.fullmatch(r"-?\d{1,2}", scale_text):
            scale = int(scale_text)
        else:
            warnings.append(f"scale {scale_text!r} is not a power of ten; left at 0")
    area = _first(attrs, _AREA_COLUMNS)
    seasonal_code = _first(attrs, _SEASONAL_COLUMNS).upper()
    seasonal = "SA" if seasonal_code in _SA else "NSA" if seasonal_code in _NSA else ""
    title = (
        _first(attrs, ("TITLE_EN", "TITLE", "TITLE_COMPL", "TITLE_FR", "BBK_TITLE")) or flow_label
    )
    meta = SeriesMeta(
        provider=provider,
        code=code,
        title=title,
        frequency=frequency,
        unit=_first(attrs, ("UNIT_MEASURE", "UNIT", "BBK_UNIT")),
        area=area if re.fullmatch(r"[A-Z]{3}", area) else "",
        seasonal=seasonal,
        scale=scale,
        source_url=source_url,
        license=info.license,
    )
    return meta, points, warnings


# --------------------------------------------------------------------------------------------
# structure parsing


@dataclass(frozen=True, slots=True)
class Flow:
    """One dataflow: ``agency,id,version``, its English name and (IMF) vintage annotations."""

    agency: str
    id: str
    version: str
    name: str
    origin: str = ""
    ref_period: str = ""
    alt: str = ""

    @property
    def ref(self) -> str:
        return f"{self.agency},{self.id},{self.version}"


@dataclass(frozen=True, slots=True)
class Dimension:
    """A dimension of a dataflow, in key order; ``codelist`` is ``"agency:id(version)"``."""

    id: str
    position: int
    codelist: str = ""


def _json(raw: bytes) -> Any:
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise AdapterError(f"invalid SDMX-JSON response: {exc}") from None


def _name(obj: Mapping[str, Any]) -> str:
    names = obj.get("names")
    if isinstance(names, Mapping) and names:
        return str(names.get("en") or next(iter(names.values())))
    return str(obj.get("name") or "")


def _xml_name(element: ET.Element) -> str:
    english = ""
    first = ""
    for child in element:
        if _local(child.tag) != "Name":
            continue
        lang = child.get("{http://www.w3.org/XML/1998/namespace}lang", "")
        text = (child.text or "").strip()
        first = first or text
        if lang == "en":
            english = english or text
    return english or first


def parse_flows(raw: bytes, structure_format: str) -> list[Flow]:
    """Dataflows of an SDMX structure message (JSON 1.0/2.0 or ML 2.1)."""
    flows: list[Flow] = []
    if structure_format == "json":
        payload = _json(raw)
        for item in (payload.get("data") or {}).get("dataflows", []):
            notes = {
                a.get("id"): str(a.get("title") or a.get("text") or "")
                for a in item.get("annotations", [])
                if isinstance(a, Mapping)
            }
            flows.append(
                Flow(
                    str(item["agencyID"]),
                    str(item["id"]),
                    str(item.get("version", "")),
                    _name(item),
                    notes.get("ORIGIN", ""),
                    notes.get("REF_PERIOD", ""),
                    " ".join(str(v) for v in (item.get("names") or {}).values()),
                )
            )
        return flows
    for element in _safe_xml(raw).iter():
        if _local(element.tag) == "Dataflow" and element.get("id"):
            flows.append(
                Flow(
                    element.get("agencyID", ""),
                    element.get("id", ""),
                    element.get("version", ""),
                    _xml_name(element),
                    alt=" ".join(
                        (c.text or "").strip() for c in element if _local(c.tag) == "Name"
                    ),
                )
            )
    return flows


_URN_REF = re.compile(r"=([^:()]+):([^()]+)\(([^)]*)\)")
_CONCEPT_REF = re.compile(r"Concept=([^:()]+):([^()]+)\(([^)]*)\)\.(.+)$")


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(p) if p.isdigit() else 0 for p in re.split(r"[.+]", version) if p)


def _resolve_codelist(
    ref: str, codelists: Mapping[str, Mapping[str, str]]
) -> Mapping[str, str] | None:
    """Codelist for ``ref`` (``agency:id(version)``); wildcard versions such as ``1.0+.0`` match
    the highest published version of the same ``agency:id``."""
    if not ref:
        return None
    if ref in codelists:
        return codelists[ref]
    prefix, _, _ = ref.partition("(")
    candidates = [key for key in codelists if key.startswith(f"{prefix}(")]
    if not candidates:
        return None
    best = max(candidates, key=lambda key: _version_key(key.partition("(")[2].rstrip(")")))
    return codelists[best]


def parse_structure(
    raw: bytes, structure_format: str
) -> tuple[list[Dimension], dict[str, dict[str, str]]]:
    """``(dimensions, codelists)`` from a ``references=descendants`` structure message.

    Codelists are keyed ``"agency:id(version)"``; the time dimension is not returned."""
    dimensions: list[Dimension] = []
    codelists: dict[str, dict[str, str]] = {}
    if structure_format == "json":
        data = (_json(raw).get("data")) or {}
        structures = data.get("dataStructures") or []
        if not structures:
            raise AdapterError("structure message has no data structure")
        listing = structures[0].get("dataStructureComponents", {}).get("dimensionList", {})
        concepts: dict[tuple[str, str, str], str] = {}
        for scheme in data.get("conceptSchemes", []):
            for concept in scheme.get("concepts", []):
                enum = (concept.get("coreRepresentation") or {}).get("enumeration", "")
                if isinstance(enum, str) and enum:
                    concepts[(scheme["agencyID"], scheme["id"], concept["id"])] = enum
        for index, dim in enumerate(listing.get("dimensions", [])):
            enum = (dim.get("localRepresentation") or {}).get("enumeration", "")
            if not enum:  # IMF: the codelist hangs off the concept scheme, not the dimension
                ident = _CONCEPT_REF.search(str(dim.get("conceptIdentity", "")))
                if ident:
                    enum = concepts.get((ident.group(1), ident.group(2), ident.group(4)), "")
            match = _URN_REF.search(enum) if isinstance(enum, str) else None
            ref = f"{match.group(1)}:{match.group(2)}({match.group(3)})" if match else ""
            dimensions.append(Dimension(str(dim["id"]), int(dim.get("position", index)), ref))
        for item in data.get("codelists", []):
            ref = f"{item['agencyID']}:{item['id']}({item.get('version', '')})"
            codelists[ref] = {str(c["id"]): _name(c) for c in item.get("codes", [])}
    else:
        root = _safe_xml(raw)
        for element in root.iter():
            tag = _local(element.tag)
            if tag == "Dimension" and element.get("id"):
                ref = ""
                for rep in element:
                    if _local(rep.tag) != "LocalRepresentation":
                        continue
                    for node in rep.iter():
                        if _local(node.tag) == "Ref" and node.get("id"):
                            ref = (
                                f"{node.get('agencyID', '')}:{node.get('id')}"
                                f"({node.get('version', '')})"
                            )
                            break
                position = element.get("position")
                index = int(position) if position and position.isdigit() else len(dimensions)
                dimensions.append(Dimension(str(element.get("id")), index, ref))
            elif tag == "Codelist" and element.get("id"):
                ref = (
                    f"{element.get('agencyID', '')}:{element.get('id')}"
                    f"({element.get('version', '')})"
                )
                codelists[ref] = {
                    str(code.get("id")): _xml_name(code)
                    for code in element
                    if _local(code.tag) == "Code"
                }
    if not dimensions:
        raise AdapterError("structure message lists no dimensions")
    dimensions.sort(key=lambda d: d.position)
    return dimensions, codelists


# --------------------------------------------------------------------------------------------
# provider base


class SdmxProvider:
    """Base class of the SDMX providers; subclasses set ``info``, ``service`` and
    ``publication_lag`` (frequency letter -> days, each with a source or ``[unverified]``)."""

    info: MacroProviderInfo
    service: SdmxService
    publication_lag: Mapping[str, int] = {}

    def __init__(self, *, limiter: RateLimiter | None = None) -> None:
        self._limiter = limiter or RateLimiter(self.service.per_second)
        self._flows: list[Flow] | None = None
        self._structures: dict[str, tuple[list[Dimension], dict[str, dict[str, str]]]] = {}

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"

    # -- transport -------------------------------------------------------------------------

    def _get(
        self,
        url: str,
        params: Mapping[str, str] | None,
        accept: str,
        limit: int,
    ) -> bytes:
        headers = {"Accept": accept or "*/*"}
        raw = request(
            "GET",
            url,
            params=params or None,
            headers=headers,
            timeout=60.0,
            limiter=self._limiter,
        )
        if len(raw) > limit:
            raise AdapterError(
                f"{self.info.name}: response is {len(raw) // MB} MB, over the {limit // MB} MB "
                "cap; use a narrower key or a shorter period"
            )
        return raw

    # -- structure -------------------------------------------------------------------------

    def flows(self) -> list[Flow]:
        """All dataflows of the service (one request, cached on this instance)."""
        if self._flows is None:
            svc = self.service
            raw = self._get(
                f"{svc.base}/{svc.flows_path}",
                svc.flows_params,
                svc.structure_accept,
                svc.structure_max_bytes,
            )
            self._flows = parse_flows(raw, svc.structure_format)
        return self._flows

    def _structure(self, flow: str) -> tuple[list[Dimension], dict[str, dict[str, str]]]:
        agency, flow_id, version, _ = parse_code(f"{flow}/x", self.service)
        ref = f"{agency},{flow_id},{version}"
        if ref not in self._structures:
            svc = self.service
            tail = (
                ""
                if not svc.versioned
                else f"/{urllib.parse.quote(_version_for(svc, version), safe='')}"
            )
            url = (
                f"{svc.base}/{svc.structure_prefix}dataflow/{_quote(agency)}/{_quote(flow_id)}"
                f"{tail}"
            )
            raw = self._get(
                url,
                {"references": "descendants", "detail": "full"},
                svc.structure_accept,
                svc.structure_max_bytes,
            )
            self._structures[ref] = parse_structure(raw, svc.structure_format)
        return self._structures[ref]

    def dimensions(self, flow: str) -> list[Dimension]:
        """Key dimensions of ``flow`` (``"[agency,]id[,version]"``) in key order."""
        return list(self._structure(flow)[0])

    def codes(self, flow: str, dimension: str) -> dict[str, str]:
        """``{code: name}`` of the codelist behind ``dimension`` of ``flow``."""
        dims, codelists = self._structure(flow)
        for dim in dims:
            if dim.id.upper() == dimension.upper():
                found = _resolve_codelist(dim.codelist, codelists)
                if found is None:
                    raise AdapterError(f"dimension {dimension!r} of {flow!r} has no codelist")
                return dict(found)
        known = ", ".join(d.id for d in dims)
        raise AdapterError(f"{flow!r} has no dimension {dimension!r}; dimensions: {known}")

    # -- search ----------------------------------------------------------------------------

    def _skip_flow(self, flow: Flow) -> bool:
        return False

    def search(self, query: str, *, limit: int = 50) -> list[SeriesMeta]:
        """Dataflows whose name or id contains every word of ``query``.

        Each result has ``code="<agency>,<flow>,<version>/<wildcard>"``: a template, not a
        fetchable series.  Replace the wildcard with a full key built from
        :meth:`dimensions` / :meth:`codes`."""
        words = query.lower().split()
        if not words or limit < 1:
            return []
        needle = query.lower().strip()
        scored: list[tuple[tuple[bool, bool, bool, int, str], Flow]] = []
        latest: dict[tuple[str, str], Flow] = {}
        for flow in self.flows():
            seen = latest.get((flow.agency, flow.id))
            if seen is None or _version_key(flow.version) > _version_key(seen.version):
                latest[(flow.agency, flow.id)] = flow
        for flow in latest.values():
            if self._skip_flow(flow):
                continue
            haystack = f"{flow.id} {flow.name} {flow.alt}".lower()
            if not all(word in haystack for word in words):
                continue
            rank = (
                flow.id.lower() != needle,
                not flow.id.lower().startswith(needle),
                not flow.name.lower().startswith(needle),
                len(flow.name),
                flow.id,
            )
            scored.append((rank, flow))
        scored.sort(key=lambda item: item[0])
        svc = self.service
        out: list[SeriesMeta] = []
        for _, flow in scored[:limit]:
            out.append(
                SeriesMeta(
                    provider=self.info.name,
                    code=f"{flow.ref}/{svc.wildcard}",
                    title=flow.name or flow.id,
                    frequency="A",
                    source_url=f"{svc.base}/data/{_quote(flow.id)}",
                    license=self.info.license,
                    notes=(
                        "dataflow template: replace the wildcard with a full key",
                        "frequency unknown at dataflow level",
                    ),
                )
            )
        return out

    # -- fetch -----------------------------------------------------------------------------

    def _no_vintage(self) -> AdapterError:
        return AdapterError(
            f"{self.info.name} does not provide vintages; omit vintage= (values are dated by "
            "the store from the first fetch or a publication lag)"
        )

    def _vintage_flow(
        self, agency: str, flow: str, version: str, vintage: datetime
    ) -> tuple[str, str, str, datetime, str]:
        """``(agency, flow, version, available_at, label)`` of the vintage dataflow in force at
        ``vintage``; providers with vintages override this, others reject."""
        raise self._no_vintage()

    def _data_url(self, agency: str, flow: str, version: str, key: str) -> str:
        svc = self.service
        wire_key = "*" if svc.path == "3.0" and key == "all" else key
        if svc.path == "3.0":
            return (
                f"{svc.base}/data/dataflow/{_quote(agency)}/{_quote(flow)}/"
                f"{urllib.parse.quote(_version_for(svc, version), safe='')}/{_quote(wire_key)}"
            )
        wire_key = "all" if key == "*" else key
        if not svc.versioned:
            return f"{svc.base}/data/{_quote(flow)}/{_quote(wire_key)}"
        ref = f"{agency},{flow},{version}" if version != "latest" else f"{agency},{flow}"
        return f"{svc.base}/data/{_quote(ref)}/{_quote(wire_key)}"

    def fetch(
        self,
        code: str,
        *,
        start: str | None = None,
        end: str | None = None,
        vintage: datetime | None = None,
    ) -> FetchResult:
        svc = self.service
        agency, flow, version, key = parse_code(code, svc)
        start = _check_bound(start)
        end = _check_bound(end)
        available_at: datetime | None = None
        revision = ""
        warnings: list[str] = []
        if vintage is not None:
            if vintage.tzinfo is None:
                raise MacroError("vintage must be timezone-aware")
            agency, flow, version, available_at, revision = self._vintage_flow(
                agency, flow, version, vintage
            )
        url = self._data_url(agency, flow, version, key)
        params: dict[str, str] = dict(svc.data_params)
        if svc.time in ("3.0", "3.0-date"):
            # IMF only honours full dates here ("ge:2022" returns nothing for annual series).
            low = period_start(start).isoformat() if start and svc.time == "3.0-date" else start
            high = period_end(end).isoformat() if end and svc.time == "3.0-date" else end
            parts = []
            if low:
                parts.append(f"ge:{low}")
            if high:
                parts.append(f"le:{high}")
            if parts:
                params["c[TIME_PERIOD]"] = "+".join(parts)
        else:
            if start:
                params["startPeriod"] = start
            if end:
                params["endPeriod"] = end
        raw = self._get(url, params, svc.data_accept, svc.max_bytes)
        series = parse_data(raw, svc.data_format)
        meta, points, notes = _build_result(
            self.info.name,
            series,
            code,
            f"{flow} {key}",
            self.info,
            url,
            start,
            end,
        )
        warnings.extend(notes)
        if available_at is not None:
            points = [
                MacroPoint(p.period, p.value, available_at, "vintage", revision) for p in points
            ]
        citation = common.citation(
            self.info.name,
            url,
            {**params, **({"vintage": vintage.isoformat()} if vintage else {})},
            [raw],
        )
        return FetchResult(meta, tuple(points), citation, tuple(warnings))
