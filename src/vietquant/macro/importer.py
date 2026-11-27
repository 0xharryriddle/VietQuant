"""Bring your own data: turn a CSV you hold into a :class:`~vietquant.macro.model.FetchResult`.

For sources with no API (central-bank history, customs tables, bank deposit rates, licensed
exports).  The result goes through :meth:`vietquant.macro.store.MacroStore.ingest` like any
provider's.

CSV columns (header required, case-insensitive, UTF-8 with or without BOM):

``period``
    Canonical period (``2025``, ``2025-S1``, ``2025-Q1``, ``2025-03``).  A day (``2025-03-14``)
    is accepted only for frequency ``D`` or ``W`` (weekly series use the last day of the week).
``value``
    A plain decimal (``1234.5``, ``-0.25``, ``1e3``); no thousands separators, no blanks.
``available_at`` (optional)
    ISO 8601 instant with a timezone.  Such rows become ``pit="release"``: *dated by the
    importer; VietQuant cannot verify it.*  Rows without it carry no instant and the store
    dates them (``estimated`` or ``captured``).
``revision`` (optional)
    A label for the vintage.

``dates_from="vn_calendar"`` with ``indicator`` fills ``available_at`` of every row from
:func:`vietquant.macro.vn_calendar.release_instant` when the CSV has no ``available_at``
column (``pit="release"``); periods the calendar does not cover stay undated and are reported
in the warnings.

The citation names the file by base name only (``file:<name>``) and hashes its bytes.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import BinaryIO, TextIO

from vietquant.macro import provider as _registry
from vietquant.macro.model import (
    FREQUENCIES,
    FetchResult,
    MacroError,
    MacroPoint,
    SeriesMeta,
    period_end,
    period_frequency,
)
from vietquant.macro.providers import _common as common

__all__ = ["MAX_BYTES", "MAX_ROWS", "read_csv"]

MAX_BYTES = 50 * 1024 * 1024
MAX_ROWS = 1_000_000
_COLUMNS = {"period", "value", "available_at", "revision"}
_DECIMAL = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


def _load(source: str | Path | BinaryIO | TextIO) -> tuple[bytes, str]:
    if isinstance(source, str | Path):
        path = Path(source)
        if path.stat().st_size > MAX_BYTES:
            raise MacroError(f"{path.name}: file is larger than {MAX_BYTES} bytes")
        return path.read_bytes(), path.name
    name = Path(str(getattr(source, "name", "stream"))).name or "stream"
    raw = source.read(MAX_BYTES + 1)
    data = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
    if len(data) > MAX_BYTES:
        raise MacroError(f"{name}: input is larger than {MAX_BYTES} bytes")
    return data, name


def _expected_kind(frequency: str) -> str:
    return "D" if frequency == "W" else frequency


def read_csv(
    path_or_stream: str | Path | BinaryIO | TextIO,
    *,
    provider: str,
    code: str,
    title: str,
    frequency: str,
    unit: str = "",
    area: str = "",
    concept: str = "",
    seasonal: str = "",
    scale: int = 0,
    source_url: str = "",
    license: str = "",  # noqa: A002 - SeriesMeta field name
    notes: Iterable[str] = (),
    dates_from: str | None = None,
    indicator: str | None = None,
) -> FetchResult:
    """Parse a CSV into a ``FetchResult`` for ``provider:code`` (see the module docstring).

    ``provider`` must not be a registered macro provider (use e.g. ``"user-sbv"``).  Every
    problem raises ``MacroError`` naming the CSV row (header is row 1).
    """
    if frequency not in FREQUENCIES:
        raise MacroError(f"frequency must be one of {FREQUENCIES}")
    if provider in _registry._BUILTIN or provider in _registry._CUSTOM:
        raise MacroError(
            f"provider name {provider!r} belongs to a registered provider; "
            f"use your own such as 'user-{provider}'"
        )
    if dates_from not in (None, "vn_calendar"):
        raise MacroError("dates_from must be 'vn_calendar'")
    if (dates_from is None) != (indicator is None):
        raise MacroError("dates_from and indicator go together")
    meta = SeriesMeta(
        provider,
        code,
        title,
        frequency,
        unit=unit,
        area=area,
        concept=concept,
        seasonal=seasonal,
        scale=scale,
        source_url=source_url,
        license=license,
        notes=tuple(notes),
    )

    data, name = _load(path_or_stream)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise MacroError(f"{name}: not valid UTF-8 ({exc.reason})") from None
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = [h.strip().lower() for h in next(reader)]
    except StopIteration:
        raise MacroError(f"{name}: empty file") from None
    unknown = set(header) - _COLUMNS
    if unknown or len(set(header)) != len(header):
        raise MacroError(f"{name}: unknown or repeated columns in header {header}")
    if not {"period", "value"} <= set(header):
        raise MacroError(f"{name}: header needs 'period' and 'value' columns")
    if dates_from and "available_at" in header:
        raise MacroError("the CSV has available_at; do not also pass dates_from")
    calendar = None
    if dates_from:
        from vietquant.macro import vn_calendar

        calendar = vn_calendar.release_instant
        if indicator not in vn_calendar.INDICATORS:
            raise MacroError(
                f"unknown calendar indicator {indicator!r}; choose from "
                f"{sorted(vn_calendar.INDICATORS)}"
            )

    points: list[MacroPoint] = []
    seen: dict[tuple[str, datetime | None], int] = {}
    undated_by_calendar = 0
    for number, cells in enumerate(reader, start=2):
        if number - 1 > MAX_ROWS:
            raise MacroError(f"{name}: more than {MAX_ROWS} rows")
        if not any(c.strip() for c in cells):
            continue
        if len(cells) != len(header):
            raise MacroError(f"{name} row {number}: expected {len(header)} cells, got {len(cells)}")
        row = {h: c.strip() for h, c in zip(header, cells, strict=True)}
        period = row["period"]
        try:
            kind = period_frequency(period)
        except MacroError as exc:
            raise MacroError(f"{name} row {number}: {exc}") from None
        if kind != _expected_kind(frequency):
            raise MacroError(
                f"{name} row {number}: period {period!r} does not fit frequency {frequency}"
            )
        if not _DECIMAL.match(row["value"]):
            raise MacroError(f"{name} row {number}: value {row['value']!r} is not a plain decimal")
        value = Decimal(row["value"])
        moment: datetime | None = None
        if row.get("available_at"):
            try:
                moment = datetime.fromisoformat(row["available_at"].replace("Z", "+00:00"))
            except ValueError:
                raise MacroError(
                    f"{name} row {number}: available_at {row['available_at']!r} is not ISO 8601"
                ) from None
            if moment.tzinfo is None or moment.utcoffset() is None:
                raise MacroError(f"{name} row {number}: available_at needs a timezone")
            moment = moment.astimezone(UTC)
        elif calendar is not None:
            moment = calendar(indicator or "", period)
            if moment is None:
                undated_by_calendar += 1
        key = (period, moment)
        if key in seen:
            raise MacroError(
                f"{name} row {number}: duplicate (period, available_at) of row {seen[key]}"
            )
        seen[key] = number
        points.append(
            MacroPoint(period, value, moment, "release" if moment else "", row.get("revision", ""))
        )
    if not points:
        raise MacroError(f"{name}: no data rows")
    undated = [p.period for p in points if p.available_at is None]
    if len(set(undated)) != len(undated):
        raise MacroError(f"{name}: a period appears twice without available_at")
    points.sort(
        key=lambda p: (period_end(p.period), p.available_at or datetime.min.replace(tzinfo=UTC))
    )

    warnings: list[str] = []
    if any(p.available_at for p in points):
        warnings.append("available_at dated by the importer; VietQuant cannot verify it")
    if undated_by_calendar:
        warnings.append(
            f"{undated_by_calendar} rows have no sourced release date for "
            f"{indicator!r}; left undated"
        )
    citation = common.citation(provider, f"file:{name}", {}, [data])
    return FetchResult(meta, tuple(points), citation, tuple(warnings))
