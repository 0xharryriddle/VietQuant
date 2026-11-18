"""Caller-supplied observation CSV parsing and trusted temporal adapters.

All rows are validated before returning; source, clocks and rights remain
caller assertions. This module performs no network or storage operations.
"""

from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from itertools import islice
from threading import Event
from typing import TextIO

from vietquant.core.identity import (
    Capability,
    CapabilityAssessment,
    CapabilityStatus,
    Observation,
    ResourceRef,
    TemporalObservation,
    _parse_iso_instant,
    _require_valid_unicode,
    _validate_name,
    assess_capabilities,
)


class CsvInputError(ValueError):
    """The supplied CSV does not match the supported observation format."""


_CSV_COLUMNS = (
    "kind",
    "namespace",
    "name",
    "version",
    "period",
    "revision",
    "available_at",
    "value",
)
_TEMPORAL_FIELDS = ("period", "revision", "effective_at", "available_at", "ingested_at", "value")


def _parse_instant(value: str) -> datetime:
    try:
        return _parse_iso_instant(value)
    except (ValueError, OverflowError):
        raise ValueError(
            "expected ISO timestamp with offset and at most six fractional digits"
        ) from None


def load_observations_csv(stream: TextIO, *, max_rows: int = 100_000) -> tuple[Observation, ...]:
    """Read a strict CSV from a caller-owned text stream without closing or persisting it.

    All rows are validated before returning. Availability, units, provenance and
    permission remain assertions of the supplier, not verified facts.
    """
    if type(max_rows) is not int or max_rows < 1:
        raise ValueError("max_rows must be a positive integer")
    reader = csv.reader(stream, strict=True)
    rows = []
    try:
        header = next(reader, None)
        if header is None or len(header) != len(_CSV_COLUMNS) or set(header) != set(_CSV_COLUMNS):
            raise CsvInputError("CSV header must contain exactly the required columns")
        for row in reader:
            if len(rows) >= max_rows:
                raise CsvInputError("CSV row limit exceeded")
            if len(row) != len(_CSV_COLUMNS):
                raise CsvInputError(
                    f"CSV row ending at line {reader.line_num} has wrong field count"
                )
            fields = dict(zip(header, row, strict=True))
            try:
                reference = ResourceRef(
                    fields["kind"], fields["namespace"], fields["name"], fields["version"]
                )
                value = fields["value"]
                if not value or value.strip() != value:
                    raise ValueError("invalid value")
                observation = Observation(
                    reference,
                    fields["period"],
                    fields["revision"],
                    _parse_instant(fields["available_at"]),
                    Decimal(value),
                )
            except (ValueError, TypeError, InvalidOperation):
                raise CsvInputError(f"Invalid observation at CSV line {reader.line_num}") from None
            rows.append(observation)
    except csv.Error:
        raise CsvInputError(f"Malformed CSV near line {reader.line_num}") from None
    return tuple(rows)


def load_temporal_csv(
    stream: TextIO,
    series: ResourceRef,
    *,
    columns: Mapping[str, str] | None = None,
    max_rows: int = 100_000,
) -> tuple[TemporalObservation, ...]:
    """Parse caller-supplied rows with explicit column mapping and three clocks.

    Unmapped columns are ignored. No provenance, rights or clock assertion is
    independently verified; all rows are validated before the result is returned.
    """
    if not isinstance(series, ResourceRef):
        raise TypeError("series must be a ResourceRef")
    if type(max_rows) is not int or max_rows < 1:
        raise ValueError("max_rows must be a positive integer")
    mapping = dict(columns) if columns is not None else {}
    if any(k not in _TEMPORAL_FIELDS for k in mapping):
        raise ValueError("unknown canonical column")
    names = {key: mapping.get(key, key) for key in _TEMPORAL_FIELDS}
    if any(not isinstance(n, str) or not n or n.strip() != n for n in names.values()):
        raise ValueError("mapped column names must be nonempty exact strings")
    for name in names.values():
        _require_valid_unicode(name, "mapped column")
    if len(set(names.values())) != len(names):
        raise ValueError("mapped columns must be distinct")
    reader = csv.reader(stream, strict=True)
    records = []
    try:
        header = next(reader, None)
        if not header or len(header) != len(set(header)) or not set(names.values()) <= set(header):
            raise CsvInputError("CSV header must have unique names and all mapped columns")
        positions = {key: header.index(name) for key, name in names.items()}
        for row in reader:
            if len(records) >= max_rows:
                raise CsvInputError("CSV row limit exceeded")
            if len(row) != len(header):
                raise CsvInputError(
                    f"CSV row ending at line {reader.line_num} has wrong field count"
                )
            fields = {key: row[index] for key, index in positions.items()}
            try:
                raw = fields["value"]
                if not raw or raw.strip() != raw:
                    raise ValueError("invalid value")
                observation = Observation(
                    series,
                    fields["period"],
                    fields["revision"],
                    _parse_instant(fields["available_at"]),
                    Decimal(raw),
                )
                records.append(
                    TemporalObservation(
                        observation,
                        _parse_instant(fields["effective_at"]),
                        _parse_instant(fields["ingested_at"]),
                    )
                )
            except (ValueError, TypeError, InvalidOperation):
                raise CsvInputError(f"Invalid observation at CSV line {reader.line_num}") from None
    except csv.Error:
        raise CsvInputError(f"Malformed CSV near line {reader.line_num}") from None
    return tuple(records)


def _load_adapter_rows(
    loader: Callable[[TextIO, ResourceRef], Iterable[TemporalObservation]],
    stream: TextIO,
    series: ResourceRef,
    *,
    cancel: Event | None = None,
) -> tuple[TemporalObservation, ...]:
    if cancel is None:
        rows = tuple(islice(loader(stream, series), 100_001))
    else:
        _check_cancelled(cancel)
        loaded = loader(stream, series)
        _check_cancelled(cancel)
        iterator = iter(loaded)
        _check_cancelled(cancel)
        collected = []
        while len(collected) < 100_001:
            _check_cancelled(cancel)
            try:
                row = next(iterator)
            except StopIteration:
                _check_cancelled(cancel)
                break
            _check_cancelled(cancel)
            collected.append(row)
        rows = tuple(collected)
    if len(rows) > 100_000:
        raise ValueError("adapter returned too many observations")
    if any(not isinstance(row, TemporalObservation) for row in rows):
        raise TypeError("adapter must return TemporalObservation instances")
    if any(row.observation.series != series for row in rows):
        raise ValueError("adapter returned observations for another series")
    if cancel is not None:
        _check_cancelled(cancel)
    return rows


class TemporalAdapterRegistry:
    """Explicit in-process adapters; registration does not load or sandbox code."""

    def __init__(self) -> None:
        self._adapters: dict[
            tuple[str, str], Callable[[TextIO, ResourceRef], Iterable[TemporalObservation]]
        ] = {}

    def register(
        self,
        name: str,
        adapter_version: str,
        loader: Callable[[TextIO, ResourceRef], Iterable[TemporalObservation]],
    ) -> None:
        """Register trusted callable under an exact, non-overwritable identity."""
        _validate_name(name)
        _validate_name(adapter_version)
        if not callable(loader):
            raise TypeError("loader must be callable")
        key = (name, adapter_version)
        if key in self._adapters:
            raise ValueError("adapter identity already registered")
        self._adapters[key] = loader

    def load(
        self, name: str, adapter_version: str, stream: TextIO, series: ResourceRef
    ) -> tuple[TemporalObservation, ...]:
        """Execute a registered adapter and bound/validate its returned records."""
        _validate_name(name)
        _validate_name(adapter_version)
        if not isinstance(series, ResourceRef):
            raise TypeError("series must be a ResourceRef")
        loader = self._adapters.get((name, adapter_version))
        if loader is None:
            raise ValueError("adapter identity is not registered")
        return _load_adapter_rows(loader, stream, series)


TEMPORAL_ADAPTER_INTERFACE = "vietquant.temporal-observation.v1"


def _adapter_name(value: object) -> str:
    name = _validate_name(value)
    if len(name) > 128:
        raise ValueError("adapter names and versions must be at most 128 characters")
    return name


@dataclass(frozen=True, slots=True)
class TemporalAdapterDeclaration:
    """Caller-declared adapter identity and capabilities; not verified compatibility."""

    name: str
    adapter_version: str
    interface_version: str
    capabilities: tuple[tuple[str, Capability], ...]

    def __post_init__(self) -> None:
        for value in (self.name, self.adapter_version, self.interface_version):
            _adapter_name(value)
        if not isinstance(self.capabilities, tuple) or len(self.capabilities) > 64:
            raise ValueError("capabilities must be a tuple of at most 64 declarations")
        seen: set[str] = set()
        for item in self.capabilities:
            if not isinstance(item, tuple) or len(item) != 2:
                raise TypeError("each capability declaration must be a name and Capability tuple")
            name, capability = item
            _adapter_name(name)
            if not isinstance(capability, Capability) or len(capability.reason) > 1024:
                raise ValueError("capability declaration or reason is invalid")
            if name in seen:
                raise ValueError("capability declarations must have distinct names")
            seen.add(name)


class AdapterNegotiationError(ValueError):
    """Required capability declarations did not all say supported."""

    def __init__(self, assessment: CapabilityAssessment) -> None:
        super().__init__("adapter capability requirements are not supported")
        self.assessment = assessment


class AdapterLoadCancelled(RuntimeError):
    """Cooperative cancellation was observed; no partial rows were returned."""


def _check_cancelled(cancel: Event) -> None:
    if cancel.is_set():
        raise AdapterLoadCancelled("adapter load was cancelled")


class NegotiatedTemporalAdapterRegistry:
    """Explicit trusted loaders with exact interface and capability negotiation.

    This registry is not an authorization boundary or a sandbox. No discovery,
    loading, network access, or loader invocation occurs during registration.
    """

    def __init__(self) -> None:
        self._adapters: dict[
            tuple[str, str],
            tuple[
                TemporalAdapterDeclaration,
                Callable[[TextIO, ResourceRef], Iterable[TemporalObservation]],
            ],
        ] = {}

    def register(
        self,
        declaration: TemporalAdapterDeclaration,
        loader: Callable[[TextIO, ResourceRef], Iterable[TemporalObservation]],
    ) -> None:
        if not isinstance(declaration, TemporalAdapterDeclaration):
            raise TypeError("declaration must be a TemporalAdapterDeclaration")
        if declaration.interface_version != TEMPORAL_ADAPTER_INTERFACE:
            raise ValueError("unsupported temporal adapter interface version")
        if not callable(loader):
            raise TypeError("loader must be callable")
        key = (declaration.name, declaration.adapter_version)
        if key in self._adapters:
            raise ValueError("adapter identity already registered")
        self._adapters[key] = (declaration, loader)

    def _lookup(
        self, name: str, adapter_version: str
    ) -> tuple[
        TemporalAdapterDeclaration,
        Callable[[TextIO, ResourceRef], Iterable[TemporalObservation]],
    ]:
        key = (_adapter_name(name), _adapter_name(adapter_version))
        entry = self._adapters.get(key)
        if entry is None:
            raise ValueError("adapter identity is not registered")
        return entry

    def assess(
        self, name: str, adapter_version: str, required: Iterable[str]
    ) -> CapabilityAssessment:
        """Assess bounded requirements without invoking the registered loader."""
        declaration, _ = self._lookup(name, adapter_version)
        return self._assess(declaration, required)

    @staticmethod
    def _assess(
        declaration: TemporalAdapterDeclaration, required: Iterable[str]
    ) -> CapabilityAssessment:
        if isinstance(required, (str, bytes)):
            raise TypeError("required must be an iterable of capability names")
        names = tuple(islice(required, 65))
        if not 1 <= len(names) <= 64:
            raise ValueError("required capabilities must contain 1 to 64 names")
        for item in names:
            _adapter_name(item)
        return assess_capabilities(names, dict(declaration.capabilities))

    def load(
        self,
        name: str,
        adapter_version: str,
        stream: TextIO,
        series: ResourceRef,
        *,
        required: Iterable[str],
        cancel: Event | None = None,
    ) -> tuple[TemporalObservation, ...]:
        """Invoke a trusted loader after negotiation, with optional cooperative cancellation."""
        if not isinstance(series, ResourceRef):
            raise TypeError("series must be a ResourceRef")
        if cancel is not None and not isinstance(cancel, Event):
            raise TypeError("cancel must be a threading.Event or None")
        if cancel is not None:
            _check_cancelled(cancel)
        declaration, loader = self._lookup(name, adapter_version)
        assessment = self._assess(declaration, required)
        if cancel is not None:
            _check_cancelled(cancel)
        if assessment.status is not CapabilityStatus.SUPPORTED:
            raise AdapterNegotiationError(assessment)
        return _load_adapter_rows(loader, stream, series, cancel=cancel)
