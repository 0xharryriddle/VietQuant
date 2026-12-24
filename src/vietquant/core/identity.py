"""Experimental resource identity, capability declarations and observation selection.

These contracts operate on caller-supplied values; they do not establish rights,
source authenticity or market compatibility. Public names are re-exported by
``vietquant`` for existing callers.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum


class CapabilityStatus(Enum):
    """Status of a caller declaration, not a claim about data rights."""

    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


def _require_valid_unicode(value: str, field: str) -> None:
    """Reject isolated surrogates without changing valid identifiers."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{field} must contain valid Unicode scalar values") from None


@dataclass(frozen=True, slots=True)
class Capability:
    """Caller-provided declaration; non-supported statuses require a reason."""

    status: CapabilityStatus
    reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.status, CapabilityStatus):
            raise TypeError("status must be a CapabilityStatus")
        if not isinstance(self.reason, str):
            raise TypeError("reason must be a string")
        _require_valid_unicode(self.reason, "capability reason")
        if self.status is not CapabilityStatus.SUPPORTED and not self.reason.strip():
            raise ValueError("unsupported or unknown capabilities require a reason")


def _validate_name(name: object) -> str:
    if not isinstance(name, str):
        raise TypeError("capability name must be a string")
    if not name or name.strip() != name:
        raise ValueError("capability name must be nonempty and have no surrounding whitespace")
    _require_valid_unicode(name, "capability name")
    return name


@dataclass(frozen=True, slots=True)
class CapabilityFinding:
    """One requirement and the declaration assessed for it."""

    name: str
    status: CapabilityStatus
    reason: str

    def __post_init__(self) -> None:
        _validate_name(self.name)
        Capability(self.status, self.reason)


@dataclass(frozen=True, slots=True)
class CapabilityAssessment:
    """Findings and their conservative aggregate in requirement order."""

    findings: tuple[CapabilityFinding, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.findings, tuple):
            raise TypeError("findings must be a tuple")
        if not self.findings:
            raise ValueError("findings must not be empty")
        if any(not isinstance(finding, CapabilityFinding) for finding in self.findings):
            raise TypeError("findings must contain CapabilityFinding instances")
        if len({finding.name for finding in self.findings}) != len(self.findings):
            raise ValueError("findings must not contain duplicate names")

    @property
    def status(self) -> CapabilityStatus:
        """Return unsupported before unknown; supported only if every finding is supported."""
        if any(item.status is CapabilityStatus.UNSUPPORTED for item in self.findings):
            return CapabilityStatus.UNSUPPORTED
        if any(item.status is CapabilityStatus.UNKNOWN for item in self.findings):
            return CapabilityStatus.UNKNOWN
        return CapabilityStatus.SUPPORTED


def assess_capabilities(
    required: Iterable[str], declared: Mapping[str, Capability]
) -> CapabilityAssessment:
    """Compare caller declarations; do not perform operations or grant rights.

    Missing declarations become unknown. Scope, version, compatibility and data-rights
    validation are separate responsibilities of the caller.
    """
    if isinstance(required, (str, bytes)):
        raise TypeError("required must be an iterable of names, not a single string")
    names = tuple(_validate_name(name) for name in required)
    if not names:
        raise ValueError("at least one required capability is needed")
    if len(set(names)) != len(names):
        raise ValueError("required capability names must be unique")
    if not isinstance(declared, Mapping):
        raise TypeError("declared must be a mapping")
    validated: dict[str, Capability] = {}
    for name, capability in declared.items():
        _validate_name(name)
        if not isinstance(capability, Capability):
            raise TypeError("declared values must be Capability instances")
        if name in validated:
            raise ValueError("declared capability names must be unique")
        validated[name] = capability

    missing = Capability(CapabilityStatus.UNKNOWN, "not declared")
    findings = []
    for name in names:
        capability = validated.get(name, missing)
        findings.append(CapabilityFinding(name, capability.status, capability.reason))
    return CapabilityAssessment(tuple(findings))


@dataclass(frozen=True, slots=True)
class ResourceRef:
    """Versioned caller-defined identity, not a locator, authorization or content hash.

    The namespace scopes names; source sessions can be part of the namespace when
    the caller needs them. No field implies an instrument, venue or data format.
    """

    kind: str
    namespace: str
    name: str
    version: str

    def __post_init__(self) -> None:
        for field_name in ("kind", "namespace", "name", "version"):
            value = getattr(self, field_name)
            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")
            if not value or value.strip() != value:
                raise ValueError(f"{field_name} must be nonempty without surrounding whitespace")
            _require_valid_unicode(value, field_name)

    def to_dict(self) -> dict[str, str]:
        """Return a detached identity representation, with no I/O."""
        return {
            "kind": self.kind,
            "namespace": self.namespace,
            "name": self.name,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ResourceRef:
        """Require all and only the known fields; do not normalize identifiers."""
        if not isinstance(value, Mapping):
            raise TypeError("resource reference must be a mapping")
        fields: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("resource reference keys must be strings")
            if key in fields:
                raise ValueError("duplicate resource reference field")
            fields[key] = item
        if set(fields) != {"kind", "namespace", "name", "version"}:
            raise ValueError("resource reference requires exactly kind, namespace, name, version")
        kind, namespace, name, version = (
            fields["kind"],
            fields["namespace"],
            fields["name"],
            fields["version"],
        )
        if not (
            isinstance(kind, str)
            and isinstance(namespace, str)
            and isinstance(name, str)
            and isinstance(version, str)
        ):
            raise TypeError("resource reference fields must be strings")
        return cls(kind, namespace, name, version)


def _parse_iso_instant(value: object) -> datetime:
    """Parse without silently discarding precision finer than microseconds."""
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or "T" not in value
        or re.search(r"[.,][0-9]{7,}", value)
    ):
        raise ValueError("unsupported ISO timestamp or fractional precision")
    instant = datetime.fromisoformat(value)
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError("timestamp must include an offset")
    return instant.astimezone(UTC)


def _require_aware_datetime(value: object, field_name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{field_name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must include a UTC offset")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class Observation:
    """Caller-supplied numeric revision with an asserted availability instant.

    This in-memory model does not verify the source, availability accuracy,
    lineage, data rights, units or whether use in research is valid.
    """

    series: ResourceRef
    period: str
    revision: str
    available_at: datetime
    value: Decimal

    def __post_init__(self) -> None:
        if not isinstance(self.series, ResourceRef):
            raise TypeError("series must be a ResourceRef")
        for field_name in ("period", "revision"):
            item = getattr(self, field_name)
            if not isinstance(item, str):
                raise TypeError(f"{field_name} must be a string")
            if not item or item.strip() != item:
                raise ValueError(f"{field_name} must be nonempty without surrounding whitespace")
            _require_valid_unicode(item, field_name)
        _require_aware_datetime(self.available_at, "available_at")
        if not isinstance(self.value, Decimal):
            raise TypeError("value must be a Decimal")
        if not self.value.is_finite():
            raise ValueError("value must be finite")


@dataclass(frozen=True, slots=True)
class TemporalObservation:
    """Observation with separately asserted effective and ingestion instants."""

    observation: Observation
    effective_at: datetime
    ingested_at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.observation, Observation):
            raise TypeError("observation must be an Observation")
        _require_aware_datetime(self.effective_at, "effective_at")
        _require_aware_datetime(self.ingested_at, "ingested_at")


def latest_observations(
    observations: Iterable[Observation], series: ResourceRef, cutoff: datetime
) -> tuple[Observation, ...]:
    """Select the latest visible revision per period using availability <= cutoff.

    Inputs must already be constructed Observation objects; only duplicates of the
    requested series visible at cutoff are checked, so later revisions cannot change
    an earlier result. Results use period identifier ordering, not calendar ordering.
    No clock-precision, source-rights or independent availability proof is implied.
    """
    if not isinstance(series, ResourceRef):
        raise TypeError("series must be a ResourceRef")
    at = _require_aware_datetime(cutoff, "cutoff")
    latest: dict[str, tuple[datetime, Observation]] = {}
    revisions: set[tuple[str, str]] = set()
    instants: set[tuple[str, datetime]] = set()
    for observation in observations:
        if not isinstance(observation, Observation):
            raise TypeError("observations must contain Observation instances")
        if observation.series != series:
            continue
        available = _require_aware_datetime(observation.available_at, "available_at")
        if available > at:
            continue
        revision_key = (observation.period, observation.revision)
        instant_key = (observation.period, available)
        if revision_key in revisions:
            raise ValueError("duplicate visible revision")
        if instant_key in instants:
            raise ValueError("duplicate visible availability instant")
        revisions.add(revision_key)
        instants.add(instant_key)
        current = latest.get(observation.period)
        if current is None or available > current[0]:
            latest[observation.period] = (available, observation)
    return tuple(latest[period][1] for period in sorted(latest))
