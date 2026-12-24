"""Whole-input temporal quality diagnostics and caller-selected rejection policy.

Checks inspect all supplied rows, including future records, and do not establish
source authenticity, completeness, time semantics or data rights.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from decimal import Decimal, InvalidOperation
from itertools import islice
from typing import Any

from vietquant.core.identity import (
    ResourceRef,
    TemporalObservation,
    _require_aware_datetime,
    _require_valid_unicode,
)


def temporal_quality(
    records: Iterable[TemporalObservation], *, expected_periods: Iterable[str] | None = None
) -> dict[str, Any]:
    """Summarize structural anomalies and optional caller-declared period coverage.

    Coverage examines the full input, not an as-of snapshot; period identifiers
    are opaque and presence does not prove data completeness or source rights.
    """
    rows = tuple(islice(records, 100_001))
    if len(rows) > 100_000 or any(not isinstance(row, TemporalObservation) for row in rows):
        raise ValueError("records must contain at most 100000 TemporalObservation instances")
    revisions: set[tuple[ResourceRef, str, str]] = set()
    instants: set[tuple[ResourceRef, str, datetime]] = set()
    repeated_revision = repeated_instant = late_ingestion = 0
    series = set()
    for row in rows:
        item = row.observation
        series.add(item.series)
        revision_key = (item.series, item.period, item.revision)
        instant_key = (
            item.series,
            item.period,
            _require_aware_datetime(item.available_at, "available_at"),
        )
        repeated_revision += int(revision_key in revisions)
        repeated_instant += int(instant_key in instants)
        revisions.add(revision_key)
        instants.add(instant_key)
        late_ingestion += int(
            _require_aware_datetime(row.ingested_at, "ingested_at")
            > _require_aware_datetime(item.available_at, "available_at")
        )
    report = {
        "row_count": len(rows),
        "series_count": len(series),
        "duplicate_revision_count": repeated_revision,
        "duplicate_availability_count": repeated_instant,
        "ingested_after_availability_count": late_ingestion,
        "warnings": [
            "availability, effective time, ingestion and units are caller assertions",
            "domain-specific value ranges and completeness are not inferred",
        ],
    }
    if expected_periods is None:
        report["warnings"].append("period coverage not checked: no expected periods declared")
        return report
    if isinstance(expected_periods, (str, bytes)):
        raise ValueError("expected periods must be an iterable of exact period identifiers")
    expected = tuple(islice(expected_periods, 10_001))
    if not expected or len(expected) > 10_000:
        raise ValueError("expected periods must contain between 1 and 10000 identifiers")
    if any(
        not isinstance(period, str) or not period or period.strip() != period or len(period) > 256
        for period in expected
    ):
        raise ValueError("expected periods must be nonempty bounded exact strings")
    for period in expected:
        _require_valid_unicode(period, "expected period")
    if len(set(expected)) != len(expected):
        raise ValueError("expected period identifiers must be unique")
    if len(series) > 1:
        raise ValueError("expected period coverage requires at most one series")
    observed = {row.observation.period for row in rows}
    declared = set(expected)
    missing = [period for period in expected if period not in observed]
    unexpected = sorted(observed - declared)
    report["period_coverage"] = {
        "expected_count": len(expected),
        "observed_distinct_count": len(observed),
        "missing_count": len(missing),
        "missing_periods": missing,
        "unexpected_count": len(unexpected),
        "unexpected_periods": unexpected,
    }
    report["warnings"].append(
        "period presence inspects the full input, including future revisions; "
        "expected identifiers and coverage are caller declarations"
    )
    return report


def temporal_quality_checked(
    records: Iterable[TemporalObservation],
    *,
    minimum: str,
    maximum: str,
    expected_periods: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Add caller-selected inclusive bounds to a whole-dataset quality report.

    This diagnostic inspects future rows too. It does not infer units,
    expected coverage, market rules, or permission to use the data.
    """

    def bound(value: str) -> Decimal:
        if not isinstance(value, str) or not value or value.strip() != value:
            raise ValueError("quality bounds must be exact finite Decimal strings")
        try:
            parsed = Decimal(value)
        except InvalidOperation:
            raise ValueError("quality bounds must be exact finite Decimal strings") from None
        if not parsed.is_finite():
            raise ValueError("quality bounds must be exact finite Decimal strings")
        return parsed

    lower, upper = bound(minimum), bound(maximum)
    if lower > upper:
        raise ValueError("quality minimum cannot exceed maximum")
    rows = tuple(islice(records, 100_001))
    result = temporal_quality(rows, expected_periods=expected_periods)
    violations = [
        {"row": index, "period": row.observation.period, "revision": row.observation.revision}
        for index, row in enumerate(rows, start=1)
        if not lower <= row.observation.value <= upper
    ]
    result["value_range"] = {
        "inclusive_minimum": minimum,
        "inclusive_maximum": maximum,
        "violations": violations,
        "violation_count": len(violations),
    }
    result["warnings"].append(
        "caller-selected bounds inspect the entire input, including future rows"
    )
    return result


class QualityPolicyError(ValueError):
    """The caller's whole-input quality policy refused the research run."""

    def __init__(self, assessment: dict[str, Any]) -> None:
        self.assessment = assessment
        super().__init__("quality policy rejected input: " + ", ".join(assessment["failed_checks"]))


def _snapshot_quality_policy(policy: dict[str, Any]) -> dict[str, Any]:
    """Copy supported mutable fields before consuming caller-owned iterables."""
    return {key: list(value) if isinstance(value, list) else value for key, value in policy.items()}


def _selected_ordering_checks(
    rows: tuple[TemporalObservation, ...], checks: list[str], max_ingestion_delay_us: int | None
) -> dict[str, dict[str, Any]]:
    """Compare caller clocks in input order without inferring a domain calendar."""
    selected = {
        name: []
        for name in ("availability_order", "early_ingestion", "ingestion_delay")
        if name in checks
    }
    if not selected:
        return {}
    previous: dict[ResourceRef, tuple[datetime, int]] = {}
    for index, row in enumerate(rows, start=1):
        available = _require_aware_datetime(row.observation.available_at, "available_at")
        if "availability_order" in selected:
            series = row.observation.series
            earlier = previous.get(series)
            if earlier is not None and available < earlier[0]:
                selected["availability_order"].append(
                    {"row": index, "previous_row": earlier[1], "series": series.to_dict()}
                )
            previous[series] = (available, index)
        if "early_ingestion" in selected and (
            _require_aware_datetime(row.ingested_at, "ingested_at") < available
        ):
            selected["early_ingestion"].append({"row": index})
        if max_ingestion_delay_us is not None:
            delay = _require_aware_datetime(row.ingested_at, "ingested_at") - available
            delay_us = (delay.days * 86_400 + delay.seconds) * 1_000_000 + delay.microseconds
            if delay_us > max_ingestion_delay_us:
                selected["ingestion_delay"].append({"row": index, "delay_us": delay_us})
    return {
        name: {"violation_count": len(violations), "violations": violations}
        for name, violations in selected.items()
    }


def evaluate_temporal_quality_policy(
    records: Iterable[TemporalObservation], policy: object
) -> dict[str, Any]:
    """Assess a caller-selected reject policy without filtering or retaining data.

    Checks inspect all input, including rows after any decision. Period presence
    and thresholds are assertions, not proof of completeness or data rights.
    """
    if not isinstance(policy, dict) or set(policy) - {
        "reject_on",
        "minimum",
        "maximum",
        "expected_periods",
        "max_ingestion_delay_us",
    }:
        raise ValueError("invalid quality policy fields")
    # Do not let a caller-owned records iterable change the validated policy mid-run.
    policy = _snapshot_quality_policy(policy)
    checks = policy.get("reject_on")
    supported = {
        "empty",
        "duplicate_revision",
        "duplicate_availability",
        "late_ingestion",
        "early_ingestion",
        "availability_order",
        "ingestion_delay",
        "out_of_range",
        "missing_period",
        "unexpected_period",
    }
    if (
        not isinstance(checks, list)
        or not checks
        or any(not isinstance(check, str) or check not in supported for check in checks)
        or len(set(checks)) != len(checks)
    ):
        raise ValueError("reject_on must contain unique supported quality checks")
    has_range = "minimum" in policy or "maximum" in policy
    if has_range != ("out_of_range" in checks) or (
        has_range and not {"minimum", "maximum"} <= set(policy)
    ):
        raise ValueError("out_of_range requires both minimum and maximum, and conversely")
    needs_periods = bool({"missing_period", "unexpected_period"} & set(checks))
    if needs_periods != ("expected_periods" in policy):
        raise ValueError("period checks require expected_periods, and conversely")
    expected = policy.get("expected_periods")
    if needs_periods and not isinstance(expected, list):
        raise ValueError("expected_periods must be a list")
    needs_delay = "ingestion_delay" in checks
    if needs_delay != ("max_ingestion_delay_us" in policy):
        raise ValueError("ingestion_delay requires max_ingestion_delay_us, and conversely")
    max_delay = policy.get("max_ingestion_delay_us")
    if needs_delay and (type(max_delay) is not int or not 0 <= max_delay <= 10**15):
        raise ValueError("max_ingestion_delay_us must be an integer from 0 to 1000000000000000")
    rows = tuple(islice(records, 100_001))
    if has_range:
        quality = temporal_quality_checked(
            rows, minimum=policy["minimum"], maximum=policy["maximum"], expected_periods=expected
        )
    else:
        quality = temporal_quality(rows, expected_periods=expected)
    ordering = _selected_ordering_checks(rows, checks, max_delay)
    if needs_delay:
        ordering["ingestion_delay"]["max_ingestion_delay_us"] = max_delay
    if ordering:
        quality.update(ordering)
        if "availability_order" in checks or "early_ingestion" in checks:
            quality["warnings"].append(
                "selected ordering checks use caller clocks and the supplied row order; "
                "an inversion or early ingestion can be legitimate"
            )
        if needs_delay:
            quality["warnings"].append(
                "ingestion delay uses caller clocks and threshold, not verified timeliness"
            )
    counts = {
        "empty": int(quality["row_count"] == 0),
        "duplicate_revision": quality["duplicate_revision_count"],
        "duplicate_availability": quality["duplicate_availability_count"],
        "late_ingestion": quality["ingested_after_availability_count"],
    }
    if has_range:
        counts["out_of_range"] = quality["value_range"]["violation_count"]
    if needs_periods:
        counts["missing_period"] = quality["period_coverage"]["missing_count"]
        counts["unexpected_period"] = quality["period_coverage"]["unexpected_count"]
    counts.update({name: result["violation_count"] for name, result in ordering.items()})
    results = {check: counts[check] for check in checks}
    failed = [check for check in checks if results[check] > 0]
    return {
        "status": "rejected" if failed else "accepted",
        "failed_checks": failed,
        "violation_counts": results,
        "policy": {
            "reject_on": list(checks),
            **({"minimum": policy["minimum"], "maximum": policy["maximum"]} if has_range else {}),
            **({"expected_periods": list(expected)} if isinstance(expected, list) else {}),
            **({"max_ingestion_delay_us": max_delay} if needs_delay else {}),
        },
        "quality": quality,
        "warnings": [
            "policy checks the full input, including future rows, and can refuse the whole run",
            "caller-declared checks and thresholds do not verify data rights or completeness",
            "late ingestion can be legitimate; rejection is a caller-selected policy",
        ],
    }
