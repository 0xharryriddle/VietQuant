"""Decision-time observation selection and local descriptive research.

Availability, effective time, ingestion time and units are caller assertions,
not independent proof of historical publication, rights or market execution.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import UTC, date, datetime
from decimal import (
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DecimalException,
    Inexact,
    Underflow,
    localcontext,
)
from importlib.metadata import version
from itertools import islice
from typing import Any

from vietquant.core.identity import (
    Observation,
    ResourceRef,
    TemporalObservation,
    _require_aware_datetime,
    _require_valid_unicode,
    latest_observations,
)
from vietquant.data.quality import (
    QualityPolicyError,
    _snapshot_quality_policy,
    evaluate_temporal_quality_policy,
    temporal_quality,
)

_ROW_GAP_WARNING = "row-count gap does not purge label horizons or fitted transforms"
_UNSUPPORTED_RESEARCH_OPTIONS_MESSAGE = "causal_window cannot be combined with normalize_mean"


class _UnsupportedResearchOptions(ValueError):
    """A caller requested a research option combination that is not implemented."""


def _research_snapshot(
    observations: Iterable[Observation],
    series: ResourceRef,
    cutoff: datetime,
    *,
    unit: str | None,
) -> tuple[datetime, tuple[Observation, ...], str, list[str]]:
    """Select one cutoff snapshot and require consistently ordered periods."""
    if unit is not None and (not isinstance(unit, str) or not unit or unit.strip() != unit):
        raise ValueError("unit must be a nonempty string without surrounding whitespace")
    if unit is not None:
        _require_valid_unicode(unit, "unit")
    cutoff = _require_aware_datetime(cutoff, "cutoff")
    selected = latest_observations(observations, series, cutoff)
    if not selected:
        raise ValueError("no observations are available for the requested series and cutoff")
    frequencies = set()
    for item in selected:
        period = item.period
        try:
            if re.fullmatch(r"\d{4}-\d{2}", period):
                date.fromisoformat(period + "-01")
                frequencies.add("month")
            elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", period):
                date.fromisoformat(period)
                frequencies.add("day")
            else:
                raise ValueError
        except ValueError:
            raise ValueError("describe requires ISO month or date periods") from None
    if len(frequencies) != 1:
        raise ValueError("describe does not mix monthly and daily periods")
    warnings = [
        "availability and unit are caller assertions, not independently verified",
        "single-cutoff snapshot; not a historical decision-time or backtest dataset",
        "period coverage and missing periods have not been verified",
    ]
    if unit is None:
        warnings.append("unit is unspecified")
    return cutoff, selected, next(iter(frequencies)), warnings


def _observation_record(item: Observation) -> dict[str, str]:
    return {
        "period": item.period,
        "revision": item.revision,
        "available_at": item.available_at.astimezone(UTC).isoformat(),
        "value": str(item.value),
    }


def describe_observations(
    observations: Iterable[Observation],
    series: ResourceRef,
    cutoff: datetime,
    *,
    unit: str | None = None,
) -> dict[str, Any]:
    """Describe one cutoff snapshot, not a historical decision-time backtest.

    Periods must all be valid ISO dates or calendar months. Aggregation uses
    Decimal precision 34, ROUND_HALF_EVEN. Units and availability are asserted.
    """
    cutoff, selected, frequency, warnings = _research_snapshot(
        observations, series, cutoff, unit=unit
    )
    values = [item.value for item in selected]
    try:
        with localcontext(Context(prec=34, rounding=ROUND_HALF_EVEN)) as arithmetic:
            arithmetic.traps[Underflow] = True
            mean = sum(values, Decimal(0)) / Decimal(len(values))
            change = values[-1] - values[0]
            relative = change / values[0] if values[0] else None
    except DecimalException:
        raise ValueError("values exceed the supported Decimal calculation range") from None
    if (
        not mean.is_finite()
        or not change.is_finite()
        or (relative is not None and not relative.is_finite())
    ):
        raise ValueError("values exceed the supported Decimal calculation range")
    if relative is None:
        warnings.append("relative change is undefined because the first value is zero")
    return {
        "series": series.to_dict(),
        "as_of": cutoff.isoformat(),
        "unit": unit,
        "period_type": frequency,
        "count": len(selected),
        "first": {"period": selected[0].period, "value": str(values[0])},
        "last": {"period": selected[-1].period, "value": str(values[-1])},
        "min": str(min(values)),
        "max": str(max(values)),
        "mean": str(mean),
        "absolute_change": str(change),
        "relative_change": str(relative) if relative is not None else None,
        "decimal_precision": 34,
        "observations": [_observation_record(item) for item in selected],
        "warnings": warnings,
    }


def split_observations(
    observations: Iterable[Observation],
    series: ResourceRef,
    cutoff: datetime,
    *,
    test_size: int,
    gap: int = 0,
    unit: str | None = None,
) -> dict[str, Any]:
    """Build one ordered row-count split from a single as-of snapshot.

    A gap removes rows immediately before test. This alone does not purge
    overlapping label horizons or make revisions point-in-time for each row.
    """
    if type(test_size) is not int or test_size < 1 or type(gap) is not int or gap < 0:
        raise ValueError("test_size must be positive and gap must be nonnegative integers")
    cutoff, selected, frequency, warnings = _research_snapshot(
        observations, series, cutoff, unit=unit
    )
    items = [_observation_record(item) for item in selected]
    train_end = len(items) - test_size - gap
    if train_end < 1:
        raise ValueError("split requires at least one training observation after the gap")
    test_start = len(items) - test_size
    return {
        "series": series.to_dict(),
        "as_of": cutoff.isoformat(),
        "unit": unit,
        "period_type": frequency,
        "train": items[:train_end],
        "gap": items[train_end:test_start],
        "test": items[test_start:],
        "warnings": [
            *warnings,
            "row-count gap does not purge overlapping label horizons or fitted transforms",
        ],
    }


def replay_observations(
    observations: Iterable[Observation],
    series: ResourceRef,
    cutoffs: Iterable[datetime],
) -> dict[str, Any]:
    """Reconstruct revisions visible at each cutoff; this is not order simulation.

    The caller must provide a bounded observations iterable; the CLI bounds CSV
    input separately. Output is limited to 100,000 observation rows.
    """
    instants = []
    for value in cutoffs:
        if len(instants) >= 100:
            raise ValueError("replay accepts at most 100 cutoff timestamps")
        instant = _require_aware_datetime(value, "cutoff")
        if instants and instant <= instants[-1]:
            raise ValueError("replay cutoff timestamps must be strictly increasing")
        instants.append(instant)
    if not instants:
        raise ValueError("replay requires at least one cutoff timestamp")
    records = tuple(observations)
    snapshots = []
    total_rows = 0
    for instant in instants:
        selected = latest_observations(records, series, instant)
        total_rows += len(selected)
        if total_rows > 100_000:
            raise ValueError("replay output exceeds 100000 observation rows")
        snapshots.append(
            {
                "as_of": instant.isoformat(),
                "observations": [_observation_record(item) for item in selected],
            }
        )
    return {
        "series": series.to_dict(),
        "snapshots": snapshots,
        "warnings": [
            "availability is caller-asserted, not independently verified",
            "observation replay only; effective time, orders and execution are not modeled",
            "all input observations must be valid, including future observations",
        ],
    }


def _visible_temporal(
    rows: Iterable[TemporalObservation], series: ResourceRef, instant: datetime
) -> tuple[TemporalObservation, ...]:
    """Select revisions satisfying all three caller-declared clocks."""
    eligible = [
        row
        for row in rows
        if row.observation.series == series
        and _require_aware_datetime(row.effective_at, "effective_at") <= instant
        and _require_aware_datetime(row.ingested_at, "ingested_at") <= instant
        and _require_aware_datetime(row.observation.available_at, "available_at") <= instant
    ]
    selected = latest_observations((row.observation for row in eligible), series, instant)
    indexed = {(row.observation.period, row.observation.revision): row for row in eligible}
    return tuple(indexed[(observation.period, observation.revision)] for observation in selected)


def decision_research(
    records: Iterable[TemporalObservation],
    series: ResourceRef,
    decisions: Iterable[datetime],
    *,
    test_size: int,
    gap: int = 0,
    validation_size: int = 0,
    validation_gap: int = 0,
) -> dict[str, Any]:
    """Reconstruct the information available at each decision, then split decisions.

    Effective, availability and ingestion clocks all must be <= decision time.
    Exact timing and source rights are caller assertions, not evidence. This is
    data preparation, not a trading strategy or proof of leakage-free labels.
    """
    if not isinstance(series, ResourceRef):
        raise TypeError("series must be a ResourceRef")
    if type(test_size) is not int or test_size < 1 or type(gap) is not int or gap < 0:
        raise ValueError("test_size must be positive and gap nonnegative")
    if type(validation_size) is not int or validation_size < 0:
        raise ValueError("validation_size must be a nonnegative integer")
    if type(validation_gap) is not int or validation_gap < 0:
        raise ValueError("validation_gap must be a nonnegative integer")
    if validation_gap and not validation_size:
        raise ValueError("validation_gap requires a validation partition")
    times = []
    for decision in decisions:
        if len(times) >= 100:
            raise ValueError("at most 100 decision times are supported")
        instant = _require_aware_datetime(decision, "decision")
        if times and instant <= times[-1]:
            raise ValueError("decision times must be strictly increasing")
        times.append(instant)
    if len(times) <= test_size + gap + validation_size + validation_gap:
        raise ValueError("split requires at least one train and one test decision")
    rows = tuple(islice(records, 100_001))
    if len(rows) > 100_000 or any(not isinstance(row, TemporalObservation) for row in rows):
        raise ValueError("records must contain at most 100000 TemporalObservation instances")
    steps = []
    total = 0
    for instant in times:
        selected = _visible_temporal(rows, series, instant)
        visible = []
        for row in selected:
            visible.append(
                {
                    **_observation_record(row.observation),
                    "effective_at": _require_aware_datetime(
                        row.effective_at, "effective_at"
                    ).isoformat(),
                    "ingested_at": _require_aware_datetime(
                        row.ingested_at, "ingested_at"
                    ).isoformat(),
                }
            )
        total += len(visible)
        if total > 100_000:
            raise ValueError("research output exceeds 100000 observation rows")
        steps.append({"decision_at": instant.isoformat(), "observations": visible})
    test_start = len(steps) - test_size
    gap_start = test_start - gap
    validation_start = gap_start - validation_size
    train_end = validation_start - validation_gap
    return {
        "series": series.to_dict(),
        "train": steps[:train_end],
        **(
            {
                "validation_gap": steps[train_end:validation_start],
                "validation": steps[validation_start:gap_start],
            }
            if validation_size
            else {}
        ),
        "gap": steps[gap_start:test_start],
        "test": steps[test_start:],
        "warnings": [
            "effective, availability, ingestion and rights are caller assertions, not verified",
            _ROW_GAP_WARNING,
            "all input rows are validated before decisions, including future rows",
            "this is a data preparation report, not an execution simulation or backtest",
        ],
    }


def _causal_rolling_mean(
    summaries: dict[str, list[dict[str, Any]]], partitions: tuple[str, ...], window: int
) -> dict[str, Any]:
    """Standardize against exactly the preceding decision means, never the current one."""
    prior: list[tuple[str, Decimal | None]] = []
    values: dict[str, list[dict[str, Any]]] = {}
    for partition in partitions:
        values[partition] = []
        for step in summaries[partition]:
            decision = step["decision_at"]
            current = Decimal(step["mean"]) if step["mean"] is not None else None
            history = prior[-window:]
            item: dict[str, Any] = {
                "decision_at": decision,
                "value": None,
                "reason": None,
                "fit_start": None,
                "fit_end": None,
                "mean": None,
                "standard_deviation": None,
            }
            if len(history) < window:
                item["reason"] = "insufficient_history"
            elif current is None:
                item["reason"] = "current_mean_unavailable"
            elif any(value is None for _, value in history):
                item["reason"] = "history_mean_unavailable"
            else:
                training = [value for _, value in history if value is not None]
                # Do not let Decimal round a distinct history into zero variance.
                # Refuse unsupported precision rather than inventing a result.
                with localcontext() as exact:
                    exact.traps[Inexact] = True
                    baseline = training[0]
                    offsets = [value - baseline for value in training]
                    current_offset = current - baseline
                    magnitude = max(abs(value) for value in offsets)
                    distinct = len(set(training)) > 1
                    if distinct and magnitude == 0:
                        raise ValueError("rolling differences exceed supported Decimal range")
                if not magnitude:
                    item.update(
                        fit_start=history[0][0],
                        fit_end=history[-1][0],
                        mean=str(baseline),
                        reason="zero_variance",
                        standard_deviation="0",
                    )
                else:
                    with localcontext() as arithmetic:
                        arithmetic.traps[Inexact] = False
                        ratios = [value / magnitude for value in offsets]
                        center = sum(ratios, Decimal(0)) / Decimal(window)
                        variance = sum(
                            ((value - center) ** 2 for value in ratios), Decimal(0)
                        ) / Decimal(window)
                        scale_ratio = variance.sqrt()
                        mean = baseline + magnitude * center
                        scale = magnitude * scale_ratio
                        transformed = (current_offset / magnitude - center) / scale_ratio
                    if not all(value.is_finite() for value in (mean, scale, transformed)):
                        raise ValueError("rolling standard score exceeds supported Decimal range")
                    item.update(
                        fit_start=history[0][0],
                        fit_end=history[-1][0],
                        mean=str(mean),
                        value=str(transformed),
                        standard_deviation=str(scale),
                    )
            values[partition].append(item)
            prior.append((decision, current))
    return {
        "feature": "decision_mean",
        "method": "trailing_population_standard_score",
        "window": window,
        "fit_scope": "preceding_decisions_excluding_current",
        "precision": 34,
        "rounding": "ROUND_HALF_EVEN",
        "input_precision": "decision_means_rounded_to_34_digits",
        "values": values,
    }


def research_run(
    records: Iterable[TemporalObservation],
    series: ResourceRef,
    decisions: Iterable[datetime],
    *,
    test_size: int,
    gap: int = 0,
    validation_size: int = 0,
    validation_gap: int = 0,
    study_kind: str = "exploratory",
    hypothesis: str | None = None,
    unit: str | None = None,
    normalize_mean: bool = False,
    causal_window: int | None = None,
    quality_policy: object | None = None,
    label_ends: Iterable[datetime] | None = None,
) -> dict[str, Any]:
    """Run local preparation, quality checks and per-decision descriptive summaries.

    ``study_kind`` is a declaration, not evidence of preregistration. The
    dataset-level quality diagnostics see the entire input, including future rows;
    callers must not use those diagnostics as historical decision features.
    Optional caller-declared inclusive label ends purge overlaps before fitting.
    With validation, training labels are purged against validation start and
    validation labels against test start. This is not proof of label isolation.
    """
    if study_kind not in ("exploratory", "confirmatory"):
        raise ValueError("study_kind must be exploratory or confirmatory")
    if type(normalize_mean) is not bool:
        raise TypeError("normalize_mean must be a boolean")
    if causal_window is not None:
        if type(causal_window) is not int or not 2 <= causal_window <= 99:
            raise ValueError("causal_window must be an integer between 2 and 99")
        if normalize_mean:
            if label_ends is not None:
                raise _UnsupportedResearchOptions(_UNSUPPORTED_RESEARCH_OPTIONS_MESSAGE)
            raise ValueError("causal_window cannot be combined with normalize_mean")
    for name, value in (("hypothesis", hypothesis), ("unit", unit)):
        if value is not None and (
            not isinstance(value, str) or not value or value.strip() != value or len(value) > 1000
        ):
            raise ValueError(f"{name} must be a nonempty bounded string")
        if value is not None:
            _require_valid_unicode(value, name)
    if isinstance(quality_policy, dict):
        quality_policy = _snapshot_quality_policy(quality_policy)
    rows = tuple(islice(records, 100_001))
    assessment = (
        evaluate_temporal_quality_policy(rows, quality_policy)
        if quality_policy is not None
        else None
    )
    if assessment is not None and assessment["status"] == "rejected":
        raise QualityPolicyError(assessment)
    report = decision_research(
        rows,
        series,
        decisions,
        test_size=test_size,
        gap=gap,
        validation_size=validation_size,
        validation_gap=validation_gap,
    )
    partitions = (
        ("train", "validation_gap", "validation", "gap", "test")
        if validation_size
        else ("train", "gap", "test")
    )
    # Purging excludes labels from fitting, not their historical feature means.
    rolling_history = (
        {name: report[name] for name in partitions}
        if causal_window is not None and label_ends is not None
        else None
    )
    if label_ends is not None:
        steps = (
            report["train"]
            + report.get("validation_gap", [])
            + report.get("validation", [])
            + report["gap"]
            + report["test"]
        )
        times = [datetime.fromisoformat(step["decision_at"]) for step in steps]
        ends = tuple(islice(label_ends, 101))
        if validation_size:
            train_size = len(report["train"])
            fold = walk_forward_folds(
                times,
                ends,
                train_size=train_size,
                test_size=validation_size,
                gap=validation_gap,
                step_size=len(times),
            )["folds"][0]
            validation_start = train_size + validation_gap
            validation_fold = walk_forward_folds(
                times[validation_start:],
                ends[validation_start:],
                train_size=validation_size,
                test_size=test_size,
                gap=gap,
                step_size=len(times),
            )["folds"][0]
            validation_purged = set(validation_fold["purged"])
            report["purged_validation"] = [
                step for step in report["validation"] if step["decision_at"] in validation_purged
            ]
            report["validation"] = [
                step
                for step in report["validation"]
                if step["decision_at"] not in validation_purged
            ]
        else:
            fold = walk_forward_folds(
                times, ends, train_size=len(report["train"]), test_size=test_size, gap=gap
            )["folds"][0]
        purged = set(fold["purged"])
        report["purged"] = [step for step in report["train"] if step["decision_at"] in purged]
        report["train"] = [step for step in report["train"] if step["decision_at"] not in purged]
        report["warnings"] = [
            "row-count gap alone does not purge label horizons or fitted transforms"
            if warning == _ROW_GAP_WARNING
            else warning
            for warning in report["warnings"]
        ]

    report["manifest"] = {
        "study_kind": study_kind,
        "hypothesis": hypothesis,
        "unit": unit,
        "test_size": test_size,
        "gap": gap,
        "package_version": version("vietquant"),
    }
    if label_ends is not None:
        report["manifest"]["label_ends"] = [
            _require_aware_datetime(end, "label_end").isoformat() for end in ends
        ]
        report["manifest"]["label_end_inclusive"] = True
    if validation_size:
        report["manifest"].update(
            {"validation_size": validation_size, "validation_gap": validation_gap}
        )
    report["quality"] = assessment["quality"] if assessment is not None else temporal_quality(rows)
    if assessment is not None:
        report["quality_policy"] = {
            key: value for key, value in assessment.items() if key != "quality"
        }
    report["summaries"] = {}
    try:
        with localcontext(Context(prec=34, rounding=ROUND_HALF_EVEN)) as arithmetic:
            arithmetic.traps[Underflow] = True
            for partition in partitions:
                result = []
                source = (
                    rolling_history[partition] if rolling_history is not None else report[partition]
                )
                for step in source:
                    values = [Decimal(item["value"]) for item in step["observations"]]
                    mean = sum(values, Decimal(0)) / Decimal(len(values)) if values else None
                    if mean is not None and not mean.is_finite():
                        raise ValueError("values exceed the supported Decimal calculation range")
                    result.append(
                        {
                            "decision_at": step["decision_at"],
                            "count": len(values),
                            "mean": str(mean) if mean is not None else None,
                        }
                    )
                report["summaries"][partition] = result
            if causal_window is not None:
                if sum(len(report["summaries"][name]) for name in partitions) <= causal_window:
                    raise ValueError("causal_window needs at least one decision after its history")
                report["manifest"]["causal_window"] = causal_window
                report["causal_normalization"] = _causal_rolling_mean(
                    report["summaries"], partitions, causal_window
                )
                if rolling_history is not None:
                    for partition in partitions:
                        retained = {step["decision_at"] for step in report[partition]}
                        report["summaries"][partition] = [
                            step
                            for step in report["summaries"][partition]
                            if step["decision_at"] in retained
                        ]
                        values = report["causal_normalization"]["values"][partition]
                        report["causal_normalization"]["values"][partition] = [
                            step for step in values if step["decision_at"] in retained
                        ]
            if normalize_mean:
                summaries = report["summaries"]
                train = summaries["train"]
                if len(train) < 2:
                    raise ValueError("normalization needs at least two train decisions")
                if any(
                    step["mean"] is None
                    for partition in partitions
                    for step in summaries[partition]
                ):
                    raise ValueError("normalization requires a mean at each decision")
                train_values = [Decimal(step["mean"]) for step in train]
                mean = sum(train_values, Decimal(0)) / Decimal(len(train_values))
                variance = sum(
                    ((value - mean) ** 2 for value in train_values), Decimal(0)
                ) / Decimal(len(train_values))
                if not variance.is_finite() or variance <= 0:
                    raise ValueError("training means need nonzero finite variance")
                scale = variance.sqrt()
                normalized = {}
                for partition in partitions:
                    result = []
                    for step in summaries[partition]:
                        transformed = (Decimal(step["mean"]) - mean) / scale
                        if not transformed.is_finite():
                            raise ValueError("normalized mean exceeds supported Decimal range")
                        result.append(
                            {"decision_at": step["decision_at"], "value": str(transformed)}
                        )
                    normalized[partition] = result
                report["manifest"]["normalize_mean"] = True
                report["normalization"] = {
                    "feature": "decision_mean",
                    "method": "population_standard_score",
                    "fit_partition": "train",
                    "count": len(train_values),
                    "fit_start": train[0]["decision_at"],
                    "fit_end": train[-1]["decision_at"],
                    "mean": str(mean),
                    "standard_deviation": str(scale),
                    "values": normalized,
                }
    except DecimalException:
        raise ValueError("values exceed the supported Decimal calculation range") from None
    report["warnings"].extend(
        [
            "quality diagnostics inspect the full input; not decision-time features",
            "study kind and hypothesis are caller declarations, not proof of preregistration",
            "means combine observations without checking units or comparability",
        ]
    )
    if unit is None:
        report["warnings"].append("unit is unspecified")
    if normalize_mean:
        report["warnings"].append(
            "normalization fits train decision means only; "
            "it does not correct label or selection leakage"
        )
        report["warnings"].append(
            "normalized training rows use statistics from the entire training partition; "
            "not causal online features"
        )
    if causal_window is not None:
        report["warnings"].extend(
            [
                "causal normalization uses prior decision means, including gaps and earlier test "
                "decisions; it is not a frozen train-only transform",
                "rolling scores do not establish point-in-time validity, comparable units, "
                "label isolation or trading performance",
                "decision means are rounded to 34 digits before rolling; distinct underlying "
                "means may round equal and yield zero variance",
            ]
        )
        if label_ends is not None:
            report["warnings"].append(
                "rolling feature history includes decision means from purged rows; "
                "purged labels are not training or validation examples"
            )
    if label_ends is not None:
        report["warnings"].extend(
            [
                "label horizons are caller assertions; inclusive purge removes overlapping "
                "training labels but does not verify them",
                "purge does not establish feature isolation, prevent selection bias or "
                "ensure test independence",
            ]
        )
        if validation_size:
            report["warnings"].append(
                "validation labels reaching test start are purged; gap labels are not used "
                "for training or validation and their horizons are not purged"
            )
    return report


def walk_forward_folds(
    decisions: Iterable[datetime],
    label_ends: Iterable[datetime],
    *,
    train_size: int,
    test_size: int,
    gap: int = 0,
    step_size: int | None = None,
) -> dict[str, Any]:
    """Create rolling folds and purge training labels overlapping the test start.

    A label is treated conservatively as inclusive [decision_at, label_end].
    Endpoints are caller assertions; no transform fitting or label verification.
    """
    if type(train_size) is not int or train_size < 1:
        raise ValueError("train_size must be a positive integer")
    if type(test_size) is not int or test_size < 1:
        raise ValueError("test_size must be a positive integer")
    if type(gap) is not int or gap < 0:
        raise ValueError("gap must be a nonnegative integer")
    if step_size is None:
        step_size = test_size
    if type(step_size) is not int or step_size < test_size:
        raise ValueError("step_size must be an integer at least as large as test_size")
    times = tuple(_require_aware_datetime(value, "decision") for value in islice(decisions, 101))
    ends = tuple(_require_aware_datetime(value, "label_end") for value in islice(label_ends, 101))
    if not times or len(times) > 100 or len(times) != len(ends):
        raise ValueError("decisions and label_ends must have equal length between 1 and 100")
    if any(left >= right for left, right in zip(times, times[1:], strict=False)):
        raise ValueError("decision times must be strictly increasing")
    if any(end < start for start, end in zip(times, ends, strict=True)):
        raise ValueError("label_end cannot precede its decision time")
    folds = []
    for start in range(0, len(times) - train_size - gap - test_size + 1, step_size):
        test_start = start + train_size + gap
        indices = range(start, start + train_size)
        purged = [index for index in indices if ends[index] >= times[test_start]]
        train = [index for index in indices if ends[index] < times[test_start]]
        if not train:
            raise ValueError("purging leaves a fold with no training decisions")
        folds.append(
            {
                "train": [times[index].isoformat() for index in train],
                "purged": [times[index].isoformat() for index in purged],
                "gap": [
                    times[index].isoformat() for index in range(start + train_size, test_start)
                ],
                "test": [
                    times[index].isoformat() for index in range(test_start, test_start + test_size)
                ],
            }
        )
    if not folds:
        raise ValueError("not enough decisions for one complete fold")
    return {
        "folds": folds,
        "config": {
            "train_size": train_size,
            "test_size": test_size,
            "gap": gap,
            "step_size": step_size,
            "label_end_inclusive": True,
        },
        "warnings": [
            "label horizons and decision availability are caller assertions, not verified",
            "later training windows may include earlier test windows; reserve a final holdout",
            "folds do not fit transforms or prevent feature and model-selection leakage",
        ],
    }
