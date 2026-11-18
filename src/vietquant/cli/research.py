"""Execute local CSV and content-pinned research commands."""

from __future__ import annotations

import argparse
import io
import json
import sys
from datetime import UTC
from hashlib import sha256

from vietquant.cli.common import _MAX_CLI_INPUT_CHARS, _column_mapping, _load_quality_policy
from vietquant.core.identity import ResourceRef, latest_observations
from vietquant.core.jsonio import _load_strict_json
from vietquant.data.quality import (
    evaluate_temporal_quality_policy,
    temporal_quality,
    temporal_quality_checked,
)
from vietquant.data.store import get_snapshot, get_snapshots
from vietquant.data.temporal import (
    _TEMPORAL_FIELDS,
    CsvInputError,
    _parse_instant,
    load_observations_csv,
    load_temporal_csv,
)
from vietquant.research.decision import (
    _UNSUPPORTED_RESEARCH_OPTIONS_MESSAGE,
    _UnsupportedResearchOptions,
    describe_observations,
    replay_observations,
    research_run,
    split_observations,
)
from vietquant.research.manifest import research_from_manifest


def run_manifest(args: argparse.Namespace) -> int:
    """Run a parsed manifest command, preserving its output and refusal contract."""
    try:
        with args.manifest.open("r", encoding="utf-8-sig") as source:
            manifest_text = source.read(65_537)
        if len(manifest_text) > 65_536:
            raise ValueError("research manifest exceeds character limit")
        request = _load_strict_json(manifest_text)
        if args.command == "research-run":
            if not isinstance(request, dict) or not isinstance(request.get("input"), dict):
                raise ValueError("invalid research manifest")
            if request["input"].get("kind") != "temporal_csv":
                raise ValueError("research-run requires temporal_csv manifest input")
            with args.csv_file.open("rb") as source:
                raw = source.read(8 * 1024 * 1024 + 1)
        else:
            if not isinstance(request, dict) or not isinstance(request.get("input"), dict):
                raise ValueError("invalid research manifest")
            input_spec = request["input"]
            if set(input_spec) == {"kind", "sha256"} and input_spec["kind"] == "temporal_snapshot":
                raw = get_snapshot(args.database, input_spec["sha256"])
            elif (
                set(input_spec) == {"kind", "sha256s"}
                and input_spec["kind"] == "temporal_snapshot_group"
            ):
                raw = get_snapshots(args.database, input_spec["sha256s"])
            else:
                raise ValueError("store-research-run requires a snapshot or snapshot group")
        result = research_from_manifest(request, raw)
    except _UnsupportedResearchOptions:
        print(f"vietquant: error: {_UNSUPPORTED_RESEARCH_OPTIONS_MESSAGE}", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
        print("vietquant: error: invalid or mismatched research manifest", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    return 0


def run_csv_research(args: argparse.Namespace) -> int:
    """Run a parsed local observation command, preserving its CLI contract."""
    try:
        if args.command in {"replay", "research"}:
            cutoffs = [_parse_instant(value) for value in args.at]
        elif args.command != "quality":
            cutoff = _parse_instant(args.at)
        series = ResourceRef(args.kind, args.namespace, args.name, args.version)
        if args.command in {"research", "quality"} and args.input_digest:
            with args.csv_file.open("rb") as source:
                raw = source.read(_MAX_CLI_INPUT_CHARS * 4 + 5)
            if len(raw) > _MAX_CLI_INPUT_CHARS * 4:
                raise CsvInputError("CSV input exceeds the local byte limit")
            digest = sha256(raw).hexdigest()
            text = raw.decode("utf-8-sig")
        else:
            digest = None
            with args.csv_file.open("r", encoding="utf-8-sig", newline="") as source:
                text = source.read(_MAX_CLI_INPUT_CHARS + 1)
        if len(text) > _MAX_CLI_INPUT_CHARS:
            raise CsvInputError("CSV input exceeds the local character limit")
        if args.command in {"research", "quality"}:
            mapping = _column_mapping(args.column)
            temporal = load_temporal_csv(io.StringIO(text, newline=""), series, columns=mapping)
            if args.command == "research":
                result = research_run(
                    temporal,
                    series,
                    cutoffs,
                    test_size=args.test_size,
                    gap=args.gap,
                    validation_size=args.validation_size,
                    validation_gap=args.validation_gap,
                    study_kind=args.study_kind,
                    hypothesis=args.hypothesis,
                    unit=args.unit,
                    normalize_mean=args.normalize_mean,
                    causal_window=args.causal_window,
                    quality_policy=_load_quality_policy(args.quality_policy),
                    label_ends=(
                        [_parse_instant(value) for value in args.label_end]
                        if args.label_end is not None
                        else None
                    ),
                )
            else:
                if (args.min_value is None) != (args.max_value is None):
                    raise ValueError("quality range requires both --min-value and --max-value")
                if args.quality_policy is not None:
                    if args.min_value is not None or args.expect_period is not None:
                        raise ValueError(
                            "quality policy cannot be combined with other quality checks"
                        )
                    result = evaluate_temporal_quality_policy(
                        temporal, _load_quality_policy(args.quality_policy)
                    )
                else:
                    result = (
                        temporal_quality(temporal, expected_periods=args.expect_period)
                        if args.min_value is None
                        else temporal_quality_checked(
                            temporal,
                            minimum=args.min_value,
                            maximum=args.max_value,
                            expected_periods=args.expect_period,
                        )
                    )
            result["input"] = {
                "source": "caller-supplied local CSV",
                "mapping": {name: mapping.get(name, name) for name in _TEMPORAL_FIELDS},
                "sha256": digest,
            }
        elif args.command == "describe":
            observations = load_observations_csv(io.StringIO(text, newline=""))
            result = describe_observations(observations, series, cutoff, unit=args.unit)
        elif args.command == "split":
            observations = load_observations_csv(io.StringIO(text, newline=""))
            result = split_observations(
                observations,
                series,
                cutoff,
                test_size=args.test_size,
                gap=args.gap,
                unit=args.unit,
            )
        elif args.command == "replay":
            observations = load_observations_csv(io.StringIO(text, newline=""))
            result = replay_observations(observations, series, cutoffs)
        else:
            observations = load_observations_csv(io.StringIO(text, newline=""))
            selected = latest_observations(observations, series, cutoff)
    except OSError:
        print("vietquant: error: unable to read local CSV", file=sys.stderr)
        return 2
    except UnicodeError:
        print("vietquant: error: CSV is not valid UTF-8", file=sys.stderr)
        return 2
    except (ValueError, TypeError) as exc:
        print(f"vietquant: error: {exc}", file=sys.stderr)
        return 2
    if args.command == "asof":
        result = {
            "series": series.to_dict(),
            "as_of": cutoff.isoformat(),
            "observations": [
                {
                    "period": observation.period,
                    "revision": observation.revision,
                    "available_at": observation.available_at.astimezone(UTC).isoformat(),
                    "value": str(observation.value),
                }
                for observation in selected
            ],
        }
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    if args.command == "quality" and args.quality_policy is not None:
        return 2 if result["status"] == "rejected" else 0
    return 0
