"""Execute temporal CSV and stored-snapshot strategy commands locally."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from typing import Any

from vietquant.cli.common import _MAX_CLI_INPUT_CHARS, _backtest_options, _column_mapping
from vietquant.core.identity import ResourceRef
from vietquant.core.jsonio import _load_strict_json
from vietquant.data.snapshot import (
    _GROUP_STRATEGY_WARNING,
    _decode_temporal_snapshot_group,
    decode_temporal_snapshot,
)
from vietquant.data.store import get_snapshot, get_snapshots
from vietquant.data.temporal import (
    _TEMPORAL_FIELDS,
    CsvInputError,
    _parse_instant,
    load_temporal_csv,
)
from vietquant.sim.temporal_backtest import (
    backtest_temporal_observations,
    select_temporal_backtest,
    walk_forward_temporal_backtest,
)


def run_temporal_strategy(args: argparse.Namespace) -> int:
    """Run a parsed strategy command and retain its CLI error/output contract."""
    try:
        profile = None
        if args.profile is not None:
            with args.profile.open("r", encoding="utf-8-sig") as source:
                profile_text = source.read(_MAX_CLI_INPUT_CHARS + 1)
            if len(profile_text) > _MAX_CLI_INPUT_CHARS:
                raise ValueError("profile exceeds the local character limit")
            profile = _load_strict_json(profile_text)
            if not isinstance(profile, dict):
                raise ValueError("profile must be a JSON object")
        if args.command in {"backtest-csv", "select-csv", "walk-forward-csv"}:
            series = ResourceRef(args.kind, args.namespace, args.name, args.version)
            mapping = _column_mapping(args.column)
            with args.csv_file.open("r", encoding="utf-8-sig", newline="") as source:
                text = source.read(_MAX_CLI_INPUT_CHARS + 1)
            if len(text) > _MAX_CLI_INPUT_CHARS:
                raise CsvInputError("CSV input exceeds the local character limit")
            rows = load_temporal_csv(io.StringIO(text, newline=""), series, columns=mapping)
            source_info: dict[str, Any] = {"source": "caller-supplied local CSV"}
        else:
            if args.also_snapshot:
                snapshot_ids = [args.snapshot_id, *args.also_snapshot]
                payloads = get_snapshots(args.database, snapshot_ids)
                series, mapping, rows = _decode_temporal_snapshot_group(payloads)
                source_info = {
                    "source": "caller-supplied local snapshot group",
                    "snapshot_ids": snapshot_ids,
                }
            else:
                payload = get_snapshot(args.database, args.snapshot_id)
                series, mapping, _, rows = decode_temporal_snapshot(payload)
                source_info = {
                    "source": "caller-supplied local snapshot",
                    "snapshot_id": args.snapshot_id,
                }
        options = _backtest_options(args)
        if args.command in {
            "select-csv",
            "store-select",
            "walk-forward-csv",
            "store-walk-forward",
        }:
            if len(args.candidate) > 32:
                raise ValueError("at most 32 candidates are supported")
            candidates = []
            for value in args.candidate:
                if re.fullmatch(r"[0-9]+:[0-9]+", value) is None:
                    raise ValueError("each candidate must be FAST:SLOW")
                fast, slow = value.split(":")
                candidates.append({"fast_window": int(fast), "slow_window": int(slow)})
            rolling = args.command in {"walk-forward-csv", "store-walk-forward"}
            operation = walk_forward_temporal_backtest if rolling else select_temporal_backtest
            rolling_options = (
                {
                    "train_size": args.train_size,
                    "holdout_size": args.holdout_size,
                    "step_size": args.step_size,
                }
                if rolling
                else {}
            )
            report = operation(
                rows,
                series,
                [_parse_instant(value) for value in args.at],
                candidates=candidates,
                test_size=args.test_size,
                gap=args.gap,
                profile=profile,
                **rolling_options,
                **options,
            )
        else:
            report = backtest_temporal_observations(
                rows,
                series,
                [_parse_instant(value) for value in args.at],
                fast_window=args.fast_window,
                slow_window=args.slow_window,
                profile=profile,
                **options,
            )
        report["input"].update(source_info)
        if (
            args.command in {"store-backtest", "store-select", "store-walk-forward"}
            and args.also_snapshot
        ):
            report["warnings"].append(_GROUP_STRATEGY_WARNING)
        report["input"]["mapping"] = {name: mapping.get(name, name) for name in _TEMPORAL_FIELDS}
    except OSError:
        print("vietquant: error: unable to read input", file=sys.stderr)
        return 2
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        print(f"vietquant: error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=True, sort_keys=True))
    return 0
