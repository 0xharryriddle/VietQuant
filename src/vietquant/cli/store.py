"""Execute opt-in local snapshot storage and research commands."""

from __future__ import annotations

import argparse
import json
import sys

from vietquant.cli.common import (
    _MAX_CLI_INPUT_CHARS,
    _column_mapping,
    _load_quality_policy,
    _read_temporal_inputs,
)
from vietquant.core.identity import ResourceRef
from vietquant.core.jsonio import _load_strict_json
from vietquant.data.snapshot import decode_temporal_snapshot, encode_temporal_snapshot
from vietquant.data.store import StoreError, create_store, get_snapshot, put_snapshot
from vietquant.data.temporal import _parse_instant
from vietquant.data.temporal_store import store_temporal_backfill, store_temporal_batch
from vietquant.research.decision import (
    _UNSUPPORTED_RESEARCH_OPTIONS_MESSAGE,
    _UnsupportedResearchOptions,
    research_run,
)


def run_stream_journal(args: argparse.Namespace) -> int:
    """Run opt-in offline journal operations without exposing local error details."""
    from vietquant.data.stream_journal import (
        append_stream_journal,
        create_stream_journal,
        get_stream_journal_chunk,
        inspect_stream_journal,
    )

    try:
        if args.command == "stream-journal-init":
            create_stream_journal(args.database, retain_local=args.retain_local)
            result = {"created": True, "warnings": ["local storage is unencrypted"]}
        elif args.command == "stream-journal-append":
            if not args.retain_local:
                raise ValueError("explicit local retention intent is required")
            with args.scenario_file.open("r", encoding="utf-8-sig") as source:
                text = source.read(_MAX_CLI_INPUT_CHARS + 1)
            if len(text) > _MAX_CLI_INPUT_CHARS:
                raise ValueError("request too large")
            result = append_stream_journal(
                args.database, args.chunk_id, _load_strict_json(text), retain_local=True
            )
        elif args.command == "stream-journal-show":
            result = inspect_stream_journal(args.database)
        elif args.command == "stream-journal-get":
            result = get_stream_journal_chunk(args.database, args.chunk_id)
        else:
            raise ValueError("unknown stream journal command")
    except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
        print("vietquant: error: local stream journal operation refused", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    return 0


def run_store(args: argparse.Namespace) -> int:
    """Run a parsed storage command, preserving its CLI output and refusal contract."""
    try:
        if args.command == "store-init":
            create_store(args.database, retain_local=args.retain_local)
            result = {"created": True, "warnings": ["local storage is unencrypted"]}
        elif args.command == "store-put":
            if not args.retain_local:
                raise StoreError("explicit local retention intent is required")
            mapping = _column_mapping(args.column)
            series = ResourceRef(args.kind, args.namespace, args.name, args.version)
            with args.csv_file.open("rb") as source:
                raw = source.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise ValueError("snapshot exceeds byte limit")
            payload, quality = encode_temporal_snapshot(
                raw, series, mapping, quality_policy=_load_quality_policy(args.quality_policy)
            )
            result = put_snapshot(args.database, payload, retain_local=True)
            result["quality"] = quality
            result["warnings"] = ["local storage is unencrypted", "digest may reveal equality"]
        elif args.command == "store-put-batch":
            if not args.retain_local:
                raise StoreError("explicit local retention intent is required")
            if not 1 <= len(args.csv_files) <= 16:
                raise ValueError("batch must contain 1 to 16 files")
            mapping = _column_mapping(args.column)
            series = ResourceRef(args.kind, args.namespace, args.name, args.version)
            policy = _load_quality_policy(args.quality_policy)
            raw_inputs = _read_temporal_inputs(args.csv_files, max_files=16)
            items = store_temporal_batch(
                args.database,
                raw_inputs,
                series,
                mapping,
                retain_local=True,
                quality_policy=policy,
            )
            result = {
                "items": items,
                "warnings": [
                    "local storage is unencrypted",
                    "digests may reveal equality",
                    "separate snapshots are not a merged or checkpointed backfill",
                ],
            }
        elif args.command == "store-backfill":
            with args.manifest.open("rb") as source:
                manifest_bytes = source.read(65_537)
            if len(manifest_bytes) > 65_536:
                raise ValueError("backfill manifest exceeds 65536 bytes")
            manifest = _load_strict_json(manifest_bytes)
            raw_inputs = _read_temporal_inputs(args.csv_files, max_files=32)
            result = store_temporal_backfill(
                args.database,
                manifest,
                raw_inputs,
                retain_local=args.retain_local,
                inspect_only=args.inspect,
            )
        else:
            payload = get_snapshot(args.database, args.snapshot_id)
            series, mapping, raw, rows = decode_temporal_snapshot(payload)
            if args.command == "store-show":
                result = {
                    "snapshot_id": args.snapshot_id,
                    "series": series.to_dict(),
                    "mapping": mapping,
                    "csv": raw.decode("utf-8-sig"),
                    "warnings": ["snapshot may contain sensitive caller data"],
                }
            else:
                result = research_run(
                    rows,
                    series,
                    [_parse_instant(value) for value in args.at],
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
                result["input"] = {
                    "source": "caller-supplied local snapshot",
                    "snapshot_id": args.snapshot_id,
                    "mapping": mapping,
                }
    except _UnsupportedResearchOptions:
        print(f"vietquant: error: {_UNSUPPORTED_RESEARCH_OPTIONS_MESSAGE}", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
        print("vietquant: error: local snapshot operation refused", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    return 0
