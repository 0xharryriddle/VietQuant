"""VietQuant's local CLI and experimental research data APIs."""

from __future__ import annotations

import argparse as argparse
import base64 as base64
import csv as csv
import io as io
import json
import platform
import re
import sys
from collections.abc import Callable as Callable
from collections.abc import Iterable as Iterable
from collections.abc import Mapping as Mapping
from dataclasses import dataclass as dataclass
from datetime import UTC as UTC
from datetime import date as date
from datetime import datetime as datetime
from decimal import ROUND_HALF_EVEN as ROUND_HALF_EVEN
from decimal import Context as Context
from decimal import Decimal as Decimal
from decimal import DecimalException as DecimalException
from decimal import Inexact as Inexact
from decimal import InvalidOperation as InvalidOperation
from decimal import Underflow as Underflow
from decimal import localcontext as localcontext
from enum import Enum as Enum
from hashlib import sha256 as sha256
from importlib.metadata import version
from itertools import islice as islice
from pathlib import Path as Path
from typing import Any
from typing import TextIO as TextIO

from vq_backtest import (
    cost_sensitivity,
    moving_average_backtest,
    select_backtest,
    walk_forward_backtest,
)
from vq_cli_common import _MAX_CLI_INPUT_CHARS as _MAX_CLI_INPUT_CHARS
from vq_cli_common import _backtest_options as _backtest_options
from vq_cli_common import _column_mapping as _column_mapping
from vq_cli_common import _load_quality_policy as _load_quality_policy
from vq_cli_common import _read_temporal_inputs as _read_temporal_inputs
from vq_cli_parser import _add_backtest_options as _add_backtest_options
from vq_cli_parser import build_parser as _build_parser
from vq_cli_research import run_csv_research as _run_csv_research
from vq_cli_research import run_manifest as _run_manifest
from vq_cli_store import run_store as _run_store
from vq_cli_store import run_stream_journal as _run_stream_journal
from vq_cli_strategy import run_temporal_strategy as _run_temporal_strategy
from vq_core import Capability as Capability
from vq_core import CapabilityAssessment as CapabilityAssessment
from vq_core import CapabilityFinding as CapabilityFinding
from vq_core import CapabilityStatus as CapabilityStatus
from vq_core import Observation as Observation
from vq_core import ResourceRef as ResourceRef
from vq_core import TemporalObservation as TemporalObservation
from vq_core import _require_aware_datetime as _require_aware_datetime
from vq_core import _require_valid_unicode
from vq_core import assess_capabilities as assess_capabilities
from vq_core import latest_observations as latest_observations
from vq_data import _TEMPORAL_FIELDS as _TEMPORAL_FIELDS
from vq_data import TEMPORAL_ADAPTER_INTERFACE as TEMPORAL_ADAPTER_INTERFACE
from vq_data import AdapterLoadCancelled as AdapterLoadCancelled
from vq_data import AdapterNegotiationError as AdapterNegotiationError
from vq_data import CsvInputError as CsvInputError
from vq_data import NegotiatedTemporalAdapterRegistry as NegotiatedTemporalAdapterRegistry
from vq_data import TemporalAdapterDeclaration as TemporalAdapterDeclaration
from vq_data import TemporalAdapterRegistry as TemporalAdapterRegistry
from vq_data import _parse_instant as _parse_instant
from vq_data import load_observations_csv as load_observations_csv
from vq_data import load_temporal_csv as load_temporal_csv
from vq_json import _load_strict_json
from vq_json import _unique_json_object as _unique_json_object
from vq_json import _validate_json_unicode as _validate_json_unicode
from vq_manifest import research_from_manifest as research_from_manifest
from vq_quality import QualityPolicyError as QualityPolicyError
from vq_quality import evaluate_temporal_quality_policy as evaluate_temporal_quality_policy
from vq_quality import temporal_quality as temporal_quality
from vq_quality import temporal_quality_checked as temporal_quality_checked
from vq_research import _causal_rolling_mean as _causal_rolling_mean
from vq_research import _UnsupportedResearchOptions
from vq_research import decision_research as decision_research
from vq_research import describe_observations as describe_observations
from vq_research import replay_observations as replay_observations
from vq_research import research_run as research_run
from vq_research import split_observations as split_observations
from vq_research import walk_forward_folds as walk_forward_folds
from vq_simulation import (
    replay_numeric_stream,
    replay_numeric_stream_chunk,
    replay_policy_tape,
    replay_stream_episode,
    simulate_scenario,
)
from vq_snapshot import _decode_temporal_snapshot_group as _decode_temporal_snapshot_group
from vq_snapshot import decode_temporal_snapshot as decode_temporal_snapshot
from vq_snapshot import encode_temporal_snapshot as encode_temporal_snapshot
from vq_store import StoreError as StoreError
from vq_store import create_store as create_store
from vq_store import get_snapshot as get_snapshot
from vq_store import get_snapshots as get_snapshots
from vq_store import put_snapshot as put_snapshot
from vq_store import put_snapshots as put_snapshots
from vq_store import snapshot_presence as snapshot_presence
from vq_stream_journal import StreamJournalError as StreamJournalError
from vq_stream_journal import append_stream_journal as append_stream_journal
from vq_stream_journal import create_stream_journal as create_stream_journal
from vq_stream_journal import get_stream_journal_chunk as get_stream_journal_chunk
from vq_stream_journal import inspect_stream_journal as inspect_stream_journal
from vq_temporal_backtest import backtest_temporal_observations as backtest_temporal_observations
from vq_temporal_backtest import select_temporal_backtest as select_temporal_backtest
from vq_temporal_backtest import walk_forward_temporal_backtest as walk_forward_temporal_backtest
from vq_temporal_store import store_temporal_backfill as store_temporal_backfill
from vq_temporal_store import store_temporal_batch as store_temporal_batch
from vq_tool import _walk_forward_request
from vq_tool import invoke_local_tool as invoke_local_tool
from vq_tool_session import LocalToolSession as LocalToolSession
from vq_tool_session import _AsciiJsonlWriter, _InputWouldBlock
from vq_tool_session import run_tool_session as _run_tool_session


def environment_info() -> dict[str, Any]:
    """Return non-secret runtime details without accessing the network."""
    return {
        "package": {"name": "vietquant", "version": version("vietquant")},
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
        },
        "system": {"machine": platform.machine(), "os": platform.system()},
    }


def main(argv: list[str] | None = None) -> int:
    """Inspect runtime or query caller-supplied local observations."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        for value in vars(args).values():
            if isinstance(value, str):
                _require_valid_unicode(value, "argument")
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, str):
                        _require_valid_unicode(item, "argument")
    except ValueError:
        print("vietquant: error: argument contains invalid Unicode", file=sys.stderr)
        return 2

    if args.command in {
        "backtest-csv",
        "store-backtest",
        "select-csv",
        "store-select",
        "walk-forward-csv",
        "store-walk-forward",
    }:
        return _run_temporal_strategy(args)

    if args.command in {"research-run", "store-research-run"}:
        return _run_manifest(args)

    if args.command == "train-q":
        try:
            with args.scenario_file.open("r", encoding="utf-8-sig") as source:
                text = source.read(_MAX_CLI_INPUT_CHARS + 1)
            if len(text) > _MAX_CLI_INPUT_CHARS:
                raise ValueError("request too large")
            request = _load_strict_json(text)
            if not isinstance(request, dict):
                raise ValueError("training request must be an object")
            required = {"train", "test"}
            optional = {"episodes", "seed", "epsilon", "alpha", "gamma", "validation"}
            if not required <= set(request) or set(request) - required - optional:
                raise ValueError("invalid training request fields")
            if "validation" in request and not isinstance(request["validation"], dict):
                raise ValueError("validation must be an object when supplied")
            options = {key: request[key] for key in optional - {"validation"} if key in request}
            if args.seeds is None:
                from vq_training import train_evaluate

                result = train_evaluate(
                    request["train"],
                    request["test"],
                    validation_config=request.get("validation"),
                    **options,
                )
            else:
                from vq_training import train_evaluate_many

                if "seed" in options and (
                    type(options["seed"]) is not int or not 0 <= options["seed"] < 2**32
                ):
                    raise ValueError("scenario seed must be a valid 32-bit nonnegative integer")
                seeds = args.seeds.split(",")
                if any(re.fullmatch(r"(?:0|[1-9][0-9]{0,9})", seed) is None for seed in seeds):
                    raise ValueError("seeds must be comma-separated canonical integers")
                options.pop("seed", None)
                result = train_evaluate_many(
                    request["train"],
                    request["test"],
                    validation_config=request.get("validation"),
                    seeds=[int(seed) for seed in seeds],
                    **options,
                )
        except (OSError, ValueError, TypeError, UnicodeError, RecursionError):
            print("vietquant: error: invalid or unsupported training request", file=sys.stderr)
            return 2
        except ModuleNotFoundError as exc:
            if exc.name not in {"gymnasium", "numpy"}:
                raise
            print("vietquant: error: install the optional rl extra", file=sys.stderr)
            return 2
        print(json.dumps(result, ensure_ascii=True, sort_keys=True))
        return 0

    if args.command in {
        "stream-journal-init",
        "stream-journal-append",
        "stream-journal-show",
        "stream-journal-get",
    }:
        return _run_stream_journal(args)

    if args.command in {
        "store-init",
        "store-put",
        "store-put-batch",
        "store-backfill",
        "store-show",
        "store-research",
    }:
        return _run_store(args)

    if args.command == "tool-session":
        try:
            session = LocalToolSession(
                args.allow,
                max_attempts=args.max_attempts,
                max_request_chars=args.max_request_chars,
                max_response_chars=args.max_response_chars,
            )
        except (ValueError, TypeError):
            print("vietquant: error: invalid tool-session policy", file=sys.stderr)
            return 2
        try:
            return _run_tool_session(
                session, sys.stdin.buffer, _AsciiJsonlWriter(sys.stdout.buffer)
            )
        except _InputWouldBlock:
            print("vietquant: error: tool-session input would block", file=sys.stderr)
            return 2

    if args.command == "tool":
        try:
            text = sys.stdin.read(_MAX_CLI_INPUT_CHARS + 1)
            if len(text) > _MAX_CLI_INPUT_CHARS:
                raise ValueError("request too large")
            request = _load_strict_json(text)
            result = invoke_local_tool(request)
        except _UnsupportedResearchOptions:
            print(json.dumps({"ok": False, "error": {"code": "unsupported_research_options"}}))
            return 2
        except (ValueError, TypeError, RecursionError, UnicodeError):
            print(json.dumps({"ok": False, "error": {"code": "invalid_or_unsupported_request"}}))
            return 2
        print(json.dumps({"ok": True, "result": result}, ensure_ascii=True, sort_keys=True))
        return 0

    if args.command in {
        "backtest",
        "select-backtest",
        "walk-forward",
        "sensitivity",
        "simulate",
        "stream-replay",
        "stream-chunk",
        "stream-episode",
        "episode",
        "folds",
    }:
        try:
            with args.scenario_file.open("r", encoding="utf-8-sig") as source:
                text = source.read(_MAX_CLI_INPUT_CHARS + 1)
            if len(text) > _MAX_CLI_INPUT_CHARS:
                raise ValueError("scenario exceeds the local character limit")
            scenario = _load_strict_json(text)
            handlers = {
                "backtest": moving_average_backtest,
                "select-backtest": select_backtest,
                "walk-forward": walk_forward_backtest,
                "simulate": simulate_scenario,
                "stream-replay": replay_numeric_stream,
                "stream-chunk": replay_numeric_stream_chunk,
                "stream-episode": replay_stream_episode,
                "episode": replay_policy_tape,
                "folds": _walk_forward_request,
            }
            if args.command == "sensitivity":
                costs = []
                for item in args.cost:
                    fee, separator, slippage = item.partition(":")
                    if not separator or ":" in slippage:
                        raise ValueError("cost must be FEE:SLIPPAGE")
                    costs.append({"fee": fee, "slippage": slippage})
                report = cost_sensitivity({"scenario": scenario, "costs": costs})
            else:
                report = handlers[args.command](scenario)
        except OSError:
            print("vietquant: error: unable to read local scenario", file=sys.stderr)
            return 2
        except UnicodeError:
            print("vietquant: error: scenario is not valid UTF-8", file=sys.stderr)
            return 2
        except json.JSONDecodeError:
            print("vietquant: error: invalid JSON scenario", file=sys.stderr)
            return 2
        except (ValueError, RecursionError):
            print("vietquant: error: invalid or unsupported scenario", file=sys.stderr)
            return 2
        print(json.dumps(report, ensure_ascii=True, sort_keys=True))
        return 0

    if args.command == "lab":
        from vq_cli_lab import run_lab

        return run_lab(args)

    if args.command in {"asof", "describe", "split", "replay", "research", "quality"}:
        return _run_csv_research(args)

    info = environment_info()
    if args.json:
        print(json.dumps(info, sort_keys=True))
    else:
        print(f"VietQuant {info['package']['version']}")
        print(f"Python {info['python']['version']} ({info['python']['implementation']})")
        print(f"System {info['system']['os']} / {info['system']['machine']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
