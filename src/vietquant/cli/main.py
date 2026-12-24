"""``vietquant`` command-line entry point."""

from __future__ import annotations

import json
import platform
import re
import sys
from importlib.metadata import version
from typing import Any

import vietquant
from vietquant.cli.common import _MAX_CLI_INPUT_CHARS
from vietquant.cli.parser import FEED_SIGNAL_COMMANDS, build_parser
from vietquant.cli.research import run_csv_research, run_manifest
from vietquant.cli.store import run_store, run_stream_journal
from vietquant.cli.strategy import run_temporal_strategy
from vietquant.core.identity import _require_valid_unicode
from vietquant.core.jsonio import _load_strict_json
from vietquant.distribution import AGENTS_DISTRIBUTION, AgentsNotInstalled
from vietquant.localtool.dispatch import _walk_forward_request, invoke_local_tool
from vietquant.localtool.session import (
    LocalToolSession,
    _AsciiJsonlWriter,
    _InputWouldBlock,
    run_tool_session,
)
from vietquant.research.decision import _UnsupportedResearchOptions
from vietquant.sim.episode import replay_policy_tape
from vietquant.sim.ledger import simulate_scenario
from vietquant.sim.quote_backtest import (
    cost_sensitivity,
    moving_average_backtest,
    select_backtest,
    walk_forward_backtest,
)
from vietquant.sim.stream import (
    replay_numeric_stream,
    replay_numeric_stream_chunk,
    replay_stream_episode,
)


def environment_info() -> dict[str, Any]:
    """Return non-secret runtime details without accessing the network; the package version
    is ``0+source`` when it runs from a source tree that was never installed."""
    return {
        "package": {"name": "vietquant", "version": vietquant.__version__},
        "agents": {"name": AGENTS_DISTRIBUTION, "version": _agents_version()},
        "python": {
            "implementation": platform.python_implementation(),
            "version": platform.python_version(),
        },
        "system": {"machine": platform.machine(), "os": platform.system()},
    }


def _agents_version() -> str | None:
    """The installed version of the vietquant-agents distribution, or None."""
    from importlib.metadata import PackageNotFoundError

    try:
        return version(AGENTS_DISTRIBUTION)
    except PackageNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    """Run one ``vietquant`` command.

    A command of a layer that is switched off, or one that needs the ``vietquant-agents``
    distribution when that is not installed, prints one line and exits 2.
    """
    from vietquant.layers import LayerOffError

    try:
        return _run(argv)
    except (LayerOffError, AgentsNotInstalled) as exc:
        print(f"vietquant: error: {exc}", file=sys.stderr)
        return 2


def _run(argv: list[str] | None = None) -> int:
    tokens = sys.argv[1:] if argv is None else argv
    args = build_parser(tokens).parse_args(tokens)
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
        return run_temporal_strategy(args)

    if args.command in {"research-run", "store-research-run"}:
        return run_manifest(args)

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
                from vietquant.rl.tabular_q import train_evaluate

                result = train_evaluate(
                    request["train"],
                    request["test"],
                    validation_config=request.get("validation"),
                    **options,
                )
            else:
                from vietquant.rl.tabular_q import train_evaluate_many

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
        return run_stream_journal(args)

    if args.command in {
        "store-init",
        "store-put",
        "store-put-batch",
        "store-backfill",
        "store-show",
        "store-research",
    }:
        return run_store(args)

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
            return run_tool_session(session, sys.stdin.buffer, _AsciiJsonlWriter(sys.stdout.buffer))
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
        from vietquant.cli.lab import run_lab

        return run_lab(args)

    if args.command in {"app", "plugins"}:
        from vietquant.cli.kit import run_kit

        return run_kit(args)

    if args.command == "data":
        from vietquant.cli.data import run_data

        return run_data(args)

    if args.command == "regime":
        from vietquant.cli.regime import run_regime

        return run_regime(args)

    if args.command == "fund":
        from vietquant.cli.fund import run_fund_command

        return run_fund_command(args)

    if args.command == "methods":
        from vietquant.cli.methods import run_methods

        return run_methods(args)

    if args.command == "rl":
        from vietquant.cli.rl import run_rl

        return run_rl(args)

    if args.command == "studio":
        from vietquant.cli.studio import run_studio

        return run_studio(args)

    if args.command == "training":
        from vietquant.cli.training import run_training_command

        return run_training_command(args)

    if args.command == "video":
        from vietquant.cli.video import run_video_command

        return run_video_command(args)

    if args.command == "lake":
        from vietquant.cli.lake import run_lake

        return run_lake(args)

    if args.command == "exp":
        from vietquant.cli.exp import run_exp

        return run_exp(args)

    if args.command == "study":
        from vietquant.cli.study import run_study

        return run_study(args)

    if args.command == "mcp":
        from vietquant.cli.mcp import run_mcp

        return run_mcp(args)

    if args.command == "trapbench":
        from vietquant.cli.trapbench import run_trapbench

        return run_trapbench(args)

    if args.command == "bench":
        from vietquant.cli.bench import run_bench

        return run_bench(args)

    if args.command == "bot":
        from vietquant.cli.bot import run_bot

        return run_bot(args)

    if args.command == "serve":
        from vietquant.cli.serve import run_serve

        return run_serve(args)

    if args.command == "feed" and getattr(args, "feed_command", None) in FEED_SIGNAL_COMMANDS:
        from vietquant.cli.feed import run_feed_command

        return run_feed_command(args)

    if args.command in {"live", "feed"}:
        from vietquant.cli.live import run_live

        return run_live(args)

    if args.command in {"providers", "markets"}:
        from vietquant.cli.catalog import run_catalog

        return run_catalog(args)

    if args.command == "optimize":
        from vietquant.cli.optimize import run_optimize

        return run_optimize(args)

    if args.command == "factor":
        from vietquant.cli.factor import run_factor

        return run_factor(args)

    if args.command == "hft":
        from vietquant.cli.hft import run_hft

        return run_hft(args)

    if args.command == "audit":
        from vietquant.cli.audit import run_audit

        return run_audit(args)

    if args.command == "calibrate":
        from vietquant.cli.calibrate import run_calibrate

        return run_calibrate(args)

    if args.command == "vndata":
        from vietquant.cli.vndata import run_vndata

        return run_vndata(args)

    if args.command == "macro":
        from vietquant.cli.macro import run_macro

        return run_macro(args)

    if args.command == "chart":
        from vietquant.cli.chart import run_chart

        return run_chart(args)

    if args.command == "filings":
        from vietquant.cli.filings import run_filings

        return run_filings(args)

    if args.command in {"ask", "recipes", "quickstart", "research-auto"}:
        from vietquant.cli.ask import run_ask_command

        return run_ask_command(args)

    _extensions = {
        "card": ("card", "run_card_command"),
        "news": ("news", "run_news_command"),
        "agent": ("agent", "run_agent_command"),
        "evalbench": ("evalbench", "run_evalbench_command"),
        "evals": ("evals", "run_evals_command"),
        "layers": ("layers", "run_layers_command"),
        "diag": ("diag", "run_diag_command"),
        "product": ("product", "run_product_command"),
        "publish": ("publish", "run_publish_command"),
        "registry": ("registry", "run_registry_command"),
        "marketplace": ("marketplace", "run_marketplace_command"),
        "learn": ("learn", "run_learn_command"),
    }
    if args.command in _extensions:
        from importlib import import_module

        module, func = _extensions[args.command]
        return getattr(import_module(f"vietquant.cli.{module}"), func)(args)

    if args.command in {"asof", "describe", "split", "replay", "research", "quality"}:
        return run_csv_research(args)

    if args.command == "doctor":
        info = environment_info()
        if args.json:
            print(json.dumps(info, sort_keys=True))
        else:
            print(f"VietQuant {info['package']['version']}")
            print(f"{AGENTS_DISTRIBUTION} {info['agents']['version'] or 'not installed'}")
            print(f"Python {info['python']['version']} ({info['python']['implementation']})")
            print(f"System {info['system']['os']} / {info['system']['machine']}")
        return 0
    raise RuntimeError(f"the parser accepts the command {args.command!r} but nothing runs it")


if __name__ == "__main__":
    raise SystemExit(main())
