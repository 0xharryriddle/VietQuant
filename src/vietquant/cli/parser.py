"""The ``vietquant`` argument parser, with command modules imported only when selected."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import NamedTuple

import vietquant
from vietquant.distribution import (
    AGENTS_CLI_MODULES,
    AGENTS_DISTRIBUTION,
    AgentsNotInstalled,
    agents_message,
    is_installed,
)


class _Command(NamedTuple):
    """Where a command is defined, and the text ``vietquant --help`` shows for it."""

    module: str  # under ``vietquant.cli``
    function: str  # ``function(commands)`` registers the command on the sub-parsers action
    help: str | None


# Every command defined in a module of ``vietquant.cli``, in the order ``--help`` lists them:
# the main commands first, before the commands that ``build_parser`` defines itself.
# tests/test_cli_lazy.py checks the table against the fully built parser.  A function that
# registers several commands appears once per command, in the order it registers them.
_COMMANDS: dict[str, _Command] = {
    "lab": _Command("lab", "add_lab_parser", "multi-asset backtests, order books and dashboards"),
    "live": _Command(
        "live", "add_live_parser", "run strategies on the event runtime: backtest, paper or live"
    ),
    "data": _Command(
        "data",
        "add_data_parser",
        "inspect, convert, resample and query bar data (CSV, Parquet, DuckDB)",
    ),
    "ask": _Command(
        "ask",
        "add_ask_parsers",
        "ask a research question (Vietnamese or English) and get a Research Card",
    ),
    "recipes": _Command("ask", "add_ask_parsers", "classic research questions that run in seconds"),
    "quickstart": _Command(
        "ask",
        "add_ask_parsers",
        "run one recipe on synthetic data and write the card (HTML, JSON, MD)",
    ),
    "research-auto": _Command(
        "ask", "add_ask_parsers", "try related hypotheses under one study and one trial budget"
    ),
    "card": _Command(
        "card", "add_card_parser", "show, verify, check, render or reproduce a Research Card"
    ),
    "trapbench": _Command(
        "trapbench",
        "add_trapbench_parser",
        "Trap Bench: is the reported result realistic when the researcher walks into a trap?",
    ),
    "providers": _Command(
        "catalog", "add_catalog_parsers", "list data and broker providers, or describe one"
    ),
    "markets": _Command("catalog", "add_catalog_parsers", "list market profiles, or describe one"),
    "regime": _Command(
        "regime", "add_regime_parser", "classify market regimes and run the one-config regime study"
    ),
    "rl": _Command(
        "rl",
        "add_rl_parser",
        "reinforcement-learning environments: list, check, run and evaluate agents",
    ),
    "fund": _Command(
        "fund",
        "add_fund_parser",
        "simulate a hedge fund: pods, platform, fees, investors, risk (synthetic data)",
    ),
    "training": _Command(
        "training",
        "add_training_parser",
        "LLM training data: verified tasks, preferences, tool use, pre-training corpus",
    ),
    "video": _Command(
        "video",
        "add_video_parser",
        "make a finance/quant video editing kit from a JSON brief (frames, captions)",
    ),
    "app": _Command("kit", "add_kit_parsers", "open the local VietQuant app on 127.0.0.1"),
    "plugins": _Command("kit", "add_kit_parsers", "list strategies, models and data plugins"),
    "feed": _Command(
        "live", "add_feed_parser", "record or tail a market-data provider's live stream"
    ),
    "layers": _Command(
        "layers",
        "add_layers_parser",
        "the layer stack: slots, components, import rules, what is switched off",
    ),
    "diag": _Command(
        "diag", "add_diag_parser", "timings, counters and errors per layer and component"
    ),
    "methods": _Command(
        "methods",
        "add_methods_parser",
        "conformal VaR, forecast tests, factor tests, learned portfolios, rough vol",
    ),
    "studio": _Command(
        "studio",
        "add_studio_parser",
        "VN market datasets and publishable reports (threads, articles, charts)",
    ),
    "lake": _Command(
        "lake",
        "add_lake_parser",
        "local Parquet data lake: info, ingest, declare-closed, query, compact, export",
    ),
    "exp": _Command(
        "exp",
        "add_exp_parser",
        "experiment registry: list, show, compare, reproduce and remove runs",
    ),
    "study": _Command(
        "study",
        "add_study_parser",
        "search accounting: count trials, deflate significance, seal a lockbox",
    ),
    "mcp": _Command(
        "mcp",
        "add_mcp_parser",
        "MCP server for AI agents: every backtest counted in a study, lockbox sealed",
    ),
    "bench": _Command(
        "bench",
        "add_bench_parser",
        "benchmark the engines (event, vectorised, sweep, book, RL, runtime)",
    ),
    "serve": _Command(
        "serve", "add_serve_parser", "run the API server (REST + WebSocket, bearer tokens)"
    ),
    "bot": _Command(
        "bot", "add_bot_parser", "chat bot (Telegram) that runs and watches sessions and research"
    ),
    "optimize": _Command(
        "optimize",
        "add_optimize_parser",
        "search strategy parameters or run a walk-forward optimisation",
    ),
    "factor": _Command(
        "factor",
        "add_factor_parser",
        "evaluate a Qlib-style expression or mine factors into a study",
    ),
    "hft": _Command(
        "hft", "add_hft_parser", "tick/L2/L3 backtests with queue, latency and exchange fill models"
    ),
    "audit": _Command(
        "audit",
        "add_audit_parser",
        "audit a strategy config for look-ahead bias and warm-up dependence",
    ),
    "calibrate": _Command(
        "calibrate",
        "add_calibrate_parser",
        "fit execution-model coefficients from a run's own fills",
    ),
    "vndata": _Command(
        "vndata",
        "add_vndata_parser",
        "Vietnam reference and flow tables (SSI, DNSE), snapshots, citations",
    ),
    "macro": _Command(
        "macro",
        "add_macro_parser",
        "world macro and micro data: providers, point-in-time store, regions, panels",
    ),
    "chart": _Command(
        "chart",
        "add_chart_parser",
        "render PNG/SVG charts from CSV, macro series, lab payloads or JSON data",
    ),
    "filings": _Command(
        "filings", "add_filings_parser", "company filings, point in time: SEC EDGAR, EDINET, ESEF"
    ),
    "news": _Command(
        "news",
        "add_news_parser",
        "point-in-time news store, ingest, event studies and video briefs",
    ),
    "agent": _Command(
        "agent",
        "add_agent_parser",
        "playbooks (skills) for AI coding assistants: list, show, install, MCP config",
    ),
    "evalbench": _Command(
        "evalbench",
        "add_evalbench_parser",
        "evaluation benchmark for AI assistants (quant, methods, traps, VN rules)",
    ),
    "evals": _Command(
        "evals",
        "add_evals_parser",
        "LLM evaluation suite for quant, finance and business (post-training)",
    ),
    "product": _Command(
        "product",
        "add_product_parser",
        "turn a Research Card into a thread, article, video brief, paper config or pitch",
    ),
    "publish": _Command(
        "publish",
        "add_publish_parser",
        "publish a dataset or model folder to the Hugging Face Hub (dry run by default)",
    ),
    "registry": _Command(
        "registry",
        "add_registry_parser",
        "a git-hostable registry of verified Research Cards, with a static site",
    ),
    "marketplace": _Command(
        "marketplace",
        "add_marketplace_parser",
        "index of third-party plugin packages: verify hashes and signatures, plan installs",
    ),
    "learn": _Command(
        "learn",
        "add_learn_parser",
        "course: eighteen lessons on quant research, market making and Vietnamese markets",
    ),
}
# Commands that a second function adds subcommands to once the first has created them.
_EXTENSIONS: dict[str, _Command] = {"feed": _Command("feed", "add_feed_parser", None)}
# The subcommands of ``feed`` that the signal feed adds (``cli/feed.py``, vietquant-agents);
# ``feed record`` and ``feed tail`` are core.
FEED_SIGNAL_COMMANDS = ("init", "publish", "close", "sign", "verify", "track", "show")


def selected_command(argv: Sequence[str]) -> str | None:
    """The command name in ``argv``: the first argument that is not an option."""
    return next((arg for arg in argv if not arg.startswith("-")), None)


def _missing(entry: _Command) -> bool:
    """Whether the command's module belongs to vietquant-agents and that is not installed."""
    return entry.module in AGENTS_CLI_MODULES and not is_installed(f"vietquant.cli.{entry.module}")


def _marked(help_text: str | None) -> str | None:
    """The help of a command that needs vietquant-agents, which is not installed."""
    note = f"[needs {AGENTS_DISTRIBUTION}]"
    return note if help_text is None else f"{help_text} {note}"


def _add_lazy_commands(commands: argparse._SubParsersAction, argv: Sequence[str] | None) -> None:
    """Add the commands of ``_COMMANDS``: all of them, or the selected one plus name-only stubs.

    A command of vietquant-agents that is not installed is a name-only stub marked as such, and
    selecting it raises :class:`~vietquant.distribution.AgentsNotInstalled`.
    """
    chosen: set[str] = set()
    selected = None if argv is None else selected_command(argv)
    if argv is None:
        chosen = set(_COMMANDS)
    elif selected in _COMMANDS:
        entry = _COMMANDS[selected]
        if _missing(entry):
            raise AgentsNotInstalled(
                agents_message(f"the {selected!r} command"), name=f"vietquant.cli.{entry.module}"
            )
        chosen = {name for name, other in _COMMANDS.items() if other[:2] == entry[:2]}
    done: set[tuple[str, str]] = set()
    for name, entry in _COMMANDS.items():
        if name not in chosen or _missing(entry):
            commands.add_parser(name, help=_marked(entry.help) if _missing(entry) else entry.help)
        elif entry[:2] not in done:
            done.add(entry[:2])
            getattr(import_module(f"vietquant.cli.{entry.module}"), entry.function)(commands)
    for name, entry in _EXTENSIONS.items():
        if name not in chosen:
            continue
        if _missing(entry):
            _add_signal_stubs(commands, name, argv)
        else:
            getattr(import_module(f"vietquant.cli.{entry.module}"), entry.function)(commands)


def _add_signal_stubs(
    commands: argparse._SubParsersAction, name: str, argv: Sequence[str] | None
) -> None:
    """List the signal-feed subcommands on ``feed`` by name; running one needs vietquant-agents."""
    words = [arg for arg in argv or () if not arg.startswith("-")]
    if len(words) > 1 and words[0] == name and words[1] in FEED_SIGNAL_COMMANDS:
        raise AgentsNotInstalled(
            agents_message(f"'vietquant {name} {words[1]}'"), name="vietquant.cli.feed"
        )
    actions = next(
        a for a in commands.choices[name]._actions if isinstance(a, argparse._SubParsersAction)
    )
    for command in FEED_SIGNAL_COMMANDS:
        actions.add_parser(command, help=_marked("signal feed"))


def _add_backtest_options(
    parser: argparse.ArgumentParser, *, selection: bool = False, rolling: bool = False
) -> None:
    """Define shared account inputs and either fixed or candidate window options."""
    parser.add_argument("--at", action="append", required=True, help="decision time; repeat")
    for field in ("initial-cash", "currency", "instrument", "quantity", "fee"):
        parser.add_argument(f"--{field}", required=True)
    if selection:
        parser.add_argument("--candidate", action="append", required=True, metavar="FAST:SLOW")
        parser.add_argument("--test-size", type=int, required=True)
        parser.add_argument("--gap", type=int, default=0)
        if rolling:
            parser.add_argument("--train-size", type=int, required=True)
            parser.add_argument("--holdout-size", type=int, required=True)
            parser.add_argument("--step-size", type=int)
    else:
        parser.add_argument("--fast-window", type=int, required=True)
        parser.add_argument("--slow-window", type=int, required=True)
    parser.add_argument(
        "--slippage", default="0", help="absolute adverse price adjustment per unit"
    )
    parser.add_argument("--profile", type=Path, help="optional caller-declared local JSON profile")


def build_parser(argv: Sequence[str] | None = None) -> argparse.ArgumentParser:
    """Build the local CLI argument parser without opening user-supplied files.

    Without ``argv`` every command is fully defined.  With the arguments about to be parsed, only
    the selected command is imported and fully defined; the others are listed by name and help
    text alone, so ``vietquant --help`` and ``vietquant doctor`` import no command module.
    """
    parser = argparse.ArgumentParser(prog="vietquant")
    parser.add_argument("--version", action="version", version=f"%(prog)s {vietquant.__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    _add_lazy_commands(commands, argv)
    doctor = commands.add_parser("doctor", help="inspect the local Python runtime")
    doctor.add_argument("--json", action="store_true", help="print structured JSON")
    commands.add_parser("tool", help="invoke one local JSON tool request from stdin")
    session = commands.add_parser("tool-session", help="serve bounded local JSON lines")
    session.add_argument("--allow", action="append", required=True, metavar="METHOD")
    session.add_argument("--max-attempts", type=int, required=True)
    session.add_argument("--max-request-chars", type=int, default=16 * 1024 * 1024)
    session.add_argument("--max-response-chars", type=int, default=16 * 1024 * 1024)
    research_manifest = commands.add_parser(
        "research-run", help="run a content-pinned research request from a JSON manifest"
    )
    research_manifest.add_argument("manifest", type=Path, help="caller-supplied research JSON")
    research_manifest.add_argument("csv_file", type=Path, help="exact CSV bytes named by digest")
    store_manifest = commands.add_parser(
        "store-research-run", help="run a content-pinned research manifest from a local snapshot"
    )
    store_manifest.add_argument("database", type=Path, help="existing VietQuant snapshot store")
    store_manifest.add_argument("manifest", type=Path, help="caller-supplied research JSON")
    store_init = commands.add_parser("store-init", help="create a private local snapshot store")
    store_init.add_argument("database", type=Path, help="new SQLite file, not an existing file")
    store_init.add_argument(
        "--retain-local", action="store_true", help="explicit local storage intent"
    )
    store_put = commands.add_parser("store-put", help="snapshot a local temporal CSV")
    store_put.add_argument("database", type=Path, help="existing VietQuant snapshot store")
    store_put.add_argument("csv_file", type=Path, help="caller-supplied local CSV")
    store_put.add_argument(
        "--retain-local", action="store_true", help="explicit local storage intent"
    )
    for field in ("kind", "namespace", "name", "version"):
        store_put.add_argument(f"--{field}", required=True, help=f"exact series {field}")
    store_put.add_argument("--column", action="append", default=[], metavar="FIELD=CSV_COLUMN")
    store_put.add_argument(
        "--quality-policy", type=Path, help="local JSON pre-storage rejection policy"
    )
    store_batch = commands.add_parser(
        "store-put-batch", help="atomically snapshot a bounded batch of local temporal CSVs"
    )
    store_batch.add_argument("database", type=Path, help="existing VietQuant snapshot store")
    store_batch.add_argument("csv_files", type=Path, nargs="+", help="local CSV paths; at most 16")
    store_batch.add_argument("--retain-local", action="store_true", help="explicit storage intent")
    for field in ("kind", "namespace", "name", "version"):
        store_batch.add_argument(f"--{field}", required=True, help=f"exact series {field}")
    store_batch.add_argument("--column", action="append", default=[], metavar="FIELD=CSV_COLUMN")
    store_batch.add_argument("--quality-policy", type=Path, help="local JSON rejection policy")
    backfill = commands.add_parser(
        "store-backfill", help="resume a content-pinned temporal snapshot import"
    )
    backfill.add_argument("database", type=Path, help="existing VietQuant snapshot store")
    backfill.add_argument("manifest", type=Path, help="caller-supplied backfill JSON")
    backfill.add_argument("csv_files", type=Path, nargs="+", help="all CSV files in manifest order")
    backfill_mode = backfill.add_mutually_exclusive_group(required=True)
    backfill_mode.add_argument("--retain-local", action="store_true", help="insert one chunk")
    backfill_mode.add_argument("--inspect", action="store_true", help="inspect without inserting")
    store_show = commands.add_parser("store-show", help="read a verified local snapshot as JSON")
    store_show.add_argument("database", type=Path, help="existing VietQuant snapshot store")
    store_show.add_argument("snapshot_id", help="SHA-256 identifier")
    store_research = commands.add_parser(
        "store-research", help="run decision-time research from a verified local snapshot"
    )
    store_research.add_argument("database", type=Path, help="existing VietQuant snapshot store")
    store_research.add_argument("snapshot_id", help="SHA-256 identifier")
    store_research.add_argument("--at", action="append", required=True, help="decision time")
    store_research.add_argument("--test-size", type=int, required=True)
    store_research.add_argument("--gap", type=int, default=0)
    store_research.add_argument("--validation-size", type=int, default=0)
    store_research.add_argument("--validation-gap", type=int, default=0)
    store_research.add_argument(
        "--study-kind", choices=("exploratory", "confirmatory"), default="exploratory"
    )
    store_research.add_argument("--hypothesis")
    store_research.add_argument("--unit")
    store_research.add_argument("--normalize-mean", action="store_true")
    store_research.add_argument(
        "--causal-window", type=int, help="normalize against preceding decision means"
    )
    store_research.add_argument(
        "--label-end", action="append", help="inclusive label end per decision; repeat in order"
    )
    store_research.add_argument("--quality-policy", type=Path, help="local JSON rejection policy")
    store_backtest = commands.add_parser(
        "store-backtest", help="backtest decision-time prices from a verified snapshot"
    )
    store_backtest.add_argument("database", type=Path, help="existing VietQuant snapshot store")
    store_backtest.add_argument("snapshot_id", help="SHA-256 snapshot identifier")
    store_backtest.add_argument(
        "--also-snapshot",
        action="append",
        default=[],
        metavar="SNAPSHOT_ID",
        help="append a snapshot to an ordered group; repeat",
    )
    _add_backtest_options(store_backtest)
    store_select = commands.add_parser(
        "store-select", help="select windows from a stored temporal snapshot"
    )
    store_select.add_argument("database", type=Path, help="existing VietQuant snapshot store")
    store_select.add_argument("snapshot_id", help="SHA-256 snapshot identifier")
    store_select.add_argument(
        "--also-snapshot",
        action="append",
        default=[],
        metavar="SNAPSHOT_ID",
        help="append a snapshot to an ordered group; repeat",
    )
    _add_backtest_options(store_select, selection=True)
    store_walk = commands.add_parser("store-walk-forward", help="rolling selection from a snapshot")
    store_walk.add_argument("database", type=Path, help="existing VietQuant snapshot store")
    store_walk.add_argument("snapshot_id", help="SHA-256 snapshot identifier")
    store_walk.add_argument(
        "--also-snapshot",
        action="append",
        default=[],
        metavar="SNAPSHOT_ID",
        help="append a snapshot to an ordered group; repeat",
    )
    _add_backtest_options(store_walk, selection=True, rolling=True)
    simulate = commands.add_parser("simulate", help="run a hypothetical fill tape offline")
    simulate.add_argument("scenario_file", type=Path, help="caller-supplied local JSON scenario")
    backtest = commands.add_parser(
        "backtest", help="evaluate a hypothetical moving-average strategy"
    )
    backtest.add_argument("scenario_file", type=Path, help="caller-supplied local JSON quote tape")
    select = commands.add_parser(
        "select-backtest", help="select windows on a training tape and evaluate a later holdout"
    )
    select.add_argument("scenario_file", type=Path, help="local JSON selection request")
    walk = commands.add_parser("walk-forward", help="rolling selection with a separate holdout")
    walk.add_argument("scenario_file", type=Path, help="local JSON walk-forward request")
    sensitivity = commands.add_parser(
        "sensitivity", help="compare caller-selected fee and slippage assumptions"
    )
    sensitivity.add_argument("scenario_file", type=Path, help="local JSON backtest scenario")
    sensitivity.add_argument(
        "--cost",
        action="append",
        required=True,
        metavar="FEE:SLIPPAGE",
        help="cost case as exact nonnegative decimal strings; repeat",
    )
    backtest_csv = commands.add_parser(
        "backtest-csv", help="backtest decision-time prices from a local temporal CSV"
    )
    backtest_csv.add_argument("csv_file", type=Path, help="caller-supplied local CSV")
    for field in ("kind", "namespace", "name", "version"):
        backtest_csv.add_argument(f"--{field}", required=True, help=f"exact series {field}")
    backtest_csv.add_argument("--column", action="append", default=[], metavar="FIELD=CSV_COLUMN")
    _add_backtest_options(backtest_csv)
    select_csv = commands.add_parser(
        "select-csv", help="select windows from a caller-supplied temporal CSV"
    )
    select_csv.add_argument("csv_file", type=Path, help="caller-supplied local CSV")
    for field in ("kind", "namespace", "name", "version"):
        select_csv.add_argument(f"--{field}", required=True, help=f"exact series {field}")
    select_csv.add_argument("--column", action="append", default=[], metavar="FIELD=CSV_COLUMN")
    _add_backtest_options(select_csv, selection=True)
    walk_csv = commands.add_parser("walk-forward-csv", help="rolling selection from a temporal CSV")
    walk_csv.add_argument("csv_file", type=Path, help="caller-supplied local CSV")
    for field in ("kind", "namespace", "name", "version"):
        walk_csv.add_argument(f"--{field}", required=True, help=f"exact series {field}")
    walk_csv.add_argument("--column", action="append", default=[], metavar="FIELD=CSV_COLUMN")
    _add_backtest_options(walk_csv, selection=True, rolling=True)
    stream = commands.add_parser("stream-replay", help="replay a local numeric stream")
    stream.add_argument("scenario_file", type=Path, help="caller-supplied local JSON stream")
    stream_chunk = commands.add_parser(
        "stream-chunk", help="replay a local numeric stream chunk using caller-held state"
    )
    stream_chunk.add_argument("scenario_file", type=Path, help="local stream chunk and checkpoint")
    journal_init = commands.add_parser(
        "stream-journal-init", help="create a private local numeric stream journal"
    )
    journal_init.add_argument("database", type=Path, help="new SQLite file")
    journal_init.add_argument("--retain-local", action="store_true", help="explicit storage intent")
    journal_append = commands.add_parser(
        "stream-journal-append", help="commit or retry one local stream chunk"
    )
    journal_append.add_argument("database", type=Path, help="existing stream journal")
    journal_append.add_argument("chunk_id", help="caller-chosen unique chunk identifier")
    journal_append.add_argument("scenario_file", type=Path, help="local source and events JSON")
    journal_append.add_argument(
        "--retain-local", action="store_true", help="explicit storage intent"
    )
    journal_show = commands.add_parser("stream-journal-show", help="inspect a local stream journal")
    journal_show.add_argument("database", type=Path, help="existing stream journal")
    journal_get = commands.add_parser("stream-journal-get", help="read a committed stream result")
    journal_get.add_argument("database", type=Path, help="existing stream journal")
    journal_get.add_argument("chunk_id", help="previously committed chunk identifier")
    stream_episode = commands.add_parser(
        "stream-episode", help="run hypothetical actions until a local stream gap"
    )
    stream_episode.add_argument("scenario_file", type=Path, help="local stream and episode JSON")
    episode = commands.add_parser("episode", help="run hypothetical quote/action episode")
    episode.add_argument("scenario_file", type=Path, help="caller-supplied local JSON episode")
    folds = commands.add_parser("folds", help="create purged walk-forward folds")
    folds.add_argument("scenario_file", type=Path, help="caller-supplied local JSON fold config")
    train = commands.add_parser("train-q", help="run optional local tabular-Q experiment")
    train.add_argument("scenario_file", type=Path, help="local train/test JSON configuration")
    train.add_argument("--seeds", help="comma-separated distinct seeds; overrides the JSON seed")
    for command, help_text in (
        ("asof", "select revisions from a local observations CSV"),
        ("describe", "summarize a single as-of snapshot from a local observations CSV"),
        ("split", "split one as-of snapshot into ordered train and test observations"),
        ("replay", "reconstruct observations at multiple cutoff timestamps"),
        ("research", "build decision-time datasets and ordered train/test split"),
        ("quality", "inspect a local temporal CSV for structural duplicates"),
    ):
        subparser = commands.add_parser(command, help=help_text)
        subparser.add_argument("csv_file", type=Path, help="local CSV supplied by the user")
        for field in ("kind", "namespace", "name", "version"):
            subparser.add_argument(f"--{field}", required=True, help=f"exact series {field}")
        if command != "quality":
            subparser.add_argument(
                "--at",
                required=True,
                action="append" if command in {"replay", "research"} else "store",
                help="ISO cutoff timestamp with UTC offset; repeat for replay or research",
            )
        if command in {"describe", "split", "research"}:
            subparser.add_argument("--unit", help="unit declared by the user; not verified")
        if command in {"split", "research"}:
            subparser.add_argument("--test-size", type=int, required=True, help="test row count")
            subparser.add_argument("--gap", type=int, default=0, help="rows excluded before test")
        if command in {"research", "quality"}:
            subparser.add_argument(
                "--column",
                action="append",
                default=[],
                metavar="FIELD=CSV_COLUMN",
                help="map a canonical temporal field to a CSV column; repeat as needed",
            )
            subparser.add_argument(
                "--input-digest",
                action="store_true",
                help="include SHA-256 of exact input bytes; may reveal dataset equality",
            )
        if command == "quality":
            subparser.add_argument("--min-value", help="caller-selected inclusive Decimal minimum")
            subparser.add_argument("--max-value", help="caller-selected inclusive Decimal maximum")
            subparser.add_argument(
                "--quality-policy", type=Path, help="evaluate JSON rejection policy"
            )
            subparser.add_argument(
                "--expect-period",
                action="append",
                help="caller-declared expected period identifier; repeat to check presence",
            )
        if command == "research":
            subparser.add_argument("--validation-size", type=int, default=0)
            subparser.add_argument("--validation-gap", type=int, default=0)
            subparser.add_argument(
                "--quality-policy", type=Path, help="local JSON rejection policy"
            )
            subparser.add_argument(
                "--study-kind", choices=("exploratory", "confirmatory"), default="exploratory"
            )
            subparser.add_argument("--hypothesis", help="optional caller-declared study question")
            subparser.add_argument(
                "--normalize-mean",
                action="store_true",
                help="fit normalization on train means only",
            )
            subparser.add_argument(
                "--causal-window", type=int, help="normalize against preceding decision means"
            )
            subparser.add_argument(
                "--label-end",
                action="append",
                help="inclusive label end per decision; repeat in order",
            )
    return parser
