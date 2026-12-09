"""Argument definitions for VietQuant's local command-line interface."""

from __future__ import annotations

import argparse
from importlib.metadata import version
from pathlib import Path

from vietquant.cli.agent import add_agent_parser
from vietquant.cli.ask import add_ask_parsers
from vietquant.cli.audit import add_audit_parser
from vietquant.cli.bench import add_bench_parser
from vietquant.cli.bot import add_bot_parser
from vietquant.cli.calibrate import add_calibrate_parser
from vietquant.cli.card import add_card_parser
from vietquant.cli.catalog import add_catalog_parsers
from vietquant.cli.chart import add_chart_parser
from vietquant.cli.data import add_data_parser
from vietquant.cli.diag import add_diag_parser
from vietquant.cli.evalbench import add_evalbench_parser
from vietquant.cli.evals import add_evals_parser
from vietquant.cli.exp import add_exp_parser
from vietquant.cli.factor import add_factor_parser
from vietquant.cli.feed import add_feed_parser as add_signal_feed_parser
from vietquant.cli.filings import add_filings_parser
from vietquant.cli.fund import add_fund_parser
from vietquant.cli.hft import add_hft_parser
from vietquant.cli.kit import add_kit_parsers
from vietquant.cli.lab import add_lab_parser
from vietquant.cli.lake import add_lake_parser
from vietquant.cli.layers import add_layers_parser
from vietquant.cli.learn import add_learn_parser
from vietquant.cli.live import add_feed_parser, add_live_parser
from vietquant.cli.macro import add_macro_parser
from vietquant.cli.marketplace import add_marketplace_parser
from vietquant.cli.mcp import add_mcp_parser
from vietquant.cli.methods import add_methods_parser
from vietquant.cli.news import add_news_parser
from vietquant.cli.optimize import add_optimize_parser
from vietquant.cli.product import add_product_parser
from vietquant.cli.publish import add_publish_parser
from vietquant.cli.regime import add_regime_parser
from vietquant.cli.registry import add_registry_parser
from vietquant.cli.rl import add_rl_parser
from vietquant.cli.serve import add_serve_parser
from vietquant.cli.studio import add_studio_parser
from vietquant.cli.study import add_study_parser
from vietquant.cli.training import add_training_parser
from vietquant.cli.trapbench import add_trapbench_parser
from vietquant.cli.video import add_video_parser
from vietquant.cli.vndata import add_vndata_parser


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


def build_parser() -> argparse.ArgumentParser:
    """Build the local CLI argument parser without opening user-supplied files."""
    parser = argparse.ArgumentParser(prog="vietquant")
    parser.add_argument("--version", action="version", version=f"%(prog)s {version('vietquant')}")
    commands = parser.add_subparsers(dest="command", required=True)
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
    add_lab_parser(commands)
    add_kit_parsers(commands)
    add_layers_parser(commands)
    add_diag_parser(commands)
    add_data_parser(commands)
    add_regime_parser(commands)
    add_fund_parser(commands)
    add_methods_parser(commands)
    add_rl_parser(commands)
    add_studio_parser(commands)
    add_training_parser(commands)
    add_video_parser(commands)
    add_lake_parser(commands)
    add_exp_parser(commands)
    add_study_parser(commands)
    add_mcp_parser(commands)
    add_trapbench_parser(commands)
    add_bench_parser(commands)
    add_serve_parser(commands)
    add_live_parser(commands)
    add_bot_parser(commands)
    add_feed_parser(commands)
    add_signal_feed_parser(commands)
    add_catalog_parsers(commands)
    add_optimize_parser(commands)
    add_factor_parser(commands)
    add_hft_parser(commands)
    add_audit_parser(commands)
    add_calibrate_parser(commands)
    add_vndata_parser(commands)
    add_macro_parser(commands)
    add_chart_parser(commands)
    add_filings_parser(commands)
    add_ask_parsers(commands)
    add_card_parser(commands)
    add_news_parser(commands)
    add_agent_parser(commands)
    add_evalbench_parser(commands)
    add_evals_parser(commands)
    add_product_parser(commands)
    add_publish_parser(commands)
    add_registry_parser(commands)
    add_marketplace_parser(commands)
    add_learn_parser(commands)
    return parser
