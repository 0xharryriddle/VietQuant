"""Package-layout contract: one ``vietquant`` package, lazy public API, isolated submodules."""

import io
import json
import subprocess
import sys
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import pytest

import vietquant
from vietquant.cli import common as cli_common
from vietquant.cli import parser as cli_parser
from vietquant.cli import research as cli_research
from vietquant.cli import store as cli_store
from vietquant.cli import strategy as cli_strategy
from vietquant.core import identity as core_identity
from vietquant.core import jsonio
from vietquant.data import quality as data_quality
from vietquant.data import snapshot as snapshot_codec
from vietquant.data import store as snapshot_store
from vietquant.data import stream_journal, temporal_store
from vietquant.data import temporal as temporal_data
from vietquant.localtool import dispatch as tool_dispatch
from vietquant.localtool import session as tool_session
from vietquant.market import profile as market_profile
from vietquant.research import decision as research_decision
from vietquant.research import manifest as research_manifest
from vietquant.sim import episode as sim_episode
from vietquant.sim import ledger as sim_ledger
from vietquant.sim import stream as sim_stream


def test_package_layout_has_no_flat_top_level_modules() -> None:
    src = Path(__file__).resolve().parents[1] / "src"
    assert sorted(path.name for path in src.iterdir() if path.name != "__pycache__") == [
        "vietquant"
    ]
    package = src / "vietquant"
    assert (package / "__init__.py").is_file() and (package / "py.typed").is_file()
    assert not list(package.glob("vq_*"))


def test_import_vietquant_is_cheap_and_lazy(tmp_path: Path) -> None:
    script = """
import sys
import vietquant
assert not {
    'vietquant.sim', 'vietquant.lab', 'vietquant.rl', 'vietquant.viz', 'gymnasium', 'numpy',
} & sys.modules.keys(), sorted(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_every_public_name_resolves_and_is_listed() -> None:
    assert vietquant.__all__ == sorted(vietquant.__all__)
    listed = dir(vietquant)
    for name in vietquant.__all__:
        assert name in listed
        assert getattr(vietquant, name) is not None
    assert vietquant.__version__


def test_unknown_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError, match="no_such_name"):
        vietquant.no_such_name  # noqa: B018
    assert not hasattr(vietquant, "_build_parser")


def test_lazy_subpackages_resolve_as_attributes() -> None:
    import importlib

    for name in ("core", "data", "market", "research", "sim", "backtest", "viz", "localtool"):
        assert getattr(vietquant, name) is importlib.import_module(f"vietquant.{name}")


def test_public_api_resolves_to_defining_modules_and_runs_real_workflow() -> None:
    assert vietquant.ResourceRef is core_identity.ResourceRef
    assert vietquant.Observation is core_identity.Observation
    assert vietquant.TemporalObservation is core_identity.TemporalObservation
    assert vietquant.CsvInputError is temporal_data.CsvInputError
    assert vietquant.load_temporal_csv is temporal_data.load_temporal_csv
    assert vietquant.TemporalAdapterDeclaration is temporal_data.TemporalAdapterDeclaration
    assert (
        vietquant.NegotiatedTemporalAdapterRegistry
        is temporal_data.NegotiatedTemporalAdapterRegistry
    )
    assert vietquant.AdapterLoadCancelled is temporal_data.AdapterLoadCancelled
    assert vietquant.temporal_quality is data_quality.temporal_quality
    assert vietquant.QualityPolicyError is data_quality.QualityPolicyError
    assert vietquant.decision_research is research_decision.decision_research
    assert vietquant.research_run is research_decision.research_run
    assert vietquant.walk_forward_folds is research_decision.walk_forward_folds
    assert vietquant.encode_temporal_snapshot is snapshot_codec.encode_temporal_snapshot
    assert vietquant.decode_temporal_snapshot is snapshot_codec.decode_temporal_snapshot
    assert vietquant.research_from_manifest is research_manifest.research_from_manifest
    assert vietquant.invoke_local_tool is tool_dispatch.invoke_local_tool
    assert vietquant.LocalToolSession is tool_session.LocalToolSession
    assert vietquant.store_temporal_batch is temporal_store.store_temporal_batch
    assert vietquant.store_temporal_backfill is temporal_store.store_temporal_backfill
    assert vietquant.append_stream_journal is stream_journal.append_stream_journal
    assert vietquant.inspect_stream_journal is stream_journal.inspect_stream_journal

    series = vietquant.ResourceRef("series", "synthetic", "CPI", "v1")
    csv = (
        "period,revision,effective_at,available_at,ingested_at,value\n"
        "2025-01,r1,2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,"
        "2025-01-01T00:00:00Z,42\n"
    )
    rows = temporal_data.load_temporal_csv(io.StringIO(csv), series)
    assessment = data_quality.evaluate_temporal_quality_policy(rows, {"reject_on": ["empty"]})
    assert assessment["status"] == "accepted" and assessment["quality"]["row_count"] == 1
    envelope, _ = vietquant.encode_temporal_snapshot(csv.encode(), series, {})
    decoded_series, _, decoded_csv, decoded_rows = vietquant.decode_temporal_snapshot(envelope)
    assert decoded_series == series and decoded_csv == csv.encode() and decoded_rows == rows
    with pytest.raises(vietquant.CsvInputError):
        temporal_data.load_temporal_csv(io.StringIO("wrong,header\n"), series)


def test_core_data_quality_import_without_frontend_or_simulator(tmp_path: Path) -> None:
    script = """
import sys
import vietquant.core.identity as identity
import vietquant.core.jsonio, vietquant.data.quality, vietquant.data.snapshot
import vietquant.data.temporal as temporal
import vietquant.research.decision, vietquant.research.manifest
assert temporal.ResourceRef is identity.ResourceRef
assert not {
    'vietquant.sim', 'vietquant.lab', 'vietquant.viz', 'vietquant.cli', 'vietquant.rl',
    'vietquant.data.store', 'gymnasium', 'numpy',
} & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_market_profile_direct_boundaries() -> None:
    assert issubclass(sim_stream.FillPriceError, market_profile.SimulationError)
    profile = market_profile.MarketProfile.from_dict(
        {
            "name": "synthetic",
            "version": "v1",
            "coverage_start": "2025-01-01T00:00:00Z",
            "coverage_end": "2025-01-03T00:00:00Z",
            "sessions": [["2025-01-01T09:00:00Z", "2025-01-01T11:00:00Z"]],
            "tick_size": "0.05",
            "lot_size": "0.5",
        }
    )
    opening = datetime(2025, 1, 1, 9, tzinfo=UTC)
    closing = datetime(2025, 1, 1, 11, tzinfo=UTC)
    assert profile.is_open(opening) is True
    assert profile.is_open(closing) is False
    assert profile.is_open(datetime(2025, 1, 3, tzinfo=UTC)) is None
    profile.require_fill(opening, Decimal("1.5"), Decimal("100.05"))
    with pytest.raises(sim_stream.SimulationError, match="tick_size"):
        profile.require_fill(opening, Decimal("1.5"), Decimal("100.01"))
    with pytest.raises(market_profile.SimulationError, match="lot_size"):
        profile.require_fill(opening, Decimal("1.1"), Decimal("100.05"))
    with pytest.raises(market_profile.SimulationError, match="outside declared session"):
        profile.require_fill(closing, Decimal("1"), Decimal("100"))
    assert market_profile.MarketProfile.from_dict(profile.to_dict()) == profile


def test_market_module_imports_without_simulator_or_optional_rl(tmp_path: Path) -> None:
    script = """
import sys
import vietquant.market.profile as profile
assert not {'vietquant.sim', 'vietquant.lab', 'vietquant.rl', 'gymnasium', 'numpy'} \\
    & sys.modules.keys()
assert issubclass(profile.FillPriceError, profile.SimulationError)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_ledger_direct_expiry_refusal() -> None:
    fixture = Path(__file__).resolve().parents[1] / "examples" / "synthetic_expiry.json"
    request = json.loads(fixture.read_text(encoding="utf-8"))
    original = deepcopy(request)
    report = sim_ledger.simulate_scenario(request)
    assert request == original
    assert [event["type"] for event in report["events"]] == ["submit", "fill", "expire", "submit"]
    assert report["accounting"]["economic_pnl_after_fees"] == "9"
    invalid = deepcopy(request)
    invalid["events"][-1]["quantity"] = "0"
    saved_invalid = deepcopy(invalid)
    with pytest.raises(market_profile.SimulationError, match="quantity"):
        sim_ledger.simulate_scenario(invalid)
    assert invalid == saved_invalid and request == original
    assert sim_ledger.simulate_scenario(request) == report


def test_ledger_imports_without_simulator_or_optional_rl(tmp_path: Path) -> None:
    script = """
import sys
import vietquant.sim.ledger
assert not {'vietquant.sim.stream', 'vietquant.rl', 'gymnasium', 'numpy'} & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_episode_direct_future_isolation_and_failed_action_retry() -> None:
    fixture = Path(__file__).resolve().parents[1] / "examples" / "synthetic_episode.json"
    request = json.loads(fixture.read_text(encoding="utf-8"))
    config = {key: value for key, value in request.items() if key != "actions"}
    changed = deepcopy(config)
    changed["quotes"][-1]["price"] = "999"
    environment = sim_episode.QuoteTapeEnvironment(config)
    comparison = sim_episode.QuoteTapeEnvironment(changed)
    initial, _ = environment.reset()
    assert initial["price"] == "100" and initial["position"] == "0"
    before = environment._snapshot_state()
    with pytest.raises(market_profile.SimulationError, match="short selling"):
        environment.step("sell")
    assert environment._snapshot_state() == before
    buy = environment.step("buy")
    assert buy == comparison.step("buy")
    assert buy[0]["cash"] == "799" and buy[1] == "19"
    sell = environment.step("sell")
    assert sell[0]["cash"] == "1018" and sell[1] == "-1"
    assert sell[2] is True and sell[3] is False and sell[4]["economic_pnl"] == "18"


def test_episode_imports_without_stream_or_optional_rl(tmp_path: Path) -> None:
    script = """
import sys
import vietquant.sim.episode
assert not {'vietquant.sim.stream', 'vietquant.rl', 'gymnasium', 'numpy'} & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_snapshot_module_roundtrip_group_and_strict_json_boundaries() -> None:
    series = core_identity.ResourceRef("series", "synthetic", "CPI", "v1")
    header = "period,revision,effective_at,available_at,ingested_at,value\n"
    first_row = "2025-01,r1,2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,42\n"
    second_row = "2025-02,r1,2025-02-01T00:00:00Z,2025-02-01T00:00:00Z,2025-02-01T00:00:00Z,43\n"
    raw = (header + first_row).encode()
    first, quality = snapshot_codec.encode_temporal_snapshot(raw, series, {})
    second, _ = snapshot_codec.encode_temporal_snapshot((header + second_row).encode(), series, {})
    assert first == vietquant.encode_temporal_snapshot(raw, series, {})[0]
    assert quality["row_count"] == 1
    decoded_series, mapping, recovered, rows = snapshot_codec.decode_temporal_snapshot(first)
    assert decoded_series == series and recovered == raw and len(rows) == 1
    group_series, group_mapping, group_rows = snapshot_codec._decode_temporal_snapshot_group(
        [first, second]
    )
    assert group_series == series and group_mapping == mapping and len(group_rows) == 2
    with pytest.raises(ValueError, match="unique"):
        snapshot_codec._decode_temporal_snapshot_group([first, first])
    conflicting_row = first_row.replace(
        "2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,42",
        "2025-01-02T00:00:00Z,2025-01-02T00:00:00Z,43",
    )
    conflicting, _ = snapshot_codec.encode_temporal_snapshot(
        (header + conflicting_row).encode(), series, {}
    )
    with pytest.raises(ValueError, match="duplicate revisions"):
        snapshot_codec._decode_temporal_snapshot_group([first, conflicting])
    with pytest.raises(ValueError, match="noncanonical"):
        snapshot_codec.decode_temporal_snapshot(first + b" ")
    duplicate_key = first.replace(b'{"csv_base64":', b'{"schema":"duplicate","csv_base64":', 1)
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        snapshot_codec.decode_temporal_snapshot(duplicate_key)
    assert jsonio._load_strict_json(json.dumps({"label": "Việt Nam"})) == {"label": "Việt Nam"}
    with pytest.raises(ValueError, match="invalid Unicode"):
        jsonio._load_strict_json('{"label":"\\ud800"}')


def test_research_run_direct_module_retains_time_and_quality_boundaries() -> None:
    fixture = Path(__file__).resolve().parents[1] / "examples" / "synthetic_temporal_prices.csv"
    csv = fixture.read_text(encoding="utf-8")
    changed_csv = csv.replace(",999\n", ",888\n")
    assert changed_csv != csv
    series = vietquant.ResourceRef("series", "synthetic", "CPI", "v1")
    rows = temporal_data.load_temporal_csv(io.StringIO(csv), series)
    changed_rows = temporal_data.load_temporal_csv(io.StringIO(changed_csv), series)
    decisions = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]
    report = research_decision.research_run(rows, series, decisions, test_size=2, causal_window=2)
    facade = vietquant.research_run(rows, series, decisions, test_size=2, causal_window=2)
    changed = research_decision.research_run(
        changed_rows, series, decisions, test_size=2, causal_window=2
    )
    assert report == facade
    assert report["train"] == changed["train"]
    assert report["summaries"]["train"] == changed["summaries"]["train"]
    before_scores = report["causal_normalization"]["values"]["train"]
    after_scores = changed["causal_normalization"]["values"]["train"]
    assert before_scores == after_scores
    assert report["test"][0] != changed["test"][0]
    with pytest.raises(vietquant.QualityPolicyError):
        research_decision.research_run(
            rows,
            series,
            decisions,
            test_size=2,
            quality_policy={"reject_on": ["out_of_range"], "minimum": "0", "maximum": "500"},
        )
    ends = [decisions[3], *decisions[1:]]
    folds = research_decision.walk_forward_folds(decisions, ends, train_size=3, test_size=2)
    assert decisions[0].isoformat() in folds["folds"][0]["purged"]
    assert folds == vietquant.walk_forward_folds(decisions, ends, train_size=3, test_size=2)
    with pytest.raises(ValueError, match="label_end cannot precede"):
        research_decision.walk_forward_folds(
            decisions, [decisions[0] - timedelta(seconds=1), *ends[1:]], train_size=3, test_size=2
        )


def test_manifest_module_replays_pinned_csv_and_rejects_changed_bytes() -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    manifest = json.loads((examples / "synthetic_causal_manifest.json").read_text(encoding="utf-8"))
    raw = (examples / "synthetic_temporal_prices.csv").read_bytes()
    report = research_manifest.research_from_manifest(manifest, raw)
    assert report == vietquant.research_from_manifest(manifest, raw)
    assert research_manifest.research_from_manifest(report["run_request"], raw) == report
    with pytest.raises(ValueError, match="digest mismatch"):
        research_manifest.research_from_manifest(manifest, raw + b"\n")


def test_temporal_store_direct_backfill_retention_and_retry(tmp_path: Path) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    inputs = [
        (examples / "synthetic_temporal.csv").read_bytes(),
        (examples / "synthetic_temporal_backfill.csv").read_bytes(),
    ]
    series = core_identity.ResourceRef("series", "synthetic", "CPI", "v1")
    manifest = {
        "schema": "vietquant.temporal-backfill.v1",
        "series": series.to_dict(),
        "inputs": [sha256(raw).hexdigest() for raw in inputs],
        "batch_size": 1,
    }
    database = tmp_path / "snapshots.sqlite"
    snapshot_store.create_store(database, retain_local=True)
    before = database.read_bytes()
    with pytest.raises(snapshot_store.StoreError, match="retention intent"):
        temporal_store.store_temporal_backfill(database, manifest, inputs)
    assert database.read_bytes() == before
    first = temporal_store.store_temporal_backfill(database, manifest, inputs, retain_local=True)
    assert not first["complete"] and first["next_index"] == 1
    inspected = vietquant.store_temporal_backfill(database, manifest, inputs, inspect_only=True)
    assert inspected["next_index"] == 1
    final = temporal_store.store_temporal_backfill(database, manifest, inputs, retain_local=True)
    assert final["complete"] and [item["created_this_call"] for item in final["items"]] == [
        False,
        True,
    ]
    retry = temporal_store.store_temporal_backfill(database, manifest, inputs, retain_local=True)
    assert retry["complete"] and not any(item["created_this_call"] for item in retry["items"])
    assert [
        snapshot_store.get_snapshot(database, item["snapshot_id"]) for item in retry["items"]
    ] == [snapshot_codec.encode_temporal_snapshot(raw, series, {})[0] for raw in inputs]


def test_direct_store_handler_matches_facade_and_refuses_without_mutation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    raw = (examples / "synthetic_temporal.csv").read_bytes()
    csv_path = tmp_path / "data.csv"
    csv_path.write_bytes(raw)
    database = tmp_path / "snapshots.sqlite"
    parser = cli_parser.build_parser()
    init = ["store-init", str(database), "--retain-local"]
    assert cli_store.run_store(parser.parse_args(init)) == 0
    assert json.loads(capsys.readouterr().out)["created"] is True
    series_args = [
        "--kind",
        "series",
        "--namespace",
        "synthetic",
        "--name",
        "CPI",
        "--version",
        "v1",
    ]
    put = ["store-put", str(database), str(csv_path), *series_args, "--retain-local"]
    assert vietquant.main(put) == 0
    saved = json.loads(capsys.readouterr().out)["snapshot_id"]
    before = database.read_bytes()
    for command in (
        ["store-show", str(database), saved],
        ["store-show", str(database), "0" * 64],
        ["store-put", str(database), str(csv_path), *series_args],
    ):
        expected_exit = 0 if command[1:] == [str(database), saved] else 2
        assert cli_store.run_store(parser.parse_args(command)) == expected_exit
        direct = capsys.readouterr()
        assert vietquant.main(command) == expected_exit
        assert capsys.readouterr() == direct
        if expected_exit:
            assert direct.out == "" and "local snapshot operation refused" in direct.err
        else:
            assert json.loads(direct.out)["csv"] == raw.decode()
        assert database.read_bytes() == before


def test_store_cli_module_imports_without_main_simulator_or_optional_rl(tmp_path: Path) -> None:
    script = """
import sys
import vietquant.cli.store
assert not {'vietquant.cli.main', 'vietquant.sim.stream', 'vietquant.rl', 'gymnasium', 'numpy'} \\
    & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_direct_research_handlers_match_facade_on_success_and_refusal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    csv = examples / "synthetic_temporal.csv"
    manifest = examples / "synthetic_research_manifest.json"
    source = examples / "synthetic_observations.csv"
    series_args = [
        "--kind",
        "series",
        "--namespace",
        "synthetic",
        "--name",
        "CPI",
        "--version",
        "v1",
    ]
    parser = cli_parser.build_parser()
    missing = tmp_path / "missing.csv"
    cases = [
        (
            cli_research.run_csv_research,
            ["asof", str(source), *series_args, "--at", "2025-01-06T00:00:00Z"],
            0,
        ),
        (
            cli_research.run_csv_research,
            ["asof", str(missing), *series_args, "--at", "2025-01-06T00:00:00Z"],
            2,
        ),
        (cli_research.run_manifest, ["research-run", str(manifest), str(csv)], 0),
        (cli_research.run_manifest, ["research-run", str(manifest), str(missing)], 2),
    ]
    inputs_before = [p.read_bytes() for p in (source, csv, manifest)]
    for handler, args, expected_exit in cases:
        assert handler(parser.parse_args(args)) == expected_exit
        direct = capsys.readouterr()
        assert vietquant.main(args) == expected_exit
        assert capsys.readouterr() == direct
        if expected_exit:
            assert direct.out == "" and "error" in direct.err
        else:
            assert isinstance(json.loads(direct.out), dict) and not direct.err
    assert [p.read_bytes() for p in (source, csv, manifest)] == inputs_before
    assert not missing.exists()


def test_research_cli_module_imports_without_main_simulator_or_optional_rl(tmp_path: Path) -> None:
    script = """
import sys
import vietquant.cli.research
assert not {'vietquant.cli.main', 'vietquant.sim.stream', 'vietquant.rl', 'gymnasium', 'numpy'} \\
    & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_cli_parser_preserves_group_order_and_requires_one_backfill_mode(tmp_path: Path) -> None:
    parser = cli_parser.build_parser()
    args = parser.parse_args(
        [
            "store-backtest",
            str(tmp_path / "store"),
            "one",
            "--also-snapshot",
            "two",
            "--also-snapshot",
            "three",
            "--at",
            "2025-01-01T00:00:00Z",
            "--initial-cash",
            "100",
            "--currency",
            "SYNTH",
            "--instrument",
            "asset",
            "--quantity",
            "1",
            "--fee",
            "0",
            "--fast-window",
            "1",
            "--slow-window",
            "2",
        ]
    )
    assert args.snapshot_id == "one" and args.also_snapshot == ["two", "three"]
    assert args.slippage == "0" and args.profile is None
    backfill = ["store-backfill", str(tmp_path / "store"), "manifest", "input.csv"]
    with pytest.raises(SystemExit) as missing:
        parser.parse_args(backfill)
    assert missing.value.code == 2
    with pytest.raises(SystemExit) as both:
        parser.parse_args([*backfill, "--inspect", "--retain-local"])
    assert both.value.code == 2
    assert parser.parse_args([*backfill, "--inspect"]).inspect is True
    assert not list(tmp_path.iterdir())


def test_direct_temporal_strategy_matches_facade_and_rejects_bad_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = Path(__file__).resolve().parents[1] / "examples" / "synthetic_temporal_prices.csv"
    args = [
        "backtest-csv",
        str(fixture),
        "--kind",
        "series",
        "--namespace",
        "synthetic",
        "--name",
        "CPI",
        "--version",
        "v1",
        *[value for day in range(1, 8) for value in ("--at", f"2025-01-{day:02d}T10:00:00Z")],
        "--initial-cash",
        "1000",
        "--currency",
        "SYNTH",
        "--instrument",
        "example:asset",
        "--quantity",
        "2",
        "--fee",
        "1",
        "--fast-window",
        "1",
        "--slow-window",
        "3",
    ]
    assert cli_strategy.run_temporal_strategy(cli_parser.build_parser().parse_args(args)) == 0
    direct = capsys.readouterr()
    assert not direct.err and json.loads(direct.out)["economic_pnl"] == "-36"
    assert vietquant.main(args) == 0
    assert capsys.readouterr() == direct

    profile = tmp_path / "profile.json"
    profile.write_text('{"name":"first","name":"second"}', encoding="utf-8")
    invalid = [*args, "--profile", str(profile)]
    before = profile.read_bytes()
    assert cli_strategy.run_temporal_strategy(cli_parser.build_parser().parse_args(invalid)) == 2
    direct_error = capsys.readouterr()
    assert not direct_error.out and "duplicate JSON object key" in direct_error.err
    assert vietquant.main(invalid) == 2
    assert capsys.readouterr() == direct_error and profile.read_bytes() == before


def test_shared_cli_mapping_refuses_duplicate_without_touching_input() -> None:
    columns = ["value=close", "available_at=published"]
    assert cli_common._column_mapping(columns) == {"value": "close", "available_at": "published"}
    invalid = [*columns, "value=other"]
    with pytest.raises(ValueError, match="unique FIELD=CSV_COLUMN"):
        cli_common._column_mapping(invalid)
    assert invalid == ["value=close", "available_at=published", "value=other"]


def test_local_tool_direct_dispatch_research_and_refusals(tmp_path: Path) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    manifest = json.loads((examples / "synthetic_causal_manifest.json").read_text(encoding="utf-8"))
    text = (examples / "synthetic_temporal_prices.csv").read_text(encoding="utf-8")
    request = {"method": "research_from_manifest", "params": {"manifest": manifest, "csv": text}}
    result = tool_dispatch.invoke_local_tool(request)
    assert result == research_manifest.research_from_manifest(manifest, text.encode())
    assert result == vietquant.invoke_local_tool(request)
    capabilities = tool_dispatch.invoke_local_tool({"method": "capabilities", "params": {}})
    assert "research_from_manifest" in capabilities["methods"]
    assert "submit_order" not in capabilities["methods"]
    with pytest.raises(ValueError, match="unknown method"):
        tool_dispatch.invoke_local_tool(
            {"method": "submit_order", "params": {"path": str(tmp_path)}}
        )
    with pytest.raises(ValueError, match="invalid Unicode"):
        tool_dispatch.invoke_local_tool({"method": "capabilities", "params": {"value": "\ud800"}})
    group_manifest = json.loads(
        (examples / "synthetic_group_research_manifest.json").read_text(encoding="utf-8")
    )
    with pytest.raises(ValueError, match="base64 must be canonical"):
        tool_dispatch.invoke_local_tool(
            {
                "method": "research_from_manifest",
                "params": {"manifest": group_manifest, "snapshots_base64": ["YR==", "YQ=="]},
            }
        )
    assert list(tmp_path.iterdir()) == []
