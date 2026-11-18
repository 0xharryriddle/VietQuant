"""Guard the owner-requested flat source layout without constraining future modules."""

import base64
import io
import json
import pickle
import subprocess
import sys
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import pytest

import vietquant
import vq_cli_common
import vq_cli_parser
import vq_cli_research
import vq_cli_store
import vq_cli_strategy
import vq_core
import vq_data
import vq_episode
import vq_json
import vq_ledger
import vq_manifest
import vq_market
import vq_quality
import vq_research
import vq_simulation
import vq_snapshot
import vq_store
import vq_stream_journal
import vq_temporal_backtest
import vq_temporal_store
import vq_tool
import vq_tool_session


def test_product_source_lives_directly_under_src() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "src" / "vietquant.py").is_file()
    assert not (root / "src" / "vietquant" / "__init__.py").exists()
    assert not (root / "src" / "vietquant" / "cli.py").exists()
    assert not (root / "src" / "vietquant" / "capabilities.py").exists()


def test_extracted_modules_share_public_types_and_real_workflow() -> None:
    assert vietquant.ResourceRef is vq_core.ResourceRef
    assert vietquant.Observation is vq_core.Observation
    assert vietquant.TemporalObservation is vq_core.TemporalObservation
    assert vietquant.CsvInputError is vq_data.CsvInputError
    assert vietquant.load_temporal_csv is vq_data.load_temporal_csv
    assert vietquant.TemporalAdapterDeclaration is vq_data.TemporalAdapterDeclaration
    assert vietquant.NegotiatedTemporalAdapterRegistry is vq_data.NegotiatedTemporalAdapterRegistry
    assert vietquant.AdapterLoadCancelled is vq_data.AdapterLoadCancelled
    assert vietquant.temporal_quality is vq_quality.temporal_quality
    assert vietquant.QualityPolicyError is vq_quality.QualityPolicyError
    assert vietquant.decision_research is vq_research.decision_research
    assert vietquant.research_run is vq_research.research_run
    assert vietquant.walk_forward_folds is vq_research.walk_forward_folds
    assert vietquant.encode_temporal_snapshot is vq_snapshot.encode_temporal_snapshot
    assert vietquant.decode_temporal_snapshot is vq_snapshot.decode_temporal_snapshot
    assert vietquant.research_from_manifest is vq_manifest.research_from_manifest
    assert vietquant.invoke_local_tool is vq_tool.invoke_local_tool
    assert vietquant.LocalToolSession is vq_tool_session.LocalToolSession
    assert vietquant.store_temporal_batch is vq_temporal_store.store_temporal_batch
    assert vietquant.store_temporal_backfill is vq_temporal_store.store_temporal_backfill
    assert vietquant.append_stream_journal is vq_stream_journal.append_stream_journal
    assert vietquant.inspect_stream_journal is vq_stream_journal.inspect_stream_journal
    assert vietquant._build_parser is vq_cli_parser.build_parser
    assert vietquant._run_csv_research is vq_cli_research.run_csv_research
    assert vietquant._run_manifest is vq_cli_research.run_manifest
    assert vietquant._run_store is vq_cli_store.run_store
    assert (
        vietquant.backtest_temporal_observations
        is vq_temporal_backtest.backtest_temporal_observations
    )

    series = vietquant.ResourceRef("series", "synthetic", "CPI", "v1")
    csv = (
        "period,revision,effective_at,available_at,ingested_at,value\n"
        "2025-01,r1,2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,"
        "2025-01-01T00:00:00Z,42\n"
    )
    rows = vq_data.load_temporal_csv(io.StringIO(csv), series)
    assessment = vq_quality.evaluate_temporal_quality_policy(rows, {"reject_on": ["empty"]})
    assert assessment["status"] == "accepted" and assessment["quality"]["row_count"] == 1
    envelope, _ = vietquant.encode_temporal_snapshot(csv.encode(), series, {})
    decoded_series, _, decoded_csv, decoded_rows = vietquant.decode_temporal_snapshot(envelope)
    assert decoded_series == series and decoded_csv == csv.encode() and decoded_rows == rows
    with pytest.raises(vietquant.CsvInputError):
        vq_data.load_temporal_csv(io.StringIO("wrong,header\n"), series)


def test_core_data_quality_import_without_frontend_or_simulator(tmp_path: Path) -> None:
    script = """
import sys
import vq_core, vq_data, vq_json, vq_manifest, vq_quality, vq_research, vq_snapshot
assert vq_data.ResourceRef is vq_core.ResourceRef
assert vq_quality.TemporalObservation is vq_core.TemporalObservation
assert vq_research.TemporalObservation is vq_core.TemporalObservation
assert vq_snapshot.ResourceRef is vq_core.ResourceRef
assert not {'vietquant', 'vq_simulation', 'vq_store', 'gymnasium', 'numpy'} & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_market_profile_direct_boundaries_and_simulator_identity() -> None:
    assert vq_market.MarketProfile is vq_simulation.MarketProfile
    assert vq_market.SimulationError is vq_simulation.SimulationError
    assert issubclass(vq_simulation.FillPriceError, vq_market.SimulationError)
    profile = vq_market.MarketProfile.from_dict(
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
    with pytest.raises(vq_simulation.SimulationError, match="tick_size"):
        profile.require_fill(opening, Decimal("1.5"), Decimal("100.01"))
    with pytest.raises(vq_market.SimulationError, match="lot_size"):
        profile.require_fill(opening, Decimal("1.1"), Decimal("100.05"))
    with pytest.raises(vq_market.SimulationError, match="outside declared session"):
        profile.require_fill(closing, Decimal("1"), Decimal("100"))
    assert vq_simulation.MarketProfile.from_dict(profile.to_dict()) == profile


def test_market_module_imports_without_simulator_or_optional_rl(tmp_path: Path) -> None:
    script = """
import sys
import vq_market
assert not {'vietquant', 'vq_simulation', 'vq_gymnasium', 'gymnasium', 'numpy'} & sys.modules.keys()
assert issubclass(vq_market.FillPriceError, vq_market.SimulationError)
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_market_profile_reads_trusted_predecessor_pickle() -> None:
    # Synthetic pickle emitted by the installed predecessor; never load untrusted pickle.
    legacy = base64.b64decode(
        "gASV4gAAAAAAAACMDXZxX3NpbXVsYXRpb26UjA1NYXJrZXRQcm9maWxllJOUKYGUXZQojAlzeW50aGV0"
        "aWOUjAJ2MZSMCGRhdGV0aW1llIwIZGF0ZXRpbWWUk5RDCgfpAQEAAAAAAACUaAeMCHRpbWV6b25llJOU"
        "aAeMCXRpbWVkZWx0YZSTlEsASwBLAIeUUpSFlFKUhpRSlGgJQwoH6QEDAAAAAAAAlGgShpRSlGgJQwoH"
        "6QEBCQAAAAAAlGgShpRSlGgJQwoH6QEBCwAAAAAAlGgShpRSlIaUhZSMBDAuMDWUjAMwLjWUZWIu"
    )
    profile = pickle.loads(legacy)
    assert type(profile) is vq_market.MarketProfile
    assert profile.is_open(datetime(2025, 1, 1, 9, tzinfo=UTC)) is True
    assert profile.is_open(datetime(2025, 1, 1, 11, tzinfo=UTC)) is False
    profile.require_fill(datetime(2025, 1, 1, 9, tzinfo=UTC), Decimal("1.5"), Decimal("100.05"))
    assert pickle.loads(pickle.dumps(profile)) == profile


def test_ledger_direct_expiry_refusal_and_facade_parity() -> None:
    assert vietquant.simulate_scenario is vq_simulation.simulate_scenario
    assert vq_simulation.simulate_scenario is vq_ledger.simulate_scenario
    assert vq_tool.simulate_scenario is vq_ledger.simulate_scenario
    fixture = Path(__file__).resolve().parents[1] / "examples" / "synthetic_expiry.json"
    request = json.loads(fixture.read_text(encoding="utf-8"))
    original = deepcopy(request)
    report = vq_ledger.simulate_scenario(request)
    assert request == original
    assert [event["type"] for event in report["events"]] == ["submit", "fill", "expire", "submit"]
    assert report["accounting"]["economic_pnl_after_fees"] == "9"
    assert report == vietquant.simulate_scenario(request)
    invalid = deepcopy(request)
    invalid["events"][-1]["quantity"] = "0"
    saved_invalid = deepcopy(invalid)
    with pytest.raises(vq_market.SimulationError, match="quantity"):
        vq_ledger.simulate_scenario(invalid)
    assert invalid == saved_invalid and request == original
    assert vq_ledger.simulate_scenario(request) == report


def test_ledger_imports_without_simulator_or_optional_rl(tmp_path: Path) -> None:
    script = """
import sys
import vq_ledger, vq_market
assert vq_ledger.MarketProfile is vq_market.MarketProfile
assert not {'vietquant', 'vq_simulation', 'vq_gymnasium', 'gymnasium', 'numpy'} & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_episode_direct_future_isolation_and_failed_action_retry() -> None:
    assert vq_episode.QuoteTapeEnvironment is vq_simulation.QuoteTapeEnvironment
    assert vq_episode.replay_policy_tape is vq_simulation.replay_policy_tape
    assert vq_tool.replay_policy_tape is vq_episode.replay_policy_tape
    fixture = Path(__file__).resolve().parents[1] / "examples" / "synthetic_episode.json"
    request = json.loads(fixture.read_text(encoding="utf-8"))
    config = {key: value for key, value in request.items() if key != "actions"}
    changed = deepcopy(config)
    changed["quotes"][-1]["price"] = "999"
    environment = vq_episode.QuoteTapeEnvironment(config)
    comparison = vq_episode.QuoteTapeEnvironment(changed)
    initial, _ = environment.reset()
    assert initial["price"] == "100" and initial["position"] == "0"
    before = environment._snapshot_state()
    with pytest.raises(vq_market.SimulationError, match="short selling"):
        environment.step("sell")
    assert environment._snapshot_state() == before
    buy = environment.step("buy")
    assert buy == comparison.step("buy")
    assert buy[0]["cash"] == "799" and buy[1] == "19"
    sell = environment.step("sell")
    assert sell[0]["cash"] == "1018" and sell[1] == "-1"
    assert sell[2] is True and sell[3] is False and sell[4]["economic_pnl"] == "18"


def test_episode_loads_trusted_predecessor_and_progresses() -> None:
    # Synthetic predecessor pickle: do not load untrusted pickle.
    legacy = base64.b64decode(
        "gASVEAQAAAAAAACMDXZxX3NpbXVsYXRpb26UjBRRdW90ZVRhcGVFbnZpcm9ubWVudJSTlCmBlH2UKIwN"
        "X2Nhc2hfaW5pdGlhbJSMB2RlY2ltYWyUjAdEZWNpbWFslJOUjAQxMDAwlIWUUpSMCV9jdXJyZW5jeZSM"
        "BVNZTlRIlIwLX2luc3RydW1lbnSUjA1leGFtcGxlOmFzc2V0lIwJX3F1YW50aXR5lGgIjAEylIWUUpSM"
        "BF9mZWWUaAiMATGUhZRSlIwJX3NsaXBwYWdllGgIjAEwlIWUUpSMCF9wcm9maWxllE6MB19xdW90ZXOU"
        "XZQofZQojAJhdJSMCGRhdGV0aW1llIwIZGF0ZXRpbWWUk5RDCgfpAQYKAAAAAACUaCGMCHRpbWV6b25l"
        "lJOUaCGMCXRpbWVkZWx0YZSTlEsASwBLAIeUUpSFlFKUhpRSlIwMZWZmZWN0aXZlX2F0lGgjQwoH6QEG"
        "CgAAAAAAlGgshpRSlIwMYXZhaWxhYmxlX2F0lGgjQwoH6QEGCgAAAAAAlGgshpRSlIwLaW5nZXN0ZWRf"
        "YXSUaCNDCgfpAQYKAAAAAACUaCyGlFKUjAVwcmljZZRoCIwDMTAwlIWUUpR1fZQoaCBoI0MKB+kBBgsA"
        "AAAAAJRoLIaUUpRoL2gjQwoH6QEGCwAAAAAAlGgshpRSlGgzaCNDCgfpAQYLAAAAAACUaCyGlFKUaDdo"
        "I0MKB+kBBgsAAAAAAJRoLIaUUpRoO2gIjAMxMTCUhZRSlHV9lChoIGgjQwoH6QEGDAAAAAAAlGgshpRS"
        "lGgvaCNDCgfpAQYMAAAAAACUaCyGlFKUaDNoI0MKB+kBBgwAAAAAAJRoLIaUUpRoN2gjQwoH6QEGDAAA"
        "AAAAlGgshpRSlGg7aAiMAzEyMJSFlFKUdWWMCl9tYXhfc3RlcHOUTowGX2luZGV4lEsBjAVfY2FzaJRo"
        "CIwDNzk5lIWUUpSMCV9wb3NpdGlvbpRoCIwBMpSFlFKUjAdfZXZlbnRzlF2UKH2UKIwCaWSUjAhzdWJt"
        "aXQtMJSMBHR5cGWUjAZzdWJtaXSUaCCMGTIwMjUtMDEtMDZUMTA6MDA6MDArMDA6MDCUjAhzZXF1ZW5j"
        "ZZRLAIwIb3JkZXJfaWSUjAEwlIwEc2lkZZSMA2J1eZSMCHF1YW50aXR5lIwBMpR1fZQoaGyMBmZpbGwt"
        "MJRobowEZmlsbJRoIGhwaHFLAWhyaHNodowBMpRoO4wDMTAwlIwDZmVllIwBMZRoL4wZMjAyNS0wMS0w"
        "NlQxMDowMDowMCswMDowMJRoM4wZMjAyNS0wMS0wNlQxMDowMDowMCswMDowMJRoN4wZMjAyNS0wMS0w"
        "NlQxMDowMDowMCswMDowMJR1ZYwFX2RvbmWUiXViLg=="
    )
    environment = pickle.loads(legacy)
    assert type(environment) is vq_episode.QuoteTapeEnvironment
    assert environment._observation() == {
        "at": "2025-01-06T11:00:00+00:00",
        "price": "110",
        "cash": "799",
        "position": "2",
    }
    observation, reward, terminated, truncated, info = environment.step("sell")
    assert observation["cash"] == "1018" and observation["position"] == "0"
    assert reward == "-1" and terminated and not truncated
    assert info["economic_pnl"] == "18"


def test_episode_imports_without_stream_or_optional_rl(tmp_path: Path) -> None:
    script = """
import sys
import vq_episode, vq_ledger
assert vq_episode.simulate_scenario is vq_ledger.simulate_scenario
assert not {'vietquant', 'vq_simulation', 'vq_gymnasium', 'gymnasium', 'numpy'} & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_snapshot_module_roundtrip_group_and_strict_json_boundaries() -> None:
    series = vq_core.ResourceRef("series", "synthetic", "CPI", "v1")
    header = "period,revision,effective_at,available_at,ingested_at,value\n"
    first_row = "2025-01,r1,2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,42\n"
    second_row = "2025-02,r1,2025-02-01T00:00:00Z,2025-02-01T00:00:00Z,2025-02-01T00:00:00Z,43\n"
    raw = (header + first_row).encode()
    first, quality = vq_snapshot.encode_temporal_snapshot(raw, series, {})
    second, _ = vq_snapshot.encode_temporal_snapshot((header + second_row).encode(), series, {})
    assert first == vietquant.encode_temporal_snapshot(raw, series, {})[0]
    assert quality["row_count"] == 1
    decoded_series, mapping, recovered, rows = vq_snapshot.decode_temporal_snapshot(first)
    assert decoded_series == series and recovered == raw and len(rows) == 1
    group_series, group_mapping, group_rows = vq_snapshot._decode_temporal_snapshot_group(
        [first, second]
    )
    assert group_series == series and group_mapping == mapping and len(group_rows) == 2
    with pytest.raises(ValueError, match="unique"):
        vq_snapshot._decode_temporal_snapshot_group([first, first])
    conflicting_row = first_row.replace(
        "2025-01-01T00:00:00Z,2025-01-01T00:00:00Z,42",
        "2025-01-02T00:00:00Z,2025-01-02T00:00:00Z,43",
    )
    conflicting, _ = vq_snapshot.encode_temporal_snapshot(
        (header + conflicting_row).encode(), series, {}
    )
    with pytest.raises(ValueError, match="duplicate revisions"):
        vq_snapshot._decode_temporal_snapshot_group([first, conflicting])
    with pytest.raises(ValueError, match="noncanonical"):
        vq_snapshot.decode_temporal_snapshot(first + b" ")
    duplicate_key = first.replace(b'{"csv_base64":', b'{"schema":"duplicate","csv_base64":', 1)
    with pytest.raises(ValueError, match="duplicate JSON object key"):
        vq_snapshot.decode_temporal_snapshot(duplicate_key)
    assert vq_json._load_strict_json(json.dumps({"label": "Việt Nam"})) == {"label": "Việt Nam"}
    with pytest.raises(ValueError, match="invalid Unicode"):
        vq_json._load_strict_json('{"label":"\\ud800"}')


def test_research_run_direct_module_retains_time_and_quality_boundaries() -> None:
    fixture = Path(__file__).resolve().parents[1] / "examples" / "synthetic_temporal_prices.csv"
    csv = fixture.read_text(encoding="utf-8")
    changed_csv = csv.replace(",999\n", ",888\n")
    assert changed_csv != csv
    series = vietquant.ResourceRef("series", "synthetic", "CPI", "v1")
    rows = vq_data.load_temporal_csv(io.StringIO(csv), series)
    changed_rows = vq_data.load_temporal_csv(io.StringIO(changed_csv), series)
    decisions = [datetime(2025, 1, day, 10, tzinfo=UTC) for day in range(1, 8)]
    report = vq_research.research_run(rows, series, decisions, test_size=2, causal_window=2)
    facade = vietquant.research_run(rows, series, decisions, test_size=2, causal_window=2)
    changed = vq_research.research_run(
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
        vq_research.research_run(
            rows,
            series,
            decisions,
            test_size=2,
            quality_policy={"reject_on": ["out_of_range"], "minimum": "0", "maximum": "500"},
        )
    ends = [decisions[3], *decisions[1:]]
    folds = vq_research.walk_forward_folds(decisions, ends, train_size=3, test_size=2)
    assert decisions[0].isoformat() in folds["folds"][0]["purged"]
    assert folds == vietquant.walk_forward_folds(decisions, ends, train_size=3, test_size=2)
    with pytest.raises(ValueError, match="label_end cannot precede"):
        vq_research.walk_forward_folds(
            decisions, [decisions[0] - timedelta(seconds=1), *ends[1:]], train_size=3, test_size=2
        )


def test_manifest_module_replays_pinned_csv_and_rejects_changed_bytes() -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    manifest = json.loads((examples / "synthetic_causal_manifest.json").read_text(encoding="utf-8"))
    raw = (examples / "synthetic_temporal_prices.csv").read_bytes()
    report = vq_manifest.research_from_manifest(manifest, raw)
    assert report == vietquant.research_from_manifest(manifest, raw)
    assert vq_manifest.research_from_manifest(report["run_request"], raw) == report
    with pytest.raises(ValueError, match="digest mismatch"):
        vq_manifest.research_from_manifest(manifest, raw + b"\n")


def test_temporal_store_direct_backfill_retention_and_retry(tmp_path: Path) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    inputs = [
        (examples / "synthetic_temporal.csv").read_bytes(),
        (examples / "synthetic_temporal_backfill.csv").read_bytes(),
    ]
    series = vq_core.ResourceRef("series", "synthetic", "CPI", "v1")
    manifest = {
        "schema": "vietquant.temporal-backfill.v1",
        "series": series.to_dict(),
        "inputs": [sha256(raw).hexdigest() for raw in inputs],
        "batch_size": 1,
    }
    database = tmp_path / "snapshots.sqlite"
    vq_store.create_store(database, retain_local=True)
    before = database.read_bytes()
    with pytest.raises(vq_store.StoreError, match="retention intent"):
        vq_temporal_store.store_temporal_backfill(database, manifest, inputs)
    assert database.read_bytes() == before
    first = vq_temporal_store.store_temporal_backfill(database, manifest, inputs, retain_local=True)
    assert not first["complete"] and first["next_index"] == 1
    inspected = vietquant.store_temporal_backfill(database, manifest, inputs, inspect_only=True)
    assert inspected["next_index"] == 1
    final = vq_temporal_store.store_temporal_backfill(database, manifest, inputs, retain_local=True)
    assert final["complete"] and [item["created_this_call"] for item in final["items"]] == [
        False,
        True,
    ]
    retry = vq_temporal_store.store_temporal_backfill(database, manifest, inputs, retain_local=True)
    assert retry["complete"] and not any(item["created_this_call"] for item in retry["items"])
    assert [vq_store.get_snapshot(database, item["snapshot_id"]) for item in retry["items"]] == [
        vq_snapshot.encode_temporal_snapshot(raw, series, {})[0] for raw in inputs
    ]


def test_direct_store_handler_matches_facade_and_refuses_without_mutation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    raw = (examples / "synthetic_temporal.csv").read_bytes()
    csv_path = tmp_path / "data.csv"
    csv_path.write_bytes(raw)
    database = tmp_path / "snapshots.sqlite"
    parser = vq_cli_parser.build_parser()
    init = ["store-init", str(database), "--retain-local"]
    assert vq_cli_store.run_store(parser.parse_args(init)) == 0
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
        assert vq_cli_store.run_store(parser.parse_args(command)) == expected_exit
        direct = capsys.readouterr()
        assert vietquant.main(command) == expected_exit
        assert capsys.readouterr() == direct
        if expected_exit:
            assert direct.out == "" and "local snapshot operation refused" in direct.err
        else:
            assert json.loads(direct.out)["csv"] == raw.decode()
        assert database.read_bytes() == before


def test_store_cli_module_does_not_import_facade_or_optional_rl(tmp_path: Path) -> None:
    script = """
import sys
import vq_cli_store
assert not {'vietquant', 'vq_simulation', 'gymnasium', 'numpy'} & sys.modules.keys()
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
    parser = vq_cli_parser.build_parser()
    missing = tmp_path / "missing.csv"
    cases = [
        (
            vq_cli_research.run_csv_research,
            ["asof", str(source), *series_args, "--at", "2025-01-06T00:00:00Z"],
            0,
        ),
        (
            vq_cli_research.run_csv_research,
            ["asof", str(missing), *series_args, "--at", "2025-01-06T00:00:00Z"],
            2,
        ),
        (vq_cli_research.run_manifest, ["research-run", str(manifest), str(csv)], 0),
        (vq_cli_research.run_manifest, ["research-run", str(manifest), str(missing)], 2),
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


def test_research_cli_module_does_not_import_facade_or_optional_rl(tmp_path: Path) -> None:
    script = """
import sys
import vq_cli_research
assert not {'vietquant', 'vq_simulation', 'gymnasium', 'numpy'} & sys.modules.keys()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_cli_parser_preserves_group_order_and_requires_one_backfill_mode(tmp_path: Path) -> None:
    parser = vq_cli_parser.build_parser()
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
    assert vq_cli_strategy.run_temporal_strategy(vq_cli_parser.build_parser().parse_args(args)) == 0
    direct = capsys.readouterr()
    assert not direct.err and json.loads(direct.out)["economic_pnl"] == "-36"
    assert vietquant.main(args) == 0
    assert capsys.readouterr() == direct

    profile = tmp_path / "profile.json"
    profile.write_text('{"name":"first","name":"second"}', encoding="utf-8")
    invalid = [*args, "--profile", str(profile)]
    before = profile.read_bytes()
    assert (
        vq_cli_strategy.run_temporal_strategy(vq_cli_parser.build_parser().parse_args(invalid)) == 2
    )
    direct_error = capsys.readouterr()
    assert not direct_error.out and "duplicate JSON object key" in direct_error.err
    assert vietquant.main(invalid) == 2
    assert capsys.readouterr() == direct_error and profile.read_bytes() == before


def test_shared_cli_mapping_refuses_duplicate_without_touching_input() -> None:
    assert vietquant._column_mapping is vq_cli_common._column_mapping
    columns = ["value=close", "available_at=published"]
    assert vq_cli_common._column_mapping(columns) == {"value": "close", "available_at": "published"}
    invalid = [*columns, "value=other"]
    with pytest.raises(ValueError, match="unique FIELD=CSV_COLUMN"):
        vq_cli_common._column_mapping(invalid)
    assert invalid == ["value=close", "available_at=published", "value=other"]


def test_local_tool_direct_dispatch_research_and_refusals(tmp_path: Path) -> None:
    examples = Path(__file__).resolve().parents[1] / "examples"
    manifest = json.loads((examples / "synthetic_causal_manifest.json").read_text(encoding="utf-8"))
    text = (examples / "synthetic_temporal_prices.csv").read_text(encoding="utf-8")
    request = {"method": "research_from_manifest", "params": {"manifest": manifest, "csv": text}}
    result = vq_tool.invoke_local_tool(request)
    assert result == vq_manifest.research_from_manifest(manifest, text.encode())
    assert result == vietquant.invoke_local_tool(request)
    capabilities = vq_tool.invoke_local_tool({"method": "capabilities", "params": {}})
    assert "research_from_manifest" in capabilities["methods"]
    assert "submit_order" not in capabilities["methods"]
    with pytest.raises(ValueError, match="unknown method"):
        vq_tool.invoke_local_tool({"method": "submit_order", "params": {"path": str(tmp_path)}})
    with pytest.raises(ValueError, match="invalid Unicode"):
        vq_tool.invoke_local_tool({"method": "capabilities", "params": {"value": "\ud800"}})
    group_manifest = json.loads(
        (examples / "synthetic_group_research_manifest.json").read_text(encoding="utf-8")
    )
    with pytest.raises(ValueError, match="base64 must be canonical"):
        vq_tool.invoke_local_tool(
            {
                "method": "research_from_manifest",
                "params": {"manifest": group_manifest, "snapshots_base64": ["YR==", "YQ=="]},
            }
        )
    assert list(tmp_path.iterdir()) == []


def test_reads_trusted_pickles_created_by_pre_refactor_installed_wheel() -> None:
    # Static synthetic protocol-4 bytes from the preceding Python 3.11 installed wheel;
    # pickle must never be used to load untrusted or user-provided input.
    samples = [
        "gASVRQAAAAAAAACMCXZpZXRxdWFudJSMC1Jlc291cmNlUmVmlJOUKYGUXZQojAZzZXJpZXOU"
        "jAlzeW50aGV0aWOUjANDUEmUjAJ2MZRlYi4=",
        "gASV4wAAAAAAAACMCXZpZXRxdWFudJSMC09ic2VydmF0aW9ulJOUKYGUXZQoaACMC1Jlc291"
        "cmNlUmVmlJOUKYGUXZQojAZzZXJpZXOUjAlzeW50aGV0aWOUjANDUEmUjAJ2MZRlYowHMjAy"
        "NS0wMZSMAnIxlIwIZGF0ZXRpbWWUjAhkYXRldGltZZSTlEMKB+kBAQAAAAAAAJRoD4wIdGlt"
        "ZXpvbmWUk5RoD4wJdGltZWRlbHRhlJOUSwBLAEsAh5RSlIWUUpSGlFKUjAdkZWNpbWFslIwH"
        "RGVjaW1hbJSTlIwCNDKUhZRSlGViLg==",
        "gASVTgAAAAAAAACMCXZpZXRxdWFudJSMCkNhcGFiaWxpdHmUk5QpgZRdlChoAIwQQ2FwYWJp"
        "bGl0eVN0YXR1c5STlIwJc3VwcG9ydGVklIWUUpSMAJRlYi4=",
        "gASVCQEAAAAAAACMCXZpZXRxdWFudJSME1RlbXBvcmFsT2JzZXJ2YXRpb26Uk5QpgZRdlCho"
        "AIwLT2JzZXJ2YXRpb26Uk5QpgZRdlChoAIwLUmVzb3VyY2VSZWaUk5QpgZRdlCiMBnNlcmll"
        "c5SMCXN5bnRoZXRpY5SMA0NQSZSMAnYxlGVijAcyMDI1LTAxlIwCcjGUjAhkYXRldGltZZSM"
        "CGRhdGV0aW1llJOUQwoH6QEBAAAAAAAAlGgTjAh0aW1lem9uZZSTlGgTjAl0aW1lZGVsdGGU"
        "k5RLAEsASwCHlFKUhZRSlIaUUpSMB2RlY2ltYWyUjAdEZWNpbWFslJOUjAI0MpSFlFKUZWJo"
        "IGggZWIu",
    ]
    series = vietquant.ResourceRef("series", "synthetic", "CPI", "v1")
    instant = datetime(2025, 1, 1, tzinfo=UTC)
    observation = vietquant.Observation(series, "2025-01", "r1", instant, Decimal("42"))
    expected = [
        series,
        observation,
        vietquant.Capability(vietquant.CapabilityStatus.SUPPORTED),
        vietquant.TemporalObservation(observation, instant, instant),
    ]
    assert [pickle.loads(base64.b64decode(item)) for item in samples] == expected
    assert vietquant.latest_observations([expected[1]], series, instant) == (observation,)
