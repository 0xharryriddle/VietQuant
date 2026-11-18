#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
command -v uv >/dev/null || { printf '%s\n' 'uv is required' >&2; exit 1; }
case "${VIETQUANT_VERIFY_RL:-0}" in
  0) rl_extra=();;
  1) rl_extra=(--extra rl);;
  *) printf '%s\n' 'VIETQUANT_VERIFY_RL must be 0 or 1.' >&2; exit 1;;
esac

scratch_root="${RUNNER_TEMP:-${TMPDIR:-}}"
if [[ -z "$scratch_root" || ! -d "$scratch_root" ]]; then
  printf '%s\n' 'Set TMPDIR or RUNNER_TEMP to an existing scratch directory.' >&2
  exit 1
fi
project_root="$(pwd -P)"
scratch_root="$(cd -- "$scratch_root" && pwd -P)"
if [[ "$scratch_root" == "$project_root" || "$scratch_root" == "$project_root/"* ]]; then
  printf '%s\n' 'Scratch directory must be outside the project source tree.' >&2
  exit 1
fi

uv sync --locked --group dev ${rl_extra[@]+"${rl_extra[@]}"}
uv run --locked --no-sync ruff check pyproject.toml src tests tools examples/declared_temporal_adapter/src
uv run --locked --no-sync ruff format --check src tests tools examples/declared_temporal_adapter/src
uv run --locked --no-sync python tools/pytest_execution_guard.py

scratch="$(mktemp -d "${scratch_root%/}/vietquant-verify.XXXXXXXX")"
printf 'Build and clean-install workspace: %s\n' "$scratch"
uv build --no-build-isolation --python .venv/bin/python --out-dir "$scratch/dist"
uv run --locked --no-sync python tools/check_artifacts.py "$scratch/dist"
uv venv --python .venv/bin/python "$scratch/clean-venv"
uv pip install --python "$scratch/clean-venv/bin/python" --no-deps --no-index "$scratch"/dist/*.whl
uv build examples/declared_temporal_adapter --wheel --no-build-isolation \
  --python .venv/bin/python --out-dir "$scratch/example-dist"
uv pip install --python "$scratch/clean-venv/bin/python" --no-deps --no-index "$scratch"/example-dist/*.whl
(
  cd "$scratch"
  unset PYTHONPATH
  "$scratch/clean-venv/bin/vietquant" doctor --json > doctor.json
  "$scratch/clean-venv/bin/python" -m vietquant --version > module-version.txt
  "$scratch/clean-venv/bin/python" -m vietquant doctor --json > module-doctor.json
  "$scratch/clean-venv/bin/python" -c '
import json
from importlib.metadata import version
from pathlib import Path

installed = version("vietquant")
console = json.loads(Path("doctor.json").read_text(encoding="utf-8"))
module = json.loads(Path("module-doctor.json").read_text(encoding="utf-8"))
module_version = Path("module-version.txt").read_text(encoding="utf-8").strip()
if console.get("package") != {"name": "vietquant", "version": installed}:
    raise SystemExit("wheel console metadata mismatch")
if module_version != f"vietquant {installed}":
    raise SystemExit("wheel module version mismatch")
if module != console:
    raise SystemExit("wheel module and console doctor output mismatch")
print("Wheel clean-install, console and module CLI: OK", installed)
'
  "$scratch/clean-venv/bin/python" -I -c '
import sys
import base64
import pickle
from datetime import UTC, datetime
from decimal import Decimal
from io import StringIO
from pathlib import Path
from threading import Event
import vietquant as module
import vq_cli_common, vq_cli_parser, vq_cli_research, vq_cli_store, vq_cli_strategy, vq_core, vq_data, vq_episode, vq_json, vq_ledger, vq_manifest, vq_market, vq_quality, vq_research, vq_simulation, vq_snapshot, vq_stream_journal, vq_temporal_backtest, vq_temporal_store, vq_tool
from vietquant import (
    Capability, CapabilityStatus, Observation, ResourceRef, assess_capabilities, latest_observations,
)

if not Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit("capability module is not from the installed wheel")
for part in (vq_cli_common, vq_cli_parser, vq_cli_research, vq_cli_store, vq_cli_strategy, vq_core, vq_data, vq_episode, vq_json, vq_ledger, vq_manifest, vq_market, vq_quality, vq_research, vq_simulation, vq_snapshot, vq_stream_journal, vq_temporal_backtest, vq_temporal_store, vq_tool):
    if not Path(part.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit("extracted module is not from the installed wheel")
if (module.ResourceRef is not vq_core.ResourceRef
        or module.load_temporal_csv is not vq_data.load_temporal_csv
        or module.NegotiatedTemporalAdapterRegistry is not vq_data.NegotiatedTemporalAdapterRegistry
        or module.temporal_quality is not vq_quality.temporal_quality
        or module.decision_research is not vq_research.decision_research
        or module.research_run is not vq_research.research_run
        or module.walk_forward_folds is not vq_research.walk_forward_folds
        or module.research_from_manifest is not vq_manifest.research_from_manifest
        or module.encode_temporal_snapshot is not vq_snapshot.encode_temporal_snapshot
        or module.decode_temporal_snapshot is not vq_snapshot.decode_temporal_snapshot
        or module.invoke_local_tool is not vq_tool.invoke_local_tool
        or module.append_stream_journal is not vq_stream_journal.append_stream_journal
        or module.store_temporal_batch is not vq_temporal_store.store_temporal_batch
        or module.store_temporal_backfill is not vq_temporal_store.store_temporal_backfill
        or vq_simulation.MarketProfile is not vq_market.MarketProfile
        or vq_simulation.SimulationError is not vq_market.SimulationError
        or vq_simulation.simulate_scenario is not vq_ledger.simulate_scenario
        or vq_simulation.QuoteTapeEnvironment is not vq_episode.QuoteTapeEnvironment
        or vq_simulation.replay_policy_tape is not vq_episode.replay_policy_tape
        or module.simulate_scenario is not vq_ledger.simulate_scenario
        or module._build_parser is not vq_cli_parser.build_parser
        or module._column_mapping is not vq_cli_common._column_mapping
        or module._run_manifest is not vq_cli_research.run_manifest
        or module._run_csv_research is not vq_cli_research.run_csv_research
        or module._run_store is not vq_cli_store.run_store
        or module._run_temporal_strategy is not vq_cli_strategy.run_temporal_strategy
        or module.backtest_temporal_observations is not vq_temporal_backtest.backtest_temporal_observations):
    raise SystemExit("wheel public facade is not wired to the extracted modules")
# Trusted synthetic pickle produced by the preceding installed wheel; never load untrusted pickle.
legacy = base64.b64decode("gASVRQAAAAAAAACMCXZpZXRxdWFudJSMC1Jlc291cmNlUmVmlJOUKYGUXZQojAZzZXJpZXOUjAlzeW50aGV0aWOUjANDUEmUjAJ2MZRlYi4=")
if pickle.loads(legacy) != ResourceRef("series", "synthetic", "CPI", "v1"):
    raise SystemExit("wheel could not read the trusted pre-refactor ResourceRef")
# Trusted synthetic MarketProfile from the installed predecessor, not external input.
profile_pickle = base64.b64decode("gASV4gAAAAAAAACMDXZxX3NpbXVsYXRpb26UjA1NYXJrZXRQcm9maWxllJOUKYGUXZQojAlzeW50aGV0aWOUjAJ2MZSMCGRhdGV0aW1llIwIZGF0ZXRpbWWUk5RDCgfpAQEAAAAAAACUaAeMCHRpbWV6b25llJOUaAeMCXRpbWVkZWx0YZSTlEsASwBLAIeUUpSFlFKUhpRSlGgJQwoH6QEDAAAAAAAAlGgShpRSlGgJQwoH6QEBCQAAAAAAlGgShpRSlGgJQwoH6QEBCwAAAAAAlGgShpRSlIaUhZSMBDAuMDWUjAMwLjWUZWIu")
profile = pickle.loads(profile_pickle)
if type(profile) is not vq_market.MarketProfile or not profile.is_open(datetime(2025, 1, 1, 9, tzinfo=UTC)):
    raise SystemExit("wheel could not use trusted predecessor MarketProfile")
profile.require_fill(datetime(2025, 1, 1, 9, tzinfo=UTC), Decimal("1.5"), Decimal("100.05"))
declared = {"prices": Capability(CapabilityStatus.SUPPORTED)}
missing = assess_capabilities(["prices", "orderbook"], declared)
if missing.status is not CapabilityStatus.UNKNOWN or missing.findings[1].reason != "not declared":
    raise SystemExit("wheel capability missing control failed")
supported = assess_capabilities(["prices"], declared)
if supported.status is not CapabilityStatus.SUPPORTED:
    raise SystemExit("wheel capability supported control failed")
registry = module.NegotiatedTemporalAdapterRegistry()
declaration = module.TemporalAdapterDeclaration(
    "synthetic", "1", module.TEMPORAL_ADAPTER_INTERFACE,
    (("temporal", Capability(CapabilityStatus.SUPPORTED)),))
calls = []
def loader(stream, series):
    calls.append(series)
    return module.load_temporal_csv(stream, series)
registry.register(declaration, loader)
series = ResourceRef("series", "fixture", "macro", "1")
text = ("period,revision,effective_at,available_at,ingested_at,value\n"
        "2025-01,r1,2025-01-01T00:00:00Z,2025-01-02T00:00:00Z,"
        "2025-01-02T00:00:00Z,100\n")
stream = StringIO(text)
try:
    registry.load("synthetic", "1", stream, series, required=["missing"])
except module.AdapterNegotiationError as exc:
    if exc.assessment.status is not CapabilityStatus.UNKNOWN:
        raise SystemExit("wheel adapter missing declaration reported incorrectly")
else:
    raise SystemExit("wheel adapter accepted an undeclared capability")
if calls or stream.tell():
    raise SystemExit("wheel adapter invoked loader or consumed input before refusal")
rows = registry.load("synthetic", "1", stream, series, required=["temporal"])
if len(rows) != 1 or rows[0].observation.value != Decimal("100") or calls != [series]:
    raise SystemExit("wheel adapter supported declaration failed")
cancel = Event()
cancel.set()
cancelled_stream = StringIO(text)
try:
    registry.load("synthetic", "1", cancelled_stream, series, required=["temporal"], cancel=cancel)
except module.AdapterLoadCancelled:
    pass
else:
    raise SystemExit("wheel adapter ignored pre-set cancellation")
if cancelled_stream.tell() or calls != [series]:
    raise SystemExit("wheel cancellation consumed input or invoked loader")
cancel.clear()
retry_rows = registry.load("synthetic", "1", cancelled_stream, series,
                           required=["temporal"], cancel=cancel)
if retry_rows != rows or calls != [series, series]:
    raise SystemExit("wheel adapter did not load after cancellation was cleared")
print("Wheel cooperative adapter cancellation: OK")
print("Wheel declared adapter negotiation: OK")
reference = ResourceRef("dataset", "synthetic", "observations", "v1")
if ResourceRef.from_dict(reference.to_dict()) != reference:
    raise SystemExit("wheel resource reference roundtrip failed")
if reference == ResourceRef("dataset", "synthetic", "observations", "v2"):
    raise SystemExit("wheel resource reference version control failed")
first = Observation(reference, "2024-12", "v1", datetime(2025, 1, 5, tzinfo=UTC), Decimal("100"))
later = Observation(reference, "2024-12", "v2", datetime(2025, 1, 7, tzinfo=UTC), Decimal("103"))
if latest_observations([first, later], reference, datetime(2025, 1, 6, tzinfo=UTC)) != (first,):
    raise SystemExit("wheel point-in-time consumer saw a future revision")
if latest_observations([first, later], reference, datetime(2025, 1, 7, tzinfo=UTC)) != (later,):
    raise SystemExit("wheel point-in-time boundary control failed")
print("Wheel capability consumer: OK")
'
  "$scratch/clean-venv/bin/python" -I -c '
import importlib.metadata
import json
import subprocess
import sys
from io import StringIO
from pathlib import Path
import vietquant as v
import vq_example_adapters as example

for module in (v, example):
    if not Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit("adapter example or core did not come from installed wheels")
if importlib.metadata.version("vietquant-example-temporal-adapters") != "0.0.0.dev0":
    raise SystemExit("installed adapter example metadata mismatch")
run = subprocess.run([sys.executable, "-I", "-m", "vq_example_adapters"],
                     capture_output=True, text=True, check=True)
report = json.loads(run.stdout)
expected = {"macro": ("100", "101"), "price": ("50", "51")}
if (report["mode"] != "synthetic_external_adapter_demo"
        or any((report["profiles"][k]["train_value"], report["profiles"][k]["test_value"]) != values
               for k, values in expected.items())):
    raise SystemExit("installed adapter example did not replay synthetic revisions")
registry = v.NegotiatedTemporalAdapterRegistry()
name = example.register_adapter(registry, "price")
series = v.ResourceRef("series", "fixture", "price", "1")
stream = StringIO("sentinel")
for capability, status in (("orderbook", v.CapabilityStatus.UNSUPPORTED),
                           ("missing", v.CapabilityStatus.UNKNOWN)):
    try:
        registry.load(name, example.ADAPTER_VERSION, stream, series, required=[capability])
    except v.AdapterNegotiationError as exc:
        if exc.assessment.status is not status:
            raise SystemExit("adapter example refusal returned incorrect assessment")
    else:
        raise SystemExit("adapter example accepted unsupported capability")
    if stream.tell():
        raise SystemExit("adapter example read input before capability refusal")
print("Separate installed adapter example: OK")
'
  "$scratch/clean-venv/bin/python" -I -c '
import json
import io
import os
import subprocess
import sys
from pathlib import Path
import vq_tool_session as session_module

if not Path(session_module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit("tool session did not come from installed wheel")
stream = {"source": "fixture", "events": [{"type": "snapshot", "sequence": 1,
    "event_at": "2025-01-01T00:00:00Z", "received_at": "2025-01-01T00:00:00Z", "value": "5"}]}
requests = [{"method": "capabilities", "params": {}}, {"method": "submit_order", "params": {}},
            {"method": "stream_replay", "params": stream}]
wire = "".join(json.dumps(request) + "\n" for request in requests)
args = ["tool-session", "--allow", "capabilities", "--allow", "stream_replay", "--max-attempts", "3"]
for command in ([str(Path(sys.executable).with_name("vietquant")), *args],
                [sys.executable, "-I", "-m", "vietquant", *args]):
    run = subprocess.run(command, input=wire, text=True, capture_output=True, check=True)
    responses = [json.loads(line) for line in run.stdout.splitlines()]
    if (run.stderr or len(responses) != 3
            or responses[0]["result"]["methods"] != ["capabilities", "stream_replay"]
            or responses[1]["error"]["code"] != "method_not_allowed"
            or responses[2]["result"]["events"][0]["value"] != "5"
            or [item["remaining"] for item in responses] != [2, 1, 0]):
        raise SystemExit("wheel tool-session execution or refusal failed")
    raw = json.dumps(requests[0]).encode("utf-8") + b"\n\xff\n"
    bad = subprocess.run(command, input=raw, capture_output=True)
    frames = [json.loads(line) for line in bad.stdout.splitlines()]
    if (bad.returncode != 2 or bad.stderr or len(frames) != 2
            or not frames[0]["ok"] or frames[0]["remaining"] != 2
            or frames[1] != {"ok": False, "error": {"code": "invalid_request"}, "remaining": 1}):
        raise SystemExit("wheel tool-session malformed UTF-8 framing failed")
    if hasattr(os, "set_blocking"):
        read_fd, write_fd = os.pipe()
        os.set_blocking(read_fd, False)
        os.write(write_fd, json.dumps(requests[0]).encode("utf-8"))
        child = subprocess.Popen(command, stdin=read_fd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        os.close(read_fd)
        try:
            premature, error = child.communicate(timeout=10)
        finally:
            os.close(write_fd)
            if child.poll() is None:
                child.kill()
                child.communicate()
        if (child.returncode != 2 or premature
                or error != b"vietquant: error: tool-session input would block\n"):
            raise SystemExit("wheel tool-session dispatched an incomplete nonblocking frame")
    utf16_env = dict(os.environ, PYTHONIOENCODING="utf-16:strict")
    utf16_wire = json.dumps(requests[0]).encode("utf-8") + b"\n"
    utf16_stdio = subprocess.run(command, input=utf16_wire, capture_output=True, env=utf16_env)
    try:
        stable = json.loads(utf16_stdio.stdout.decode("utf-8"))
    except (ValueError, UnicodeError):
        raise SystemExit("wheel tool-session stdout is not UTF-8 JSONL") from None
    if utf16_stdio.returncode != 0 or utf16_stdio.stderr or not stable["ok"]:
        raise SystemExit("wheel tool-session stdout is not UTF-8 JSONL")
class ShortWriter(io.StringIO):
    def write(self, value):
        return super().write(value[:1])
source = io.BytesIO(json.dumps(requests[0]).encode("utf-8") + b"\n")
output = ShortWriter()
session = session_module.LocalToolSession(["capabilities"], max_attempts=1)
if (session_module.run_tool_session(session, source, output) != 0
        or not json.loads(output.getvalue())["ok"] or source.closed or output.closed):
    raise SystemExit("wheel tool-session short-write handling failed")
session = session_module.LocalToolSession(["stream_replay"], max_attempts=2)
dispatch = session_module.invoke_local_tool
def injected_dispatch(request):
    if request["params"].get("inject_bad_result"):
        return {"canary": "not-for-output", "value": float("nan")}
    return dispatch(request)
session_module.invoke_local_tool = injected_dispatch
try:
    failed = session.handle_line(json.dumps({"method": "stream_replay", "params": {"inject_bad_result": True}}))
    good = session.handle_line(json.dumps(requests[2]))
finally:
    session_module.invoke_local_tool = dispatch
if (failed != {"ok": False, "error": {"code": "operation_failed"}, "remaining": 1}
        or not good["ok"] or good["remaining"] != 0 or "not-for-output" in json.dumps(failed)):
    raise SystemExit("wheel tool-session result serialization failure classification failed")
print("Wheel tool-session: OK")
'
  "$scratch/clean-venv/bin/python" -I -c '
import csv
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

fixture = Path("synthetic-input.csv")
with fixture.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["kind", "namespace", "name", "version", "period", "revision", "available_at", "value"])
    writer.writerow(["series", "fixture", "CPI", "v1", "2024-12", "r1", "2025-01-05T00:00:00Z", "100"])
    writer.writerow(["series", "fixture", "CPI", "v1", "2024-12", "r2", "2025-01-07T00:00:00Z", "103"])
cli = Path(sys.executable).with_name("vietquant")
base = [str(cli), "asof", str(fixture), "--kind", "series", "--namespace", "fixture", "--name", "CPI", "--version", "v1", "--at"]
for cutoff, expected in (("2025-01-06T00:00:00Z", "r1"), ("2025-01-08T00:00:00Z", "r2")):
    run = subprocess.run([*base, cutoff], capture_output=True, text=True, check=True)
    if json.loads(run.stdout)["observations"][0]["revision"] != expected:
        raise SystemExit("wheel asof CLI selected the wrong revision")
bad = subprocess.run([*base, "2025-01-06T00:00:00"], capture_output=True, text=True)
if bad.returncode == 0 or bad.stdout:
    raise SystemExit("wheel asof CLI accepted a cutoff without UTC offset")
too_precise = subprocess.run([*base, "2025-01-06T00:00:00.1234569Z"], capture_output=True, text=True)
if too_precise.returncode != 2 or too_precise.stdout:
    raise SystemExit("wheel asof CLI accepted a sub-microsecond cutoff")
print("Wheel CSV asof CLI: OK")
root = Path(sys.argv[1])
common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]
research = subprocess.run(
    [str(cli), "research", str(root / "examples/synthetic_temporal.csv"), *common,
     "--at", "2025-01-06T00:00:00Z", "--at", "2025-01-08T00:00:00Z", "--test-size", "1"],
    capture_output=True, text=True, check=True,
)
research_report = json.loads(research.stdout)
if (research_report["train"][0]["observations"][-1]["revision"] != "r1"
        or research_report["test"][0]["observations"][-1]["revision"] != "r2"):
    raise SystemExit("wheel research CLI failed decision-time revision control")
manifest_file = root / "examples/synthetic_research_manifest.json"
manifest = json.loads(manifest_file.read_text())
csv_path = root / "examples/synthetic_temporal.csv"
manifest_command = [str(cli), "research-run", str(manifest_file), str(csv_path)]
report = json.loads(subprocess.run(manifest_command, capture_output=True, text=True, check=True).stdout)
if (report["train"][0]["observations"][-1]["revision"] != "r1"
        or report["test"][0]["observations"][-1]["revision"] != "r2"):
    raise SystemExit("wheel manifest did not reconstruct expected revisions")
resolved = Path("resolved-research-manifest.json")
resolved.write_text(json.dumps(report["run_request"]))
repeat = json.loads(subprocess.run([str(cli), "research-run", str(resolved), str(csv_path)],
                                   capture_output=True, text=True, check=True).stdout)
tool_request = {"method": "research_from_manifest", "params": {"manifest": manifest, "csv": csv_path.read_text()}}
tool = subprocess.run([str(cli), "tool"], input=json.dumps(tool_request), capture_output=True, text=True, check=True)
changed = Path("manifest-changed-input.csv")
changed.write_bytes(csv_path.read_bytes() + b"\n")
denied = subprocess.run([str(cli), "research-run", str(manifest_file), str(changed)], capture_output=True, text=True)
if report != repeat or json.loads(tool.stdout) != {"ok": True, "result": report} or denied.returncode != 2 or denied.stdout:
    raise SystemExit("wheel research manifest parity, rerun or mismatch rejection failed")
print("Wheel content-pinned research manifest: OK")
causal_manifest = root / "examples/synthetic_causal_manifest.json"
causal_csv = root / "examples/synthetic_temporal_prices.csv"
causal = json.loads(subprocess.run([str(cli), "research-run", str(causal_manifest), str(causal_csv)],
                                   capture_output=True, text=True, check=True).stdout)
causal_request = {"method": "research", "params": {**json.loads(causal_manifest.read_text())}}
causal_request["params"].pop("schema")
causal_request["params"].pop("input")
causal_request["params"]["csv"] = causal_csv.read_text()
causal_tool = subprocess.run([str(cli), "tool"], input=json.dumps(causal_request),
                             capture_output=True, text=True, check=True)
causal_values = causal["causal_normalization"]["values"]
causal_resolved = Path("resolved-causal.json")
causal_resolved.write_text(json.dumps(causal["run_request"]))
causal_again = json.loads(subprocess.run([str(cli), "research-run", str(causal_resolved), str(causal_csv)],
                                         capture_output=True, text=True, check=True).stdout)
conflict = json.loads(causal_manifest.read_text())
conflict["normalize_mean"] = True
causal_bad = Path("causal-conflict.json")
causal_bad.write_text(json.dumps(conflict))
causal_denied = subprocess.run([str(cli), "research-run", str(causal_bad), str(causal_csv)],
                               capture_output=True, text=True)
if (causal_values["train"][0]["reason"] != "insufficient_history"
        or Decimal(causal_values["validation"][0]["value"]) != 3
        or Decimal(causal_values["gap"][0]["value"]) != Decimal("-4.2")
        or causal_values["validation"][0]["fit_end"] >= causal_values["validation"][0]["decision_at"]
        or json.loads(causal_tool.stdout)["result"]["causal_normalization"] != causal["causal_normalization"]
        or causal_again != causal or causal_denied.returncode != 2 or causal_denied.stdout):
    raise SystemExit("wheel causal rolling research failed")
causal_options = ["--test-size", "2", "--gap", "1", "--validation-size", "1",
                  "--validation-gap", "1", "--unit", "synthetic index"]
for instant in causal_request["params"]["decisions"]:
    causal_options.extend(["--at", instant])
causal_db = Path("causal-direct-snapshot.sqlite")
subprocess.run([str(cli), "store-init", str(causal_db), "--retain-local"],
               capture_output=True, text=True, check=True)
causal_put = subprocess.run([str(cli), "store-put", str(causal_db), str(causal_csv),
                             *common, "--retain-local"], capture_output=True, text=True, check=True)
causal_id = json.loads(causal_put.stdout)["snapshot_id"]
causal_db_before = causal_db.read_bytes()
for direct in ([str(cli), "research", str(causal_csv), *common, *causal_options],
               [str(cli), "store-research", str(causal_db), causal_id, *causal_options]):
    direct_result = subprocess.run([*direct, "--causal-window", "2"],
                                   capture_output=True, text=True, check=True)
    direct_report = json.loads(direct_result.stdout)
    direct_report.pop("input")
    refused = subprocess.run([*direct, "--causal-window", "2", "--normalize-mean"],
                             capture_output=True, text=True)
    if (direct_result.stderr or direct_report != json.loads(causal_tool.stdout)["result"]
            or refused.returncode != 2 or refused.stdout or causal_db.read_bytes() != causal_db_before):
        raise SystemExit("wheel direct causal CLI parity or refusal failed")
print("Wheel causal rolling research: OK")
purge = dict(causal_request["params"])
purge.pop("causal_window")
purge.pop("validation_size")
purge.pop("validation_gap")
purge["normalize_mean"] = True
purge["label_ends"] = list(purge["decisions"])
purge["label_ends"][1] = purge["decisions"][5]
purge["label_ends"][3] = purge["decisions"][6]
purge_tool = subprocess.run([str(cli), "tool"], input=json.dumps({"method": "research", "params": purge}),
                            capture_output=True, text=True, check=True)
purge_expected = json.loads(purge_tool.stdout)["result"]
if ([row["decision_at"] for row in purge_expected["purged"]] !=
        ["2025-01-02T10:00:00+00:00", "2025-01-04T10:00:00+00:00"]
        or Decimal(purge_expected["normalization"]["mean"]) != 101
        or Decimal(purge_expected["normalization"]["standard_deviation"]) != 1):
    raise SystemExit("wheel label purge failed inclusive boundary or train-only fit")
purge_options = ["--test-size", "2", "--gap", "1", "--unit", "synthetic index", "--normalize-mean"]
for instant in purge["decisions"]:
    purge_options.extend(["--at", instant])
for instant in purge["label_ends"]:
    purge_options.extend(["--label-end", instant])
for direct in ([str(cli), "research", str(causal_csv), *common, *purge_options],
               [str(cli), "store-research", str(causal_db), causal_id, *purge_options]):
    actual = subprocess.run(direct, capture_output=True, text=True, check=True)
    report = json.loads(actual.stdout)
    report.pop("input")
    denied = subprocess.run(direct[:-2], capture_output=True, text=True)
    if (actual.stderr or report != purge_expected or denied.returncode != 2 or denied.stdout
            or causal_db.read_bytes() != causal_db_before):
        raise SystemExit("wheel direct label purge parity or refusal failed")
purge_manifest = json.loads(causal_manifest.read_text())
purge_manifest.pop("causal_window")
purge_manifest.pop("validation_size")
purge_manifest.pop("validation_gap")
purge_manifest["normalize_mean"] = True
purge_manifest["label_ends"] = purge["label_ends"]
purge_file = Path("purge-research.json")
purge_file.write_text(json.dumps(purge_manifest))
purge_run = json.loads(subprocess.run([str(cli), "research-run", str(purge_file), str(causal_csv)],
                                      capture_output=True, text=True, check=True).stdout)
purge_file.write_text(json.dumps(purge_run["run_request"]))
purge_replay = json.loads(subprocess.run([str(cli), "research-run", str(purge_file), str(causal_csv)],
                                         capture_output=True, text=True, check=True).stdout)
if (purge_run != purge_replay or purge_run["train"] != purge_expected["train"]
        or len(purge_run["run_request"]["decisions"]) != len(purge["decisions"])):
    raise SystemExit("wheel label purge manifest replay lost decisions")
validation = dict(purge, test_size=1, gap=0, validation_size=2, validation_gap=1)
validation["label_ends"] = list(validation["decisions"])
validation["label_ends"][1] = validation["decisions"][4]
validation["label_ends"][3] = validation["decisions"][6]
validation["label_ends"][4] = validation["decisions"][6]
validation_tool = subprocess.run([str(cli), "tool"],
                                 input=json.dumps({"method": "research", "params": validation}),
                                 capture_output=True, text=True, check=True)
validation_report = json.loads(validation_tool.stdout)["result"]
if ([row["decision_at"] for row in validation_report["purged"]] != ["2025-01-02T10:00:00+00:00"]
        or [row["decision_at"] for row in validation_report["purged_validation"]] != ["2025-01-05T10:00:00+00:00"]
        or len(validation_report["validation"]) != 1
        or Decimal(validation_report["normalization"]["mean"]) != 101
        or Decimal(validation_report["normalization"]["standard_deviation"]) != 1):
    raise SystemExit("wheel validation label purge failed inclusive boundaries or fit")
validation_options = ["--test-size", "1", "--validation-size", "2", "--validation-gap", "1",
                      "--unit", "synthetic index", "--normalize-mean"]
for instant in validation["decisions"]:
    validation_options.extend(["--at", instant])
for instant in validation["label_ends"]:
    validation_options.extend(["--label-end", instant])
for direct in ([str(cli), "research", str(causal_csv), *common, *validation_options],
               [str(cli), "store-research", str(causal_db), causal_id, *validation_options]):
    result = subprocess.run(direct, capture_output=True, text=True, check=True)
    parsed = json.loads(result.stdout)
    parsed.pop("input")
    if result.stderr or parsed != validation_report or causal_db.read_bytes() != causal_db_before:
        raise SystemExit("wheel validation label purge direct CLI parity failed")
validation_manifest = dict(purge_manifest, test_size=1, gap=0, validation_size=2, validation_gap=1,
                           label_ends=validation["label_ends"])
purge_file.write_text(json.dumps(validation_manifest))
validation_run = json.loads(subprocess.run([str(cli), "research-run", str(purge_file), str(causal_csv)],
                                           capture_output=True, text=True, check=True).stdout)
purge_file.write_text(json.dumps(validation_run["run_request"]))
validation_replay = json.loads(subprocess.run([str(cli), "research-run", str(purge_file), str(causal_csv)],
                                              capture_output=True, text=True, check=True).stdout)
if (validation_run != validation_replay
        or validation_run["purged_validation"] != validation_report["purged_validation"]
        or len(validation_run["run_request"]["decisions"]) != len(validation["decisions"])):
    raise SystemExit("wheel validation label purge replay failed")
combined = dict(validation, normalize_mean=False, causal_window=2)
combined_tool = subprocess.run([str(cli), "tool"],
                               input=json.dumps({"method": "research", "params": combined}),
                               capture_output=True, text=True, check=True)
combined_report = json.loads(combined_tool.stdout)["result"]
causal_only = dict(combined)
causal_only.pop("label_ends")
causal_only_tool = subprocess.run([str(cli), "tool"],
                                  input=json.dumps({"method": "research", "params": causal_only}),
                                  capture_output=True, text=True, check=True)
causal_only_report = json.loads(causal_only_tool.stdout)["result"]
for partition, scores in causal_only_report["causal_normalization"]["values"].items():
    kept = {row["decision_at"] for row in combined_report[partition]}
    expected_scores = [row for row in scores if row["decision_at"] in kept]
    if combined_report["causal_normalization"]["values"][partition] != expected_scores:
        raise SystemExit("wheel causal purge changed original rolling history")
if (combined_report["causal_normalization"]["values"]["train"][-1]["fit_end"]
        != "2025-01-02T10:00:00+00:00"
        or combined_report["causal_normalization"]["values"]["validation"][-1]["fit_end"]
        != "2025-01-05T10:00:00+00:00"):
    raise SystemExit("wheel causal purge did not retain purged feature history")
combined_options = [x for x in validation_options if x != "--normalize-mean"] + ["--causal-window", "2"]
for direct in ([str(cli), "research", str(causal_csv), *common, *combined_options],
               [str(cli), "store-research", str(causal_db), causal_id, *combined_options]):
    result = subprocess.run(direct, capture_output=True, text=True, check=True)
    parsed = json.loads(result.stdout)
    parsed.pop("input")
    if result.stderr or parsed != combined_report or causal_db.read_bytes() != causal_db_before:
        raise SystemExit("wheel causal label purge CLI parity failed")
combined_manifest = dict(validation_manifest, normalize_mean=False, causal_window=2)
purge_file.write_text(json.dumps(combined_manifest))
combined_run = json.loads(subprocess.run([str(cli), "research-run", str(purge_file), str(causal_csv)],
                                         capture_output=True, text=True, check=True).stdout)
purge_file.write_text(json.dumps(combined_run["run_request"]))
combined_replay = json.loads(subprocess.run([str(cli), "research-run", str(purge_file), str(causal_csv)],
                                            capture_output=True, text=True, check=True).stdout)
if combined_run != combined_replay or combined_run["causal_normalization"] != combined_report["causal_normalization"]:
    raise SystemExit("wheel causal label purge replay failed")
conflicting = dict(combined_manifest, normalize_mean=True)
purge_file.write_text(json.dumps(conflicting))
denied_manifest = subprocess.run([str(cli), "research-run", str(purge_file), str(causal_csv)],
                                 capture_output=True, text=True)
conflicting_tool = dict(combined, normalize_mean=True)
denied_tool = subprocess.run([str(cli), "tool"],
                             input=json.dumps({"method": "research", "params": conflicting_tool}),
                             capture_output=True, text=True)
if (denied_manifest.returncode != 2 or denied_manifest.stdout
        or "causal_window cannot be combined with normalize_mean" not in denied_manifest.stderr
        or denied_tool.returncode != 2 or denied_tool.stderr
        or json.loads(denied_tool.stdout) != {"ok": False, "error": {"code": "unsupported_research_options"}}):
    raise SystemExit("wheel causal label purge conflict diagnosis failed")
print("Wheel label purge research: OK")
database = Path("snapshot-smoke.sqlite")
no_consent = subprocess.run([str(cli), "store-init", str(database)], capture_output=True, text=True)
if no_consent.returncode != 2 or database.exists():
    raise SystemExit("wheel store-init must refuse without explicit local retention")
subprocess.run([str(cli), "store-init", str(database), "--retain-local"],
               capture_output=True, text=True, check=True)
put_args = [str(cli), "store-put", str(database), str(root / "examples/synthetic_temporal.csv"),
            *common, "--retain-local"]
first = json.loads(subprocess.run(put_args, capture_output=True, text=True, check=True).stdout)
second = json.loads(subprocess.run(put_args, capture_output=True, text=True, check=True).stdout)
if not first["created"] or second["created"] or first["snapshot_id"] != second["snapshot_id"]:
    raise SystemExit("wheel snapshot import did not replay idempotently")
stored = subprocess.run([str(cli), "store-research", str(database), first["snapshot_id"],
                         "--at", "2025-01-06T00:00:00Z", "--at", "2025-01-08T00:00:00Z",
                         "--test-size", "1"], capture_output=True, text=True, check=True)
stored_report = json.loads(stored.stdout)
if stored_report["series"] != research_report["series"] or stored_report["test"] != research_report["test"]:
    raise SystemExit("wheel stored snapshot research differs from CSV research")
import base64
import sqlite3
snapshot_manifest = dict(manifest)
snapshot_manifest["input"] = {"kind": "temporal_snapshot", "sha256": first["snapshot_id"]}
snapshot_path = Path("snapshot-manifest.json")
snapshot_path.write_text(json.dumps(snapshot_manifest))
db_before = database.read_bytes()
snapshot_run = json.loads(subprocess.run(
    [str(cli), "store-research-run", str(database), str(snapshot_path)],
    capture_output=True, text=True, check=True).stdout)
with sqlite3.connect(f"file:{database.absolute()}?mode=ro", uri=True) as connection:
    payload = connection.execute("SELECT payload FROM snapshots WHERE digest = ?", (first["snapshot_id"],)).fetchone()[0]
snapshot_request = {"method": "research_from_manifest", "params": {
    "manifest": snapshot_manifest, "snapshot_base64": base64.b64encode(payload).decode("ascii")}}
snapshot_tool = subprocess.run([str(cli), "tool"], input=json.dumps(snapshot_request),
                               capture_output=True, text=True, check=True)
snapshot_path.write_text(json.dumps(snapshot_run["run_request"]))
snapshot_repeat = json.loads(subprocess.run(
    [str(cli), "store-research-run", str(database), str(snapshot_path)],
    capture_output=True, text=True, check=True).stdout)
snapshot_manifest["series"] = {**snapshot_manifest["series"], "name": "mismatch"}
snapshot_path.write_text(json.dumps(snapshot_manifest))
snapshot_denied = subprocess.run([str(cli), "store-research-run", str(database), str(snapshot_path)],
                                 capture_output=True, text=True)
if (snapshot_run["train"] != research_report["train"] or snapshot_run["test"] != research_report["test"]
        or snapshot_run != snapshot_repeat or json.loads(snapshot_tool.stdout) != {"ok": True, "result": snapshot_run}
        or snapshot_denied.returncode != 2 or snapshot_denied.stdout or database.read_bytes() != db_before):
    raise SystemExit("wheel snapshot manifest replay, mismatch or read-only control failed")
print("Wheel snapshot-bound research manifest: OK")
batch_db = Path("batch-smoke.sqlite")
subprocess.run([str(cli), "store-init", str(batch_db), "--retain-local"],
               capture_output=True, text=True, check=True)
batch_first = root / "examples/synthetic_temporal.csv"
batch_second = Path("batch-second.csv")
batch_second.write_bytes(batch_first.read_bytes().replace(b"103.25", b"104.25"))
batch_invalid = Path("batch-invalid.csv")
batch_invalid.write_bytes(batch_first.read_bytes().replace(b"103.25", b"invalid"))
batch_cmd = [str(cli), "store-put-batch", str(batch_db)]
before_batch = batch_db.read_bytes()
batch_denied = subprocess.run([*batch_cmd, str(batch_first), str(batch_invalid), *common, "--retain-local"],
                              capture_output=True, text=True)
if batch_denied.returncode != 2 or batch_denied.stdout or batch_db.read_bytes() != before_batch:
    raise SystemExit("wheel snapshot batch changed store after invalid input")
batch_args = [*batch_cmd, str(batch_first), str(batch_second), str(batch_first), *common, "--retain-local"]
batch = json.loads(subprocess.run(batch_args, capture_output=True, text=True, check=True).stdout)["items"]
batch_repeat = json.loads(subprocess.run(batch_args, capture_output=True, text=True, check=True).stdout)["items"]
with sqlite3.connect(f"file:{batch_db.absolute()}?mode=ro", uri=True) as connection:
    batch_count = connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
if ([item["created"] for item in batch] != [True, True, False]
        or any(item["created"] for item in batch_repeat) or batch_count != 2
        or batch[0]["snapshot_id"] != batch[2]["snapshot_id"]
        or batch[0]["snapshot_id"] == batch[1]["snapshot_id"]):
    raise SystemExit("wheel snapshot batch insertion or retry failed")
from vietquant import ResourceRef, encode_temporal_snapshot, store_temporal_batch
series = ResourceRef("series", "synthetic", "CPI", "v1")
raw = batch_first.read_bytes()
for bad_policy in ({"reject_on": ("empty",)},
                   {"reject_on": ["missing_period"], "expected_periods": ("2024-12",)}):
    for operation in (
        lambda: encode_temporal_snapshot(raw, series, {}, quality_policy=bad_policy),
        lambda: store_temporal_batch(batch_db, [raw], series, {}, retain_local=True,
                                     quality_policy=bad_policy),
    ):
        try:
            operation()
        except ValueError:
            pass
        else:
            raise SystemExit("wheel snapshot batch or single unexpectedly accepted invalid policy")
with sqlite3.connect(f"file:{batch_db.absolute()}?mode=ro", uri=True) as connection:
    if connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] != 2:
        raise SystemExit("wheel invalid-policy batch changed store")
print("Wheel atomic snapshot batch: OK")
backfill_db = Path("backfill-smoke.sqlite")
subprocess.run([str(cli), "store-init", str(backfill_db), "--retain-local"],
               capture_output=True, text=True, check=True)
backfill_manifest = root / "examples/synthetic_backfill_manifest.json"
backfill_inputs = [root / "examples/synthetic_temporal.csv", root / "examples/synthetic_temporal_backfill.csv"]
backfill_cmd = [str(cli), "store-backfill", str(backfill_db), str(backfill_manifest),
                *(str(p) for p in backfill_inputs)]
backfill_before = backfill_db.read_bytes()
initial = json.loads(subprocess.run([*backfill_cmd, "--inspect"], capture_output=True, text=True, check=True).stdout)
if initial["next_index"] != 0 or initial["complete"] or backfill_db.read_bytes() != backfill_before:
    raise SystemExit("wheel backfill inspect is not read-only")
backfill_first = json.loads(subprocess.run([*backfill_cmd, "--retain-local"],
                                          capture_output=True, text=True, check=True).stdout)
backfill_second = json.loads(subprocess.run([*backfill_cmd, "--retain-local"],
                                           capture_output=True, text=True, check=True).stdout)
backfill_repeat = json.loads(subprocess.run([*backfill_cmd, "--retain-local"],
                                           capture_output=True, text=True, check=True).stdout)
bad_backfill = subprocess.run([str(cli), "store-backfill", str(backfill_db), str(backfill_manifest),
                               str(backfill_inputs[1]), str(backfill_inputs[0]), "--retain-local"],
                              capture_output=True, text=True)
if (backfill_first["next_index"] != 1 or backfill_first["complete"]
        or [item["created_this_call"] for item in backfill_first["items"]] != [True, False]
        or not backfill_second["complete"] or backfill_second["next_index"] != 2
        or [item["created_this_call"] for item in backfill_second["items"]] != [False, True]
        or not backfill_repeat["complete"] or any(item["created_this_call"] for item in backfill_repeat["items"])
        or bad_backfill.returncode != 2 or bad_backfill.stdout):
    raise SystemExit("wheel backfill resume, retry or digest refusal failed")
with sqlite3.connect(f"file:{backfill_db.absolute()}?mode=ro", uri=True) as connection:
    if connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0] != 2:
        raise SystemExit("wheel backfill snapshot count mismatch")
print("Wheel resumable snapshot backfill: OK")
group_file = root / "examples/synthetic_group_research_manifest.json"
group_before = backfill_db.read_bytes()
group = json.loads(subprocess.run([str(cli), "store-research-run", str(backfill_db), str(group_file)],
                                  capture_output=True, text=True, check=True).stdout)
group_manifest = json.loads(group_file.read_text())
with sqlite3.connect(f"file:{backfill_db.absolute()}?mode=ro", uri=True) as connection:
    group_payloads = [connection.execute("SELECT payload FROM snapshots WHERE digest = ?", (digest,)).fetchone()[0]
                      for digest in group_manifest["input"]["sha256s"]]
group_request = {"method": "research_from_manifest", "params": {"manifest": group_manifest,
    "snapshots_base64": [base64.b64encode(item).decode("ascii") for item in group_payloads]}}
group_tool = json.loads(subprocess.run([str(cli), "tool"], input=json.dumps(group_request),
                                       capture_output=True, text=True, check=True).stdout)
resolved_group = Path("resolved-group.json")
resolved_group.write_text(json.dumps(group["run_request"]))
group_repeat = json.loads(subprocess.run([str(cli), "store-research-run", str(backfill_db), str(resolved_group)],
                                         capture_output=True, text=True, check=True).stdout)
group_bad = dict(group_manifest)
group_bad["input"] = {"kind": "temporal_snapshot_group", "sha256s": [group_manifest["input"]["sha256s"][0]] * 2}
invalid_group = Path("invalid-group.json")
invalid_group.write_text(json.dumps(group_bad))
group_denied = subprocess.run([str(cli), "store-research-run", str(backfill_db), str(invalid_group)],
                              capture_output=True, text=True)
if (group["train"][0]["observations"][-1]["revision"] != "r1"
        or group["train"][1]["observations"][-1]["revision"] != "r2"
        or group["test"][0]["observations"][-1]["period"] != "2025-01"
        or group_tool != {"ok": True, "result": group} or group_repeat != group
        or group_denied.returncode != 2 or group_denied.stdout or backfill_db.read_bytes() != group_before):
    raise SystemExit("wheel snapshot group research replay or refusal failed")
print("Wheel snapshot group research: OK")
quality_policy = root / "examples/synthetic_quality_policy.json"
research_opts = ["--at", "2025-01-06T00:00:00Z", "--at", "2025-01-08T00:00:00Z",
                 "--test-size", "1", "--quality-policy", str(quality_policy)]
accepted = json.loads(subprocess.run(
    [str(cli), "research", str(root / "examples/synthetic_temporal.csv"), *common, *research_opts],
    capture_output=True, text=True, check=True).stdout)
accepted_stored = json.loads(subprocess.run(
    [str(cli), "store-research", str(database), first["snapshot_id"], *research_opts],
    capture_output=True, text=True, check=True).stdout)
quality_bad = Path("quality-outlier.csv")
quality_bad.write_text((root / "examples/synthetic_temporal.csv").read_text().replace(",103.25\n", ",999\n"))
denied = subprocess.run([str(cli), "research", str(quality_bad), *common, *research_opts],
                        capture_output=True, text=True)
denied_put = subprocess.run([str(cli), "store-put", str(database), str(quality_bad), *common,
                             "--retain-local", "--quality-policy", str(quality_policy)], capture_output=True, text=True)
diagnostic = subprocess.run([str(cli), "quality", str(quality_bad), *common,
                             "--quality-policy", str(quality_policy)], capture_output=True, text=True)
import sqlite3
with sqlite3.connect(database) as connection:
    count_after_denial = connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
if (accepted["quality_policy"]["status"] != "accepted"
        or accepted_stored["quality_policy"] != accepted["quality_policy"]
        or denied.returncode != 2 or denied.stdout or denied_put.returncode != 2 or denied_put.stdout
        or count_after_denial != 1 or diagnostic.returncode != 2
        or json.loads(diagnostic.stdout)["failed_checks"] != ["out_of_range"]):
    raise SystemExit("wheel quality policy admission/denial failed")
clock_policy = Path("clock-policy.json")
clock_policy.write_text(json.dumps({"reject_on": ["availability_order", "early_ingestion"]}))
clock_bad = Path("clock-bad.csv")
clock_text = (root / "examples/synthetic_temporal.csv").read_text()
clock_changed = clock_text.replace("2025-01-07T11:00:00Z", "2025-01-07T09:00:00Z")
if clock_text == clock_changed:
    raise SystemExit("wheel clock negative-control fixture did not change")
clock_bad.write_text(clock_changed)
clock_good = subprocess.run([str(cli), "quality", str(root / "examples/synthetic_temporal.csv"),
                             *common, "--quality-policy", str(clock_policy)],
                            capture_output=True, text=True, check=True)
clock_diagnostic = subprocess.run([str(cli), "quality", str(clock_bad), *common,
                                   "--quality-policy", str(clock_policy)], capture_output=True, text=True)
clock_result = json.loads(clock_diagnostic.stdout)
clock_request = {"method": "quality_policy", "params": {
    "series": {"kind": "series", "namespace": "synthetic", "name": "CPI", "version": "v1"},
    "csv": clock_changed, "policy": json.loads(clock_policy.read_text())}}
clock_tool = subprocess.run([str(cli), "tool"], input=json.dumps(clock_request),
                            capture_output=True, text=True, check=True)
clock_put = subprocess.run([str(cli), "store-put", str(database), str(clock_bad), *common,
                            "--retain-local", "--quality-policy", str(clock_policy)],
                           capture_output=True, text=True)
clock_result.pop("input")
with sqlite3.connect(database) as connection:
    clock_count = connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
if (json.loads(clock_good.stdout)["status"] != "accepted" or clock_diagnostic.returncode != 2
        or clock_result["failed_checks"] != ["early_ingestion"]
        or clock_result["violation_counts"] != {"availability_order": 0, "early_ingestion": 1}
        or json.loads(clock_tool.stdout) != {"ok": True, "result": clock_result}
        or clock_put.returncode != 2 or clock_put.stdout or clock_count != count_after_denial):
    raise SystemExit("wheel clock ordering policy admission/denial failed")
print("Wheel optional clock ordering policy: OK")
delay_policy = Path("delay-policy.json")
delay_config = {"reject_on": ["ingestion_delay"], "max_ingestion_delay_us": 3_600_000_000}
delay_policy.write_text(json.dumps(delay_config))
delay_text = clock_text.replace("2025-01-07T11:00:00Z", "2025-01-07T11:00:00.000001Z")
if delay_text == clock_text:
    raise SystemExit("wheel ingestion delay negative-control fixture did not change")
delay_bad = Path("delay-bad.csv")
delay_bad.write_text(delay_text)
delay_good = subprocess.run([str(cli), "quality", str(root / "examples/synthetic_temporal.csv"),
                             *common, "--quality-policy", str(delay_policy)],
                            capture_output=True, text=True, check=True)
delay_result = subprocess.run([str(cli), "quality", str(delay_bad), *common,
                               "--quality-policy", str(delay_policy)], capture_output=True, text=True)
delay_tool_request = {"method": "quality_policy", "params": {
    "series": {"kind": "series", "namespace": "synthetic", "name": "CPI", "version": "v1"},
    "csv": delay_text, "policy": delay_config}}
delay_tool = subprocess.run([str(cli), "tool"], input=json.dumps(delay_tool_request),
                            capture_output=True, text=True, check=True)
delay_put = subprocess.run([str(cli), "store-put", str(database), str(delay_bad), *common,
                            "--retain-local", "--quality-policy", str(delay_policy)],
                           capture_output=True, text=True)
delay_report = json.loads(delay_result.stdout)
delay_report.pop("input")
with sqlite3.connect(database) as connection:
    delay_count = connection.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
if (json.loads(delay_good.stdout)["status"] != "accepted" or delay_result.returncode != 2
        or delay_report["failed_checks"] != ["ingestion_delay"]
        or delay_report["quality"]["ingestion_delay"]["violations"] != [{"row": 3, "delay_us": 3_600_000_001}]
        or json.loads(delay_tool.stdout) != {"ok": True, "result": delay_report}
        or delay_put.returncode != 2 or delay_put.stdout or delay_count != clock_count):
    raise SystemExit("wheel ingestion delay policy admission/denial failed")
import io
from datetime import datetime
from vietquant import (QualityPolicyError, ResourceRef, load_temporal_csv, research_run)
delay_series = ResourceRef("series", "synthetic", "CPI", "v1")
delay_rows = load_temporal_csv(io.StringIO(clock_text), delay_series)
snapshot_policy = {"reject_on": ["ingestion_delay"], "max_ingestion_delay_us": 0}
def change_policy_during_rows():
    snapshot_policy["max_ingestion_delay_us"] = 3_600_000_000
    yield from delay_rows
try:
    research_run(change_policy_during_rows(), delay_series,
                 [datetime.fromisoformat("2025-01-06T00:00:00+00:00"),
                  datetime.fromisoformat("2025-01-08T00:00:00+00:00")],
                 test_size=1, quality_policy=snapshot_policy)
except QualityPolicyError as exc:
    if exc.assessment["policy"]["max_ingestion_delay_us"] != 0:
        raise SystemExit("wheel research policy changed during records iteration")
else:
    raise SystemExit("wheel research policy changed during records iteration")
print("Wheel optional ingestion delay policy: OK")
price_fixture = root / "examples/synthetic_temporal_prices.csv"
price_common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]
decision_args = [value for day in range(1, 8) for value in ("--at", f"2025-01-{day:02d}T10:00:00Z")]
strategy_args = ["--initial-cash", "1000", "--currency", "SYNTH", "--instrument", "example:asset",
                 "--quantity", "2", "--fee", "1", "--fast-window", "1", "--slow-window", "3"]
direct = json.loads(subprocess.run(
    [str(cli), "backtest-csv", str(price_fixture), *price_common, *decision_args, *strategy_args],
    capture_output=True, text=True, check=True).stdout)
price_snapshot = json.loads(subprocess.run(
    [str(cli), "store-put", str(database), str(price_fixture), *price_common, "--retain-local"],
    capture_output=True, text=True, check=True).stdout)
replayed = json.loads(subprocess.run(
    [str(cli), "store-backtest", str(database), price_snapshot["snapshot_id"], *decision_args, *strategy_args],
    capture_output=True, text=True, check=True).stdout)
if direct["economic_pnl"] != "-36" or direct["steps"] != replayed["steps"]:
    raise SystemExit("wheel CSV and stored temporal backtest differ")
if direct["input"]["tape_selection"] != "caller_supplied_decision_times_only":
    raise SystemExit("wheel temporal backtest failed to describe sampled tape")
selection_fixture = root / "examples/synthetic_selection_prices.csv"
selection_times = [value for day in range(1, 16) for value in ("--at", f"2025-01-{day:02d}T10:00:00Z")]
selection_options = [*selection_times, "--candidate", "1:2", "--candidate", "1:3", "--candidate", "2:3",
                     "--test-size", "7", "--gap", "1", "--initial-cash", "1000", "--currency", "SYNTH",
                     "--instrument", "example:asset", "--quantity", "2", "--fee", "1"]
selection = json.loads(subprocess.run(
    [str(cli), "select-csv", str(selection_fixture), *price_common, *selection_options],
    capture_output=True, text=True, check=True).stdout)
stored_selection_id = json.loads(subprocess.run(
    [str(cli), "store-put", str(database), str(selection_fixture), *price_common, "--retain-local"],
    capture_output=True, text=True, check=True).stdout)["snapshot_id"]
stored_selection = json.loads(subprocess.run(
    [str(cli), "store-select", str(database), stored_selection_id, *selection_options],
    capture_output=True, text=True, check=True).stdout)
json_selection = json.loads(subprocess.run(
    [str(cli), "select-backtest", str(root / "examples/synthetic_selection.json")],
    capture_output=True, text=True, check=True).stdout)
if (selection["selection"]["selected_candidate"] != 0 or selection["test"]["economic_pnl"] != "19"
        or selection["selection"] != stored_selection["selection"]
        or selection["test"] != stored_selection["test"]
        or selection["selection"] != json_selection["selection"]):
    raise SystemExit("wheel selection or temporal CSV/snapshot parity failed")
walk_fixture = root / "examples/synthetic_walk_forward.json"
walk_request = json.loads(walk_fixture.read_text())
walk = json.loads(subprocess.run([str(cli), "walk-forward", str(walk_fixture)],
                                 capture_output=True, text=True, check=True).stdout)
walk_csv = Path("synthetic-walk-prices.csv")
with walk_csv.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["period", "revision", "effective_at", "available_at", "ingested_at", "value"])
    for quote in walk_request["scenario"]["quotes"]:
        writer.writerow([quote["at"], "r1", quote["effective_at"], quote["available_at"],
                         quote["ingested_at"], quote["price"]])
walk_times = [value for quote in walk_request["scenario"]["quotes"] for value in ("--at", quote["at"])]
walk_options = [*walk_times, "--candidate", "1:2", "--candidate", "1:3", "--train-size", "5",
                "--test-size", "5", "--holdout-size", "5", "--initial-cash", "1000", "--currency", "SYNTH",
                "--instrument", "example:asset", "--quantity", "2", "--fee", "1"]
walk_direct = json.loads(subprocess.run([str(cli), "walk-forward-csv", str(walk_csv), *price_common, *walk_options],
                                        capture_output=True, text=True, check=True).stdout)
walk_id = json.loads(subprocess.run([str(cli), "store-put", str(database), str(walk_csv), *price_common,
                                     "--retain-local"], capture_output=True, text=True, check=True).stdout)["snapshot_id"]
walk_stored = json.loads(subprocess.run([str(cli), "store-walk-forward", str(database), walk_id, *walk_options],
                                        capture_output=True, text=True, check=True).stdout)
if ([fold["test"]["economic_pnl"] for fold in walk["folds"]] != ["19", "7"]
        or walk["final_holdout"]["test"]["economic_pnl"] != "7"
        or walk_direct["folds"] != walk_stored["folds"]
        or walk_direct["final_holdout"] != walk_stored["final_holdout"]):
    raise SystemExit("wheel walk-forward or temporal CSV/snapshot parity failed")
# Use two separately retained synthetic snapshots through each installed CLI.
selection_header, *selection_rows = selection_fixture.read_text().splitlines(keepends=True)
group_ids = []
group_payloads = []
for index, rows in enumerate((selection_rows[:7], selection_rows[7:]), start=1):
    part = Path(f"synthetic-strategy-part-{index}.csv")
    part.write_text(selection_header + "".join(rows), encoding="utf-8")
    from vietquant import ResourceRef, encode_temporal_snapshot
    group_payloads.append(encode_temporal_snapshot(part.read_bytes(), ResourceRef("series", "synthetic", "CPI", "v1"), {})[0])
    result = subprocess.run([str(cli), "store-put", str(database), str(part), *price_common,
                             "--retain-local"], capture_output=True, text=True, check=True)
    group_ids.append(json.loads(result.stdout)["snapshot_id"])
group_walk_options = [*selection_times, *walk_options[len(walk_times):]]
group_strategy_options = [*selection_times, "--initial-cash", "1000", "--currency", "SYNTH",
                          "--instrument", "example:asset", "--quantity", "2", "--fee", "1",
                          "--fast-window", "1", "--slow-window", "3"]
for command, options, fields in (
    ("store-backtest", group_strategy_options, ("steps", "economic_pnl")),
    ("store-select", selection_options, ("selection", "test")),
    ("store-walk-forward", group_walk_options, ("folds", "final_holdout")),
):
    reference = json.loads(subprocess.run([str(cli), command, str(database), stored_selection_id, *options],
                                           capture_output=True, text=True, check=True).stdout)
    grouped = json.loads(subprocess.run([str(cli), command, str(database), group_ids[0],
                                         "--also-snapshot", group_ids[1], *options],
                                        capture_output=True, text=True, check=True).stdout)
    refused = subprocess.run([str(cli), command, str(database), group_ids[0],
                              "--also-snapshot", group_ids[0], *options], capture_output=True, text=True)
    if (grouped["input"]["snapshot_ids"] != group_ids
            or any(grouped[field] != reference[field] for field in fields)
            or refused.returncode != 2 or refused.stdout):
        raise SystemExit(f"wheel grouped {command} parity or duplicate refusal failed")
print("Wheel grouped snapshot backtest, selection and walk-forward: OK")
import base64
account = {"initial_cash": "1000", "currency": "SYNTH", "instrument": "example:asset", "quantity": "2", "fee": "1"}
base_group = {"snapshot_ids": group_ids, "snapshots_base64": [base64.b64encode(item).decode("ascii") for item in group_payloads],
              "decisions": [f"2025-01-{day:02d}T10:00:00Z" for day in range(1, 16)], **account}
for method, command, options, extra in (
    ("backtest_snapshot_group", "store-backtest", group_strategy_options, {"fast_window": 1, "slow_window": 3}),
    ("select_snapshot_group", "store-select", selection_options, {"candidates": [{"fast_window": 1, "slow_window": 2}, {"fast_window": 1, "slow_window": 3}, {"fast_window": 2, "slow_window": 3}], "test_size": 7, "gap": 1}),
    ("walk_forward_snapshot_group", "store-walk-forward", group_walk_options, {"candidates": [{"fast_window": 1, "slow_window": 2}, {"fast_window": 1, "slow_window": 3}], "train_size": 5, "test_size": 5, "holdout_size": 5}),
):
    params = {**base_group, **extra}
    request = {"method": method, "params": params}
    stored = json.loads(subprocess.run([str(cli), command, str(database), group_ids[0], "--also-snapshot", group_ids[1], *options], capture_output=True, text=True, check=True).stdout)
    before = database.read_bytes()
    run = subprocess.run([str(cli), "tool"], input=json.dumps(request), capture_output=True, text=True, check=True)
    result = json.loads(run.stdout)
    bad = {"method": method, "params": {**params, "snapshot_ids": ["0" * 64, group_ids[1]]}}
    denied = subprocess.run([str(cli), "tool"], input=json.dumps(bad), capture_output=True, text=True)
    if not result.get("ok") or result["result"]["input"]["snapshot_ids"] != group_ids:
        raise SystemExit(f"wheel {method} failed provenance check")
    expected_warning = "snapshot digests identify supplied bytes, not verified source, rights or clocks"
    if result["result"]["warnings"].pop() != expected_warning:
        raise SystemExit(f"wheel {method} missing digest warning")
    result["result"]["input"]["source"] = stored["input"]["source"]
    if (result["result"] != stored or denied.returncode != 2
            or json.loads(denied.stdout) != {"ok": False, "error": {"code": "invalid_or_unsupported_request"}}
            or database.read_bytes() != before):
        raise SystemExit(f"wheel {method} parity, refusal or non-mutation failed")
print("Wheel JSON snapshot-group strategies: OK")
from vq_backtest import moving_average_backtest
edge = json.loads((root / "examples/synthetic_backtest.json").read_text())
edge.update(fast_window=2, slow_window=4, initial_cash="1000", quantity="1", fee="0")
edge["quotes"] = edge["quotes"][:6]
for quote, price in zip(edge["quotes"], ["1000000000000E12", "1E-10", "1000000000000E12", "3E-10", "100", "200"]):
    quote["price"] = price
edge_report = moving_average_backtest(edge)
if edge_report["steps"][3]["generated_decision"]["target"] != "long" or edge_report["economic_pnl"] != "100":
    raise SystemExit("wheel moving-average precision control failed")
slipped = json.loads(subprocess.run(
    [str(cli), "backtest-csv", str(price_fixture), *price_common, *decision_args,
     *strategy_args, "--slippage", "0.5"], capture_output=True, text=True, check=True).stdout)
slipped_stored = json.loads(subprocess.run(
    [str(cli), "store-backtest", str(database), price_snapshot["snapshot_id"], *decision_args,
     *strategy_args, "--slippage", "0.5"], capture_output=True, text=True, check=True).stdout)
if (slipped["steps"] != slipped_stored["steps"] or Decimal(slipped["economic_pnl"]) != Decimal("-38")
        or Decimal(slipped["total_slippage_cost"]) != Decimal("2")
        or Decimal(slipped["baseline_buy_and_hold"]["economic_pnl"]) != Decimal("-20")):
    raise SystemExit("wheel slippage accounting or CSV/snapshot parity failed")
bad_slippage = subprocess.run(
    [str(cli), "backtest-csv", str(price_fixture), *price_common, *decision_args,
     *strategy_args, "--slippage=-1"], capture_output=True, text=True)
if bad_slippage.returncode != 2 or bad_slippage.stdout:
    raise SystemExit("wheel backtest accepted negative slippage")
if direct["input"]["selected_revisions"][2]["revision"] != "r1":
    raise SystemExit("wheel temporal backtest selected a future revision")
quality = json.loads(subprocess.run(
    [str(cli), "quality", str(price_fixture), *price_common,
     "--min-value", "90", "--max-value", "106", "--expect-period", "2025-01-01",
     "--expect-period", "2025-01-08"], capture_output=True, text=True, check=True).stdout)
if quality["value_range"]["violation_count"] != 2 or quality["period_coverage"]["missing_periods"] != ["2025-01-08"]:
    raise SystemExit("wheel caller-selected quality range count mismatch")
normal_args = [*decision_args[:8], "--test-size", "1", "--gap", "1", "--normalize-mean"]
normal_direct = json.loads(subprocess.run(
    [str(cli), "research", str(price_fixture), *price_common, *normal_args],
    capture_output=True, text=True, check=True).stdout)
normal_stored = json.loads(subprocess.run(
    [str(cli), "store-research", str(database), price_snapshot["snapshot_id"], *normal_args],
    capture_output=True, text=True, check=True).stdout)
norm = normal_direct["normalization"]
if norm != normal_stored["normalization"] or norm["mean"] != "100.5" or norm["standard_deviation"] != "0.5":
    raise SystemExit("wheel train-only normalizer did not fit or replay correctly")
validation_args = [*decision_args, "--test-size", "2", "--gap", "1", "--validation-size", "1",
                   "--validation-gap", "1", "--normalize-mean"]
validation = json.loads(subprocess.run(
    [str(cli), "research", str(price_fixture), *price_common, *validation_args],
    capture_output=True, text=True, check=True).stdout)
validation_stored = json.loads(subprocess.run(
    [str(cli), "store-research", str(database), price_snapshot["snapshot_id"], *validation_args],
    capture_output=True, text=True, check=True).stdout)
if ([len(validation[k]) for k in ("train", "validation_gap", "validation", "gap", "test")]
        != [2, 1, 1, 1, 2] or validation["normalization"] != validation_stored["normalization"]
        or validation["normalization"]["mean"] != "100.5"):
    raise SystemExit("wheel validation split or train-only normalization mismatch")
expected = {
    "backtest": ("synthetic_backtest.json", lambda report: report["economic_pnl"] == "-36"),
    "simulate": ("synthetic_scenario.json", lambda report: (
        report["cash"] == "799" and report["accounting"]["economic_pnl_after_fees"] == "9")),
    "stream-replay": ("synthetic_stream.json", lambda report: report["events"][2]["value"] is None),
    "stream-episode": ("synthetic_stream_episode.json", lambda report: (
        report["trusted_sequences"] == [1, 2] and report["halt"]["state"] == "sequence_gap"
        and report["episode"]["steps"][-1]["info"]["economic_pnl"] == "1")),
    "episode": ("synthetic_episode.json", lambda report: report["steps"][-1]["info"]["economic_pnl"] == "18"),
    "folds": ("synthetic_folds.json", lambda report: len(report["folds"][0]["purged"]) == 1),
}
cost_report = json.loads(subprocess.run(
    [str(cli), "sensitivity", str(root / "examples/synthetic_backtest.json"),
     "--cost", "1:0", "--cost", "1:0.5", "--cost", "2:0.5"],
    capture_output=True, text=True, check=True).stdout)
if [Decimal(case["economic_pnl"]) for case in cost_report["cases"]] != [Decimal("-36"), Decimal("-38"), Decimal("-40")]:
    raise SystemExit("wheel cost sensitivity results mismatch")
duplicate_cost = subprocess.run(
    [str(cli), "sensitivity", str(root / "examples/synthetic_backtest.json"),
     "--cost", "1:0", "--cost", "1.0:0.0"], capture_output=True, text=True)
if duplicate_cost.returncode != 2 or duplicate_cost.stdout:
    raise SystemExit("wheel cost sensitivity accepted duplicate cases")
for command, (name, predicate) in expected.items():
    run = subprocess.run([str(cli), command, str(root / "examples" / name)],
                         capture_output=True, text=True, check=True)
    if not predicate(json.loads(run.stdout)):
        raise SystemExit(f"wheel {command} CLI produced incorrect output")
stream = json.loads((root / "examples/synthetic_stream.json").read_text())
one_shot = json.loads(subprocess.run([str(cli), "stream-replay", str(root / "examples/synthetic_stream.json")],
                                     capture_output=True, text=True, check=True).stdout)
chunk_path = Path("stream-chunk.json")
chunk_path.write_text(json.dumps({"source": stream["source"], "events": stream["events"][:2]}))
left = json.loads(subprocess.run([str(cli), "stream-chunk", str(chunk_path)],
                                 capture_output=True, text=True, check=True).stdout)
request = {"source": stream["source"], "events": stream["events"][2:], "checkpoint": left["checkpoint"]}
chunk_path.write_text(json.dumps(request))
right = json.loads(subprocess.run([str(cli), "stream-chunk", str(chunk_path)],
                                  capture_output=True, text=True, check=True).stdout)
chunk_tool = subprocess.run([str(cli), "tool"], input=json.dumps({"method": "stream_chunk", "params": request}),
                            capture_output=True, text=True, check=True)
bad_chunk = {**request, "events": [stream["events"][-1]], "checkpoint": right["checkpoint"]}
chunk_path.write_text(json.dumps(bad_chunk))
chunk_denied = subprocess.run([str(cli), "stream-chunk", str(chunk_path)], capture_output=True, text=True)
if (left["events"] + right["events"] != one_shot["events"]
        or right["synchronized"] != one_shot["synchronized"]
        or json.loads(chunk_tool.stdout) != {"ok": True, "result": right}
        or chunk_denied.returncode != 2 or chunk_denied.stdout):
    raise SystemExit("wheel stream chunk continuation or duplicate refusal failed")
print("Wheel stream chunk continuation: OK")
journal_db = Path("stream-journal.sqlite")
journal_path = Path("journal-input.json")
journal_path.write_text(json.dumps({"source": stream["source"], "events": stream["events"][:2]}))
denied = subprocess.run([str(cli), "stream-journal-init", str(journal_db)], capture_output=True, text=True)
if denied.returncode != 2 or denied.stdout or journal_db.exists():
    raise SystemExit("wheel journal creation allowed without retention intent")
subprocess.run([str(cli), "stream-journal-init", str(journal_db), "--retain-local"],
               capture_output=True, text=True, check=True)
command = [str(cli), "stream-journal-append", str(journal_db), "first", str(journal_path), "--retain-local"]
first = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
retry = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
journal_path.write_text(json.dumps({"source": stream["source"], "events": stream["events"][2:]}))
conflict = subprocess.run(command, capture_output=True, text=True)
second = json.loads(subprocess.run(
    [str(cli), "stream-journal-append", str(journal_db), "second", str(journal_path), "--retain-local"],
    capture_output=True, text=True, check=True).stdout)
readback = json.loads(subprocess.run([str(cli), "stream-journal-get", str(journal_db), "first"],
                                     capture_output=True, text=True, check=True).stdout)
state = json.loads(subprocess.run([str(cli), "stream-journal-show", str(journal_db)],
                                 capture_output=True, text=True, check=True).stdout)
if (not first["created"] or retry != {"created": False, "result": first["result"]}
        or conflict.returncode != 2 or conflict.stdout or not second["created"]
        or first["result"]["events"] + second["result"]["events"] != one_shot["events"]
        or readback != first["result"] or state["chunk_count"] != 2
        or state["checkpoint"] != second["result"]["checkpoint"]):
    raise SystemExit("wheel stream journal commit, refusal, retry or replay failed")
print("Wheel stream journal: OK")
expiry_scenario = json.loads((root / "examples/synthetic_expiry.json").read_text())
expiry_report = json.loads(subprocess.run(
    [str(cli), "simulate", str(root / "examples/synthetic_expiry.json")],
    capture_output=True, text=True, check=True).stdout)
expiry_tool = subprocess.run([str(cli), "tool"],
    input=json.dumps({"method": "simulate", "params": expiry_scenario}),
    capture_output=True, text=True, check=True)
expiry_scenario["events"][2] = {**expiry_scenario["events"][1], "id": "too-late",
                                "at": "2025-01-06T10:02:00Z", "quantity": "1"}
expiry_bad = Path("expiry-bad.json")
expiry_bad.write_text(json.dumps(expiry_scenario))
expiry_denied = subprocess.run([str(cli), "simulate", str(expiry_bad)], capture_output=True, text=True)
if ([event["type"] for event in expiry_report["events"]] != ["submit", "fill", "expire", "submit"]
        or expiry_report["orders"][0]["status"] != "expired" or expiry_report["orders"][1]["status"] != "open"
        or expiry_report["cash"] != "799" or expiry_report["accounting"]["economic_pnl_after_fees"] != "9"
        or json.loads(expiry_tool.stdout) != {"ok": True, "result": expiry_report}
        or expiry_denied.returncode != 2 or expiry_denied.stdout):
    raise SystemExit("wheel hypothetical expiry lifecycle failed")
print("Wheel hypothetical expiry lifecycle: OK")
unicode_scenario = json.loads((root / "examples/synthetic_scenario.json").read_text())
unicode_scenario["instrument"] = "bad\ud800"
unicode_path = Path("unicode-scenario.json")
unicode_path.write_text(json.dumps(unicode_scenario))
invalid_unicode = subprocess.run([str(cli), "simulate", str(unicode_path)], capture_output=True, text=True)
invalid_unicode_tool = subprocess.run([str(cli), "tool"],
    input=json.dumps({"method": "simulate", "params": unicode_scenario}), capture_output=True, text=True)
if (invalid_unicode.returncode != 2 or invalid_unicode.stdout or "Traceback" in invalid_unicode.stderr
        or invalid_unicode_tool.returncode != 2 or json.loads(invalid_unicode_tool.stdout)["ok"] is not False):
    raise SystemExit("wheel simulate or tool accepted unpaired surrogate")
unicode_scenario["instrument"] = "Thị trường 📈"
unicode_path.write_text(json.dumps(unicode_scenario))
valid_unicode = subprocess.run([str(cli), "simulate", str(unicode_path)],
                               capture_output=True, text=True, check=True)
if json.loads(valid_unicode.stdout)["instrument"] != unicode_scenario["instrument"]:
    raise SystemExit("wheel Unicode positive control failed")
profile_scenario = json.loads((root / "examples/synthetic_scenario.json").read_text(encoding="utf-8"))
profile_scenario["profile"] = {
    "name": "synthetic-increments", "version": "1",
    "coverage_start": "2025-01-06T00:00:00Z", "coverage_end": "2025-01-07T00:00:00Z",
    "sessions": None, "tick_size": "0.05", "lot_size": "0.5",
}
profile_path = Path("profile-smoke.json")
profile_path.write_text(json.dumps(profile_scenario), encoding="utf-8")
valid_profile = json.loads(subprocess.run(
    [str(cli), "simulate", str(profile_path)], capture_output=True, text=True, check=True).stdout)
if valid_profile["profile"]["tick_size"] != "0.05" or valid_profile["cash"] != "799":
    raise SystemExit("wheel declared profile positive control failed")
profile_scenario["events"][1]["price"] = "100.01"
profile_path.write_text(json.dumps(profile_scenario), encoding="utf-8")
invalid_profile = subprocess.run(
    [str(cli), "simulate", str(profile_path)], capture_output=True, text=True)
if invalid_profile.returncode != 2 or invalid_profile.stdout:
    raise SystemExit("wheel declared profile did not refuse an off-tick fill")
profile_args = ["--profile", str(root / "examples/synthetic_profile.json")]
profile_direct = json.loads(subprocess.run(
    [str(cli), "backtest-csv", str(price_fixture), *price_common, *decision_args,
     *strategy_args, *profile_args], capture_output=True, text=True, check=True).stdout)
profile_snapshot = json.loads(subprocess.run(
    [str(cli), "store-backtest", str(database), price_snapshot["snapshot_id"],
     *decision_args, *strategy_args, *profile_args], capture_output=True, text=True, check=True).stdout)
if profile_direct["steps"] != profile_snapshot["steps"] or profile_direct["economic_pnl"] != "-36":
    raise SystemExit("wheel profile CSV and snapshot paths differ")
refusing_profile = json.loads((root / "examples/synthetic_profile.json").read_text())
refusing_profile["tick_size"] = "5"
constraint_path = Path("refusing-profile.json")
constraint_path.write_text(json.dumps(refusing_profile), encoding="utf-8")
profile_refused = json.loads(subprocess.run(
    [str(cli), "backtest-csv", str(price_fixture), *price_common, *decision_args,
     *strategy_args, "--profile", str(constraint_path)], capture_output=True, text=True, check=True).stdout)
if profile_refused["steps"][3]["refusal"] != "profile_constraint":
    raise SystemExit("wheel temporal backtest did not refuse an off-tick fill")
episode = json.loads((root / "examples/synthetic_episode.json").read_text())
episode["profile"] = json.loads((root / "examples/synthetic_profile.json").read_text())
episode["profile"]["tick_size"] = "3"
episode_path = Path("profile-episode.json")
episode_path.write_text(json.dumps(episode), encoding="utf-8")
episode_refused = subprocess.run([str(cli), "episode", str(episode_path)], capture_output=True, text=True)
if episode_refused.returncode != 2 or episode_refused.stdout:
    raise SystemExit("wheel episode did not refuse an off-tick fill")
request = {"method": "research", "params": {
    "series": {"kind": "series", "namespace": "synthetic", "name": "CPI", "version": "v1"},
    "csv": (root / "examples/synthetic_temporal.csv").read_text(encoding="utf-8"),
    "decisions": ["2025-01-06T00:00:00Z", "2025-01-08T00:00:00Z"], "test_size": 1,
}}
tool = subprocess.run([str(cli), "tool"], input=json.dumps(request),
                      capture_output=True, text=True, check=True)
expected_report = dict(research_report)
expected_report.pop("input")
if json.loads(tool.stdout) != {"ok": True, "result": expected_report}:
    raise SystemExit("wheel tool research and research CLI do not match")
denied = subprocess.run([str(cli), "tool"],
                        input=json.dumps({"method": "submit_order", "params": {}}),
                        capture_output=True, text=True)
if denied.returncode != 2 or json.loads(denied.stdout).get("ok") is not False:
    raise SystemExit("wheel local tool did not refuse unsupported live operation")
external = subprocess.run([sys.executable, "-I", str(root / "examples/custom_temporal_adapter.py")],
                          capture_output=True, text=True, check=True)
if json.loads(external.stdout)["test"][0]["observations"][0]["value"] != "100":
    raise SystemExit("wheel external adapter example failed")
print("Wheel snapshot, research, CSV backtest, folds, simulation, stream, episode, tool and adapter: OK")
' "$project_root"
  "$scratch/clean-venv/bin/python" -I "$project_root/tools/lab_wheel_smoke.py" "$project_root"
  if [[ "${VIETQUANT_VERIFY_RL:-0}" == "1" ]]; then
    wheel_files=("$scratch"/dist/*.whl)
    if [[ "${#wheel_files[@]}" != "1" || ! -f "${wheel_files[0]}" ]]; then
      printf '%s\n' 'Expected one built wheel for optional RL installation.' >&2
      exit 1
    fi
    uv pip install --python "$scratch/clean-venv/bin/python" \
      "${wheel_files[0]}[rl]"
    "$scratch/clean-venv/bin/python" -I -c '
import json, subprocess, sys
from pathlib import Path
from gymnasium.utils.env_checker import check_env
from vq_gymnasium import QuoteGymEnv
root = Path(sys.argv[1])
scenario = json.loads((root / "examples/synthetic_episode.json").read_text())
env = QuoteGymEnv({k: v for k, v in scenario.items() if k != "actions"})
check_env(env, skip_render_check=True)
env.reset(seed=7)
_, reward, _, _, info = env.step(1)
if reward != 19 or info["economic_pnl"] != "19":
    raise SystemExit("installed optional RL adapter ledger mismatch")
env.close()
profile = {"name": "synthetic", "version": "1", "sessions": None,
           "coverage_start": "2025-01-01T00:00:00Z", "coverage_end": "2025-01-08T00:00:00Z",
           "tick_size": "3", "lot_size": "1"}
config = {k: v for k, v in scenario.items() if k != "actions"}
config["profile"] = profile
env = QuoteGymEnv(config)
_, info = env.reset(seed=7)
if info["action_mask"].tolist() != [1, 0, 0]:
    raise SystemExit("installed optional RL profile action mask mismatch")
_, _, _, _, info = env.step(1)
if info["action_accepted"] or info["refusal"] != "profile_constraint":
    raise SystemExit("installed optional RL profile did not refuse invalid fill")
env.close()
cli = Path(sys.executable).with_name("vietquant")
run = subprocess.run([str(cli), "train-q", str(root / "examples/synthetic_training.json")],
                     capture_output=True, text=True, check=True)
report = json.loads(run.stdout)
if (report["mode"] != "tabular_q_learning_hypothetical_quotes"
        or not report["evaluation"]["terminated"]
        or report["config"]["instrument"] != "example:asset"
        or report["config"]["currency"] != "SYNTH"
        or report["selection"]["selected_episode"] != 7
        or report["selection"]["validation_pnl_exact"] != "5"
        or report["evaluation"]["actions"] != [0, 1]):
    raise SystemExit("installed optional training smoke failed")
multi_command = [str(cli), "train-q", str(root / "examples/synthetic_training.json"), "--seeds", "7,0,1"]
multi = json.loads(subprocess.run(multi_command, capture_output=True, text=True, check=True).stdout)
multi_again = json.loads(subprocess.run(multi_command, capture_output=True, text=True, check=True).stdout)
denied_seeds = subprocess.run([*multi_command[:-1], "7,7"], capture_output=True, text=True)
if (multi != multi_again or [row["seed"] for row in multi["trials"]] != [7, 0, 1]
        or [row["evaluation"]["economic_pnl_exact"] for row in multi["trials"]] != ["5", "1", "5"]
        or multi["trials"][0]["selection"] != report["selection"]
        or multi["trials"][0]["evaluation"] != report["evaluation"]
        or multi["summary"]["trial_count"] != 3 or multi["summary"]["positive_test_count"] != 3
        or multi["summary"]["test_economic_pnl_min"] != "1"
        or multi["summary"]["test_economic_pnl_max"] != "5"
        or denied_seeds.returncode != 2 or denied_seeds.stdout):
    raise SystemExit("installed optional multi-seed training smoke failed")
print("Wheel bounded multi-seed training: OK")
equivalent = json.loads((root / "examples/synthetic_training.json").read_text())
equivalent["validation"].update(quantity="2.0", fee="1.00", initial_cash="1000.00", slippage="0.0")
equivalent["test"].update(quantity="2.000", fee="1.0", initial_cash="1e3", slippage="0.00")
equivalent_path = Path("equivalent-training.json")
equivalent_path.write_text(json.dumps(equivalent))
equivalent_run = subprocess.run([str(cli), "train-q", str(equivalent_path)],
                                capture_output=True, text=True, check=True)
equivalent_report = json.loads(equivalent_run.stdout)
from decimal import Decimal
if (equivalent_report["evaluation"]["actions"] != report["evaluation"]["actions"]
        or equivalent_report["selection"]["selected_episode"] != report["selection"]["selected_episode"]
        or Decimal(equivalent_report["evaluation"]["economic_pnl_exact"]) != Decimal(report["evaluation"]["economic_pnl_exact"])):
    raise SystemExit("installed training changed outcomes for equivalent Decimal assumptions")
equivalent["test"]["quantity"] = "3"
equivalent_path.write_text(json.dumps(equivalent))
unequal = subprocess.run([str(cli), "train-q", str(equivalent_path)], capture_output=True, text=True)
if unequal.returncode != 2 or unequal.stdout:
    raise SystemExit("installed training accepted unequal Decimal assumptions")
for tape in ("train", "validation", "test"):
    for expected in ("session and coverage not checked", "lot_size", "tick_size"):
        if not any(warning.startswith(tape + ": ") and expected in warning for warning in report["warnings"]):
            raise SystemExit("installed optional training omitted an unchecked profile constraint")
def quote(stamp, price):
    return {"at": stamp, "effective_at": stamp, "available_at": stamp,
            "ingested_at": stamp, "price": price}
extreme = {"initial_cash": "1000", "currency": "SYN", "instrument": "synthetic",
           "quantity": "999999999999999999e12", "fee": "0.000000000001",
           "quotes": [quote("2025-01-01T09:00:00Z", "1"),
                      quote("2025-01-01T10:00:00Z", "999999999999999999e12"),
                      quote("2025-01-01T11:00:00Z", "1")]}
env = QuoteGymEnv(extreme)
env.reset()
_, _, term, trunc, info = env.step(0)
if term or trunc or info["action_mask"].tolist() != [1, 0, 0]:
    raise SystemExit("installed optional RL rejected hold at an unsupported action precision")
_, _, _, _, info = env.step(1)
if info["action_accepted"] or info["refusal"] != "arithmetic_exceeds_supported_precision":
    raise SystemExit("installed optional RL did not report action arithmetic refusal")
env.close()
print("Wheel optional Gymnasium and training smoke: OK")
' "$project_root"
  fi
)
printf '%s\n' 'Local verification passed. Remote CI and release are separate gates.'
