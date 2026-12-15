"""Public API, capability and adapter-registry checks against the installed wheel.

Run with the clean-install interpreter in isolated mode (``python -I``).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from decimal import Decimal
from io import StringIO
from pathlib import Path
from threading import Event

import vietquant as module
import vietquant.cli.common as cli_common
import vietquant.cli.parser as cli_parser
import vietquant.cli.research as cli_research
import vietquant.cli.store as cli_store
import vietquant.cli.strategy as cli_strategy
import vietquant.core.identity as identity
import vietquant.core.jsonio as jsonio
import vietquant.data.quality as quality
import vietquant.data.snapshot as snapshot
import vietquant.data.store as store
import vietquant.data.stream_journal as stream_journal
import vietquant.data.temporal as temporal
import vietquant.data.temporal_store as temporal_store
import vietquant.market.profile as profile_module
import vietquant.research.decision as decision
import vietquant.research.manifest as manifest
import vietquant.sim.episode as episode
import vietquant.sim.ledger as ledger
import vietquant.sim.temporal_backtest as temporal_backtest
import vietquant.localtool.dispatch as dispatch
from vietquant import (
    Capability,
    CapabilityStatus,
    Observation,
    ResourceRef,
    assess_capabilities,
    latest_observations,
)

prefix = Path(sys.prefix).resolve()
if not Path(module.__file__).resolve().is_relative_to(prefix):
    raise SystemExit("vietquant package is not from the installed wheel")
for part in (
    cli_common,
    cli_parser,
    cli_research,
    cli_store,
    cli_strategy,
    identity,
    jsonio,
    quality,
    snapshot,
    store,
    stream_journal,
    temporal,
    temporal_store,
    profile_module,
    decision,
    manifest,
    episode,
    ledger,
    temporal_backtest,
    dispatch,
):
    if not Path(part.__file__).resolve().is_relative_to(prefix):
        raise SystemExit(f"{part.__name__} is not from the installed wheel")
if (
    module.ResourceRef is not identity.ResourceRef
    or module.load_temporal_csv is not temporal.load_temporal_csv
    or module.NegotiatedTemporalAdapterRegistry is not temporal.NegotiatedTemporalAdapterRegistry
    or module.temporal_quality is not quality.temporal_quality
    or module.decision_research is not decision.decision_research
    or module.research_run is not decision.research_run
    or module.walk_forward_folds is not decision.walk_forward_folds
    or module.research_from_manifest is not manifest.research_from_manifest
    or module.encode_temporal_snapshot is not snapshot.encode_temporal_snapshot
    or module.decode_temporal_snapshot is not snapshot.decode_temporal_snapshot
    or module.invoke_local_tool is not dispatch.invoke_local_tool
    or module.append_stream_journal is not stream_journal.append_stream_journal
    or module.store_temporal_batch is not temporal_store.store_temporal_batch
    or module.store_temporal_backfill is not temporal_store.store_temporal_backfill
    or module.SimulationError is not profile_module.SimulationError
    or module.simulate_scenario is not ledger.simulate_scenario
    or module.replay_policy_tape is not episode.replay_policy_tape
    or module.backtest_temporal_observations is not temporal_backtest.backtest_temporal_observations
):
    raise SystemExit("wheel public API is not wired to the defining modules")
if not callable(cli_parser.build_parser) or not callable(cli_research.run_manifest):
    raise SystemExit("wheel CLI modules lost their entry points")

declared = {"prices": Capability(CapabilityStatus.SUPPORTED)}
missing = assess_capabilities(["prices", "orderbook"], declared)
if missing.status is not CapabilityStatus.UNKNOWN or missing.findings[1].reason != "not declared":
    raise SystemExit("wheel capability missing control failed")
supported = assess_capabilities(["prices"], declared)
if supported.status is not CapabilityStatus.SUPPORTED:
    raise SystemExit("wheel capability supported control failed")
registry = module.NegotiatedTemporalAdapterRegistry()
declaration = module.TemporalAdapterDeclaration(
    "synthetic",
    "1",
    module.TEMPORAL_ADAPTER_INTERFACE,
    (("temporal", Capability(CapabilityStatus.SUPPORTED)),),
)
calls = []


def loader(stream, series):
    calls.append(series)
    return module.load_temporal_csv(stream, series)


registry.register(declaration, loader)
series = ResourceRef("series", "fixture", "macro", "1")
text = (
    "period,revision,effective_at,available_at,ingested_at,value\n"
    "2025-01,r1,2025-01-01T00:00:00Z,2025-01-02T00:00:00Z,"
    "2025-01-02T00:00:00Z,100\n"
)
stream = StringIO(text)
try:
    registry.load("synthetic", "1", stream, series, required=["missing"])
except module.AdapterNegotiationError as exc:
    if exc.assessment.status is not CapabilityStatus.UNKNOWN:
        raise SystemExit("wheel adapter missing declaration reported incorrectly") from None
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
retry_rows = registry.load(
    "synthetic", "1", cancelled_stream, series, required=["temporal"], cancel=cancel
)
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
