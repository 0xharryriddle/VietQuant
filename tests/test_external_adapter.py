"""Exercise the independent synthetic adapter package through the real registry."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from threading import Event

import pytest

from vietquant import (
    AdapterLoadCancelled,
    AdapterNegotiationError,
    CapabilityStatus,
    NegotiatedTemporalAdapterRegistry,
    ResourceRef,
    research_run,
)

MODULE = (
    Path(__file__).resolve().parents[1]
    / "examples/declared_temporal_adapter/src/vietquant_example_adapters.py"
)


@pytest.fixture
def adapter():
    spec = importlib.util.spec_from_file_location("synthetic_external_adapter_test", MODULE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_two_synthetic_schemas_run_through_research(adapter, capsys) -> None:
    assert capsys.readouterr().out == ""
    report = adapter.demo()
    assert report["mode"] == "synthetic_external_adapter_demo"
    assert report["profiles"] == {
        "macro": {
            "adapter": "example-macro-csv",
            "train_revision": "r1",
            "train_value": "100",
            "test_revision": "r2",
            "test_value": "101",
        },
        "price": {
            "adapter": "example-price-csv",
            "train_revision": "r1",
            "train_value": "50",
            "test_revision": "r2",
            "test_value": "51",
        },
    }
    assert any("not sandboxed" in warning for warning in report["warnings"])


@pytest.mark.parametrize("profile", ["macro", "price"])
def test_negotiated_capabilities_reject_before_reading_input(adapter, profile: str) -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    name = adapter.register_adapter(registry, profile)
    stream = StringIO("sentinel")
    series = ResourceRef("series", "fixture", profile, "1")
    for capability, status in (
        ("orderbook", CapabilityStatus.UNSUPPORTED),
        ("missing", CapabilityStatus.UNKNOWN),
    ):
        with pytest.raises(AdapterNegotiationError) as exc:
            registry.load(name, adapter.ADAPTER_VERSION, stream, series, required=[capability])
        assert exc.value.assessment.status is status and stream.tell() == 0
    with pytest.raises(ValueError, match="already registered"):
        adapter.register_adapter(registry, profile)
    with pytest.raises(ValueError, match="not registered"):
        registry.load(name, "different", stream, series, required=adapter.REQUIRED)
    assert stream.tell() == 0


def test_unknown_profile_invalid_csv_and_invalid_registry_are_refused(adapter) -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    with pytest.raises(ValueError, match="unknown synthetic"):
        adapter.register_adapter(registry, "not-a-profile")
    with pytest.raises(TypeError, match="registry"):
        adapter.register_adapter(object(), "macro")
    name = adapter.register_adapter(registry, "macro")
    stream = StringIO("not,the,expected,header\n")
    with pytest.raises(ValueError):
        registry.load(
            name,
            adapter.ADAPTER_VERSION,
            stream,
            ResourceRef("series", "fixture", "macro", "1"),
            required=adapter.REQUIRED,
        )
    assert not stream.closed


@pytest.mark.parametrize("profile", ["macro", "price"])
def test_external_adapter_honours_pre_cancel_and_allows_uncancelled_load(
    adapter, profile: str
) -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    name = adapter.register_adapter(registry, profile)
    stream = StringIO(adapter._PROFILES[profile]["fixture"])
    series = ResourceRef("series", "fixture", profile, "1")
    cancelled = Event()
    cancelled.set()
    with pytest.raises(AdapterLoadCancelled):
        registry.load(
            name,
            adapter.ADAPTER_VERSION,
            stream,
            series,
            required=adapter.REQUIRED,
            cancel=cancelled,
        )
    assert stream.tell() == 0 and not stream.closed
    rows = registry.load(
        name, adapter.ADAPTER_VERSION, stream, series, required=adapter.REQUIRED, cancel=Event()
    )
    assert len(rows) == 2 and not stream.closed


@pytest.mark.parametrize(("profile", "late_value"), [("macro", "999"), ("price", "999")])
def test_future_revision_changes_later_research_not_earlier_decision(
    adapter, profile: str, late_value: str
) -> None:
    registry = NegotiatedTemporalAdapterRegistry()
    name = adapter.register_adapter(registry, profile)
    series = ResourceRef("series", "synthetic-example", profile, "1")
    fixture = adapter._PROFILES[profile]["fixture"]
    baseline_value = {"macro": "101", "price": "51"}[profile]
    changed = fixture.replace(f",{baseline_value}\n", f",{late_value}\n")
    assert changed != fixture
    decisions = [datetime(2025, 1, 3, tzinfo=UTC), datetime(2025, 1, 5, tzinfo=UTC)]

    def run(text: str) -> dict:
        rows = registry.load(
            name, adapter.ADAPTER_VERSION, StringIO(text), series, required=adapter.REQUIRED
        )
        return research_run(rows, series, decisions, test_size=1)

    first, second = run(fixture), run(changed)
    assert first["train"] == second["train"]
    assert first["test"][0]["observations"][0]["value"] == baseline_value
    assert second["test"][0]["observations"][0]["value"] == late_value


def test_import_does_not_run_example_or_register_itself(adapter, capsys) -> None:
    assert "vietquant_example_adapters" not in sys.modules
    assert callable(adapter.register_adapter) and capsys.readouterr().out == ""
