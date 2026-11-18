"""Two synthetic, explicitly registered temporal CSV adapters for VietQuant.

This is trusted in-process example code, not a provider or market integration.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from io import StringIO
from typing import TextIO

from vietquant import (
    TEMPORAL_ADAPTER_INTERFACE,
    Capability,
    CapabilityStatus,
    NegotiatedTemporalAdapterRegistry,
    ResourceRef,
    TemporalAdapterDeclaration,
    TemporalObservation,
    load_temporal_csv,
    research_run,
)

ADAPTER_VERSION = "1"
REQUIRED = ("temporal", "revisions")
_PROFILES = {
    "macro": {
        "name": "example-macro-csv",
        "columns": {"available_at": "published_at"},
        "fixture": (
            "period,revision,effective_at,published_at,ingested_at,value\n"
            "2025-01,r1,2025-01-01T00:00:00Z,2025-01-02T00:00:00Z,"
            "2025-01-02T00:00:00Z,100\n"
            "2025-01,r2,2025-01-01T00:00:00Z,2025-01-04T00:00:00Z,"
            "2025-01-04T00:00:00Z,101\n"
        ),
    },
    "price": {
        "name": "example-price-csv",
        "columns": {
            "period": "day",
            "revision": "revision_id",
            "effective_at": "event_at",
            "available_at": "published_at",
            "ingested_at": "received_at",
            "value": "close",
        },
        "fixture": (
            "day,revision_id,event_at,published_at,received_at,close\n"
            "2025-01-01,r1,2025-01-01T00:00:00Z,2025-01-02T00:00:00Z,"
            "2025-01-02T00:00:00Z,50\n"
            "2025-01-01,r2,2025-01-01T00:00:00Z,2025-01-04T00:00:00Z,"
            "2025-01-04T00:00:00Z,51\n"
        ),
    },
}


def register_adapter(registry: NegotiatedTemporalAdapterRegistry, profile: str) -> str:
    """Register one trusted example loader; return its exact registry name."""
    if not isinstance(registry, NegotiatedTemporalAdapterRegistry):
        raise TypeError("registry must be a NegotiatedTemporalAdapterRegistry")
    if not isinstance(profile, str) or profile not in _PROFILES:
        raise ValueError("unknown synthetic adapter profile")
    selected = _PROFILES[profile]
    name = selected["name"]
    columns = dict(selected["columns"])
    declaration = TemporalAdapterDeclaration(
        name,
        ADAPTER_VERSION,
        TEMPORAL_ADAPTER_INTERFACE,
        (
            ("temporal", Capability(CapabilityStatus.SUPPORTED)),
            ("revisions", Capability(CapabilityStatus.SUPPORTED)),
            ("orderbook", Capability(CapabilityStatus.UNSUPPORTED, "not supplied by CSV example")),
        ),
    )

    def load(stream: TextIO, series: ResourceRef) -> tuple[TemporalObservation, ...]:
        return load_temporal_csv(stream, series, columns=columns)

    registry.register(declaration, load)
    return name


def demo() -> dict[str, object]:
    """Run each synthetic schema through registered adapter and decision-time research."""
    registry = NegotiatedTemporalAdapterRegistry()
    output: dict[str, object] = {}
    for profile in ("macro", "price"):
        name = register_adapter(registry, profile)
        series = ResourceRef("series", "synthetic-example", profile, "1")
        fixture = _PROFILES[profile]["fixture"]
        rows = registry.load(name, ADAPTER_VERSION, StringIO(fixture), series, required=REQUIRED)
        report = research_run(
            rows,
            series,
            [datetime(2025, 1, 3, tzinfo=UTC), datetime(2025, 1, 5, tzinfo=UTC)],
            test_size=1,
        )
        output[profile] = {
            "adapter": name,
            "train_revision": report["train"][0]["observations"][0]["revision"],
            "train_value": report["train"][0]["observations"][0]["value"],
            "test_revision": report["test"][0]["observations"][0]["revision"],
            "test_value": report["test"][0]["observations"][0]["value"],
        }
    return {
        "mode": "synthetic_external_adapter_demo",
        "profiles": output,
        "warnings": [
            "synthetic data and caller-declared clocks do not establish market provenance",
            "trusted in-process adapter code is not sandboxed or rights authorization",
        ],
    }


def main() -> None:
    print(json.dumps(demo(), ensure_ascii=True, sort_keys=True))


if __name__ == "__main__":
    main()
