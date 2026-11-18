"""Trusted, explicitly registered user adapter; input below is synthetic."""

import json
from datetime import UTC, datetime
from io import StringIO

from vietquant import ResourceRef, TemporalAdapterRegistry, load_temporal_csv, research_run


def custom_csv_adapter(stream, series):
    """Map a user CSV's published_at column to the core availability field."""
    return load_temporal_csv(stream, series, columns={"available_at": "published_at"})


def main() -> None:
    series = ResourceRef("series", "example", "macro", "v1")
    source = StringIO(
        "period,revision,effective_at,published_at,ingested_at,value\n"
        "2024-12,r1,2024-12-31T00:00:00Z,2025-01-05T00:00:00Z,"
        "2025-01-05T00:00:00Z,100\n"
    )
    registry = TemporalAdapterRegistry()
    registry.register("example-csv", "1", custom_csv_adapter)
    rows = registry.load("example-csv", "1", source, series)
    report = research_run(
        rows,
        series,
        [datetime(2025, 1, 4, tzinfo=UTC), datetime(2025, 1, 6, tzinfo=UTC)],
        test_size=1,
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
