"""Constants shared by the research and simulation test files."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from vietquant import ResourceRef

ROOT = Path(__file__).resolve().parents[1]
SERIES = ResourceRef("series", "synthetic", "CPI", "v1")
ARGS = ("--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1")
HEADER = "period,revision,effective_at,available_at,ingested_at,value\n"
R1 = "2024-12,r1,2024-12-31T00:00:00Z,2025-01-05T00:00:00Z,2025-01-06T00:00:00Z,100\n"
R2 = "2024-12,r2,2024-12-31T00:00:00Z,2025-01-07T00:00:00Z,2025-01-08T00:00:00Z,103\n"
DECISIONS = [datetime(2025, 1, day, tzinfo=UTC) for day in (6, 7, 8)]
