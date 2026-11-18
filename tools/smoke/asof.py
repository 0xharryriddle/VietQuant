"""Installed point-in-time CSV CLI selection and cutoff validation."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

fixture = Path("synthetic-input.csv")
with fixture.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        ["kind", "namespace", "name", "version", "period", "revision", "available_at", "value"]
    )
    writer.writerow(
        ["series", "fixture", "CPI", "v1", "2024-12", "r1", "2025-01-05T00:00:00Z", "100"]
    )
    writer.writerow(
        ["series", "fixture", "CPI", "v1", "2024-12", "r2", "2025-01-07T00:00:00Z", "103"]
    )
cli = Path(sys.executable).with_name("vietquant")
base = [
    str(cli),
    "asof",
    str(fixture),
    "--kind",
    "series",
    "--namespace",
    "fixture",
    "--name",
    "CPI",
    "--version",
    "v1",
    "--at",
]
for cutoff, expected in (("2025-01-06T00:00:00Z", "r1"), ("2025-01-08T00:00:00Z", "r2")):
    run = subprocess.run([*base, cutoff], capture_output=True, text=True, check=True)
    if json.loads(run.stdout)["observations"][0]["revision"] != expected:
        raise SystemExit("wheel asof CLI selected the wrong revision")
bad = subprocess.run([*base, "2025-01-06T00:00:00"], capture_output=True, text=True)
if bad.returncode == 0 or bad.stdout:
    raise SystemExit("wheel asof CLI accepted a cutoff without UTC offset")
too_precise = subprocess.run(
    [*base, "2025-01-06T00:00:00.1234569Z"], capture_output=True, text=True
)
if too_precise.returncode != 2 or too_precise.stdout:
    raise SystemExit("wheel asof CLI accepted a sub-microsecond cutoff")
print("Wheel CSV asof CLI: OK")
