"""Separately installed example adapter package against the installed wheel."""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
import sys
from io import StringIO
from pathlib import Path

import vietquant_example_adapters as example

import vietquant as v

for module in (v, example):
    if not Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit("adapter example or core did not come from installed wheels")
if importlib.metadata.version("vietquant-example-temporal-adapters") != "0.0.0.dev0":
    raise SystemExit("installed adapter example metadata mismatch")
run = subprocess.run(
    [sys.executable, "-I", "-m", "vietquant_example_adapters"],
    capture_output=True,
    text=True,
    check=True,
)
report = json.loads(run.stdout)
expected = {"macro": ("100", "101"), "price": ("50", "51")}
if report["mode"] != "synthetic_external_adapter_demo" or any(
    (report["profiles"][k]["train_value"], report["profiles"][k]["test_value"]) != values
    for k, values in expected.items()
):
    raise SystemExit("installed adapter example did not replay synthetic revisions")
registry = v.NegotiatedTemporalAdapterRegistry()
name = example.register_adapter(registry, "price")
series = v.ResourceRef("series", "fixture", "price", "1")
stream = StringIO("sentinel")
for capability, status in (
    ("orderbook", v.CapabilityStatus.UNSUPPORTED),
    ("missing", v.CapabilityStatus.UNKNOWN),
):
    try:
        registry.load(name, example.ADAPTER_VERSION, stream, series, required=[capability])
    except v.AdapterNegotiationError as exc:
        if exc.assessment.status is not status:
            raise SystemExit("adapter example refusal returned incorrect assessment") from None
    else:
        raise SystemExit("adapter example accepted unsupported capability")
    if stream.tell():
        raise SystemExit("adapter example read input before capability refusal")
print("Separate installed adapter example: OK")
