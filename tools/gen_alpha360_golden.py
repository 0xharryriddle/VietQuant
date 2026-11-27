"""Generate the Alpha360 golden fixture with Qlib's own expression engine.

Runs only in an environment that has ``pyqlib`` (not a VietQuant dependency)::

    uv venv -p 3.11 /tmp/vqq && uv pip install -p /tmp/vqq/bin/python pyqlib==0.9.7
    /tmp/vqq/bin/python tools/gen_alpha360_golden.py

It reads the Alpha158 fixtures ``tests/fixtures/alpha158/{ohlcv,vwap}.csv`` (seeded, exactly
float32 values, one zero-volume bar, one flat stretch), builds a Qlib ``.bin`` provider from them
(layout as in ``tools/gen_alpha158_golden.py``), evaluates ``Alpha360DL.get_feature_config()``
plus the label through ``D.features`` and writes ``tests/fixtures/alpha360/golden.json``.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import qlib
from qlib.contrib.data.loader import Alpha360DL
from qlib.data import D

ROOT = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
OUT = ROOT / "alpha360"
FIELDS = ("open", "high", "low", "close", "volume", "vwap")
LABEL = "Ref($close, -2)/Ref($close, -1) - 1"


def load() -> tuple[list[date], dict[str, list[dict[str, float]]]]:
    rows: dict[str, dict[str, dict[str, float]]] = {}
    with (ROOT / "alpha158" / "ohlcv.csv").open() as f:
        for r in csv.DictReader(f):
            d = r["timestamp"][:10]
            rows.setdefault(r["symbol"], {})[d] = {k: float(r[k]) for k in FIELDS[:5]}
    with (ROOT / "alpha158" / "vwap.csv").open() as f:
        for r in csv.DictReader(f):
            rows[r["symbol"]][r["timestamp"][:10]]["vwap"] = float(r["vwap"])
    days = sorted(next(iter(rows.values())))
    return [date.fromisoformat(d) for d in days], {s: [rows[s][d] for d in days] for s in rows}


def dump_bin(root: Path, days: list[date], data: dict[str, list[dict[str, float]]]) -> None:
    (root / "calendars").mkdir(parents=True)
    (root / "instruments").mkdir()
    (root / "calendars" / "day.txt").write_text("\n".join(d.isoformat() for d in days) + "\n")
    lines = [f"{s}\t{days[0]}\t{days[-1]}" for s in data]
    (root / "instruments" / "all.txt").write_text("\n".join(lines) + "\n")
    for sym, rows in data.items():
        folder = root / "features" / sym.lower()
        folder.mkdir(parents=True)
        for field in FIELDS:
            values = np.array([r[field] for r in rows], dtype="<f")
            np.hstack([np.float32(0), values]).astype("<f").tofile(folder / f"{field}.day.bin")


def cell(v: np.floating) -> float | str | None:
    x = float(v)
    if math.isnan(x):
        return None
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(str(np.float32(v)))


def main() -> None:
    days, data = load()
    n = len(days)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "qdata"
        dump_bin(root, days, data)
        qlib.init(
            provider_uri=str(root),
            region="cn",
            expression_cache=None,
            dataset_cache=None,
            kernels=1,
        )
        fields, names = Alpha360DL.get_feature_config()
        fields.append(LABEL)
        names.append("LABEL0")
        frame = D.features(
            list(data),
            fields,
            start_time=days[0].isoformat(),
            end_time=days[-1].isoformat(),
            freq="day",
        )
        frame.columns = names

    keep = [i for i in range(n) if i < 4 or i % 7 == 0 or i in (58, 59, 60, 61, n - 1)]
    symbols = {}
    for sym in data:
        sub = frame.xs(sym, level=0)
        values = [
            [cell(v) for v in sub.loc[np.datetime64(days[i].isoformat())].to_numpy(dtype="float32")]
            for i in keep
        ]
        symbols[sym] = {"rows": keep, "values": values}
    golden = {
        "qlib_version": qlib.__version__,
        "numpy_version": np.__version__,
        "command": "python tools/gen_alpha360_golden.py",
        "dtype": "float32 (qlib stores and returns float32)",
        "inputs": "tests/fixtures/alpha158/ohlcv.csv + vwap.csv",
        "label_expression": LABEL,
        "dates": [d.isoformat() for d in days],
        "names": names,
        "symbols": symbols,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "golden.json").write_text(json.dumps(golden, separators=(",", ":")) + "\n")
    print(f"qlib {qlib.__version__}: {len(names) - 1} features, wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
