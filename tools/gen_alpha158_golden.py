"""Generate the Alpha158 golden fixtures with Qlib's own expression engine.

Runs only in an environment that has ``pyqlib`` (it is not a VietQuant dependency and nothing
in the package imports this file)::

    $TMPDIR/vq-ext/.venv/bin/python tools/gen_alpha158_golden.py

It writes, under ``tests/fixtures/alpha158/``:

* ``ohlcv.csv``  -- seeded synthetic bars (``vietquant.data.bars`` CSV layout); every price and
  volume is exactly a float32 value, which is what Qlib stores;
* ``vwap.csv``   -- the ``$vwap`` field Qlib's Alpha158 expects (``symbol,timestamp,vwap``);
* ``golden.json``-- Qlib's output for the default Alpha158 config and a custom config, plus the
  Qlib version and this command.

The ``.bin`` layout re-implemented below is Qlib's ``FileFeatureStorage``: a little-endian
float32 array whose first element is the calendar index of the first value, followed by the
values; ``calendars/day.txt`` lists dates and ``instruments/all.txt`` the
``symbol<TAB>start<TAB>end`` spans.
"""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import qlib
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "alpha158"
SYMBOLS = ("AAA", "BBB", "CCC")
DAYS = 120
SEED = 158
FIELDS = ("open", "high", "low", "close", "volume", "vwap")
LABEL = "Ref($close, -2)/Ref($close, -1) - 1"
CUSTOM_CONFIG = {
    "kbar": {},
    "price": {"windows": [0, 1, 2], "feature": ["OPEN", "CLOSE", "VWAP"]},
    "volume": {"windows": [0, 1, 2]},
    "rolling": {"windows": [3, 7], "exclude": ["CORR", "ROC"]},
}
VN = timezone(timedelta(hours=7))


def f32(x: float) -> float:
    return float(np.float32(x))


def trading_days(n: int) -> list[date]:
    day, out = date(2024, 1, 2), []
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def synth(days: list[date]) -> dict[str, list[dict[str, float]]]:
    """Seeded OHLCV + vwap.  BBB has one zero-volume bar; CCC a flat stretch."""
    rng = random.Random(SEED)
    out: dict[str, list[dict[str, float]]] = {}
    for k, sym in enumerate(SYMBOLS):
        price, rows = 20.0 * (k + 1), []
        for i in range(len(days)):
            o = f32(price * (1 + rng.gauss(0, 0.004)))
            price *= math.exp(rng.gauss(0.0003, 0.015))
            c = f32(price)
            h = max(o, c, f32(max(o, c) * (1 + abs(rng.gauss(0, 0.006)))))
            low = min(o, c, f32(min(o, c) * (1 - abs(rng.gauss(0, 0.006)))))
            vol = float(round(rng.lognormvariate(13.0, 0.5)))
            vwap = f32(low + (h - low) * rng.random())
            if sym == "BBB" and i == 70:
                vol = 0.0
            if sym == "CCC" and 40 <= i < 52:
                o = h = low = c = f32(30.0)
                vwap = f32(30.0)
            rows.append(
                {"open": o, "high": h, "low": low, "close": c, "volume": f32(vol), "vwap": vwap}
            )
        out[sym] = rows
    return out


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


def qlib_frame(symbols: tuple[str, ...], fields: list[str], names: list[str], days: list[date]):
    frame = D.features(
        list(symbols),
        fields,
        start_time=days[0].isoformat(),
        end_time=days[-1].isoformat(),
        freq="day",
    )
    frame.columns = names
    return frame


def golden_block(frame, symbols, days, keep) -> dict:
    block: dict = {}
    for sym in symbols:
        sub = frame.xs(sym, level=0)
        idx = [i for i, d in enumerate(days) if keep(i)]
        values = []
        for i in idx:
            row = sub.loc[np.datetime64(days[i].isoformat())]
            values.append([_cell(v) for v in row.to_numpy(dtype="float32")])
        block[sym] = {"rows": idx, "values": values}
    return block


def _cell(v: np.floating) -> float | str | None:
    x = float(v)
    if math.isnan(x):
        return None
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return float(str(np.float32(v)))  # shortest float32 decimal


def main() -> None:
    days = trading_days(DAYS)
    data = synth(days)
    OUT.mkdir(parents=True, exist_ok=True)
    with (
        (OUT / "ohlcv.csv").open("w", newline="") as f,
        (OUT / "vwap.csv").open("w", newline="") as g,
    ):
        f.write("symbol,timestamp,open,high,low,close,volume\n")
        g.write("symbol,timestamp,vwap\n")
        for sym, rows in data.items():
            for d, r in zip(days, rows, strict=True):
                ts = datetime(d.year, d.month, d.day, 15, tzinfo=VN).isoformat()
                f.write(
                    f"{sym},{ts},{r['open']!r},{r['high']!r},{r['low']!r},{r['close']!r},"
                    f"{r['volume']!r}\n"
                )
                g.write(f"{sym},{ts},{r['vwap']!r}\n")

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
        fields, names = Alpha158DL.get_feature_config()
        fields.append(LABEL)
        names.append("LABEL0")
        default = qlib_frame(SYMBOLS, fields, names, days)
        cfields, cnames = Alpha158DL.get_feature_config(CUSTOM_CONFIG)
        custom = qlib_frame(SYMBOLS, cfields, cnames, days)

    def keep(i: int) -> bool:
        return i < 14 or i % 5 == 0 or i in (59, 60, 61, DAYS - 1)

    golden = {
        "qlib_version": qlib.__version__,
        "numpy_version": np.__version__,
        "command": "python tools/gen_alpha158_golden.py",
        "dtype": "float32 (qlib stores and returns float32)",
        "seed": SEED,
        "label_expression": LABEL,
        "dates": [d.isoformat() for d in days],
        "default": {"names": names, "symbols": golden_block(default, SYMBOLS, days, keep)},
        "custom": {
            "config": CUSTOM_CONFIG,
            "names": cnames,
            "symbols": golden_block(custom, SYMBOLS, days, keep),
        },
    }
    (OUT / "golden.json").write_text(json.dumps(golden, separators=(",", ":")) + "\n")
    print(f"qlib {qlib.__version__}: {len(names) - 1} features, wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
