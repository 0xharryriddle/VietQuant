"""Tutorial 25: one market maker, one tape, four queue models, three latencies.

Run from examples/hft after `vietquant hft synth tape.csv ...`:  python compare_queues.py
"""

import json
from pathlib import Path

from vietquant.hft.config import run_config

base = json.loads((Path(__file__).parent / "mm_prob_1ms.json").read_text())
base["data"]["path"] = str(Path(__file__).parent / "tape.csv")
queues = {
    "front (optimistic)": "front",
    "prob power(2)": {"model": "prob", "fn": "power", "n": 2},
    "risk averse": "risk_averse",
    "strict (pessimistic)": "strict",
}
cols = ("queue", "latency", "fills", "gross pnl", "fees", "net pnl", "cancels lost")
widths = (8, 7, 12, 11, 12, 14)
print(f"{cols[0]:22}" + "".join(f"{c:>{w}}" for c, w in zip(cols[1:], widths, strict=True)))
for name, queue in queues.items():
    for ms in (1, 20, 100):
        cfg = json.loads(json.dumps(base))
        cfg["queue"] = queue
        cfg["latency"] = {
            "model": "constant",
            "entry_ns": ms * 1_000_000,
            "response_ns": ms * 1_000_000,
        }
        s = run_config(cfg).stats
        gross = s["pnl"] + s["fees"]
        print(
            f"{name:22}{ms:>6}ms{s['num_fills']:>7}{gross:>12,.0f}{s['fees']:>11,.0f}"
            f"{s['pnl']:>12,.0f}{s['cancel_races_lost']:>14}"
        )
