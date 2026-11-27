"""Write two synthetic 30-stock HOSE-style daily bar files for tutorial 26.

``planted.csv`` hides a short-term reversal: a stock that closed below its 5-day mean tends to
rebound the next day. ``noise.csv`` has no structure at all. Both are deterministic.

Run from the repository root:  python examples/expressions/make_bars.py OUT_DIR
"""

import csv
import math
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

N_STOCKS, N_DAYS = 30, 500


def tick(price: float) -> int:
    return 10 if price < 10_000 else 50 if price < 50_000 else 100


def snap(price: float) -> float:
    return max(tick(price), round(price / tick(price)) * tick(price))


def make(path: Path, planted: bool, seed: int = 3) -> None:
    rng = random.Random(seed)
    symbols = [f"S{i:02d}" for i in range(N_STOCKS)]
    close = {s: rng.uniform(12_000, 90_000) for s in symbols}
    hist = {s: [close[s]] for s in symbols}
    day = datetime(2023, 1, 2, 8, tzinfo=UTC)
    with path.open("w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["symbol", "timestamp", "open", "high", "low", "close", "volume"])
        for _ in range(N_DAYS):
            while day.weekday() >= 5:
                day += timedelta(days=1)
            # signal known at yesterday's close: distance below the 5-day mean, standardised
            dev = {s: -(hist[s][-1] / (sum(hist[s][-5:]) / len(hist[s][-5:])) - 1) for s in symbols}
            mean = sum(dev.values()) / N_STOCKS
            sd = (sum((d - mean) ** 2 for d in dev.values()) / N_STOCKS) ** 0.5 or 1.0
            for s in symbols:
                ref = close[s]
                z = (dev[s] - mean) / sd if planted else 0.0
                r = max(-0.065, min(0.065, 0.0010 * z + rng.gauss(0, 0.016)))
                new = snap(ref * math.exp(r))
                op = snap(ref * math.exp(rng.gauss(0, 0.004)))
                hi = snap(max(op, new) * (1 + abs(rng.gauss(0, 0.004))))
                lo = snap(min(op, new) * (1 - abs(rng.gauss(0, 0.004))))
                vol = int(800_000 * math.exp(rng.gauss(0, 0.5)))
                out.writerow([s, day.isoformat(), op, hi, lo, new, vol])
                close[s] = new
                hist[s].append(new)
            day += timedelta(days=1)


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    target.mkdir(parents=True, exist_ok=True)
    make(target / "planted.csv", planted=True)
    make(target / "noise.csv", planted=False)
    print("wrote", target / "planted.csv", "and", target / "noise.csv")
