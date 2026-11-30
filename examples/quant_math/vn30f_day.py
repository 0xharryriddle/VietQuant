"""Tutorial 29 (docs/tutorials/29-quant-mathematics.md): quant mathematics on a simulated VN30F day.

Everything is synthetic and seeded; nothing here is market data.  The tutorial calls the
generators below and the library directly; ``tests/test_tutorial_quant_math.py`` re-runs every
code block of the tutorial.

    uv run --locked --no-sync python examples/quant_math/vn30f_day.py   # prints a summary
"""

from __future__ import annotations

import math
import random
from typing import Any

from vietquant.optimal import round_to_tick
from vietquant.pointprocess import ExpHawkes, simulate_exact

TICK = 0.1
REFERENCE = 1500.0
OPEN_AM, OPEN_PM = 9 * 3600 + 15 * 60, 13 * 3600  # seconds after midnight
LEN_AM, LEN_PM = 8100.0, 5400.0  # 09:15-11:30 and 13:00-14:30
DAILY_VOL = 0.01  # diffusive volatility of the efficient price per day
JUMP_AT = 13 * 3600 + 45 * 60  # a +6 point jump at 13:45
JUMP_SIZE = 6.0
HAWKES = ExpHawkes.from_branching(mu=0.3, branching=0.6, beta=2.0)  # events per second


def simulate_day(seed: int = 29) -> dict[str, Any]:
    """Trade times from a Hawkes process per session, efficient price + bounce -> tick prices."""
    rng = random.Random(seed)
    times: list[float] = []
    for offset, length, s in ((OPEN_AM, LEN_AM, seed), (OPEN_PM, LEN_PM, seed + 1)):
        times += [offset + t for t in simulate_exact(HAWKES, length, seed=s, burn_in=60.0)]
    sd_per_sqrt_s = REFERENCE * DAILY_VOL / math.sqrt(LEN_AM + LEN_PM)
    x, prev, jumped = REFERENCE, times[0], False
    prices: list[float] = []
    for t in times:
        if t - prev < 1000.0:  # inside a session
            x += rng.gauss(0.0, sd_per_sqrt_s * math.sqrt(t - prev))
        if not jumped and t >= JUMP_AT:
            x, jumped = x + JUMP_SIZE, True
        prev = t
        prices.append(round_to_tick(x + 0.05 * rng.choice((-1.0, 1.0)), TICK))
    return {"times": times, "prices": prices, "morning": [t for t in times if t < 12 * 3600]}


def minute_bars(times: list[float], prices: list[float]) -> tuple[list[float], list[float]]:
    """Last trade price of every minute (previous-tick sampling)."""
    bar_t: list[float] = []
    bar_p: list[float] = []
    for t, p in zip(times, prices, strict=True):
        minute = int(t // 60)
        if bar_t and int(bar_t[-1] // 60) == minute:
            bar_t[-1], bar_p[-1] = t, p
        else:
            bar_t.append(t)
            bar_p.append(p)
    return bar_t, bar_p


def simulate_l1(n: int = 20000, seed: int = 5) -> dict[str, list[float]]:
    """A toy level-1 chain: one-tick spread, queue sizes random-walk, the mid follows imbalance."""
    rng = random.Random(seed)
    mid, qb, qa = 15000, rng.randint(1, 30), rng.randint(1, 30)  # mid in ticks
    out: dict[str, list[float]] = {"bid": [], "ask": [], "bid_size": [], "ask_size": []}
    for _ in range(n):
        out["bid"].append(round(mid * TICK, 1))
        out["ask"].append(round((mid + 1) * TICK, 1))
        out["bid_size"].append(qb)
        out["ask_size"].append(qa)
        imbalance = qb / (qb + qa)
        if rng.random() < 0.25:  # the mid moves; both queues are rebuilt
            mid += 1 if rng.random() < 0.5 + 0.8 * (imbalance - 0.5) else -1
            qb, qa = rng.randint(1, 30), rng.randint(1, 30)
        else:
            qb, qa = max(1, qb + rng.randint(-5, 5)), max(1, qa + rng.randint(-5, 5))
    return out


def main() -> None:
    day = simulate_day()
    book = simulate_l1()
    prices = day["prices"]
    print(f"ticks {len(prices)}  range {min(prices):.1f}-{max(prices):.1f}")
    print(f"morning ticks {len(day['morning'])}  L1 rows {len(book['bid'])}")


if __name__ == "__main__":
    main()
