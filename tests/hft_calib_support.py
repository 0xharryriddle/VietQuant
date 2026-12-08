"""Shared synthetic worlds for the hft calibration, divergence and funding tests.

Everything is generated: a seeded market-by-order tape with a known cancellation law, its
market-by-price projection, order intents, and the recording a world that behaves exactly like
the simulator would write ("real" orders made by the engine itself with known parameters).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from vietquant.hft import ConstantLatency, HftAsset
from vietquant.hft.asset import FeeModel
from vietquant.hft.calibrate import l2_from_l3, probe_intents, synthetic_queue_tape
from vietquant.hft.divergence import (
    OrderIntent,
    RealOrder,
    SimRun,
    orders_from_events,
    recording_from_sim,
    replay_intents,
)
from vietquant.hft.events import Event

INSTRUMENT = "SIM:X"
ASSET = HftAsset("SIM", Decimal(1), Decimal(1))
LATENCY = ConstantLatency(300_000, 200_000)
FEES = FeeModel(maker_bps=Decimal("-1"), taker_bps=Decimal("4.5"))
SEC = 1_000_000_000


@dataclass(slots=True)
class World:
    l3: list[Event]
    l2: list[Event]
    intents: list[OrderIntent]


def world(
    seed: int = 2,
    n_events: int = 40_000,
    *,
    cancel_bias: float = 1.0,
    market_share: float = 0.03,
    horizon_ns: int = 8 * SEC,
    offsets: tuple[int, ...] = (0, 1, 2, 3),
    taker_every: int = 7,
) -> World:
    """A tape and probe intents; every ``taker_every``-th buy at the touch becomes an IOC that
    crosses the spread (a taker fill), the rest are passive and cancelled after the horizon."""
    l3 = synthetic_queue_tape(
        seed=seed, n_events=n_events, cancel_bias=cancel_bias, market_share=market_share
    )
    l2 = l2_from_l3(l3)
    probes = probe_intents(
        l2, ASSET, horizon_ns=horizon_ns, spacing_ns=SEC, offsets=offsets, max_probes=400
    )
    intents: list[OrderIntent] = []
    n = 0
    for p in probes:
        if p.client_order_id.startswith("a") and p.client_order_id.endswith(".0"):
            n += 1
            if n % taker_every == 0:  # a buy IOC at the ask price takes liquidity
                intents.append(
                    OrderIntent(f"t{n}", 1, p.quantity, p.submit_ts, p.price, "ioc", None)
                )
        intents.append(p)
    return World(l3, l2, intents)


def simulate(
    w: World,
    *,
    queue: Any = None,
    latency: Any = LATENCY,
    fees: FeeModel = FEES,
    funding: Any = None,
) -> SimRun:
    return replay_intents(
        w.l2, ASSET, w.intents, latency=latency, queue=queue, fees=fees, funding=funding
    )


def real_orders(
    w: World, *, queue: Any, latency: Any = LATENCY, fees: FeeModel = FEES, funding: Any = None
) -> tuple[list[Any], list[RealOrder]]:
    """The recording a world with exactly this queue/latency/fees would write, and its orders."""
    sim = simulate(w, queue=queue, latency=latency, fees=fees, funding=funding)
    recording = recording_from_sim(sim, ASSET, w.intents, latency, instrument=INSTRUMENT)
    tifs = {i.client_order_id: i.tif for i in w.intents}
    return recording, orders_from_events(recording, instrument=INSTRUMENT, tifs=tifs)
