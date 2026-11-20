"""Paper trading: the simulated venue driven by a live feed on a wall clock.

:class:`PaperVenue` *is* :class:`~vietquant.runtime.venues.sim.SimulatedVenue` (same fills,
same fees, same queue model); what differs is the surroundings: the runtime runs it with a
:class:`~vietquant.runtime.clock.LiveClock`, events arrive from real feeds with receive-time
``ts_init``, and ``latency_ns`` is a real delay on the asyncio loop (order arrival is a clock
alarm), so a quiet feed still delivers acknowledgements on time.  Orders never leave the
process: nothing is sent to any broker.
"""

from __future__ import annotations

from vietquant.runtime.venues.sim import SimulatedVenue


class PaperVenue(SimulatedVenue):
    """Simulator for paper trading; see :class:`SimulatedVenue` for the model."""

    name = "paper"

    def __init__(self, *args: object, id_prefix: str = "PAPER", **kwargs: object) -> None:
        super().__init__(*args, id_prefix=id_prefix, **kwargs)  # type: ignore[arg-type]
