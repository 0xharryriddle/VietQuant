"""hftbacktest-class tick / L2 / L3 backtester with queue-position, latency and fill models.

See ``docs/hft.md``.  Import submodules directly; this package keeps the import light.
"""

from __future__ import annotations

from vietquant.hft.asset import FeeModel, HftAsset, State
from vietquant.hft.depth import Depth
from vietquant.hft.engine import HftBacktest
from vietquant.hft.events import (
    Event,
    correct_event_order,
    depth_event,
    trade_event,
    validate_event_order,
)
from vietquant.hft.exchange import NoPartialFill, PartialFill
from vietquant.hft.impact import ImpactModel
from vietquant.hft.latency import (
    ConstantLatency,
    CubicLatency,
    FeedLatency,
    IntpOrderLatency,
    LatencyModel,
)
from vietquant.hft.orders import Order, OrderType, Status, TimeInForce
from vietquant.hft.queue import (
    FrontQueue,
    L3FifoQueue,
    ProbQueue,
    QueueModel,
    RiskAverseQueue,
    StrictCrossQueue,
)
from vietquant.hft.stats import HftResult

__all__ = [
    "ConstantLatency",
    "CubicLatency",
    "Depth",
    "Event",
    "FeeModel",
    "FeedLatency",
    "FrontQueue",
    "HftAsset",
    "HftBacktest",
    "HftResult",
    "ImpactModel",
    "IntpOrderLatency",
    "L3FifoQueue",
    "LatencyModel",
    "NoPartialFill",
    "Order",
    "OrderType",
    "PartialFill",
    "ProbQueue",
    "QueueModel",
    "RiskAverseQueue",
    "State",
    "Status",
    "StrictCrossQueue",
    "TimeInForce",
    "correct_event_order",
    "depth_event",
    "trade_event",
    "validate_event_order",
]
