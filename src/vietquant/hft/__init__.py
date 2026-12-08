"""hftbacktest-class tick / L2 / L3 backtester with queue-position, latency and fill models.

See ``docs/hft.md`` and ``docs/hft-calibration.md``.  Import submodules directly; this package
keeps the import light: the calibration and divergence names below load on first use.
"""

from __future__ import annotations

import importlib
from typing import Any

from vietquant.hft.asset import FeeModel, HftAsset, State
from vietquant.hft.depth import Depth
from vietquant.hft.engine import HftBacktest
from vietquant.hft.events import (
    Event,
    correct_event_order,
    depth_event,
    trade_event,
    validate_event_order,
    with_feed_latency,
)
from vietquant.hft.exchange import NoPartialFill, PartialFill
from vietquant.hft.fees import FundingPoint, FundingSchedule, fee_model, fee_tier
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

_LAZY = {
    "CalibratedHft": "vietquant.hft.calibrate",
    "DivergenceReport": "vietquant.hft.divergence",
    "OrderIntent": "vietquant.hft.divergence",
    "RealOrder": "vietquant.hft.divergence",
    "RefFeed": "vietquant.hft.reference",
    "diverge": "vietquant.hft.divergence",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)


__all__ = [
    "CalibratedHft",
    "ConstantLatency",
    "CubicLatency",
    "Depth",
    "DivergenceReport",
    "Event",
    "FeeModel",
    "FeedLatency",
    "FrontQueue",
    "FundingPoint",
    "FundingSchedule",
    "HftAsset",
    "HftBacktest",
    "HftResult",
    "ImpactModel",
    "IntpOrderLatency",
    "L3FifoQueue",
    "LatencyModel",
    "NoPartialFill",
    "Order",
    "OrderIntent",
    "OrderType",
    "PartialFill",
    "ProbQueue",
    "QueueModel",
    "RealOrder",
    "RefFeed",
    "RiskAverseQueue",
    "State",
    "Status",
    "StrictCrossQueue",
    "TimeInForce",
    "correct_event_order",
    "depth_event",
    "diverge",
    "fee_model",
    "fee_tier",
    "trade_event",
    "validate_event_order",
    "with_feed_latency",
]
