"""Pieces every dashboard payload shares: the simulation warning and the metric tile."""

from __future__ import annotations

import math
from typing import Any

__all__ = ["SIMULATION_WARNING", "metric"]

SIMULATION_WARNING = (
    "Simulated results on caller-supplied or synthetic data; not evidence of tradable "
    "performance, venue rules or execution quality."
)


def metric(key: str, label: str, value: Any, fmt: str) -> dict[str, Any]:
    """One headline tile of a dashboard payload; a non-finite float becomes ``None``."""
    if isinstance(value, float) and not math.isfinite(value):
        value = None
    return {"key": key, "label": label, "value": value, "format": fmt}
