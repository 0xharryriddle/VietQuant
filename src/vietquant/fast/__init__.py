"""Vectorised research engine (numpy, ``[fast]`` extra).

``backtest`` runs target weights with the event engine's timing; ``from_signals`` and
``from_orders`` run entry/exit signals and orders (long/short, stops, cash flows, tradability
masks) and return trade records; ``sweep`` evaluates whole parameter grids in one batch;
``indicator`` lifts a function to parameter grids; ``signals`` holds the built-in strategies as
weight matrices.  Names resolve lazily, so ``import vietquant.fast`` itself needs no numpy;
using any of them without it raises an error naming the extra.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "Panel": "panel",
    "as_panel": "panel",
    "FastResult": "engine",
    "backtest": "engine",
    "SweepResult": "grid",
    "sweep": "grid",
    "expand_grid": "grid",
    "SIGNALS": "signals",
    "signal": "signals",
    "sma_crossover": "signals",
    "xs_momentum": "signals",
    "zscore_reversion": "signals",
    "inverse_volatility": "signals",
    "StopSpec": "stops",
    "from_signals": "portfolio",
    "from_orders": "portfolio",
    "PortfolioResult": "portfolio",
    "TradeRecords": "portfolio",
    "limit_lock_mask": "portfolio",
    "indicator": "factory",
    "Indicator": "factory",
    "IndicatorFactory": "factory",
    "IndicatorResult": "factory",
    "INDICATORS": "factory",
    "crossed_above": "factory",
    "crossed_below": "factory",
}
_SUBMODULES = frozenset({"engine", "panel", "signals", "grid", "stops", "portfolio", "factory"})

__all__ = sorted(_EXPORTS)  # noqa: PLE0605 - a sorted list of str


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        value = getattr(importlib.import_module(f"vietquant.fast.{_EXPORTS[name]}"), name)
    elif name in _SUBMODULES:
        value = importlib.import_module(f"vietquant.fast.{name}")
    else:
        raise AttributeError(f"module 'vietquant.fast' has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS, *_SUBMODULES})
