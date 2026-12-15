"""Shared records and helpers of the regime study: result type, return streams, JSON-safe copies."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from vietquant.core.domain import to_ms, to_ns
from vietquant.core.spec import (
    LabConfigError,
)
from vietquant.data.bars import MarketData
from vietquant.regimes.classify import (
    RegimeResult,
    RegimeSpec,
    classify_regimes,
)
from vietquant.tables import Table

LOOK_AHEAD_NOTE = "Look-ahead, for teaching only: these variants use information from the future."


@dataclass(frozen=True, slots=True)
class RegimeStudy:
    """``summary`` (JSON-safe), ``tables`` by name, and the ``kind = "regime"`` ``payload``."""

    summary: dict[str, Any]
    tables: dict[str, Table]
    payload: dict[str, Any]

    def _repr_html_(self) -> str:
        from vietquant.viz.notebook import show

        return show(self.payload)._repr_html_()


@dataclass
class _Subject:
    """A return stream under study: the market or one strategy."""

    key: str
    returns: list[float | None]
    exposure: list[float]
    allow: list[str]
    sizes: dict[str, float]
    result: Any = None
    cfg: Mapping[str, Any] | None = None


def _fin(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) else None


def _fins(values: Sequence[object]) -> list[float | None]:
    return [_fin(v) for v in values]


def _safe(value: Any) -> Any:
    """JSON-safe copy: tuples become lists, datetimes ISO strings, non-finite floats ``None``."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_safe(v) for v in value]
    if isinstance(value, datetime):
        return _iso(value)
    return value


def _ms(moment: datetime) -> int:
    return to_ms(to_ns(moment))


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


def _lagged(labels: Sequence[str | None], shift: int) -> list[str | None]:
    return [None] * shift + list(labels[: len(labels) - shift]) if shift else list(labels)


def _perf(returns: Sequence[float | None], exposure: Sequence[float] | None, ppy: int) -> dict:
    r = [0.0 if x is None else float(x) for x in returns[1:]]
    n = len(r)
    mean = math.fsum(r) / n if n else 0.0
    sd = math.sqrt(math.fsum((x - mean) ** 2 for x in r) / (n - 1)) if n > 1 else 0.0
    equity = peak = 1.0
    worst = 0.0
    for x in r:
        equity *= 1.0 + x
        peak = max(peak, equity)
        worst = min(worst, equity / peak - 1.0)
    return {
        "sharpe": mean / sd * math.sqrt(ppy) if sd > 1e-15 else None,
        "ann_return": mean * ppy,
        "ann_vol": sd * math.sqrt(ppy) if n > 1 else None,
        "max_drawdown": worst,
        "exposure": None if exposure is None else math.fsum(exposure[1:]) / max(1, n),
    }


def _equity(returns: Sequence[float | None]) -> list[float]:
    out, level = [], 1.0
    for x in returns:
        level *= 1.0 + (0.0 if x is None else x)
        out.append(level)
    return out


def _single(data: MarketData, symbol: str) -> MarketData:
    stamps, _ = data.series(symbol, "close")
    return MarketData.from_bars(data.bar(symbol, t) for t in stamps)


def _classified(data: MarketData, symbol: str, spec: RegimeSpec) -> RegimeResult:
    try:
        return classify_regimes(data, symbol, spec)
    except ValueError as exc:
        raise LabConfigError(f"regime classification: {exc}") from None
