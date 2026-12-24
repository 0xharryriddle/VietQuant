"""Regime gating for backtests: a strategy wrapper that filters or sizes by closed-bar regime.

:class:`RegimeGatedStrategy` runs an inner strategy unchanged but intercepts its *target*
orders (``order_target_percent``, ``order_target_value``, ``order_target_quantity`` and
``rebalance``).  The inner strategy's intent is remembered, and the wrapper sends the engine
``intent * scale`` where ``scale`` comes from the regime known at the close of the current
bar:

* ``mode="filter"``: scale is ``1`` in an allowed regime and ``0`` otherwise, so the book
  goes flat and new exposure is suppressed while the regime is not allowed; the inner
  intent is restored when an allowed regime returns.
* ``mode="size"``: scale is ``sizes[regime]`` (every regime must be listed).

An unknown regime (indicator warm-up) counts as not allowed / size ``0``.  Orders placed at
the close of bar ``t`` execute at ``t + 1`` (engine timing), so the regime at ``t`` never
reaches back in time.  ``shift`` (>= 1) lags the regime further.  Raw ``Context.order`` calls
carry no intent: in filter mode they pass only when allowed or when they reduce the position;
in size mode they are scaled.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Fill, TimeInForce
from vietquant.regimes.classify import REGIME_LABELS

_Intent = tuple[str, Decimal | float]


class _GatedContext(Context):
    """A :class:`Context` whose target orders are recorded as intent instead of sent."""

    __slots__ = ("_gate", "_pre")

    def __init__(self, ctx: Context, gate: RegimeGatedStrategy, pre: bool = False) -> None:
        super().__init__(ctx.ts_ns, ctx._data, ctx.instruments, ctx.portfolio, ctx._sink)
        self._owner = ctx._owner
        self._gate = gate
        self._pre = pre  # a callback that runs before ``on_bar`` (schedules, consolidators)

    def _touch(self, symbol: str) -> None:
        self._gate.touched.add(symbol)
        if self._pre:
            self._gate.pre_touched.add(symbol)

    def order(
        self,
        symbol: str,
        quantity: Decimal,
        *,
        limit: Decimal | None = None,
        tif: TimeInForce = TimeInForce.GTC,
        tag: str = "",
        **kwargs: Any,
    ) -> int:
        if kwargs.get("reduce_only"):  # protective exits are never gated
            return super().order(symbol, quantity, limit=limit, tif=tif, tag=tag, **kwargs)
        scale = self._gate.scale
        held = self._held(symbol)
        if self._gate.mode == "filter":
            reduces = held != 0 and (quantity < 0) == (held > 0)
            if scale == 0 and not reduces:
                return 0
            if scale == 0:
                quantity = max(quantity, -held) if held > 0 else min(quantity, -held)
        else:
            quantity = quantity * Decimal(str(scale))
        return super().order(symbol, quantity, limit=limit, tif=tif, tag=tag, **kwargs)

    def order_target_quantity(self, symbol: str, target: Decimal) -> int:
        self._instrument(symbol)
        self._gate.intent[symbol] = ("qty", Decimal(target))
        self._touch(symbol)
        return 0

    def order_target_value(self, symbol: str, value: Decimal) -> int:
        self._instrument(symbol)
        self._gate.intent[symbol] = ("val", Decimal(value))
        self._touch(symbol)
        return 0

    def order_target_percent(self, symbol: str, percent: float) -> int:
        self._instrument(symbol)
        if not math.isfinite(percent):
            raise ValueError("weights must be finite")
        self._gate.intent[symbol] = ("pct", float(percent))
        self._touch(symbol)
        return 0

    def rebalance(self, weights: Mapping[str, float]) -> list[int]:
        for symbol, weight in weights.items():
            self._instrument(symbol)
            if not math.isfinite(weight):
                raise ValueError("weights must be finite")
        closed = {s: ("pct", 0.0) for s in self._gate.intent}
        closed |= {p.symbol: ("pct", 0.0) for p in self.portfolio.positions}
        for symbol, intent in (closed | {s: ("pct", float(w)) for s, w in weights.items()}).items():
            self._gate.intent[symbol] = intent  # type: ignore[assignment]
            self._touch(symbol)
        return []


class RegimeGatedStrategy(Strategy):
    """Wrap ``inner`` so its exposure follows the regime known at each bar's close.

    ``regime_ts_ns`` / ``labels`` are the regime series (``classify_regimes`` output) of the
    regime symbol; the label for a bar is that of the latest regime bar at or before it.
    """

    name = "regime_gated"

    def __init__(
        self,
        inner: Strategy,
        regime_ts_ns: Sequence[int],
        labels: Sequence[str | None],
        *,
        mode: str = "filter",
        allow: Sequence[str] = (),
        sizes: Mapping[str, float] | None = None,
        shift: int = 1,
    ) -> None:
        if len(regime_ts_ns) != len(labels):
            raise ValueError("regime_ts_ns and labels must have equal length")
        if mode not in ("filter", "size"):
            raise ValueError("mode must be 'filter' or 'size'")
        if isinstance(shift, bool) or not isinstance(shift, int) or shift < 1:
            raise ValueError("shift must be an integer >= 1 (shift 0 would trade on the same bar)")
        self._allow = frozenset(allow)
        self._sizes = dict(sizes or {})
        if mode == "filter":
            unknown = sorted(self._allow - set(REGIME_LABELS))
            if not self._allow or unknown:
                raise ValueError(f"allow must be a non-empty subset of {REGIME_LABELS}")
        else:
            if set(self._sizes) != set(REGIME_LABELS):
                raise ValueError(f"sizes must give a size for each of {REGIME_LABELS}")
            if not all(
                isinstance(v, int | float) and not isinstance(v, bool) and 0 <= v <= 1
                for v in self._sizes.values()
            ):
                raise ValueError("sizes must be numbers in [0, 1]")
        super().__init__(
            inner=inner.name,
            inner_params=inner.params,
            mode=mode,
            allow=sorted(self._allow) if mode == "filter" else None,
            sizes=self._sizes if mode == "size" else None,
            shift=shift,
        )
        self.name = f"{inner.name}+regime"
        self.inner = inner
        self.mode = mode
        self._shift = shift
        self._ts = list(regime_ts_ns)
        self._labels = list(labels)
        self.scale = 0.0
        self.regime: str | None = None
        self.intent: dict[str, _Intent] = {}
        self.touched: set[str] = set()
        self.pre_touched: set[str] = set()
        self._sent: dict[str, Decimal | float] = {}
        self._last_scale: float | None = None

    def regime_at(self, ts_ns: int) -> str | None:
        """Regime label usable for orders placed at the close of the bar at ``ts_ns``."""
        i = bisect_right(self._ts, ts_ns) - (self._shift - 1) - 1
        return self._labels[i] if i >= 0 else None

    def scale_for(self, regime: str | None) -> float:
        if regime is None:
            return 0.0
        if self.mode == "filter":
            return 1.0 if regime in self._allow else 0.0
        return float(self._sizes[regime])

    def on_start(self, ctx: Context) -> None:
        self.intent.clear()
        self.touched.clear()
        self.pre_touched.clear()
        self._sent.clear()
        self._last_scale = None
        self._set_regime(ctx)
        self.inner.on_start(_GatedContext(ctx, self))
        self.touched.clear()

    def on_bar(self, ctx: Context) -> None:
        self._set_regime(ctx)
        gated = _GatedContext(ctx, self)
        self.touched.clear()
        self.touched |= self.pre_touched  # targets set by schedules / consolidators this bar
        self.pre_touched.clear()
        self.inner.on_bar(gated)
        changed = self._last_scale is None or self.scale != self._last_scale
        self._last_scale = self.scale
        for symbol in sorted(self.intent):
            if symbol in self.touched or (
                changed and self._wanted(symbol) != self._sent.get(symbol)
            ):
                self._send(ctx, symbol)

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        self._set_regime(ctx)
        self.inner.on_fill(_GatedContext(ctx, self), fill)

    def on_end(self, ctx: Context) -> None:
        self.inner.on_end(_GatedContext(ctx, self))

    def _vq_wrap_inner(self, ctx: Context) -> Context:
        self._set_regime(ctx)
        return _GatedContext(ctx, self, pre=True)

    def _set_regime(self, ctx: Context) -> None:
        self.regime = self.regime_at(ctx.ts_ns)
        self.scale = self.scale_for(self.regime)

    def _wanted(self, symbol: str) -> Decimal | float:
        kind, value = self.intent[symbol]
        if kind in ("qty", "val"):
            return value * Decimal(str(self.scale))  # type: ignore[operator]
        return value * self.scale  # type: ignore[operator]

    def _send(self, ctx: Context, symbol: str) -> None:
        kind, _ = self.intent[symbol]
        wanted = self._wanted(symbol)
        self._sent[symbol] = wanted
        if kind == "qty":
            ctx.order_target_quantity(symbol, wanted)  # type: ignore[arg-type]
        elif kind == "val":
            ctx.order_target_value(symbol, wanted)  # type: ignore[arg-type]
        else:
            ctx.order_target_percent(symbol, float(wanted))
