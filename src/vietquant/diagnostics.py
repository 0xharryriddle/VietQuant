"""Per-component timings, counters and errors, rolled up by layer (standard library only).

A component is a module name (``"vietquant.adapters.hyperliquid"``) and an operation within it
(``"decode"``, ``"submit"``).  The layer comes from :func:`vietquant.layers.layer_of`, so a
report says which layer and which component is slow or failing.  A component outside
VietQuant (a plugin, another project) is reported under the layer ``external``.

Collection is off by default and costs one attribute read per call when off.  Turn it on with
``VIETQUANT_DIAG=1`` or :func:`enable`::

    from vietquant import diagnostics as diag

    probe = diag.probe(__name__, "decode")      # create once, at import or in __init__
    with probe:                                 # times the block; an exception counts as an error
        events = decode(message)
    diag.count(__name__, "messages")            # a counter
    diag.gauge(__name__, "feed_lag_ns", lag)    # a last value, plus its min and max
    diag.observe(__name__, "queue_wait", ns)    # a duration measured elsewhere

    print(diag.report())                        # slowest components first, then a layer rollup
    diag.dump("diag.json")                      # for ``vietquant diag report diag.json``

Durations go into power-of-two nanosecond buckets, so quantiles are exact to a factor of two
(the bucket's upper edge is reported).  Everything is per process and thread-safe.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Any

__all__ = [
    "Probe",
    "count",
    "disable",
    "dump",
    "enable",
    "enabled",
    "gauge",
    "load",
    "observe",
    "probe",
    "record_error",
    "report",
    "reset",
    "snapshot",
]

SCHEMA = "vietquant.diagnostics/1"
_BUCKETS = 64
_LOCK = threading.Lock()
_ENABLED = os.environ.get("VIETQUANT_DIAG", "") not in ("", "0")
# (component, operation) -> timing record
_TIMINGS: dict[tuple[str, str], _Timing] = {}
_COUNTERS: dict[tuple[str, str], int] = {}
_GAUGES: dict[tuple[str, str], list[float]] = {}  # [last, min, max, samples]
_ERRORS: dict[tuple[str, str, str], list[Any]] = {}  # (component, op, type) -> [n, last message]


class _Timing:
    __slots__ = ("buckets", "calls", "errors", "max_ns", "total_ns")

    def __init__(self) -> None:
        self.calls = 0
        self.errors = 0
        self.total_ns = 0
        self.max_ns = 0
        self.buckets = [0] * _BUCKETS

    def add(self, ns: int) -> None:
        ns = max(ns, 0)
        self.calls += 1
        self.total_ns += ns
        if ns > self.max_ns:
            self.max_ns = ns
        self.buckets[min(ns.bit_length(), _BUCKETS - 1)] += 1

    def quantile(self, q: float) -> int:
        if not self.calls:
            return 0
        rank = q * self.calls
        seen = 0
        for index, n in enumerate(self.buckets):
            seen += n
            if seen >= rank and n:
                return min((1 << index) - 1 if index else 0, self.max_ns)
        return self.max_ns


def enabled() -> bool:
    """Whether collection is on."""
    return _ENABLED


def enable() -> None:
    """Turn collection on for this process."""
    global _ENABLED
    _ENABLED = True


def disable() -> None:
    """Turn collection off; what was collected stays until :func:`reset`."""
    global _ENABLED
    _ENABLED = False


def reset() -> None:
    """Forget everything collected."""
    with _LOCK:
        _TIMINGS.clear()
        _COUNTERS.clear()
        _GAUGES.clear()
        _ERRORS.clear()


def _timing(component: str, operation: str) -> _Timing:
    key = (component, operation)
    record = _TIMINGS.get(key)
    if record is None:
        with _LOCK:
            record = _TIMINGS.setdefault(key, _Timing())
    return record


class Probe:
    """Times a block or a call of one ``(component, operation)``; reusable and re-entrant."""

    __slots__ = ("component", "operation", "_starts")

    def __init__(self, component: str, operation: str) -> None:
        if not component or not operation:
            raise ValueError("component and operation must be nonempty")
        self.component = component
        self.operation = operation
        self._starts = threading.local()

    def __enter__(self) -> Probe:
        if _ENABLED:
            stack = getattr(self._starts, "stack", None)
            if stack is None:
                stack = self._starts.stack = []
            stack.append(time.perf_counter_ns())
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        stack = getattr(self._starts, "stack", None)
        if not stack:  # entered while collection was off
            return
        elapsed = time.perf_counter_ns() - stack.pop()
        record = _timing(self.component, self.operation)
        with _LOCK:
            record.add(elapsed)
            if kind is not None and not issubclass(kind, (GeneratorExit, KeyboardInterrupt)):
                record.errors += 1
        if kind is not None and value is not None:
            record_error(self.component, self.operation, value)

    def observe(self, ns: int) -> None:
        """Record a duration measured by the caller."""
        if _ENABLED:
            record = _timing(self.component, self.operation)
            with _LOCK:
                record.add(int(ns))


def probe(component: str, operation: str) -> Probe:
    """A :class:`Probe` for ``component`` (a module name) and ``operation``."""
    return Probe(component, operation)


def observe(component: str, operation: str, ns: int) -> None:
    """Record one duration in nanoseconds."""
    if _ENABLED:
        record = _timing(component, operation)
        with _LOCK:
            record.add(int(ns))


def count(component: str, metric: str, n: int = 1) -> None:
    """Add ``n`` to a counter (messages, reconnects, gaps, rejected orders...)."""
    if _ENABLED:
        key = (component, metric)
        with _LOCK:
            _COUNTERS[key] = _COUNTERS.get(key, 0) + n


def gauge(component: str, metric: str, value: float) -> None:
    """Set a gauge (feed lag, queue depth, open orders); min and max are kept too."""
    if _ENABLED:
        key = (component, metric)
        v = float(value)
        with _LOCK:
            g = _GAUGES.get(key)
            if g is None:
                _GAUGES[key] = [v, v, v, 1.0]
            else:
                g[0] = v
                g[1] = min(g[1], v)
                g[2] = max(g[2], v)
                g[3] += 1


def record_error(component: str, operation: str, error: BaseException | str) -> None:
    """Count an error that was handled (a dropped message, a refused order)."""
    if not _ENABLED:
        return
    kind = type(error).__name__ if isinstance(error, BaseException) else "error"
    message = str(error)[:300]
    key = (component, operation, kind)
    with _LOCK:
        entry = _ERRORS.setdefault(key, [0, ""])
        entry[0] += 1
        entry[1] = message


def _layer(component: str) -> str:
    from vietquant import layers

    try:
        return layers.layer_of(component).id
    except (layers.LayerError, ValueError):
        return "external"


def snapshot() -> dict[str, Any]:
    """Everything collected so far as plain data (the format of :func:`dump`)."""
    with _LOCK:
        timings = [
            {
                "component": c,
                "operation": o,
                "layer": _layer(c),
                "calls": t.calls,
                "errors": t.errors,
                "total_ns": t.total_ns,
                "mean_ns": t.total_ns // t.calls if t.calls else 0,
                "p50_ns": t.quantile(0.5),
                "p99_ns": t.quantile(0.99),
                "max_ns": t.max_ns,
            }
            for (c, o), t in _TIMINGS.items()
        ]
        counters = [
            {"component": c, "metric": m, "layer": _layer(c), "value": v}
            for (c, m), v in _COUNTERS.items()
        ]
        gauges = [
            {
                "component": c,
                "metric": m,
                "layer": _layer(c),
                "last": g[0],
                "min": g[1],
                "max": g[2],
                "samples": int(g[3]),
            }
            for (c, m), g in _GAUGES.items()
        ]
        errors = [
            {
                "component": c,
                "operation": o,
                "layer": _layer(c),
                "type": k,
                "count": e[0],
                "last": e[1],
            }
            for (c, o, k), e in _ERRORS.items()
        ]
    timings.sort(key=lambda r: -r["total_ns"])
    errors.sort(key=lambda r: -r["count"])
    return {
        "schema": SCHEMA,
        "pid": os.getpid(),
        "timings": timings,
        "counters": sorted(counters, key=lambda r: (r["component"], r["metric"])),
        "gauges": sorted(gauges, key=lambda r: (r["component"], r["metric"])),
        "errors": errors,
    }


def dump(path: str | Path, data: Mapping[str, Any] | None = None) -> Path:
    """Write :func:`snapshot` (or ``data``) as JSON."""
    out = Path(path)
    out.write_text(json.dumps(data or snapshot(), indent=2, sort_keys=True) + "\n", "utf-8")
    return out


def load(path: str | Path) -> dict[str, Any]:
    """Read a file written by :func:`dump`."""
    data = json.loads(Path(path).read_text("utf-8"))
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} document")
    return data


def _ns(value: float) -> str:
    if value >= 1e9:
        return f"{value / 1e9:.2f} s"
    if value >= 1e6:
        return f"{value / 1e6:.2f} ms"
    if value >= 1e3:
        return f"{value / 1e3:.1f} us"
    return f"{value:.0f} ns"


def _table(header: Iterable[str], rows: list[list[str]]) -> list[str]:
    head = list(header)
    widths = [
        max(len(h), *(len(r[i]) for r in rows)) if rows else len(h) for i, h in enumerate(head)
    ]
    line = "  ".join(h.ljust(w) for h, w in zip(head, widths, strict=True))
    return [line, *("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)) for r in rows)]


def report(data: Mapping[str, Any] | None = None, *, top: int = 20) -> str:
    """A text report: a rollup per layer, the ``top`` components by total time, errors,
    counters and gauges."""
    data = data or snapshot()
    timings = list(data.get("timings", []))
    lines: list[str] = []
    per_layer: dict[str, list[int]] = {}
    for r in timings:
        agg = per_layer.setdefault(r["layer"], [0, 0, 0])
        agg[0] += r["calls"]
        agg[1] += r["errors"]
        agg[2] += r["total_ns"]
    for e in data.get("errors", []):
        per_layer.setdefault(e["layer"], [0, 0, 0])
    total = sum(a[2] for a in per_layer.values()) or 1
    lines.append("layers (by total time)")
    lines += _table(
        ("layer", "calls", "errors", "time", "share"),
        [
            [layer, str(a[0]), str(a[1]), _ns(a[2]), f"{100 * a[2] / total:.1f}%"]
            for layer, a in sorted(per_layer.items(), key=lambda kv: -kv[1][2])
        ],
    )
    lines += ["", f"components (top {top} by total time)"]
    lines += _table(
        (
            "layer",
            "component",
            "operation",
            "calls",
            "errors",
            "total",
            "mean",
            "p50<=",
            "p99<=",
            "max",
        ),
        [
            [
                r["layer"],
                r["component"],
                r["operation"],
                str(r["calls"]),
                str(r["errors"]),
                _ns(r["total_ns"]),
                _ns(r["mean_ns"]),
                _ns(r["p50_ns"]),
                _ns(r["p99_ns"]),
                _ns(r["max_ns"]),
            ]
            for r in timings[:top]
        ],
    )
    if data.get("errors"):
        lines += ["", "errors"]
        lines += _table(
            ("layer", "component", "operation", "type", "count", "last message"),
            [
                [
                    e["layer"],
                    e["component"],
                    e["operation"],
                    e["type"],
                    str(e["count"]),
                    e["last"][:80],
                ]
                for e in data["errors"]
            ],
        )
    if data.get("counters"):
        lines += ["", "counters"]
        lines += _table(
            ("layer", "component", "metric", "value"),
            [[c["layer"], c["component"], c["metric"], str(c["value"])] for c in data["counters"]],
        )
    if data.get("gauges"):
        lines += ["", "gauges"]
        lines += _table(
            ("layer", "component", "metric", "last", "min", "max", "samples"),
            [
                [
                    g["layer"],
                    g["component"],
                    g["metric"],
                    f"{g['last']:g}",
                    f"{g['min']:g}",
                    f"{g['max']:g}",
                    str(g["samples"]),
                ]
                for g in data["gauges"]
            ],
        )
    return "\n".join(lines) + "\n"
