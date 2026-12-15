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

Probes nest, also across components: a probe that runs inside another one reports its time as
part of the outer one's ``total`` but not of its ``self`` time, so the per-layer rollup (which
adds ``self``) counts every nanosecond once.  Durations go into power-of-two nanosecond
buckets, so quantiles are exact to a factor of two (the bucket's upper edge is reported).
Everything is per process and thread-safe; switch collection on or off between blocks, not
inside one.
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
    "compare",
    "compare_report",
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
    "select",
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
    __slots__ = ("buckets", "calls", "errors", "max_ns", "self_ns", "total_ns")

    def __init__(self) -> None:
        self.calls = 0
        self.errors = 0
        self.total_ns = 0
        self.self_ns = 0
        self.max_ns = 0
        self.buckets = [0] * _BUCKETS

    def add(self, ns: int, own: int | None = None) -> None:
        ns = max(ns, 0)
        self.calls += 1
        self.total_ns += ns
        self.self_ns += ns if own is None else max(own, 0)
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
    """Turn collection on for this process.  Switch between blocks, not inside one: a block
    entered while collection was off is not timed."""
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


_now = time.perf_counter_ns  # the time source of every probe; tests replace it with a fake clock
_LOCAL = threading.local()  # per thread: the stack of open probe blocks [probe, start, children]


class Probe:
    """Times a block or a call of one ``(component, operation)``; reusable and re-entrant."""

    __slots__ = ("component", "operation", "_armed")

    def __init__(self, component: str, operation: str) -> None:
        if not component or not operation:
            raise ValueError("component and operation must be nonempty")
        self.component = component
        self.operation = operation
        self._armed = False  # set once a block was entered while collection was on

    def __enter__(self) -> Probe:
        if _ENABLED:
            self._armed = True
            stack = getattr(_LOCAL, "stack", None)
            if stack is None:
                stack = _LOCAL.stack = []
            stack.append([self, _now(), 0])
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if not self._armed:  # collection was never on for this probe: the cheap path
            return
        stack = getattr(_LOCAL, "stack", None)
        if not stack or stack[-1][0] is not self:  # entered while collection was off
            return
        _, start, children = stack.pop()
        elapsed = _now() - start
        if stack:
            stack[-1][2] += elapsed
        failed = kind is not None and not (
            issubclass(kind, (GeneratorExit, KeyboardInterrupt))
            or kind.__name__ == "CancelledError"
        )
        record = _timing(self.component, self.operation)
        with _LOCK:
            record.add(elapsed, elapsed - children)
            if failed:
                record.errors += 1
        if failed and value is not None:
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
    """The layer id of a VietQuant module name, ``external`` for anything else (a plugin,
    another project, or a copy of this module extracted without :mod:`vietquant.layers`)."""
    if component != "vietquant" and not component.startswith("vietquant."):
        return "external"
    try:
        from vietquant import layers

        return layers.layer_of(component).id
    except (ImportError, ValueError):  # LayerError is a ValueError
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
                "self_ns": t.self_ns,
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
        agg[2] += r.get("self_ns", r["total_ns"])
    for e in data.get("errors", []):
        per_layer.setdefault(e["layer"], [0, 0, 0])
    total = sum(a[2] for a in per_layer.values()) or 1
    lines.append("layers (by own time: a probe inside another one is not counted twice)")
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
            "self",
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
                _ns(r.get("self_ns", r["total_ns"])),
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


def select(
    data: Mapping[str, Any] | None = None, *, layer: str | None = None, top: int | None = None
) -> dict[str, Any]:
    """A copy of ``data`` (default: :func:`snapshot`) restricted to one ``layer`` and to the
    ``top`` timings by total time.  Errors, counters and gauges keep every row of the layer."""
    data = snapshot() if data is None else data
    out: dict[str, Any] = {k: v for k, v in data.items() if k not in _SECTIONS}
    for section in _SECTIONS:
        rows = [r for r in data.get(section, []) if layer in (None, r["layer"])]
        out[section] = rows[:top] if section == "timings" and top is not None else rows
    return out


_SECTIONS = ("timings", "counters", "gauges", "errors")


def _ratio(new: float, old: float) -> float | None:
    return new / old if old else None


def compare(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Change from run ``a`` to run ``b``, per ``(component, operation)`` and per counter.

    ``components`` rows carry ``total``, ``mean`` and ``p99`` of both runs, the change in total
    time, error counts and ``status`` (``both``, ``new`` or ``gone``), slowest change first.
    Quantiles are bucket edges, so ``p99`` moves in factors of two; ``mean`` and ``total`` show
    smaller changes.  A ratio is ``None`` where run ``a`` has nothing to divide by.
    """

    def index(data: Mapping[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
        rows: dict[tuple[str, str], dict[str, Any]] = {}
        for r in data.get("timings", []):
            rows[r["component"], r["operation"]] = {**r, "failed": 0}
        for e in data.get("errors", []):
            row = rows.setdefault(
                (e["component"], e["operation"]),
                {"layer": e["layer"], "calls": 0, "total_ns": 0, "mean_ns": 0, "p99_ns": 0}
                | {"failed": 0},
            )
            row["failed"] += e["count"]
        return rows

    old, new = index(a), index(b)
    components = []
    for key in sorted(old.keys() | new.keys()):
        x, y = old.get(key), new.get(key)
        layer = (x or y or {})["layer"]
        zero = {"calls": 0, "total_ns": 0, "mean_ns": 0, "p99_ns": 0, "failed": 0}
        x, y = x or zero, y or zero
        components.append(
            {
                "layer": layer,
                "component": key[0],
                "operation": key[1],
                "status": "both" if key in old and key in new else "new" if key in new else "gone",
                "calls_a": x["calls"],
                "calls_b": y["calls"],
                "total_a": x["total_ns"],
                "total_b": y["total_ns"],
                "total_delta": y["total_ns"] - x["total_ns"],
                "mean_a": x["mean_ns"],
                "mean_b": y["mean_ns"],
                "mean_ratio": _ratio(y["mean_ns"], x["mean_ns"]),
                "p99_a": x["p99_ns"],
                "p99_b": y["p99_ns"],
                "p99_ratio": _ratio(y["p99_ns"], x["p99_ns"]),
                "errors_a": x["failed"],
                "errors_b": y["failed"],
                "errors_delta": y["failed"] - x["failed"],
            }
        )
    components.sort(key=lambda r: (-r["total_delta"], r["component"], r["operation"]))
    counts_a = {(c["component"], c["metric"]): c for c in a.get("counters", [])}
    counts_b = {(c["component"], c["metric"]): c for c in b.get("counters", [])}
    counters = []
    for key in sorted(counts_a.keys() | counts_b.keys()):
        base = counts_b.get(key) or counts_a[key]
        before = counts_a[key]["value"] if key in counts_a else 0
        after = counts_b[key]["value"] if key in counts_b else 0
        counters.append(
            {
                "layer": base["layer"],
                "component": key[0],
                "metric": key[1],
                "a": before,
                "b": after,
                "delta": after - before,
            }
        )
    counters.sort(key=lambda r: (-abs(r["delta"]), r["component"], r["metric"]))
    return {"components": components, "counters": counters}


def _signed_ns(value: float) -> str:
    return ("+" if value > 0 else "-" if value < 0 else "") + _ns(abs(value))


def _times(value: float | None) -> str:
    return "-" if value is None else f"x{value:.2f}"


def compare_report(changes: Mapping[str, list[dict[str, Any]]], *, top: int = 20) -> str:
    """A text table of :func:`compare`: the ``top`` components by growth in total time (what
    got slower first), then the counters that changed."""
    lines = [f"components (top {top} by change in total time, run A -> run B)"]
    lines += _table(
        (
            "layer",
            "component",
            "operation",
            "state",
            "total A",
            "total B",
            "change",
            "mean",
            "p99<= A",
            "p99<= B",
            "errors A->B",
        ),
        [
            [
                r["layer"],
                r["component"],
                r["operation"],
                r["status"],
                _ns(r["total_a"]),
                _ns(r["total_b"]),
                _signed_ns(r["total_delta"]),
                _times(r["mean_ratio"]),
                _ns(r["p99_a"]),
                _ns(r["p99_b"]),
                f"{r['errors_a']}->{r['errors_b']}",
            ]
            for r in changes["components"][:top]
        ],
    )
    moved = [c for c in changes["counters"] if c["delta"]]
    if moved:
        lines += ["", "counters that changed"]
        lines += _table(
            ("layer", "component", "metric", "A", "B", "change"),
            [
                [
                    c["layer"],
                    c["component"],
                    c["metric"],
                    str(c["a"]),
                    str(c["b"]),
                    f"{c['delta']:+d}",
                ]
                for c in moved[:top]
            ],
        )
    return "\n".join(lines) + "\n"
