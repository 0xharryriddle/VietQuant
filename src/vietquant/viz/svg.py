"""Static SVG charts and a printable tearsheet, standard library only (no JavaScript).

The charts suit notebooks (``_repr_svg_``), reports and R (``reticulate``): every function returns
an :class:`SvgChart` whose ``.svg`` is a complete, well-formed XML document.  Output is a pure
function of the arguments, so equal inputs give byte-identical files.  All caller-supplied text
(titles, labels, categories, series names) is XML-escaped.
"""

from __future__ import annotations

import math
import re
import zlib
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any, TypeGuard

from vietquant.viz.dashboard import validate_payload
from vietquant.viz.provenance import data_label, legacy_label

__all__ = [
    "SvgChart",
    "area_chart",
    "bar_chart",
    "decimate",
    "heatmap",
    "histogram",
    "line_chart",
    "scatter",
    "tearsheet",
]

_NS = "http://www.w3.org/2000/svg"
_FONT = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
_THEMES = {
    "light": {
        "bg": "#ffffff",
        "text": "#1f2933",
        "axis": "#6b7785",
        "grid": "#e4e8ec",
        "frame": "#b8c0c9",
        "up": "#1a9e5c",
        "down": "#d6384a",
        "cell": "#f3f5f7",
    },
    "dark": {
        "bg": "#0d1117",
        "text": "#cfd8e3",
        "axis": "#7d8b9b",
        "grid": "#19212b",
        "frame": "#243040",
        "up": "#26d07c",
        "down": "#ff4d5e",
        "cell": "#141a22",
    },
}
_PALETTE = ("#e08a00", "#1f8fc7", "#7c5cd6", "#2f9e6b", "#d6538a", "#4a6fe0", "#a88a1c", "#6b7785")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


class SvgChart:
    """A finished chart: ``.svg`` text, notebook display and ``save``."""

    __slots__ = ("height", "svg", "width")

    def __init__(self, svg: str, width: int, height: int) -> None:
        self.svg = svg
        self.width = width
        self.height = height

    def _repr_svg_(self) -> str:
        return self.svg

    def __str__(self) -> str:
        return self.svg

    def __repr__(self) -> str:
        return f"SvgChart({self.width}x{self.height})"

    def png(self, scale: float = 2.0) -> bytes:
        """Rasterize to PNG bytes (stdlib-only; see :func:`vietquant.viz.raster.svg_to_png`)."""
        from vietquant.viz.raster import svg_to_png

        return svg_to_png(self.svg, scale=scale)

    def save(self, path: str | Path) -> Path:
        """Write the chart to ``path``: a PNG (2x) for a ``.png`` suffix, else UTF-8 SVG.

        Parent directories are created.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".png":
            target.write_bytes(self.png())
        else:
            target.write_text(self.svg, encoding="utf-8")
        return target


# --------------------------------------------------------------------------- primitives


def _esc(value: object) -> str:
    return escape(_CONTROL.sub("", str(value)), quote=True)


def _n(value: float) -> str:
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _finite(value: object) -> TypeGuard[float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _theme(name: str) -> dict[str, str]:
    if name not in _THEMES:
        raise ValueError("theme must be 'light' or 'dark'")
    return _THEMES[name]


def _size(width: int, height: int) -> None:
    for name, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int) or not 120 <= value <= 4000:
            raise ValueError(f"{name} must be an integer in [120, 4000]")


def _nice_ticks(lo: float, hi: float, count: int = 5) -> tuple[list[float], float]:
    """Tick values on a 1-2-2.5-5 step between ``lo`` and ``hi``, and the step."""
    if not hi > lo:
        return [lo], 1.0
    raw = (hi - lo) / max(1, count)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / step - 1e-9)
    last = math.floor(hi / step + 1e-9)
    return [round(k * step, 12) for k in range(first, last + 1)], step


def _step_decimals(step: float) -> int:
    """Decimals that print every multiple of ``step`` exactly (at most 8)."""
    for decimals in range(9):
        scaled = step * 10**decimals
        if abs(scaled - round(scaled)) < 1e-9 * max(1.0, scaled):
            return decimals
    return 8


_PRECISION = re.compile(r"\{:([^{}]*)\.(\d+)([f%])\}")


def _tick_text(pattern: str | None, value: float, step: float) -> str:
    """An axis label with at least the decimals the tick step needs, so neighbouring ticks
    never share a label: ``pattern``'s precision is raised when it is too low, and without a
    pattern a large value keeps its K/M/B suffix with enough decimals."""
    if pattern is None:
        for limit, scale, suffix in ((1e9, 1e9, "B"), (1e6, 1e6, "M"), (1e4, 1e3, "K")):
            if abs(value) >= limit:
                return f"{value / scale:.{_step_decimals(step / scale)}f}{suffix}"
        return f"{value:,.{_step_decimals(step)}f}"
    found = _PRECISION.search(pattern)
    if found is not None:
        flags, decimals, kind = found.groups()
        need = _step_decimals(step * 100 if kind == "%" else step)
        if need > int(decimals):
            spec = "{:" + f"{flags}.{need}{kind}" + "}"
            pattern = pattern[: found.start()] + spec + pattern[found.end() :]
    return pattern.format(value)


def decimate(
    columns: Sequence[Sequence[float | None]], limit: int, keep: Iterable[int] = ()
) -> list[int]:
    """Indices of the points to draw for parallel ``columns``: all of them when there are at most
    ``limit``, else the first, the last, ``keep`` and, in equal buckets, the minimum and maximum
    of every column, so a spike or the deepest drawdown is always drawn.

    Returns at most ``limit + len(keep)`` sorted indices; ``None`` values are skipped.
    """
    n = len(columns[0]) if columns else 0
    if n <= limit:
        return list(range(n))
    buckets = max(1, (limit - 2) // (2 * len(columns)))
    size = math.ceil(n / buckets)
    chosen = {0, n - 1} | {i for i in keep if 0 <= i < n}
    for start in range(0, n, size):
        for column in columns:
            window = [(column[i], i) for i in range(start, min(n, start + size))]
            present = [(v, i) for v, i in window if v is not None]
            if present:
                chosen.add(min(present)[1])
                chosen.add(max(present)[1])
    return sorted(chosen)


def _num(value: float) -> str:
    a = abs(value)
    if a >= 1e9:
        return f"{value / 1e9:.2f}B"
    if a >= 1e6:
        return f"{value / 1e6:.2f}M"
    if a >= 1e4:
        return f"{value / 1e3:.1f}K"
    if a >= 100 or a == 0:
        return f"{value:,.0f}" if a >= 1000 or a == 0 else f"{value:.0f}"
    if a >= 1:
        return f"{value:.2f}"
    return f"{value:.3g}"


def _fmt(pattern: str | None, value: float) -> str:
    if pattern is None:
        return _num(value)
    return pattern.format(value)


def _xs(x: Sequence[Any] | None, n: int) -> tuple[list[float], bool]:
    """Numeric x positions and whether they are timestamps (datetimes become epoch seconds)."""
    if x is None:
        return [float(i) for i in range(n)], False
    if len(x) != n:
        raise ValueError("x and the series must have equal length")
    if x and all(isinstance(v, datetime) for v in x):
        return [(v if v.tzinfo else v.replace(tzinfo=UTC)).timestamp() for v in x], True
    if not all(_finite(v) for v in x):
        raise ValueError("x must be finite numbers or datetimes")
    return [float(v) for v in x], False


def _time_ticks(lo: float, hi: float, count: int) -> list[tuple[float, str]]:
    """Calendar-aligned ticks (year, month or day starts) with their labels."""
    first = datetime.fromtimestamp(lo, UTC)
    span = hi - lo
    want = max(1, count)
    out: list[tuple[float, str]] = []
    if span > 2 * 365 * 86400:
        step = max(1, math.ceil(span / 365.25 / 86400 / want))
        year = first.year + (0 if (first.month, first.day) == (1, 1) else 1)
        year += (-year) % step
        while (stamp := datetime(year, 1, 1, tzinfo=UTC).timestamp()) <= hi:
            out.append((stamp, str(year)))
            year += step
    elif span > 50 * 86400:
        step = next(m for m in (1, 2, 3, 6, 12) if span / 30.4 / 86400 / m <= want or m == 12)
        year, month = first.year, first.month + (0 if first.day == 1 else 1)
        month += (-(month - 1)) % step
        while True:
            year, month = year + (month - 1) // 12, (month - 1) % 12 + 1
            stamp = datetime(year, month, 1, tzinfo=UTC).timestamp()
            if stamp > hi:
                break
            out.append((stamp, f"{year}-{month:02d}"))
            month += step
    else:
        step = max(1, math.ceil(span / 86400 / want))
        stamp = math.ceil(lo / 86400) * 86400.0
        while stamp <= hi:
            out.append((stamp, datetime.fromtimestamp(stamp, UTC).strftime("%Y-%m-%d")))
            stamp += step * 86400
    return out


def _series(
    series: Mapping[str, Sequence[float | None]] | Sequence[float | None],
) -> dict[str, list]:
    named = dict(series) if isinstance(series, Mapping) else {"series": list(series)}
    if not named:
        raise ValueError("at least one series is required")
    lengths = {len(v) for v in named.values()}
    if len(lengths) != 1:
        raise ValueError("series must have equal length")
    return {str(k): [v if _finite(v) else None for v in values] for k, values in named.items()}


def _listed(names: Sequence[str], most: int = 6) -> str:
    shown = ", ".join(names[:most])
    return f"{shown} and {len(names) - most} more" if len(names) > most else shown


def _shown(named: Mapping[str, object], series: object, y_label: str) -> str:
    """What a chart's series are called in its accessible name (a bare list has no name)."""
    return _listed(list(named)) if isinstance(series, Mapping) else (y_label or "values")


class _Plot:
    """Frame, axes and legend; the caller draws data between ``open`` and ``close``."""

    def __init__(
        self,
        width: int,
        height: int,
        title: str,
        theme: str,
        *,
        left: int = 64,
        bottom: int = 34,
        legend: bool = False,
        name: str = "",
        decorative: bool = False,
    ) -> None:
        _size(width, height)
        self.t = _theme(theme)
        self.w, self.h = width, height
        self.left, self.right = left, 16
        self.top = 30 if title or legend else 12
        self.bottom = bottom
        self.title = title
        self.name = name
        self.decorative = decorative
        self.pw = width - self.left - self.right
        self.ph = height - self.top - self.bottom
        if self.pw < 40 or self.ph < 40:
            raise ValueError("chart is too small for its margins")
        self.parts: list[str] = []
        self.x0 = self.x1 = self.y0 = self.y1 = 0.0

    def domain(self, x0: float, x1: float, y0: float, y1: float) -> None:
        if x1 <= x0:
            x0, x1 = x0 - 0.5, x1 + 0.5
        if y1 <= y0:
            y0, y1 = y0 - 0.5, y1 + 0.5
        self.x0, self.x1, self.y0, self.y1 = x0, x1, y0, y1

    def px(self, x: float) -> float:
        return self.left + (x - self.x0) / (self.x1 - self.x0) * self.pw

    def py(self, y: float) -> float:
        return self.top + self.ph - (y - self.y0) / (self.y1 - self.y0) * self.ph

    def text(
        self,
        x: float,
        y: float,
        content: str,
        *,
        anchor: str = "start",
        size: int = 10,
        fill: str | None = None,
        weight: str | None = None,
    ) -> str:
        extra = f' font-weight="{weight}"' if weight else ""
        return (
            f'<text x="{_n(x)}" y="{_n(y)}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{fill or self.t["axis"]}"{extra}>{_esc(content)}</text>'
        )

    def y_axis(self, fmt: str | None, label: str) -> None:
        ticks, step = _nice_ticks(self.y0, self.y1, max(2, self.ph // 40))
        for tick in ticks:
            y = self.py(tick)
            self.parts.append(
                f'<line x1="{_n(self.left)}" x2="{_n(self.left + self.pw)}" y1="{_n(y)}" '
                f'y2="{_n(y)}" stroke="{self.t["grid"]}"/>'
            )
            label_text = _tick_text(fmt, tick, step)
            self.parts.append(self.text(self.left - 6, y + 3, label_text, anchor="end"))
        if label:
            cy = self.top + self.ph / 2
            self.parts.append(
                f'<text transform="translate(12 {_n(cy)}) rotate(-90)" text-anchor="middle" '
                f'font-size="10" fill="{self.t["axis"]}">{_esc(label)}</text>'
            )

    def x_axis(
        self,
        label: str,
        *,
        is_time: bool = False,
        labels: Sequence[str] | None = None,
        fmt: str | None = None,
    ) -> None:
        base = self.top + self.ph
        if labels is not None:
            n = len(labels)
            widest = max((len(s) for s in labels), default=1) * 6 + 8
            stride = max(1, math.ceil(widest / max(1.0, self.pw / max(1, n))))
            for i, name in enumerate(labels):
                if i % stride == 0:
                    self.parts.append(self.text(self.px(i + 0.5), base + 14, name, anchor="middle"))
        else:
            count = max(2, self.pw // 90)
            if is_time:
                ticks = _time_ticks(self.x0, self.x1, count)
            else:
                values, step = _nice_ticks(self.x0, self.x1, count)
                ticks = [(t, _tick_text(fmt, t, step)) for t in values]
            for tick, name in ticks:
                x = self.px(tick)
                self.parts.append(
                    f'<line x1="{_n(x)}" x2="{_n(x)}" y1="{_n(self.top)}" y2="{_n(base)}" '
                    f'stroke="{self.t["grid"]}"/>'
                )
                self.parts.append(self.text(x, base + 14, name, anchor="middle"))
        if label:
            self.parts.append(
                self.text(self.left + self.pw / 2, self.h - 4, label, anchor="middle")
            )

    def legend(self, entries: Sequence[tuple[str, str]]) -> None:
        total = sum(len(name) * 6 + 30 for _, name in entries) - 18
        x = max(self.left, self.w - self.right - total)
        for color, name in entries:
            self.parts.append(f'<rect x="{_n(x)}" y="6" width="8" height="8" fill="{color}"/>')
            self.parts.append(self.text(x + 12, 14, name, fill=self.t["text"]))
            x += len(name) * 6 + 30

    def finish(self) -> SvgChart:
        t = self.t
        # an image named for screen readers, or hidden from them when the caller says decorative
        role = 'aria-hidden="true"' if self.decorative else 'role="img"'
        head = (
            f'<svg xmlns="{_NS}" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" font-family="{_FONT}" {role}>'
        )
        label = "" if self.decorative else f"<title>{_esc(self.name or self.title)}</title>"
        body = [
            head,
            label,
            f'<rect width="{self.w}" height="{self.h}" fill="{t["bg"]}"/>',
        ]
        if self.title:
            body.append(self.text(self.left, 18, self.title, size=13, fill=t["text"], weight="600"))
        body.extend(self.parts)
        body.append(
            f'<rect x="{_n(self.left)}" y="{_n(self.top)}" width="{_n(self.pw)}" '
            f'height="{_n(self.ph)}" fill="none" stroke="{t["frame"]}"/>'
        )
        body.append("</svg>")
        return SvgChart("\n".join(p for p in body if p) + "\n", self.w, self.h)


def _colors(names: Sequence[str], colors: Sequence[str] | None) -> list[str]:
    if colors is not None:
        if len(colors) < len(names):
            raise ValueError("colors needs one entry per series")
        for color in colors:
            if not re.fullmatch(r"#[0-9a-fA-F]{3,8}", color):
                raise ValueError("colors must be hex strings such as '#1f8fc7'")
        return list(colors)
    return [_PALETTE[i % len(_PALETTE)] for i in range(len(names))]


def _span(values: Sequence[float | None], *, include_zero: bool = False) -> tuple[float, float]:
    finite = [v for v in values if v is not None]
    if not finite:
        return 0.0, 1.0
    lo, hi = min(finite), max(finite)
    if include_zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    pad = (hi - lo) * 0.06 or abs(hi) * 0.05 or 1.0
    return (lo if include_zero and lo == 0.0 else lo - pad), (
        hi if include_zero and hi == 0.0 else hi + pad
    )


# --------------------------------------------------------------------------- charts


def _time_chart(
    series: Mapping[str, Sequence[float | None]] | Sequence[float | None],
    x: Sequence[Any] | None,
    *,
    fill: bool,
    title: str,
    width: int,
    height: int,
    x_label: str,
    y_label: str,
    y_format: str | None,
    colors: Sequence[str] | None,
    theme: str,
    label: str | None,
    decorative: bool,
) -> SvgChart:
    named = _series(series)
    n = len(next(iter(named.values())))
    xs, is_time = _xs(x, n)
    kind = "Area chart" if fill else "Line chart"
    over = f"over {x_label or 'time'}" if is_time else f"against {x_label or 'x'}"
    plot = _Plot(
        width,
        height,
        title,
        theme,
        left=70 if y_label else 64,
        legend=len(named) > 1,
        name=label or title or f"{kind} of {_shown(named, series, y_label)} {over}",
        decorative=decorative,
    )
    flat = [v for values in named.values() for v in values]
    y0, y1 = _span(flat, include_zero=fill)
    plot.domain(min(xs, default=0.0), max(xs, default=1.0), y0, y1)
    plot.y_axis(y_format, y_label)
    plot.x_axis(x_label, is_time=is_time)
    palette = _colors(list(named), colors)
    clip = f"clip{zlib.crc32(f'{plot.left},{plot.top},{plot.pw},{plot.ph}'.encode()):08x}"
    plot.parts.append(
        f'<clipPath id="{clip}"><rect x="{_n(plot.left)}" y="{_n(plot.top)}" '
        f'width="{_n(plot.pw)}" height="{_n(plot.ph)}"/></clipPath><g clip-path="url(#{clip})">'
    )
    base = plot.py(min(max(0.0, plot.y0), plot.y1))
    for color, values in zip(palette, named.values(), strict=False):
        run: list[tuple[float, float]] = []
        runs: list[list[tuple[float, float]]] = []
        for xv, yv in zip(xs, values, strict=True):
            if yv is None:
                if run:
                    runs.append(run)
                run = []
            else:
                run.append((plot.px(xv), plot.py(yv)))
        if run:
            runs.append(run)
        for points in runs:
            path = " ".join(f"{_n(a)},{_n(b)}" for a, b in points)
            if fill and len(points) > 1:
                outline = f"{_n(points[0][0])},{_n(base)} {path} {_n(points[-1][0])},{_n(base)}"
                plot.parts.append(
                    f'<polygon points="{outline}" fill="{color}" fill-opacity="0.22"/>'
                )
            if len(points) == 1:
                plot.parts.append(
                    f'<circle cx="{_n(points[0][0])}" cy="{_n(points[0][1])}" r="2" '
                    f'fill="{color}"/>'
                )
            else:
                plot.parts.append(
                    f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="1.5" '
                    'stroke-linejoin="round"/>'
                )
    plot.parts.append("</g>")
    if len(named) > 1:
        plot.legend(list(zip(palette, named, strict=False)))
    return plot.finish()


def line_chart(
    series: Mapping[str, Sequence[float | None]] | Sequence[float | None],
    x: Sequence[Any] | None = None,
    *,
    title: str = "",
    width: int = 720,
    height: int = 360,
    x_label: str = "",
    y_label: str = "",
    y_format: str | None = None,
    colors: Sequence[str] | None = None,
    theme: str = "light",
    label: str | None = None,
    decorative: bool = False,
) -> SvgChart:
    """Lines over ``x`` (numbers or datetimes); ``None`` and non-finite values leave gaps.

    Screen readers read ``label``, else ``title``, else a name made of the chart kind, the series
    names and the x axis; ``decorative=True`` hides the chart from them instead."""
    return _time_chart(
        series,
        x,
        fill=False,
        title=title,
        width=width,
        height=height,
        x_label=x_label,
        y_label=y_label,
        y_format=y_format,
        colors=colors,
        theme=theme,
        label=label,
        decorative=decorative,
    )


def area_chart(
    series: Mapping[str, Sequence[float | None]] | Sequence[float | None],
    x: Sequence[Any] | None = None,
    *,
    title: str = "",
    width: int = 720,
    height: int = 360,
    x_label: str = "",
    y_label: str = "",
    y_format: str | None = None,
    colors: Sequence[str] | None = None,
    theme: str = "light",
    label: str | None = None,
    decorative: bool = False,
) -> SvgChart:
    """Like :func:`line_chart`, filled down (or up) to zero."""
    return _time_chart(
        series,
        x,
        fill=True,
        title=title,
        width=width,
        height=height,
        x_label=x_label,
        y_label=y_label,
        y_format=y_format,
        colors=colors,
        theme=theme,
        label=label,
        decorative=decorative,
    )


def bar_chart(
    series: Mapping[str, Sequence[float | None]] | Sequence[float | None],
    categories: Sequence[object] | None = None,
    *,
    title: str = "",
    width: int = 720,
    height: int = 360,
    y_label: str = "",
    y_format: str | None = None,
    colors: Sequence[str] | None = None,
    theme: str = "light",
    label: str | None = None,
    decorative: bool = False,
) -> SvgChart:
    """Grouped bars per category; a single series is coloured by sign unless ``colors`` is set.
    ``label`` and ``decorative`` work as in :func:`line_chart`."""
    named = _series(series)
    n = len(next(iter(named.values())))
    labels = (
        [str(c) for c in categories] if categories is not None else [str(i + 1) for i in range(n)]
    )
    if len(labels) != n:
        raise ValueError("categories and the series must have equal length")
    plot = _Plot(
        width,
        height,
        title,
        theme,
        left=70 if y_label else 64,
        legend=len(named) > 1,
        name=label
        or title
        or f"Bar chart of {_shown(named, series, y_label)} for {_listed(labels)}",
        decorative=decorative,
    )
    y0, y1 = _span([v for values in named.values() for v in values], include_zero=True)
    plot.domain(0.0, float(max(n, 1)), y0, y1)
    plot.y_axis(y_format, y_label)
    plot.x_axis("", labels=labels)
    palette = _colors(list(named), colors)
    signed = len(named) == 1 and colors is None
    group = 0.8 / len(named)
    zero = plot.py(0.0)
    for k, values in enumerate(named.values()):
        for i, value in enumerate(values):
            if value is None:
                continue
            color = (plot.t["up"] if value >= 0 else plot.t["down"]) if signed else palette[k]
            left = plot.px(i + 0.1 + k * group)
            top = plot.py(max(value, 0.0))
            bottom = plot.py(min(value, 0.0))
            bar_w = max(1.0, group * plot.pw / (plot.x1 - plot.x0) - 1)
            plot.parts.append(
                f'<rect x="{_n(left)}" y="{_n(top)}" width="{_n(bar_w)}" '
                f'height="{_n(max(1.0, bottom - top))}" fill="{color}"><title>{_esc(labels[i])}: '
                f"{_esc(_fmt(y_format, value))}</title></rect>"
            )
    plot.parts.append(
        f'<line x1="{_n(plot.left)}" x2="{_n(plot.left + plot.pw)}" y1="{_n(zero)}" '
        f'y2="{_n(zero)}" '
        f'stroke="{plot.t["frame"]}"/>'
    )
    if len(named) > 1:
        plot.legend(list(zip(palette, named, strict=False)))
    return plot.finish()


def histogram(
    values: Sequence[float],
    bins: int = 30,
    *,
    title: str = "",
    width: int = 720,
    height: int = 360,
    x_label: str = "",
    x_format: str | None = None,
    color: str | None = None,
    theme: str = "light",
    label: str | None = None,
    decorative: bool = False,
) -> SvgChart:
    """Equal-width histogram of the finite ``values``; ``label`` and ``decorative`` work as in
    :func:`line_chart`."""
    if isinstance(bins, bool) or not isinstance(bins, int) or not 1 <= bins <= 500:
        raise ValueError("bins must be an integer in [1, 500]")
    data = [float(v) for v in values if _finite(v)]
    if not data:
        raise ValueError("values must contain at least one finite number")
    lo, hi = min(data), max(data)
    if lo == hi:
        lo, hi = lo - 0.5, hi + 0.5
    step = (hi - lo) / bins
    counts = [0] * bins
    for v in data:
        counts[min(int((v - lo) / step), bins - 1)] += 1
    plot = _Plot(
        width,
        height,
        title,
        theme,
        name=label or title or f"Histogram of {x_label or 'values'}, {len(data)} in {bins} bins",
        decorative=decorative,
    )
    plot.domain(lo, hi, 0.0, float(max(counts)) * 1.08)
    plot.y_axis("{:,.0f}", "count")
    plot.x_axis(x_label, fmt=x_format)
    fill = _colors(["h"], [color] if color else None)[0]
    for i, count in enumerate(counts):
        left, right = plot.px(lo + i * step), plot.px(lo + (i + 1) * step)
        top = plot.py(float(count))
        plot.parts.append(
            f'<rect x="{_n(left + 0.5)}" y="{_n(top)}" width="{_n(max(1.0, right - left - 1))}" '
            f'height="{_n(max(0.0, plot.py(0.0) - top))}" fill="{fill}" fill-opacity="0.85">'
            f"<title>{_esc(_fmt(x_format, lo + i * step))} to "
            f"{_esc(_fmt(x_format, lo + (i + 1) * step))}: {count}</title></rect>"
        )
    return plot.finish()


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> str:
    return "#" + "".join(f"{round(p + (q - p) * t):02x}" for p, q in zip(a, b, strict=True))


def _rgb(color: str) -> tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)


def _contrast(a: str, b: str) -> float:
    """WCAG 2 contrast ratio of two ``#rrggbb`` colours."""

    def lum(color: str) -> float:
        s = [v / 255 for v in _rgb(color)]
        s = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in s]
        return 0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _ink(fill: str, text: str) -> str:
    """``text`` where it reads at 4.5:1 on ``fill``, else black or white, whichever reads better
    (one of the two always reaches 4.5:1)."""
    if _contrast(text, fill) >= 4.5:
        return text
    return "#000000" if _contrast("#000000", fill) >= _contrast("#ffffff", fill) else "#ffffff"


def heatmap(
    matrix: Sequence[Sequence[float | None]],
    rows: Sequence[object] | None = None,
    cols: Sequence[object] | None = None,
    *,
    title: str = "",
    width: int = 720,
    height: int = 360,
    value_format: str | None = "{:.1%}",
    diverging: bool = True,
    theme: str = "light",
    label: str | None = None,
    decorative: bool = False,
) -> SvgChart:
    """Cell grid; ``diverging`` centres the colour scale on zero (green up, red down).
    ``label`` and ``decorative`` work as in :func:`line_chart`."""
    n_rows = len(matrix)
    n_cols = len(matrix[0]) if n_rows else 0
    if not n_rows or not n_cols or any(len(r) != n_cols for r in matrix):
        raise ValueError("matrix must be a non-empty rectangle")
    row_names = [str(r) for r in rows] if rows is not None else [str(i + 1) for i in range(n_rows)]
    col_names = [str(c) for c in cols] if cols is not None else [str(i + 1) for i in range(n_cols)]
    if len(row_names) != n_rows or len(col_names) != n_cols:
        raise ValueError("rows and cols must match the matrix shape")
    t = _theme(theme)
    left = min(140, 14 + 7 * max(len(s) for s in row_names))
    plot = _Plot(
        width,
        height,
        title,
        theme,
        left=left,
        bottom=8,
        name=label or title or f"Heatmap of {_listed(row_names)} by {_listed(col_names)}",
        decorative=decorative,
    )
    plot.top += 14
    plot.ph = height - plot.top - plot.bottom
    cw, ch = plot.pw / n_cols, plot.ph / n_rows
    cells = [v for r in matrix for v in r if _finite(v)]
    vmax = max((abs(v) for v in cells), default=1.0) or 1.0
    vmin, vhi = (min(cells), max(cells)) if cells else (0.0, 1.0)
    up, down, base = _rgb(t["up"]), _rgb(t["down"]), _rgb(t["cell"])
    accent = _rgb(_PALETTE[1])
    stride = max(1, math.ceil((max(len(s) for s in col_names) * 6 + 6) / cw))
    for c, name in enumerate(col_names):
        if c % stride == 0:
            plot.parts.append(
                plot.text(plot.left + (c + 0.5) * cw, plot.top - 4, name, anchor="middle")
            )
    for r, name in enumerate(row_names):
        if r % max(1, math.ceil(11 / ch)) == 0:
            plot.parts.append(
                plot.text(plot.left - 6, plot.top + (r + 0.5) * ch + 3, name, anchor="end")
            )
        for c in range(n_cols):
            v = matrix[r][c]
            x, y = plot.left + c * cw, plot.top + r * ch
            if not _finite(v):
                fill, label = t["cell"], "n/a"
            else:
                if diverging:
                    fill = _mix(base, up if v >= 0 else down, 0.9 * min(1.0, abs(v) / vmax) ** 0.8)
                else:
                    fill = _mix(base, accent, 0.1 + 0.9 * (v - vmin) / ((vhi - vmin) or 1.0))
                label = _fmt(value_format, v)
            plot.parts.append(
                f'<rect x="{_n(x + 0.5)}" y="{_n(y + 0.5)}" width="{_n(max(0.5, cw - 1))}" '
                f'height="{_n(max(0.5, ch - 1))}" fill="{fill}"><title>{_esc(row_names[r])} / '
                f"{_esc(col_names[c])}: {_esc(label)}</title></rect>"
            )
            if _finite(v) and cw > 7 * len(label) + 4 and ch > 12:
                plot.parts.append(
                    plot.text(
                        x + cw / 2,
                        y + ch / 2 + 3,
                        label,
                        anchor="middle",
                        fill=_ink(fill, t["text"]),
                    )
                )
    return plot.finish()


def scatter(
    x: Sequence[float],
    y: Sequence[float],
    *,
    colors: Sequence[str] | None = None,
    title: str = "",
    width: int = 720,
    height: int = 360,
    x_label: str = "",
    y_label: str = "",
    x_format: str | None = None,
    y_format: str | None = None,
    theme: str = "light",
    label: str | None = None,
    decorative: bool = False,
) -> SvgChart:
    """Points; ``colors`` is one hex colour for every point (default: the first palette colour).
    ``label`` and ``decorative`` work as in :func:`line_chart`."""
    if len(x) != len(y):
        raise ValueError("x and y must have equal length")
    if colors is not None and len(colors) != len(x):
        raise ValueError("colors must have one entry per point")
    points = [
        (float(a), float(b), i)
        for i, (a, b) in enumerate(zip(x, y, strict=True))
        if _finite(a) and _finite(b)
    ]
    paint = [_PALETTE[0]] * len(x) if colors is None else _colors(list(colors), colors)
    plot = _Plot(
        width,
        height,
        title,
        theme,
        left=70 if y_label else 64,
        name=label
        or title
        or f"Scatter plot of {y_label or 'y'} against {x_label or 'x'}, {len(points)} points",
        decorative=decorative,
    )
    x0, x1 = _span([p[0] for p in points])
    y0, y1 = _span([p[1] for p in points])
    plot.domain(x0, x1, y0, y1)
    plot.y_axis(y_format, y_label)
    plot.x_axis(x_label, fmt=x_format)
    radius = 2.2 if len(points) > 1500 else 3.2
    for a, b, i in points:
        plot.parts.append(
            f'<circle cx="{_n(plot.px(a))}" cy="{_n(plot.py(b))}" r="{radius}" fill="{paint[i]}" '
            'fill-opacity="0.7"/>'
        )
    return plot.finish()


# --------------------------------------------------------------------------- tearsheet

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_TEAR_POINTS = 800
_TEAR_CSS = (
    "body{font:13px/1.45 -apple-system,Segoe UI,Roboto,Arial,sans-serif;color:#1f2933;"
    "margin:24px auto;"
    "max-width:980px;padding:0 16px}h1{font-size:22px;margin:0}h2{font-size:14px;margin:22px 0 6px;"
    "text-transform:uppercase;letter-spacing:.08em;color:#6b7785}.sub{color:#6b7785;font:11px "
    + _FONT
    + ";margin:2px 0 12px}.warn{border-left:3px solid #e08a00;background:#fff7e6;padding:6px 10px;"
    "margin:8px 0;font-size:12px}.kpis{display:grid;grid-template-columns:repeat(auto-fill,"
    "minmax(130px,1fr));gap:1px;background:#e4e8ec;border:1px solid #e4e8ec}.kpi{background:#fff;"
    "padding:6px 9px}.kpi .l{font-size:10px;text-transform:uppercase;letter-spacing:.06em;"
    "color:#6b7785}"
    ".kpi .v{font:600 16px "
    + _FONT
    + "}.neg{color:#d6384a}.pos{color:#1a9e5c}svg{max-width:100%;height:auto;display:block}"
    "table{border-collapse:collapse;width:100%;font:12px " + _FONT + "}.tbl{overflow-x:auto}"
    "th,td{text-align:right;padding:3px 8px;border-bottom:1px solid #e4e8ec}"
    "th:first-child,"
    "td:first-child{text-align:left}th{color:#6b7785;font-size:10px;text-transform:uppercase}"
    ".foot{margin-top:24px;color:#6b7785;font-size:11px}@media print{body{margin:0;max-width:none}"
    "h2{break-after:avoid}svg,table{break-inside:avoid}}"
)


def _metric_text(value: float | None, fmt: str) -> str:
    if value is None or not _finite(value):
        return "\u2014"
    if fmt == "pct":
        return f"{value * 100:.2f}%"
    if fmt == "ratio":
        return f"{value:.2f}"
    if fmt == "int":
        return f"{round(value):,}"
    if fmt == "money":  # the payload carries no currency, so no symbol is printed
        return f"{'-' if value < 0 else ''}{_num(abs(value))}"
    if fmt == "bps":
        return f"{value:.1f} bps"
    if fmt == "periods":
        return f"{round(value):,} bars"
    return _num(value)


def _day(ms: float) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%d")


def _provenance_line(payload: Mapping[str, Any]) -> str:
    """The subtitle items with the data source and seed in place of the older bare label."""
    items = [s for s in re.split(r"\s+\u00b7\s+", str(payload.get("subtitle") or "")) if s]
    prov = payload.get("data_provenance")
    if prov:
        label, old = data_label(prov), legacy_label(prov)
        items = [label if s == old else s for s in items]
        if label not in items:
            items.append(label)
    return " \u00b7 ".join(items)


def tearsheet(run: Any) -> str:
    """A standalone, printable HTML report for a backtest: KPIs, equity, drawdown, monthly
    heatmap, annual bars and the worst drawdowns, drawn as inline SVG (no JavaScript).

    ``run`` is a :class:`~vietquant.lab.BacktestRun` or a ``kind = "backtest"`` payload.
    """
    payload = getattr(run, "payload", run)
    validate_payload(payload)
    if payload["kind"] != "backtest":
        raise ValueError("tearsheet needs a backtest payload")
    series = payload["series"]
    drawn = [series["equity"], series["drawdown"]]
    if series.get("benchmark") is not None:
        drawn.append(series["benchmark"])
    idx = decimate(drawn, _TEAR_POINTS)
    dates = [datetime.fromtimestamp(series["t"][i] / 1000, UTC) for i in idx]
    equity = {"Strategy": [series["equity"][i] for i in idx]}
    if series.get("benchmark") is not None:
        equity["Benchmark"] = [series["benchmark"][i] for i in idx]
    charts: list[tuple[str, str]] = []
    if dates:
        charts.append(
            ("Equity", line_chart(equity, dates, width=940, height=340, label="Equity").svg)
        )
        charts.append(
            (
                "Drawdown",
                area_chart(
                    {"Drawdown": [series["drawdown"][i] for i in idx]},
                    dates,
                    width=940,
                    height=220,
                    y_format="{:.0%}",
                    colors=["#d6384a"],
                    label="Drawdown",
                ).svg,
            )
        )
    monthly = payload["monthly_returns"]
    if monthly:
        years = sorted({m["year"] for m in monthly})
        grid: list[list[float | None]] = [[None] * 13 for _ in years]
        compound = [1.0] * len(years)
        for m in monthly:
            if m["value"] is None:
                continue
            r = years.index(m["year"])
            grid[r][m["month"] - 1] = m["value"]
            compound[r] *= 1 + m["value"]
        for r in range(len(years)):
            if any(v is not None for v in grid[r][:12]):
                grid[r][12] = compound[r] - 1
        charts.append(
            (
                "Monthly returns",
                heatmap(
                    grid,
                    years,
                    [*_MONTHS, "Year"],
                    width=940,
                    height=max(120, 40 + 26 * len(years)),
                    value_format="{:.1%}",
                    label="Monthly returns",
                ).svg,
            )
        )
    annual = payload.get("annual_returns")
    if annual and annual["years"]:
        named: dict[str, Sequence[float | None]] = {"Strategy": annual["strategy"]}
        if annual.get("benchmark") is not None:
            named["Benchmark"] = annual["benchmark"]
        charts.append(
            (
                "Annual returns",
                bar_chart(
                    named,
                    annual["years"],
                    width=940,
                    height=280,
                    y_format="{:.0%}",
                    label="Annual returns",
                ).svg,
            )
        )
    contribution = payload.get("contribution")
    if contribution and contribution["symbols"]:
        charts.append(
            (
                "P&L contribution by symbol",
                bar_chart(
                    contribution["pnl"],
                    contribution["symbols"],
                    width=940,
                    height=280,
                    y_format=None,
                    label="P&L contribution by symbol",
                ).svg,
            )
        )
    kpis = []
    for m in payload["metrics"]:
        tone = ""
        if m["value"] is not None and m["value"] < 0:
            tone = " neg"
        kpis.append(
            f'<div class="kpi"><div class="l">{_esc(m["label"])}</div>'
            f'<div class="v{tone}">{_esc(_metric_text(m["value"], m["format"]))}</div></div>'
        )
    sections = [f"<h2>{_esc(name)}</h2>\n{svg}" for name, svg in charts]
    drawdowns = payload.get("drawdowns") or []
    if drawdowns:
        rows = "".join(
            f'<tr><td>{i}</td><td class="neg">{d["depth"] * 100:.2f}%</td>'
            f"<td>{_day(d['start'])}</td><td>{_day(d['trough'])}</td>"
            f"<td>{'ongoing' if d['recovery'] is None else _day(d['recovery'])}"
            f"</td><td>{d['length']:,} bars</td></tr>"
            for i, d in enumerate(drawdowns, 1)
        )
        sections.append(
            # a narrow screen scrolls the table inside its box, which the keyboard can reach
            '<h2 id="worst-drawdowns">Worst drawdowns</h2>\n<div class="tbl" tabindex="0" '
            'role="group" aria-labelledby="worst-drawdowns"><table><tr><th>#</th><th>Depth</th>'
            "<th>Peak</th><th>Trough</th><th>Recovered</th><th>Length</th></tr>"
            f"{rows}</table></div>"
        )
    warnings = "".join(f'<div class="warn">{_esc(w)}</div>' for w in payload.get("warnings", []))
    sub = _esc(_provenance_line(payload))
    stamp = _esc(payload.get("generated_at", ""))
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_esc(payload['title'])} \u00b7 Tearsheet</title>\n<style>{_TEAR_CSS}</style>\n"
        f"</head>\n<body>\n<main>\n<h1>{_esc(payload['title'])}</h1>\n"
        f'<div class="sub">{sub}</div>\n'
        f'{warnings}\n<div class="kpis">{"".join(kpis)}</div>\n'
        + "\n".join(sections)
        + '\n</main>\n<footer class="foot">VietQuant tearsheet \u00b7 generated '
        + f"{stamp}</footer>\n</body>\n</html>\n"
    )
