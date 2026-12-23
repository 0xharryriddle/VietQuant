"""Publication-grade PNG charts for VietQuant Studio (matplotlib, extra ``studio``).

Every public function returns PNG bytes of exactly 1600x900 pixels (16:9 for X), a light theme
with one accent colour, big phone-readable text and a footer carrying brand, data date, source,
the first 8 hex of the data sha256 and a short disclaimer.  Output is deterministic: the same
inputs give identical bytes (fixed DejaVu Sans font, no PNG ``Software`` metadata, no randomness).

matplotlib is imported lazily with the Agg backend; a missing install raises ``ImportError``
naming the command that installs the ``studio`` extra.  Tick and value labels go through
:func:`vietquant.studio.facts.format_value` so Vietnamese output uses the decimal comma.
"""

from __future__ import annotations

import io
import math
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from vietquant.studio.facts import format_value

__all__ = ["ChartMeta", "bar_chart", "histogram", "line_chart", "stat_card", "time_bars"]

WIDTH_PX = 1600
HEIGHT_PX = 900
_DPI = 100

UP = "#0E9F6E"
DOWN = "#DC2626"
ACCENT = "#2563EB"
HIGHLIGHT = "#F59E0B"
INK = "#111827"
MUTED = "#6B7280"
GRID = "#E5E7EB"
BG = "#FFFFFF"
PALETTE = (ACCENT, "#F97316", "#7C3AED", "#0891B2", "#DB2777", "#65A30D")

_DISCLAIMER = {"vi": "Không phải khuyến nghị đầu tư", "en": "Not investment advice"}
_EN_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@dataclass(frozen=True)
class ChartMeta:
    """Footer/language context shared by every chart."""

    lang: str
    as_of: date
    source: str
    data_sha256: str = ""
    brand: str = "VietQuant"


# --------------------------------------------------------------------------- plumbing


def _plt() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        from vietquant.distribution import extra_install_command

        raise ImportError(
            f"vietquant.studio.charts needs matplotlib: {extra_install_command('studio')}"
        ) from exc
    return plt


def _rc() -> dict[str, Any]:
    return {
        "font.family": "DejaVu Sans",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "path.simplify": False,
    }


def _check_lang(meta: ChartMeta) -> str:
    if meta.lang not in _DISCLAIMER:
        raise ValueError(f"unsupported language {meta.lang!r}; use 'vi' or 'en'")
    return meta.lang


def _new_figure(plt: Any) -> Any:
    return plt.figure(figsize=(WIDTH_PX / _DPI, HEIGHT_PX / _DPI), dpi=_DPI)


_SOURCE_NAMES = {"synthetic": {"vi": "dữ liệu mô phỏng", "en": "synthetic data"}}


def source_text(source: str, lang: str) -> str:
    """Reader-facing name of a dataset source (``synthetic`` reads as "dữ liệu mô phỏng")."""
    return _SOURCE_NAMES.get(source, {}).get(lang, source)


def _header_footer(fig: Any, title: str, subtitle: str, meta: ChartMeta) -> None:
    n = len(title)
    size = 28 if n <= 52 else 24 if n <= 62 else 20
    fig.text(0.04, 0.95, title, fontsize=size, fontweight="bold", color=INK, va="top", ha="left")
    if subtitle:
        sub = "\n".join(textwrap.wrap(subtitle, 70)[:2])
        fig.text(0.04, 0.95 - 0.085, sub, fontsize=16, color=MUTED, va="top", ha="left")
    fig.add_artist(plt_line(fig, (0.04, 0.96), (0.075, 0.075)))
    left = [
        meta.brand,
        format_value(meta.as_of, "date", meta.lang),
        source_text(meta.source, meta.lang),
    ]
    if meta.data_sha256:
        left.append(meta.data_sha256[:8])
    fig.text(0.04, 0.035, " · ".join(p for p in left if p), fontsize=12, color=MUTED, va="center")
    fig.text(0.96, 0.035, _DISCLAIMER[meta.lang], fontsize=12, color=MUTED, va="center", ha="right")


def plt_line(fig: Any, xs: tuple[float, float], ys: tuple[float, float]) -> Any:
    from matplotlib.lines import Line2D

    return Line2D(xs, ys, transform=fig.transFigure, color=GRID, linewidth=1.5)


def _axes(fig: Any, *, has_subtitle: bool, left: float = 0.09) -> Any:
    top = 0.77 if has_subtitle else 0.84
    ax = fig.add_axes((left, 0.14, 0.96 - left, top - 0.14))
    ax.tick_params(axis="both", labelsize=15, length=0)
    ax.grid(axis="y", color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    return ax


def _fit_left(fig: Any) -> None:
    """Widen the left margin of each axes so the widest y tick label is not clipped."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        labels = [t for t in ax.get_yticklabels() if t.get_visible() and t.get_text()]
        if not labels:
            continue
        widest = max(t.get_window_extent(renderer).width for t in labels)
        x0, y0, w, h = ax.get_position().bounds
        need = (widest + 24) / WIDTH_PX
        if need > x0:
            ax.set_position((need, y0, x0 + w - need, h))


def _png(plt: Any, fig: Any) -> bytes:
    _fit_left(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=_DPI, metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue()


def _tick_decimals(kind: str, span: float) -> int:
    """Decimals so that ~5 ticks across ``span`` are distinguishable."""
    if kind in ("int", "price", "vnd"):
        return 0 if kind != "vnd" else 1
    if span <= 0 or not math.isfinite(span):
        return 1
    scale = span * 100 if kind == "pct" else span
    step = scale / 5
    return min(3, max(0, -math.floor(math.log10(step))))


class _TickFormatter:
    """Tick formatter whose decimals come from the actual tick step (exact tick values)."""

    def __init__(self, kind: str, lang: str, signed: bool) -> None:
        self.kind, self.lang, self.signed = kind, lang, signed
        self.decimals = 0

    def set_locs(self, locs: Sequence[float]) -> None:
        finite = [float(v) for v in locs if math.isfinite(v)]
        if self.kind in ("int", "price") or not finite:
            self.decimals = 0
            return
        scale = 1.0
        if self.kind == "pct":
            scale = 100.0
        elif self.kind == "vnd":
            top = max(abs(v) for v in finite)
            scale = 1e-9 if top >= 1e9 else 1e-6 if top >= 1e6 else 1.0
        scaled = [v * scale for v in finite]
        tol = 1e-6 * max(1.0, max(abs(v) for v in scaled))
        self.decimals = next(
            (d for d in range(5) if all(abs(round(v, d) - v) <= tol for v in scaled)), 4
        )

    def __call__(self, value: float, pos: int | None = None) -> str:
        return format_value(value, self.kind, self.lang, decimals=self.decimals, signed=self.signed)


def _value_formatter(kind: str, lang: str, *, signed: bool = False) -> Any:
    from matplotlib.ticker import Formatter

    class Fmt(_TickFormatter, Formatter):
        pass

    return Fmt(kind, lang, signed)


def _label_decimals(kind: str, values: Sequence[float]) -> int:
    finite = [abs(v) for v in values if math.isfinite(v) and v != 0]
    if kind in ("int", "price"):
        return 0
    if not finite:
        return 1
    smallest = min(finite) * (100 if kind == "pct" else 1)
    return 2 if smallest < 10 else 1


def _date_axis(ax: Any, lo: date, hi: date, lang: str) -> None:
    import matplotlib.dates as mdates
    from matplotlib.ticker import FuncFormatter

    span = (hi - lo).days
    if span <= 75:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=7))

        def fmt(v: float, _pos: int) -> str:
            d = mdates.num2date(v)
            return (
                f"{d.day:02d}/{d.month:02d}"
                if lang == "vi"
                else f"{d.day} {_EN_MONTHS[d.month - 1]}"
            )

    else:
        months = span / 30.4
        interval = next(i for i in (1, 2, 3, 6, 12, 24, 60) if months / i <= 7)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval))

        def fmt(v: float, _pos: int) -> str:
            d = mdates.num2date(v)
            if lang == "vi":
                return f"{d.month:02d}/{d.year}"
            return f"{_EN_MONTHS[d.month - 1]} {d.year % 100:02d}"

    ax.xaxis.set_major_formatter(FuncFormatter(fmt))


def _pad_limits(lo: float, hi: float, frac: float = 0.08) -> tuple[float, float]:
    if hi == lo:
        pad = abs(hi) * 0.05 or 1.0
        return lo - pad, hi + pad
    pad = (hi - lo) * frac
    return lo - pad, hi + pad


def _floats(values: Sequence[float], what: str) -> list[float]:
    out = [float(v) for v in values]
    if any(not math.isfinite(v) for v in out):
        raise ValueError(f"{what} contains non-finite values")
    return out


# --------------------------------------------------------------------------- charts


def bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    subtitle: str = "",
    meta: ChartMeta,
    value_kind: str = "pct",
    highlight: Sequence[int] = (),
    signed_colors: bool = True,
) -> bytes:
    """Bar chart with value labels; horizontal when labels are long or numerous."""
    lang = _check_lang(meta)
    vals = _floats(values, "values")
    if len(labels) != len(vals) or not vals:
        raise ValueError("labels and values must be non-empty and of equal length")
    if len(vals) > 20:
        raise ValueError("bar_chart takes at most 20 bars; use time_bars for series")
    plt = _plt()
    marked = set(highlight)
    colors = []
    for i, v in enumerate(vals):
        base = (UP if v >= 0 else DOWN) if signed_colors else ACCENT
        if not signed_colors and i in marked:
            base = HIGHLIGHT
        colors.append(base)
    alphas = [1.0 if not marked or i in marked else 0.45 for i in range(len(vals))]
    horizontal = len(vals) > 12 or max(len(str(s)) for s in labels) > 7
    decimals = _label_decimals(value_kind, vals)
    lo, hi = min(0.0, *vals), max(0.0, *vals)
    with plt.rc_context(_rc()):
        fig = _new_figure(plt)
        _header_footer(fig, title, subtitle, meta)
        left = min(0.36, 0.03 + 0.0095 * max(len(str(s)) for s in labels)) if horizontal else 0.09
        ax = _axes(fig, has_subtitle=bool(subtitle), left=left)
        pos = list(range(len(vals)))
        n = len(vals)
        label_size = 17 if n <= 8 else 15 if n <= 14 else 12
        lims = _pad_limits(lo, hi, 0.14)
        lims = (lims[0] if lo < 0 else 0.0, lims[1] if hi > 0 else 0.0)
        if lims[0] == lims[1]:
            lims = (-1.0, 1.0)
        if horizontal:
            bars = ax.barh(pos, vals, color=colors, height=0.68)
            ax.set_yticks(pos, [str(s) for s in labels])
            ax.invert_yaxis()
            ax.set_xlim(*lims)
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", color=GRID, linewidth=1.0)
            ax.xaxis.set_major_formatter(_value_formatter(value_kind, lang))
            ax.tick_params(axis="y", labelsize=max(11, label_size))
            ax.axvline(0, color=MUTED, linewidth=1.2)
            ax.spines["bottom"].set_visible(False)
            ax.spines["left"].set_visible(False)
            for bar, v in zip(bars, vals, strict=True):
                text = format_value(v, value_kind, lang, decimals=decimals, signed=signed_colors)
                ax.annotate(
                    text,
                    (v, bar.get_y() + bar.get_height() / 2),
                    xytext=(8 if v >= 0 else -8, 0),
                    textcoords="offset points",
                    ha="left" if v >= 0 else "right",
                    va="center",
                    fontsize=label_size,
                    fontweight="bold",
                    color=INK,
                )
        else:
            bars = ax.bar(pos, vals, color=colors, width=0.62)
            ax.set_xticks(pos, [str(s) for s in labels])
            ax.set_ylim(*lims)
            ax.yaxis.set_major_formatter(_value_formatter(value_kind, lang))
            ax.tick_params(axis="x", labelsize=16)
            ax.axhline(0, color=MUTED, linewidth=1.2)
            for bar, v in zip(bars, vals, strict=True):
                text = format_value(v, value_kind, lang, decimals=decimals, signed=signed_colors)
                ax.annotate(
                    text,
                    (bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 8 if v >= 0 else -8),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if v >= 0 else "top",
                    fontsize=label_size,
                    fontweight="bold",
                    color=INK,
                )
        for bar, alpha in zip(bars, alphas, strict=True):
            bar.set_alpha(alpha)
        return _png(plt, fig)


def time_bars(
    points: Sequence[tuple[date, float]],
    *,
    title: str,
    subtitle: str = "",
    meta: ChartMeta,
    value_kind: str = "number",
    signed_colors: bool = True,
) -> bytes:
    """Vertical bars per session (consecutive x positions, no weekend gaps); last bar labelled."""
    lang = _check_lang(meta)
    if not points:
        raise ValueError("points must be non-empty")
    ordered = sorted(points, key=lambda p: p[0])
    days = [d for d, _ in ordered]
    vals = _floats([v for _, v in ordered], "values")
    plt = _plt()
    n = len(vals)
    colors = [(UP if v >= 0 else DOWN) if signed_colors else ACCENT for v in vals]
    lo, hi = min(0.0, *vals), max(0.0, *vals)
    with plt.rc_context(_rc()):
        fig = _new_figure(plt)
        _header_footer(fig, title, subtitle, meta)
        ax = _axes(fig, has_subtitle=bool(subtitle))
        bars = ax.bar(range(n), vals, color=colors, width=0.78)
        for bar in bars[:-1]:
            bar.set_alpha(0.6)
        ax.axhline(0, color=MUTED, linewidth=1.2)
        ax.set_xlim(-0.8, n + 0.8)
        low, high = _pad_limits(lo, hi, 0.16)
        high_lim = high + (high - low) * 0.12
        ax.set_ylim(low if lo < 0 else 0.0, high_lim)
        ax.yaxis.set_major_formatter(_value_formatter(value_kind, lang))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        step = max(1, math.ceil(n / 7))
        ticks = list(range(n - 1, -1, -step))[::-1]
        ax.set_xticks(ticks)
        labels = []
        for i in ticks:
            d = days[i]
            if lang == "vi":
                labels.append(f"{d.day:02d}/{d.month:02d}")
            else:
                labels.append(f"{d.day} {_EN_MONTHS[d.month - 1]}")
        ax.set_xticklabels(labels)
        decimals = _label_decimals(value_kind, vals)
        last = vals[-1]
        ax.annotate(
            format_value(last, value_kind, lang, decimals=decimals, signed=signed_colors),
            (n - 1, high_lim),
            xytext=(0, -6),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=17,
            fontweight="bold",
            color=colors[-1],
            bbox={"facecolor": BG, "edgecolor": colors[-1], "pad": 4.0, "linewidth": 1.5},
            zorder=5,
        )
        return _png(plt, fig)


def line_chart(
    series: Mapping[str, Sequence[tuple[date, float]]],
    *,
    title: str,
    subtitle: str = "",
    meta: ChartMeta,
    value_kind: str = "number",
    shade: Sequence[tuple[date, date]] = (),
    hlines: Sequence[float] = (),
) -> bytes:
    """Dated line chart; ``shade`` spans are highlighted, ``hlines`` drawn as dashed levels."""
    lang = _check_lang(meta)
    if not series or any(len(pts) == 0 for pts in series.values()):
        raise ValueError("series must be non-empty and each series needs points")
    plt = _plt()
    import matplotlib.dates as mdates

    days = [d for pts in series.values() for d, _ in pts]
    vals = [v for pts in series.values() for _, v in pts]
    _floats(vals, "series values")
    lo_d, hi_d = min(days), max(days)
    lo_v = min([*vals, *hlines])
    hi_v = max([*vals, *hlines])
    with plt.rc_context(_rc()):
        fig = _new_figure(plt)
        _header_footer(fig, title, subtitle, meta)
        ax = _axes(fig, has_subtitle=bool(subtitle))
        for start, end in shade:
            ax.axvspan(
                mdates.date2num(start),
                mdates.date2num(end),
                color=HIGHLIGHT,
                alpha=0.18,
                linewidth=0,
            )
        for level in hlines:
            ax.axhline(level, color=MUTED, linewidth=1.4, linestyle=(0, (5, 4)))
        multi = len(series) > 1
        for i, (name, pts) in enumerate(series.items()):
            ordered = sorted(pts, key=lambda p: p[0])
            ax.plot(
                [mdates.date2num(d) for d, _ in ordered],
                [float(v) for _, v in ordered],
                color=PALETTE[i % len(PALETTE)],
                linewidth=3.2 if i == 0 else 2.6,
                label=name,
                solid_capstyle="round",
            )
        ax.set_ylim(*_pad_limits(lo_v, hi_v))
        x_lo, x_hi = mdates.date2num(lo_d), mdates.date2num(hi_d)
        ax.set_xlim(x_lo - 1, x_hi + 1) if x_lo == x_hi else ax.set_xlim(x_lo, x_hi)
        ax.yaxis.set_major_formatter(_value_formatter(value_kind, lang))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        _date_axis(ax, lo_d, hi_d, lang)
        if multi:
            ax.legend(loc="upper left", fontsize=15, frameon=False, ncols=min(len(series), 4))
        return _png(plt, fig)


def histogram(
    values: Sequence[float],
    *,
    title: str,
    subtitle: str = "",
    meta: ChartMeta,
    value_kind: str = "pct",
    bins: int = 40,
    markers: Mapping[str, float] = {},
    reference: Sequence[float] | None = None,
) -> bytes:
    """Histogram; ``reference`` is a second distribution drawn as a step outline (density)."""
    lang = _check_lang(meta)
    vals = _floats(values, "values")
    if not vals:
        raise ValueError("values must be non-empty")
    ref = _floats(reference, "reference") if reference is not None else None
    if ref is not None and not ref:
        raise ValueError("reference must be non-empty when given")
    plt = _plt()
    pool = [*vals, *(ref or []), *markers.values()]
    lo, hi = min(pool), max(pool)
    if hi == lo:
        lo, hi = lo - 0.5, hi + 0.5
    edges = [lo + (hi - lo) * k / bins for k in range(bins + 1)]
    with plt.rc_context(_rc()):
        fig = _new_figure(plt)
        _header_footer(fig, title, subtitle, meta)
        ax = _axes(fig, has_subtitle=bool(subtitle))
        density = ref is not None
        ax.hist(
            vals,
            bins=edges,
            color=ACCENT,
            alpha=0.8,
            density=density,
            edgecolor=BG,
            linewidth=0.8,
            label=None,
        )
        if ref is not None:
            ax.hist(ref, bins=edges, histtype="step", color=INK, linewidth=2.6, density=True)
        ax.grid(axis="x", visible=False)
        ax.xaxis.set_major_formatter(_value_formatter(value_kind, lang))
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        if density:
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.grid(axis="y", visible=False)
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * (1.32 if markers else 1.05))
        ax.set_xlim(*_pad_limits(lo, hi, 0.03))
        if lo < 0 < hi:
            ax.axvline(0, color=MUTED, linewidth=1.2)
        decimals = _tick_decimals(value_kind, hi - lo) + 1
        mid = (lo + hi) / 2
        for i, (name, x) in enumerate(markers.items()):
            ax.axvline(x, color=HIGHLIGHT if i == 0 else DOWN, linewidth=3.0)
            text = f"{name} {format_value(x, value_kind, lang, decimals=decimals)}"
            right = x > mid
            ax.annotate(
                text,
                (x, ymax * (1.29 - 0.09 * (i % 2))),
                xytext=(-8 if right else 8, 0),
                textcoords="offset points",
                ha="right" if right else "left",
                va="top",
                fontsize=15,
                fontweight="bold",
                color=INK,
                bbox={"facecolor": BG, "edgecolor": "none", "pad": 2.0},
                zorder=5,
            )
        if density:
            from matplotlib.lines import Line2D
            from matplotlib.patches import Patch

            handles = [Patch(color=ACCENT, alpha=0.8), Line2D([], [], color=INK, linewidth=2.6)]
            names = ("Mẫu", "Tham chiếu") if lang == "vi" else ("Observed", "Reference")
            fig.legend(
                handles,
                names,
                loc="upper right",
                fontsize=15,
                frameon=False,
                ncols=2,
                bbox_to_anchor=(0.96, 0.9 if not subtitle else 0.86),
            )
        return _png(plt, fig)


def stat_card(
    title: str,
    rows: Sequence[tuple[str, str]],
    *,
    subtitle: str = "",
    meta: ChartMeta,
) -> bytes:
    """Big-number summary card; ``rows`` are (label, already formatted value), at most 8."""
    _check_lang(meta)
    if not rows or len(rows) > 8:
        raise ValueError("stat_card takes 1 to 8 rows")
    plt = _plt()
    with plt.rc_context(_rc()):
        fig = _new_figure(plt)
        _header_footer(fig, title, subtitle, meta)
        cols = 2 if len(rows) > 4 else 1
        per_col = math.ceil(len(rows) / cols)
        top = 0.78 if subtitle else 0.84
        bottom = 0.11
        cell_h = (top - bottom) / per_col
        col_w = 0.92 / cols
        value_size = 46 if cols == 2 else 54
        if per_col >= 4:
            value_size = 40 if cols == 2 else 44
        for i, (label, value) in enumerate(rows):
            c, r = divmod(i, per_col)
            x = 0.04 + c * col_w
            y = top - r * cell_h
            rule_y = y - cell_h + 0.01
            fig.add_artist(plt_line(fig, (x, x + col_w - 0.03), (rule_y, rule_y)))
            fig.text(
                x,
                y - 0.015,
                "\n".join(textwrap.wrap(label, 34 if cols == 2 else 60)[:2]),
                fontsize=18,
                color=MUTED,
                va="top",
                ha="left",
            )
            color = DOWN if value[:1] == "-" else UP if value[:1] == "+" else ACCENT
            text = fig.text(
                x,
                y - 0.075,
                value,
                fontsize=value_size,
                fontweight="bold",
                color=color,
                va="top",
                ha="left",
            )
            # Long text values (a verdict, a name) shrink to stay inside their column.
            room = (col_w - 0.03) * fig.bbox.width
            width = text.get_window_extent(fig.canvas.get_renderer()).width
            if width > room:
                text.set_fontsize(max(18.0, value_size * room / width))
        return _png(plt, fig)
