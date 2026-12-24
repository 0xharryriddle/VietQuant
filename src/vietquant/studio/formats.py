"""Social image formats for VietQuant Studio: X (16:9, 4:5) and TikTok photo mode (9:16).

Takeaway-title frames (kicker, headline, subtitle, footer with source/date/sha/disclaimer) and
nine templates - cover, annotated line, ranked bars, table card, treemap, small multiples, quilt,
versus, closing - rendered with matplotlib (extra ``studio`` of vietquant-agents) in *pixel
coordinates*, so every canvas has an exact size and a safe zone (TikTok: nothing in the bottom
25 % or the right 12 %).
Output is deterministic: PNG without metadata, or JPEG via Pillow (quality 92, no EXIF).

Helpers shared with :mod:`vietquant.studio.charts` (tick formatting, date axis, palette) are
imported from there; its public behaviour is untouched.
"""

from __future__ import annotations

import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from vietquant.studio.charts import (
    ACCENT,
    DOWN,
    GRID,
    HIGHLIGHT,
    INK,
    MUTED,
    UP,
    _date_axis,
    _label_decimals,
    _pad_limits,
    _plt,
    _rc,
    _value_formatter,
    source_text,
)
from vietquant.studio.facts import KINDS, format_value
from vietquant.studio.textcheck import DISCLAIMER

__all__ = [
    "PORTRAIT",
    "STORY",
    "X_WIDE",
    "Annotation",
    "Canvas",
    "Column",
    "Frame",
    "Panel",
    "Tile",
    "annotated_line",
    "closing",
    "cover",
    "quilt",
    "ranked_bars",
    "small_multiples",
    "squarify",
    "table_card",
    "treemap",
    "versus",
]

_DPI = 100
_PT = 72 / _DPI  # one pixel in points
_LINE = 1.2  # line height / font size
_PURPLE = "#7C3AED"  # ceiling (tran)
_CYAN = "#06B6D4"  # floor (san)
_AMBER = "#F5B83D"  # unchanged (reference)
_CARD = "#F3F4F6"
_LANGS = ("vi", "en")
_FMTS = ("png", "jpeg")
_MAX_TILES = 400
_MAX_PANELS = 12
_MAX_GRID = 40
_STR = {
    "vi": {"source": "Nguồn", "ceiling": "Trần", "floor": "Sàn", "method": "Phương pháp"},
    "en": {"source": "Source", "ceiling": "Limit up", "floor": "Limit down", "method": "Method"},
}

# --------------------------------------------------------------------------- public types


@dataclass(frozen=True)
class Canvas:
    """Pixel size plus the safe zone (fractions of the size, y measured from the top)."""

    name: str
    width: int
    height: int
    safe_left: float = 0.06
    safe_right: float = 0.94
    safe_top: float = 0.04
    safe_bottom: float = 0.96


X_WIDE = Canvas("x", 1600, 900)
PORTRAIT = Canvas("portrait", 1080, 1350)
STORY = Canvas(
    "story", 1080, 1920, safe_left=0.07, safe_right=0.86, safe_top=0.08, safe_bottom=0.74
)


@dataclass(frozen=True)
class Frame:
    """Text around every template."""

    lang: str
    as_of: date
    source: str
    data_sha256: str = ""
    brand: str = "VietQuant"
    kicker: str = ""
    title: str = ""
    subtitle: str = ""
    note: str = ""
    page: str = ""


@dataclass(frozen=True)
class Annotation:
    when: date
    text: str
    value: float | None = None


@dataclass(frozen=True)
class Tile:
    label: str
    size: float
    value: float
    group: str = ""
    state: str = ""  # "ceiling" | "floor" | ""


@dataclass(frozen=True)
class Column:
    name: str
    kind: str = "text"  # text | pct | number | int | vnd | date
    heat: bool = False
    decimals: int | None = None  # pct/number/vnd cells; None -> 1 / 2 / 1


@dataclass(frozen=True)
class Panel:
    title: str
    points: Sequence[tuple[date, float]]
    highlight: bool = False


# --------------------------------------------------------------------------- validation


def _check_frame(frame: Frame) -> None:
    if frame.lang not in _LANGS:
        raise ValueError(f"unsupported language {frame.lang!r}; use 'vi' or 'en'")


def _check_fmt(fmt: str) -> None:
    if fmt not in _FMTS:
        raise ValueError(f"unsupported image format {fmt!r}; use 'png' or 'jpeg'")


def _check_canvas(canvas: Canvas) -> None:
    if canvas.width < 200 or canvas.height < 200:
        raise ValueError("canvas too small")
    if not (0 <= canvas.safe_left < canvas.safe_right <= 1):
        raise ValueError("invalid horizontal safe zone")
    if not (0 <= canvas.safe_top < canvas.safe_bottom <= 1):
        raise ValueError("invalid vertical safe zone")


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"unknown value kind {kind!r}; use one of {KINDS}")


def _finite(value: object, what: str) -> float:
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what} is not a number: {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{what} is not finite")
    return out


def _lerp(c0: str, c1: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    a = [int(c0[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(c1[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b, strict=True))


def _luma(colour: str) -> float:
    r, g, b = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255


def _on(colour: str) -> str:
    return INK if _luma(colour) > 0.62 else "#FFFFFF"


def _diverge(t: float) -> str:
    """Neutral grey at 0 to green (positive) / red (negative) at |t| = 1."""
    t = max(-1.0, min(1.0, t))
    base = "#E5E7EB"
    return _lerp(base, "#059669" if t >= 0 else "#DC2626", abs(t))


# --------------------------------------------------------------------------- styles


@dataclass(frozen=True)
class _Style:
    kicker: int
    title: int
    sub: int
    foot: int
    body: int
    tick: int
    lw_main: float
    lw_ctx: float


def _style(canvas: Canvas) -> _Style:
    w, h = canvas.width, canvas.height
    if w >= h:
        return _Style(22, 46, 24, 18, 24, 20, 3.4, 1.8)
    if h >= 1.5 * w:
        return _Style(30, 66, 30, 22, 30, 26, 4.4, 2.2)
    return _Style(26, 54, 28, 20, 28, 24, 4.0, 2.0)


# --------------------------------------------------------------------------- page


class _Page:
    """A figure with a full-canvas overlay axes in pixel coordinates (y from the top)."""

    def __init__(self, frame: Frame, canvas: Canvas, fmt: str) -> None:
        _check_frame(frame)
        _check_fmt(fmt)
        _check_canvas(canvas)
        self.frame, self.canvas, self.fmt = frame, canvas, fmt
        self.st = _style(canvas)
        self.W, self.H = canvas.width, canvas.height
        self.L = canvas.safe_left * self.W
        self.R = canvas.safe_right * self.W
        self.T = canvas.safe_top * self.H
        self.B = canvas.safe_bottom * self.H
        self._cache: dict[tuple[str, float, str], float] = {}
        self._ctx: Any = None

    # context ---------------------------------------------------------------
    def __enter__(self) -> _Page:
        self.plt = _plt()
        self._ctx = self.plt.rc_context(_rc())
        self._ctx.__enter__()
        self.fig = self.plt.figure(figsize=(self.W / _DPI, self.H / _DPI), dpi=_DPI)
        self.ov = self.fig.add_axes((0, 0, 1, 1), zorder=5)
        self.ov.set_xlim(0, self.W)
        self.ov.set_ylim(self.H, 0)
        self.ov.axis("off")
        self.renderer = self.fig.canvas.get_renderer()
        return self

    def __exit__(self, *exc: object) -> None:
        self.plt.close(self.fig)
        self._ctx.__exit__(*exc)

    # primitives ------------------------------------------------------------
    def measure(self, s: str, px: float, weight: str = "normal") -> float:
        key = (s, round(px, 2), weight)
        hit = self._cache.get(key)
        if hit is None:
            from matplotlib.font_manager import FontProperties

            prop = FontProperties(family="DejaVu Sans", weight=weight, size=px * _PT)
            hit = float(self.renderer.get_text_width_height_descent(s, prop, False)[0])
            self._cache[key] = hit
        return hit

    def text(
        self,
        x: float,
        y: float,
        s: str,
        px: float,
        *,
        color: str = INK,
        weight: str = "normal",
        ha: str = "left",
        va: str = "top",
        zorder: float = 6,
    ) -> Any:
        return self.ov.text(
            x, y, s, fontsize=px * _PT, color=color, fontweight=weight, ha=ha, va=va, zorder=zorder
        )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fc: str,
        *,
        ec: str = "none",
        lw: float = 0,
        radius: float = 0,
        zorder: float = 2,
    ) -> None:
        from matplotlib.patches import FancyBboxPatch, Rectangle

        if radius > 0:
            r = min(radius, w / 2, h / 2)
            patch: Any = FancyBboxPatch(
                (x + r, y + r),
                max(w - 2 * r, 0),
                max(h - 2 * r, 0),
                boxstyle=f"round,pad={r},rounding_size={r}",
                fc=fc,
                ec=ec,
                lw=lw * _PT,
                zorder=zorder,
            )
        else:
            patch = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw * _PT, zorder=zorder)
        self.ov.add_patch(patch)

    def line(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: str = GRID,
        px: float = 2,
        *,
        dashed: bool = False,
        zorder: float = 3,
    ) -> None:
        self.ov.plot(
            [x0, x1],
            [y0, y1],
            color=color,
            lw=px * _PT,
            ls="--" if dashed else "-",
            solid_capstyle="butt",
            zorder=zorder,
        )

    # text fitting ----------------------------------------------------------
    def ellipsize(self, s: str, px: float, weight: str, maxw: float) -> str:
        if self.measure(s, px, weight) <= maxw:
            return s
        lo, hi = 0, len(s)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.measure(s[:mid].rstrip() + "…", px, weight) <= maxw:
                lo = mid
            else:
                hi = mid - 1
        return s[:lo].rstrip() + "…"

    def wrap(
        self, s: str, px: float, weight: str, maxw: float, *, force: bool = False
    ) -> list[str] | None:
        out: list[str] = []
        for para in s.split("\n"):
            words = para.split()
            cur = ""
            for word in words:
                if self.measure(word, px, weight) > maxw:
                    if not force:
                        return None
                    if cur:
                        out.append(cur)
                        cur = ""
                    chunk = ""
                    for ch in word:
                        if self.measure(chunk + ch, px, weight) > maxw and chunk:
                            out.append(chunk)
                            chunk = ""
                        chunk += ch
                    cur = chunk
                    continue
                trial = f"{cur} {word}" if cur else word
                if self.measure(trial, px, weight) <= maxw:
                    cur = trial
                else:
                    out.append(cur)
                    cur = word
            out.append(cur)
        return out

    def fit(
        self,
        s: str,
        max_px: float,
        min_px: float,
        maxw: float,
        max_lines: int,
        weight: str = "bold",
    ) -> tuple[list[str], float]:
        px = float(max_px)
        while True:
            lines = self.wrap(s, px, weight, maxw)
            if lines is not None and len(lines) <= max_lines:
                return lines, px
            if px <= min_px:
                break
            px = max(float(min_px), px * 0.93)
        lines = self.wrap(s, px, weight, maxw, force=True) or [""]
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            lines[-1] = self.ellipsize(lines[-1] + "…", px, weight, maxw)
        return lines, px

    def block(
        self,
        lines: Sequence[str],
        x: float,
        y: float,
        px: float,
        *,
        color: str = INK,
        weight: str = "normal",
        ha: str = "left",
        gap: float = _LINE,
        zorder: float = 6,
    ) -> float:
        """Draw lines top-down from ``y``; returns the y below the block."""
        for ln in lines:
            self.text(x, y, ln, px, color=color, weight=weight, ha=ha, zorder=zorder)
            y += px * gap
        return y

    # frame -----------------------------------------------------------------
    def footer(self, *, disclaimer: bool = True) -> float:
        """Draw note + footer above ``safe_bottom``; returns the y of the footer top."""
        f, st = self.frame, self.st
        width = self.R - self.L
        left_parts = [f.brand, format_value(f.as_of, "date", f.lang)]
        if f.source:
            left_parts.append(f"{_STR[f.lang]['source']}: {source_text(f.source, f.lang)}")
        if f.data_sha256:
            left_parts.append(f.data_sha256[:8])
        left = " · ".join(p for p in left_parts if p)
        disc = DISCLAIMER[f.lang] if disclaimer else ""
        one_line = (
            not disc or self.measure(left, st.foot) + 40 + self.measure(disc, st.foot) <= width
        )
        fy = st.foot * _LINE
        if one_line:
            height = fy
        else:
            disc_lines = self.wrap(disc, st.foot, "normal", width, force=True) or []
            height = fy * (1 + len(disc_lines))
        note_lines = (
            (self.wrap(f.note, st.foot * 1.1, "normal", width, force=True) or [])[:2]
            if f.note
            else []
        )
        note_h = len(note_lines) * st.foot * 1.1 * _LINE
        top = self.B - height
        self.line(self.L, top - 10, self.R, top - 10, GRID, 1.5)
        y = top
        if one_line:
            self.text(self.L, y, left, st.foot, color=MUTED)
            if disc:
                self.text(self.R, y, disc, st.foot, color=MUTED, ha="right")
        else:
            self.text(self.L, y, left, st.foot, color=MUTED)
            y += fy
            for ln in disc_lines:
                self.text(self.L, y, ln, st.foot, color=MUTED)
                y += fy
        if note_lines:
            self.block(note_lines, self.L, top - 18 - note_h, st.foot * 1.1, color=MUTED)
            top -= note_h + 8
        if self.canvas.safe_bottom < 0.9:
            self.text(
                self.L,
                self.B + 0.03 * self.H,
                self.frame.brand,
                st.foot,
                color="#D1D5DB",
                weight="bold",
            )
        return top - 22

    def header(self) -> float:
        """Kicker, page, takeaway title, subtitle; returns y of the content top."""
        f, st = self.frame, self.st
        width = self.R - self.L
        y = self.T
        if f.kicker:
            kw = width - (self.measure(f.page, st.kicker, "bold") + 20 if f.page else 0)
            self.text(
                self.L,
                y,
                self.ellipsize(f.kicker, st.kicker, "bold", kw),
                st.kicker,
                color=ACCENT,
                weight="bold",
            )
        if f.page:
            self.text(self.R, y, f.page, st.kicker, color=MUTED, weight="bold", ha="right")
        if f.kicker or f.page:
            y += st.kicker * 1.6
        if f.title:
            lines, px = self.fit(f.title, st.title, st.title * 0.78, width, 3)
            y = self.block(lines, self.L, y, px, weight="bold", gap=1.18)
            y += st.sub * 0.25
        if f.subtitle:
            lines, px = self.fit(f.subtitle, st.sub, st.sub * 0.85, width, 2, "normal")
            y = self.block(lines, self.L, y, px, color=MUTED, gap=1.25)
        return y + st.sub * 0.6

    def layout(self, *, disclaimer: bool = True) -> tuple[float, float, float, float]:
        y1 = self.footer(disclaimer=disclaimer)
        y0 = self.header()
        if y1 - y0 < 120:
            raise ValueError("canvas too small for the header and footer text")
        return self.L, y0, self.R, y1

    # output ----------------------------------------------------------------
    def finish(self) -> bytes:
        buf = io.BytesIO()
        if self.fmt == "png":
            self.fig.savefig(buf, format="png", dpi=_DPI, metadata={"Software": None})
            return buf.getvalue()
        from PIL import Image

        self.fig.canvas.draw()
        raw = bytes(self.fig.canvas.buffer_rgba())  # type: ignore[attr-defined]
        img = Image.frombuffer("RGBA", (self.W, self.H), raw, "raw", "RGBA", 0, 1).convert("RGB")
        if img.size != (self.W, self.H):  # pragma: no cover - defensive
            raise RuntimeError(f"rendered {img.size}, expected {(self.W, self.H)}")
        img.save(buf, format="JPEG", quality=92, optimize=False, progressive=False, subsampling=0)
        return buf.getvalue()


def _val(page: _Page, v: float, kind: str, *, signed: bool = False, decimals: int = 2) -> str:
    return format_value(v, kind, page.frame.lang, decimals=decimals, signed=signed)


# --------------------------------------------------------------------------- squarify


def _worst(row: Sequence[float], side: float) -> float:
    s = sum(row)
    lo = min(row)
    if s <= 0 or lo <= 0:
        return math.inf
    return max(side * side * max(row) / (s * s), s * s / (side * side * lo))


def squarify(
    sizes: Sequence[float], x: float, y: float, w: float, h: float
) -> list[tuple[float, float, float, float]]:
    """Squarified treemap (Bruls, Huizing, van Wijk). Rects (x, y, w, h) in input order.

    Areas are proportional to ``sizes`` and tile the rectangle exactly; sizes may be zero
    (empty tile) but not negative or non-finite.
    """
    vals = [_finite(s, "size") for s in sizes]
    if not vals:
        raise ValueError("sizes is empty")
    if any(v < 0 for v in vals):
        raise ValueError("sizes must be >= 0")
    total = sum(vals)
    if total <= 0:
        raise ValueError("sizes sum to zero")
    if not (w > 0 and h > 0):
        raise ValueError("rectangle must have positive width and height")
    order = sorted(range(len(vals)), key=lambda i: -vals[i])
    scale = w * h / total
    areas = [vals[i] * scale for i in order]
    placed: list[tuple[float, float, float, float]] = []
    cx, cy, cw, ch = x, y, w, h
    i = 0
    while i < len(areas):
        side = min(cw, ch)
        row = [areas[i]]
        j = i + 1
        while j < len(areas) and _worst([*row, areas[j]], side) <= _worst(row, side):
            row.append(areas[j])
            j += 1
        s = sum(row)
        if cw >= ch:
            colw = s / ch if ch > 0 else 0.0
            yy = cy
            for a in row:
                hh = a / colw if colw > 0 else 0.0
                placed.append((cx, yy, colw, hh))
                yy += hh
            cx += colw
            cw -= colw
        else:
            rowh = s / cw if cw > 0 else 0.0
            xx = cx
            for a in row:
                ww = a / rowh if rowh > 0 else 0.0
                placed.append((xx, cy, ww, rowh))
                xx += ww
            cy += rowh
            ch -= rowh
        i = j
    out: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 0.0)] * len(vals)
    for rect, idx in zip(placed, order, strict=True):
        out[idx] = rect
    return out


# --------------------------------------------------------------------------- cover


def cover(
    frame: Frame,
    *,
    big: str,
    big_caption: str = "",
    tone: str = "neutral",
    canvas: Canvas = STORY,
    fmt: str = "png",
) -> bytes:
    """Hook slide: kicker, huge number/phrase, caption, takeaway title as headline."""
    if not big.strip():
        raise ValueError("big is empty")
    if tone not in ("up", "down", "neutral"):
        raise ValueError(f"unknown tone {tone!r}; use up, down or neutral")
    with _Page(frame, canvas, fmt) as pg:
        st = pg.st
        width = pg.R - pg.L
        colour = {"up": UP, "down": DOWN, "neutral": INK}[tone]
        accent = {"up": UP, "down": DOWN, "neutral": ACCENT}[tone]
        pg.rect(0, 0, pg.W, max(10.0, pg.H * 0.008), accent, zorder=1)
        foot_top = pg.footer()
        y = pg.T
        if frame.kicker:
            pg.text(
                pg.L,
                y,
                pg.ellipsize(
                    frame.kicker,
                    st.kicker * 1.15,
                    "bold",
                    width - (pg.measure(frame.page, st.kicker, "bold") + 24 if frame.page else 0),
                ),
                st.kicker * 1.15,
                color=accent,
                weight="bold",
            )
            y += st.kicker * 1.15 * 1.7
        if frame.page:
            pg.text(pg.R, pg.T, frame.page, st.kicker, color=MUTED, weight="bold", ha="right")
        portrait = pg.H > pg.W
        if portrait:
            y = max(y, pg.H * 0.16)
        big_max = 300 if pg.H >= 1.5 * pg.W else 250 if portrait else 200
        lines, px = pg.fit(big, big_max, big_max * 0.35, width, 2)
        y = pg.block(lines, pg.L, y, px, color=colour, weight="bold", gap=1.08)
        if big_caption:
            cl, cpx = pg.fit(big_caption, st.sub * 1.15, st.sub * 0.9, width, 2, "normal")
            y = pg.block(cl, pg.L, y + st.sub * 0.2, cpx, color=MUTED, gap=1.25)
        y += st.sub * 0.6
        pg.rect(pg.L, y, min(width * 0.25, 220), 8, accent, zorder=2)
        y += 8 + st.sub * 1.0
        if frame.title:
            room = foot_top - y - (st.sub * 2.6 if frame.subtitle else 0)
            lines, px = pg.fit(frame.title, st.title * 1.12, st.title * 0.7, width, 3)
            while len(lines) * px * 1.18 > room and px > st.title * 0.5:
                px *= 0.93
                lines, px = pg.fit(frame.title, px, px * 0.9, width, 3)
            y = pg.block(lines, pg.L, y, px, weight="bold", gap=1.18)
        if frame.subtitle:
            sl, spx = pg.fit(frame.subtitle, st.sub, st.sub * 0.85, width, 2, "normal")
            pg.block(sl, pg.L, y + st.sub * 0.3, spx, color=MUTED, gap=1.25)
        return pg.finish()


# --------------------------------------------------------------------------- annotated line


def _spread(ys: Sequence[float], gap: float, lo: float, hi: float) -> list[float]:
    """Move centres apart to keep ``gap`` between neighbours inside [lo, hi]."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [min(max(ys[i], lo), hi) for i in order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    if pos and pos[-1] > hi:
        pos[-1] = hi
        for k in range(len(pos) - 2, -1, -1):
            pos[k] = min(pos[k], pos[k + 1] - gap)
    out = [0.0] * len(ys)
    for p, i in zip(pos, order, strict=True):
        out[i] = p
    return out


def _overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def annotated_line(
    frame: Frame,
    series: Mapping[str, Sequence[tuple[date, float]]],
    *,
    highlight: str,
    annotations: Sequence[Annotation] = (),
    value_kind: str = "number",
    shade: Sequence[tuple[date, date]] = (),
    hlines: Sequence[float] = (),
    canvas: Canvas = X_WIDE,
    fmt: str = "png",
) -> bytes:
    """Highlighted series vs grey context, direct end labels, callouts with leader lines."""
    _check_kind(value_kind)
    if not series:
        raise ValueError("series is empty")
    if highlight not in series:
        raise ValueError(f"highlight {highlight!r} is not in series")
    data: dict[str, list[tuple[date, float]]] = {}
    for name, pts in series.items():
        clean = sorted((d, _finite(v, f"{name} value")) for d, v in pts)
        if len(clean) < 2:
            raise ValueError(f"series {name!r} needs at least 2 points")
        data[name] = clean
    hl = [_finite(v, "hline") for v in hlines]
    with _Page(frame, canvas, fmt) as pg:
        import matplotlib.dates as mdates

        st = pg.st
        lang = frame.lang
        x0, y0, x1, y1 = pg.layout()
        lo = min(p[0][0] for p in data.values())
        hi = max(p[-1][0] for p in data.values())
        allv = [v for pts in data.values() for _, v in pts] + hl
        ylo, yhi = _pad_limits(min(allv), max(allv), 0.1)

        # direct labels: the highlight plus (when crowded) the extremes of the rest
        others = [n for n in data if n != highlight]
        others.sort(key=lambda n: data[n][-1][1])
        labelled = (
            [highlight, *others] if len(others) <= 5 else [highlight, *others[:2], *others[-2:]]
        )
        lab_px = st.body * 0.9
        label_txt: dict[str, tuple[str, str]] = {}
        for n in labelled:
            v = data[n][-1][1]
            label_txt[n] = (n, _val(pg, v, value_kind, signed=value_kind == "pct"))
        max_lab = (0.26 if pg.W >= pg.H else 0.36) * (x1 - x0)
        for n, (name, val) in list(label_txt.items()):
            label_txt[n] = (pg.ellipsize(name, lab_px, "bold", max_lab), val)
        labw = max(
            max(pg.measure(a, lab_px, "bold"), pg.measure(b, lab_px)) for a, b in label_txt.values()
        )
        palette_grey = ("#9CA3AF", "#6B7280", "#B8BEC8")
        colours = {highlight: ACCENT}
        for k, n in enumerate(others):
            colours[n] = palette_grey[k % len(palette_grey)]

        ax_bottom = y1 - st.tick * 1.9
        ax = pg.fig.add_axes((0, 0, 1, 1))
        ax.set_facecolor("none")
        for spine in ("top", "right", "left"):
            ax.spines[spine].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="both", labelsize=st.tick * _PT, length=0, pad=8)
        ax.grid(axis="y", color=GRID, linewidth=1.2)
        ax.set_axisbelow(True)
        for n in [*others, highlight]:
            xs = [d for d, _ in data[n]]
            ys = [v for _, v in data[n]]
            main = n == highlight
            ax.plot(
                xs,
                ys,
                color=colours[n],
                lw=st.lw_main if main else st.lw_ctx,
                zorder=4 if main else 2,
                solid_joinstyle="round",
            )
        for a, b in shade:
            ax.axvspan(a, b, color=HIGHLIGHT, alpha=0.16, lw=0, zorder=0)
        for v in hl:
            ax.axhline(v, color=MUTED, lw=1.4, ls="--", zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(ylo, yhi)
        ax.yaxis.set_major_formatter(_value_formatter(value_kind, lang))
        from matplotlib.ticker import MaxNLocator

        ax.yaxis.set_major_locator(MaxNLocator(5 if pg.H < pg.W * 1.2 else 6))
        _date_axis(ax, lo, hi, lang)
        ax.set_position((0.1, 0.1, 0.5, 0.5))
        pg.fig.canvas.draw()
        ytl = [t for t in ax.get_yticklabels() if t.get_text()]
        yw = max((t.get_window_extent(pg.renderer).width for t in ytl), default=0) + 12
        ax_l = x0 + yw
        ax_r = x1 - labw - 18
        ax.set_position(
            (ax_l / pg.W, 1 - ax_bottom / pg.H, (ax_r - ax_l) / pg.W, (ax_bottom - y0) / pg.H)
        )
        n_fit = max(2, int((ax_r - ax_l) / (pg.measure("03/2025", st.tick) * 1.3)))
        span_days = (hi - lo).days
        if span_days > 75:
            interval = next(
                (i for i in (1, 2, 3, 6, 12, 24, 60) if span_days / 30.4 / i <= n_fit), 120
            )
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=interval))
        else:
            ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=2, maxticks=n_fit))

        def to_px(d: date, v: float) -> tuple[float, float]:
            dx, dy = ax.transData.transform((mdates.date2num(d), v))
            return float(dx), pg.H - float(dy)

        # end labels
        ends = {n: to_px(*data[n][-1]) for n in labelled}
        gap = lab_px * _LINE * 2 + 6
        order = list(ends)
        centres = _spread([ends[n][1] for n in order], gap, y0 + gap / 2, ax_bottom - gap / 2)
        for n, cy in zip(order, centres, strict=True):
            ex, ey = ends[n]
            name, val = label_txt[n]
            main = n == highlight
            pg.ov.plot(
                [ex],
                [ey],
                marker="o",
                ms=(9 if main else 6) * _PT,
                color=colours[n],
                zorder=7,
                ls="",
            )
            lx = ax_r + 16
            if abs(cy - ey) > 4:
                pg.line(ex + 4, ey, lx - 3, cy, colours[n], 1.2, zorder=3)
            pg.text(lx, cy - lab_px * _LINE, name, lab_px, color=colours[n], weight="bold")
            pg.text(
                lx,
                cy,
                val,
                lab_px,
                color=INK if main else MUTED,
                weight="bold" if main else "normal",
            )

        # callouts
        hx = [(to_px(d, v)) for d, v in data[highlight]]
        samples: list[tuple[float, float]] = []
        for (ax0, ay0), (ax1, ay1) in zip(hx, hx[1:], strict=False):
            steps = max(1, int(abs(ax1 - ax0) // 6))
            samples.extend(
                (ax0 + (ax1 - ax0) * k / steps, ay0 + (ay1 - ay0) * k / steps)
                for k in range(steps + 1)
            )
        bounds = (ax_l, y0, ax_r, ax_bottom)
        placed: list[tuple[float, float, float, float]] = []
        cpx = st.body * 0.85
        s_unit = pg.W / 1600
        for ann in annotations:
            pts = data[highlight]
            value = ann.value
            if value is None:
                value = next((v for d, v in reversed(pts) if d <= ann.when), pts[0][1])
            if not ann.text.strip():
                raise ValueError("annotation text is empty")
            px_, py_ = to_px(ann.when, _finite(value, "annotation value"))
            if not (bounds[0] - 1 <= px_ <= bounds[2] + 1):
                raise ValueError(f"annotation date {ann.when} outside the series range")
            lines = pg.wrap(
                ann.text,
                cpx,
                "bold",
                min((0.34 if pg.W >= pg.H else 0.5) * (ax_r - ax_l), 380 * max(s_unit, 0.75)),
                force=True,
            ) or [""]
            bw = max(pg.measure(ln, cpx, "bold") for ln in lines) + 20
            bh = len(lines) * cpx * _LINE + 14
            best: tuple[float, tuple[float, float, float, float]] | None = None
            for dist in (36 * s_unit, 80 * s_unit, 130 * s_unit):
                for ux, uy in (
                    (0, -1),
                    (1, -1),
                    (-1, -1),
                    (1, 0),
                    (-1, 0),
                    (0, 1),
                    (1, 1),
                    (-1, 1),
                ):
                    bx = (
                        px_ - bw / 2
                        if ux == 0
                        else px_ + dist * ux
                        if ux > 0
                        else px_ + dist * ux - bw
                    )
                    by = (
                        py_ - bh / 2
                        if uy == 0
                        else py_ + dist * uy
                        if uy > 0
                        else py_ + dist * uy - bh
                    )
                    bx = min(max(bx, bounds[0] + 4), bounds[2] - bw - 4)
                    by = min(max(by, bounds[1] + 4), bounds[3] - bh - 4)
                    box = (bx, by, bx + bw, by + bh)
                    score = dist * 0.05
                    score += sum(_overlap(box, p) for p in placed) * 10
                    score += (
                        sum(
                            1
                            for sx, sy in samples
                            if box[0] - 6 <= sx <= box[2] + 6 and box[1] - 6 <= sy <= box[3] + 6
                        )
                        * 40
                    )
                    if box[0] - 8 <= px_ <= box[2] + 8 and box[1] - 8 <= py_ <= box[3] + 8:
                        score += 1e6
                    if best is None or score < best[0]:
                        best = (score, box)
            assert best is not None
            box = best[1]
            placed.append(box)
            nx = min(max(px_, box[0]), box[2])
            ny = min(max(py_, box[1]), box[3])
            pg.line(px_, py_, nx, ny, INK, 1.6, zorder=8)
            pg.ov.plot(
                [px_],
                [py_],
                marker="o",
                ms=10 * _PT,
                mfc="#FFFFFF",
                mec=INK,
                mew=2 * _PT,
                zorder=9,
                ls="",
            )
            pg.rect(box[0], box[1], bw, bh, "#FFFFFF", ec=INK, lw=1.4, radius=6, zorder=8)
            pg.block(lines, box[0] + 10, box[1] + 7, cpx, weight="bold", gap=_LINE, zorder=10)
        return pg.finish()


# --------------------------------------------------------------------------- ranked bars


def ranked_bars(
    frame: Frame,
    items: Sequence[tuple[str, float]],
    *,
    value_kind: str = "pct",
    signed_colors: bool = True,
    highlight: Sequence[str] = (),
    max_items: int = 20,
    decimals: int | None = None,
    canvas: Canvas = X_WIDE,
    fmt: str = "png",
) -> bytes:
    """Sorted horizontal bars, labels left, values at the bar end, diverging around zero."""
    _check_kind(value_kind)
    if not items:
        raise ValueError("items is empty")
    if max_items < 1:
        raise ValueError("max_items must be >= 1")
    rows = [(str(label), _finite(v, f"{label} value")) for label, v in items]
    if len(rows) > max_items:
        rows = sorted(rows, key=lambda r: -abs(r[1]))[:max_items]
    rows.sort(key=lambda r: -r[1])
    marked = set(highlight)
    with _Page(frame, canvas, fmt) as pg:
        st = pg.st
        x0, y0, x1, y1 = pg.layout()
        n = len(rows)
        row_h = min((y1 - y0) / n, st.body * 2.6)
        px = max(12.0, min(st.body, row_h * 0.55))
        label_w = min(
            max(pg.measure(r[0], px, "bold") for r in rows),
            (0.36 if pg.W >= pg.H else 0.55) * (x1 - x0),
        )
        values = [r[1] for r in rows]
        dec = _label_decimals(value_kind, values) if decimals is None else decimals
        signed = value_kind in ("pct", "pp") or min(values) < 0
        vtxt = [_val(pg, v, value_kind, signed=signed, decimals=dec) for v in values]
        valw = max(pg.measure(t, px, "bold") for t in vtxt) + 10
        vmin, vmax = min(0.0, min(values)), max(0.0, max(values))
        span = (vmax - vmin) or 1.0
        bx0 = x0 + label_w + 20 + (valw if vmin < 0 else 0)
        bx1 = x1 - (valw if vmax > 0 else 0)
        scale = (bx1 - bx0) / span
        zx = bx0 - vmin * scale
        bar_h = row_h * 0.66
        for i, ((label, v), t) in enumerate(zip(rows, vtxt, strict=True)):
            cy = y0 + row_h * (i + 0.5)
            on = label in marked
            if on:
                pg.rect(
                    x0 - 8,
                    cy - row_h / 2 + 2,
                    x1 - x0 + 16,
                    row_h - 4,
                    "#FEF3C7",
                    radius=6,
                    zorder=1,
                )
            if signed_colors:
                base = UP if v > 0 else DOWN if v < 0 else MUTED
                colour = base if (on or not marked) else _lerp(base, "#FFFFFF", 0.55)
            else:
                colour = ACCENT if (on or not marked) else "#B6BDC9"
            length = max(abs(v) * scale, 2.0)
            left = zx if v >= 0 else zx - length
            pg.rect(left, cy - bar_h / 2, length, bar_h, colour, zorder=2)
            pg.text(
                x0,
                cy,
                pg.ellipsize(label, px, "bold", label_w),
                px,
                weight="bold" if on else "normal",
                va="center",
            )
            if v >= 0:
                pg.text(zx + length + 8, cy, t, px, weight="bold", va="center")
            else:
                pg.text(zx - length - 8, cy, t, px, weight="bold", va="center", ha="right")
        pg.line(zx, y0, zx, y0 + row_h * n, MUTED, 1.5)
        return pg.finish()


# --------------------------------------------------------------------------- table card


def _cell(page: _Page, value: object, col: Column) -> str:
    kind = col.kind
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    if kind == "text":
        return str(value)
    if kind in ("pct", "number", "vnd"):
        default = {"pct": 1, "number": 2, "vnd": 1}[kind]
        dec = default if col.decimals is None else col.decimals
        return _val(page, float(value), kind, signed=kind == "pct", decimals=dec)  # type: ignore[arg-type]
    return format_value(value, kind, page.frame.lang)


def table_card(
    frame: Frame,
    columns: Sequence[Column],
    rows: Sequence[Sequence[object]],
    *,
    highlight_rows: Sequence[int] = (),
    max_rows: int = 18,
    canvas: Canvas = X_WIDE,
    fmt: str = "png",
) -> bytes:
    """Bilello-style table: heat-shaded numeric columns, zebra rows, bold highlighted rows."""
    if not columns:
        raise ValueError("columns is empty")
    if not rows:
        raise ValueError("rows is empty")
    if max_rows < 1:
        raise ValueError("max_rows must be >= 1")
    kinds = ("text", "pct", "number", "int", "vnd", "date")
    for c in columns:
        if c.kind not in kinds:
            raise ValueError(f"unknown column kind {c.kind!r}; use one of {kinds}")
    shown = [list(r) for r in rows[:max_rows]]
    for r in shown:
        if len(r) != len(columns):
            raise ValueError("row length does not match columns")
    with _Page(frame, canvas, fmt) as pg:
        st = pg.st
        x0, y0, x1, y1 = pg.layout()
        width = x1 - x0
        text_cells = [[_cell(pg, v, c) for v, c in zip(r, columns, strict=True)] for r in shown]
        heat: dict[int, float] = {}
        for j, c in enumerate(columns):
            if c.heat and c.kind in ("pct", "number"):
                nums = [
                    abs(float(v))
                    for r in shown
                    if isinstance(v := r[j], (int, float)) and math.isfinite(v)
                ]
                heat[j] = max(nums, default=0.0) or 1.0
        n = len(shown)
        row_h = min((y1 - y0) / (n + 1), st.body * 2.3)
        px = max(11.0, min(float(st.body), row_h * 0.5))
        pad = max(10.0, px * 0.55)
        size = px
        while True:
            widths = [
                max(
                    pg.measure(c.name, size, "bold"),
                    *(pg.measure(t[j], size, "bold") for t in text_cells),
                )
                + 2 * pad
                for j, c in enumerate(columns)
            ]
            if sum(widths) <= width or size <= max(11.0, px * 0.55):
                break
            size *= 0.94
        total = sum(widths)
        if total > width:
            widths = [w * width / total for w in widths]
        else:
            free = [j for j, c in enumerate(columns) if c.kind == "text"] or list(
                range(len(columns))
            )
            extra = (width - total) / len(free)
            for j in free:
                widths[j] += extra
        xs = [x0]
        for w in widths:
            xs.append(xs[-1] + w)
        top = y0
        pg.line(x0, top + row_h, x1, top + row_h, INK, 2.5)
        for j, c in enumerate(columns):
            name = pg.ellipsize(c.name, size, "bold", widths[j] - 2 * pad)
            if c.kind == "text":
                pg.text(
                    xs[j] + pad,
                    top + row_h / 2,
                    name,
                    size,
                    weight="bold",
                    color=MUTED,
                    va="center",
                )
            else:
                pg.text(
                    xs[j + 1] - pad,
                    top + row_h / 2,
                    name,
                    size,
                    weight="bold",
                    color=MUTED,
                    va="center",
                    ha="right",
                )
        marked = set(highlight_rows)
        for i, cells in enumerate(text_cells):
            ry = top + row_h * (i + 1)
            if i % 2 == 1:
                pg.rect(x0, ry, width, row_h, "#F7F8FA", zorder=1)
            bold = i in marked
            if bold:
                pg.rect(x0, ry, width, row_h, "#FEF3C7", zorder=1)
            for j, c in enumerate(columns):
                if j in heat and isinstance(shown[i][j], (int, float)):
                    t = float(shown[i][j]) / heat[j]  # type: ignore[arg-type]
                    pg.rect(
                        xs[j],
                        ry + 2,
                        widths[j],
                        row_h - 4,
                        _lerp("#FFFFFF", UP if t >= 0 else DOWN, 0.6 * min(1.0, abs(t)) + 0.05),
                        zorder=1,
                    )
                txt = pg.ellipsize(
                    cells[j], size, "bold" if bold else "normal", widths[j] - 2 * pad
                )
                if c.kind == "text":
                    pg.text(
                        xs[j] + pad,
                        ry + row_h / 2,
                        txt,
                        size,
                        weight="bold" if bold else "normal",
                        va="center",
                    )
                else:
                    pg.text(
                        xs[j + 1] - pad,
                        ry + row_h / 2,
                        txt,
                        size,
                        weight="bold" if bold else "normal",
                        va="center",
                        ha="right",
                    )
        pg.line(x0, top + row_h * (n + 1), x1, top + row_h * (n + 1), GRID, 2)
        return pg.finish()


# --------------------------------------------------------------------------- treemap


def _tile_colour(tile: Tile, cap: float) -> str:
    if tile.state == "ceiling":
        return _PURPLE
    if tile.state == "floor":
        return _CYAN
    if tile.value == 0:
        return _AMBER
    return _diverge(tile.value / cap)


def treemap(
    frame: Frame,
    tiles: Sequence[Tile],
    *,
    value_kind: str = "pct",
    canvas: Canvas = X_WIDE,
    fmt: str = "png",
) -> bytes:
    """Squarified treemap grouped by ``group``; diverging scale capped at +-7 % (pct)."""
    _check_kind(value_kind)
    if not tiles:
        raise ValueError("tiles is empty")
    if len(tiles) > _MAX_TILES:
        raise ValueError(f"too many tiles ({len(tiles)} > {_MAX_TILES})")
    clean: list[Tile] = []
    for t in tiles:
        size, value = _finite(t.size, f"{t.label} size"), _finite(t.value, f"{t.label} value")
        if size < 0:
            raise ValueError(f"{t.label} size is negative")
        if t.state not in ("", "ceiling", "floor"):
            raise ValueError(f"unknown tile state {t.state!r}")
        if size > 0:
            clean.append(Tile(t.label, size, value, t.group, t.state))
    if not clean:
        raise ValueError("all tile sizes are zero")
    cap = 0.07 if value_kind == "pct" else (max(abs(t.value) for t in clean) or 1.0)
    groups: dict[str, list[Tile]] = {}
    for t in clean:
        groups.setdefault(t.group, []).append(t)
    with _Page(frame, canvas, fmt) as pg:
        st = pg.st
        x0, y0, x1, y1 = pg.layout()
        leg_h = st.tick * 2.0
        y1 -= leg_h + 10
        gnames = list(groups)
        grects = squarify(
            [sum(t.size for t in groups[g]) for g in gnames], x0, y0, x1 - x0, y1 - y0
        )
        gpx = max(12.0, st.tick * 0.9)
        for g, (gx, gy, gw, gh) in zip(gnames, grects, strict=True):
            if gw < 4 or gh < 4:
                continue
            ix, iy, iw, ih = gx + 1.5, gy + 1.5, gw - 3, gh - 3
            head = 0.0
            if g:
                head = gpx * 1.5
                if ih < head * 3 or iw < 50:
                    head = 0.0
                else:
                    pg.rect(ix, iy, iw, ih, _CARD, zorder=1)
                    pg.text(
                        ix + 6,
                        iy + head / 2,
                        pg.ellipsize(g, gpx, "bold", iw - 12),
                        gpx,
                        color=MUTED,
                        weight="bold",
                        va="center",
                    )
            inner = (
                ix + (3 if head else 0),
                iy + head,
                iw - (6 if head else 0),
                ih - head - (3 if head else 0),
            )
            if inner[2] <= 2 or inner[3] <= 2:
                continue
            members = sorted(groups[g], key=lambda t: -t.size)
            rects = squarify([t.size for t in members], *inner)
            for t, (rx, ry, rw, rh) in zip(members, rects, strict=True):
                if rw < 1 or rh < 1:
                    continue
                fc = _tile_colour(t, cap)
                pg.rect(rx, ry, rw, rh, fc, ec="#FFFFFF", lw=2, zorder=3)
                fg = _on(fc)
                two = min(rw * 0.9 / (0.72 * max(len(t.label), 5)), rh * 0.34, 38.0)
                one = min(rw * 0.9 / (0.72 * max(len(t.label), 1)), rh * 0.6, 38.0)
                if two >= 11:
                    vt = _val(pg, t.value, value_kind, signed=True, decimals=1)
                    fs = min(two, rw * 0.92 / max(pg.measure(vt, 1.0, "bold"), 1e-6))
                    pg.text(
                        rx + rw / 2,
                        ry + rh / 2 - fs * 0.05,
                        t.label,
                        fs,
                        color=fg,
                        weight="bold",
                        ha="center",
                        va="bottom",
                        zorder=4,
                    )
                    pg.text(
                        rx + rw / 2,
                        ry + rh / 2 + fs * 0.05,
                        vt,
                        fs * 0.95,
                        color=fg,
                        ha="center",
                        va="top",
                        zorder=4,
                    )
                elif one >= 10:
                    pg.text(
                        rx + rw / 2,
                        ry + rh / 2,
                        t.label,
                        one,
                        color=fg,
                        weight="bold",
                        ha="center",
                        va="center",
                        zorder=4,
                    )
        # legend: gradient with end labels, plus ceiling / floor swatches
        ly = y1 + 10 + leg_h / 2
        lpx = st.tick
        s = _STR[frame.lang]
        neg_w = pg.measure(_val(pg, -cap, value_kind, signed=True, decimals=0), st.tick * 0.85)
        cursor = x0 + neg_w - 34
        steps = 15
        bar_w = min(260.0, (x1 - x0) * 0.3)
        for k in range(steps):
            pg.rect(
                cursor + bar_w * k / steps + 40,
                ly - lpx * 0.45,
                bar_w / steps + 0.6,
                lpx * 0.9,
                _diverge(-1 + 2 * k / (steps - 1)),
                zorder=3,
            )
        neg = _val(pg, -cap, value_kind, signed=True, decimals=0)
        pos = _val(pg, cap, value_kind, signed=True, decimals=0)
        pg.text(cursor + 34, ly, neg, lpx * 0.85, color=MUTED, va="center", ha="right")
        pg.text(cursor + 46 + bar_w, ly, pos, lpx * 0.85, color=MUTED, va="center")
        sx = cursor + 46 + bar_w + pg.measure(pos, lpx * 0.85) + 36
        for name, colour in ((s["ceiling"], _PURPLE), (s["floor"], _CYAN)):
            pg.rect(sx, ly - lpx * 0.45, lpx * 0.9, lpx * 0.9, colour, radius=3, zorder=3)
            pg.text(sx + lpx * 1.1, ly, name, lpx * 0.85, color=MUTED, va="center")
            sx += lpx * 1.1 + pg.measure(name, lpx * 0.85) + 28
        return pg.finish()


# --------------------------------------------------------------------------- small multiples


def small_multiples(
    frame: Frame,
    panels: Sequence[Panel],
    *,
    value_kind: str = "pct",
    shared_y: bool = True,
    columns: int | None = None,
    canvas: Canvas = X_WIDE,
    fmt: str = "png",
) -> bytes:
    """Grid of sparklines with titles and last-value labels (at most 12 panels)."""
    _check_kind(value_kind)
    if not panels:
        raise ValueError("panels is empty")
    if len(panels) > _MAX_PANELS:
        raise ValueError(f"too many panels ({len(panels)} > {_MAX_PANELS})")
    if columns is not None and columns < 1:
        raise ValueError("columns must be >= 1")
    data: list[list[tuple[date, float]]] = []
    for p in panels:
        pts = sorted((d, _finite(v, f"{p.title} value")) for d, v in p.points)
        if len(pts) < 2:
            raise ValueError(f"panel {p.title!r} needs at least 2 points")
        data.append(pts)
    n = len(panels)
    with _Page(frame, canvas, fmt) as pg:
        st = pg.st
        x0, y0, x1, y1 = pg.layout()
        wide = pg.W >= pg.H
        cols = columns or (min(n, 4 if n > 6 else 3) if wide else 2 if n > 1 else 1)
        cols = min(cols, n)
        rows_n = math.ceil(n / cols)
        gap = 18.0
        cw = (x1 - x0 - gap * (cols - 1)) / cols
        ch = (y1 - y0 - gap * (rows_n - 1)) / rows_n
        gl = min(v for pts in data for _, v in pts)
        gh = max(v for pts in data for _, v in pts)
        any_hl = any(p.highlight for p in panels)
        tpx = max(12.0, min(st.body * 0.9, ch * 0.16))
        for i, (p, pts) in enumerate(zip(panels, data, strict=True)):
            r, c = divmod(i, cols)
            cx, cy = x0 + c * (cw + gap), y0 + r * (ch + gap)
            pg.rect(cx, cy, cw, ch, "#F9FAFB", ec=GRID, lw=1.5, radius=8, zorder=1)
            hl = p.highlight or not any_hl
            colour = ACCENT if hl else "#94A3B8"
            last = _val(pg, pts[-1][1], value_kind, signed=value_kind == "pct", decimals=1)
            lw_ = pg.measure(last, tpx, "bold")
            pg.text(
                cx + cw - 12,
                cy + 10,
                last,
                tpx,
                color=colour if hl else MUTED,
                weight="bold",
                ha="right",
            )
            pg.text(
                cx + 12,
                cy + 10,
                pg.ellipsize(p.title, tpx, "bold", cw - 36 - lw_),
                tpx,
                color=INK if hl else MUTED,
                weight="bold",
            )
            top = cy + 10 + tpx * 1.5
            px0, px1, py0, py1 = cx + 14, cx + cw - 14, top, cy + ch - 12
            if py1 - py0 < 10:
                continue
            lo, hi = (gl, gh) if shared_y else (min(v for _, v in pts), max(v for _, v in pts))
            lo, hi = _pad_limits(lo, hi, 0.08)
            d0, d1 = pts[0][0].toordinal(), pts[-1][0].toordinal()
            span = max(d1 - d0, 1)

            def mx(
                d: date, d0: int = d0, span: int = span, px0: float = px0, px1: float = px1
            ) -> float:
                return px0 + (d.toordinal() - d0) / span * (px1 - px0)

            def my(
                v: float, lo: float = lo, hi: float = hi, py0: float = py0, py1: float = py1
            ) -> float:
                return py1 - (v - lo) / (hi - lo) * (py1 - py0)

            if lo < 0 < hi:
                pg.line(px0, my(0), px1, my(0), "#CBD5E1", 1.3, dashed=True, zorder=2)
            pg.ov.plot(
                [mx(d) for d, _ in pts],
                [my(v) for _, v in pts],
                color=colour,
                lw=(st.lw_main * 0.7 if hl else st.lw_ctx),
                zorder=4,
                solid_joinstyle="round",
            )
            pg.ov.plot(
                [mx(pts[-1][0])],
                [my(pts[-1][1])],
                marker="o",
                ms=8 * _PT,
                color=colour,
                zorder=5,
                ls="",
            )
        return pg.finish()


# --------------------------------------------------------------------------- quilt


def quilt(
    frame: Frame,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    values: Sequence[Sequence[float | None]],
    *,
    value_kind: str = "pct",
    decimals: int | None = None,
    canvas: Canvas = X_WIDE,
    fmt: str = "png",
) -> bytes:
    """Heatmap table (e.g. years x months); every cell labelled, ``None`` left blank."""
    _check_kind(value_kind)
    if not row_labels or not col_labels:
        raise ValueError("row_labels and col_labels must not be empty")
    if len(row_labels) > _MAX_GRID or len(col_labels) > _MAX_GRID:
        raise ValueError(f"too many rows/columns (max {_MAX_GRID})")
    if len(values) != len(row_labels) or any(len(r) != len(col_labels) for r in values):
        raise ValueError("values shape does not match the labels")
    grid = [[None if v is None else _finite(v, "cell value") for v in r] for r in values]
    flat = sorted(abs(v) for r in grid for v in r if v is not None)
    if not flat:
        raise ValueError("values has no data")
    cap = flat[min(len(flat) - 1, int(0.9 * len(flat)))] or flat[-1] or 1.0
    with _Page(frame, canvas, fmt) as pg:
        st = pg.st
        x0, y0, x1, y1 = pg.layout()
        nr, nc = len(row_labels), len(col_labels)
        lab_px = max(12.0, min(float(st.body), (y1 - y0) / (nr + 1) * 0.5))
        lab_w = max(pg.measure(s, lab_px, "bold") for s in row_labels) + 14
        cell_w = (x1 - x0 - lab_w) / nc
        cell_h = min((y1 - y0) / (nr + 1), st.body * 2.4)
        dec = 1 if decimals is None else decimals
        px = max(10.0, min(lab_px, cell_h * 0.5))

        def texts(d: int) -> list[list[str]]:
            return [
                [
                    ""
                    if v is None
                    else _val(pg, v, value_kind, signed=value_kind == "pct", decimals=d)
                    for v in r
                ]
                for r in grid
            ]

        tx = texts(dec)
        widest = max(pg.measure(t, 1.0, "bold") for r in tx for t in r) or 1.0
        px = min(px, cell_w * 0.92 / widest)
        if px < 12 and decimals is None:
            dec = 0
            tx = texts(0)
            widest = max(pg.measure(t, 1.0, "bold") for r in tx for t in r) or 1.0
            px = max(10.0, min(lab_px, cell_h * 0.5, cell_w * 0.92 / widest))
        # headers shrink to fit ("2023 (từ 03/01)" says which part of the year the total covers)
        for j, name in enumerate(col_labels):
            wide = pg.measure(name, 1.0, "bold")  # only a header too long for its cell shrinks
            head_px = max(10.0, min(px, (cell_w - 2) / wide)) if wide else px
            pg.text(
                x0 + lab_w + cell_w * (j + 0.5),
                y0 + cell_h / 2,
                pg.ellipsize(name, head_px, "bold", cell_w - 2),
                head_px,
                color=MUTED,
                weight="bold",
                ha="center",
                va="center",
            )
        for i, name in enumerate(row_labels):
            cy = y0 + cell_h * (i + 1)
            pg.text(x0, cy + cell_h / 2, name, lab_px, weight="bold", va="center")
            for j in range(nc):
                v = grid[i][j]
                if v is None:
                    continue
                cx = x0 + lab_w + cell_w * j
                fc = _diverge(v / cap)
                pg.rect(cx + 1, cy + 1, cell_w - 2, cell_h - 2, fc, zorder=2)
                pg.text(
                    cx + cell_w / 2,
                    cy + cell_h / 2,
                    tx[i][j],
                    px,
                    color=_on(fc),
                    weight="bold",
                    ha="center",
                    va="center",
                    zorder=4,
                )
        return pg.finish()


# --------------------------------------------------------------------------- versus


def versus(
    frame: Frame,
    *,
    left: tuple[str, str, str],
    right: tuple[str, str, str],
    verdict: str = "",
    canvas: Canvas = STORY,
    fmt: str = "png",
) -> bytes:
    """Split card (belief vs data) with a verdict banner."""
    for side in (left, right):
        if len(side) != 3 or not side[1].strip():
            raise ValueError("left/right need (label, big, caption) with a non-empty big text")
    with _Page(frame, canvas, fmt) as pg:
        st = pg.st
        x0, y0, x1, y1 = pg.layout()
        gap = 22.0
        ban_h = 0.0
        ban_lines: list[str] = []
        ban_px = float(st.body)
        if verdict:
            ban_lines, ban_px = pg.fit(verdict, st.body * 1.2, st.body * 0.85, (x1 - x0) - 48, 3)
            ban_h = len(ban_lines) * ban_px * 1.2 + 36
            y1b = y1 - ban_h - gap
        else:
            y1b = y1
        wide = pg.W >= pg.H
        if wide:
            cw = (x1 - x0 - gap) / 2
            boxes = [(x0, y0, cw, y1b - y0), (x0 + cw + gap, y0, cw, y1b - y0)]
        else:
            ch = (y1b - y0 - gap) / 2
            boxes = [(x0, y0, x1 - x0, ch), (x0, y0 + ch + gap, x1 - x0, ch)]
        fills = ("#EEF2FF", "#ECFDF5")
        accents = (ACCENT, "#047857")
        for (bx, by, bw, bh), (label, bigtxt, cap), fc, ac in zip(
            boxes, (left, right), fills, accents, strict=True
        ):
            pg.rect(bx, by, bw, bh, fc, radius=18, zorder=1)
            pad = 24.0
            inner = bw - 2 * pad
            pg.text(
                bx + pad,
                by + pad,
                pg.ellipsize(label, st.kicker * 1.1, "bold", inner),
                st.kicker * 1.1,
                color=ac,
                weight="bold",
            )
            cap_lines = (
                pg.fit(cap, st.body, st.body * 0.8, inner, 3, "normal") if cap else ([], 0.0)
            )
            cap_h = len(cap_lines[0]) * cap_lines[1] * 1.25 if cap else 0.0
            avail = bh - 2 * pad - st.kicker * 1.7 - cap_h
            lines, px = pg.fit(
                bigtxt,
                min(avail * 0.55, 130.0 * pg.W / 1080 * (1.0 if not wide else 1.2)),
                28.0,
                inner,
                2,
            )
            bh_text = len(lines) * px * 1.1
            ty = by + pad + st.kicker * 1.7 + max(0.0, (avail - bh_text) / 2)
            ty = pg.block(lines, bx + pad, ty, px, color=INK, weight="bold", gap=1.1)
            if cap:
                pg.block(cap_lines[0], bx + pad, ty + 6, cap_lines[1], color=MUTED, gap=1.25)
        # "VS" badge between the cards
        if wide:
            vx, vy = x0 + cw + gap / 2, (y0 + y1b) / 2
        else:
            vx, vy = (x0 + x1) / 2, y0 + (y1b - y0 - gap) / 2 + gap / 2
        r = st.kicker * 1.15
        pg.ov.plot([vx], [vy], marker="o", ms=2 * r * _PT, color=INK, zorder=7, ls="")
        pg.text(
            vx,
            vy,
            "VS",
            st.kicker * 0.85,
            color="#FFFFFF",
            weight="bold",
            ha="center",
            va="center",
            zorder=8,
        )
        if verdict:
            by = y1 - ban_h
            pg.rect(x0, by, x1 - x0, ban_h, INK, radius=14, zorder=2)
            pg.block(
                ban_lines,
                (x0 + x1) / 2,
                by + 18,
                ban_px,
                color="#FFFFFF",
                weight="bold",
                ha="center",
                gap=1.2,
            )
        return pg.finish()


# --------------------------------------------------------------------------- closing


def closing(
    frame: Frame,
    *,
    lines: Sequence[str],
    canvas: Canvas = STORY,
    fmt: str = "png",
) -> bytes:
    """Last slide: method bullets, source, big disclaimer, brand tag."""
    if not lines or not any(s.strip() for s in lines):
        raise ValueError("lines is empty")
    if len(lines) > 12:
        raise ValueError("too many lines (max 12)")
    with _Page(frame, canvas, fmt) as pg:
        st = pg.st
        x0, y0, x1, y1 = pg.layout(disclaimer=False)
        width = x1 - x0
        s = _STR[frame.lang]
        body = float(st.body)
        # bottom boxes: source + disclaimer
        box_px = body * 0.92
        src = f"{s['source']}: {source_text(frame.source, frame.lang)}" if frame.source else ""
        disc = DISCLAIMER[frame.lang]
        d_lines = pg.wrap(disc, box_px, "normal", width - 40, force=True) or []
        s_lines = pg.wrap(src, box_px, "bold", width - 40, force=True) if src else []
        box_h = (len(d_lines) + len(s_lines or [])) * box_px * 1.25 + 36 + (10 if s_lines else 0)
        pill_h = st.kicker * 2.0
        avail = y1 - y0 - box_h - pill_h - 30
        size = body * 1.08
        while True:
            wrapped: list[list[str]] = []
            for ln in lines:
                w = pg.wrap(ln, size, "normal", width - size * 1.3, force=True) or [""]
                wrapped.append(w)
            height = sum(len(w) * size * 1.25 + size * 0.5 for w in wrapped)
            if height <= avail or size <= body * 0.6:
                break
            size *= 0.94
        y = y0
        for w in wrapped:
            pg.text(x0, y, "•", size, color=ACCENT, weight="bold")
            y = pg.block(w, x0 + size * 1.3, y, size, gap=1.25) + size * 0.5
        by = y1 - box_h
        pg.rect(x0, by, width, box_h, _CARD, radius=14, zorder=1)
        ty = by + 18
        if s_lines:
            ty = pg.block(s_lines, x0 + 20, ty, box_px, weight="bold", gap=1.25) + 10
        pg.block(d_lines, x0 + 20, ty, box_px, color=MUTED, gap=1.25)
        tag = frame.brand
        tw = pg.measure(tag, st.kicker, "bold") + 40
        py = by - 14 - pill_h
        pg.rect(x0, py, tw, pill_h, ACCENT, radius=pill_h / 2, zorder=2)
        pg.text(
            x0 + tw / 2,
            py + pill_h / 2,
            tag,
            st.kicker,
            color="#FFFFFF",
            weight="bold",
            ha="center",
            va="center",
            zorder=4,
        )
        return pg.finish()
