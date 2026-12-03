"""Scene frames for VietQuant videos: one deterministic SVG document per scene and build step.

``render_scene_svg`` draws every scene kind of :data:`vietquant.video.storyboard.SCENE_KINDS`
for all four formats and both themes, on the 12/6-column grid inside the platform safe box and
with the type scale, colours and rules of ``docs/video-design.md``.  ``compose_scene`` returns the
same frame together with its text boxes and layout findings, which
:func:`vietquant.video.layout.layout_issues` audits.  ``scene_alt`` describes a scene in one
factual paragraph and ``cover_svg`` draws a thumbnail with the headline and the key figure.

Elements added at build step *n* carry ``data-build="n"`` so a player can reveal them in turn;
``build=k`` keeps the steps up to *k* and ``None`` draws the final frame.  Only ``rect``,
``line``, ``polyline``, ``polygon``, ``circle``, ``text`` and ``g`` are used (plus ``title`` and
``desc``), no gradients, filters, scripts or ``foreignObject``, so :func:`vietquant.viz.raster.
svg_to_png` can draw a fallback frame; it only has bitmap fonts, so use a browser or ffmpeg with
real fonts for the final render.  Output is byte-identical for equal inputs.

Honest limits: text width is estimated (see :mod:`vietquant.video.layout`), so a fallback font
that is wider than Be Vietnam Pro can wrap differently than planned.  Data a scene cannot draw
honestly raises :class:`~vietquant.video.storyboard.VideoError` naming the field; text that does
not fit is reported as an ``overflow`` issue and never clipped silently.
"""

from __future__ import annotations

import math
import re
import textwrap
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from typing import Any
from xml.sax.saxutils import escape

from vietquant.studio.facts import format_value
from vietquant.video import layout as lay
from vietquant.video.design import (
    FONT_MONO,
    FONT_SANS,
    LEADING,
    RADII,
    STROKES,
    Box,
    Canvas,
    blend,
    canvas,
    contrast,
    series_color,
    tokens,
)
from vietquant.video.storyboard import Issue, Scene, Storyboard, VideoError

__all__ = [
    "PLATE_OPACITY",
    "ScenePage",
    "caption_probe",
    "compose_scene",
    "cover_svg",
    "render_scene_svg",
    "scene_alt",
]

#: opacity of the burned-in caption plate (docs/video-design.md, Captions)
PLATE_OPACITY = 0.88

_MONTHS = {
    "en": ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
    "vi": tuple(f"Th{i}" for i in range(1, 13)),
}
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
_MINUS = re.compile(r"(?<![\w.,])-(?=\d)")
_ARROWS = "\u25b2\u25bc"
_HEAT_STEPS = ((0.15, 0.0), (0.4, 0.2), (0.7, 0.4), (1.01, 1.0))
_UP = "up"
_DOWN = "down"
_FLAT = "flat"


# --------------------------------------------------------------------------- small helpers


def _n(value: float) -> str:
    """Coordinate text: at most two decimals, never NaN, infinity or ``-0``."""
    if not math.isfinite(value):
        raise VideoError(f"layout produced a non-finite coordinate ({value})")
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _clean(text: Any) -> str:
    out = unicodedata.normalize("NFC", str(text))
    out = _CTRL.sub("", out).replace("\r", "")
    return _MINUS.sub("\u2212", out)


def _attr(text: str) -> str:
    return escape(text, {'"': "&quot;"})


def _short_date(day: date, lang: str, ref: date) -> str:
    if lang == "vi":
        base = f"{day.day:02d}/{day.month:02d}"
        return base if day.year == ref.year else f"{base}/{day.year}"
    base = f"{day.day} {_MONTHS['en'][day.month - 1]}"
    return base if day.year == ref.year else f"{base} {day.year}"


def _parse_day(value: Any, where: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        if len(text) > 10 and text[10] in "T ":
            text = text[:10]
        try:
            return date.fromisoformat(text)
        except ValueError:
            pass
    raise VideoError(f"{where}: {value!r} is not an ISO date such as 2026-12-03")


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise VideoError(f"{where}: expected an object")
    return value


def _sequence(value: Any, where: str, lo: int, hi: int) -> list[Any]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise VideoError(f"{where}: expected a list")
    if not lo <= len(value) <= hi:
        raise VideoError(f"{where}: expected {lo} to {hi} entries, got {len(value)}")
    return list(value)


def _string(value: Any, where: str, *, empty: bool = False) -> str:
    if not isinstance(value, str):
        raise VideoError(f"{where}: expected text, got {type(value).__name__}")
    if not empty and not value.strip():
        raise VideoError(f"{where}: must not be empty")
    return value


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise VideoError(f"{where}: expected a finite number, got {value!r}")
    return float(value)


def _nice_step(span: float, target: int) -> float:
    raw = span / max(target, 1)
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw - 1e-12:
            return m * mag
    return 10 * mag  # pragma: no cover


def _nice_ticks(lo: float, hi: float, target: int) -> list[float]:
    if hi - lo < 1e-12:
        pad = abs(lo) * 0.05 or 1.0
        lo, hi = lo - pad, hi + pad
    step = _nice_step(hi - lo, target)
    first = math.floor(lo / step + 1e-9)
    last = math.ceil(hi / step - 1e-9)
    return [round(i * step, 10) for i in range(first, last + 1)]


def _decimals(step: float) -> int:
    d = 0
    while d < 6 and abs(step * 10**d - round(step * 10**d)) > 1e-7:
        d += 1
    return d


def _spread_tops(
    centers: Sequence[float], heights: Sequence[float], lo: float, hi: float, gap: float
) -> list[float]:
    """Top positions of boxes near ``centers`` pushed apart by ``gap`` and kept below ``hi``."""
    order = sorted(range(len(centers)), key=lambda i: (centers[i], i))
    tops = [0.0] * len(centers)
    prev = lo - gap
    for i in order:
        tops[i] = max(centers[i] - heights[i] / 2, prev + gap)
        prev = tops[i] + heights[i]
    limit = hi
    for i in reversed(order):
        tops[i] = min(tops[i], limit - heights[i])
        limit = tops[i] - gap
    return tops


# --------------------------------------------------------------------------- the page


@dataclass(frozen=True)
class ScenePage:
    """A composed frame: the SVG text, its text boxes and the layout findings."""

    svg: str
    runs: tuple[lay.TextRun, ...]
    issues: tuple[Issue, ...]
    canvas: Canvas
    scene: Scene


@dataclass
class _Page:
    sb: Storyboard
    scene: Scene
    build: int | None = None
    caption_zone: bool = True
    items: list[tuple[int, str]] = field(default_factory=list)
    runs: list[lay.TextRun] = field(default_factory=list)
    issues: list[Issue] = field(default_factory=list)
    _dry: bool = False
    _ymax: float = 0.0

    def __post_init__(self) -> None:
        self.cv = canvas(self.sb.format, self.sb.platform)
        self.tk = tokens(self.sb.theme)
        self.lang = self.sb.lang
        self.narrow = self.cv.family == "narrow"
        self.box = self.cv.safe

    # -- vocabulary

    def t(self, vi: str, en: str) -> str:
        return vi if self.lang == "vi" else en

    def c(self, name: str) -> str:
        return self.tk.get(name, name)

    def where(self, path: str = "") -> str:
        return f"scene {self.scene.id}.data{('.' + path) if path else ''}"

    def fmt(self, value: Any, kind: str = "number", decimals: int = 2, signed: bool = False) -> str:
        return format_value(value, kind, self.lang, decimals=decimals, signed=signed)

    # -- builds

    def lv(self, level: int) -> int:
        return min(max(level, 1), self.scene.builds)

    def spread(self, i: int, n: int) -> int:
        """Build step of item ``i`` of ``n`` spread across the scene's builds."""
        return min(self.scene.builds, i * self.scene.builds // max(n, 1) + 1)

    def visible(self, level: int) -> bool:
        return self.build is None or level <= self.build

    def emit(self, level: int, svg: str) -> None:
        level = self.lv(level)
        if not self._dry and self.visible(level):
            self.items.append((level, svg))

    def _t(self, y: float) -> None:
        if not self._dry and y > self._ymax:
            self._ymax = y

    def dry(self, fn: Callable[[], Any]) -> Any:
        """Run ``fn`` with all drawing and findings suppressed (to measure heights)."""
        saved, self._dry = self._dry, True
        try:
            return fn()
        finally:
            self._dry = saved

    def issue(self, code: str, message: str, fix: str, severity: str = "error") -> None:
        if not self._dry:
            self.issues.append(Issue(code, severity, message, fix, self.scene.id))

    # -- fonts

    def sz(self, role: str, step: int = 0) -> int:
        return self.cv.size(role, step)

    def lh(self, role: str, size: float) -> float:
        return size * LEADING[role]

    # -- drawing primitives

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        *,
        level: int = 1,
        rx: float = 0,
        opacity: float | None = None,
        stroke: str | None = None,
        sw: float = 0,
    ) -> None:
        if w <= 0 or h <= 0:
            return
        self._t(y + h)
        parts = [f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}"']
        if rx:
            parts.append(f' rx="{_n(rx)}"')
        parts.append(f' fill="{self.c(fill)}"')
        if opacity is not None:
            parts.append(f' fill-opacity="{_n(opacity)}"')
        if stroke:
            parts.append(f' stroke="{self.c(stroke)}" stroke-width="{_n(sw)}"')
        parts.append("/>")
        self.emit(level, "".join(parts))

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        stroke: str,
        sw: float,
        *,
        level: int = 1,
        dash: str | None = None,
        cap: bool = False,
    ) -> None:
        self._t(max(y1, y2))
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        extra += ' stroke-linecap="round"' if cap else ""
        self.emit(
            level,
            f'<line x1="{_n(x1)}" y1="{_n(y1)}" x2="{_n(x2)}" y2="{_n(y2)}" '
            f'stroke="{self.c(stroke)}" stroke-width="{_n(sw)}"{extra}/>',
        )

    def polyline(
        self,
        pts: Sequence[tuple[float, float]],
        stroke: str,
        sw: float,
        *,
        level: int = 1,
        dash: str | None = None,
    ) -> None:
        if len(pts) < 2:
            return
        self._t(max(y for _, y in pts))
        coords = " ".join(f"{_n(x)},{_n(y)}" for x, y in pts)
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.emit(
            level,
            f'<polyline points="{coords}" fill="none" stroke="{self.c(stroke)}" '
            f'stroke-width="{_n(sw)}" stroke-linejoin="round" stroke-linecap="round"{extra}/>',
        )

    def polygon(
        self,
        pts: Sequence[tuple[float, float]],
        fill: str,
        *,
        level: int = 1,
        opacity: float | None = None,
    ) -> None:
        self._t(max(y for _, y in pts))
        coords = " ".join(f"{_n(x)},{_n(y)}" for x, y in pts)
        op = f' fill-opacity="{_n(opacity)}"' if opacity is not None else ""
        self.emit(level, f'<polygon points="{coords}" fill="{self.c(fill)}"{op}/>')

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        fill: str,
        *,
        level: int = 1,
        stroke: str | None = None,
        sw: float = 0,
    ) -> None:
        self._t(cy + r + sw)
        extra = f' stroke="{self.c(stroke)}" stroke-width="{_n(sw)}"' if stroke else ""
        self.emit(
            level, f'<circle cx="{_n(cx)}" cy="{_n(cy)}" r="{_n(r)}" fill="{self.c(fill)}"{extra}/>'
        )

    def triangle(
        self, cx: float, cy: float, s: float, direction: str, fill: str, *, level: int = 1
    ) -> None:
        """Direction glyph drawn as a polygon: up, down or a flat bar."""
        if direction == _UP:
            pts = [
                (cx, cy - 0.55 * s),
                (cx - 0.5 * s, cy + 0.45 * s),
                (cx + 0.5 * s, cy + 0.45 * s),
            ]
        elif direction == _DOWN:
            pts = [
                (cx, cy + 0.55 * s),
                (cx - 0.5 * s, cy - 0.45 * s),
                (cx + 0.5 * s, cy - 0.45 * s),
            ]
        else:
            self.rect(cx - 0.5 * s, cy - 0.09 * s, s, 0.18 * s, fill, level=level)
            return
        self.polygon(pts, fill, level=level)

    def text(
        self,
        x: float,
        y: float,
        s: Any,
        *,
        size: float,
        fill: str = "text",
        bg: str = "bg",
        role: str = "body",
        weight: int = 400,
        anchor: str = "start",
        mono: bool = False,
        level: int = 1,
        limit: float | None = None,
        words: bool = True,
    ) -> float:
        """Draw one line with its baseline at ``y``; returns its estimated width."""
        s = _clean(s)
        if not s.strip():
            return 0.0
        level = self.lv(level)
        width = lay.measure(s, size, weight=weight, mono=mono)
        if self._dry or not self.visible(level):
            return width
        self._t(y + lay.DESCENT * size)
        fg, back = self.c(fill), self.c(bg)
        self.runs.append(
            lay.TextRun(
                scene=self.scene.id,
                text=s,
                x=x,
                y=y,
                size=size,
                weight=weight,
                anchor=anchor,
                mono=mono,
                fg=fg,
                bg=back,
                role=role,
                width=width,
                limit=limit,
                words=words,
                level=level,
            )
        )
        parts = [f'<text x="{_n(x)}" y="{_n(y)}" font-size="{_n(size)}"']
        if weight != 400:
            parts.append(f' font-weight="{weight}"')
        if anchor != "start":
            parts.append(f' text-anchor="{anchor}"')
        if mono:
            parts.append(f' font-family="{_attr(FONT_MONO)}"')
        parts.append(f' fill="{fg}">{escape(s)}</text>')
        self.items.append((level, "".join(parts)))
        return width

    def baseline(self, top: float, size: float, lead: float) -> float:
        """Baseline of a line whose line box of height ``lead * size`` starts at ``top``."""
        return top + (lead * size - 1.1 * size) / 2 + lay.ASCENT * size

    def one(
        self,
        x: float,
        top: float,
        s: Any,
        *,
        size: float,
        role: str,
        lead: float | None = None,
        **kw: Any,
    ) -> tuple[float, float]:
        """Draw one line in a line box starting at ``top``; returns (bottom, width)."""
        lead = LEADING[role] if lead is None else lead
        width = self.text(x, self.baseline(top, size, lead), s, size=size, role=role, **kw)
        return top + lead * size, width

    def fit_height(
        self,
        text: Any,
        width: float,
        role: str,
        height: float,
        *,
        max_lines: int,
        weight: int = 400,
        balance: bool = False,
        steps: Sequence[int] | None = None,
    ) -> lay.TextFit:
        """Largest size of ``role`` whose wrapped text fits ``width`` and ``height``."""
        text = _clean(text)
        sizes = list(steps) if steps else list(self.cv.sizes(role))
        for size in sizes:
            fit = lay.fit_text(
                text, width, [size], max_lines=max_lines, weight=weight, balance=balance
            )
            if not fit.overflow and len(fit.lines) * size * LEADING[role] <= height:
                return fit
        self.issue(
            "overflow",
            f"{role} text does not fit {width:.0f}px by {height:.0f}px at {sizes[-1]}px: "
            f"'{text[:60]}'",
            "shorten the text or split the scene",
        )
        return lay.fit_text(
            text, width, [sizes[-1]], max_lines=max_lines, weight=weight, balance=balance
        )

    def fit(
        self,
        text: Any,
        width: float,
        role: str,
        max_lines: int,
        *,
        weight: int = 400,
        balance: bool = False,
        mono: bool = False,
        steps: Sequence[int] | None = None,
    ) -> lay.TextFit:
        text = _clean(text)
        sizes = list(steps) if steps else list(self.cv.sizes(role))
        fit = lay.fit_text(
            text, width, sizes, max_lines=max_lines, weight=weight, mono=mono, balance=balance
        )
        if fit.overflow:
            self.issue(
                "overflow",
                f"{role} text does not fit {width:.0f}px in {max_lines} line(s) at "
                f"{fit.size}px: '{text[:60]}'",
                "shorten the text to a headline-length sentence or split the scene",
            )
        return fit

    def block(
        self,
        fit: lay.TextFit,
        x: float,
        top: float,
        *,
        role: str,
        fill: str = "text",
        bg: str = "bg",
        weight: int = 400,
        anchor: str = "start",
        mono: bool = False,
        level: int = 1,
        limit: float | None = None,
        lead: float | None = None,
    ) -> float:
        lead = LEADING[role] if lead is None else lead
        for i, line in enumerate(fit.lines):
            self.text(
                x,
                self.baseline(top + i * lead * fit.size, fit.size, lead),
                line,
                size=fit.size,
                fill=fill,
                bg=bg,
                role=role,
                weight=weight,
                anchor=anchor,
                mono=mono,
                level=level,
                limit=limit,
            )
        return top + len(fit.lines) * lead * fit.size

    # -- shared pieces

    def display_text(self, item: Mapping[str, Any], key: str, where: str) -> str:
        """Display string of a figure value: the fact it names, a string, or a number."""
        if key == "value" and "fact" in item:
            fact = self.sb.fact(_string(item["fact"], f"{where}.fact"))
            return self.fmt(fact.value, fact.kind, fact.decimals)
        if key not in item:
            raise VideoError(f"{where}: missing {key!r}")
        value = item[key]
        if isinstance(value, str):
            return value
        return self.fmt(_number(value, f"{where}.{key}"), "number", 2, signed=key == "delta")

    def direction(self, item: Mapping[str, Any], delta: str, where: str) -> str:
        given = item.get("direction")
        if given is not None:
            if given not in (_UP, _DOWN, _FLAT):
                raise VideoError(f"{where}.direction: {given!r} is not one of up, down, flat")
            return str(given)
        return _direction_of(delta)


def _direction_of(text: str) -> str:
    s = text.strip()
    if s[:1] in ("+", "\u25b2"):
        return _UP
    if s[:1] in ("-", "\u2212", "\u25bc"):
        return _DOWN
    return _FLAT


def _dir_color(direction: str) -> str:
    return {_UP: "up", _DOWN: "down"}.get(direction, "text_3")


def _strip_arrows(text: str) -> str:
    return text.lstrip(_ARROWS + " ")


# --------------------------------------------------------------------------- frame furniture


def _footer_text(p: _Page, names: list[str], short: bool = False) -> str:
    asof = p.fmt(p.sb.as_of, "date")
    since = asof if short else p.t(f"đến {asof}", f"as of {asof}")
    kind = p.scene.kind
    if kind == "title":
        return f"{asof} \u00b7 {', '.join(names) if names else 'VietQuant'}"
    if kind == "outro":
        credit = p.scene.data.get("credit")
        credit = (
            _string(credit, p.where("credit"))
            if credit is not None
            else p.t("Tạo bằng VietQuant", "Made with VietQuant")
        )
        return f"{credit} \u00b7 {asof}"
    prefix = p.t("Nguồn", "Source")
    body = ", ".join(names) if names else p.t("tính toán của VietQuant", "VietQuant calculations")
    return f"{prefix}: {body} \u00b7 {since}"


def _footer_lines(p: _Page) -> list[str]:
    """Footer lines: one line if possible (dropping "as of", then sources), else two lines."""
    names = [p.sb.source(s).name for s in p.scene.sources]
    size = p.sz("meta")
    width = p.cv.safe.w
    for short in (False, True):
        for k in range(len(names), 0, -1):
            shown = names[:k] + ([f"+{len(names) - k}"] if k < len(names) else [])
            text = _footer_text(p, shown, short)
            if lay.measure(text, size, mono=True) <= width:
                return [text]
        if not names:
            text = _footer_text(p, [], short)
            if lay.measure(text, size, mono=True) <= width:
                return [text]
    full = _footer_text(p, names, True)
    fit = lay.fit_text(full, width, [size], max_lines=2, mono=True)
    if fit.overflow:
        p.issue(
            "overflow",
            f"footer does not fit {width:.0f}px in 2 lines: '{full[:60]}'",
            "give the sources shorter names or list fewer of them in the scene",
        )
    return list(fit.lines)


def _frame(p: _Page, caption: str | None) -> Box:
    """Background, footer and caption plate; returns the content box."""
    cv, safe = p.cv, p.cv.safe
    p.rect(0, 0, cv.width, cv.height, "bg")
    size = p.sz("meta")
    lead = LEADING["meta"]
    lines = _footer_lines(p)
    foot_h = len(lines) * size * lead
    foot_top = safe.y1 - foot_h
    for i, line in enumerate(lines):
        p.text(
            safe.x0,
            p.baseline(foot_top + i * size * lead, size, lead),
            line,
            size=size,
            fill="text_3",
            role="meta",
            mono=True,
            limit=safe.w,
            words=False,
        )
    bottom = foot_top - SPACE_S
    if p.caption_zone:
        csize = p.sz("caption")
        reserved = 2 * csize * LEADING["caption"] + 2 * PLATE_PAD_Y
        top_reserved = bottom - reserved
        if caption is not None:
            _caption_plate(p, caption, bottom)
        content_bottom = top_reserved - SPACE_M
    else:
        content_bottom = bottom - SPACE_M
    return Box(safe.x0, safe.y0, safe.x1, content_bottom)


SPACE_S = 16
SPACE_M = 24
PLATE_PAD_X = 24
PLATE_PAD_Y = 14


def _caption_plate(p: _Page, caption: str, bottom: float) -> None:
    safe = p.cv.safe
    text = _clean(caption).strip()
    if not text:
        return
    steps = list(p.cv.sizes("caption"))
    fit = lay.fit_text(text, safe.w - 2 * PLATE_PAD_X, steps, max_lines=1, weight=500)
    if fit.overflow:
        fit = p.fit(text, safe.w - 2 * PLATE_PAD_X, "caption", 2, weight=500)
    lh = fit.size * LEADING["caption"]
    w = min(fit.width + 2 * PLATE_PAD_X, safe.w)
    h = len(fit.lines) * lh + 2 * PLATE_PAD_Y
    x = (safe.x0 + safe.x1) / 2 - w / 2
    y = bottom - h
    p.rect(x, y, w, h, "sunken", rx=RADII["card"], opacity=PLATE_OPACITY)
    plate = blend(p.tk["sunken"], p.tk["bg"], PLATE_OPACITY)
    p.block(
        fit,
        (safe.x0 + safe.x1) / 2,
        y + PLATE_PAD_Y,
        role="caption",
        bg=plate,
        weight=500,
        anchor="middle",
        lead=LEADING["caption"],
        limit=safe.w - 2 * PLATE_PAD_X,
    )


def caption_probe(storyboard: Storyboard) -> str:
    """Two-line caption of the longest allowed length, used to audit the caption zone."""
    cv = canvas(storyboard.format, storyboard.platform)
    limit = 42 if cv.family == "landscape" else 32
    base = "Thanh khoản tăng mạnh trong phiên chiều nay so với trung bình tháng trước"
    lines = textwrap.wrap(f"{base} {base}", limit)[:2]
    return "\n".join(lines)


def _headline(p: _Page, box: Box) -> Box:
    """Takeaway headline at the top of ``box``; returns the box below it."""
    text = p.scene.headline.strip()
    if not text:
        return box
    cv = p.cv
    width = box.w if p.narrow else cv.column(0, 10)[1]
    fit = lay.fit_text(
        _clean(text), width, list(cv.sizes("headline")), max_lines=2, weight=600, balance=True
    )
    if fit.overflow:
        fit = p.fit(text, width, "headline", 3, weight=600, balance=True)
    bottom = p.block(fit, box.x0, box.y0, role="headline", weight=600, limit=width)
    return Box(box.x0, bottom + (SPACE_M if p.narrow else 32) + 8, box.x1, box.y1)


def _accent_bar(p: _Page, x: float, y: float, level: int = 1) -> None:
    p.rect(x, y, 72, 10, "accent", level=level)


# --------------------------------------------------------------------------- figures (kpi, compare)


@dataclass
class _Figure:
    label: str
    value: str
    delta: str
    direction: str
    context: str


def _figure_items(p: _Page, raw: Any, where: str, lo: int, hi: int) -> list[_Figure]:
    out = []
    for i, item in enumerate(_sequence(raw, where, lo, hi)):
        w = f"{where}[{i}]"
        item = _mapping(item, w)
        label = _string(item.get("label", ""), f"{w}.label", empty=True)
        value = p.display_text(item, "value", w)
        delta = ""
        if item.get("delta") is not None:
            delta = _strip_arrows(p.display_text(item, "delta", w))
        direction = p.direction(item, delta, w) if delta or "direction" in item else ""
        context = item.get("context", item.get("caption", ""))
        out.append(
            _Figure(label, value, delta, direction, _string(context, f"{w}.context", empty=True))
        )
    return out


def _delta_row(
    p: _Page,
    fig: _Figure,
    x: float,
    top: float,
    *,
    anchor: str = "start",
    level: int = 1,
    limit: float | None = None,
) -> float:
    """Triangle, signed delta; returns the bottom of the row."""
    size = p.sz("subhead", 1)
    lead = LEADING["label"]
    base = p.baseline(top, size, lead)
    text = _clean(fig.delta)
    width = lay.measure(text, size, weight=600)
    tri = size * 0.6
    gap = 12
    total = tri + gap + width
    x0 = x if anchor == "start" else x - total
    color = _dir_color(fig.direction)
    p.triangle(x0 + tri / 2, base - 0.32 * size, tri, fig.direction, color, level=level)
    p.text(
        x0 + tri + gap,
        base,
        text,
        size=size,
        fill=color,
        role="label",
        weight=600,
        level=level,
        limit=limit,
    )
    return top + lead * size


def _figure_stacked(
    p: _Page,
    fig: _Figure,
    x: float,
    top: float,
    w: float,
    *,
    level: int,
    cap: int | None = None,
    rule: bool = True,
) -> tuple[float, int]:
    """Hairline, label, numeral, delta and context in one column; returns (bottom, size)."""
    y = top
    if rule:
        p.line(x, y + 1, x + w, y + 1, "line_strong", STROKES["hair"], level=level)
        y += SPACE_M
    if fig.label:
        lf = p.fit(fig.label, w, "subhead", 2, weight=500, steps=[p.sz("subhead", 1)])
        y = p.block(lf, x, y, role="subhead", fill="text_2", weight=500, level=level, limit=w)
        y += SPACE_S
    steps = [s for s in p.cv.sizes("figure") if cap is None or s <= cap] or [
        p.cv.sizes("figure")[-1]
    ]
    ff = p.fit(fig.value, w, "figure", 1, weight=600, steps=steps)
    y = p.block(ff, x, y, role="figure", weight=600, level=level, limit=w) + SPACE_S
    if fig.delta:
        y = _delta_row(p, fig, x, y, level=level, limit=w) + SPACE_S
    if fig.context:
        cf = p.fit(fig.context, w, "body", 3)
        y = p.block(cf, x, y, role="body", fill="text_2", level=level, limit=w)
    return y, ff.size


def _figure_row(
    p: _Page, fig: _Figure, x: float, top: float, w: float, *, level: int, cap: int | None = None
) -> float:
    """Narrow canvases: label and context at the left, numeral and delta at the right."""
    y = top
    p.line(x, y + 1, x + w, y + 1, "line_strong", STROKES["hair"], level=level)
    y += SPACE_M
    left_w = w * 0.44
    right_w = w * 0.54
    yl = y
    if fig.label:
        lf = p.fit(fig.label, left_w, "label", 3, weight=500)
        yl = p.block(lf, x, yl, role="label", fill="text", weight=500, level=level, limit=left_w)
    if fig.delta:
        yl = _delta_row(p, fig, x, yl + 4, level=level, limit=left_w)
    if fig.context:
        cf = p.fit(fig.context, left_w, "label", 3, steps=[p.sz("label", 9)])
        yl = p.block(cf, x, yl + 8, role="label", fill="text_2", level=level, limit=left_w)
    steps = [s for s in p.cv.sizes("figure") if cap is None or s <= cap]
    ff = p.fit(fig.value, right_w, "figure", 1, weight=600, steps=steps or None)
    yr = p.block(ff, x + w, y, role="figure", weight=600, anchor="end", level=level, limit=right_w)
    return max(yl, yr)


def _draw_kpi(p: _Page, box: Box) -> None:
    where = p.where("items")
    figs = _figure_items(p, p.scene.data["items"], where, 1, 3)
    n = len(figs)
    if not p.narrow:
        span = {1: 8, 2: 6, 3: 4}[n]
        cells = [p.cv.column(i * span, span) for i in range(n)]
        # one numeral size across the row: the smallest that fits every cell
        cap = min(
            p.dry(lambda f=f, w=w: _figure_stacked(p, f, 0, 0, w, level=1)[1])
            for f, (_, w) in zip(figs, cells, strict=True)
        )
        heights = [
            p.dry(lambda f=f, w=w: _figure_stacked(p, f, 0, 0, w, level=1, cap=cap)[0])
            for f, (_, w) in zip(figs, cells, strict=True)
        ]
        top = box.y0 + max(0.0, (box.h - max(heights)) * 0.35)
        for i, (f, (x, w)) in enumerate(zip(figs, cells, strict=True)):
            _figure_stacked(p, f, x, top, w, level=p.spread(i, n), cap=cap)
        return
    width = box.w
    if n == 1:
        height = p.dry(lambda: _figure_stacked(p, figs[0], 0, 0, width, level=1)[0])
        top = box.y0 + max(0.0, (box.h - height) * 0.3)
        _figure_stacked(p, figs[0], box.x0, top, width, level=1)
        return
    figs, cap, heights, gap = _rows_layout(p, figs, box)
    y = box.y0
    for i, f in enumerate(figs):
        y = _figure_row(p, f, box.x0, y, width, level=p.spread(i, n), cap=cap) + gap


def _rows_layout(
    p: _Page, figs: list[_Figure], box: Box
) -> tuple[list[_Figure], int, list[float], float]:
    """Figures (contexts dropped if needed), numeral size, row heights and gap that fit."""
    sizes = p.cv.sizes("figure")
    n = len(figs)
    variants = [figs]
    if any(f.context for f in figs):
        variants.append([replace(f, context="") for f in figs])
    fits = False
    for variant in variants:
        for cap in sizes:
            heights = [
                p.dry(lambda f=f, cap=cap: _figure_row(p, f, 0, 0, box.w, level=1, cap=cap))
                for f in variant
            ]
            if sum(heights) + SPACE_M * (n - 1) <= box.h:
                fits = True
                break
        if fits:
            break
    if not fits:
        p.issue(
            "overflow",
            "the figures do not fit the scene",
            "show fewer figures or shorten the labels",
        )
    elif variant is not figs:
        p.issue(
            "text_density",
            "the context lines were left out so that the figures fit this canvas",
            "show two figures on narrow canvases, or shorten the labels",
            "warning",
        )
    gap = max(float(SPACE_M), min(SPACE_M * 2.0, (box.h - sum(heights)) / max(n - 1, 1)))
    return variant, cap, heights, gap


def _vs_marker(p: _Page, cx: float, cy: float) -> None:
    vs = p.t("so với", "vs")
    size = p.sz("label", 1)
    vw = lay.measure(vs, size)
    p.rect(cx - vw / 2 - 12, cy - size * 0.7, vw + 24, size * 1.4, "bg")
    p.text(cx, cy + size * 0.35, vs, size=size, fill="text_3", role="label", anchor="middle")


def _draw_compare(p: _Page, box: Box) -> None:
    data = p.scene.data
    sides = [
        _figure_items(p, [_mapping(data[k], p.where(k))], p.where(k), 1, 1)[0]
        for k in ("left", "right")
    ]
    if not p.narrow:
        (xl, wl), (xr, wr) = p.cv.column(0, 5), p.cv.column(7, 5)
        mid = (xl + wl + xr) / 2
        cap = min(
            p.dry(lambda f=f, w=w: _figure_stacked(p, f, 0, 0, w, level=1, rule=False)[1])
            for f, w in ((sides[0], wl), (sides[1], wr))
        )
        height = max(
            p.dry(lambda f=f, w=w: _figure_stacked(p, f, 0, 0, w, level=1, cap=cap, rule=False)[0])
            for f, w in ((sides[0], wl), (sides[1], wr))
        )
        top = box.y0 + max(0.0, (box.h - height) * 0.4)
        _figure_stacked(p, sides[0], xl, top, wl, level=1, cap=cap, rule=False)
        _figure_stacked(p, sides[1], xr, top, wr, level=2, cap=cap, rule=False)
        p.line(mid, top, mid, top + height, "line", STROKES["hair"], level=1)
        _vs_marker(p, mid, top + height / 2)
        return
    sides, cap, heights, gap = _rows_layout(p, sides, box)
    y = box.y0
    for i, f in enumerate(sides):
        y = _figure_row(p, f, box.x0, y, box.w, level=i + 1, cap=cap) + gap


# --------------------------------------------------------------------------- title, callout, outro


def _draw_title(p: _Page, box: Box) -> None:
    data = p.scene.data
    width = p.cv.column(0, 10)[1] if not p.narrow else box.w
    kicker = _string(data.get("kicker", ""), p.where("kicker"), empty=True)
    subtitle = _string(data.get("subtitle", ""), p.where("subtitle"), empty=True)
    headline = p.scene.headline.strip() or p.sb.title
    sub = p.fit(subtitle, width, "subhead", 3) if subtitle else None
    kf = p.fit(kicker, width, "kicker", 1, weight=500) if kicker else None
    used = 50 + (kf.size * LEADING["kicker"] + 24 if kf else 0)
    used += (32 + len(sub.lines) * sub.size * LEADING["subhead"]) if sub else 0
    hf = p.fit_height(
        headline, width, "display", box.h - used, max_lines=4, weight=600, balance=True
    )

    def stack(top: float) -> float:
        _accent_bar(p, box.x0, top)
        y = top + 10 + 40
        if kf:
            y = p.block(kf, box.x0, y, role="kicker", fill="accent", weight=500, level=2) + 24
        y = p.block(hf, box.x0, y, role="display", weight=600, limit=width)
        if sub:
            y = p.block(sub, box.x0, y + 32, role="subhead", fill="text_2", level=2, limit=width)
        return y

    height = p.dry(lambda: stack(box.y0)) - box.y0
    stack(box.y0 + max(0.0, (box.h - height) * 0.42))


def _draw_callout(p: _Page, box: Box) -> None:
    data = p.scene.data
    text = _string(data["text"], p.where("text"))
    attribution = _string(data.get("attribution", ""), p.where("attribution"), empty=True)
    width = box.w if p.narrow else p.cv.column(0, 10)[1]
    reserve = 50 + (32 + p.sz("label") * LEADING["label"] * 2 if attribution else 0)
    fit = p.fit_height(
        text, width, "statement", box.h - reserve, max_lines=6, weight=500, balance=True
    )
    lh = fit.size * LEADING["statement"]
    height = (
        50 + len(fit.lines) * lh + (32 + p.sz("label") * LEADING["label"] if attribution else 0)
    )
    top = box.y0 + max(0.0, (box.h - height) * 0.45)
    _accent_bar(p, box.x0, top)
    y = p.block(fit, box.x0, top + 50, role="statement", weight=500, limit=width)
    if attribution:
        af = p.fit(attribution, width, "label", 2)
        p.block(af, box.x0, y + 32, role="label", fill="text_2", level=2, limit=width)


def _draw_outro(p: _Page, box: Box) -> None:
    data = p.scene.data
    text = _string(data["disclaimer"], p.where("disclaimer"))
    width = box.w if p.narrow else p.cv.column(0, 9)[1]
    steps = list(p.cv.sizes("headline"))[2:]
    fit = p.fit_height(
        text, width, "headline", box.h - 50, max_lines=6, weight=500, steps=steps, balance=True
    )
    lh = fit.size * LEADING["headline"]
    top = box.y0 + max(0.0, (box.h - (50 + len(fit.lines) * lh)) * 0.5)
    _accent_bar(p, box.x0, top)
    p.block(fit, box.x0, top + 50, role="headline", weight=500, limit=width)


# --------------------------------------------------------------------------- line


@dataclass
class _Series:
    name: str
    xs: list[float]
    ys: list[float]
    role: str


@dataclass
class _LineData:
    series: list[_Series]
    is_date: bool
    unit: str
    baseline: float | None
    annotations: list[tuple[float, str, float | None]]


def _parse_line(p: _Page) -> _LineData:
    data = p.scene.data
    raw = _sequence(data["series"], p.where("series"), 1, 8)
    out: list[_Series] = []
    kinds: set[bool] = set()
    for i, item in enumerate(raw):
        w = p.where(f"series[{i}]")
        item = _mapping(item, w)
        name = _string(item.get("name", ""), f"{w}.name")
        xs_raw = _sequence(item.get("x"), f"{w}.x", 2, 100000)
        ys_raw = _sequence(item.get("y"), f"{w}.y", 2, 100000)
        if len(xs_raw) != len(ys_raw):
            raise VideoError(f"{w}: x has {len(xs_raw)} entries and y has {len(ys_raw)}")
        is_date = isinstance(xs_raw[0], str)
        kinds.add(is_date)
        xs = [
            float(_parse_day(v, f"{w}.x[{j}]").toordinal())
            if is_date
            else _number(v, f"{w}.x[{j}]")
            for j, v in enumerate(xs_raw)
        ]
        if any(b < a for a, b in zip(xs, xs[1:], strict=False)):
            raise VideoError(f"{w}.x: values must be in ascending order")
        ys = [_number(v, f"{w}.y[{j}]") for j, v in enumerate(ys_raw)]
        role = item.get("role", "subject" if i == 0 else "peer")
        if role not in ("subject", "benchmark", "peer"):
            raise VideoError(f"{w}.role: {role!r} is not one of subject, benchmark, peer")
        out.append(_Series(name, xs, ys, str(role)))
    if len(kinds) != 1:
        raise VideoError(f"{p.where('series')}: x values mix dates and numbers")
    if sum(s.role == "subject" for s in out) > 1:
        raise VideoError(f"{p.where('series')}: at most one series can be the subject")
    if sum(s.role == "peer" for s in out) > 7:
        raise VideoError(f"{p.where('series')}: at most 7 peer series have a colour")
    lo = min(min(s.xs) for s in out)
    hi = max(max(s.xs) for s in out)
    if hi <= lo:
        raise VideoError(f"{p.where('series')}: the x values must span a range")
    unit = _string(data.get("unit", ""), p.where("unit"), empty=True)
    baseline = data.get("baseline")
    baseline = None if baseline is None else _number(baseline, p.where("baseline"))
    is_date = kinds.pop()
    ann = []
    for i, a in enumerate(_sequence(data.get("annotations", []), p.where("annotations"), 0, 12)):
        w = p.where(f"annotations[{i}]")
        a = _mapping(a, w)
        x = a.get("x")
        xv = float(_parse_day(x, f"{w}.x").toordinal()) if is_date else _number(x, f"{w}.x")
        if not lo <= xv <= hi:
            raise VideoError(f"{w}.x: {x!r} lies outside the chart's range")
        y = a.get("y")
        ann.append(
            (
                xv,
                _string(a.get("label", ""), f"{w}.label"),
                None if y is None else _number(y, f"{w}.y"),
            )
        )
    return _LineData(out, is_date, unit, baseline, ann)


def _date_candidates() -> list[tuple[str, int]]:
    return [
        ("day", 1), ("day", 2), ("day", 7), ("day", 14), ("month", 1), ("month", 2),
        ("month", 3), ("month", 6), ("year", 1), ("year", 2), ("year", 5), ("year", 10),
    ]  # fmt: skip


def _date_ticks_for(kind: str, step: int, d0: int, d1: int) -> list[int]:
    out: list[int] = []
    if kind == "day":
        cur = d0
        if step == 7:
            cur = d0 + (-date.fromordinal(d0).weekday()) % 7
        while cur <= d1:
            out.append(cur)
            cur += step
    elif kind == "month":
        start = date.fromordinal(d0)
        y, m = start.year, start.month
        while True:
            if (m - 1) % step == 0 and date(y, m, 1).toordinal() >= d0:
                break
            m += 1
            if m > 12:
                y, m = y + 1, 1
        while date(y, m, 1).toordinal() <= d1:
            out.append(date(y, m, 1).toordinal())
            m += step
            while m > 12:
                y, m = y + 1, m - 12
    else:
        y = date.fromordinal(d0).year
        while y % step or date(y, 1, 1).toordinal() < d0:
            y += 1
        while date(y, 1, 1).toordinal() <= d1:
            out.append(date(y, 1, 1).toordinal())
            y += step
    return out


def _date_label(kind: str, ordinal: int, first: bool, lang: str) -> str:
    d = date.fromordinal(ordinal)
    if kind == "day":
        if lang == "vi":
            return f"{d.day:02d}/{d.month:02d}"
        return f"{d.day} {_MONTHS['en'][d.month - 1]}"
    if kind == "month":
        name = _MONTHS[lang][d.month - 1]
        return f"{name} {d.year}" if first or d.month == 1 else name
    return str(d.year)


def _axis_ticks(
    p: _Page, ld: _LineData, lo: float, hi: float, width: float, size: int
) -> list[tuple[float, str]]:
    """Tick positions and labels on the x axis that do not collide."""
    if not ld.is_date:
        step = _nice_step(hi - lo, max(2, int(width // (size * 5))))
        d = _decimals(step)
        first = math.ceil(lo / step - 1e-9)
        return [
            (v, p.fmt(v, "number", d))
            for v in (round(i * step, 10) for i in range(first, math.floor(hi / step + 1e-9) + 1))
        ]
    d0, d1 = int(lo), int(hi)
    for kind, step in _date_candidates():
        ticks = _date_ticks_for(kind, step, d0, d1)
        if len(ticks) < 2:
            continue
        labels = [_date_label(kind, t, i == 0, p.lang) for i, t in enumerate(ticks)]
        widths = [lay.measure(s, size) for s in labels]
        xs = [(t - d0) / (d1 - d0) * width for t in ticks]
        spans = []
        for i, (x, w) in enumerate(zip(xs, widths, strict=True)):
            if x - w / 2 < -4:
                spans.append((x, x + w))
            elif i == len(xs) - 1 and x + w / 2 > width:
                spans.append((x - w, x))
            else:
                spans.append((x - w / 2, x + w / 2))
        if all(spans[i + 1][0] - spans[i][1] >= 28 for i in range(len(spans) - 1)):
            return [(float(t), s) for t, s in zip(ticks, labels, strict=True)]
    return [
        (float(d0), _date_label("day", d0, True, p.lang)),
        (float(d1), _date_label("day", d1, False, p.lang)),
    ]


def _interp(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            span = xs[i] - xs[i - 1]
            if span <= 0:
                return ys[i]
            return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / span
    return ys[-1]


def _decimate(pts: list[tuple[float, float]], limit: int = 400) -> list[tuple[float, float]]:
    if len(pts) <= limit:
        return pts
    stride = math.ceil(len(pts) / limit)
    kept = pts[::stride]
    if kept[-1] != pts[-1]:
        kept.append(pts[-1])
    return kept


def _draw_line(p: _Page, box: Box) -> None:
    lang = p.lang
    ld = _parse_line(p)
    ser = ld.series
    if len(ser) > 4:
        p.issue(
            "too_many_series",
            f"{len(ser)} series in a line chart; the limit on video is 4",
            "keep the subject, the benchmark and at most two peers, or show a table or bars",
        )
    tick = p.sz("tick")
    small = p.sz("tick")  # annotations
    lab = p.sz("label", 1)
    lead_t = LEADING["tick"]

    # value axis
    ys = [y for s in ser for y in s.ys] + ([ld.baseline] if ld.baseline is not None else [])
    yticks = _nice_ticks(min(ys), max(ys), 5)
    step = yticks[1] - yticks[0]
    dec = _decimals(step)
    y_lo, y_hi = yticks[0], yticks[-1]
    ylabels = [p.fmt(v, "number", dec) for v in yticks]
    left_w = max(lay.measure(s, tick) for s in ylabels) + 20
    xs_all = [x for s in ser for x in s.xs]
    x_lo, x_hi = min(xs_all), max(xs_all)
    maxabs = max(abs(y) for y in ys)
    end_dec = 2 if maxabs < 10000 else 0

    # end labels
    gcap = min(380.0, box.w * 0.3)
    blocks = []
    for s in ser:
        nf = lay.fit_text(_clean(s.name), gcap, [lab], max_lines=2, weight=500)
        if nf.overflow:
            p.issue(
                "overflow",
                f"series name '{s.name[:40]}' does not fit the end label",
                "use a shorter series name",
            )
        val = p.fmt(s.ys[-1], "number", end_dec)
        blocks.append((nf, val))
    gutter = max(max(nf.width, lay.measure(_clean(v), lab, weight=600)) for nf, v in blocks) + 36

    # vertical budget
    y = box.y0
    unit_bottom = y
    if ld.unit:
        unit_bottom, _ = p.one(
            box.x0, y, ld.unit, size=small, role="label", fill="text_3", bg="bg", limit=box.w
        )
        unit_bottom += 8
    plot_l = box.x0 + left_w
    plot_r = box.x1 - gutter
    pw = plot_r - plot_l
    if pw < 200:
        p.issue(
            "overflow",
            "the line chart has less than 200 px of plot width",
            "shorten the series names or show fewer series",
        )
        plot_r = plot_l + 200
        pw = 200.0

    # annotations: lanes above the plot
    ann_w = min(max(pw * (0.62 if p.narrow else 0.34), 220.0), 440.0)
    ann_lh = small * LEADING["label"]
    ann_plans = []
    for x, label, yv in ld.annotations:
        px = plot_l + (x - x_lo) / (x_hi - x_lo) * pw
        datestr = (
            _short_date(date.fromordinal(int(x)), lang, p.sb.as_of)
            if ld.is_date
            else p.fmt(x, "number", 0)
        )
        if p.narrow:
            af = lay.fit_text(_clean(f"{datestr} \u00b7 {label}"), box.w - 44, [small], max_lines=1)
        else:
            af = lay.fit_text(_clean(label), ann_w, [small], max_lines=2)
        if af.overflow:
            p.issue(
                "overflow",
                f"annotation '{label[:40]}' does not fit {ann_w:.0f}px",
                "shorten the annotation to 2 to 6 words",
            )
        wbox = 0.0 if p.narrow else max(af.width, lay.measure(datestr, small, weight=500))
        right_edge = px + wbox > plot_r + gutter - 12
        lx = px - wbox if right_edge else px
        ann_plans.append((px, yv, datestr, af, lx, wbox, right_edge, x))
    if len(ann_plans) > 4:
        p.issue(
            "text_density",
            f"{len(ann_plans)} annotations; the limit is 4",
            "keep the annotations that carry the story",
            "warning",
        )
    lane_h = (1 + max((len(a[3].lines) for a in ann_plans), default=0)) * ann_lh + 12
    lanes: list[list[tuple[float, float]]] = [[], []]
    lane_of = []
    for plan in ann_plans:
        px, lx, wbox = plan[0], plan[4], plan[5]
        chosen = 0
        if not p.narrow:
            for lane in (0, 1):
                clash = any(lx < b + 20 and lx + wbox > a - 20 for a, b in lanes[lane])
                if lane == 1:
                    clash = clash or any(a - 10 <= px <= b + 10 for a, b in lanes[0])
                if not clash:
                    chosen = lane
                    break
            else:
                chosen = 1
        lanes[chosen].append((lx, lx + wbox))
        lane_of.append(chosen)
    n_lanes = 0 if p.narrow or not lane_of else max(lane_of) + 1
    band = n_lanes * lane_h + (8 if n_lanes else 0)
    key_h = len(ann_plans) * ann_lh + 16 if p.narrow and ann_plans else 0
    plot_t = unit_bottom + band + 16
    axis_h = tick * lead_t + 12
    plot_b = box.y1 - axis_h - 8 - key_h
    if plot_b - plot_t < 200:
        p.issue(
            "overflow",
            "the line chart has less than 200 px of plot height",
            "remove annotations or shorten the headline",
        )
        plot_b = plot_t + 200
    ph = plot_b - plot_t

    def px_of(x: float) -> float:
        return plot_l + (x - x_lo) / (x_hi - x_lo) * pw

    def py_of(v: float) -> float:
        return plot_b - (v - y_lo) / (y_hi - y_lo) * ph

    # level 1: grid, axes, tick labels
    for v, text in zip(yticks, ylabels, strict=True):
        yy = py_of(v)
        base = abs(v) < 1e-12 and y_lo < 0
        p.line(
            plot_l, yy, plot_r, yy,
            "line_strong" if (v == y_lo or base) else "line",
            STROKES["axis"] if base else STROKES["hair"],
        )  # fmt: skip
        p.text(
            plot_l - 16, yy + tick * 0.35, text, size=tick, fill="text_3", role="tick",
            anchor="end", words=False,
        )  # fmt: skip
    if ld.baseline is not None:
        yy = py_of(ld.baseline)
        p.line(plot_l, yy, plot_r, yy, "line_strong", STROKES["axis"], dash="10 8")
    for xv, text in _axis_ticks(p, ld, x_lo, x_hi, pw, tick):
        xx = px_of(xv)
        half = lay.measure(text, tick) / 2
        anchor = "middle"
        if xx - half < plot_l - 4:
            anchor, xx_text = "start", xx
        elif xx + half > plot_r + gutter - 8:
            anchor, xx_text = "end", xx
        else:
            xx_text = xx
        p.line(xx, plot_b, xx, plot_b + 8, "line_strong", STROKES["hair"])
        p.text(
            xx_text, plot_b + 20 + lay.ASCENT * tick, text, size=tick, fill="text_3", role="tick",
            anchor=anchor, words=False,
        )  # fmt: skip

    # level 2: series, markers, end labels
    peers = 0
    styles: list[tuple[str, float, str | None]] = []
    for s in ser:
        if s.role == "subject":
            styles.append(("text", STROKES["series"], None))
        elif s.role == "benchmark":
            styles.append(("bench", STROKES["bench"], "14 10"))
        else:
            styles.append((series_color(peers, p.sb.theme), STROKES["series"], None))
            peers += 1
    subject = next((i for i, s in enumerate(ser) if s.role == "subject"), 0)
    s0 = ser[subject]
    if len(ser) <= 2 and styles[subject][2] is None:
        pts = [(px_of(x), py_of(y)) for x, y in zip(s0.xs, s0.ys, strict=True)]
        pts = _decimate(pts)
        area = [(pts[0][0], plot_b), *pts, (pts[-1][0], plot_b)]
        p.polygon(area, styles[subject][0], level=2, opacity=0.07)
    for s, (color, sw, dash) in zip(ser, styles, strict=True):
        pts = _decimate([(px_of(x), py_of(y)) for x, y in zip(s.xs, s.ys, strict=True)])
        p.polyline(pts, color, sw, level=2, dash=dash)
    heights = [(len(nf.lines) + 1) * lab * LEADING["label"] for nf, _ in blocks]
    centers = [py_of(s.ys[-1]) for s in ser]
    tops = _spread_tops(centers, heights, plot_t, plot_b + 4, 14)
    for s, (color, _, _), (nf, val), top, yc in zip(
        ser, styles, blocks, tops, centers, strict=True
    ):
        ex = px_of(s.xs[-1])
        p.circle(ex, yc, STROKES["marker"], color, level=2)
        lx = plot_r + 28
        ly = top + heights[ser.index(s)] / 2
        if abs(ly - yc) <= 6:
            p.line(ex + 12, yc, lx - 8, yc, color, STROKES["leader"], level=2)
        else:
            p.circle(lx - 14, ly, 7, color, level=2)
        y = p.block(nf, lx, top, role="label", fill="text_2", weight=500, level=2, limit=gutter)
        p.text(
            lx, p.baseline(y, lab, LEADING["label"]), val, size=lab, role="label", weight=600,
            level=2, limit=gutter,
        )  # fmt: skip

    # level 3: annotations
    ref = ser[subject]
    for idx, (plan, lane) in enumerate(zip(ann_plans, lane_of, strict=True)):
        px, yv, datestr, af, lx, wbox, right_edge, x = plan
        val = yv if yv is not None else _interp(ref.xs, ref.ys, x)
        py = py_of(val)
        if p.narrow:
            p.circle(px, py, 22, "bg", level=3, stroke="text", sw=3)
            p.text(px, py + small * 0.35, str(idx + 1), size=small, weight=600, role="tick",
                   anchor="middle", level=3, words=False)  # fmt: skip
            key_y = plot_b + 20 + tick * lead_t + 16 + idx * ann_lh
            p.text(box.x0, p.baseline(key_y, small, LEADING["label"]), str(idx + 1), size=small,
                   weight=600, role="label", level=3, words=False)  # fmt: skip
            p.block(af, box.x0 + 44, key_y, role="label", fill="text_2", level=3,
                    limit=box.w - 44, lead=LEADING["label"])  # fmt: skip
            continue
        lane_top = unit_bottom + 8 + (n_lanes - 1 - lane) * lane_h
        anchor = "end" if right_edge else "start"
        tx = lx + wbox if right_edge else lx
        p.one(tx, lane_top, datestr, size=small, role="label", fill="text_3", weight=500,
              anchor=anchor, level=3, limit=wbox)  # fmt: skip
        p.block(af, tx, lane_top + ann_lh, role="label", fill="text_2", anchor=anchor,
                level=3, limit=wbox, lead=LEADING["label"])  # fmt: skip
        leader_top = lane_top + ann_lh + len(af.lines) * ann_lh + 4
        p.line(px, leader_top, px, py - 14, "text_3", STROKES["leader"], level=3)
        p.circle(px, py, 10, "bg", level=3, stroke="text", sw=3)


# --------------------------------------------------------------------------- bars


def _draw_bars(p: _Page, box: Box) -> None:
    data = p.scene.data
    raw = _sequence(data["items"], p.where("items"), 1, 40)
    rows = []
    for i, item in enumerate(raw):
        w = p.where(f"items[{i}]")
        item = _mapping(item, w)
        label = _string(item.get("label", ""), f"{w}.label")
        value = _number(item.get("value"), f"{w}.value")
        display = item.get("display")
        display = (
            _clean(_string(display, f"{w}.display"))
            if display is not None
            else p.fmt(value, "number", 2, signed=value > 0)
        )
        if value < 0 and display.lstrip()[:1] not in ("\u2212", "(", "-"):
            display = "\u2212" + display
        rows.append((label, value, display))
    rows.sort(key=lambda r: -r[1])
    unit = _string(data.get("unit", ""), p.where("unit"), empty=True)
    hl_raw = data.get("highlight")
    labels = [r[0] for r in rows]
    highlight: set[str] = set()
    if hl_raw is not None:
        for h in hl_raw if isinstance(hl_raw, list | tuple) else [hl_raw]:
            if isinstance(h, int) and not isinstance(h, bool):
                orig = _sequence(data["items"], p.where("items"), 1, 40)
                if not 0 <= h < len(orig):
                    raise VideoError(f"{p.where('highlight')}: index {h} is out of range")
                highlight.add(_string(_mapping(orig[h], p.where("items")).get("label"), "label"))
            elif isinstance(h, str) and h in labels:
                highlight.add(h)
            else:
                raise VideoError(f"{p.where('highlight')}: {h!r} is not a bar label or index")
    n = len(rows)
    if n > (10 if p.narrow else 12):
        p.issue(
            "too_many_bars",
            f"{n} bars; the limit is {10 if p.narrow else 12} on this canvas",
            "show the top and bottom of the ranking, or use a table",
        )
    y = box.y0
    if unit:
        y, _ = p.one(
            box.x0, y, unit, size=p.sz("label", 9), role="label", fill="text_3", limit=box.w
        )
        y += 12
    avail = box.y1 - y
    steps = list(p.cv.sizes("label"))
    size = steps[-1]
    for cand in steps:
        if n * (cand * LEADING["label"] + 8) <= avail:
            size = cand
            break
    row_h = min(avail / n, 124.0 if p.narrow else 92.0)
    vals = [lay.measure(r[2], size, weight=600) for r in rows]
    vmax_w = max(vals)
    neg = any(r[1] < 0 for r in rows)
    name_cap = box.w * (0.40 if p.narrow else 0.30)
    names = []
    for lab_text, *_ in rows:
        nf = lay.fit_text(_clean(lab_text), name_cap, [size], max_lines=2)
        if nf.overflow or (len(nf.lines) * size * LEADING["label"] > row_h + 1):
            nf = lay.fit_text(_clean(lab_text), name_cap, [size], max_lines=1)
            if nf.overflow:
                p.issue(
                    "overflow",
                    f"bar label '{lab_text[:40]}' does not fit {name_cap:.0f}px",
                    "use shorter bar labels (a ticker or a short name)",
                )
        names.append(nf)
    label_w = max(nf.width for nf in names)
    px0 = box.x0 + label_w + 28 + (vmax_w + 16 if neg else 0)
    px1 = box.x1 - vmax_w - 16
    vmin = min(0.0, min(r[1] for r in rows))
    vmax = max(0.0, max(r[1] for r in rows))
    scale = (px1 - px0) / ((vmax - vmin) or 1.0)
    zero = px0 + (0 - vmin) * scale
    thick = min(row_h * 0.58, 56.0)
    p.line(zero, y, zero, y + n * row_h, "line_strong", STROKES["axis"])
    has_hl = bool(highlight)
    for i, ((label, value, display), nf) in enumerate(zip(rows, names, strict=True)):
        top = y + i * row_h
        mid = top + row_h / 2
        is_hl = label in highlight
        lead = LEADING["label"]
        ny = mid - len(nf.lines) * size * lead / 2
        p.block(
            nf, box.x0, ny, role="label", fill="text" if (is_hl or not has_hl) else "text_2",
            weight=600 if is_hl else 400, level=2, limit=name_cap,
        )  # fmt: skip
        length = abs(value) * scale
        bx = zero if value >= 0 else zero - length
        if value < 0:
            color = "down"
        elif has_hl and not is_hl:
            color = "bench"
        else:
            color = "accent"
        if color == "accent" and has_hl:
            p.rect(bx, mid - thick / 2, length, thick, "bench", level=2)
            p.rect(bx, mid - thick / 2, length, thick, "accent", level=3)
        else:
            p.rect(bx, mid - thick / 2, length, thick, color, level=2)
        vx = zero + value * scale + (12 if value >= 0 else -12)
        p.text(
            vx, p.baseline(mid - size * lead / 2, size, lead), display, size=size,
            fill="down" if value < 0 else "text", role="tick", weight=600,
            anchor="start" if value >= 0 else "end", level=2, limit=vmax_w + 16, words=False,
        )  # fmt: skip


# --------------------------------------------------------------------------- news


def _clock(p: _Page, published: str) -> str:
    text = published.strip()
    if not text:
        return ""
    try:
        if len(text) > 10 and text[10] in "T ":
            when = datetime.fromisoformat(text.replace("Z", "+00:00"))
            day = _short_date(when.date(), p.lang, p.sb.as_of)
            return f"{day} {when.hour:02d}:{when.minute:02d}"
        return _short_date(date.fromisoformat(text), p.lang, p.sb.as_of)
    except ValueError:
        return text


def _move_chip(p: _Page, move: Any, where: str) -> tuple[str, str]:
    if isinstance(move, Mapping):
        text = _string(move.get("text", move.get("label", "")), f"{where}.text")
        direction = move.get("direction")
        if direction not in (None, _UP, _DOWN, _FLAT):
            raise VideoError(f"{where}.direction: {direction!r} is not one of up, down, flat")
    else:
        text = _string(move, where)
        direction = None
    prefix = p.t("Trùng với", "Coincided with")
    full = text if text.lower().startswith(prefix.lower()) else f"{prefix} {text}"
    sign_text = _clean(text)
    if direction is None:
        match = re.search(r"([+\u2212])\s?\d", sign_text)
        direction = {"+": _UP, "\u2212": _DOWN}.get(match.group(1), _FLAT) if match else _FLAT
    return full, str(direction)


@dataclass
class _News:
    headline: str
    source: str
    clock: str
    summary: str
    chip: tuple[str, str] | None


def _news_card(
    p: _Page,
    it: _News,
    x: float,
    y: float,
    w: float,
    *,
    hstep: int,
    summary: bool,
    level: int,
    height: float | None = None,
) -> float:
    pad = 28
    inner = w - 2 * pad
    top = y + pad
    size = p.sz("label", 1)
    meta_lead = LEADING["label"]
    cy = top
    src_fit = p.fit(it.source, inner, "label", 1, weight=500, steps=[size])
    clock_w = lay.measure(it.clock, p.sz("meta"), mono=True) if it.clock else 0.0
    one_row = src_fit.width + clock_w + 24 <= inner
    cy_after = p.block(
        src_fit,
        x + pad,
        cy,
        role="label",
        fill="text_2",
        bg="surface",
        weight=500,
        level=level,
        limit=inner,
    )
    if it.clock:
        if one_row:
            base = p.baseline(cy, size, meta_lead)
            p.text(
                x + w - pad,
                base,
                it.clock,
                size=p.sz("meta"),
                fill="text_3",
                bg="surface",
                role="meta",
                mono=True,
                anchor="end",
                level=level,
                limit=inner,
                words=False,
            )
        else:
            cy_after, _ = p.one(
                x + pad,
                cy_after,
                it.clock,
                size=p.sz("meta"),
                role="meta",
                fill="text_3",
                bg="surface",
                mono=True,
                level=level,
                limit=inner,
                words=False,
            )
    cy = cy_after + SPACE_S
    steps = list(p.cv.sizes("subhead"))[hstep:] or [p.cv.sizes("subhead")[-1]]
    hf = p.fit(it.headline, inner, "subhead", 3 if p.narrow else 4, weight=600, steps=steps[:1])
    cy = p.block(
        hf, x + pad, cy, role="subhead", bg="surface", weight=600, level=level, limit=inner
    )
    if summary and it.summary:
        cy += SPACE_S
        sf = p.fit(it.summary, inner, "label", 2 if p.narrow else 3, steps=[p.sz("label", 2)])
        cy = p.block(
            sf, x + pad, cy, role="label", fill="text_2", bg="surface", level=level, limit=inner
        )
    if it.chip:
        text, direction = it.chip
        cs = p.sz("label", 2)
        cf = p.fit(text, inner - 56, "label", 2, steps=[cs])
        cy += SPACE_M
        ch = len(cf.lines) * cs * LEADING["label"] + 20
        cw = min(inner, cf.width + 56)
        fill, ink = {_UP: ("up_soft", "up"), _DOWN: ("down_soft", "down")}.get(
            direction, ("sunken", "text_2")
        )
        p.rect(x + pad, cy, cw, ch, fill, rx=RADII["chip"], level=level)
        p.triangle(x + pad + 22, cy + ch / 2, cs * 0.55, direction, ink, level=level)
        p.block(
            cf,
            x + pad + 40,
            cy + 10,
            role="label",
            fill=ink,
            bg=fill,
            level=level,
            limit=inner - 56,
        )
        cy += ch
    total = cy + pad - y
    return total


def _draw_news(p: _Page, box: Box) -> None:
    raw = _sequence(p.scene.data["items"], p.where("items"), 1, 3)
    items = []
    for i, item in enumerate(raw):
        w = p.where(f"items[{i}]")
        item = _mapping(item, w)
        src = _string(item.get("source", ""), f"{w}.source")
        try:
            src = p.sb.source(src).name
        except VideoError:
            pass
        move = item.get("move")
        items.append(
            _News(
                _string(item.get("headline", ""), f"{w}.headline"),
                src,
                _clock(p, _string(item.get("published", ""), f"{w}.published", empty=True)),
                _string(item.get("summary", ""), f"{w}.summary", empty=True),
                _move_chip(p, move, f"{w}.move") if move else None,
            )
        )
    n = len(items)
    if not p.narrow:
        span = {1: 8, 2: 6, 3: 4}[n]
        cells = [p.cv.column(i * span, span) for i in range(n)]
        cells = [(x, w) for x, w in cells]
    else:
        cells = [(box.x0, box.w)] * n
    n_steps = len(p.cv.sizes("subhead"))

    def card_h(it: _News, w: float, hstep: int, with_summary: bool) -> float:
        return p.dry(lambda: _news_card(p, it, 0, 0, w, hstep=hstep, summary=with_summary, level=1))

    plan = (n_steps - 1, False)
    for with_summary in (True, False):
        for hstep in range(n_steps):
            hs = [
                card_h(it, w, hstep, with_summary) for it, (_, w) in zip(items, cells, strict=True)
            ]
            total = max(hs) if not p.narrow else sum(hs) + (n - 1) * SPACE_M
            if total <= box.h:
                plan = (hstep, with_summary)
                break
        else:
            continue
        break
    hstep, with_summary = plan
    heights = [card_h(it, w, hstep, with_summary) for it, (_, w) in zip(items, cells, strict=True)]
    if (max(heights) if not p.narrow else sum(heights) + (n - 1) * SPACE_M) > box.h:
        p.issue(
            "overflow",
            "the news cards do not fit the scene",
            "show fewer cards or shorten the headlines",
        )
    y = box.y0
    for i, (it, (x, w)) in enumerate(zip(items, cells, strict=True)):
        level = p.spread(i, n)
        h = max(heights) if not p.narrow else heights[i]
        p.rect(x, y, w, h, "surface", rx=RADII["card"], level=level, stroke="line", sw=2)
        _news_card(p, it, x, y, w, hstep=hstep, summary=with_summary, level=level)
        if p.narrow:
            y += h + SPACE_M


# --------------------------------------------------------------------------- timeline


def _draw_timeline(p: _Page, box: Box) -> None:
    raw = _sequence(p.scene.data["events"], p.where("events"), 2, 8)
    events = []
    for i, ev in enumerate(raw):
        w = p.where(f"events[{i}]")
        ev = _mapping(ev, w)
        events.append(
            (
                _parse_day(ev.get("date"), f"{w}.date"),
                _string(ev.get("label", ""), f"{w}.label"),
                _string(ev.get("detail", ""), f"{w}.detail", empty=True),
            )
        )
    n = len(events)
    same_year = all(d.year == p.sb.as_of.year for d, _, _ in events)
    dates = [
        (_short_date(d, p.lang, p.sb.as_of) if same_year else p.fmt(d, "date"))
        for d, _, _ in events
    ]
    gap = SPACE_M if n <= 5 else SPACE_S
    steps = list(dict.fromkeys([*p.cv.sizes("subhead"), *p.cv.sizes("body")]))

    def draw(size: int, emit: bool, gap: float) -> float:
        date_w = max(lay.measure(s, size, weight=600) for s in dates)
        axis_x = box.x0 + date_w + 36
        text_x = axis_x + 36
        tw = box.x1 - text_x
        y = box.y0
        for i, ((_, label, detail), ds) in enumerate(zip(events, dates, strict=True)):
            level = p.spread(i, n)
            lf = p.fit(label, tw, "body", 2, weight=500, steps=[size])
            df = p.fit(detail, tw, "label", 2, steps=[p.sz("label", 9)]) if detail else None
            lead = LEADING["body"]
            h = len(lf.lines) * size * lead + (
                (len(df.lines) * df.size * LEADING["label"] + 4) if df else 0
            )
            if emit:
                base = p.baseline(y, size, lead)
                p.text(
                    box.x0 + date_w,
                    base,
                    ds,
                    size=size,
                    fill="text_2",
                    weight=600,
                    role="body",
                    anchor="end",
                    level=level,
                    limit=date_w,
                )
                p.circle(axis_x, base - size * 0.32, 9, "text", level=level)
                yy = p.block(lf, text_x, y, role="body", weight=500, level=level, limit=tw)
                if df:
                    p.block(df, text_x, yy + 4, role="label", fill="text_2", level=level, limit=tw)
            y += h + gap
        if emit and n > 1:
            first = p.baseline(box.y0, size, LEADING["body"]) - size * 0.32
            last_top = (
                y
                - gap
                - (
                    len(p.fit(events[-1][1], tw, "body", 2, weight=500, steps=[size]).lines)
                    * size
                    * LEADING["body"]
                    + (
                        (
                            len(
                                p.fit(events[-1][2], tw, "label", 2, steps=[p.sz("label", 9)]).lines
                            )
                            * p.sz("label", 9)
                            * LEADING["label"]
                            + 4
                        )
                        if events[-1][2]
                        else 0
                    )
                )
            )
            last = p.baseline(last_top, size, LEADING["body"]) - size * 0.32
            p.line(axis_x, first, axis_x, last, "line_strong", STROKES["hair"], level=1)
        return y - gap - box.y0

    chosen = steps[-1]
    for size in steps:
        if p.dry(lambda s=size: draw(s, False, gap)) <= box.h:
            chosen = size
            break
    natural = p.dry(lambda: draw(chosen, False, gap))
    if natural > box.h:
        p.issue(
            "overflow",
            "the timeline does not fit the scene",
            "show fewer events or shorten the labels",
        )
    extra = max(0.0, min(40.0, (box.h - natural) / max(n - 1, 1)))
    draw(chosen, True, gap + extra)


# --------------------------------------------------------------------------- table


def _draw_table(p: _Page, box: Box) -> None:
    data = p.scene.data
    cols = _sequence(data["columns"], p.where("columns"), 1, 8)
    heads, aligns = [], []
    for i, c in enumerate(cols):
        w = p.where(f"columns[{i}]")
        c = _mapping(c, w)
        heads.append(_string(c.get("label", ""), f"{w}.label", empty=True))
        align = c.get("align", "left")
        if align not in ("left", "right"):
            raise VideoError(f"{w}.align: {align!r} is not left or right")
        aligns.append(align)
    rows = []
    for r, row in enumerate(_sequence(data["rows"], p.where("rows"), 1, 60)):
        cells = _sequence(row, p.where(f"rows[{r}]"), len(cols), len(cols))
        rows.append(
            [
                _clean(c)
                if isinstance(c, str)
                else _clean(p.fmt(_number(c, p.where(f"rows[{r}][{j}]"))))
                for j, c in enumerate(cells)
            ]
        )
    limit_rows = 6 if p.narrow else 8
    if len(rows) > limit_rows or len(cols) > (4 if p.narrow else 6):
        p.issue(
            "table_size",
            f"{len(rows)} rows by {len(cols)} columns; the limit is {limit_rows} rows by "
            f"{4 if p.narrow else 6} columns on this canvas",
            "show the rows that carry the story, or split the table over two scenes",
        )
    pad = 24
    chosen = p.cv.sizes("body")[-1]
    widths: list[float] = []
    for size in dict.fromkeys([*p.cv.sizes("subhead"), *p.cv.sizes("body")]):
        hs = min(size, p.sz("label"))
        widths = [
            max(
                [lay.measure(_clean(heads[j]), hs, weight=500)]
                + [lay.measure(r[j], size, weight=500 if j == 0 else 400) for r in rows]
            )
            + 2 * pad
            for j in range(len(cols))
        ]
        row_h = size * 1.65
        if sum(widths) <= box.w and (len(rows) + 1) * row_h <= box.h:
            chosen = size
            break
    size = chosen
    hs = min(size, p.sz("label"))
    widths = [
        max(
            [lay.measure(_clean(heads[j]), hs, weight=500)]
            + [lay.measure(r[j], size, weight=500 if j == 0 else 400) for r in rows]
        )
        + 2 * pad
        for j in range(len(cols))
    ]
    row_h = size * 1.65
    if sum(widths) > box.w or (len(rows) + 1) * row_h > box.h:
        p.issue(
            "overflow",
            "the table does not fit the scene",
            "use fewer or shorter columns, or fewer rows",
        )
    extra = max(0.0, box.w - sum(widths))
    if aligns[0] == "left":
        widths[0] += extra
    else:
        widths = [w + extra / len(widths) for w in widths]
    xs = [box.x0]
    for w in widths[:-1]:
        xs.append(xs[-1] + w)
    y = box.y0
    head_base = p.baseline(y, hs, row_h / hs)
    for j, h in enumerate(heads):
        x = xs[j] + pad if aligns[j] == "left" else xs[j] + widths[j] - pad
        p.text(
            x, head_base, h, size=hs, fill="text_2", role="label",
            weight=500, anchor="start" if aligns[j] == "left" else "end",
            limit=widths[j] - 2 * pad,
        )  # fmt: skip
    y += row_h
    p.line(box.x0, y, box.x1, y, "line_strong", STROKES["axis"])
    for i, row in enumerate(rows):
        level = p.spread(i, len(rows))
        base = p.baseline(y, size, row_h / size)
        for j, cell in enumerate(row):
            color = "text"
            if aligns[j] == "right":
                direction = _direction_of(cell) if re.match(r"[+\u2212-]\s?\d", cell) else _FLAT
                color = {"up": "up", "down": "down"}.get(direction, "text")
            x = xs[j] + pad if aligns[j] == "left" else xs[j] + widths[j] - pad
            p.text(
                x, base, cell, size=size, fill=color, role="body",
                weight=500 if j == 0 else 400, anchor="start" if aligns[j] == "left" else "end",
                level=level, limit=widths[j] - 2 * pad,
            )  # fmt: skip
        y += row_h
        p.line(box.x0, y, box.x1, y, "line", STROKES["hair"], level=level)


# --------------------------------------------------------------------------- heatmap


def _heat_fill(tk: Mapping[str, str], scale: str, v: float) -> str:
    a = abs(v)
    t = next(step for limit, step in _HEAT_STEPS if a < limit)
    if scale == "corr":
        hue = tk["c1"] if v >= 0 else tk["c2"]
    else:
        hue = tk["up"] if v >= 0 else tk["down"]
    return blend(hue, tk["surface"], t)


def _draw_heatmap(p: _Page, box: Box) -> None:
    data = p.scene.data
    labels = [
        _string(v, p.where(f"labels[{i}]"))
        for i, v in enumerate(_sequence(data["labels"], p.where("labels"), 2, 30))
    ]
    n = len(labels)
    raw = _sequence(data["matrix"], p.where("matrix"), n, n)
    matrix = [
        [
            _number(v, p.where(f"matrix[{i}][{j}]"))
            for j, v in enumerate(_sequence(row, p.where(f"matrix[{i}]"), n, n))
        ]
        for i, row in enumerate(raw)
    ]
    scale = data.get("scale", "corr")
    if scale not in ("corr", "diverging"):
        raise VideoError(f"{p.where('scale')}: {scale!r} is not corr or diverging")
    if scale == "corr" and any(abs(v) > 1 + 1e-9 for row in matrix for v in row):
        raise VideoError(f"{p.where('matrix')}: correlations must lie between -1 and 1")
    peak = 1.0 if scale == "corr" else (max(abs(v) for row in matrix for v in row) or 1.0)
    limit = 6 if p.narrow else 8
    if n > limit:
        p.issue(
            "table_size",
            f"a {n} by {n} heatmap; the limit is {limit} by {limit} on this canvas",
            "show the instruments the story is about",
        )
    size = p.sz("tick")
    lead = LEADING["tick"]
    lab_cap = box.w * 0.28
    row_names = [lay.fit_text(_clean(s), lab_cap, [size], max_lines=1) for s in labels]
    lw = max(f.width for f in row_names) + 20
    legend_h = 0 if not p.narrow else size * lead + 64 + 16
    legend_w = 0 if p.narrow else 190
    head_h = size * lead + 12
    cw = min((box.w - lw - legend_w) / n, 170.0)
    ch = min((box.h - head_h - legend_h) / n, cw)
    gx = box.x0 + lw
    gy = box.y0 + head_h
    tk = p.tk
    for j, name in enumerate(labels):
        p.text(
            gx + (j + 0.5) * cw, p.baseline(box.y0, size, lead), name, size=size,
            fill="text_2", role="tick", anchor="middle", limit=cw, words=True,
        )  # fmt: skip
    for i in range(n):
        ybase = p.baseline(gy + i * ch + (ch - size * lead) / 2, size, lead)
        p.text(
            gx - 16, ybase, labels[i], size=size, fill="text_2", role="tick", anchor="end",
            limit=lw - 4,
        )  # fmt: skip
        for j in range(n):
            v = matrix[i][j]
            fill = _heat_fill(tk, scale, v / peak)
            p.rect(gx + j * cw + 2, gy + i * ch + 2, cw - 4, ch - 4, fill, rx=2)
            ink = max((tk["text"], tk["bg"]), key=lambda c, f=fill: contrast(c, f))
            p.text(
                gx + (j + 0.5) * cw, ybase, p.fmt(v, "number", 2), size=size, fill=ink, bg=fill,
                role="tick", anchor="middle", weight=500, limit=cw - 4, words=False,
            )  # fmt: skip
    samples = [-1.0, -0.55, -0.25, 0.0, 0.25, 0.55, 1.0]
    hi_text = p.fmt(peak, "number", 2, signed=True) if scale == "diverging" else "+1"
    lo_text = _clean(f"-{p.fmt(peak, 'number', 2)}") if scale == "diverging" else "\u22121"
    if p.narrow:
        sw = min(86.0, (box.w - 8) / 7)
        total = sw * 7
        ly = gy + n * ch + 24
        lx = box.x0 + (box.w - total) / 2
        for k, s in enumerate(samples):
            p.rect(lx + k * sw, ly, sw - 2, 40, _heat_fill(tk, scale, s))
        base = p.baseline(ly + 40 + 8, size, lead)
        p.text(lx, base, lo_text, size=size, fill="text_3", role="tick", words=False)
        p.text(
            lx + total / 2,
            base,
            "0",
            size=size,
            fill="text_3",
            role="tick",
            anchor="middle",
            words=False,
        )
        p.text(
            lx + total,
            base,
            hi_text,
            size=size,
            fill="text_3",
            role="tick",
            anchor="end",
            words=False,
        )
    else:
        lx = gx + n * cw + 56
        sh = min(56.0, max(24.0, n * ch / 7))
        ly = gy + (n * ch - 7 * sh) / 2
        for k, s in enumerate(reversed(samples)):
            p.rect(lx, ly + k * sh, 40, sh - 2, _heat_fill(tk, scale, s))
        for k, label in ((0, hi_text), (3, "0"), (6, lo_text)):
            p.text(
                lx + 56, ly + (k + 0.5) * sh + size * 0.35, label, size=size, fill="text_3",
                role="tick", words=False,
            )  # fmt: skip


# --------------------------------------------------------------------------- sources


def _short_url(url: str, max_chars: int) -> str:
    text = re.sub(r"^https?://(www\.)?", "", url).rstrip("/")
    if len(text) <= max_chars:
        return text
    host, _, path = text.partition("/")
    if len(host) + 2 <= max_chars and path:
        return f"{host}/\u2026"
    return text[: max(max_chars - 1, 1)] + "\u2026"


def _draw_sources(p: _Page, box: Box) -> None:
    raw = _sequence(p.scene.data["items"], p.where("items"), 1, 12)
    srcs = [p.sb.source(_string(s, p.where(f"items[{i}]"))) for i, s in enumerate(raw)]
    n = len(srcs)
    if n > 8:
        p.issue(
            "table_size",
            f"{n} sources; the limit is 8",
            "list the sources the numbers come from and link the rest in the description",
        )
    two = (not p.narrow) and n > 4
    per = math.ceil(n / 2) if two else n
    col_w = (box.w - p.cv.gutter * 2) / 2 if two else box.w
    steps = list(p.cv.sizes("body"))[1:] or list(p.cv.sizes("body"))
    msize = p.sz("meta")
    chosen = steps[-1]

    def row_height(size: int) -> float:
        return size * LEADING["body"] + msize * LEADING["meta"] + 24

    for size in steps:
        if per * row_height(size) - 24 <= box.h:
            chosen = size
            break
    if per * row_height(chosen) - 24 > box.h:
        p.issue(
            "overflow",
            "the sources do not fit the scene",
            "list fewer sources",
        )
    for i, s in enumerate(srcs):
        col, idx = divmod(i, per) if two else (0, i)
        x = box.x0 + col * (col_w + p.cv.gutter * 2)
        top = box.y0 + idx * row_height(chosen)
        level = p.spread(i, n)
        nf = p.fit(s.name, col_w, "body", 1, weight=600, steps=[chosen])
        y = p.block(nf, x, top, role="body", weight=600, level=level, limit=col_w)
        published = _clock(p, s.published) if s.published else ""
        max_chars = int(col_w / (0.61 * msize)) - (len(published) + 3 if published else 0)
        url = _short_url(s.url, max(max_chars, 8)) if s.url else ""
        meta = " \u00b7 ".join(x_ for x_ in (published, url) if x_)
        if meta:
            p.one(
                x,
                y,
                meta,
                size=msize,
                role="meta",
                fill="text_3",
                mono=True,
                level=level,
                limit=col_w,
                words=False,
            )
        p.line(
            x,
            top + row_height(chosen) - 12,
            x + col_w,
            top + row_height(chosen) - 12,
            "line",
            STROKES["hair"],
            level=level,
        )


# --------------------------------------------------------------------------- cover


def _key_figure(p: _Page) -> _Figure | None:
    for scene in p.sb.scenes:
        if scene.kind == "kpi":
            probe = _Page(p.sb, scene)
            items = scene.data.get("items")
            if isinstance(items, Sequence) and items:
                return _figure_items(probe, [items[0]], probe.where("items"), 1, 1)[0]
    for fact in p.sb.facts:
        if fact.kind not in ("text", "date") and fact.value is not None:
            return _Figure(fact.label, p.fmt(fact.value, fact.kind, fact.decimals), "", "", "")
    return None


def _draw_cover(p: _Page, box: Box) -> None:
    width = box.w if p.narrow else p.cv.column(0, 10)[1]
    hf = p.fit(p.sb.title, width, "display", 4, weight=600, balance=True)
    _accent_bar(p, box.x0, box.y0)
    y = p.block(hf, box.x0, box.y0 + 50, role="display", weight=600, limit=width)
    fig = _key_figure(p)
    if fig:
        height = p.dry(lambda: _figure_stacked(p, fig, 0, 0, width, level=1)[0])
        _figure_stacked(p, fig, box.x0, max(y + 32, box.y1 - height), width, level=1)


def cover_svg(storyboard: Storyboard) -> str:
    """Thumbnail: the video title and the key figure (first KPI, else the first numeric fact)."""
    scene = Scene(id="cover", kind="title", duration=1.0, headline=storyboard.title, builds=1)
    page = _Page(storyboard, scene, None, caption_zone=False)
    page.box = _frame(page, None)
    _draw_cover(page, page.box)
    return _document(page, storyboard.title, scene_alt(storyboard, scene))


# --------------------------------------------------------------------------- compose and render

_DRAW = {
    "title": _draw_title,
    "kpi": _draw_kpi,
    "line": _draw_line,
    "bars": _draw_bars,
    "news": _draw_news,
    "timeline": _draw_timeline,
    "table": _draw_table,
    "callout": _draw_callout,
    "compare": _draw_compare,
    "heatmap": _draw_heatmap,
    "sources": _draw_sources,
    "outro": _draw_outro,
}


def _document(p: _Page, title: str, desc: str) -> str:
    cv = p.cv
    levels = sorted({lv for lv, _ in p.items})
    body: list[str] = []
    for lv in levels:
        chunk = [svg for level, svg in p.items if level == lv]
        if lv == 1:
            body.extend(chunk)
        else:
            body.append(f'<g data-build="{lv}">' + "".join(chunk) + "</g>")
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{cv.width}" height="{cv.height}" '
        f'viewBox="0 0 {cv.width} {cv.height}" role="img" xml:lang="{p.lang}">'
        f"<title>{escape(_clean(title))}</title><desc>{escape(_clean(desc))}</desc>"
    )
    group = f'<g font-family="{_attr(FONT_SANS)}" style="font-variant-numeric:tabular-nums">'
    return head + group + "\n".join(body) + "</g></svg>\n"


_BALANCED = ("bars", "news", "timeline", "table", "sources", "heatmap")


def _balance_shift(storyboard: Storyboard, scene: Scene, body: Box) -> float:
    """Downward shift that spreads a top-aligned scene's spare height (build independent)."""
    probe = _Page(storyboard, scene, None)
    probe.box = body
    probe._ymax = 0.0
    _DRAW[scene.kind](probe, body)
    spare = body.y1 - probe._ymax
    return round(min(96.0, spare * 0.35), 2) if spare > 8 else 0.0


def _shift_drawn(page: _Page, n_items: int, n_runs: int, dy: float) -> None:
    """Move everything drawn since ``n_items``/``n_runs`` down by ``dy`` px."""
    grouped: list[tuple[int, str]] = []
    for level, svg in page.items[n_items:]:
        if grouped and grouped[-1][0] == level:
            grouped[-1] = (level, grouped[-1][1] + svg)
        else:
            grouped.append((level, svg))
    page.items[n_items:] = [
        (level, f'<g transform="translate(0 {_n(dy)})">{svg}</g>') for level, svg in grouped
    ]
    for i in range(n_runs, len(page.runs)):
        page.runs[i] = replace(page.runs[i], y=page.runs[i].y + dy)


def compose_scene(
    storyboard: Storyboard,
    scene: Scene,
    *,
    build: int | None = None,
    caption: str | None = None,
) -> ScenePage:
    """Compose one frame: its SVG, text boxes and layout findings."""
    if scene.kind not in _DRAW:
        raise VideoError(f"scene {scene.id}: unknown kind {scene.kind!r}")
    if build is not None and (
        isinstance(build, bool) or not isinstance(build, int) or not 1 <= build <= scene.builds
    ):
        raise VideoError(f"build: {build!r} is not a whole number from 1 to {scene.builds}")
    if caption is not None and not isinstance(caption, str):
        raise VideoError("caption: expected text")
    page = _Page(storyboard, scene, build)
    content = _frame(page, caption)
    page.box = content
    if scene.kind != "title":
        body = _headline(page, content)
        page.box = body
    else:
        body = content
    shift = _balance_shift(storyboard, scene, body) if scene.kind in _BALANCED else 0.0
    n_items, n_runs = len(page.items), len(page.runs)
    _DRAW[scene.kind](page, body)
    if shift:
        _shift_drawn(page, n_items, n_runs, shift)
    title = scene.headline or storyboard.title
    return ScenePage(
        svg=_document(page, title, scene_alt(storyboard, scene)),
        runs=tuple(page.runs),
        issues=tuple(page.issues),
        canvas=page.cv,
        scene=scene,
    )


def render_scene_svg(
    storyboard: Storyboard,
    scene: Scene,
    *,
    build: int | None = None,
    caption: str | None = None,
) -> str:
    """Complete SVG document of ``scene`` at the storyboard's pixel size.

    ``build`` (1 to ``scene.builds``) draws the frame after that reveal step, ``None`` the final
    frame; ``caption`` burns a caption plate into the caption zone of the platform.
    """
    return compose_scene(storyboard, scene, build=build, caption=caption).svg


# --------------------------------------------------------------------------- alt text


def scene_alt(storyboard: Storyboard, scene: Scene) -> str:
    """Plain-text description of what a scene shows, from its data only."""
    p = _Page(storyboard, scene)
    d = scene.data
    t = p.t
    head = scene.headline.strip()
    kind = scene.kind
    parts: list[str] = []
    if kind == "title":
        parts = [
            t("Màn hình tiêu đề", "Title card"),
            head or storyboard.title,
            _clean(str(d.get("subtitle", ""))),
            p.fmt(storyboard.as_of, "date"),
        ]
    elif kind == "kpi":
        parts = [t("Số liệu chính", "Key figures"), head]
        for f in _figure_items(p, d["items"], p.where("items"), 1, 3):
            bits = [f.label, f.value, f.delta, f.context]
            parts.append(": ".join(b for b in (f.label, " ".join(x for x in bits[1:3] if x)) if b))
            if f.context:
                parts[-1] += f" ({f.context})"
    elif kind == "line":
        ld = _parse_line(p)
        parts = [t("Biểu đồ đường", "Line chart"), head]
        if ld.unit:
            parts.append(ld.unit)
        for s in ld.series:
            first, last = s.ys[0], s.ys[-1]
            lo, hi = min(s.ys), max(s.ys)
            when = (
                f"{_short_date(date.fromordinal(int(s.xs[0])), p.lang, storyboard.as_of)}"
                if ld.is_date
                else p.fmt(s.xs[0], "number", 0)
            )
            parts.append(
                t(
                    f"{s.name}: từ {p.fmt(first)} ({when}) đến {p.fmt(last)}, "
                    f"thấp nhất {p.fmt(lo)}, cao nhất {p.fmt(hi)}.",
                    f"{s.name}: from {p.fmt(first)} ({when}) to {p.fmt(last)}, "
                    f"low {p.fmt(lo)}, high {p.fmt(hi)}.",
                )
            )
        for x, label, _ in ld.annotations:
            day = (
                _short_date(date.fromordinal(int(x)), p.lang, storyboard.as_of)
                if ld.is_date
                else p.fmt(x)
            )
            parts.append(f"{day}: {label}")
    elif kind == "bars":
        parts = [t("Biểu đồ cột ngang xếp hạng", "Ranked bar chart"), head]
        raw = _sequence(d["items"], p.where("items"), 1, 40)
        rows = sorted(
            (
                (
                    _string(_mapping(r, "item").get("label"), "label"),
                    _number(_mapping(r, "item").get("value"), "value"),
                    str(_mapping(r, "item").get("display") or ""),
                )
                for r in raw
            ),
            key=lambda r: -r[1],
        )
        parts.append("; ".join(f"{a} {c or p.fmt(b)}" for a, b, c in rows) + ".")
    elif kind == "news":
        parts = [t("Tin tức", "News"), head]
        for it in _sequence(d["items"], p.where("items"), 1, 3):
            it = _mapping(it, "item")
            line = f"{it.get('headline', '')} ({it.get('source', '')})"
            if it.get("move"):
                line += f", {_move_chip(p, it['move'], 'move')[0]}"
            parts.append(line)
    elif kind == "timeline":
        parts = [t("Dòng thời gian", "Timeline"), head]
        for ev in _sequence(d["events"], p.where("events"), 2, 8):
            ev = _mapping(ev, "event")
            day = _short_date(_parse_day(ev.get("date"), "date"), p.lang, storyboard.as_of)
            parts.append(f"{day}: {ev.get('label', '')}")
    elif kind == "table":
        cols = [str(_mapping(c, "column").get("label", "")) for c in d["columns"]]
        parts = [t("Bảng", "Table"), head, t("Cột: ", "Columns: ") + ", ".join(cols)]
        parts.append(t(f"{len(d['rows'])} dòng.", f"{len(d['rows'])} rows."))
        for row in list(d["rows"])[:3]:
            parts.append(" | ".join(str(c) for c in row))
    elif kind == "callout":
        parts = [
            t("Phát biểu nổi bật", "Callout"),
            head,
            _clean(str(d["text"])),
            str(d.get("attribution", "")),
        ]
    elif kind == "compare":
        parts = [t("So sánh hai số liệu", "Comparison of two figures"), head]
        for k in ("left", "right"):
            f = _figure_items(p, [d[k]], p.where(k), 1, 1)[0]
            parts.append(f"{f.label}: {f.value}" + (f" ({f.context})" if f.context else ""))
    elif kind == "heatmap":
        labels = [str(v) for v in d["labels"]]
        parts = [t("Bản đồ nhiệt", "Heatmap"), head, ", ".join(labels)]
        best = None
        for i, row in enumerate(d["matrix"]):
            for j, v in enumerate(row):
                if i < j and (best is None or abs(v) > abs(best[0])):
                    best = (v, labels[i], labels[j])
        if best:
            parts.append(
                t(
                    f"Cặp có giá trị tuyệt đối lớn nhất: {best[1]} và {best[2]}, {p.fmt(best[0])}.",
                    f"Largest pair by absolute value: {best[1]} and {best[2]}, {p.fmt(best[0])}.",
                )
            )
    elif kind == "sources":
        parts = [t("Nguồn dữ liệu", "Sources"), head]
        for sid in d["items"]:
            s = storyboard.source(str(sid))
            parts.append(", ".join(x for x in (s.name, s.published, s.url) if x))
    else:
        parts = [t("Màn hình kết", "Closing card"), head, _clean(str(d["disclaimer"]))]
    text = " ".join(_clean(x).strip() for x in parts if x and str(x).strip())
    return text if text.endswith((".", "!", "?")) else text + "."
