"""Drawing surface of the scene frames: input parsing helpers, the page that collects SVG
items and text runs, and the frame furniture (footer, caption plate, headline)."""

from __future__ import annotations

import math
import re
import textwrap
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any
from xml.sax.saxutils import escape

from vietquant.studio.facts import format_value
from vietquant.video import layout as lay
from vietquant.video.brief import says_synthetic
from vietquant.video.design import (
    FONT_MONO,
    LEADING,
    RADII,
    Box,
    Canvas,
    blend,
    canvas,
    tokens,
)
from vietquant.video.storyboard import Issue, Scene, Storyboard, VideoError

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


def _synthetic_label(p: _Page, names: list[str]) -> str:
    """The label a frame of a synthetic storyboard (``meta.synthetic``) still needs, so that a
    single exported picture says so: empty when a source name printed in its footer does."""
    if not p.sb.meta.get("synthetic"):
        return ""
    if p.scene.kind != "outro" and any(says_synthetic(name) for name in names):
        return ""
    return p.t("Dữ liệu mô phỏng", "Synthetic data")


def _footer_text(p: _Page, names: list[str], short: bool = False, label: str = "") -> str:
    """The footer line, opening with ``label`` when given."""
    label = label + " \u00b7 " if label else ""
    asof = p.fmt(p.sb.as_of, "date")
    since = asof if short else p.t(f"đến {asof}", f"as of {asof}")
    kind = p.scene.kind
    if kind == "title":
        return f"{label}{asof} \u00b7 {', '.join(names) if names else 'VietQuant'}"
    if kind == "outro":
        credit = p.scene.data.get("credit")
        credit = (
            _string(credit, p.where("credit"))
            if credit is not None
            else p.t("Tạo bằng VietQuant", "Made with VietQuant")
        )
        return f"{label}{credit} \u00b7 {asof}"
    prefix = p.t("Nguồn", "Source")
    body = ", ".join(names) if names else p.t("tính toán của VietQuant", "VietQuant calculations")
    return f"{label}{prefix}: {body} \u00b7 {since}"


def _footer_lines(p: _Page) -> list[str]:
    """Footer lines: one line if possible (dropping "as of", then sources), else two lines."""
    names = [p.sb.source(s).name for s in p.scene.sources]
    size = p.sz("meta")
    width = p.cv.safe.w
    for short in (False, True):
        for k in range(len(names), 0, -1):
            shown = names[:k] + ([f"+{len(names) - k}"] if k < len(names) else [])
            text = _footer_text(p, shown, short, _synthetic_label(p, shown))
            if lay.measure(text, size, mono=True) <= width:
                return [text]
        if not names:
            text = _footer_text(p, [], short, _synthetic_label(p, []))
            if lay.measure(text, size, mono=True) <= width:
                return [text]
    label = _synthetic_label(p, names)
    full = _footer_text(p, names, True, label)
    fit = lay.fit_text(full, width, [size], max_lines=2, mono=True)
    if label and fit.overflow:  # its own line: the sources keep their two
        full = _footer_text(p, names, True)
        fit = lay.fit_text(full, width, [size], max_lines=2, mono=True)
    else:
        label = ""
    if fit.overflow:
        p.issue(
            "overflow",
            f"footer does not fit {width:.0f}px in 2 lines: '{full[:60]}'",
            "give the sources shorter names or list fewer of them in the scene",
        )
    return [*([label] if label else []), *fit.lines]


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
