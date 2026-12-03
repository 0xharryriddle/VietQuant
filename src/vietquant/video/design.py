"""Design tokens, canvases and colour maths for VietQuant videos (contract: docs/video-design.md).

This module holds every constant a frame is drawn from: the dark and light colour tokens (the
interface palette of ``docs/design.md``, neutrals at hue 165, one fountain-pen blue accent,
Okabe-Ito derived series colours), the type scale per canvas family, the spacing and stroke
scales, the motion timings, the 12/6-column grid and the platform safe boxes.  ``contrast`` is
the WCAG 2.2 relative-luminance ratio.

Honest limits: the safe boxes are conservative working values.  TikTok's and Meta's are taken
from their published ad safe-zone templates and percentages, YouTube's and X's are design
estimates for the player controls, and platforms change their interfaces, so a posted video
should be previewed once in the app.  Colour maths works on 8-bit sRGB hex strings only.
"""

from __future__ import annotations

from dataclasses import dataclass

from vietquant.video.storyboard import FORMATS, PLATFORMS, THEMES, VideoError

__all__ = [
    "FONT_MONO",
    "FONT_SANS",
    "LEADING",
    "MOTION",
    "RADII",
    "SPACING",
    "STROKES",
    "TOKENS",
    "TYPE_SCALE",
    "Box",
    "Canvas",
    "blend",
    "canvas",
    "contrast",
    "luminance",
    "series_color",
    "tokens",
]

FONT_SANS = (
    "Be Vietnam Pro, Inter, Noto Sans, -apple-system, BlinkMacSystemFont, Segoe UI, "
    "Helvetica Neue, Arial, sans-serif"
)
FONT_MONO = (
    "ui-monospace, SF Mono, Cascadia Mono, Segoe UI Mono, Menlo, Consolas, DejaVu Sans Mono, "
    "monospace"
)

#: theme -> token name -> hex colour (docs/video-design.md, Tokens)
TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#141715",
        "surface": "#1a1e1c",
        "sunken": "#0f1211",
        "line": "#2d322f",
        "line_strong": "#676e6a",
        "text": "#e3eae6",
        "text_2": "#b2b9b6",
        "text_3": "#8d9491",
        "accent": "#73b0ee",
        "accent_soft": "#21374e",
        "accent_fg": "#141715",
        "up": "#65c67d",
        "up_soft": "#1c3121",
        "down": "#f0796b",
        "down_soft": "#3f221f",
        "warn": "#e3b667",
        "warn_soft": "#382c15",
        "bench": "#7b827f",
        "c1": "#73b0ee",
        "c2": "#f3ae58",
        "c3": "#64c6ad",
        "c4": "#d991d2",
        "c5": "#b4c96d",
        "c6": "#a39bda",
        "c7": "#ee8266",
    },
    "light": {
        "bg": "#f4f8f6",
        "surface": "#fcfdfc",
        "sunken": "#edf1ef",
        "line": "#d9dedb",
        "line_strong": "#878e8b",
        "text": "#19201d",
        "text_2": "#4a524e",
        "text_3": "#676e6a",
        "accent": "#155aa7",
        "accent_soft": "#e0ecfc",
        "accent_fg": "#ffffff",
        "up": "#21763c",
        "up_soft": "#e3f6e6",
        "down": "#b6322b",
        "down_soft": "#ffe9e5",
        "warn": "#915c08",
        "warn_soft": "#fdf1d8",
        "bench": "#818885",
        "c1": "#1666aa",
        "c2": "#d27908",
        "c3": "#178771",
        "c4": "#a04c9a",
        "c5": "#778a2d",
        "c6": "#554a88",
        "c7": "#ab3415",
    },
}

#: 4 to 96 px spacing scale (docs/video-design.md, Space)
SPACING = (4, 8, 12, 16, 24, 32, 48, 64, 96)
RADII = {"chip": 4, "card": 6}
#: stroke widths in px at 1080p
STROKES = {"hair": 2, "axis": 3, "series": 6, "bench": 4, "leader": 2, "marker": 8}
#: build timings in ms and the ease-out curve
MOTION = {
    "min_ms": 300,
    "max_ms": 600,
    "line_ms": 600,
    "bar_ms": 400,
    "rise_px": 12,
    "easing": "cubic-bezier(0.23, 1, 0.32, 1)",
}

#: line height per role, as a multiple of the font size
LEADING = {
    "figure": 1.1,
    "display": 1.18,
    "headline": 1.22,
    "statement": 1.2,
    "subhead": 1.3,
    "body": 1.35,
    "label": 1.3,
    "kicker": 1.3,
    "caption": 1.3,
    "tick": 1.3,
    "meta": 1.3,
}

#: canvas family -> role -> font sizes in px, largest first
TYPE_SCALE: dict[str, dict[str, tuple[int, ...]]] = {
    "landscape": {
        "figure": (176, 144, 112, 96, 80),
        "display": (96, 84, 72, 64),
        "headline": (64, 56, 52, 48),
        "statement": (80, 68, 60, 52, 48),
        "subhead": (40, 36, 32),
        "body": (36, 32, 30, 28),
        "label": (32, 30, 28),
        "kicker": (36, 32, 28),
        "caption": (44, 40, 36),
        "tick": (30, 28),
        "meta": (28,),
    },
    "narrow": {
        "figure": (200, 160, 128, 104, 88),
        "display": (112, 96, 84, 72),
        "headline": (64, 58, 52, 48),
        "statement": (88, 76, 68, 60, 52),
        "subhead": (48, 44, 40),
        "body": (42, 38, 36, 34),
        "label": (38, 36, 34),
        "kicker": (40, 36, 34),
        "caption": (44, 40, 38, 36),
        "tick": (36, 34),
        "meta": (34,),
    },
}

_MIN_FONT = {"landscape": 28, "narrow": 34}
# top, right, bottom, left design margins per format
_MARGINS = {
    "landscape": (72, 96, 72, 96),
    "portrait": (96, 72, 120, 72),
    "square": (72, 72, 96, 72),
    "feed": (72, 72, 96, 72),
}
_GRID = {"landscape": (12, 32), "portrait": (6, 24), "square": (6, 24), "feed": (6, 24)}
# (platform, format) -> keep-out top, right, bottom, left (docs/video-design.md, Safe zones)
_KEEP_OUT = {
    ("tiktok", "portrait"): (240, 160, 660, 120),
    ("reels", "portrait"): (270, 65, 672, 65),
    ("shorts", "portrait"): (288, 192, 672, 48),
    ("reels", "feed"): (0, 0, 96, 0),
    ("youtube", "landscape"): (0, 0, 96, 0),
    ("x", "landscape"): (0, 0, 96, 0),
    ("x", "square"): (0, 0, 96, 0),
    ("x", "feed"): (0, 0, 96, 0),
}


@dataclass(frozen=True)
class Box:
    """An axis-aligned rectangle in canvas pixels, y measured from the top."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    def contains(self, other: Box, tol: float = 0.5) -> bool:
        return (
            other.x0 >= self.x0 - tol
            and other.y0 >= self.y0 - tol
            and other.x1 <= self.x1 + tol
            and other.y1 <= self.y1 + tol
        )

    def intersects(self, other: Box, tol: float = 0.5) -> bool:
        return (
            other.x0 < self.x1 - tol
            and other.x1 > self.x0 + tol
            and other.y0 < self.y1 - tol
            and other.y1 > self.y0 + tol
        )


@dataclass(frozen=True)
class Canvas:
    """One output frame: pixel size, safe box, grid and type scale for a format and platform."""

    format: str
    platform: str
    width: int
    height: int
    safe: Box
    columns: int
    gutter: int

    @property
    def family(self) -> str:
        """``landscape`` for 1920 wide frames, ``narrow`` for the 1080 wide ones."""
        return "landscape" if self.width > self.height else "narrow"

    @property
    def min_font(self) -> int:
        return _MIN_FONT[self.family]

    @property
    def column_width(self) -> float:
        return (self.safe.w - (self.columns - 1) * self.gutter) / self.columns

    def column(self, index: int, span: int = 1) -> tuple[float, float]:
        """``(x, width)`` of ``span`` columns starting at column ``index`` (0-based)."""
        if index < 0 or span < 1 or index + span > self.columns:
            raise ValueError(f"columns {index}+{span} are outside the {self.columns}-column grid")
        col = self.column_width
        return self.safe.x0 + index * (col + self.gutter), span * col + (span - 1) * self.gutter

    def sizes(self, role: str) -> tuple[int, ...]:
        """Font sizes of ``role`` in px, largest first."""
        try:
            return TYPE_SCALE[self.family][role]
        except KeyError:
            raise ValueError(f"unknown type role {role!r}") from None

    def size(self, role: str, step: int = 0) -> int:
        """Font size of ``role`` at ``step`` (0 = largest), clamped to the smallest step."""
        sizes = self.sizes(role)
        return sizes[min(max(step, 0), len(sizes) - 1)]

    def leading(self, role: str) -> float:
        return LEADING[role]


def canvas(format: str, platform: str = "generic") -> Canvas:
    """Canvas of ``format`` (``FORMATS``) for ``platform`` (``PLATFORMS``) with its safe box."""
    if format not in FORMATS:
        raise VideoError(f"format: {format!r} is not one of {', '.join(FORMATS)}")
    if platform not in PLATFORMS:
        raise VideoError(f"platform: {platform!r} is not one of {', '.join(PLATFORMS)}")
    if format not in PLATFORMS[platform]["formats"]:
        allowed = ", ".join(PLATFORMS[platform]["formats"])
        raise VideoError(f"format: {platform} takes {allowed}, not {format}")
    width, height = FORMATS[format]
    margin = _MARGINS[format]
    keep = _KEEP_OUT.get((platform, format), (0, 0, 0, 0))
    top, right, bottom, left = (max(m, k) for m, k in zip(margin, keep, strict=True))
    columns, gutter = _GRID[format]
    return Canvas(
        format=format,
        platform=platform,
        width=width,
        height=height,
        safe=Box(left, top, width - right, height - bottom),
        columns=columns,
        gutter=gutter,
    )


def tokens(theme: str) -> dict[str, str]:
    """Colour tokens of ``theme`` (``dark`` or ``light``)."""
    if theme not in THEMES:
        raise VideoError(f"theme: {theme!r} is not one of {', '.join(THEMES)}")
    return TOKENS[theme]


def series_color(i: int, theme: str) -> str:
    """Colour ``c1`` to ``c7`` for the ``i``-th series (0-based); more than seven is an error."""
    if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < 7:
        raise VideoError(f"series index: {i!r} must be a whole number from 0 to 6")
    return tokens(theme)[f"c{i + 1}"]


def _rgb(color: str) -> tuple[int, int, int]:
    text = color.strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"colour {color!r} must be a #rrggbb hex string")
    try:
        return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)
    except ValueError:
        raise ValueError(f"colour {color!r} must be a #rrggbb hex string") from None


def luminance(color: str) -> float:
    """WCAG relative luminance of a ``#rrggbb`` colour, 0 (black) to 1 (white)."""
    lin = []
    for channel in _rgb(color):
        c = channel / 255
        lin.append(c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(fg: str, bg: str) -> float:
    """WCAG contrast ratio of two ``#rrggbb`` colours, 1 to 21."""
    a, b = luminance(fg), luminance(bg)
    hi, lo = (a, b) if a >= b else (b, a)
    return (hi + 0.05) / (lo + 0.05)


def blend(fg: str, bg: str, alpha: float) -> str:
    """``fg`` over ``bg`` at opacity ``alpha`` (0 to 1), as ``#rrggbb``."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha {alpha!r} must be between 0 and 1")
    f, b = _rgb(fg), _rgb(bg)
    return "#" + "".join(
        f"{round(x * alpha + y * (1 - alpha)):02x}" for x, y in zip(f, b, strict=True)
    )
