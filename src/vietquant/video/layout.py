"""Text measurement, wrapping, fitting and the layout audit for VietQuant video frames.

``measure`` estimates the width of a string from a per-character advance table that approximates
Be Vietnam Pro and Inter (Vietnamese letters take the width of their base letter, digits are
tabular, CJK and emoji are one em, mono is 0.61 em), ``wrap`` breaks lines greedily by words
without splitting a number, ``fit_text`` shrinks a text through the type-scale steps and reports
an overflow instead of clipping it, and ``layout_issues`` lays out every scene of a storyboard
(:mod:`vietquant.video.scenes`) and audits the text boxes against the safe box, the minimum
font size, contrast, overlap and the per-kind limits of ``docs/video-design.md``.

Honest limits: widths are an estimate calibrated to err about 3% wide.  The real font that a
browser or ffmpeg picks can differ by a few percent, so a text that passes with less than that
margin may still wrap differently on a machine with another fallback face.  Contrast is checked
for flat token colours; the caption plate is checked against the blend of plate and canvas, not
against video footage.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from vietquant.video.design import Box, Canvas, blend, canvas, contrast, tokens
from vietquant.video.storyboard import Issue, Storyboard

__all__ = [
    "ASCENT",
    "DESCENT",
    "DENSITY_LIMITS",
    "TextFit",
    "TextRun",
    "audit_runs",
    "fit_text",
    "layout_issues",
    "measure",
    "wrap",
]

#: ascent and descent of a text box as multiples of the font size (tone marks included)
ASCENT = 0.85
DESCENT = 0.25
#: calibration factor: the table is scaled up a little so that estimates err wide
_CAL = 1.03
_MONO_EM = 0.61
_LARGE_PX = 56

#: words on screen per scene kind (docs/video-design.md, Words on screen)
DENSITY_LIMITS = {
    "title": 24,
    "kpi": 40,
    "line": 45,
    "bars": 45,
    "news": 100,
    "timeline": 60,
    "table": 60,
    "callout": 36,
    "compare": 40,
    "heatmap": 40,
    "sources": 60,
    "outro": 45,
}

_ADVANCE: dict[str, float] = {}


def _fill(chars: str, em: float) -> None:
    for ch in chars:
        _ADVANCE[ch] = em


_fill(" ", 0.28)
_fill("\u00a0\u202f", 0.28)
_fill("0123456789", 0.62)
_fill("!", 0.30)
_fill('"', 0.42)
_fill("#", 0.64)
_fill("$", 0.62)
_fill("%", 0.86)
_fill("&", 0.74)
_fill("'\u2019\u2018", 0.24)
_fill("()[]", 0.34)
_fill("*", 0.44)
_fill("+<=>~\u2212\u00d7\u00b1\u2264\u2265", 0.60)
_fill(",;", 0.26)
_fill(".:\u00b7", 0.27)
_fill("-\u2010", 0.40)
_fill("\u2013", 0.58)
_fill("\u2014", 0.92)
_fill("/\\", 0.39)
_fill("?", 0.52)
_fill("@", 1.00)
_fill("^_`", 0.50)
_fill("{}", 0.36)
_fill("|", 0.26)
_fill("\u201c\u201d", 0.42)
_fill("\u2026", 1.00)
_fill("\u2022", 0.40)
_fill("\u00b0", 0.45)
_fill("\u20ab", 0.62)
_fill("\u2192\u25b2\u25bc", 0.80)
for _chars, _em in (
    ("A", 0.70), ("B", 0.66), ("C", 0.72), ("D", 0.74), ("E", 0.60), ("F", 0.58), ("G", 0.76),
    ("H", 0.74), ("I", 0.27), ("J", 0.50), ("K", 0.66), ("L", 0.56), ("M", 0.88), ("N", 0.75),
    ("O", 0.78), ("P", 0.64), ("Q", 0.78), ("R", 0.66), ("S", 0.62), ("T", 0.62), ("U", 0.73),
    ("V", 0.68), ("W", 1.00), ("X", 0.66), ("Y", 0.64), ("Z", 0.62),
    ("a", 0.56), ("b", 0.61), ("c", 0.56), ("d", 0.61), ("e", 0.58), ("f", 0.36), ("g", 0.61),
    ("h", 0.59), ("i", 0.26), ("j", 0.26), ("k", 0.55), ("l", 0.26), ("m", 0.90), ("n", 0.59),
    ("o", 0.60), ("p", 0.61), ("q", 0.61), ("r", 0.37), ("s", 0.52), ("t", 0.36), ("u", 0.59),
    ("v", 0.53), ("w", 0.80), ("x", 0.53), ("y", 0.53), ("z", 0.50),
    ("\u0110", 0.76), ("\u0111", 0.61),
):  # fmt: skip
    _ADVANCE[_chars] = _em

_WEIGHT_GAIN = 0.00022  # per weight unit above 400


def _is_wide(ch: str) -> bool:
    cp = ord(ch)
    if cp == 0xFE0F:
        return False
    return (
        unicodedata.east_asian_width(ch) in ("W", "F")
        or 0x1F000 <= cp <= 0x1FAFF
        or 0x2600 <= cp <= 0x27BF
    )


@lru_cache(maxsize=4096)
def _advance(ch: str) -> float:
    """Advance width of one NFC character in em (0 for combining marks)."""
    if unicodedata.combining(ch) or unicodedata.category(ch) in ("Cf", "Mn", "Me"):
        return 0.0
    known = _ADVANCE.get(ch)
    if known is not None:
        return known
    base = unicodedata.normalize("NFD", ch)[:1]
    if base != ch and base in _ADVANCE:
        return _ADVANCE[base]  # precomposed letter: width of the base letter
    if _is_wide(ch):
        return 1.0
    return 0.62 if ch.isalpha() else 0.6


def measure(text: str, size: float, *, weight: int = 400, mono: bool = False) -> float:
    """Estimated width in px of ``text`` at ``size`` px (single line, no wrapping)."""
    if mono:
        count = sum(1.0 if not _is_wide(c) else 1.6 for c in text if _advance(c) > 0 or c == " ")
        return count * _MONO_EM * size
    em = sum(_advance(c) for c in unicodedata.normalize("NFC", text))
    return em * size * _CAL * (1.0 + _WEIGHT_GAIN * (weight - 400))


_TOKEN = re.compile(r"\S+")
_HAS_DIGIT = re.compile(r"\d")


def _tokens(text: str) -> list[tuple[str, bool]]:
    """Words and whether each is unbreakable (contains a digit)."""
    return [(m.group(0), bool(_HAS_DIGIT.search(m.group(0)))) for m in _TOKEN.finditer(text)]


def _split_long(word: str, width: float, size: float, weight: int, mono: bool) -> list[str]:
    parts: list[str] = []
    cur = ""
    for ch in word:
        if cur and measure(cur + ch, size, weight=weight, mono=mono) > width:
            parts.append(cur)
            cur = ch
        else:
            cur += ch
    if cur:
        parts.append(cur)
    return parts


def _wrap_all(text: str, width: float, size: float, weight: int, mono: bool) -> list[str]:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        cur = ""
        for word, atomic in _tokens(paragraph):
            trial = f"{cur} {word}" if cur else word
            if measure(trial, size, weight=weight, mono=mono) <= width:
                cur = trial
                continue
            if cur:
                lines.append(cur)
                cur = ""
            if measure(word, size, weight=weight, mono=mono) <= width or atomic:
                cur = word  # numbers are never split; an over-wide one is reported as overflow
            else:
                *head, cur = _split_long(word, width, size, weight, mono)
                lines.extend(head)
        lines.append(cur)
    return [line for line in lines if line] or [""]


def wrap(
    text: str,
    width: float,
    size: float,
    *,
    weight: int = 400,
    max_lines: int | None = None,
    mono: bool = False,
) -> list[str]:
    """Greedy word wrap of ``text`` into lines of at most ``width`` px at ``size`` px.

    Tokens that contain a digit are never split.  A word longer than the width is broken by
    characters.  ``max_lines`` is a line clamp: the lines beyond it are cut and the last kept
    line ends in an ellipsis (use :func:`fit_text` to detect that text does not fit instead).
    """
    if width <= 0:
        raise ValueError("width must be positive")
    lines = _wrap_all(unicodedata.normalize("NFC", text), width, size, weight, mono)
    if max_lines is not None and len(lines) > max_lines:
        if max_lines < 1:
            raise ValueError("max_lines must be at least 1")
        kept = lines[:max_lines]
        last = kept[-1].rstrip()
        while last and measure(last + "\u2026", size, weight=weight, mono=mono) > width:
            last = last[:-1].rstrip()
        kept[-1] = last + "\u2026"
        return kept
    return lines


@dataclass(frozen=True)
class TextFit:
    """Result of :func:`fit_text`: lines, chosen font size and whether it still overflows."""

    lines: tuple[str, ...]
    size: int
    width: float  # widest line in px
    overflow: bool


def fit_text(
    text: str,
    width: float,
    sizes: Sequence[int],
    *,
    max_lines: int = 1,
    weight: int = 400,
    mono: bool = False,
    balance: bool = False,
) -> TextFit:
    """Largest size of ``sizes`` (descending) at which ``text`` fits ``max_lines`` lines.

    If even the smallest size does not fit, the text is wrapped at that size with every line
    kept (nothing is clipped) and ``overflow`` is true.  ``balance`` narrows the wrap width so
    that the lines have similar lengths, as CSS ``text-wrap: balance`` does.
    """
    if not sizes:
        raise ValueError("sizes must not be empty")
    text = unicodedata.normalize("NFC", text)
    lines: list[str] = []
    size = int(sizes[-1])
    for size in (int(s) for s in sizes):
        lines = _wrap_all(text, width, size, weight, mono)
        if len(lines) <= max_lines and _widest(lines, size, weight, mono) <= width + 0.01:
            return _finish(text, lines, width, size, weight, mono, balance, False)
    return _finish(text, lines, width, size, weight, mono, balance, True)


def _widest(lines: Sequence[str], size: float, weight: int, mono: bool) -> float:
    return max((measure(line, size, weight=weight, mono=mono) for line in lines), default=0.0)


def _finish(
    text: str,
    lines: list[str],
    width: float,
    size: int,
    weight: int,
    mono: bool,
    balance: bool,
    overflow: bool,
) -> TextFit:
    if balance and not overflow and len(lines) > 1:
        lo, hi = width * 0.4, width
        target = len(lines)
        for _ in range(14):
            mid = (lo + hi) / 2
            trial = _wrap_all(text, mid, size, weight, mono)
            if len(trial) <= target and _widest(trial, size, weight, mono) <= mid + 0.01:
                hi = mid
                lines = trial
            else:
                lo = mid
    return TextFit(
        lines=tuple(lines),
        size=size,
        width=_widest(lines, size, weight, mono),
        overflow=overflow or _widest(lines, size, weight, mono) > width + 0.01,
    )


# --------------------------------------------------------------------------- audit


@dataclass(frozen=True)
class TextRun:
    """One drawn line of text with everything the audit needs.

    ``y`` is the baseline; ``bg`` is the colour behind the text (a hex string); ``limit`` is
    the width of the container it must fit, or ``None``; ``words`` says whether the text counts
    towards the words-on-screen limit.
    """

    scene: str
    text: str
    x: float
    y: float
    size: float
    weight: int
    anchor: str
    mono: bool
    fg: str
    bg: str
    role: str
    width: float
    limit: float | None = None
    words: bool = True
    level: int = 1

    @property
    def box(self) -> Box:
        if self.anchor == "middle":
            x0 = self.x - self.width / 2
        elif self.anchor == "end":
            x0 = self.x - self.width
        else:
            x0 = self.x
        return Box(x0, self.y - ASCENT * self.size, x0 + self.width, self.y + DESCENT * self.size)

    @property
    def large(self) -> bool:
        return self.size >= _LARGE_PX


def _snippet(text: str, n: int = 40) -> str:
    return text if len(text) <= n else text[: n - 1] + "\u2026"


def audit_runs(runs: Sequence[TextRun], cv: Canvas, scene: str | None) -> list[Issue]:
    """Audit text runs against the canvas: font size, safe box, contrast, container, overlap."""
    found: dict[str, list[str]] = {}

    def note(code: str, text: str) -> None:
        found.setdefault(code, []).append(text)

    seen_pairs: set[tuple[str, str, bool]] = set()
    for run in runs:
        if run.size < cv.min_font:
            note("min_font", f"{run.size:g}px '{_snippet(run.text)}'")
        if not cv.safe.contains(run.box):
            b = run.box
            note(
                "safe_zone",
                f"'{_snippet(run.text)}' spans x {b.x0:.0f}-{b.x1:.0f}, y {b.y0:.0f}-{b.y1:.0f}",
            )
        need = 3.0 if run.large else 4.5
        ratio = contrast(run.fg, run.bg)
        if ratio < need and (run.fg, run.bg, run.large) not in seen_pairs:
            seen_pairs.add((run.fg, run.bg, run.large))
            note("contrast", f"{run.fg} on {run.bg} is {ratio:.2f}:1 for '{_snippet(run.text)}'")
        if run.limit is not None and run.width > run.limit + 0.5:
            note("overflow", f"'{_snippet(run.text)}' is {run.width:.0f}px in {run.limit:.0f}px")
    boxes = [(r, r.box) for r in runs if r.text.strip()]
    for i, (a, ba) in enumerate(boxes):
        for b, bb in boxes[i + 1 :]:
            if ba.intersects(bb, tol=1.0):
                note("overlap", f"'{_snippet(a.text, 24)}' and '{_snippet(b.text, 24)}'")
    issues: list[Issue] = []
    for code, items in found.items():
        message, fix = _MESSAGES[code]
        more = f" (+{len(items) - 1} more)" if len(items) > 1 else ""
        issues.append(
            Issue(
                code=code,
                severity="error",
                message=f"{message}: {items[0]}{more}",
                fix=fix,
                scene=scene,
            )
        )
    return issues


_MESSAGES = {
    "min_font": (
        "text is smaller than the minimum size",
        "use a size from the type scale; the smallest allowed is 28 px on landscape and 34 px "
        "on 1080-wide canvases",
    ),
    "safe_zone": (
        "text leaves the platform safe box",
        "shorten the text or move it inside the safe box (docs/video-design.md, Safe zones)",
    ),
    "contrast": (
        "text contrast is below the minimum",
        "use a text token that gives 4.5:1 (3:1 for numerals of 56 px or more) on this background",
    ),
    "overflow": (
        "text does not fit its box",
        "shorten the text, or split the scene so each scene states one idea",
    ),
    "overlap": (
        "two text boxes overlap",
        "reduce the number of labels or shorten them so every label has its own space",
    ),
}


def _words(runs: Sequence[TextRun]) -> int:
    total = 0
    for run in runs:
        if run.words and run.role not in ("caption", "meta"):
            total += sum(1 for w in run.text.split() if any(c.isalpha() for c in w))
    return total


def layout_issues(storyboard: Storyboard) -> list[Issue]:
    """Lay out every scene (final build) and return the audit findings, errors first."""
    from vietquant.video import scenes  # imported here: scenes imports this module

    cv = canvas(storyboard.format, storyboard.platform)
    tk = tokens(storyboard.theme)
    probe = scenes.caption_probe(storyboard)
    plate = blend(tk["sunken"], tk["bg"], scenes.PLATE_OPACITY)
    issues: list[Issue] = []
    caption_checked = False
    for scene in storyboard.scenes:
        page = scenes.compose_scene(storyboard, scene, caption=probe)
        issues.extend(page.issues)
        runs = page.runs
        issues.extend(audit_runs(runs, cv, scene.id))
        count = _words(runs)
        limit = DENSITY_LIMITS[scene.kind]
        if count > limit:
            issues.append(
                Issue(
                    code="text_density",
                    severity="warning",
                    message=f"{count} words on screen in a {scene.kind} scene; limit {limit}",
                    fix="cut the on-screen text to the takeaway and figures, or split the scene",
                    scene=scene.id,
                )
            )
        if not caption_checked:
            caption_checked = True
            if contrast(tk["text"], plate) < 4.5:  # pragma: no cover - tokens are fixed
                issues.append(
                    Issue(
                        code="contrast",
                        severity="error",
                        message="caption text on the plate is below 4.5:1",
                        fix="darken the caption plate",
                        scene=None,
                    )
                )
    issues.sort(key=lambda i: 0 if i.severity == "error" else 1)
    return issues
