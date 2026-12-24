"""Stdlib-only SVG to PNG rasterizer for the SVG subset that :mod:`vietquant.viz.svg` emits.

``svg_to_png(svg, scale=2.0)`` parses the document with :mod:`xml.etree.ElementTree` and paints
``svg``/``g``/``rect``/``line``/``polyline``/``polygon``/``circle``/``ellipse``/``text`` onto a
planar 8-bit RGB canvas: anti-aliased strokes (distance-coverage capsules with round joins),
anti-aliased polygon fills (4x vertical supersampling, exact horizontal coverage), exact-coverage
axis-aligned rectangles, correct alpha compositing, rectangular ``clipPath``, ``stroke-dasharray``
and ``translate``/``scale``/``rotate``/``matrix`` transforms.  Text uses embedded bitmap fonts; text
rotation is snapped to multiples of 90 degrees.  Unknown elements and attributes are skipped.
Equal input gives byte-identical PNG output.

Third-party data: the glyphs in ``_fonts.py`` come from the X11 *misc-fixed* bitmap fonts
(6x13, 6x13B, 9x18, 9x18B, 10x20), published as public domain ("Public domain font.  Share and
enjoy.") at https://gitlab.freedesktop.org/xorg/font/misc-misc.
"""

from __future__ import annotations

import base64
import math
import re
import struct
import unicodedata
import zlib
from xml.etree import ElementTree

__all__ = ["encode_png", "svg_to_png"]

MAX_PIXELS = 16_000_000
_SS = 4  # vertical sub-scanlines for polygon fills

# --------------------------------------------------------------------------- PNG


def encode_png(width: int, height: int, planes: tuple[bytearray, bytearray, bytearray]) -> bytes:
    """Encode three planar 8-bit channels as an RGB PNG (deterministic bytes)."""
    pix = bytearray(width * height * 3)
    pix[0::3], pix[1::3], pix[2::3] = planes
    stride = width * 3
    raw = bytearray((stride + 1) * height)
    for y in range(height):
        o = y * (stride + 1)
        raw[o + 1 : o + 1 + stride] = pix[y * stride : (y + 1) * stride]

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(data, zlib.crc32(kind)) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
        + chunk(b"IEND", b"")
    )


# --------------------------------------------------------------------------- colours / parsing

_NAMED = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "red": (255, 0, 0),
    "green": (0, 128, 0),
    "lime": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "orange": (255, 165, 0),
    "purple": (128, 0, 128),
    "gray": (128, 128, 128),
    "grey": (128, 128, 128),
    "silver": (192, 192, 192),
    "navy": (0, 0, 128),
    "teal": (0, 128, 128),
    "maroon": (128, 0, 0),
    "cyan": (0, 255, 255),
    "aqua": (0, 255, 255),
    "magenta": (255, 0, 255),
    "fuchsia": (255, 0, 255),
    "olive": (128, 128, 0),
    "pink": (255, 192, 203),
    "brown": (165, 42, 42),
    "currentcolor": (0, 0, 0),
}
_NUM = re.compile(r"[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
_FUNC = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")


def _floats(text: str) -> list[float]:
    return [float(m) for m in _NUM.findall(text or "")]


def _length(text: str | None, default: float) -> float:
    if not text:
        return default
    m = _NUM.match(text.strip())
    return float(m.group()) if m else default


def _color(text: str | None) -> tuple[tuple[int, int, int], float] | None:
    """``(rgb, alpha)`` or ``None`` for ``none``/``transparent``/unsupported paints."""
    if not text:
        return None
    t = text.strip().lower()
    if t in ("none", "transparent") or t.startswith("url("):
        return None
    if t.startswith("#"):
        h = t[1:]
        try:
            if len(h) in (3, 4):
                h = "".join(c * 2 for c in h)
            if len(h) == 6:
                return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)), 1.0
            if len(h) == 8:
                return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)), int(h[6:8], 16) / 255
        except ValueError:
            return None
        return None
    if t.startswith(("rgb(", "rgba(")):
        v = _floats(t[t.index("(") :])
        if len(v) >= 3:
            rgb = tuple(max(0, min(255, round(c))) for c in v[:3])
            return (rgb[0], rgb[1], rgb[2]), (max(0.0, min(1.0, v[3])) if len(v) > 3 else 1.0)
        return None
    named = _NAMED.get(t)
    return (named, 1.0) if named else None


Matrix = tuple[float, float, float, float, float, float]
_IDENT: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mul(m: Matrix, n: Matrix) -> Matrix:
    """``m`` after ``n`` (``n`` applies first)."""
    a, b, c, d, e, f = m
    p, q, r, s, t, u = n
    return (
        a * p + c * q,
        b * p + d * q,
        a * r + c * s,
        b * r + d * s,
        a * t + c * u + e,
        b * t + d * u + f,
    )


def _transform(text: str | None) -> Matrix:
    m = _IDENT
    for name, args in _FUNC.findall(text or ""):
        v = _floats(args)
        name = name.lower()
        if name == "translate" and v:
            n: Matrix = (1.0, 0.0, 0.0, 1.0, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale" and v:
            n = (v[0], 0.0, 0.0, v[1] if len(v) > 1 else v[0], 0.0, 0.0)
        elif name == "rotate" and v:
            t = math.radians(v[0])
            co, si = math.cos(t), math.sin(t)
            n = (co, si, -si, co, 0.0, 0.0)
            if len(v) >= 3:
                n = _mul((1.0, 0.0, 0.0, 1.0, v[1], v[2]), _mul(n, (1, 0, 0, 1, -v[1], -v[2])))
        elif name == "matrix" and len(v) == 6:
            n = (v[0], v[1], v[2], v[3], v[4], v[5])
        else:
            continue
        m = _mul(m, n)
    return m


def _apply(m: Matrix, x: float, y: float) -> tuple[float, float]:
    return m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]


# --------------------------------------------------------------------------- fonts

_REGULAR = (("6x13", 6), ("9x18", 9), ("10x20", 10))
_BOLD = (("6x13B", 6), ("9x18B", 9))
_FALLBACK = {"6x13B": "6x13", "9x18B": "9x18"}
_font_cache: dict[str, dict[int, tuple[int, int, int, int, int, list[tuple[int, int]]]]] = {}
_sprite_cache: dict[tuple, tuple[float, tuple[tuple[int, int, int], ...]]] = {}


def _load_font(name: str) -> dict[int, tuple[int, int, int, int, int, list[tuple[int, int]]]]:
    font = _font_cache.get(name)
    if font is not None:
        return font
    from vietquant.viz._fonts import DATA

    _, _, chunks = DATA[name]
    table = zlib.decompress(base64.b64decode("".join(chunks))).decode("ascii")
    font = {}
    for line in table.split("\n"):
        cp_s, dw_s, w_s, h_s, xo_s, yo_s, bits = line.split(",")
        w, h, xo, yo = int(w_s), int(h_s), int(xo_s), int(yo_s)
        nb = (w + 7) // 8
        pixels: list[tuple[int, int]] = []
        for row in range(h):
            value = int(bits[row * nb * 2 : (row + 1) * nb * 2] or "0", 16)
            top = nb * 8 - 1
            for col in range(w):
                if value >> (top - col) & 1:
                    pixels.append((xo + col, -(yo + h) + row))
        font[int(cp_s, 16)] = (int(dw_s), w, h, xo, yo, pixels)
    _font_cache[name] = font
    return font


def _glyph(name: str, ch: str) -> tuple[str, tuple[int, int, int, int, int, list]] | None:
    cp = ord(ch)
    for candidate in (name, _FALLBACK.get(name)):
        if candidate is not None:
            g = _load_font(candidate).get(cp)
            if g is not None:
                return candidate, g
    base = unicodedata.normalize("NFKD", ch)
    if base != ch and base:
        for sub in base:
            if not unicodedata.combining(sub):
                return _glyph(name, sub)
    return None


def _pick_font(eff: float, bold: bool) -> tuple[str, float]:
    """Best font for an effective pixel font size and its (integer or fractional) scale."""
    family = _BOLD if bold else _REGULAR
    target = 0.6 * eff  # the charts lay text out on a monospace 0.6 em advance
    best: tuple[float, str, int] | None = None
    for name, adv in family:
        for k in (1, 2, 3):
            ratio = adv * k / target
            # Pixel-doubled glyphs turn small dots into crosses ("2.00" reads as "2+00"), so a
            # native font up to ~35% narrower than the layout beats a doubled one.
            score = abs(math.log(ratio)) + (0.3 if k > 1 else 0.0)
            if best is None or score < best[0]:
                best = (score, name, k)
    assert best is not None
    score, name, k = best
    adv = dict(family)[name]
    if abs(math.log(adv * k / target)) <= math.log(1.35 if k == 1 else 1.1):
        return name, float(k)
    # Nothing close: resample the font whose native advance is nearest.
    name, adv = min(family, key=lambda e: abs(math.log(e[1] / target)))
    return name, round(target / adv, 3)


def _sprite(name: str, ch: str, f: float) -> tuple[float, tuple[tuple[int, int, int], ...]]:
    """``(advance, ((gx, gy, alpha256), ...))`` in the glyph frame (baseline origin, y down)."""
    key = (name, ch, f)
    hit = _sprite_cache.get(key)
    if hit is not None:
        return hit
    found = _glyph(name, ch)
    if found is None:
        adv_ref = _load_font(name)[ord("0")][0]
        hgt = _load_font(name)[ord("0")][2]
        adv = adv_ref * f
        w, h = max(2, round((adv_ref - 2) * f)), max(3, round(hgt * f))
        pts = [(x, -h) for x in range(w)] + [(x, -1) for x in range(w)]
        pts += [(0, -y) for y in range(1, h + 1)] + [(w - 1, -y) for y in range(1, h + 1)]
        out = (adv, tuple((x + 1, y, 256) for x, y in dict.fromkeys(pts)))
    else:
        _, (dw, _w, _h, _xo, _yo, pixels) = found
        if f == int(f):
            k = int(f)
            cells = (
                {(x * k + i, y * k + j): 256 for x, y in pixels for i in range(k) for j in range(k)}
                if k > 1
                else {(x, y): 256 for x, y in pixels}
            )
        else:
            acc: dict[tuple[int, int], float] = {}
            for x, y in pixels:
                fx0, fx1, fy0, fy1 = x * f, (x + 1) * f, y * f, (y + 1) * f
                for ty in range(math.floor(fy0), math.ceil(fy1)):
                    oy = min(ty + 1, fy1) - max(ty, fy0)
                    for tx in range(math.floor(fx0), math.ceil(fx1)):
                        ox = min(tx + 1, fx1) - max(tx, fx0)
                        acc[(tx, ty)] = acc.get((tx, ty), 0.0) + ox * oy
            cells = {}
            for p, cov in acc.items():
                a = round(min(1.0, cov * 1.2) * 256)
                if a >= 24:
                    cells[p] = a
        out = (dw * f, tuple((x, y, a) for (x, y), a in sorted(cells.items())))
    _sprite_cache[key] = out
    return out


# --------------------------------------------------------------------------- canvas


class _Canvas:
    def __init__(self, width: int, height: int, bg: tuple[int, int, int]) -> None:
        self.w, self.h = width, height
        red, green, blue = (bytearray(bytes((c,)) * (width * height)) for c in bg)
        self.planes = (red, green, blue)
        self._luts: dict[int, bytes] = {}

    def _lut(self, c: int, a: int) -> bytes:
        key = c << 9 | a
        lut = self._luts.get(key)
        if lut is None:
            lut = self._luts[key] = bytes(v + (((c - v) * a + 128) >> 8) for v in range(256))
        return lut

    def span(self, y: int, xa: int, xb: int, rgb: tuple[int, int, int], a: int) -> None:
        """Blend pixels ``[xa, xb)`` of row ``y`` (already clipped) with 0 < ``a`` <= 256."""
        lo = y * self.w + xa
        hi = y * self.w + xb
        if a >= 256:
            n = xb - xa
            for k, p in enumerate(self.planes):
                p[lo:hi] = bytes((rgb[k],)) * n
            return
        for k, p in enumerate(self.planes):
            p[lo:hi] = p[lo:hi].translate(self._lut(rgb[k], a))

    def pixel(self, i: int, rgb: tuple[int, int, int], a: int) -> None:
        r, g, b = self.planes
        if a >= 256:
            r[i], g[i], b[i] = rgb
            return
        v = r[i]
        r[i] = v + (((rgb[0] - v) * a + 128) >> 8)
        v = g[i]
        g[i] = v + (((rgb[1] - v) * a + 128) >> 8)
        v = b[i]
        b[i] = v + (((rgb[2] - v) * a + 128) >> 8)

    # ------------------------------------------------------------------ shapes

    def fill_rect(self, x0, y0, x1, y1, rgb, alpha, clip) -> None:
        cx0, cy0, cx1, cy1 = clip
        x0, y0, x1, y1 = (_snap(v) for v in (x0, y0, x1, y1))
        x0, y0, x1, y1 = max(x0, cx0), max(y0, cy0), min(x1, cx1), min(y1, cy1)
        if x1 <= x0 or y1 <= y0:
            return
        ix0, ix1 = int(x0), math.ceil(x1) - 1
        cols: list[tuple[int, int, float]] = []
        if ix0 == ix1:
            cols.append((ix0, ix0 + 1, x1 - x0))
        else:
            ml, mr = ix0, ix1 + 1
            if x0 > ix0:
                cols.append((ix0, ix0 + 1, ix0 + 1 - x0))
                ml = ix0 + 1
            if x1 < ix1 + 1:
                cols.append((ix1, ix1 + 1, x1 - ix1))
                mr = ix1
            if mr > ml:
                cols.append((ml, mr, 1.0))
        span = self.span
        for y in range(int(y0), math.ceil(y1)):
            vc = (min(y + 1, y1) - max(y, y0)) * alpha * 256
            for xa, xb, hc in cols:
                a = int(vc * hc + 0.5)
                if a > 0:
                    span(y, xa, xb, rgb, a)

    def fill_polygon(self, pts, rgb, alpha, clip) -> None:
        cx0, cy0, cx1, cy1 = clip
        n = len(pts)
        if n < 3:
            return
        ymin = max(min(p[1] for p in pts), cy0)
        ymax = min(max(p[1] for p in pts), cy1)
        if ymax <= ymin:
            return
        ss = _SS
        s_lo = math.ceil(ymin * ss - 0.5)
        s_hi = math.ceil(ymax * ss - 0.5) - 1
        if s_hi < s_lo:
            return
        cross: list[list[float]] = [[] for _ in range(s_hi - s_lo + 1)]
        for i in range(n):
            xa, ya = pts[i]
            xb, yb = pts[(i + 1) % n]
            if ya == yb:
                continue
            if ya > yb:
                xa, ya, xb, yb = xb, yb, xa, ya
            sa = max(s_lo, math.ceil(ya * ss - 0.5))
            sb = min(s_hi, math.ceil(yb * ss - 0.5) - 1)
            slope = (xb - xa) / (yb - ya)
            for s in range(sa, sb + 1):
                cross[s - s_lo].append(xa + ((s + 0.5) / ss - ya) * slope)
        first_row, last_row = s_lo // ss, s_hi // ss
        for row in range(first_row, last_row + 1):
            part: dict[int, float] = {}
            delta: dict[int, int] = {}
            for s in range(max(s_lo, row * ss), min(s_hi, row * ss + ss - 1) + 1):
                xs = cross[s - s_lo]
                if len(xs) < 2:
                    continue
                xs.sort()
                for j in range(0, len(xs) - 1, 2):
                    xa = min(max(xs[j], cx0), cx1)
                    xb = min(max(xs[j + 1], cx0), cx1)
                    if xb <= xa:
                        continue
                    ia, ib = int(xa), int(xb)
                    if ia == ib:
                        part[ia] = part.get(ia, 0.0) + (xb - xa)
                    else:
                        part[ia] = part.get(ia, 0.0) + (ia + 1 - xa)
                        part[ib] = part.get(ib, 0.0) + (xb - ib)
                        delta[ia + 1] = delta.get(ia + 1, 0) + 1
                        delta[ib] = delta.get(ib, 0) - 1
            self._flush_row(row, part, delta, rgb, alpha, cx1)

    def _flush_row(self, y, part, delta, rgb, alpha, limit) -> None:
        run = 0
        nxt = 0
        scale = alpha * 256 / _SS
        base = y * self.w
        for x in sorted(part.keys() | delta.keys()):
            end = min(x, limit)
            if run > 0 and end > nxt:
                a = min(256, int(run * scale + 0.5))
                if a > 0:
                    self.span(y, nxt, end, rgb, a)
            if x >= limit:
                break
            run += delta.get(x, 0)
            cov = run + part.get(x, 0.0)
            a = min(256, int(cov * scale + 0.5))
            if a > 0:
                self.pixel(base + x, rgb, a)
            nxt = x + 1

    def fill_circle(self, cx, cy, r, rgb, alpha, clip) -> None:
        cx0, cy0, cx1, cy1 = clip
        if r <= 0:
            return
        sqrt = math.sqrt
        pixel = self.pixel
        a_max = alpha * 256
        base_r = r - 0.5
        inner2 = base_r * base_r if base_r > 0 else -1.0
        outer = r + 0.5
        w = self.w
        for y in range(max(cy0, math.floor(cy - outer)), min(cy1, math.ceil(cy + outer))):
            dy = y + 0.5 - cy
            ho2 = outer * outer - dy * dy
            if ho2 <= 0:
                continue
            ho = sqrt(ho2)
            xl = max(cx0, math.floor(cx - ho))
            xr = min(cx1, math.ceil(cx + ho))
            h2 = inner2 - dy * dy
            if h2 > 0:
                hs = sqrt(h2)
                xs = max(cx0, math.ceil(cx - hs - 0.5))
                xe = min(cx1 - 1, math.floor(cx + hs - 0.5))
            else:
                xs, xe = xr, xr - 1
            if xe >= xs:
                a = int(a_max + 0.5)
                if a > 0:
                    self.span(y, xs, xe + 1, rgb, a)
                edge = list(range(xl, min(xs, xr))) + list(range(max(xe + 1, xl), xr))
            else:
                edge = list(range(xl, xr))
            for x in edge:
                ex = x + 0.5 - cx
                c = outer - sqrt(ex * ex + dy * dy)
                if c > 0:
                    a = int((c if c < 1 else 1) * a_max + 0.5)
                    if a > 0:
                        pixel(y * w + x, rgb, a)

    def stroke(self, pts, closed, hw, rgb, alpha, clip, dash=None) -> None:
        if dash:
            for piece in _dashes(pts, closed, dash):
                self._stroke_open(piece, hw, rgb, alpha, clip)
            return
        if closed and len(pts) > 2:
            pts = [*pts, pts[0]]
        self._stroke_open(pts, hw, rgb, alpha, clip)

    def _stroke_open(self, pts, hw, rgb, alpha, clip) -> None:
        cx0, cy0, cx1, cy1 = clip
        if not pts or cx1 <= cx0 or cy1 <= cy0:
            return
        w = self.w
        r = hw + 0.5
        r2 = r * r
        sqrt = math.sqrt
        mask: dict[int, float] = {}
        get = mask.get
        floor, ceil = math.floor, math.ceil
        segs = list(zip(pts, pts[1:], strict=False)) if len(pts) > 1 else [(pts[0], pts[0])]
        for (x1, y1), (x2, y2) in segs:
            if max(x1, x2) + r < cx0 or min(x1, x2) - r > cx1:
                continue
            if max(y1, y2) + r < cy0 or min(y1, y2) - r > cy1:
                continue
            dx, dy = x2 - x1, y2 - y1
            l2 = dx * dx + dy * dy
            inv = 1.0 / l2 if l2 > 1e-12 else 0.0
            y_a = max(cy0, floor(min(y1, y2) - r))
            y_b = min(cy1, ceil(max(y1, y2) + r))
            for y in range(y_a, y_b):
                yc = y + 0.5
                if dy != 0.0:
                    t0 = (yc - r - y1) / dy
                    t1 = (yc + r - y1) / dy
                    if t0 > t1:
                        t0, t1 = t1, t0
                    t0 = 0.0 if t0 < 0.0 else (1.0 if t0 > 1.0 else t0)
                    t1 = 0.0 if t1 < 0.0 else (1.0 if t1 > 1.0 else t1)
                    xa, xb = x1 + dx * t0, x1 + dx * t1
                    if xa > xb:
                        xa, xb = xb, xa
                else:
                    xa, xb = (x1, x2) if x1 < x2 else (x2, x1)
                x_a = max(cx0, floor(xa - r))
                x_b = min(cx1, ceil(xb + r))
                rowbase = y * w
                ey0 = yc - y1
                for x in range(x_a, x_b):
                    px = x + 0.5
                    ex0 = px - x1
                    t = (ex0 * dx + ey0 * dy) * inv
                    if t < 0.0:
                        t = 0.0
                    elif t > 1.0:
                        t = 1.0
                    ex = ex0 - t * dx
                    ey = ey0 - t * dy
                    d2 = ex * ex + ey * ey
                    if d2 < r2:
                        c = r - sqrt(d2)
                        if c > 1.0:
                            c = 1.0
                        k = rowbase + x
                        if c > get(k, 0.0):
                            mask[k] = c
        a_max = alpha * 256
        pixel = self.pixel
        for k, c in mask.items():
            a = int(c * a_max + 0.5)
            if a > 0:
                pixel(k, rgb, a)


def _snap(v: float) -> float:
    r = round(v)
    return float(r) if abs(v - r) < 1e-6 else v


def _dashes(pts, closed, pattern):
    """Split a path into dash pieces (open polylines); ``pattern`` is a cycled on/off list."""
    if closed and len(pts) > 2:
        pts = [*pts, pts[0]]
    pattern = [max(0.0, p) for p in pattern]
    if len(pattern) % 2:
        pattern = pattern * 2
    total = sum(pattern)
    if total <= 0:
        return [pts]
    length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:], strict=False))
    if length / total * len(pattern) > 20000:
        return [pts]
    pieces: list[list[tuple[float, float]]] = []
    idx, left, on = 0, pattern[0], True
    cur: list[tuple[float, float]] = [pts[0]] if pts else []
    for a, b in zip(pts, pts[1:], strict=False):
        seg = math.dist(a, b)
        pos = 0.0
        while seg - pos > left:
            pos += left
            t = pos / seg
            q = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if on:
                cur.append(q)
                pieces.append(cur)
            idx = (idx + 1) % len(pattern)
            left, on = pattern[idx], not on
            cur = [q] if on else []
        left -= seg - pos
        if on:
            cur.append(b)
    if on and len(cur) > 1:
        pieces.append(cur)
    return pieces


# --------------------------------------------------------------------------- renderer

_INHERIT = (
    "fill",
    "fill-opacity",
    "stroke",
    "stroke-opacity",
    "stroke-width",
    "stroke-dasharray",
    "font-size",
    "font-weight",
    "text-anchor",
)


_SHAPES = frozenset({"rect", "line", "polyline", "polygon", "circle", "ellipse", "text"})


def _local(tag: object) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _style(elem: ElementTree.Element, parent: dict) -> dict:
    attrs = elem.attrib
    declared = {k: v for k, v in attrs.items() if k in _INHERIT or k in ("opacity", "clip-path")}
    css = attrs.get("style")
    if css:
        for item in css.split(";"):
            key, _, value = item.partition(":")
            key = key.strip()
            if key in _INHERIT or key in ("opacity", "clip-path"):
                declared[key] = value.strip()
    if not declared:
        return parent
    style = dict(parent)
    style.pop("clip-path", None)
    op = declared.pop("opacity", None)
    if op is not None:
        style["_op"] = parent.get("_op", 1.0) * min(1.0, max(0.0, _length(op, 1.0)))
    style.update(declared)
    return style


class _Renderer:
    def __init__(self, canvas: _Canvas, root: ElementTree.Element) -> None:
        self.cv = canvas
        self.clips = {e.get("id"): e for e in root.iter() if _local(e.tag) == "clipPath"}

    def clip_box(self, style: dict, ctm: Matrix, clip: tuple) -> tuple:
        ref = style.get("clip-path")
        if not ref:
            return clip
        m = re.search(r"url\(\s*#([^)\s]+)\s*\)", ref)
        node = self.clips.get(m.group(1)) if m else None
        if node is None:
            return clip
        xs: list[float] = []
        ys: list[float] = []
        for child in node:
            tag = _local(child.tag)
            local = _mul(ctm, _transform(child.get("transform")))
            pts: list[tuple[float, float]] = []
            if tag == "rect":
                x, y = _length(child.get("x"), 0), _length(child.get("y"), 0)
                w, h = _length(child.get("width"), 0), _length(child.get("height"), 0)
                pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            elif tag in ("polygon", "polyline"):
                v = _floats(child.get("points", ""))
                pts = list(zip(v[0::2], v[1::2], strict=False))
            elif tag == "circle":
                cx, cy, r = (_length(child.get(k), 0) for k in ("cx", "cy", "r"))
                pts = [(cx - r, cy - r), (cx + r, cy + r)]
            for p in pts:
                px, py = _apply(local, *p)
                xs.append(px)
                ys.append(py)
        if not xs:
            return (0, 0, 0, 0)
        box = (round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys)))
        return (
            max(clip[0], box[0]),
            max(clip[1], box[1]),
            min(clip[2], box[2]),
            min(clip[3], box[3]),
        )

    def walk(self, elem, style, ctm, clip, depth=0) -> None:
        if depth > 64:
            return
        tag = _local(elem.tag)
        if tag in ("defs", "clipPath", "title", "desc", "metadata", "style", "script", "mask"):
            return
        if elem.get("display") == "none" or elem.get("visibility") == "hidden":
            return
        style = _style(elem, style)
        if elem.get("transform"):
            ctm = _mul(ctm, _transform(elem.get("transform")))
        clip = self.clip_box(style, ctm, clip)
        if clip[2] <= clip[0] or clip[3] <= clip[1]:
            return
        draw = getattr(self, "_" + tag, None) if tag in _SHAPES else None
        if tag in ("svg", "g", "a", "switch"):
            for child in elem:
                self.walk(child, style, ctm, clip, depth + 1)
        elif draw is not None:
            draw(elem, style, ctm, clip)

    # -- paint helpers

    @staticmethod
    def _paints(style, ctm):
        op = style.get("_op", 1.0)
        fill = _color(style.get("fill", "black"))
        stroke = _color(style.get("stroke", "none"))
        sk = math.sqrt(abs(ctm[0] * ctm[3] - ctm[1] * ctm[2]))
        fa = fs = 0.0
        if fill:
            fa = fill[1] * op * min(1.0, max(0.0, _length(style.get("fill-opacity"), 1.0)))
        if stroke:
            fs = stroke[1] * op * min(1.0, max(0.0, _length(style.get("stroke-opacity"), 1.0)))
        hw = _length(style.get("stroke-width"), 1.0) * sk / 2
        dash = None
        da = style.get("stroke-dasharray")
        if da and da.strip().lower() != "none":
            dash = [v * sk for v in _floats(da)] or None
        return (fill[0] if fill else None, fa), (stroke[0] if stroke else None, fs), hw, dash

    def _outline(self, pts, closed, style, ctm, clip) -> None:
        _, (srgb, sa), hw, dash = self._paints(style, ctm)
        if srgb is not None and sa > 0 and hw > 0:
            self.cv.stroke(pts, closed, hw, srgb, sa, clip, dash)

    def _poly(self, pts, style, ctm, clip, closed=True) -> None:
        (frgb, fa), _, _, _ = self._paints(style, ctm)
        if frgb is not None and fa > 0:
            self.cv.fill_polygon(pts, frgb, fa, clip)
        self._outline(pts, closed, style, ctm, clip)

    # -- elements

    def _rect(self, e, style, ctm, clip) -> None:
        x, y = _length(e.get("x"), 0.0), _length(e.get("y"), 0.0)
        w, h = _length(e.get("width"), 0.0), _length(e.get("height"), 0.0)
        if w <= 0 or h <= 0:
            return
        rx, ry = _length(e.get("rx"), -1.0), _length(e.get("ry"), -1.0)
        rx = ry if rx < 0 <= ry else rx
        ry = rx if ry < 0 <= rx else ry
        rx, ry = min(max(rx, 0.0), w / 2), min(max(ry, 0.0), h / 2)
        axis = abs(ctm[1]) < 1e-9 and abs(ctm[2]) < 1e-9 and ctm[0] > 0 and ctm[3] > 0
        if rx > 0 and ry > 0:
            pts = []
            for cx, cy, a0 in (
                (x + w - rx, y + ry, -90),
                (x + w - rx, y + h - ry, 0),
                (x + rx, y + h - ry, 90),
                (x + rx, y + ry, 180),
            ):
                for i in range(7):
                    t = math.radians(a0 + 90 * i / 6)
                    pts.append(_apply(ctm, cx + rx * math.cos(t), cy + ry * math.sin(t)))
            self._poly(pts, style, ctm, clip)
            return
        if not axis:
            pts = [
                _apply(ctm, px, py) for px, py in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
            ]
            self._poly(pts, style, ctm, clip)
            return
        (frgb, fa), (srgb, sa), hw, _ = self._paints(style, ctm)
        x0, y0 = _apply(ctm, x, y)
        x1, y1 = _apply(ctm, x + w, y + h)
        if frgb is not None and fa > 0:
            self.cv.fill_rect(x0, y0, x1, y1, frgb, fa, clip)
        if srgb is not None and sa > 0 and hw > 0:
            fr = self.cv.fill_rect
            fr(x0 - hw, y0 - hw, x1 + hw, y0 + hw, srgb, sa, clip)
            fr(x0 - hw, y1 - hw, x1 + hw, y1 + hw, srgb, sa, clip)
            if y1 - hw > y0 + hw:
                fr(x0 - hw, y0 + hw, x0 + hw, y1 - hw, srgb, sa, clip)
                fr(x1 - hw, y0 + hw, x1 + hw, y1 - hw, srgb, sa, clip)

    def _line(self, e, style, ctm, clip) -> None:
        p1 = _apply(ctm, _length(e.get("x1"), 0.0), _length(e.get("y1"), 0.0))
        p2 = _apply(ctm, _length(e.get("x2"), 0.0), _length(e.get("y2"), 0.0))
        _, (srgb, sa), hw, dash = self._paints(style, ctm)
        if srgb is None or sa <= 0 or hw <= 0:
            return
        if dash is None and abs(p1[1] - p2[1]) < 1e-9:  # horizontal, butt caps: exact coverage
            x0, x1 = sorted((p1[0], p2[0]))
            self.cv.fill_rect(x0, p1[1] - hw, x1, p1[1] + hw, srgb, sa, clip)
        elif dash is None and abs(p1[0] - p2[0]) < 1e-9:
            y0, y1 = sorted((p1[1], p2[1]))
            self.cv.fill_rect(p1[0] - hw, y0, p1[0] + hw, y1, srgb, sa, clip)
        else:
            self.cv.stroke([p1, p2], False, hw, srgb, sa, clip, dash)

    def _points(self, e, ctm):
        v = _floats(e.get("points", ""))
        return [_apply(ctm, a, b) for a, b in zip(v[0::2], v[1::2], strict=False)]

    def _polyline(self, e, style, ctm, clip) -> None:
        pts = self._points(e, ctm)
        if len(pts) < 2:
            return
        self._poly(pts, style, ctm, clip, closed=False)

    def _polygon(self, e, style, ctm, clip) -> None:
        pts = self._points(e, ctm)
        if len(pts) >= 2:
            self._poly(pts, style, ctm, clip)

    def _circle(self, e, style, ctm, clip) -> None:
        cx, cy = _apply(ctm, _length(e.get("cx"), 0.0), _length(e.get("cy"), 0.0))
        r = _length(e.get("r"), 0.0) * math.sqrt(abs(ctm[0] * ctm[3] - ctm[1] * ctm[2]))
        (frgb, fa), (srgb, sa), hw, _ = self._paints(style, ctm)
        if r <= 0:
            return
        if frgb is not None and fa > 0:
            self.cv.fill_circle(cx, cy, r, frgb, fa, clip)
        if srgb is not None and sa > 0 and hw > 0:
            n = max(12, min(96, int(r * 3)))
            ring = [
                (cx + r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n))
                for i in range(n)
            ]
            self.cv.stroke(ring, True, hw, srgb, sa, clip)

    def _ellipse(self, e, style, ctm, clip) -> None:
        cx, cy = _length(e.get("cx"), 0.0), _length(e.get("cy"), 0.0)
        rx, ry = _length(e.get("rx"), 0.0), _length(e.get("ry"), 0.0)
        if rx <= 0 or ry <= 0:
            return
        n = max(16, min(120, int(max(rx, ry) * 3)))
        pts = [
            _apply(
                ctm,
                cx + rx * math.cos(2 * math.pi * i / n),
                cy + ry * math.sin(2 * math.pi * i / n),
            )
            for i in range(n)
        ]
        self._poly(pts, style, ctm, clip)

    def _text(self, e, style, ctm, clip) -> None:
        (frgb, fa), _, _, _ = self._paints(style, ctm)
        if frgb is None or fa <= 0:
            return
        content = " ".join("".join(e.itertext()).split())
        if not content:
            return
        xs, ys = _floats(e.get("x", "0")), _floats(e.get("y", "0"))
        ox, oy = _apply(ctm, xs[0] if xs else 0.0, ys[0] if ys else 0.0)
        sk = math.sqrt(abs(ctm[0] * ctm[3] - ctm[1] * ctm[2]))
        eff = _length(style.get("font-size"), 16.0) * sk
        if eff < 2:
            return
        weight = str(style.get("font-weight", "normal")).strip().lower()
        bold = weight in ("bold", "bolder") or (weight.isdigit() and int(weight) >= 600)
        name, f = _pick_font(eff, bold)
        glyphs = []
        pen = 0.0
        for ch in content:
            if unicodedata.combining(ch) or unicodedata.category(ch) in ("Cc", "Cf"):
                continue
            adv, sprite = _sprite(name, ch, f)
            glyphs.append((pen, sprite))
            pen += adv
        anchor = str(style.get("text-anchor", "start")).strip()
        shift = -pen / 2 if anchor == "middle" else (-pen if anchor == "end" else 0.0)
        k = round(math.atan2(ctm[1], ctm[0]) / (math.pi / 2)) % 4
        ox, oy = math.floor(ox + 0.5), math.floor(oy + 0.5)
        cx0, cy0, cx1, cy1 = clip
        w = self.cv.w
        pixel = self.cv.pixel
        for pos, sprite in glyphs:
            gx0 = math.floor(pos + shift + 0.5)
            for gx, gy, a in sprite:
                gx += gx0
                if k == 0:
                    x, y = gx, gy
                elif k == 1:
                    x, y = -gy - 1, gx
                elif k == 2:
                    x, y = -gx - 1, -gy - 1
                else:
                    x, y = gy, -gx - 1
                x += ox
                y += oy
                if cx0 <= x < cx1 and cy0 <= y < cy1:
                    aa = int(a * fa + 0.5)
                    if aa > 0:
                        pixel(y * w + x, frgb, aa)


# --------------------------------------------------------------------------- entry point


def svg_to_png(svg: str, *, scale: float = 1.0, background: str | None = None) -> bytes:
    """Render ``svg`` (the subset :mod:`vietquant.viz.svg` emits) to PNG bytes.

    ``scale`` multiplies the document size; ``background`` (any colour this module parses) is
    painted first, default white, and the SVG's own background rect paints over it.  Raises
    :class:`ValueError` for malformed or DOCTYPE/entity-bearing input, a bad ``scale`` or
    ``background``, or output beyond 16 megapixels.
    """
    if not isinstance(svg, str):
        raise ValueError("svg must be text")
    if not isinstance(scale, int | float) or isinstance(scale, bool):
        raise ValueError("scale must be a number")
    if not (math.isfinite(scale) and 0 < scale <= 64):
        raise ValueError("scale must be in (0, 64]")
    low = svg.lower()
    if "<!doctype" in low or "<!entity" in low:
        raise ValueError("SVG with DOCTYPE or entity declarations is not accepted")
    bg = (255, 255, 255)
    if background is not None:
        parsed = _color(background)
        if parsed is None:
            raise ValueError("background must be an opaque colour such as '#ffffff'")
        bg = parsed[0]
    try:
        root = ElementTree.fromstring(svg.encode("utf-8"))
    except ElementTree.ParseError as exc:
        raise ValueError(f"invalid SVG: {exc}") from exc
    if _local(root.tag) != "svg":
        raise ValueError("root element must be <svg>")
    vb = _floats(root.get("viewBox", ""))
    vb = vb if len(vb) == 4 and vb[2] > 0 and vb[3] > 0 else None
    width = _length(root.get("width"), vb[2] if vb else 0.0)
    height = _length(root.get("height"), vb[3] if vb else 0.0)
    if not (width > 0 and height > 0 and math.isfinite(width) and math.isfinite(height)):
        raise ValueError("SVG needs positive width/height or a viewBox")
    pw, ph = max(1, round(width * scale)), max(1, round(height * scale))
    if pw * ph > MAX_PIXELS:
        raise ValueError(f"output {pw}x{ph} exceeds the {MAX_PIXELS // 1_000_000} megapixel limit")
    canvas = _Canvas(pw, ph, bg)
    vbx, vby, vbw, vbh = vb if vb else (0.0, 0.0, width, height)
    sx, sy = pw / vbw, ph / vbh
    ctm: Matrix = (sx, 0.0, 0.0, sy, -vbx * sx, -vby * sy)
    renderer = _Renderer(canvas, root)
    base: dict = {}
    renderer.walk(root, base, ctm, (0, 0, pw, ph))
    return encode_png(pw, ph, canvas.planes)
