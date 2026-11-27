"""SVG to PNG rasterizer: PNG validity, pixel semantics, every chart type, determinism, guards."""

from __future__ import annotations

import struct
import zlib

import pytest

from vietquant.viz import svg as vsvg
from vietquant.viz.raster import svg_to_png

NS = 'xmlns="http://www.w3.org/2000/svg"'


def decode(png: bytes):
    """Tiny stdlib PNG decoder (8-bit RGB, no interlace); verifies every CRC."""
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, ihdr = 8, b"", None
    while pos < len(png):
        (length,) = struct.unpack(">I", png[pos : pos + 4])
        kind = png[pos + 4 : pos + 8]
        data = png[pos + 8 : pos + 8 + length]
        (crc,) = struct.unpack(">I", png[pos + 8 + length : pos + 12 + length])
        assert crc == zlib.crc32(kind + data) & 0xFFFFFFFF
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", data)
        elif kind == b"IDAT":
            idat += data
        pos += 12 + length
    assert ihdr is not None
    w, h, depth, ctype, _, _, interlace = ihdr
    assert (depth, ctype, interlace) == (8, 2, 0)
    raw = zlib.decompress(idat)
    stride = w * 3
    rows, prev = [], bytes(stride)
    for y in range(h):
        line = raw[y * (stride + 1) : (y + 1) * (stride + 1)]
        ft, cur = line[0], bytearray(line[1:])
        for i in range(stride):
            a = cur[i - 3] if i >= 3 else 0
            b = prev[i]
            c = prev[i - 3] if i >= 3 else 0
            if ft == 1:
                cur[i] = (cur[i] + a) & 255
            elif ft == 2:
                cur[i] = (cur[i] + b) & 255
            elif ft == 3:
                cur[i] = (cur[i] + ((a + b) >> 1)) & 255
            elif ft == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pred = a if pa <= pb and pa <= pc else (b if pb <= pc else c)
                cur[i] = (cur[i] + pred) & 255
        rows.append(bytes(cur))
        prev = bytes(cur)
    return w, h, rows


def px(rows, x, y):
    return tuple(rows[y][x * 3 : x * 3 + 3])


def render(body: str, w=100, h=60, **kw):
    png = svg_to_png(f'<svg {NS} width="{w}" height="{h}">{body}</svg>', **kw)
    return decode(png)


def ink_bbox(rows, bg=(255, 255, 255)):
    xs, ys = [], []
    for y, row in enumerate(rows):
        for x in range(len(row) // 3):
            if tuple(row[x * 3 : x * 3 + 3]) != bg:
                xs.append(x)
                ys.append(y)
    return (min(xs), min(ys), max(xs), max(ys)) if xs else None


def test_png_structure_and_size():
    w, h, rows = render("", 37, 21, scale=2)
    assert (w, h) == (74, 42)
    assert len(rows) == 42 and px(rows, 0, 0) == (255, 255, 255)


def test_viewbox_and_background():
    png = svg_to_png(f'<svg {NS} viewBox="0 0 50 30"/>', scale=2, background="#102030")
    w, h, rows = decode(png)
    assert (w, h) == (100, 60) and px(rows, 5, 5) == (0x10, 0x20, 0x30)


def test_rect_fill_and_corner_background():
    _, _, rows = render('<rect x="20" y="10" width="40" height="30" fill="#ff0000"/>')
    assert px(rows, 40, 25) == (255, 0, 0)
    assert px(rows, 2, 2) == (255, 255, 255)
    assert px(rows, 19, 25) == (255, 255, 255) and px(rows, 20, 25) == (255, 0, 0)


def test_fill_opacity_blends():
    _, _, rows = render('<rect width="100" height="60" fill="#000000" fill-opacity="0.5"/>')
    assert all(abs(c - 128) <= 1 for c in px(rows, 10, 10))
    _, _, rows = render(
        '<g opacity="0.5"><rect width="100" height="60" fill="#0000ff" fill-opacity="0.5"/></g>'
    )
    assert px(rows, 10, 10) == (191, 191, 255)


def test_line_pixels_darker_and_antialiased():
    _, _, rows = render('<line x1="5" y1="5" x2="95" y2="55" stroke="#000000" stroke-width="2"/>')
    assert px(rows, 50, 30)[0] < 40
    assert px(rows, 90, 10) == (255, 255, 255)
    edge = {px(rows, x, 30)[0] for x in range(44, 57)}
    assert any(0 < v < 255 for v in edge)  # partial coverage somewhere around the line


def test_polygon_and_circle_and_polyline():
    _, _, rows = render(
        '<polygon points="10,10 50,10 30,50" fill="#00ff00"/>'
        '<circle cx="80" cy="30" r="10" fill="#0000ff"/>'
        '<polyline points="0,58 100,58" fill="none" stroke="#000" stroke-width="2"/>'
    )
    assert px(rows, 30, 20) == (0, 255, 0)
    assert px(rows, 80, 30) == (0, 0, 255)
    assert px(rows, 80, 17) == (255, 255, 255)
    assert px(rows, 50, 58)[0] < 40


def test_dasharray_leaves_gaps():
    _, _, rows = render(
        '<line x1="0" y1="30" x2="100" y2="30" stroke="#000" stroke-width="2" '
        'stroke-dasharray="10 10"/>'
    )
    states = [px(rows, x, 30)[0] < 128 for x in range(100)]
    assert any(states) and not all(states)


def test_clip_path_clips():
    body = (
        '<clipPath id="c"><rect x="30" y="10" width="20" height="20"/></clipPath>'
        '<g clip-path="url(#c)"><rect width="100" height="60" fill="#ff0000"/></g>'
    )
    _, _, rows = render(body)
    assert px(rows, 40, 20) == (255, 0, 0)
    assert px(rows, 10, 20) == (255, 255, 255)
    assert px(rows, 40, 40) == (255, 255, 255)


def test_translate_transform():
    _, _, rows = render('<g transform="translate(50 30)"><rect width="10" height="10"/></g>')
    assert px(rows, 55, 35) == (0, 0, 0) and px(rows, 5, 5) == (255, 255, 255)


def test_text_ink_and_anchor_end():
    body = '<text x="60" y="30" text-anchor="end" font-size="10" fill="#000000">Price</text>'
    _, _, rows = render(body, 100, 60)
    box = ink_bbox(rows)
    assert box is not None and box[2] <= 60 and box[0] > 15 and 18 <= box[1] <= 30
    _, _, rows = render(body.replace("end", "middle"))
    box = ink_bbox(rows)
    assert abs((box[0] + box[2]) / 2 - 60) <= 4


def test_rotated_text_is_vertical():
    body = (
        '<text transform="translate(20 30) rotate(-90)" text-anchor="middle" font-size="10" '
        'fill="#000">Return</text>'
    )
    _, _, rows = render(body, 60, 60)
    x0, y0, x1, y1 = ink_bbox(rows)
    assert y1 - y0 > 2 * (x1 - x0)  # tall, not wide
    assert abs((y0 + y1) / 2 - 30) <= 4
    assert x1 <= 21 and x0 >= 5


def test_vietnamese_text_renders_glyphs_not_boxes():
    def ink(text):
        _, _, rows = render(f'<text x="5" y="30" font-size="20" fill="#000">{text}</text>', 200, 50)
        return rows

    rows = ink("Việt Nam")
    assert ink_bbox(rows) is not None
    # A fallback box would be a hollow rectangle: the glyph "ệ" must differ from "◻" boxes of the
    # missing-glyph renderer, so compare with a code point that no font has.
    assert ink("Việt Nam") != ink("\U0001f600iệt Nam")
    assert ink("ệ") != ink("\U0001f600")
    bold = render('<text x="5" y="30" font-size="13" font-weight="600">Việt</text>', 120, 50)[2]
    assert ink_bbox(bold) is not None


def _charts():
    xs = list(range(60))
    return {
        "line": vsvg.line_chart({"a": [i % 7 for i in xs], "b": [i % 5 for i in xs]}, x=xs),
        "area": vsvg.area_chart([i % 9 - 3 for i in xs], x=xs, title="Area"),
        "bar": vsvg.bar_chart({"a": [1, -2, 3]}, ["Việt", "Nam", "x"]),
        "hist": vsvg.histogram([(i * 37 % 101) / 10 for i in range(300)], 12),
        "heat": vsvg.heatmap([[1, 0.2], [-0.5, 1]], ["a", "b"], ["a", "b"]),
        "scatter": vsvg.scatter(xs, [i % 11 for i in xs], y_label="rotated label"),
        "dark": vsvg.line_chart([1, 3, 2, 5], theme="dark"),
    }


@pytest.mark.parametrize("name", list(_charts()))
def test_every_chart_rasterizes_with_ink(name):
    chart = _charts()[name]
    png = chart.png(scale=1.5)
    w, h, rows = decode(png)
    assert (w, h) == (round(chart.width * 1.5), round(chart.height * 1.5))
    bg = px(rows, 0, 0)
    ink = sum(1 for row in rows for x in range(w) if tuple(row[x * 3 : x * 3 + 3]) != bg)
    assert ink > w * h * 0.01


def test_deterministic_bytes():
    chart = _charts()["line"]
    assert chart.png(2.0) == chart.png(2.0)
    assert svg_to_png(chart.svg, scale=1.0) == svg_to_png(chart.svg, scale=1.0)


def test_save_by_suffix(tmp_path):
    chart = vsvg.line_chart([1, 2, 3])
    p = chart.save(tmp_path / "sub" / "c.png")
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    s = chart.save(tmp_path / "c.svg")
    assert s.read_text(encoding="utf-8") == chart.svg


def test_guards():
    with pytest.raises(ValueError, match="megapixel"):
        svg_to_png(f'<svg {NS} width="5000" height="5000"/>')
    with pytest.raises(ValueError, match="megapixel"):
        svg_to_png(f'<svg {NS} width="800" height="600"/>', scale=8)
    for bad in ("<svg", "<!DOCTYPE svg><svg/>", f'<!DOCTYPE x [<!ENTITY e "v">]><svg {NS}/>'):
        with pytest.raises(ValueError):
            svg_to_png(bad)
    with pytest.raises(ValueError):
        svg_to_png(f'<svg {NS} width="10" height="10"/>', scale=0)
    with pytest.raises(ValueError):
        svg_to_png(f"<svg {NS}/>")


def test_unknown_content_is_skipped():
    body = '<foo bar="1"><blink/></foo><path d="M0 0L10 10"/><rect width="oops" height="5"/>'
    w, h, rows = render(body + '<rect width="10" height="10" fill="#f00" weird="1"/>')
    assert px(rows, 5, 5) == (255, 0, 0)
