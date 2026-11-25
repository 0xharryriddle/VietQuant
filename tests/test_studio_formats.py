"""Studio formats: canvases, templates, squarify (matplotlib extra)."""

from __future__ import annotations

import struct
import warnings
from datetime import date, timedelta

import pytest

pytest.importorskip("matplotlib")

from vietquant.studio import formats as F  # noqa: E402

CANVASES = (F.X_WIDE, F.PORTRAIT, F.STORY)
FRAME = F.Frame(
    "vi",
    date(2026, 3, 23),
    "dữ liệu mô phỏng",
    "ab12cd34" * 8,
    kicker="SAU PHIÊN 23/03",
    title="38 mã tăng, 15 mã giảm: độ rộng tốt nhất trong 12 phiên",
    subtitle="Thống kê theo ngày; ước tính",
    note="Ước tính theo vốn hóa",
    page="2/8",
)


def _series(n: int = 80, start: float = 100.0, drift: float = 0.3) -> list[tuple[date, float]]:
    return [
        (date(2025, 1, 2) + timedelta(days=i), start + drift * i + (i % 7) * 0.8 - 2)
        for i in range(n)
    ]


def _png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", data[16:24])


def _jpeg_size(data: bytes) -> tuple[int, int]:
    assert data[:2] == b"\xff\xd8"
    i = 2
    while i < len(data):
        assert data[i] == 0xFF
        marker = data[i + 1]
        length = struct.unpack(">H", data[i + 2 : i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2):
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            return width, height
        i += 2 + length
    raise AssertionError("no SOF marker")


def _renders(canvas: F.Canvas, fmt: str = "png") -> dict[str, bytes]:
    tiles = [
        F.Tile("VCB", 100, 0.03, "Ngân hàng"),
        F.Tile("CTG", 60, -0.02, "Ngân hàng", "floor"),
        F.Tile("VIC", 90, 0.069, "Bất động sản", "ceiling"),
        F.Tile("VHM", 40, 0.0, "Bất động sản"),
        F.Tile("FPT", 50, 0.011, "Công nghệ"),
    ]
    panels = [F.Panel(f"Mã {i}", _series(30, 100 + i), i == 0) for i in range(5)]
    cols = [F.Column("Đợt"), F.Column("Mức giảm", "pct", True), F.Column("Phiên", "int")]
    grid = [[0.05, -0.02, None], [-0.1, 0.03, 0.01]]
    return {
        "cover": F.cover(
            FRAME, big="-1,23%", big_caption="VN-Index", tone="down", canvas=canvas, fmt=fmt
        ),
        "line": F.annotated_line(
            FRAME,
            {"VN-Index": _series(), "VN30": _series(80, 90, 0.2)},
            highlight="VN-Index",
            annotations=[F.Annotation(date(2025, 2, 10), "Đỉnh gần nhất")],
            shade=[(date(2025, 1, 20), date(2025, 2, 1))],
            hlines=[110.0],
            canvas=canvas,
            fmt=fmt,
        ),
        "bars": F.ranked_bars(
            FRAME,
            [("VCB", 0.03), ("FPT", -0.02), ("HPG", 0.01)],
            highlight=["FPT"],
            canvas=canvas,
            fmt=fmt,
        ),
        "table": F.table_card(
            FRAME,
            cols,
            [["Đợt 1", -0.2, 120], ["Đợt 2", -0.12, 30]],
            highlight_rows=[0],
            canvas=canvas,
            fmt=fmt,
        ),
        "treemap": F.treemap(FRAME, tiles, canvas=canvas, fmt=fmt),
        "multiples": F.small_multiples(FRAME, panels, value_kind="number", canvas=canvas, fmt=fmt),
        "quilt": F.quilt(FRAME, ["2025", "2026"], ["T1", "T2", "T3"], grid, canvas=canvas, fmt=fmt),
        "versus": F.versus(
            FRAME,
            left=("Niềm tin", "Tăng tiếp", "đóng cửa tím trần"),
            right=("Dữ liệu", "-0,33%", "lợi suất ròng"),
            verdict="Dữ liệu không ủng hộ",
            canvas=canvas,
            fmt=fmt,
        ),
        "closing": F.closing(
            FRAME, lines=["Dữ liệu đóng cửa", "Lợi suất T+2"], canvas=canvas, fmt=fmt
        ),
    }


@pytest.mark.parametrize("canvas", CANVASES, ids=lambda c: c.name)
def test_exact_pixel_size_png(canvas: F.Canvas) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # missing glyphs (Vietnamese) would warn
        images = _renders(canvas)
    for name, data in images.items():
        assert _png_size(data) == (canvas.width, canvas.height), name


@pytest.mark.parametrize("canvas", CANVASES, ids=lambda c: c.name)
def test_exact_pixel_size_jpeg(canvas: F.Canvas) -> None:
    for name, data in _renders(canvas, "jpeg").items():
        assert _jpeg_size(data) == (canvas.width, canvas.height), name


def test_deterministic_bytes() -> None:
    for fmt in ("png", "jpeg"):
        a = _renders(F.STORY, fmt)
        b = _renders(F.STORY, fmt)
        assert a == b


def test_story_safe_zone_is_blank() -> None:
    from PIL import Image

    img = Image.open(
        __import__("io").BytesIO(F.closing(FRAME, lines=["a"], canvas=F.STORY))
    ).convert("L")
    w, h = img.size
    # right ~14 % column and the lower 26 % hold at most a faint brand line (light grey)
    right = img.crop((int(0.87 * w), 0, w, h))
    assert right.getextrema()[0] >= 240
    bottom = img.crop((0, int(0.75 * h), w, h))
    assert bottom.getextrema()[0] >= 200


def test_squarify_areas_and_bounds() -> None:
    sizes = [6.0, 6.0, 4.0, 3.0, 2.0, 2.0, 1.0, 0.0]
    x, y, w, h = 10.0, 20.0, 300.0, 120.0
    rects = F.squarify(sizes, x, y, w, h)
    assert len(rects) == len(sizes)
    total = sum(sizes)
    for size, (rx, ry, rw, rh) in zip(sizes, rects, strict=True):
        assert rw * rh == pytest.approx(size / total * w * h, rel=1e-9, abs=1e-6)
        assert rx >= x - 1e-9 and ry >= y - 1e-9
        assert rx + rw <= x + w + 1e-9 and ry + rh <= y + h + 1e-9
    assert sum(r[2] * r[3] for r in rects) == pytest.approx(w * h)
    for i, a in enumerate(rects):  # no overlaps
        for b in rects[i + 1 :]:
            ow = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
            oh = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
            assert not (ow > 1e-6 and oh > 1e-6)


@pytest.mark.parametrize(
    "args",
    [
        ([], 0, 0, 10, 10),
        ([1.0, -1.0], 0, 0, 10, 10),
        ([0.0], 0, 0, 10, 10),
        ([1.0], 0, 0, 0, 10),
        ([float("nan")], 0, 0, 5, 5),
    ],
)
def test_squarify_rejects_bad_input(args: tuple) -> None:
    with pytest.raises(ValueError):
        F.squarify(*args)


def test_bad_input_raises() -> None:
    bad_lang = F.Frame("de", date(2026, 1, 1), "x")
    with pytest.raises(ValueError):
        F.cover(bad_lang, big="1")
    with pytest.raises(ValueError):
        F.cover(FRAME, big=" ")
    with pytest.raises(ValueError):
        F.cover(FRAME, big="1", fmt="gif")
    with pytest.raises(ValueError):
        F.cover(FRAME, big="1", tone="blue")
    with pytest.raises(ValueError):
        F.annotated_line(FRAME, {}, highlight="a")
    with pytest.raises(ValueError):
        F.annotated_line(FRAME, {"a": _series()}, highlight="b")
    with pytest.raises(ValueError):
        F.annotated_line(
            FRAME, {"a": [(date(2026, 1, 1), float("nan")), (date(2026, 1, 2), 1.0)]}, highlight="a"
        )
    with pytest.raises(ValueError):
        F.ranked_bars(FRAME, [])
    with pytest.raises(ValueError):
        F.ranked_bars(FRAME, [("a", float("inf"))])
    with pytest.raises(ValueError):
        F.table_card(FRAME, [F.Column("a")], [])
    with pytest.raises(ValueError):
        F.table_card(FRAME, [F.Column("a")], [["x", "y"]])
    with pytest.raises(ValueError):
        F.treemap(FRAME, [])
    with pytest.raises(ValueError):
        F.treemap(FRAME, [F.Tile("a", 0, 0.1)])
    with pytest.raises(ValueError):
        F.small_multiples(FRAME, [F.Panel(str(i), _series(5)) for i in range(13)])
    with pytest.raises(ValueError):
        F.quilt(FRAME, ["a"], ["b", "c"], [[1.0]])
    with pytest.raises(ValueError):
        F.versus(FRAME, left=("a", "", "c"), right=("a", "b", "c"))
    with pytest.raises(ValueError):
        F.closing(FRAME, lines=[])


def test_long_title_and_english_render() -> None:
    frame = F.Frame(
        "en", date(2026, 3, 23), "SSI", title="word " * 60, kicker="k" * 200, page="1/9"
    )
    data = F.cover(frame, big="+12.3%", tone="up", canvas=F.PORTRAIT)
    assert _png_size(data) == (1080, 1350)
    data = F.ranked_bars(
        frame, [(f"item {i}", i - 10.0) for i in range(30)], value_kind="number", max_items=10
    )
    assert _png_size(data) == (1600, 900)


def test_column_decimals_and_quilt_decimals() -> None:
    cols = [F.Column("a", "text"), F.Column("b", "pct", decimals=2)]
    data = F.table_card(FRAME, cols, [["x", 0.05364]])
    assert _png_size(data) == (1600, 900)
    data = F.quilt(FRAME, ["2025"], ["T1"], [[0.0536]], decimals=2, canvas=F.STORY)
    assert _png_size(data) == (1080, 1920)
