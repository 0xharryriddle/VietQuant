"""Tests for studio.carousel and carousel support in studio.bundle."""

from __future__ import annotations

import io
import json
from datetime import date
from pathlib import Path

import pytest

from vietquant.studio.bundle import verify_bundle, write_bundle
from vietquant.studio.carousel import (
    Carousel,
    Slide,
    check_carousel,
    finalize_caption,
    jpeg_size,
    utf16_len,
)
from vietquant.studio.facts import FactSheet
from vietquant.studio.textcheck import DISCLAIMER, ContentError, finalize_thread
from vietquant.studio.writer import Draft, render


def _sheet() -> FactSheet:
    sheet = FactSheet("demo", date(2026, 11, 25), "Báo cáo thử", "Demo report")
    sheet.add("ret", 0.0123, "pct", label_vi="lợi suất", label_en="return")
    sheet.add("n", 5, "int")
    sheet.provenance["data_sha256"] = "ab12cd"
    return sheet


def _jpeg(width: int = 1080, height: int = 1920) -> bytes:
    pil = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    pil.new("RGB", (width, height), (240, 240, 240)).save(buf, "JPEG", quality=50)
    return buf.getvalue()


def _carousel(sheet: FactSheet, **kw: object) -> Carousel:
    ret = render("{ret:+}", sheet, "vi")
    title, desc = finalize_caption(
        f"VN30 {ret} sau phiên", f"Biến động {ret}.", "vi", sheet, hashtags=["#chungkhoan"]
    )
    image = _jpeg()
    slides = (Slide("cover", image, f"VN30 {ret}"), Slide("close", image, "Phương pháp"))
    fields = {"lang": "vi", "title": title, "description": desc, "slides": slides, **kw}
    return Carousel(**fields)  # type: ignore[arg-type]


def _bundle(tmp_path: Path, sheet: FactSheet, car: Carousel) -> Path:
    thread = finalize_thread([render("VN30 {ret:+}.", sheet, "vi")], "vi", sheet)
    draft = Draft({"vi": thread}, {})
    return write_bundle(tmp_path / "b", sheet, draft, carousels={"vi": car})


def test_utf16_len() -> None:
    assert utf16_len("abc") == 3
    assert utf16_len("đ") == 1
    assert utf16_len("😀") == 2


def test_jpeg_size_from_sof_header() -> None:
    sof = b"\xff\xc0\x00\x11\x08" + (1920).to_bytes(2, "big") + (1080).to_bytes(2, "big") + b"\x03"
    data = b"\xff\xd8\xff\xe0\x00\x04ab" + sof + bytes(10)
    assert jpeg_size(data) == (1080, 1920)
    assert jpeg_size(b"\x89PNG....") is None
    assert jpeg_size(b"\xff\xd8\xff\xda\x00\x02") is None
    assert jpeg_size(_jpeg(10, 20)) == (10, 20)


def test_finalize_caption_adds_disclaimer_and_hashtags() -> None:
    sheet = _sheet()
    title, desc = finalize_caption(
        "Tiêu đề", "Mô tả", "vi", sheet, hashtags=["#chungkhoan", "#VNINDEX"]
    )
    assert DISCLAIMER["vi"] in desc and desc.endswith("#chungkhoan #VNINDEX")
    assert finalize_caption(title, desc, "vi", sheet)[1].count(DISCLAIMER["vi"]) == 1


@pytest.mark.parametrize(
    "title, desc, tags",
    [
        ("x" * 91, "ok", []),
        ("ok", "x" * 4001, []),
        ("😀" * 46, "ok", []),
        ("ok", "Tăng 9,99%", []),
        ("ok", "ok", ["#vn30"]),
        ("ok", "ok", ["chungkhoan"]),
        ("ok", "ok", ["#nên mua"]),
        ("ok", "ok", ["#múc"]),
        ("a\nb", "ok", []),
    ],
)
def test_finalize_caption_rejects(title: str, desc: str, tags: list[str]) -> None:
    with pytest.raises(ContentError):
        finalize_caption(title, desc, "vi", _sheet(), hashtags=tags)


def test_check_carousel() -> None:
    sheet = _sheet()
    car = _carousel(sheet)
    assert check_carousel(car, sheet) == []
    bad = Carousel("vi", car.title, car.description, (Slide("a", _jpeg(100, 100), "x"),))
    assert any("100x100" in p for p in check_carousel(bad, sheet))
    assert any("slide count" in p for p in check_carousel(_carousel(sheet, slides=()), sheet))
    assert any(
        "not a readable JPEG" in p
        for p in check_carousel(_carousel(sheet, slides=(Slide("a", b"png", "x"),)), sheet)
    )


def test_bundle_layout_and_clean_verify(tmp_path: Path) -> None:
    sheet = _sheet()
    root = _bundle(tmp_path, sheet, _carousel(sheet))
    assert (root / "carousel/vi/01-cover.jpg").is_file()
    assert (root / "carousel/vi/02-close.jpg").is_file()
    index = json.loads((root / "carousel/vi/slides.json").read_text(encoding="utf-8"))
    assert [e["file"] for e in index] == ["01-cover.jpg", "02-close.jpg"]
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert {"caption.vi.txt", "carousel/vi/slides.json", "carousel/vi/01-cover.jpg"} <= set(
        manifest["files"]
    )
    assert verify_bundle(root) == []


def test_write_rejects_bad_carousel(tmp_path: Path) -> None:
    sheet = _sheet()
    car = _carousel(sheet, slides=(Slide("a", _jpeg(), "Tăng 9,99%"),))
    with pytest.raises(ContentError):
        _bundle(tmp_path, sheet, car)


def _rehash(root: Path, relpath: str) -> None:
    import hashlib

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"][relpath] = hashlib.sha256((root / relpath).read_bytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_verify_caption_with_invented_number(tmp_path: Path) -> None:
    root = _bundle(tmp_path, _sheet(), _carousel(_sheet()))
    path = root / "caption.vi.txt"
    path.write_text(path.read_text(encoding="utf-8") + "Thêm 88,8%.\n", encoding="utf-8")
    _rehash(root, "caption.vi.txt")
    assert any("caption.vi.txt" in p and "88,8" in p for p in verify_bundle(root))


def test_verify_caption_title_too_long(tmp_path: Path) -> None:
    root = _bundle(tmp_path, _sheet(), _carousel(_sheet()))
    path = root / "caption.vi.txt"
    _, _, rest = path.read_text(encoding="utf-8").partition("\n\n")
    path.write_text("x" * 91 + "\n\n" + rest, encoding="utf-8")
    _rehash(root, "caption.vi.txt")
    assert any("title: 91 > 90" in p for p in verify_bundle(root))


def test_verify_slide_advice_phrase(tmp_path: Path) -> None:
    root = _bundle(tmp_path, _sheet(), _carousel(_sheet()))
    path = root / "carousel/vi/slides.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    index[0]["text"] = "Nên mua ngay"
    path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    _rehash(root, "carousel/vi/slides.json")
    assert any("forbidden phrase" in p and "01-cover.jpg" in p for p in verify_bundle(root))


def test_verify_slide_wrong_size_and_missing(tmp_path: Path) -> None:
    root = _bundle(tmp_path, _sheet(), _carousel(_sheet()))
    (root / "carousel/vi/01-cover.jpg").write_bytes(_jpeg(540, 960))
    _rehash(root, "carousel/vi/01-cover.jpg")
    assert any("540x960" in p for p in verify_bundle(root))
    (root / "carousel/vi/02-close.jpg").unlink()
    problems = verify_bundle(root)
    assert any("missing file: carousel/vi/02-close.jpg" in p for p in problems)
    assert any("02-close.jpg: slide file is missing" in p for p in problems)


def test_verify_caption_missing_disclaimer(tmp_path: Path) -> None:
    root = _bundle(tmp_path, _sheet(), _carousel(_sheet()))
    path = root / "caption.vi.txt"
    path.write_text("Tiêu đề\n\nMô tả\n", encoding="utf-8")
    _rehash(root, "caption.vi.txt")
    assert any("lacks the disclaimer" in p for p in verify_bundle(root))
