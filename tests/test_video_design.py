"""Tests for video.design: tokens, contrast maths, canvases and safe boxes (synthetic only)."""

from __future__ import annotations

import pytest

from vietquant.video.design import (
    TOKENS,
    TYPE_SCALE,
    Canvas,
    blend,
    canvas,
    contrast,
    luminance,
    series_color,
)
from vietquant.video.storyboard import FORMATS, PLATFORMS, VideoError

TEXT_ROLES = ("text", "text_2", "text_3", "accent", "up", "down", "warn")
SURFACES = ("bg", "surface", "sunken")


def test_contrast_matches_wcag_reference_values() -> None:
    assert contrast("#000000", "#ffffff") == pytest.approx(21.0)
    assert contrast("#ffffff", "#000000") == pytest.approx(21.0)
    assert contrast("#777777", "#777777") == pytest.approx(1.0)
    assert contrast("#767676", "#ffffff") == pytest.approx(4.54, abs=0.01)
    assert luminance("#ff0000") == pytest.approx(0.2126)


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_text_tokens_pass_wcag_aa_on_every_surface(theme: str) -> None:
    tk = TOKENS[theme]
    for role in TEXT_ROLES:
        for surface in SURFACES:
            assert contrast(tk[role], tk[surface]) >= 4.5, (theme, role, surface)
    assert contrast(tk["line_strong"], tk["bg"]) >= 3.0
    for soft, ink in (("up_soft", "up"), ("down_soft", "down")):
        assert contrast(tk[ink], tk[soft]) >= 4.5, (theme, ink)
    for i in range(7):
        assert contrast(series_color(i, theme), tk["bg"]) >= 3.0


def test_themes_share_token_names_and_differ_in_value() -> None:
    assert TOKENS["dark"].keys() == TOKENS["light"].keys()
    assert TOKENS["dark"]["bg"] != TOKENS["light"]["bg"]


def test_series_colors_follow_c1_to_c7_and_reject_more() -> None:
    assert [series_color(i, "dark") for i in range(7)] == [
        TOKENS["dark"][f"c{i}"] for i in range(1, 8)
    ]
    assert len({series_color(i, "light") for i in range(7)}) == 7
    for bad in (7, -1, True):
        with pytest.raises(VideoError, match="series index"):
            series_color(bad, "dark")
    with pytest.raises(VideoError, match="theme"):
        series_color(0, "sepia")


def test_blend_and_bad_colours() -> None:
    assert blend("#ffffff", "#000000", 0.5) == "#808080"
    assert blend("#123456", "#abcdef", 1.0) == "#123456"
    with pytest.raises(ValueError, match="alpha"):
        blend("#ffffff", "#000000", 1.5)
    with pytest.raises(ValueError, match="#rrggbb"):
        contrast("red", "#000000")


@pytest.mark.parametrize(
    ("fmt", "platform"), [(f, p) for p, v in PLATFORMS.items() for f in v["formats"]]
)
def test_every_allowed_canvas_has_a_safe_box_inside_the_frame(fmt: str, platform: str) -> None:
    cv = canvas(fmt, platform)
    w, h = FORMATS[fmt]
    assert (cv.width, cv.height) == (w, h)
    assert 0 < cv.safe.x0 < cv.safe.x1 < w and 0 < cv.safe.y0 < cv.safe.y1 < h
    assert cv.safe.w >= 700 and cv.safe.h >= 700
    assert cv.columns == (12 if fmt == "landscape" else 6)


def test_vertical_platform_keep_outs_follow_published_margins() -> None:
    tiktok = canvas("portrait", "tiktok").safe
    assert (tiktok.x0, tiktok.y0, tiktok.y1) == (120, 240, 1920 - 660)
    shorts = canvas("portrait", "shorts").safe
    assert (shorts.y0, shorts.y1, shorts.x1) == (288, 1920 - 672, 1080 - 192)
    reels = canvas("portrait", "reels").safe
    assert (reels.y0, reels.y1) == (270, 1920 - 672)
    generic = canvas("portrait", "generic").safe
    assert generic.contains(tiktok) and generic.h > tiktok.h


def test_canvas_rejects_unknown_and_incompatible_inputs() -> None:
    with pytest.raises(VideoError, match="format"):
        canvas("cinema", "generic")
    with pytest.raises(VideoError, match="platform"):
        canvas("landscape", "myspace")
    with pytest.raises(VideoError, match="takes"):
        canvas("landscape", "tiktok")


def test_grid_columns_tile_the_safe_box_without_overlap() -> None:
    cv = canvas("landscape", "youtube")
    x0, w0 = cv.column(0)
    x11, w11 = cv.column(11)
    assert x0 == cv.safe.x0 and x11 + w11 == pytest.approx(cv.safe.x1)
    xa, wa = cv.column(0, 6)
    xb, _ = cv.column(6, 6)
    assert xa + wa + cv.gutter == pytest.approx(xb)
    with pytest.raises(ValueError, match="outside"):
        cv.column(10, 4)


def test_type_scale_is_descending_and_never_below_the_minimum() -> None:
    for family, roles in TYPE_SCALE.items():
        floor = 28 if family == "landscape" else 34
        for role, sizes in roles.items():
            assert list(sizes) == sorted(sizes, reverse=True), role
            assert min(sizes) >= floor, (family, role)
    cv: Canvas = canvas("portrait", "tiktok")
    assert cv.min_font == 34 and canvas("landscape", "youtube").min_font == 28
    assert cv.size("headline", 99) == min(cv.sizes("headline"))
    with pytest.raises(ValueError, match="role"):
        cv.sizes("giant")
