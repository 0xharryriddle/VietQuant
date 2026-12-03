"""Tests for video.scenes and video.layout: every kind, theme and format on synthetic data."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from datetime import date, timedelta
from xml.etree import ElementTree

import pytest

from vietquant.video.design import TOKENS, canvas, contrast
from vietquant.video.layout import fit_text, layout_issues, measure, wrap
from vietquant.video.scenes import (
    compose_scene,
    cover_svg,
    render_scene_svg,
    scene_alt,
)
from vietquant.video.storyboard import (
    FORMATS,
    SCENE_KINDS,
    Fact,
    Scene,
    Source,
    Storyboard,
    VideoError,
)
from vietquant.viz.raster import svg_to_png

PLATFORM = {"landscape": "youtube", "portrait": "tiktok", "square": "x", "feed": "reels"}
ALLOWED = {"svg", "title", "desc", "g", "rect", "line", "polyline", "polygon", "circle", "text"}
NS = "{http://www.w3.org/2000/svg}"


def _series(n: int, base: float, step: float, phase: float = 0.0) -> list[float]:
    return [round(base + step * i + 9 * math.sin(i / 7 + phase), 2) for i in range(n)]


def _line_data(n_series: int = 3) -> dict:
    d0 = date(2026, 6, 1)
    xs = [(d0 + timedelta(days=3 * i)).isoformat() for i in range(60)]
    roles = ["subject", "benchmark"] + ["peer"] * 6
    names = ["VN-Index", "Benchmark", "VN30", "Banks", "Steel", "Oil"]
    return {
        "unit": "Index points",
        "series": [
            {"name": names[i], "x": xs, "y": _series(60, 1100 + 20 * i, 1.1, i), "role": roles[i]}
            for i in range(n_series)
        ],
        "annotations": [
            {"x": "2026-08-10", "label": "Policy meeting"},
            {"x": "2026-10-20", "label": "Q3 results"},
        ],
    }


def _scene(kind: str) -> Scene:
    data = {
        "title": {"kicker": "Market wrap", "subtitle": "Synthetic data for illustration."},
        "kpi": {
            "items": [
                {"label": "VN-Index", "value": "1,284.35", "delta": "+1.2%", "context": "vs prior"},
                {"label": "Turnover", "value": "21,480", "delta": "-8.4%", "context": "bn VND"},
            ]
        },
        "line": _line_data(),
        "bars": {
            "unit": "1-week change, %",
            "highlight": "Banks",
            "items": [
                {"label": "Banks", "value": 3.2, "display": "+3.2%"},
                {"label": "Steel", "value": -0.6, "display": "-0.6%"},
                {"label": "Real estate", "value": -2.1, "display": "-2.1%"},
                {"label": "Oil and gas", "value": 0.4, "display": "+0.4%"},
            ],
        },
        "news": {
            "items": [
                {
                    "headline": "Central bank holds its policy rate",
                    "source": "wire",
                    "published": "2026-12-03T09:15:00",
                    "summary": "The decision matched expectations.",
                    "move": "VN-Index +1.2%",
                },
                {"headline": "Exports grow", "source": "Sample wire", "published": "2026-12-02"},
            ]
        },
        "timeline": {
            "events": [
                {"date": "2026-11-03", "label": "CPI release", "detail": "3.1% year on year"},
                {"date": "2026-11-12", "label": "Foreign flows turn"},
                {"date": "2026-12-03", "label": "VN-Index rebounds"},
            ]
        },
        "table": {
            "columns": [{"label": "Ticker", "align": "left"}, {"label": "Week", "align": "right"}],
            "rows": [["AAA", "+2.1%"], ["BBB", "-0.8%"], ["CCC", "+0.3%"]],
        },
        "callout": {"text": "The index moved within a 4.1% band.", "attribution": "VietQuant"},
        "compare": {
            "left": {"label": "Last week", "value": "+0.6%", "caption": "VN-Index"},
            "right": {"label": "This week", "value": "+2.4%", "caption": "VN-Index"},
        },
        "heatmap": {
            "labels": ["VCB", "BID", "FPT"],
            "matrix": [[1, 0.82, 0.3], [0.82, 1, -0.2], [0.3, -0.2, 1]],
        },
        "sources": {"items": ["hose", "wire"]},
        "outro": {"disclaimer": "Historical statistics, not investment advice."},
    }[kind]
    headline = "" if kind in ("title",) else f"Headline of the {kind} scene"
    if kind == "title":
        headline = "This week in the market"
    return Scene(f"s-{kind}", kind, 6.0, headline, data=data, sources=("hose",), builds=3)


def _board(kind: str, fmt: str = "landscape", theme: str = "dark", lang: str = "en") -> Storyboard:
    return Storyboard(
        title="Market wrap",
        lang=lang,
        format=fmt,
        platform=PLATFORM[fmt],
        theme=theme,
        as_of=date(2026, 12, 3),
        scenes=(_scene(kind),),
        facts=(Fact("vn", 1284.35, "number", "VN-Index", 2),),
        sources=(
            Source(
                "hose", "HOSE (synthetic)", "https://www.example.com/markets/vnindex", "2026-12-03"
            ),
            Source(
                "wire", "Sample wire", "https://news.example.org/a/b/c/d/e", "2026-12-03T09:15:00"
            ),
        ),
    )


CASES = [(k, f, t) for k in SCENE_KINDS for f in FORMATS for t in ("dark", "light")]


@pytest.mark.parametrize(("kind", "fmt", "theme"), CASES)
def test_every_kind_theme_and_format_renders_valid_svg_inside_the_safe_box(
    kind: str, fmt: str, theme: str
) -> None:
    sb = _board(kind, fmt, theme)
    page = compose_scene(sb, sb.scenes[0], caption="A short caption for the plate")
    root = ElementTree.fromstring(page.svg)
    w, h = FORMATS[fmt]
    assert (root.get("width"), root.get("height")) == (str(w), str(h))
    assert root.get("viewBox") == f"0 0 {w} {h}"
    tags = {el.tag.removeprefix(NS) for el in root.iter()}
    assert tags <= ALLOWED, tags - ALLOWED
    assert not re.search(r"\b(nan|inf)\b", page.svg, re.I)
    cv = canvas(fmt, PLATFORM[fmt])
    for run in page.runs:
        assert cv.safe.contains(run.box), (run.text, run.box)
        assert run.size >= cv.min_font
        assert contrast(run.fg, run.bg) >= (3.0 if run.large else 4.5), (run.text, run.fg, run.bg)
    assert any(run.role == "caption" for run in page.runs)
    errors = [i for i in page.issues if i.severity == "error"]
    assert not errors, errors


@pytest.mark.parametrize("kind", list(SCENE_KINDS))
def test_rendering_is_byte_identical_and_escapes_text(kind: str) -> None:
    sb = _board(kind)
    a = render_scene_svg(sb, sb.scenes[0])
    assert a == render_scene_svg(_board(kind), _board(kind).scenes[0])
    assert a.startswith("<svg ") and a.endswith("</svg>\n")


def test_xml_special_characters_in_text_are_escaped() -> None:
    sb = _board("callout")
    scene = replace(sb.scenes[0], headline='Q&A <b>"bold"</b> & more')
    svg = render_scene_svg(replace(sb, scenes=(scene,)), scene)
    ElementTree.fromstring(svg)
    assert "&amp;" in svg and "<b>" not in svg


def test_builds_reveal_elements_step_by_step() -> None:
    sb = _board("line")
    scene = sb.scenes[0]
    sizes = [len(render_scene_svg(sb, scene, build=b)) for b in (1, 2, 3)]
    assert sizes[0] < sizes[1] < sizes[2]
    assert render_scene_svg(sb, scene, build=3) == render_scene_svg(sb, scene)
    assert 'data-build="3"' in render_scene_svg(sb, scene)
    one = compose_scene(sb, scene, build=1).runs
    assert all(r.level == 1 for r in one)
    with pytest.raises(VideoError, match="build"):
        render_scene_svg(sb, scene, build=4)


def test_content_does_not_move_when_a_caption_is_added() -> None:
    sb = _board("bars", "portrait")
    scene = sb.scenes[0]
    plain = {(r.text, r.x, r.y) for r in compose_scene(sb, scene).runs}
    capt = {(r.text, r.x, r.y) for r in compose_scene(sb, scene, caption="Hello there").runs}
    assert plain <= capt and len(capt - plain) >= 1


def test_vietnamese_diacritics_render_nfc_and_fit() -> None:
    sb = _board("kpi", "portrait", lang="vi")
    scene = replace(sb.scenes[0], headline="Chỉ số VN-Index đóng cửa tăng 1,2% ở phiên cuối tuần")
    page = compose_scene(replace(sb, scenes=(scene,)), scene)
    assert "Chỉ số" in page.svg
    assert not [i for i in page.issues if i.severity == "error"]


def test_negative_values_carry_a_real_minus_and_deltas_a_triangle() -> None:
    sb = _board("kpi")
    svg = render_scene_svg(sb, sb.scenes[0])
    assert "\u22128.4%" in svg and "-8.4%" not in svg
    assert svg.count("<polygon") >= 2  # one triangle per delta
    bars = _board("bars")
    texts = [r.text for r in compose_scene(bars, bars.scenes[0]).runs]
    assert "\u22120.6%" in texts and "\u22122.1%" in texts


@pytest.mark.parametrize("kind", list(SCENE_KINDS))
def test_png_fallback_draws_one_scene_per_kind(kind: str) -> None:
    sb = _board(kind, "square")
    png = svg_to_png(render_scene_svg(sb, sb.scenes[0]), scale=0.25)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert int.from_bytes(png[16:20], "big") == 270 and int.from_bytes(png[20:24], "big") == 270


def test_layout_issues_pass_a_clean_storyboard_and_flag_bad_ones() -> None:
    clean = _board("line")
    assert not [i for i in layout_issues(clean) if i.severity == "error"]

    long_head = replace(clean.scenes[0], headline="Rất dài " * 40)
    issues = layout_issues(replace(clean, scenes=(long_head,)))
    assert any(i.code == "overflow" and i.scene == long_head.id and i.fix for i in issues)

    six = replace(clean.scenes[0], data=_line_data(6))
    assert [
        i.code for i in layout_issues(replace(clean, scenes=(six,))) if i.code == "too_many_series"
    ]

    table = _scene("table")
    rows = [[f"T{i}", "+1.0%"] for i in range(9)]
    dense = replace(table, data={**table.data, "rows": rows})
    codes = {i.code for i in layout_issues(replace(clean, scenes=(dense,)))}
    assert "table_size" in codes

    many = {"items": [{"label": f"S{i}", "value": float(i), "display": str(i)} for i in range(14)]}
    bars = replace(_scene("bars"), data=many)
    assert "too_many_bars" in {i.code for i in layout_issues(replace(clean, scenes=(bars,)))}


def test_layout_issues_flag_a_wall_of_text_as_warning() -> None:
    sb = _board("callout")
    wall = replace(sb.scenes[0], data={"text": "word " * 60})
    found = layout_issues(replace(sb, scenes=(wall,)))
    assert any(i.code in ("text_density", "overflow") for i in found)


def test_narrow_axis_labels_do_not_overlap() -> None:
    for platform, fmt in (("shorts", "portrait"), ("reels", "feed")):
        sb = replace(_board("line", fmt), platform=platform)
        assert not [i for i in layout_issues(sb) if i.code == "overlap"]


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (
            {"series": [{"name": "A", "x": ["2026-01-01", "2026-01-02"], "y": [1, float("nan")]}]},
            "finite",
        ),
        ({"series": [{"name": "A", "x": ["2026-02-01", "2026-01-01"], "y": [1, 2]}]}, "ascending"),
        ({"series": [{"name": "A", "x": ["x", "y"], "y": [1, 2]}]}, "ISO date"),
        ({"series": [{"name": "A", "x": [1, 2], "y": [1]}]}, "entries"),
        ({"series": "nope"}, "list"),
    ],
)
def test_invalid_line_data_raises_with_the_field_name(bad: dict, match: str) -> None:
    sb = _board("line")
    scene = replace(sb.scenes[0], data=bad)
    with pytest.raises(VideoError, match=match):
        render_scene_svg(replace(sb, scenes=(scene,)), scene)


def test_other_invalid_scene_data_is_rejected() -> None:
    sb = _board("bars")
    bad_hl = replace(sb.scenes[0], data={**sb.scenes[0].data, "highlight": "Gold"})
    with pytest.raises(VideoError, match="highlight"):
        render_scene_svg(sb, bad_hl)
    sb = _board("sources")
    ghost = replace(sb.scenes[0], data={"items": ["nobody"]})
    with pytest.raises(VideoError, match="unknown source"):
        render_scene_svg(sb, ghost)
    sb = _board("heatmap")
    big = replace(sb.scenes[0], data={"labels": ["A", "B"], "matrix": [[1, 2], [2, 1]]})
    with pytest.raises(VideoError, match="between -1 and 1"):
        render_scene_svg(sb, big)
    sb = _board("kpi")
    dirn = replace(
        sb.scenes[0],
        data={"items": [{"label": "A", "value": "1", "delta": "+1", "direction": "sideways"}]},
    )
    with pytest.raises(VideoError, match="direction"):
        render_scene_svg(sb, dirn)


def test_scene_alt_is_factual_for_every_kind() -> None:
    for kind in SCENE_KINDS:
        sb = _board(kind)
        alt = scene_alt(sb, sb.scenes[0])
        assert alt.endswith(".") and len(alt) > 20
    sb = _board("bars")
    assert "Banks +3.2%" in scene_alt(sb, sb.scenes[0])
    sb = _board("line")
    assert "VN-Index: from" in scene_alt(sb, sb.scenes[0])


def test_cover_shows_title_and_key_figure() -> None:
    sb = replace(_board("kpi", "portrait"), title="Market wrap of the week")
    svg = cover_svg(sb)
    ElementTree.fromstring(svg)
    assert "Market wrap of the week" in svg and "1,284.35" in svg
    assert cover_svg(sb) == svg


def test_measure_wrap_and_fit_text() -> None:
    assert measure("", 40) == 0.0
    assert measure("0123456789", 40) == pytest.approx(measure("9876543210", 40))  # tabular digits
    assert measure("ế", 40) == pytest.approx(measure("e", 40))  # tone marks add no width
    assert measure("abc", 40, weight=600) > measure("abc", 40)
    assert measure("abc", 40, mono=True) == pytest.approx(3 * 0.61 * 40)
    assert measure("日本", 40) > measure("ab", 40)
    lines = wrap("Thanh khoản tăng 1.234,5 tỷ đồng trong phiên", 330, 36)
    assert len(lines) >= 2 and all(measure(x, 36) <= 330 for x in lines)
    assert any("1.234,5" in x for x in lines)  # a number is never split
    assert wrap("x" * 80, 200, 30)[0] != "x" * 80  # long tokens are broken
    clamp = wrap("one two three four five six seven", 150, 36, max_lines=2)
    assert len(clamp) == 2 and clamp[-1].endswith("\u2026")
    ok = fit_text("Short headline", 800, [64, 56, 48])
    assert (ok.size, ok.overflow) == (64, False)
    shrunk = fit_text("A somewhat longer headline for the scene", 600, [64, 56, 48], max_lines=1)
    assert shrunk.size < 64
    over = fit_text("word " * 80, 400, [64, 48], max_lines=2)
    assert over.overflow and over.size == 48 and len(over.lines) > 2
    with pytest.raises(ValueError):
        wrap("x", 0, 30)


def test_light_and_dark_use_their_own_tokens() -> None:
    sb = _board("callout", theme="light")
    svg = render_scene_svg(sb, sb.scenes[0])
    assert TOKENS["light"]["bg"] in svg and TOKENS["dark"]["bg"] not in svg
