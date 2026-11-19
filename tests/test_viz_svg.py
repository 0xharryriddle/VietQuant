"""Static SVG charts and the tearsheet: well-formed, escaped, deterministic, validated."""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

import pytest

from vietquant import lab
from vietquant.viz import svg

EVIL = '<script>alert("x")</script> & "q"'
DATES = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(5)]


def parse(chart: svg.SvgChart) -> ET.Element:
    return ET.fromstring(chart.svg)


def texts(root: ET.Element) -> list[str]:
    return [
        "".join(node.itertext()) for node in root.iter() if node.tag.endswith(("text", "title"))
    ]


CHARTS = {
    "line": lambda **kw: svg.line_chart(
        {"a": [1, 2, None, 4, 3], "b": [2, 1, 2, 3, 5]}, DATES, **kw
    ),
    "area": lambda **kw: svg.area_chart([0.0, -1.0, 2.0, 1.0, 3.0], DATES, **kw),
    "bar": lambda **kw: svg.bar_chart(
        {"s": [1.0, -2.0, 3.0], "t": [2.0, None, 1.0]}, ["x", "y", "z"], **kw
    ),
    "hist": lambda **kw: svg.histogram([1, 2, 2, 3, 3, 3, 4, 9], bins=5, **kw),
    "heat": lambda **kw: svg.heatmap([[0.1, -0.2], [None, 0.3]], ["r1", "r2"], ["c1", "c2"], **kw),
    "scatter": lambda **kw: svg.scatter([1, 2, 3], [3, 1, 2], colors=["#112233"] * 3, **kw),
}


@pytest.mark.parametrize("name", CHARTS)
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_every_chart_is_well_formed_xml(name: str, theme: str) -> None:
    chart = CHARTS[name](title="Title", theme=theme)
    root = parse(chart)
    assert root.tag == "{http://www.w3.org/2000/svg}svg"
    assert root.attrib["width"] == "720" and chart._repr_svg_() == chart.svg == str(chart)
    assert "Title" in texts(root)


@pytest.mark.parametrize("name", CHARTS)
def test_output_is_deterministic(name: str) -> None:
    assert CHARTS[name](title="t").svg == CHARTS[name](title="t").svg


def test_text_is_escaped_everywhere() -> None:
    charts = [
        svg.line_chart({EVIL: [1, 2]}, title=EVIL, x_label=EVIL, y_label=EVIL),
        svg.line_chart({EVIL: [1, 2], "b": [2, 1]}, title=EVIL),
        svg.bar_chart([1.0, 2.0], [EVIL, "ok"], title=EVIL),
        svg.heatmap([[1.0]], [EVIL], [EVIL], title=EVIL),
    ]
    for chart in charts:
        assert "<script" not in chart.svg and "alert(&quot;x&quot;)" in chart.svg
        root = parse(chart)  # parses, so nothing broke out of an attribute or text node
        assert EVIL in texts(root)


def test_control_characters_cannot_break_xml() -> None:
    chart = svg.bar_chart([1.0], ["a\x00b\x1f"], title="t\x0b")
    parse(chart)


def test_gaps_split_lines_and_values_are_validated() -> None:
    root = parse(svg.line_chart([1.0, None, 2.0, 3.0, float("nan"), 4.0]))
    lines = [n for n in root.iter() if n.tag.endswith("polyline")]
    dots = [n for n in root.iter() if n.tag.endswith("circle")]
    assert len(lines) == 1 and len(dots) == 2
    with pytest.raises(ValueError, match="equal length"):
        svg.line_chart({"a": [1, 2], "b": [1]})
    with pytest.raises(ValueError, match="at least one"):
        svg.line_chart({})
    with pytest.raises(ValueError, match="x and the series"):
        svg.line_chart([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="finite numbers or datetimes"):
        svg.line_chart([1, 2], ["a", "b"])
    with pytest.raises(ValueError, match="theme"):
        svg.line_chart([1, 2], theme="neon")
    with pytest.raises(ValueError, match="width"):
        svg.line_chart([1, 2], width=10)
    with pytest.raises(ValueError, match="hex"):
        svg.line_chart({"a": [1, 2]}, colors=['red" onload="x'])
    with pytest.raises(ValueError, match="bins"):
        svg.histogram([1, 2], bins=0)
    with pytest.raises(ValueError, match="finite"):
        svg.histogram([float("nan")])
    with pytest.raises(ValueError, match="rectangle"):
        svg.heatmap([[1, 2], [3]])
    with pytest.raises(ValueError, match="categories"):
        svg.bar_chart([1, 2], ["a"])
    with pytest.raises(ValueError, match="equal length"):
        svg.scatter([1, 2], [1])


def test_bars_are_coloured_by_sign_and_show_every_value() -> None:
    root = parse(svg.bar_chart([2.0, -1.0], ["up", "down"], y_format="{:.1f}"))
    rects = [
        n
        for n in root.iter()
        if n.tag.endswith("rect") and n.find("{http://www.w3.org/2000/svg}title") is not None
    ]
    assert [r.attrib["fill"] for r in rects] == ["#1a9e5c", "#d6384a"]
    assert ["".join(r.itertext()) for r in rects] == ["up: 2.0", "down: -1.0"]


def test_histogram_counts_every_value_once() -> None:
    root = parse(svg.histogram([1, 2, 2, 3, 3, 3, 4, 9], bins=4))
    counts = [
        int("".join(n.itertext()).rsplit(": ", 1)[1])
        for n in root.iter()
        if n.tag.endswith("title") and ": " in "".join(n.itertext())
    ]
    assert sum(counts) == 8 and counts == [3, 4, 0, 1]


def test_save_writes_utf8_file(tmp_path: Path) -> None:
    chart = svg.bar_chart([1.0], ["\u00e9"])
    target = chart.save(tmp_path / "out" / "c.svg")
    assert target.read_text(encoding="utf-8") == chart.svg


# ---------------------------------------------------------------- tearsheet


@pytest.fixture(scope="module")
def run() -> lab.BacktestRun:
    return lab.run_backtest_config(
        {
            "title": EVIL,
            "data": {"synthetic": {"symbols": ["AAA", "BBB"], "periods": 400, "seed": 8}},
            "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 30}},
            "benchmark": "AAA",
        }
    )


class _Collect(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.refs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append(tag)
        self.refs += [v or "" for k, v in attrs if k in ("src", "href")]


def test_tearsheet_is_standalone_printable_html(run: lab.BacktestRun) -> None:
    page = svg.tearsheet(run)
    assert page == svg.tearsheet(run.payload) == run.tearsheet()
    collect = _Collect()
    collect.feed(page)
    assert "script" not in collect.tags and "link" not in collect.tags and not collect.refs
    assert collect.tags.count("svg") >= 4 and "@media print" in page
    assert "<script>alert" not in page and "&lt;script&gt;alert" in page
    for block in page.split("<svg")[1:]:
        ET.fromstring("<svg" + block.split("</svg>")[0] + "</svg>")
    for label in ("Equity", "Drawdown", "Monthly returns", "Annual returns", "Worst drawdowns"):
        assert label in page


def test_tearsheet_rejects_invalid_or_wrong_kind(run: lab.BacktestRun) -> None:
    bad = copy.deepcopy(run.payload)
    bad["series"]["equity"] = [1.0]
    with pytest.raises(ValueError, match="invalid dashboard payload"):
        svg.tearsheet(bad)
    book = lab.simulate_book({"duration_s": 3, "seed": 1, "depth": 3}).payload
    with pytest.raises(ValueError, match="backtest payload"):
        svg.tearsheet(book)


@pytest.mark.parametrize(
    ("days", "pattern"),
    [(1500, r"\d{4}"), (400, r"\d{4}-\d{2}"), (20, r"\d{4}-\d{2}-\d{2}")],
)
def test_time_axis_ticks_are_calendar_aligned_and_unique(days: int, pattern: str) -> None:
    import re

    x = [datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(days)]
    root = parse(svg.line_chart([float(i) for i in range(days)], x))
    labels = [t for t in texts(root) if re.fullmatch(pattern, t)]
    assert len(labels) >= 2 and labels == sorted(set(labels))
