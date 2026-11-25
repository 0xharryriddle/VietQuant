"""Studio charts: PNG shape, determinism, Vietnamese glyph coverage."""

from __future__ import annotations

import struct
import warnings
from datetime import date, timedelta

import pytest

pytest.importorskip("matplotlib")

from vietquant.studio import charts  # noqa: E402
from vietquant.studio.charts import ChartMeta  # noqa: E402

SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _meta(lang: str) -> ChartMeta:
    return ChartMeta(
        lang=lang, as_of=date(2026, 11, 25), source="synthetic", data_sha256="abcdef0123456789"
    )


def _size(png: bytes) -> tuple[int, int]:
    assert png[:8] == SIGNATURE
    return struct.unpack(">II", png[16:24])


def _all(lang: str) -> dict[str, bytes]:
    meta = _meta(lang)
    title = "Độ rộng thị trường — phiên 25/11/2026" if lang == "vi" else "Market breadth — session"
    days = [date(2025, 11, 25) + timedelta(days=i) for i in range(250)]
    return {
        "bar": charts.bar_chart(
            ["Ngân hàng", "Bất động sản", "Thép", "Dầu khí"],
            [0.012, -0.008, 0.0031, -0.021],
            title=title,
            subtitle="Lợi suất 1 phiên theo ngành",
            meta=meta,
            highlight=[0],
        ),
        "bar_v": charts.bar_chart(
            ["T1", "T2", "T3"],
            [1.5, -2.0, 3.25],
            title=title,
            meta=meta,
            value_kind="number",
            signed_colors=False,
            highlight=[2],
        ),
        "line": charts.line_chart(
            {
                "VNINDEX": [(d, 1000 + i * 0.7 + (i % 9)) for i, d in enumerate(days)],
                "VN30": [(d, 1000 + i * 0.5) for i, d in enumerate(days)],
            },
            title=title,
            subtitle="Chế độ biến động",
            meta=meta,
            shade=[(days[50], days[90])],
            hlines=[1100.0],
        ),
        "hist": charts.histogram(
            [((i * 37) % 101 - 50) / 1000 for i in range(400)],
            title=title,
            meta=meta,
            markers={"TB": 0.004, "Median": -0.01},
            reference=[((i * 53) % 101 - 50) / 900 for i in range(400)],
        ),
        "card": charts.stat_card(
            title,
            [
                ("Chỉ số", "1.234,5"),
                ("Thay đổi", "-1,23%"),
                ("Thanh khoản", "20.100 tỷ đồng"),
                ("Tăng/giảm", "210/180"),
                ("Khối ngoại", "+532 tỷ"),
            ],
            subtitle="Tóm tắt",
            meta=meta,
        ),
    }


@pytest.mark.parametrize("lang", ["vi", "en"])
def test_all_charts_png_size(lang: str) -> None:
    for name, png in _all(lang).items():
        assert _size(png) == (1600, 900), name


def test_deterministic() -> None:
    assert _all("vi") == _all("vi")


def test_no_missing_glyph_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _all("vi")
        _all("en")


def test_bad_inputs() -> None:
    meta = _meta("vi")
    with pytest.raises(ValueError):
        charts.bar_chart(["a"], [1.0, 2.0], title="t", meta=meta)
    with pytest.raises(ValueError):
        charts.stat_card("t", [("a", "1")] * 9, meta=meta)
    with pytest.raises(ValueError):
        charts.histogram(
            [1.0], title="t", meta=ChartMeta(lang="fr", as_of=date(2026, 1, 1), source="x")
        )


def _points() -> list[tuple[date, float]]:
    out, d = [], date(2026, 9, 1)
    while len(out) < 60:
        if d.weekday() < 5:
            out.append((d, ((len(out) * 37) % 41 - 18) / 10))
        d += timedelta(days=1)
    return out


@pytest.mark.parametrize("lang", ["vi", "en"])
def test_time_bars(lang: str) -> None:
    kw = {"title": "Tăng − giảm", "subtitle": "60 phiên", "meta": _meta(lang)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        png = charts.time_bars(_points(), value_kind="int", **kw)
    assert _size(png) == (1600, 900)
    assert png == charts.time_bars(_points(), value_kind="int", **kw)


def test_bar_chart_rejects_series() -> None:
    with pytest.raises(ValueError, match="time_bars"):
        charts.bar_chart([str(i) for i in range(21)], [1.0] * 21, title="t", meta=_meta("en"))


@pytest.mark.parametrize("lang", ["vi", "en"])
def test_constant_inputs_do_not_warn(lang: str) -> None:
    meta = _meta(lang)
    day = date(2026, 11, 25)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for value in (0.0, 2.5):
            charts.bar_chart(["a", "b"], [value, value], title="t", meta=meta)
            charts.bar_chart(["A", "B", "C"], [value] * 3, title="t", meta=meta, value_kind="int")
            charts.time_bars(
                [(day - timedelta(days=i), value) for i in range(5)], title="t", meta=meta
            )
            charts.time_bars([(day, value)], title="t", meta=meta)
            charts.line_chart({"s": [(day, value)]}, title="t", meta=meta)
            charts.line_chart(
                {"s": [(day - timedelta(days=i), value) for i in range(9)]}, title="t", meta=meta
            )
            charts.histogram([value] * 5, title="t", meta=meta, reference=[value] * 3)


def test_tick_labels_show_exact_values() -> None:
    from vietquant.studio.charts import _value_formatter

    fmt = _value_formatter("pct", "vi")
    ticks = [-0.0075, -0.005, -0.0025, 0.0]
    fmt.set_locs(ticks)
    assert [fmt(t) for t in ticks] == ["-0,75%", "-0,50%", "-0,25%", "0,00%"]
    fmt = _value_formatter("vnd", "vi")
    fmt.set_locs([0.0, 5e10, 1e11])
    assert fmt(1e11) == "100 tỷ đồng"
