"""The ``line`` scene: series parsing, date and numeric axes, and the line chart."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from vietquant.video import layout as lay
from vietquant.video.design import (
    LEADING,
    STROKES,
    Box,
    series_color,
)
from vietquant.video.scenes.page import (
    _MONTHS,
    _clean,
    _decimals,
    _mapping,
    _nice_step,
    _nice_ticks,
    _number,
    _Page,
    _parse_day,
    _sequence,
    _short_date,
    _spread_tops,
    _string,
)
from vietquant.video.storyboard import VideoError
from vietquant.viz.svg import decimate

# --------------------------------------------------------------------------- line


@dataclass
class _Series:
    name: str
    xs: list[float]
    ys: list[float]
    role: str


@dataclass
class _LineData:
    series: list[_Series]
    is_date: bool
    unit: str
    baseline: float | None
    annotations: list[tuple[float, str, float | None]]


def _parse_line(p: _Page) -> _LineData:
    data = p.scene.data
    raw = _sequence(data["series"], p.where("series"), 1, 8)
    out: list[_Series] = []
    kinds: set[bool] = set()
    for i, item in enumerate(raw):
        w = p.where(f"series[{i}]")
        item = _mapping(item, w)
        name = _string(item.get("name", ""), f"{w}.name")
        xs_raw = _sequence(item.get("x"), f"{w}.x", 2, 100000)
        ys_raw = _sequence(item.get("y"), f"{w}.y", 2, 100000)
        if len(xs_raw) != len(ys_raw):
            raise VideoError(f"{w}: x has {len(xs_raw)} entries and y has {len(ys_raw)}")
        is_date = isinstance(xs_raw[0], str)
        kinds.add(is_date)
        xs = [
            float(_parse_day(v, f"{w}.x[{j}]").toordinal())
            if is_date
            else _number(v, f"{w}.x[{j}]")
            for j, v in enumerate(xs_raw)
        ]
        if any(b < a for a, b in zip(xs, xs[1:], strict=False)):
            raise VideoError(f"{w}.x: values must be in ascending order")
        ys = [_number(v, f"{w}.y[{j}]") for j, v in enumerate(ys_raw)]
        role = item.get("role", "subject" if i == 0 else "peer")
        if role not in ("subject", "benchmark", "peer"):
            raise VideoError(f"{w}.role: {role!r} is not one of subject, benchmark, peer")
        out.append(_Series(name, xs, ys, str(role)))
    if len(kinds) != 1:
        raise VideoError(f"{p.where('series')}: x values mix dates and numbers")
    if sum(s.role == "subject" for s in out) > 1:
        raise VideoError(f"{p.where('series')}: at most one series can be the subject")
    if sum(s.role == "peer" for s in out) > 7:
        raise VideoError(f"{p.where('series')}: at most 7 peer series have a colour")
    lo = min(min(s.xs) for s in out)
    hi = max(max(s.xs) for s in out)
    if hi <= lo:
        raise VideoError(f"{p.where('series')}: the x values must span a range")
    unit = _string(data.get("unit", ""), p.where("unit"), empty=True)
    baseline = data.get("baseline")
    baseline = None if baseline is None else _number(baseline, p.where("baseline"))
    is_date = kinds.pop()
    ann = []
    for i, a in enumerate(_sequence(data.get("annotations", []), p.where("annotations"), 0, 12)):
        w = p.where(f"annotations[{i}]")
        a = _mapping(a, w)
        x = a.get("x")
        xv = float(_parse_day(x, f"{w}.x").toordinal()) if is_date else _number(x, f"{w}.x")
        if not lo <= xv <= hi:
            raise VideoError(f"{w}.x: {x!r} lies outside the chart's range")
        y = a.get("y")
        ann.append(
            (
                xv,
                _string(a.get("label", ""), f"{w}.label"),
                None if y is None else _number(y, f"{w}.y"),
            )
        )
    return _LineData(out, is_date, unit, baseline, ann)


def _date_candidates() -> list[tuple[str, int]]:
    return [
        ("day", 1), ("day", 2), ("day", 7), ("day", 14), ("month", 1), ("month", 2),
        ("month", 3), ("month", 6), ("year", 1), ("year", 2), ("year", 5), ("year", 10),
    ]  # fmt: skip


def _date_ticks_for(kind: str, step: int, d0: int, d1: int) -> list[int]:
    out: list[int] = []
    if kind == "day":
        cur = d0
        if step == 7:
            cur = d0 + (-date.fromordinal(d0).weekday()) % 7
        while cur <= d1:
            out.append(cur)
            cur += step
    elif kind == "month":
        start = date.fromordinal(d0)
        y, m = start.year, start.month
        while True:
            if (m - 1) % step == 0 and date(y, m, 1).toordinal() >= d0:
                break
            m += 1
            if m > 12:
                y, m = y + 1, 1
        while date(y, m, 1).toordinal() <= d1:
            out.append(date(y, m, 1).toordinal())
            m += step
            while m > 12:
                y, m = y + 1, m - 12
    else:
        y = date.fromordinal(d0).year
        while y % step or date(y, 1, 1).toordinal() < d0:
            y += 1
        while date(y, 1, 1).toordinal() <= d1:
            out.append(date(y, 1, 1).toordinal())
            y += step
    return out


def _date_label(kind: str, ordinal: int, first: bool, lang: str) -> str:
    d = date.fromordinal(ordinal)
    if kind == "day":
        if lang == "vi":
            return f"{d.day:02d}/{d.month:02d}"
        return f"{d.day} {_MONTHS['en'][d.month - 1]}"
    if kind == "month":
        name = _MONTHS[lang][d.month - 1]
        return f"{name} {d.year}" if first or d.month == 1 else name
    return str(d.year)


def _axis_ticks(
    p: _Page, ld: _LineData, lo: float, hi: float, width: float, size: int
) -> list[tuple[float, str]]:
    """Tick positions and labels on the x axis that do not collide."""
    if not ld.is_date:
        step = _nice_step(hi - lo, max(2, int(width // (size * 5))))
        d = _decimals(step)
        first = math.ceil(lo / step - 1e-9)
        return [
            (v, p.fmt(v, "number", d))
            for v in (round(i * step, 10) for i in range(first, math.floor(hi / step + 1e-9) + 1))
        ]
    d0, d1 = int(lo), int(hi)
    for kind, step in _date_candidates():
        ticks = _date_ticks_for(kind, step, d0, d1)
        if len(ticks) < 2:
            continue
        labels = [_date_label(kind, t, i == 0, p.lang) for i, t in enumerate(ticks)]
        widths = [lay.measure(s, size) for s in labels]
        xs = [(t - d0) / (d1 - d0) * width for t in ticks]
        spans = []
        for i, (x, w) in enumerate(zip(xs, widths, strict=True)):
            if x - w / 2 < -4:
                spans.append((x, x + w))
            elif i == len(xs) - 1 and x + w / 2 > width:
                spans.append((x - w, x))
            else:
                spans.append((x - w / 2, x + w / 2))
        if all(spans[i + 1][0] - spans[i][1] >= 28 for i in range(len(spans) - 1)):
            return [(float(t), s) for t, s in zip(ticks, labels, strict=True)]
    return [
        (float(d0), _date_label("day", d0, True, p.lang)),
        (float(d1), _date_label("day", d1, False, p.lang)),
    ]


def _interp(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            span = xs[i] - xs[i - 1]
            if span <= 0:
                return ys[i]
            return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / span
    return ys[-1]


def _decimate(pts: list[tuple[float, float]], limit: int = 400) -> list[tuple[float, float]]:
    """The pixel points to draw, keeping each stretch's highest and lowest."""
    return [pts[i] for i in decimate([[y for _, y in pts]], limit)]


def _draw_line(p: _Page, box: Box) -> None:
    lang = p.lang
    ld = _parse_line(p)
    ser = ld.series
    if len(ser) > 4:
        p.issue(
            "too_many_series",
            f"{len(ser)} series in a line chart; the limit on video is 4",
            "keep the subject, the benchmark and at most two peers, or show a table or bars",
        )
    tick = p.sz("tick")
    small = p.sz("tick")  # annotations
    lab = p.sz("label", 1)
    lead_t = LEADING["tick"]

    # value axis
    ys = [y for s in ser for y in s.ys] + ([ld.baseline] if ld.baseline is not None else [])
    yticks = _nice_ticks(min(ys), max(ys), 5)
    step = yticks[1] - yticks[0]
    dec = _decimals(step)
    y_lo, y_hi = yticks[0], yticks[-1]
    ylabels = [p.fmt(v, "number", dec) for v in yticks]
    left_w = max(lay.measure(s, tick) for s in ylabels) + 20
    xs_all = [x for s in ser for x in s.xs]
    x_lo, x_hi = min(xs_all), max(xs_all)
    maxabs = max(abs(y) for y in ys)
    end_dec = 2 if maxabs < 10000 else 0

    # end labels
    gcap = min(380.0, box.w * 0.3)
    blocks = []
    for s in ser:
        nf = lay.fit_text(_clean(s.name), gcap, [lab], max_lines=2, weight=500)
        if nf.overflow:
            p.issue(
                "overflow",
                f"series name '{s.name[:40]}' does not fit the end label",
                "use a shorter series name",
            )
        val = p.fmt(s.ys[-1], "number", end_dec)
        blocks.append((nf, val))
    gutter = max(max(nf.width, lay.measure(_clean(v), lab, weight=600)) for nf, v in blocks) + 36

    # vertical budget
    y = box.y0
    unit_bottom = y
    if ld.unit:
        unit_bottom, _ = p.one(
            box.x0, y, ld.unit, size=small, role="label", fill="text_3", bg="bg", limit=box.w
        )
        unit_bottom += 8
    plot_l = box.x0 + left_w
    plot_r = box.x1 - gutter
    pw = plot_r - plot_l
    if pw < 200:
        p.issue(
            "overflow",
            "the line chart has less than 200 px of plot width",
            "shorten the series names or show fewer series",
        )
        plot_r = plot_l + 200
        pw = 200.0

    # annotations: lanes above the plot
    ann_w = min(max(pw * (0.62 if p.narrow else 0.34), 220.0), 440.0)
    ann_lh = small * LEADING["label"]
    ann_plans = []
    for x, label, yv in ld.annotations:
        px = plot_l + (x - x_lo) / (x_hi - x_lo) * pw
        datestr = (
            _short_date(date.fromordinal(int(x)), lang, p.sb.as_of)
            if ld.is_date
            else p.fmt(x, "number", 0)
        )
        if p.narrow:
            af = lay.fit_text(_clean(f"{datestr} \u00b7 {label}"), box.w - 44, [small], max_lines=1)
        else:
            af = lay.fit_text(_clean(label), ann_w, [small], max_lines=2)
        if af.overflow:
            p.issue(
                "overflow",
                f"annotation '{label[:40]}' does not fit {ann_w:.0f}px",
                "shorten the annotation to 2 to 6 words",
            )
        wbox = 0.0 if p.narrow else max(af.width, lay.measure(datestr, small, weight=500))
        right_edge = px + wbox > plot_r + gutter - 12
        lx = px - wbox if right_edge else px
        ann_plans.append((px, yv, datestr, af, lx, wbox, right_edge, x))
    if len(ann_plans) > 4:
        p.issue(
            "text_density",
            f"{len(ann_plans)} annotations; the limit is 4",
            "keep the annotations that carry the story",
            "warning",
        )
    lane_h = (1 + max((len(a[3].lines) for a in ann_plans), default=0)) * ann_lh + 12
    lanes: list[list[tuple[float, float]]] = [[], []]
    lane_of = []
    for plan in ann_plans:
        px, lx, wbox = plan[0], plan[4], plan[5]
        chosen = 0
        if not p.narrow:
            for lane in (0, 1):
                clash = any(lx < b + 20 and lx + wbox > a - 20 for a, b in lanes[lane])
                if lane == 1:
                    clash = clash or any(a - 10 <= px <= b + 10 for a, b in lanes[0])
                if not clash:
                    chosen = lane
                    break
            else:
                chosen = 1
        lanes[chosen].append((lx, lx + wbox))
        lane_of.append(chosen)
    n_lanes = 0 if p.narrow or not lane_of else max(lane_of) + 1
    band = n_lanes * lane_h + (8 if n_lanes else 0)
    key_h = len(ann_plans) * ann_lh + 16 if p.narrow and ann_plans else 0
    plot_t = unit_bottom + band + 16
    axis_h = tick * lead_t + 12
    plot_b = box.y1 - axis_h - 8 - key_h
    if plot_b - plot_t < 200:
        p.issue(
            "overflow",
            "the line chart has less than 200 px of plot height",
            "remove annotations or shorten the headline",
        )
        plot_b = plot_t + 200
    ph = plot_b - plot_t

    def px_of(x: float) -> float:
        return plot_l + (x - x_lo) / (x_hi - x_lo) * pw

    def py_of(v: float) -> float:
        return plot_b - (v - y_lo) / (y_hi - y_lo) * ph

    # level 1: grid, axes, tick labels
    for v, text in zip(yticks, ylabels, strict=True):
        yy = py_of(v)
        base = abs(v) < 1e-12 and y_lo < 0
        p.line(
            plot_l, yy, plot_r, yy,
            "line_strong" if (v == y_lo or base) else "line",
            STROKES["axis"] if base else STROKES["hair"],
        )  # fmt: skip
        p.text(
            plot_l - 16, yy + tick * 0.35, text, size=tick, fill="text_3", role="tick",
            anchor="end", words=False,
        )  # fmt: skip
    if ld.baseline is not None:
        yy = py_of(ld.baseline)
        p.line(plot_l, yy, plot_r, yy, "line_strong", STROKES["axis"], dash="10 8")
    for xv, text in _axis_ticks(p, ld, x_lo, x_hi, pw, tick):
        xx = px_of(xv)
        half = lay.measure(text, tick) / 2
        anchor = "middle"
        if xx - half < plot_l - 4:
            anchor, xx_text = "start", xx
        elif xx + half > plot_r + gutter - 8:
            anchor, xx_text = "end", xx
        else:
            xx_text = xx
        p.line(xx, plot_b, xx, plot_b + 8, "line_strong", STROKES["hair"])
        p.text(
            xx_text, plot_b + 20 + lay.ASCENT * tick, text, size=tick, fill="text_3", role="tick",
            anchor=anchor, words=False,
        )  # fmt: skip

    # level 2: series, markers, end labels
    peers = 0
    styles: list[tuple[str, float, str | None]] = []
    for s in ser:
        if s.role == "subject":
            styles.append(("text", STROKES["series"], None))
        elif s.role == "benchmark":
            styles.append(("bench", STROKES["bench"], "14 10"))
        else:
            styles.append((series_color(peers, p.sb.theme), STROKES["series"], None))
            peers += 1
    subject = next((i for i, s in enumerate(ser) if s.role == "subject"), 0)
    s0 = ser[subject]
    if len(ser) <= 2 and styles[subject][2] is None:
        pts = [(px_of(x), py_of(y)) for x, y in zip(s0.xs, s0.ys, strict=True)]
        pts = _decimate(pts)
        area = [(pts[0][0], plot_b), *pts, (pts[-1][0], plot_b)]
        p.polygon(area, styles[subject][0], level=2, opacity=0.07)
    for s, (color, sw, dash) in zip(ser, styles, strict=True):
        pts = _decimate([(px_of(x), py_of(y)) for x, y in zip(s.xs, s.ys, strict=True)])
        p.polyline(pts, color, sw, level=2, dash=dash)
    heights = [(len(nf.lines) + 1) * lab * LEADING["label"] for nf, _ in blocks]
    centers = [py_of(s.ys[-1]) for s in ser]
    tops = _spread_tops(centers, heights, plot_t, plot_b + 4, 14)
    for s, (color, _, _), (nf, val), top, yc in zip(
        ser, styles, blocks, tops, centers, strict=True
    ):
        ex = px_of(s.xs[-1])
        p.circle(ex, yc, STROKES["marker"], color, level=2)
        lx = plot_r + 28
        ly = top + heights[ser.index(s)] / 2
        if abs(ly - yc) <= 6:
            p.line(ex + 12, yc, lx - 8, yc, color, STROKES["leader"], level=2)
        else:
            p.circle(lx - 14, ly, 7, color, level=2)
        y = p.block(nf, lx, top, role="label", fill="text_2", weight=500, level=2, limit=gutter)
        p.text(
            lx, p.baseline(y, lab, LEADING["label"]), val, size=lab, role="label", weight=600,
            level=2, limit=gutter,
        )  # fmt: skip

    # level 3: annotations
    ref = ser[subject]
    for idx, (plan, lane) in enumerate(zip(ann_plans, lane_of, strict=True)):
        px, yv, datestr, af, lx, wbox, right_edge, x = plan
        val = yv if yv is not None else _interp(ref.xs, ref.ys, x)
        py = py_of(val)
        if p.narrow:
            p.circle(px, py, 22, "bg", level=3, stroke="text", sw=3)
            p.text(px, py + small * 0.35, str(idx + 1), size=small, weight=600, role="tick",
                   anchor="middle", level=3, words=False)  # fmt: skip
            key_y = plot_b + 20 + tick * lead_t + 16 + idx * ann_lh
            p.text(box.x0, p.baseline(key_y, small, LEADING["label"]), str(idx + 1), size=small,
                   weight=600, role="label", level=3, words=False)  # fmt: skip
            p.block(af, box.x0 + 44, key_y, role="label", fill="text_2", level=3,
                    limit=box.w - 44, lead=LEADING["label"])  # fmt: skip
            continue
        lane_top = unit_bottom + 8 + (n_lanes - 1 - lane) * lane_h
        anchor = "end" if right_edge else "start"
        tx = lx + wbox if right_edge else lx
        p.one(tx, lane_top, datestr, size=small, role="label", fill="text_3", weight=500,
              anchor=anchor, level=3, limit=wbox)  # fmt: skip
        p.block(af, tx, lane_top + ann_lh, role="label", fill="text_2", anchor=anchor,
                level=3, limit=wbox, lead=LEADING["label"])  # fmt: skip
        leader_top = lane_top + ann_lh + len(af.lines) * ann_lh + 4
        p.line(px, leader_top, px, py - 14, "text_3", STROKES["leader"], level=3)
        p.circle(px, py, 10, "bg", level=3, stroke="text", sw=3)
