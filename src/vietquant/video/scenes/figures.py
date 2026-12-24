"""Figure scenes: key figures (``kpi``), ``compare``, ``title``, ``callout``, ``outro``, cover."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from vietquant.video import layout as lay
from vietquant.video.design import (
    LEADING,
    STROKES,
    Box,
)
from vietquant.video.scenes.page import (
    SPACE_M,
    SPACE_S,
    _accent_bar,
    _clean,
    _dir_color,
    _mapping,
    _Page,
    _sequence,
    _string,
    _strip_arrows,
)

# --------------------------------------------------------------------------- figures (kpi, compare)


@dataclass
class _Figure:
    label: str
    value: str
    delta: str
    direction: str
    context: str


def _figure_items(p: _Page, raw: Any, where: str, lo: int, hi: int) -> list[_Figure]:
    out = []
    for i, item in enumerate(_sequence(raw, where, lo, hi)):
        w = f"{where}[{i}]"
        item = _mapping(item, w)
        label = _string(item.get("label", ""), f"{w}.label", empty=True)
        value = p.display_text(item, "value", w)
        delta = ""
        if item.get("delta") is not None:
            delta = _strip_arrows(p.display_text(item, "delta", w))
        direction = p.direction(item, delta, w) if delta or "direction" in item else ""
        context = item.get("context", item.get("caption", ""))
        out.append(
            _Figure(label, value, delta, direction, _string(context, f"{w}.context", empty=True))
        )
    return out


def _delta_row(
    p: _Page,
    fig: _Figure,
    x: float,
    top: float,
    *,
    anchor: str = "start",
    level: int = 1,
    limit: float | None = None,
) -> float:
    """Triangle, signed delta; returns the bottom of the row."""
    size = p.sz("subhead", 1)
    lead = LEADING["label"]
    base = p.baseline(top, size, lead)
    text = _clean(fig.delta)
    width = lay.measure(text, size, weight=600)
    tri = size * 0.6
    gap = 12
    total = tri + gap + width
    x0 = x if anchor == "start" else x - total
    color = _dir_color(fig.direction)
    p.triangle(x0 + tri / 2, base - 0.32 * size, tri, fig.direction, color, level=level)
    p.text(
        x0 + tri + gap,
        base,
        text,
        size=size,
        fill=color,
        role="label",
        weight=600,
        level=level,
        limit=limit,
    )
    return top + lead * size


def _figure_stacked(
    p: _Page,
    fig: _Figure,
    x: float,
    top: float,
    w: float,
    *,
    level: int,
    cap: int | None = None,
    rule: bool = True,
) -> tuple[float, int]:
    """Hairline, label, numeral, delta and context in one column; returns (bottom, size)."""
    y = top
    if rule:
        p.line(x, y + 1, x + w, y + 1, "line_strong", STROKES["hair"], level=level)
        y += SPACE_M
    if fig.label:
        lf = p.fit(fig.label, w, "subhead", 2, weight=500, steps=[p.sz("subhead", 1)])
        y = p.block(lf, x, y, role="subhead", fill="text_2", weight=500, level=level, limit=w)
        y += SPACE_S
    steps = [s for s in p.cv.sizes("figure") if cap is None or s <= cap] or [
        p.cv.sizes("figure")[-1]
    ]
    ff = p.fit(fig.value, w, "figure", 1, weight=600, steps=steps)
    y = p.block(ff, x, y, role="figure", weight=600, level=level, limit=w) + SPACE_S
    if fig.delta:
        y = _delta_row(p, fig, x, y, level=level, limit=w) + SPACE_S
    if fig.context:
        cf = p.fit(fig.context, w, "body", 3)
        y = p.block(cf, x, y, role="body", fill="text_2", level=level, limit=w)
    return y, ff.size


def _figure_row(
    p: _Page, fig: _Figure, x: float, top: float, w: float, *, level: int, cap: int | None = None
) -> float:
    """Narrow canvases: label and context at the left, numeral and delta at the right."""
    y = top
    p.line(x, y + 1, x + w, y + 1, "line_strong", STROKES["hair"], level=level)
    y += SPACE_M
    left_w = w * 0.44
    right_w = w * 0.54
    yl = y
    if fig.label:
        lf = p.fit(fig.label, left_w, "label", 3, weight=500)
        yl = p.block(lf, x, yl, role="label", fill="text", weight=500, level=level, limit=left_w)
    if fig.delta:
        yl = _delta_row(p, fig, x, yl + 4, level=level, limit=left_w)
    if fig.context:
        cf = p.fit(fig.context, left_w, "label", 3, steps=[p.sz("label", 9)])
        yl = p.block(cf, x, yl + 8, role="label", fill="text_2", level=level, limit=left_w)
    steps = [s for s in p.cv.sizes("figure") if cap is None or s <= cap]
    ff = p.fit(fig.value, right_w, "figure", 1, weight=600, steps=steps or None)
    yr = p.block(ff, x + w, y, role="figure", weight=600, anchor="end", level=level, limit=right_w)
    return max(yl, yr)


def _draw_kpi(p: _Page, box: Box) -> None:
    where = p.where("items")
    figs = _figure_items(p, p.scene.data["items"], where, 1, 3)
    n = len(figs)
    if not p.narrow:
        span = {1: 8, 2: 6, 3: 4}[n]
        cells = [p.cv.column(i * span, span) for i in range(n)]
        # one numeral size across the row: the smallest that fits every cell
        cap = min(
            p.dry(lambda f=f, w=w: _figure_stacked(p, f, 0, 0, w, level=1)[1])
            for f, (_, w) in zip(figs, cells, strict=True)
        )
        heights = [
            p.dry(lambda f=f, w=w: _figure_stacked(p, f, 0, 0, w, level=1, cap=cap)[0])
            for f, (_, w) in zip(figs, cells, strict=True)
        ]
        top = box.y0 + max(0.0, (box.h - max(heights)) * 0.35)
        for i, (f, (x, w)) in enumerate(zip(figs, cells, strict=True)):
            _figure_stacked(p, f, x, top, w, level=p.spread(i, n), cap=cap)
        return
    width = box.w
    if n == 1:
        height = p.dry(lambda: _figure_stacked(p, figs[0], 0, 0, width, level=1)[0])
        top = box.y0 + max(0.0, (box.h - height) * 0.3)
        _figure_stacked(p, figs[0], box.x0, top, width, level=1)
        return
    figs, cap, heights, gap = _rows_layout(p, figs, box)
    y = box.y0
    for i, f in enumerate(figs):
        y = _figure_row(p, f, box.x0, y, width, level=p.spread(i, n), cap=cap) + gap


def _rows_layout(
    p: _Page, figs: list[_Figure], box: Box
) -> tuple[list[_Figure], int, list[float], float]:
    """Figures (contexts dropped if needed), numeral size, row heights and gap that fit."""
    sizes = p.cv.sizes("figure")
    n = len(figs)
    variants = [figs]
    if any(f.context for f in figs):
        variants.append([replace(f, context="") for f in figs])
    fits = False
    for variant in variants:
        for cap in sizes:
            heights = [
                p.dry(lambda f=f, cap=cap: _figure_row(p, f, 0, 0, box.w, level=1, cap=cap))
                for f in variant
            ]
            if sum(heights) + SPACE_M * (n - 1) <= box.h:
                fits = True
                break
        if fits:
            break
    if not fits:  # e.g. a two-line footer on a square canvas: one numeral size smaller
        variant, cap = variants[-1], round(sizes[-1] * 0.85)
        heights = [
            p.dry(lambda f=f, cap=cap: _figure_row(p, f, 0, 0, box.w, level=1, cap=cap))
            for f in variant
        ]
        fits = sum(heights) + SPACE_M * (n - 1) <= box.h
    if not fits:
        p.issue(
            "overflow",
            "the figures do not fit the scene",
            "show fewer figures or shorten the labels",
        )
    elif variant is not figs:
        p.issue(
            "text_density",
            "the context lines were left out so that the figures fit this canvas",
            "show two figures on narrow canvases, or shorten the labels",
            "warning",
        )
    gap = max(float(SPACE_M), min(SPACE_M * 2.0, (box.h - sum(heights)) / max(n - 1, 1)))
    return variant, cap, heights, gap


def _vs_marker(p: _Page, cx: float, cy: float) -> None:
    vs = p.t("so với", "vs")
    size = p.sz("label", 1)
    vw = lay.measure(vs, size)
    p.rect(cx - vw / 2 - 12, cy - size * 0.7, vw + 24, size * 1.4, "bg")
    p.text(cx, cy + size * 0.35, vs, size=size, fill="text_3", role="label", anchor="middle")


def _draw_compare(p: _Page, box: Box) -> None:
    data = p.scene.data
    sides = [
        _figure_items(p, [_mapping(data[k], p.where(k))], p.where(k), 1, 1)[0]
        for k in ("left", "right")
    ]
    if not p.narrow:
        (xl, wl), (xr, wr) = p.cv.column(0, 5), p.cv.column(7, 5)
        mid = (xl + wl + xr) / 2
        cap = min(
            p.dry(lambda f=f, w=w: _figure_stacked(p, f, 0, 0, w, level=1, rule=False)[1])
            for f, w in ((sides[0], wl), (sides[1], wr))
        )
        height = max(
            p.dry(lambda f=f, w=w: _figure_stacked(p, f, 0, 0, w, level=1, cap=cap, rule=False)[0])
            for f, w in ((sides[0], wl), (sides[1], wr))
        )
        top = box.y0 + max(0.0, (box.h - height) * 0.4)
        _figure_stacked(p, sides[0], xl, top, wl, level=1, cap=cap, rule=False)
        _figure_stacked(p, sides[1], xr, top, wr, level=2, cap=cap, rule=False)
        p.line(mid, top, mid, top + height, "line", STROKES["hair"], level=1)
        _vs_marker(p, mid, top + height / 2)
        return
    sides, cap, heights, gap = _rows_layout(p, sides, box)
    y = box.y0
    for i, f in enumerate(sides):
        y = _figure_row(p, f, box.x0, y, box.w, level=i + 1, cap=cap) + gap


# --------------------------------------------------------------------------- title, callout, outro


def _draw_title(p: _Page, box: Box) -> None:
    data = p.scene.data
    width = p.cv.column(0, 10)[1] if not p.narrow else box.w
    kicker = _string(data.get("kicker", ""), p.where("kicker"), empty=True)
    subtitle = _string(data.get("subtitle", ""), p.where("subtitle"), empty=True)
    headline = p.scene.headline.strip() or p.sb.title
    sub = p.fit(subtitle, width, "subhead", 3) if subtitle else None
    kf = p.fit(kicker, width, "kicker", 1, weight=500) if kicker else None
    used = 50 + (kf.size * LEADING["kicker"] + 24 if kf else 0)
    used += (32 + len(sub.lines) * sub.size * LEADING["subhead"]) if sub else 0
    hf = p.fit_height(
        headline, width, "display", box.h - used, max_lines=4, weight=600, balance=True
    )

    def stack(top: float) -> float:
        _accent_bar(p, box.x0, top)
        y = top + 10 + 40
        if kf:
            y = p.block(kf, box.x0, y, role="kicker", fill="accent", weight=500, level=2) + 24
        y = p.block(hf, box.x0, y, role="display", weight=600, limit=width)
        if sub:
            y = p.block(sub, box.x0, y + 32, role="subhead", fill="text_2", level=2, limit=width)
        return y

    height = p.dry(lambda: stack(box.y0)) - box.y0
    stack(box.y0 + max(0.0, (box.h - height) * 0.42))


def _draw_callout(p: _Page, box: Box) -> None:
    data = p.scene.data
    text = _string(data["text"], p.where("text"))
    attribution = _string(data.get("attribution", ""), p.where("attribution"), empty=True)
    width = box.w if p.narrow else p.cv.column(0, 10)[1]
    reserve = 50 + (32 + p.sz("label") * LEADING["label"] * 2 if attribution else 0)
    fit = p.fit_height(
        text, width, "statement", box.h - reserve, max_lines=6, weight=500, balance=True
    )
    lh = fit.size * LEADING["statement"]
    height = (
        50 + len(fit.lines) * lh + (32 + p.sz("label") * LEADING["label"] if attribution else 0)
    )
    top = box.y0 + max(0.0, (box.h - height) * 0.45)
    _accent_bar(p, box.x0, top)
    y = p.block(fit, box.x0, top + 50, role="statement", weight=500, limit=width)
    if attribution:
        af = p.fit(attribution, width, "label", 2)
        p.block(af, box.x0, y + 32, role="label", fill="text_2", level=2, limit=width)


def _draw_outro(p: _Page, box: Box) -> None:
    data = p.scene.data
    text = _string(data["disclaimer"], p.where("disclaimer"))
    width = box.w if p.narrow else p.cv.column(0, 9)[1]
    steps = list(p.cv.sizes("headline"))[2:]
    fit = p.fit_height(
        text, width, "headline", box.h - 50, max_lines=6, weight=500, steps=steps, balance=True
    )
    lh = fit.size * LEADING["headline"]
    top = box.y0 + max(0.0, (box.h - (50 + len(fit.lines) * lh)) * 0.5)
    _accent_bar(p, box.x0, top)
    p.block(fit, box.x0, top + 50, role="headline", weight=500, limit=width)


# --------------------------------------------------------------------------- cover


def _key_figure(p: _Page) -> _Figure | None:
    for scene in p.sb.scenes:
        if scene.kind == "kpi":
            probe = _Page(p.sb, scene)
            items = scene.data.get("items")
            if isinstance(items, Sequence) and items:
                return _figure_items(probe, [items[0]], probe.where("items"), 1, 1)[0]
    for fact in p.sb.facts:
        if fact.kind not in ("text", "date") and fact.value is not None:
            return _Figure(fact.label, p.fmt(fact.value, fact.kind, fact.decimals), "", "", "")
    return None


def _draw_cover(p: _Page, box: Box) -> None:
    width = box.w if p.narrow else p.cv.column(0, 10)[1]
    hf = p.fit(p.sb.title, width, "display", 4, weight=600, balance=True)
    _accent_bar(p, box.x0, box.y0)
    y = p.block(hf, box.x0, box.y0 + 50, role="display", weight=600, limit=width)
    fig = _key_figure(p)
    if fig:
        height = p.dry(lambda: _figure_stacked(p, fig, 0, 0, width, level=1)[0])
        _figure_stacked(p, fig, box.x0, max(y + 32, box.y1 - height), width, level=1)
