"""Ranked and tabular scenes: ``bars``, ``table`` and ``heatmap``."""

from __future__ import annotations

import re
from collections.abc import Mapping

from vietquant.video import layout as lay
from vietquant.video.design import (
    LEADING,
    STROKES,
    Box,
    blend,
    contrast,
)
from vietquant.video.scenes.page import (
    _FLAT,
    _HEAT_STEPS,
    _clean,
    _direction_of,
    _mapping,
    _number,
    _Page,
    _sequence,
    _string,
)
from vietquant.video.storyboard import VideoError

# --------------------------------------------------------------------------- bars


def _draw_bars(p: _Page, box: Box) -> None:
    data = p.scene.data
    raw = _sequence(data["items"], p.where("items"), 1, 40)
    rows = []
    for i, item in enumerate(raw):
        w = p.where(f"items[{i}]")
        item = _mapping(item, w)
        label = _string(item.get("label", ""), f"{w}.label")
        value = _number(item.get("value"), f"{w}.value")
        display = item.get("display")
        display = (
            _clean(_string(display, f"{w}.display"))
            if display is not None
            else p.fmt(value, "number", 2, signed=value > 0)
        )
        if value < 0 and display.lstrip()[:1] not in ("\u2212", "(", "-"):
            display = "\u2212" + display
        rows.append((label, value, display))
    rows.sort(key=lambda r: -r[1])
    unit = _string(data.get("unit", ""), p.where("unit"), empty=True)
    hl_raw = data.get("highlight")
    labels = [r[0] for r in rows]
    highlight: set[str] = set()
    if hl_raw is not None:
        for h in hl_raw if isinstance(hl_raw, list | tuple) else [hl_raw]:
            if isinstance(h, int) and not isinstance(h, bool):
                orig = _sequence(data["items"], p.where("items"), 1, 40)
                if not 0 <= h < len(orig):
                    raise VideoError(f"{p.where('highlight')}: index {h} is out of range")
                highlight.add(_string(_mapping(orig[h], p.where("items")).get("label"), "label"))
            elif isinstance(h, str) and h in labels:
                highlight.add(h)
            else:
                raise VideoError(f"{p.where('highlight')}: {h!r} is not a bar label or index")
    n = len(rows)
    if n > (10 if p.narrow else 12):
        p.issue(
            "too_many_bars",
            f"{n} bars; the limit is {10 if p.narrow else 12} on this canvas",
            "show the top and bottom of the ranking, or use a table",
        )
    y = box.y0
    if unit:
        y, _ = p.one(
            box.x0, y, unit, size=p.sz("label", 9), role="label", fill="text_3", limit=box.w
        )
        y += 12
    avail = box.y1 - y
    steps = list(p.cv.sizes("label"))
    size = steps[-1]
    for cand in steps:
        if n * (cand * LEADING["label"] + 8) <= avail:
            size = cand
            break
    row_h = min(avail / n, 124.0 if p.narrow else 92.0)
    vals = [lay.measure(r[2], size, weight=600) for r in rows]
    vmax_w = max(vals)
    neg = any(r[1] < 0 for r in rows)
    name_cap = box.w * (0.40 if p.narrow else 0.30)
    names = []
    for lab_text, *_ in rows:
        nf = lay.fit_text(_clean(lab_text), name_cap, [size], max_lines=2)
        if nf.overflow or (len(nf.lines) * size * LEADING["label"] > row_h + 1):
            nf = lay.fit_text(_clean(lab_text), name_cap, [size], max_lines=1)
            if nf.overflow:
                p.issue(
                    "overflow",
                    f"bar label '{lab_text[:40]}' does not fit {name_cap:.0f}px",
                    "use shorter bar labels (a ticker or a short name)",
                )
        names.append(nf)
    label_w = max(nf.width for nf in names)
    px0 = box.x0 + label_w + 28 + (vmax_w + 16 if neg else 0)
    px1 = box.x1 - vmax_w - 16
    vmin = min(0.0, min(r[1] for r in rows))
    vmax = max(0.0, max(r[1] for r in rows))
    scale = (px1 - px0) / ((vmax - vmin) or 1.0)
    zero = px0 + (0 - vmin) * scale
    thick = min(row_h * 0.58, 56.0)
    p.line(zero, y, zero, y + n * row_h, "line_strong", STROKES["axis"])
    has_hl = bool(highlight)
    for i, ((label, value, display), nf) in enumerate(zip(rows, names, strict=True)):
        top = y + i * row_h
        mid = top + row_h / 2
        is_hl = label in highlight
        lead = LEADING["label"]
        ny = mid - len(nf.lines) * size * lead / 2
        p.block(
            nf, box.x0, ny, role="label", fill="text" if (is_hl or not has_hl) else "text_2",
            weight=600 if is_hl else 400, level=2, limit=name_cap,
        )  # fmt: skip
        length = abs(value) * scale
        bx = zero if value >= 0 else zero - length
        if value < 0:
            color = "down"
        elif has_hl and not is_hl:
            color = "bench"
        else:
            color = "accent"
        if color == "accent" and has_hl:
            p.rect(bx, mid - thick / 2, length, thick, "bench", level=2)
            p.rect(bx, mid - thick / 2, length, thick, "accent", level=3)
        else:
            p.rect(bx, mid - thick / 2, length, thick, color, level=2)
        vx = zero + value * scale + (12 if value >= 0 else -12)
        p.text(
            vx, p.baseline(mid - size * lead / 2, size, lead), display, size=size,
            fill="down" if value < 0 else "text", role="tick", weight=600,
            anchor="start" if value >= 0 else "end", level=2, limit=vmax_w + 16, words=False,
        )  # fmt: skip


# --------------------------------------------------------------------------- table


def _draw_table(p: _Page, box: Box) -> None:
    data = p.scene.data
    cols = _sequence(data["columns"], p.where("columns"), 1, 8)
    heads, aligns = [], []
    for i, c in enumerate(cols):
        w = p.where(f"columns[{i}]")
        c = _mapping(c, w)
        heads.append(_string(c.get("label", ""), f"{w}.label", empty=True))
        align = c.get("align", "left")
        if align not in ("left", "right"):
            raise VideoError(f"{w}.align: {align!r} is not left or right")
        aligns.append(align)
    rows = []
    for r, row in enumerate(_sequence(data["rows"], p.where("rows"), 1, 60)):
        cells = _sequence(row, p.where(f"rows[{r}]"), len(cols), len(cols))
        rows.append(
            [
                _clean(c)
                if isinstance(c, str)
                else _clean(p.fmt(_number(c, p.where(f"rows[{r}][{j}]"))))
                for j, c in enumerate(cells)
            ]
        )
    limit_rows = 6 if p.narrow else 8
    if len(rows) > limit_rows or len(cols) > (4 if p.narrow else 6):
        p.issue(
            "table_size",
            f"{len(rows)} rows by {len(cols)} columns; the limit is {limit_rows} rows by "
            f"{4 if p.narrow else 6} columns on this canvas",
            "show the rows that carry the story, or split the table over two scenes",
        )
    pad = 16 if p.narrow else 24
    chosen = p.cv.sizes("body")[-1]
    widths: list[float] = []
    for size in dict.fromkeys([*p.cv.sizes("subhead"), *p.cv.sizes("body")]):
        hs = min(size, p.sz("label"))
        widths = [
            max(
                [lay.measure(_clean(heads[j]), hs, weight=500)]
                + [lay.measure(r[j], size, weight=500 if j == 0 else 400) for r in rows]
            )
            + 2 * pad
            for j in range(len(cols))
        ]
        row_h = size * 1.65
        if sum(widths) <= box.w and (len(rows) + 1) * row_h <= box.h:
            chosen = size
            break
    size = chosen
    hs = min(size, p.sz("label"))
    widths = [
        max(
            [lay.measure(_clean(heads[j]), hs, weight=500)]
            + [lay.measure(r[j], size, weight=500 if j == 0 else 400) for r in rows]
        )
        + 2 * pad
        for j in range(len(cols))
    ]
    row_h = size * 1.65
    if sum(widths) > box.w or (len(rows) + 1) * row_h > box.h:
        p.issue(
            "overflow",
            "the table does not fit the scene",
            "use fewer or shorter columns, or fewer rows",
        )
    extra = max(0.0, box.w - sum(widths))
    if aligns[0] == "left":
        widths[0] += extra
    else:
        widths = [w + extra / len(widths) for w in widths]
    xs = [box.x0]
    for w in widths[:-1]:
        xs.append(xs[-1] + w)
    y = box.y0
    head_base = p.baseline(y, hs, row_h / hs)
    for j, h in enumerate(heads):
        x = xs[j] + pad if aligns[j] == "left" else xs[j] + widths[j] - pad
        p.text(
            x, head_base, h, size=hs, fill="text_2", role="label",
            weight=500, anchor="start" if aligns[j] == "left" else "end",
            limit=widths[j] - 2 * pad,
        )  # fmt: skip
    y += row_h
    p.line(box.x0, y, box.x1, y, "line_strong", STROKES["axis"])
    for i, row in enumerate(rows):
        level = p.spread(i, len(rows))
        base = p.baseline(y, size, row_h / size)
        for j, cell in enumerate(row):
            color = "text"
            if aligns[j] == "right":
                direction = _direction_of(cell) if re.match(r"[+\u2212-]\s?\d", cell) else _FLAT
                color = {"up": "up", "down": "down"}.get(direction, "text")
            x = xs[j] + pad if aligns[j] == "left" else xs[j] + widths[j] - pad
            p.text(
                x, base, cell, size=size, fill=color, role="body",
                weight=500 if j == 0 else 400, anchor="start" if aligns[j] == "left" else "end",
                level=level, limit=widths[j] - 2 * pad,
            )  # fmt: skip
        y += row_h
        p.line(box.x0, y, box.x1, y, "line", STROKES["hair"], level=level)


# --------------------------------------------------------------------------- heatmap


def _heat_fill(tk: Mapping[str, str], scale: str, v: float) -> str:
    a = abs(v)
    t = next(step for limit, step in _HEAT_STEPS if a < limit)
    if scale == "corr":
        hue = tk["c1"] if v >= 0 else tk["c2"]
    else:
        hue = tk["up"] if v >= 0 else tk["down"]
    return blend(hue, tk["surface"], t)


def _draw_heatmap(p: _Page, box: Box) -> None:
    data = p.scene.data
    labels = [
        _string(v, p.where(f"labels[{i}]"))
        for i, v in enumerate(_sequence(data["labels"], p.where("labels"), 2, 30))
    ]
    n = len(labels)
    raw = _sequence(data["matrix"], p.where("matrix"), n, n)
    matrix = [
        [
            _number(v, p.where(f"matrix[{i}][{j}]"))
            for j, v in enumerate(_sequence(row, p.where(f"matrix[{i}]"), n, n))
        ]
        for i, row in enumerate(raw)
    ]
    scale = data.get("scale", "corr")
    if scale not in ("corr", "diverging"):
        raise VideoError(f"{p.where('scale')}: {scale!r} is not corr or diverging")
    if scale == "corr" and any(abs(v) > 1 + 1e-9 for row in matrix for v in row):
        raise VideoError(f"{p.where('matrix')}: correlations must lie between -1 and 1")
    peak = 1.0 if scale == "corr" else (max(abs(v) for row in matrix for v in row) or 1.0)
    limit = 6 if p.narrow else 8
    if n > limit:
        p.issue(
            "table_size",
            f"a {n} by {n} heatmap; the limit is {limit} by {limit} on this canvas",
            "show the instruments the story is about",
        )
    size = p.sz("tick")
    lead = LEADING["tick"]
    lab_cap = box.w * 0.28
    row_names = [lay.fit_text(_clean(s), lab_cap, [size], max_lines=1) for s in labels]
    lw = max(f.width for f in row_names) + 20
    legend_h = 0 if not p.narrow else size * lead + 64 + 16
    legend_w = 0 if p.narrow else 190
    head_h = size * lead + 12
    cw = min((box.w - lw - legend_w) / n, 180.0)
    ch = min((box.h - head_h - legend_h) / n, cw)
    gx = box.x0 + lw
    gy = box.y0 + head_h
    tk = p.tk
    for j, name in enumerate(labels):
        p.text(
            gx + (j + 0.5) * cw, p.baseline(box.y0, size, lead), name, size=size,
            fill="text_2", role="tick", anchor="middle", limit=cw, words=True,
        )  # fmt: skip
    for i in range(n):
        ybase = p.baseline(gy + i * ch + (ch - size * lead) / 2, size, lead)
        p.text(
            gx - 16, ybase, labels[i], size=size, fill="text_2", role="tick", anchor="end",
            limit=lw - 4,
        )  # fmt: skip
        for j in range(n):
            v = matrix[i][j]
            fill = _heat_fill(tk, scale, v / peak)
            p.rect(gx + j * cw + 2, gy + i * ch + 2, cw - 4, ch - 4, fill, rx=2)
            ink = max((tk["text"], tk["bg"]), key=lambda c, f=fill: contrast(c, f))
            p.text(
                gx + (j + 0.5) * cw, ybase, p.fmt(v, "number", 2), size=size, fill=ink, bg=fill,
                role="tick", anchor="middle", weight=500, limit=cw - 4, words=False,
            )  # fmt: skip
    samples = [-1.0, -0.55, -0.25, 0.0, 0.25, 0.55, 1.0]
    hi_text = p.fmt(peak, "number", 2, signed=True) if scale == "diverging" else "+1"
    lo_text = _clean(f"-{p.fmt(peak, 'number', 2)}") if scale == "diverging" else "\u22121"
    if p.narrow:
        sw = min(86.0, (box.w - 8) / 7)
        total = sw * 7
        ly = gy + n * ch + 24
        lx = box.x0 + (box.w - total) / 2
        for k, s in enumerate(samples):
            p.rect(lx + k * sw, ly, sw - 2, 40, _heat_fill(tk, scale, s))
        base = p.baseline(ly + 40 + 8, size, lead)
        p.text(lx, base, lo_text, size=size, fill="text_3", role="tick", words=False)
        p.text(
            lx + total / 2,
            base,
            "0",
            size=size,
            fill="text_3",
            role="tick",
            anchor="middle",
            words=False,
        )
        p.text(
            lx + total,
            base,
            hi_text,
            size=size,
            fill="text_3",
            role="tick",
            anchor="end",
            words=False,
        )
    else:
        lx = gx + n * cw + 56
        sh = min(56.0, max(24.0, n * ch / 7))
        ly = gy + (n * ch - 7 * sh) / 2
        for k, s in enumerate(reversed(samples)):
            p.rect(lx, ly + k * sh, 40, sh - 2, _heat_fill(tk, scale, s))
        for k, label in ((0, hi_text), (3, "0"), (6, lo_text)):
            p.text(
                lx + 56, ly + (k + 0.5) * sh + size * 0.35, label, size=size, fill="text_3",
                role="tick", words=False,
            )  # fmt: skip
