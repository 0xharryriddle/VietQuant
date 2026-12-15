"""Scenes about events and provenance: ``news``, ``timeline`` and ``sources``."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from vietquant.video import layout as lay
from vietquant.video.design import (
    LEADING,
    RADII,
    STROKES,
    Box,
)
from vietquant.video.scenes.page import (
    _DOWN,
    _FLAT,
    _UP,
    SPACE_M,
    SPACE_S,
    _clean,
    _mapping,
    _Page,
    _parse_day,
    _sequence,
    _short_date,
    _string,
)
from vietquant.video.storyboard import VideoError

# --------------------------------------------------------------------------- news


def _clock(p: _Page, published: str) -> str:
    text = published.strip()
    if not text:
        return ""
    try:
        if len(text) > 10 and text[10] in "T ":
            when = datetime.fromisoformat(text.replace("Z", "+00:00"))
            day = _short_date(when.date(), p.lang, p.sb.as_of)
            return f"{day} {when.hour:02d}:{when.minute:02d}"
        return _short_date(date.fromisoformat(text), p.lang, p.sb.as_of)
    except ValueError:
        return text


def _move_chip(p: _Page, move: Any, where: str) -> tuple[str, str]:
    if isinstance(move, Mapping):
        text = _string(move.get("text", move.get("label", "")), f"{where}.text")
        direction = move.get("direction")
        if direction not in (None, _UP, _DOWN, _FLAT):
            raise VideoError(f"{where}.direction: {direction!r} is not one of up, down, flat")
    else:
        text = _string(move, where)
        direction = None
    prefix = p.t("Trùng với", "Coincided with")
    full = text if text.lower().startswith(prefix.lower()) else f"{prefix} {text}"
    sign_text = _clean(text)
    if direction is None:
        match = re.search(r"([+\u2212])\s?\d", sign_text)
        direction = {"+": _UP, "\u2212": _DOWN}.get(match.group(1), _FLAT) if match else _FLAT
    return full, str(direction)


@dataclass
class _News:
    headline: str
    source: str
    clock: str
    summary: str
    chip: tuple[str, str] | None


def _news_card(
    p: _Page,
    it: _News,
    x: float,
    y: float,
    w: float,
    *,
    hstep: int,
    summary: bool,
    level: int,
    height: float | None = None,
) -> float:
    pad = 28
    inner = w - 2 * pad
    top = y + pad
    size = p.sz("label", 1)
    meta_lead = LEADING["label"]
    cy = top
    src_fit = p.fit(it.source, inner, "label", 1, weight=500, steps=[size])
    clock_w = lay.measure(it.clock, p.sz("meta"), mono=True) if it.clock else 0.0
    one_row = src_fit.width + clock_w + 24 <= inner
    cy_after = p.block(
        src_fit,
        x + pad,
        cy,
        role="label",
        fill="text_2",
        bg="surface",
        weight=500,
        level=level,
        limit=inner,
    )
    if it.clock:
        if one_row:
            base = p.baseline(cy, size, meta_lead)
            p.text(
                x + w - pad,
                base,
                it.clock,
                size=p.sz("meta"),
                fill="text_3",
                bg="surface",
                role="meta",
                mono=True,
                anchor="end",
                level=level,
                limit=inner,
                words=False,
            )
        else:
            cy_after, _ = p.one(
                x + pad,
                cy_after,
                it.clock,
                size=p.sz("meta"),
                role="meta",
                fill="text_3",
                bg="surface",
                mono=True,
                level=level,
                limit=inner,
                words=False,
            )
    cy = cy_after + SPACE_S
    steps = list(p.cv.sizes("subhead"))[hstep:] or [p.cv.sizes("subhead")[-1]]
    hf = p.fit(it.headline, inner, "subhead", 3 if p.narrow else 4, weight=600, steps=steps[:1])
    cy = p.block(
        hf, x + pad, cy, role="subhead", bg="surface", weight=600, level=level, limit=inner
    )
    if summary and it.summary:
        cy += SPACE_S
        sf = p.fit(it.summary, inner, "label", 2 if p.narrow else 3, steps=[p.sz("label", 2)])
        cy = p.block(
            sf, x + pad, cy, role="label", fill="text_2", bg="surface", level=level, limit=inner
        )
    if it.chip:
        text, direction = it.chip
        cs = p.sz("label", 2)
        cf = p.fit(text, inner - 56, "label", 2, steps=[cs])
        cy += SPACE_M
        ch = len(cf.lines) * cs * LEADING["label"] + 20
        cw = min(inner, cf.width + 56)
        fill, ink = {_UP: ("up_soft", "up"), _DOWN: ("down_soft", "down")}.get(
            direction, ("sunken", "text_2")
        )
        p.rect(x + pad, cy, cw, ch, fill, rx=RADII["chip"], level=level)
        p.triangle(x + pad + 22, cy + ch / 2, cs * 0.55, direction, ink, level=level)
        p.block(
            cf,
            x + pad + 40,
            cy + 10,
            role="label",
            fill=ink,
            bg=fill,
            level=level,
            limit=inner - 56,
        )
        cy += ch
    total = cy + pad - y
    return total


def _draw_news(p: _Page, box: Box) -> None:
    raw = _sequence(p.scene.data["items"], p.where("items"), 1, 3)
    items = []
    for i, item in enumerate(raw):
        w = p.where(f"items[{i}]")
        item = _mapping(item, w)
        src = _string(item.get("source", ""), f"{w}.source")
        try:
            src = p.sb.source(src).name
        except VideoError:
            pass
        move = item.get("move")
        items.append(
            _News(
                _string(item.get("headline", ""), f"{w}.headline"),
                src,
                _clock(p, _string(item.get("published", ""), f"{w}.published", empty=True)),
                _string(item.get("summary", ""), f"{w}.summary", empty=True),
                _move_chip(p, move, f"{w}.move") if move else None,
            )
        )
    n = len(items)
    if not p.narrow:
        span = {1: 8, 2: 6, 3: 4}[n]
        cells = [p.cv.column(i * span, span) for i in range(n)]
        cells = [(x, w) for x, w in cells]
    else:
        cells = [(box.x0, box.w)] * n
    n_steps = len(p.cv.sizes("subhead"))

    def card_h(it: _News, w: float, hstep: int, with_summary: bool) -> float:
        return p.dry(lambda: _news_card(p, it, 0, 0, w, hstep=hstep, summary=with_summary, level=1))

    plan = (n_steps - 1, False)
    for with_summary in (True, False):
        for hstep in range(n_steps):
            hs = [
                card_h(it, w, hstep, with_summary) for it, (_, w) in zip(items, cells, strict=True)
            ]
            total = max(hs) if not p.narrow else sum(hs) + (n - 1) * SPACE_M
            if total <= box.h:
                plan = (hstep, with_summary)
                break
        else:
            continue
        break
    hstep, with_summary = plan
    heights = [card_h(it, w, hstep, with_summary) for it, (_, w) in zip(items, cells, strict=True)]
    if (max(heights) if not p.narrow else sum(heights) + (n - 1) * SPACE_M) > box.h:
        p.issue(
            "overflow",
            "the news cards do not fit the scene",
            "show fewer cards or shorten the headlines",
        )
    y = box.y0
    for i, (it, (x, w)) in enumerate(zip(items, cells, strict=True)):
        level = p.spread(i, n)
        h = max(heights) if not p.narrow else heights[i]
        p.rect(x, y, w, h, "surface", rx=RADII["card"], level=level, stroke="line", sw=2)
        _news_card(p, it, x, y, w, hstep=hstep, summary=with_summary, level=level)
        if p.narrow:
            y += h + SPACE_M


# --------------------------------------------------------------------------- timeline


def _draw_timeline(p: _Page, box: Box) -> None:
    raw = _sequence(p.scene.data["events"], p.where("events"), 2, 8)
    events = []
    for i, ev in enumerate(raw):
        w = p.where(f"events[{i}]")
        ev = _mapping(ev, w)
        events.append(
            (
                _parse_day(ev.get("date"), f"{w}.date"),
                _string(ev.get("label", ""), f"{w}.label"),
                _string(ev.get("detail", ""), f"{w}.detail", empty=True),
            )
        )
    n = len(events)
    same_year = all(d.year == p.sb.as_of.year for d, _, _ in events)
    dates = [
        (_short_date(d, p.lang, p.sb.as_of) if same_year else p.fmt(d, "date"))
        for d, _, _ in events
    ]
    gap = SPACE_M if n <= 5 else SPACE_S
    steps = list(dict.fromkeys([*p.cv.sizes("subhead"), *p.cv.sizes("body")]))

    def draw(size: int, emit: bool, gap: float) -> float:
        date_w = max(lay.measure(s, size, weight=600) for s in dates)
        axis_x = box.x0 + date_w + 36
        text_x = axis_x + 36
        tw = box.x1 - text_x
        y = box.y0
        for i, ((_, label, detail), ds) in enumerate(zip(events, dates, strict=True)):
            level = p.spread(i, n)
            lf = p.fit(label, tw, "body", 2, weight=500, steps=[size])
            df = p.fit(detail, tw, "label", 2, steps=[p.sz("label", 9)]) if detail else None
            lead = LEADING["body"]
            h = len(lf.lines) * size * lead + (
                (len(df.lines) * df.size * LEADING["label"] + 4) if df else 0
            )
            if emit:
                base = p.baseline(y, size, lead)
                p.text(
                    box.x0 + date_w,
                    base,
                    ds,
                    size=size,
                    fill="text_2",
                    weight=600,
                    role="body",
                    anchor="end",
                    level=level,
                    limit=date_w,
                )
                p.circle(axis_x, base - size * 0.32, 9, "text", level=level)
                yy = p.block(lf, text_x, y, role="body", weight=500, level=level, limit=tw)
                if df:
                    p.block(df, text_x, yy + 4, role="label", fill="text_2", level=level, limit=tw)
            y += h + gap
        if emit and n > 1:
            first = p.baseline(box.y0, size, LEADING["body"]) - size * 0.32
            last_top = (
                y
                - gap
                - (
                    len(p.fit(events[-1][1], tw, "body", 2, weight=500, steps=[size]).lines)
                    * size
                    * LEADING["body"]
                    + (
                        (
                            len(
                                p.fit(events[-1][2], tw, "label", 2, steps=[p.sz("label", 9)]).lines
                            )
                            * p.sz("label", 9)
                            * LEADING["label"]
                            + 4
                        )
                        if events[-1][2]
                        else 0
                    )
                )
            )
            last = p.baseline(last_top, size, LEADING["body"]) - size * 0.32
            p.line(axis_x, first, axis_x, last, "line_strong", STROKES["hair"], level=1)
        return y - gap - box.y0

    chosen = steps[-1]
    for size in steps:
        if p.dry(lambda s=size: draw(s, False, gap)) <= box.h:
            chosen = size
            break
    natural = p.dry(lambda: draw(chosen, False, gap))
    if natural > box.h:
        p.issue(
            "overflow",
            "the timeline does not fit the scene",
            "show fewer events or shorten the labels",
        )
    extra = max(0.0, min(40.0, (box.h - natural) / max(n - 1, 1)))
    draw(chosen, True, gap + extra)


# --------------------------------------------------------------------------- sources


def _short_url(url: str, max_chars: int) -> str:
    text = re.sub(r"^https?://(www\.)?", "", url).rstrip("/")
    if len(text) <= max_chars:
        return text
    host, _, path = text.partition("/")
    if len(host) + 2 <= max_chars and path:
        return f"{host}/\u2026"
    return text[: max(max_chars - 1, 1)] + "\u2026"


def _draw_sources(p: _Page, box: Box) -> None:
    raw = _sequence(p.scene.data["items"], p.where("items"), 1, 12)
    srcs = [p.sb.source(_string(s, p.where(f"items[{i}]"))) for i, s in enumerate(raw)]
    n = len(srcs)
    if n > 8:
        p.issue(
            "table_size",
            f"{n} sources; the limit is 8",
            "list the sources the numbers come from and link the rest in the description",
        )
    two = (not p.narrow) and n > 4
    per = math.ceil(n / 2) if two else n
    col_w = (box.w - p.cv.gutter * 2) / 2 if two else box.w
    steps = list(p.cv.sizes("body"))[1:] or list(p.cv.sizes("body"))
    msize = p.sz("meta")
    chosen = steps[-1]

    def row_height(size: int) -> float:
        return size * LEADING["body"] + msize * LEADING["meta"] + 24

    for size in steps:
        if per * row_height(size) - 24 <= box.h:
            chosen = size
            break
    if per * row_height(chosen) - 24 > box.h:
        p.issue(
            "overflow",
            "the sources do not fit the scene",
            "list fewer sources",
        )
    for i, s in enumerate(srcs):
        col, idx = divmod(i, per) if two else (0, i)
        x = box.x0 + col * (col_w + p.cv.gutter * 2)
        top = box.y0 + idx * row_height(chosen)
        level = p.spread(i, n)
        nf = p.fit(s.name, col_w, "body", 1, weight=600, steps=[chosen])
        y = p.block(nf, x, top, role="body", weight=600, level=level, limit=col_w)
        published = _clock(p, s.published) if s.published else ""
        max_chars = int(col_w / (0.61 * msize)) - (len(published) + 3 if published else 0)
        url = _short_url(s.url, max(max_chars, 8)) if s.url else ""
        meta = " \u00b7 ".join(x_ for x_ in (published, url) if x_)
        if meta:
            p.one(
                x,
                y,
                meta,
                size=msize,
                role="meta",
                fill="text_3",
                mono=True,
                level=level,
                limit=col_w,
                words=False,
            )
        p.line(
            x,
            top + row_height(chosen) - 12,
            x + col_w,
            top + row_height(chosen) - 12,
            "line",
            STROKES["hair"],
            level=level,
        )
