"""Plain-text description (alt text) of a scene, from its data only."""

from __future__ import annotations

from datetime import date

from vietquant.video.scenes.events import _move_chip
from vietquant.video.scenes.figures import _figure_items
from vietquant.video.scenes.line import _parse_line
from vietquant.video.scenes.page import (
    _clean,
    _mapping,
    _number,
    _Page,
    _parse_day,
    _sequence,
    _short_date,
    _string,
)
from vietquant.video.storyboard import Scene, Storyboard

# --------------------------------------------------------------------------- alt text


def scene_alt(storyboard: Storyboard, scene: Scene) -> str:
    """Plain-text description of what a scene shows, from its data only."""
    p = _Page(storyboard, scene)
    d = scene.data
    t = p.t
    head = scene.headline.strip()
    kind = scene.kind
    parts: list[str] = []
    if kind == "title":
        parts = [
            t("Màn hình tiêu đề", "Title card"),
            head or storyboard.title,
            _clean(str(d.get("subtitle", ""))),
            p.fmt(storyboard.as_of, "date"),
        ]
    elif kind == "kpi":
        parts = [t("Số liệu chính", "Key figures"), head]
        for f in _figure_items(p, d["items"], p.where("items"), 1, 3):
            bits = [f.label, f.value, f.delta, f.context]
            parts.append(": ".join(b for b in (f.label, " ".join(x for x in bits[1:3] if x)) if b))
            if f.context:
                parts[-1] += f" ({f.context})"
    elif kind == "line":
        ld = _parse_line(p)
        parts = [t("Biểu đồ đường", "Line chart"), head]
        if ld.unit:
            parts.append(ld.unit)
        for s in ld.series:
            first, last = s.ys[0], s.ys[-1]
            lo, hi = min(s.ys), max(s.ys)
            when = (
                f"{_short_date(date.fromordinal(int(s.xs[0])), p.lang, storyboard.as_of)}"
                if ld.is_date
                else p.fmt(s.xs[0], "number", 0)
            )
            parts.append(
                t(
                    f"{s.name}: từ {p.fmt(first)} ({when}) đến {p.fmt(last)}, "
                    f"thấp nhất {p.fmt(lo)}, cao nhất {p.fmt(hi)}.",
                    f"{s.name}: from {p.fmt(first)} ({when}) to {p.fmt(last)}, "
                    f"low {p.fmt(lo)}, high {p.fmt(hi)}.",
                )
            )
        for x, label, _ in ld.annotations:
            day = (
                _short_date(date.fromordinal(int(x)), p.lang, storyboard.as_of)
                if ld.is_date
                else p.fmt(x)
            )
            parts.append(f"{day}: {label}")
    elif kind == "bars":
        parts = [t("Biểu đồ cột ngang xếp hạng", "Ranked bar chart"), head]
        raw = _sequence(d["items"], p.where("items"), 1, 40)
        rows = sorted(
            (
                (
                    _string(_mapping(r, "item").get("label"), "label"),
                    _number(_mapping(r, "item").get("value"), "value"),
                    str(_mapping(r, "item").get("display") or ""),
                )
                for r in raw
            ),
            key=lambda r: -r[1],
        )
        parts.append("; ".join(f"{a} {c or p.fmt(b)}" for a, b, c in rows) + ".")
    elif kind == "news":
        parts = [t("Tin tức", "News"), head]
        for it in _sequence(d["items"], p.where("items"), 1, 3):
            it = _mapping(it, "item")
            line = f"{it.get('headline', '')} ({it.get('source', '')})"
            if it.get("move"):
                line += f", {_move_chip(p, it['move'], 'move')[0]}"
            parts.append(line)
    elif kind == "timeline":
        parts = [t("Dòng thời gian", "Timeline"), head]
        for ev in _sequence(d["events"], p.where("events"), 2, 8):
            ev = _mapping(ev, "event")
            day = _short_date(_parse_day(ev.get("date"), "date"), p.lang, storyboard.as_of)
            parts.append(f"{day}: {ev.get('label', '')}")
    elif kind == "table":
        cols = [str(_mapping(c, "column").get("label", "")) for c in d["columns"]]
        parts = [t("Bảng", "Table"), head, t("Cột: ", "Columns: ") + ", ".join(cols)]
        parts.append(t(f"{len(d['rows'])} dòng.", f"{len(d['rows'])} rows."))
        for row in list(d["rows"])[:3]:
            parts.append(" | ".join(str(c) for c in row))
    elif kind == "callout":
        parts = [
            t("Phát biểu nổi bật", "Callout"),
            head,
            _clean(str(d["text"])),
            str(d.get("attribution", "")),
        ]
    elif kind == "compare":
        parts = [t("So sánh hai số liệu", "Comparison of two figures"), head]
        for k in ("left", "right"):
            f = _figure_items(p, [d[k]], p.where(k), 1, 1)[0]
            parts.append(f"{f.label}: {f.value}" + (f" ({f.context})" if f.context else ""))
    elif kind == "heatmap":
        labels = [str(v) for v in d["labels"]]
        parts = [t("Bản đồ nhiệt", "Heatmap"), head, ", ".join(labels)]
        best = None
        for i, row in enumerate(d["matrix"]):
            for j, v in enumerate(row):
                if i < j and (best is None or abs(v) > abs(best[0])):
                    best = (v, labels[i], labels[j])
        if best:
            parts.append(
                t(
                    f"Cặp có giá trị tuyệt đối lớn nhất: {best[1]} và {best[2]}, {p.fmt(best[0])}.",
                    f"Largest pair by absolute value: {best[1]} and {best[2]}, {p.fmt(best[0])}.",
                )
            )
    elif kind == "sources":
        parts = [t("Nguồn dữ liệu", "Sources"), head]
        for sid in d["items"]:
            s = storyboard.source(str(sid))
            parts.append(", ".join(x for x in (s.name, s.published, s.url) if x))
    else:
        parts = [t("Màn hình kết", "Closing card"), head, _clean(str(d["disclaimer"]))]
    text = " ".join(_clean(x).strip() for x in parts if x and str(x).strip())
    return text if text.endswith((".", "!", "?")) else text + "."
