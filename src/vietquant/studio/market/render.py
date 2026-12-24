"""Chart images and TikTok carousels of the daily market report (need the ``[studio]`` extra)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from vietquant.studio.facts import FactSheet, format_value
from vietquant.studio.market.compute import (
    _SECTOR_VI,
    CHART_NAMES,
    MAP_MAX_TILES,
    _known,
    _map_rows,
    chart_name,
)
from vietquant.studio.market.text import market_titles
from vietquant.studio.panel import MarketDataset
from vietquant.studio.textcheck import SYNTHETIC_PREFIX
from vietquant.studio.writer import render


def _extremes(points: Sequence[tuple[date, float]], kind: str, lang: str, decimals: int, fm):
    """Callouts at the last, highest and lowest point of a series."""
    if len(points) < 2:
        return []
    vi = lang == "vi"
    names = {
        "last": "Hôm nay" if vi else "Latest",
        "hi": "Cao nhất" if vi else "High",
        "lo": "Thấp nhất" if vi else "Low",
    }
    hi = max(range(len(points)), key=lambda i: points[i][1])
    lo = min(range(len(points)), key=lambda i: points[i][1])
    labels: dict[int, list[str]] = {}
    for idx, key in ((len(points) - 1, "last"), (hi, "hi"), (lo, "lo")):
        labels.setdefault(idx, []).append(names[key])
    return [
        fm.Annotation(
            points[idx][0],
            f"{' / '.join(parts)}: "
            f"{format_value(points[idx][1], kind, lang, decimals=decimals, signed=kind == 'vnd')}",
        )
        for idx, parts in sorted(labels.items())
    ]


def _synthetic(sheet: FactSheet, lang: str) -> str:
    if sheet.provenance.get("source") != "synthetic":
        return ""
    return SYNTHETIC_PREFIX[lang]


def _render_set(dataset, sheet: FactSheet, lang: str, brand: str, *, story: bool):
    """Chart drawers ``{name: (draw(page) -> bytes, visible text)}`` for X or the carousel.

    Needs matplotlib.  ``story`` selects the 1080x1920 canvas (JPEG) with annotated lines instead
    of the daily-bar charts.
    """
    from dataclasses import replace

    from vietquant.studio import charts as ch
    from vietquant.studio import formats as fm

    vi = lang == "vi"
    canvas = fm.STORY if story else fm.X_WIDE
    img = "jpeg" if story else "png"
    source = str(sheet.provenance.get("source") or dataset.meta.get("source", "unknown"))
    sha = str(sheet.provenance.get("data_sha256", ""))
    index = str(sheet.value("index_name"))
    titles = market_titles(sheet, lang)
    meta = ch.ChartMeta(lang, sheet.as_of, source, sha, brand)
    synth = _synthetic(sheet, lang)
    when = sheet.fmt("as_of", lang)
    out: dict[str, tuple] = {}

    def frame(name: str, kicker: str, subtitle: str = "", note: str = ""):
        return fm.Frame(
            lang,
            sheet.as_of,
            source,
            sha,
            brand,
            kicker=synth + kicker,
            title=titles.get(name, ""),
            subtitle=subtitle,
            note=note,
        )

    def put(name: str, fr, draw) -> None:
        text = "\n".join(p for p in (fr.kicker, fr.title, fr.subtitle, fr.note) if p)
        out[name] = (lambda page, fr=fr, draw=draw: draw(replace(fr, page=page)), text)

    view = dataset.until(sheet.as_of)
    rows = _map_rows(view.panel, sheet.as_of)
    if rows:
        limit = 150 if story else MAP_MAX_TILES
        other = "Khác" if vi else "Other"
        tiles = [
            fm.Tile(
                s,
                v,
                r,
                group=(_SECTOR_VI.get(sec, sec) if vi else sec) or other,
                state=st,
            )
            for s, sec, v, r, st in rows[:limit]
        ]
        put(
            "market_map",
            frame(
                "market_map",
                "BẢN ĐỒ THỊ TRƯỜNG" if vi else "MARKET MAP",
                "Kích thước: giá trị khớp lệnh; màu: lợi suất trong phiên"
                if vi
                else "Size: matched value; colour: return on the day",
                "Tím: đóng cửa giá trần; xanh lơ: giá sàn"
                if vi
                else "Purple: closed at ceiling; cyan: at floor",
            ),
            lambda fr, tiles=tiles: fm.treemap(fr, tiles, canvas=canvas, fmt=img),
        )
    contrib = list(sheet.tables["contributions"].rows())
    if contrib:
        n = 7 if story else 10
        ups = [r for r in contrib if r["points"] > 0][:n]
        downs = [r for r in reversed(contrib) if r["points"] < 0][:n]
        items = [(str(r["symbol"]), float(r["points"])) for r in ups + downs]
        put(
            "contributions",
            frame(
                "contributions",
                "ĐIỂM ĐÓNG GÓP" if vi else "POINTS CONTRIBUTED",
                f"Điểm của {index} (ước tính)" if vi else f"{index} points (estimated)",
                "Ước tính theo vốn hóa phiên trước, quy về đúng số điểm thay đổi của chỉ số"
                if vi
                else "Estimated from previous-day capitalisation, scaled to the index change",
            ),
            lambda fr, items=items: fm.ranked_bars(
                fr, items, value_kind="number", max_items=2 * n, canvas=canvas, fmt=img
            ),
        )
    breadth_rows = list(sheet.tables["breadth_history"].rows())
    if breadth_rows:
        sub = f"{len(breadth_rows)} phiên gần nhất" if vi else f"Last {len(breadth_rows)} sessions"
        fr = frame(
            "breadth",
            "ĐỘ RỘNG THỊ TRƯỜNG" if vi else "MARKET BREADTH",
            "Mã tăng trừ mã giảm" if vi else "Advancers minus decliners",
        )
        points = [(r["date"], float(r["net"])) for r in breadth_rows]
        if story:
            label = "Tăng trừ giảm" if vi else "Up minus down"
            put(
                "breadth",
                fr,
                lambda f, p=points, label=label: fm.annotated_line(
                    f,
                    {label: p},
                    highlight=label,
                    annotations=_extremes(p, "int", lang, 0, fm),
                    value_kind="int",
                    hlines=[0.0],
                    canvas=canvas,
                    fmt=img,
                ),
            )
        else:
            put(
                "breadth",
                fr,
                lambda f, p=points, sub=sub: ch.time_bars(
                    p, title=f.title, subtitle=sub, meta=meta, value_kind="int"
                ),
            )
    flow_rows = list(sheet.tables["foreign_history"].rows())
    if flow_rows:
        sub = f"{len(flow_rows)} phiên gần nhất" if vi else f"Last {len(flow_rows)} sessions"
        fr = frame(
            "foreign_flow",
            "KHỐI NGOẠI" if vi else "FOREIGN FLOW",
            "Giá trị ròng mỗi phiên (dương là mua ròng)"
            if vi
            else "Net value per session (positive = net buying)",
        )
        points = [(r["date"], float(r["net_value"])) for r in flow_rows]
        if story:
            label = "Ròng" if vi else "Net"
            put(
                "foreign_flow",
                fr,
                lambda f, p=points, label=label: fm.annotated_line(
                    f,
                    {label: p},
                    highlight=label,
                    annotations=_extremes(p, "vnd", lang, 1, fm),
                    value_kind="vnd",
                    hlines=[0.0],
                    canvas=canvas,
                    fmt=img,
                ),
            )
        else:
            put(
                "foreign_flow",
                fr,
                lambda f, p=points, sub=sub: ch.time_bars(
                    p, title=f.title, subtitle=sub, meta=meta, value_kind="vnd"
                ),
            )
    sector_rows = list(sheet.tables["sector_returns"].rows())
    cap = 10 if story else 20
    if len(sector_rows) > cap:
        sector_rows = sector_rows[: cap // 2] + sector_rows[-(cap // 2) :]
    if sector_rows:
        items = [
            (
                _SECTOR_VI.get(str(r["sector"]), str(r["sector"])) if vi else str(r["sector"]),
                float(r["median_return"]),
            )
            for r in sector_rows
        ]
        put(
            "sectors",
            frame(
                "sectors",
                "NGÀNH" if vi else "SECTORS",
                "Lợi suất trung vị của các mã trong ngành; chỉ ngành có ít nhất ba mã"
                if vi
                else "Median return of member stocks; only sectors with at least three stocks",
            ),
            lambda fr, items=items: fm.ranked_bars(
                fr, items, value_kind="pct", max_items=cap, canvas=canvas, fmt=img
            ),
        )
    ma_rows = list(sheet.tables["above_ma_history"].rows())
    ma_series = {
        f"MA{w}": [
            (r["date"], float(r[f"pct_above_ma{w}"]))
            for r in ma_rows
            if r[f"pct_above_ma{w}"] is not None
        ]
        for w in (50, 200)
    }
    ma_series = {k: v for k, v in ma_series.items() if v}
    if ma_series:
        top = next(iter(ma_series))
        put(
            "above_ma",
            frame(
                "above_ma",
                "XU HƯỚNG NỘI TẠI" if vi else "INTERNAL TREND",
                "Tỷ lệ mã đóng cửa trên đường trung bình động, giá đã điều chỉnh"
                if vi
                else "Share of stocks closing above their moving average, adjusted prices",
            ),
            lambda fr, s=ma_series, top=top: fm.annotated_line(
                fr,
                s,
                highlight=top,
                annotations=_extremes(s[top], "pct", lang, 1, fm),
                value_kind="pct",
                canvas=canvas,
                fmt=img,
            ),
        )
    regime_rows = list(sheet.tables["index_regime"].rows())
    if regime_rows:
        points = [(r["date"], float(r["close"])) for r in regime_rows]
        spans = _turbulent_spans(regime_rows)
        put(
            "index_regime",
            frame(
                "index_regime",
                "CHẾ ĐỘ THỊ TRƯỜNG" if vi else "MARKET REGIME",
                "Vùng tô: mô hình jump báo trạng thái biến động cao (chỉ dùng dữ liệu quá khứ)"
                if vi
                else "Shaded: jump model flags the turbulent state (past data only)",
            ),
            lambda fr, p=points, spans=spans: fm.annotated_line(
                fr,
                {index: p},
                highlight=index,
                annotations=_extremes(p, "number", lang, 2, fm),
                value_kind="number",
                shade=spans,
                canvas=canvas,
                fmt=img,
            ),
        )
    if not story:
        card = [
            (
                index,
                f"{sheet.fmt('index_close', lang)} "
                f"({sheet.fmt('index_ret_1d', lang, signed=True)})",
            ),
            (
                "Tăng / giảm / đứng giá" if vi else "Up / down / unchanged",
                f"{sheet.fmt('advances', lang)} / {sheet.fmt('declines', lang)} / "
                f"{sheet.fmt('unchanged', lang)}",
            ),
            (
                "Trần / sàn" if vi else "Ceiling / floor",
                f"{sheet.fmt('ceiling_total', lang)} / {sheet.fmt('floor_total', lang)}",
            ),
            ("Giá trị khớp lệnh" if vi else "Matched value", sheet.fmt("value_total", lang)),
            ("Mã trên MA50" if vi else "Above MA50", sheet.fmt("pct_above_ma50", lang)),
            (
                "Khối ngoại ròng" if vi else "Foreign net",
                sheet.fmt("foreign_net_today", lang, signed=True),
            ),
        ]
        heading = ("Thị trường phiên " if vi else "Market session ") + when
        out["summary"] = (
            lambda page: ch.stat_card(
                heading,
                card,
                subtitle="Thống kê tổng hợp" if vi else "Summary statistics",
                meta=meta,
            ),
            heading,
        )
    return out


def market_charts(
    dataset: MarketDataset,
    sheet: FactSheet,
    *,
    brand: str = "VietQuant",
    langs: Sequence[str] = ("vi", "en"),
) -> dict[str, bytes]:
    """X charts per language (:func:`chart_name`, 16:9 PNG); ``ImportError`` without matplotlib.

    Titles are takeaway sentences from :func:`market_titles`.  Charts whose inputs are missing
    (no foreign data, no regime, no listed shares) are omitted.
    """
    out: dict[str, bytes] = {}
    for lang in langs:
        for name, (draw, _text) in _render_set(dataset, sheet, lang, brand, story=False).items():
            out[chart_name(name, lang)] = draw("")
    return out


def _caption(sheet: FactSheet, lang: str) -> tuple[str, str]:
    """Unfinalized TikTok ``(title, description)`` with 3-6 key numbers."""
    from vietquant.studio.carousel import TITLE_LIMIT, utf16_len

    vi = lang == "vi"
    synth = _synthetic(sheet, lang)
    title = render(
        synth
        + (
            "{index_name} {index_ret_1d:+}: {advances} mã tăng, {declines} mã giảm"
            if vi
            else "{index_name} {index_ret_1d:+}: {advances} up, {declines} down"
        ),
        sheet,
        lang,
    )
    if utf16_len(title) > TITLE_LIMIT:
        title = render(synth + "{index_name} {index_ret_1d:+}", sheet, lang)
    lines = [
        synth
        + (
            "Phiên {as_of}: {index_name} đóng cửa {index_close} điểm ({index_ret_1d:+})."
            if vi
            else "Session {as_of}: {index_name} closed at {index_close} ({index_ret_1d:+})."
        )
    ]
    if _known(sheet, "advances", "declines", "unchanged"):
        lines.append(
            "{advances} mã tăng, {declines} mã giảm, {unchanged} mã đứng giá."
            if vi
            else "{advances} up, {declines} down, {unchanged} unchanged."
        )
    if _known(sheet, "ceiling_total", "floor_total"):
        lines.append(
            "{ceiling_total} mã đóng cửa giá trần, {floor_total} mã giá sàn."
            if vi
            else "{ceiling_total} closed at ceiling, {floor_total} at floor."
        )
    if _known(sheet, "value_total"):
        lines.append("Giá trị khớp lệnh {value_total}." if vi else "Matched value {value_total}.")
    if _known(sheet, "foreign_net_today"):
        lines.append(
            "Khối ngoại ròng {foreign_net_today:+}." if vi else "Foreign net {foreign_net_today:+}."
        )
    if _known(sheet, "contrib_up1_symbol"):
        lines.append(
            "Mã đóng góp điểm nhiều nhất (ước tính): {contrib_up1_symbol} "
            "({contrib_up1_points:+} điểm)."
            if vi
            else "Largest estimated point contributor: {contrib_up1_symbol} "
            "({contrib_up1_points:+} points)."
        )
    lines.append(
        "Chỉ là thống kê mô tả từ dữ liệu giao dịch. Lưu lại để so sánh với phiên sau."
        if vi
        else "Descriptive statistics from trading data only. Save it to compare next session."
    )
    return title, render("\n".join(lines), sheet, lang)


def market_carousels(
    dataset: MarketDataset,
    sheet: FactSheet,
    *,
    brand: str = "VietQuant",
    langs: Sequence[str] = ("vi", "en"),
):
    """TikTok photo carousel per language (``{lang: Carousel}``, 1080x1920 JPEG slides).

    Cover (index change as the hook), market map, points contributed, breadth, foreign flow,
    sectors, trend, regime and a closing method slide; slides whose inputs are missing are
    left out.  ``ImportError`` without matplotlib.  Synthetic data is labelled on every slide
    and in the caption.
    """
    from dataclasses import replace

    from vietquant.studio import formats as fm
    from vietquant.studio.carousel import Carousel, Slide, finalize_caption
    from vietquant.studio.textcheck import DISCLAIMER

    result = {}
    for lang in langs:
        ret = sheet.value("index_ret_1d")
        if ret is None:
            continue
        vi = lang == "vi"
        source = str(sheet.provenance.get("source", "unknown"))
        sha = str(sheet.provenance.get("data_sha256", ""))
        synth = _synthetic(sheet, lang)
        titles = market_titles(sheet, lang)
        charts = _render_set(dataset, sheet, lang, brand, story=True)
        when = sheet.fmt("as_of", lang)
        cover_frame = fm.Frame(
            lang,
            sheet.as_of,
            source,
            sha,
            brand,
            kicker=synth + (f"SAU PHIÊN {when}" if vi else f"CLOSE {when}"),
            title=titles.get("cover", ""),
        )
        points = (
            f" ({sheet.fmt('index_points_1d', lang, signed=True)} {'điểm' if vi else 'points'})"
            if _known(sheet, "index_points_1d")
            else ""
        )
        big = sheet.fmt("index_ret_1d", lang, signed=True)
        caption = (
            f"{sheet.fmt('index_name', lang)} "
            + ("đóng cửa " if vi else "closed at ")
            + sheet.fmt("index_close", lang)
            + (" điểm" if vi else "")
            + points
        )
        tone = "up" if ret > 0 else "down" if ret < 0 else "neutral"
        cover_text = "\n".join(
            p for p in (cover_frame.kicker, big, caption, cover_frame.title) if p
        )
        label = fm.source_text(source, lang)
        lines = [f"Nguồn dữ liệu: {label}" if vi else f"Data source: {label}"]
        if _known(sheet, "contrib_up1_symbol"):
            lines.append(
                "Điểm đóng góp là ước tính theo vốn hóa phiên trước"
                if vi
                else "Points contributed are estimated from previous-day capitalisation"
            )
        lines.append(
            "Độ rộng, trần/sàn và ngành chỉ tính trên các mã có trong dữ liệu"
            if vi
            else "Breadth, limits and sectors only cover stocks in the dataset"
        )
        lines.append(
            "Chỉ là thống kê mô tả, không phải khuyến nghị đầu tư"
            if vi
            else "Descriptive statistics only, not investment advice"
        )
        if synth:
            lines.append(
                "Dữ liệu mô phỏng, không phải dữ liệu thị trường thật"
                if vi
                else "Synthetic data, not real market data"
            )
        lines.append(
            "Lưu lại để so sánh với phiên sau" if vi else "Save it to compare with the next session"
        )
        closing_frame = fm.Frame(
            lang,
            sheet.as_of,
            source,
            sha,
            brand,
            kicker=synth + ("PHƯƠNG PHÁP" if vi else "METHOD"),
            title="Phương pháp và nguồn dữ liệu" if vi else "Method and data sources",
        )
        closing_text = "\n".join(
            [closing_frame.kicker, closing_frame.title, *lines, DISCLAIMER[lang]]
        )
        order = [n for n in CHART_NAMES if n in charts and n != "summary"]
        total = len(order) + 2
        slides = [
            Slide(
                "cover",
                fm.cover(
                    cover_frame,
                    big=big,
                    big_caption=caption,
                    tone=tone,
                    canvas=fm.STORY,
                    fmt="jpeg",
                ),
                cover_text,
            )
        ]
        for i, name in enumerate(order, 2):
            draw, text = charts[name]
            slides.append(Slide(name, draw(f"{i}/{total}"), text))
        slides.append(
            Slide(
                "closing",
                fm.closing(
                    replace(closing_frame, page=f"{total}/{total}"),
                    lines=lines,
                    canvas=fm.STORY,
                    fmt="jpeg",
                ),
                closing_text,
            )
        )
        title, description = _caption(sheet, lang)
        tags = ["#chungkhoan", "#dulieu"] if vi else ["#stocks", "#marketdata"]
        name = str(sheet.value("index_name"))
        if name.isalpha():
            tags.append(f"#{name}")
        title, description = finalize_caption(title, description, lang, sheet, hashtags=tags)
        result[lang] = Carousel(lang, title, description, tuple(slides))
    return result


def _turbulent_spans(rows: Sequence[dict[str, object]]) -> list[tuple[date, date]]:
    spans: list[tuple[date, date]] = []
    start = last = None
    for row in rows:
        if row["state"] == 1:
            start = start or row["date"]
            last = row["date"]
        elif start is not None:
            spans.append((start, last))  # type: ignore[arg-type]
            start = None
    if start is not None:
        spans.append((start, last))  # type: ignore[arg-type]
    return spans
