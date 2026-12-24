"""Threads, article and chart takeaways of the daily market report, all from the fact sheet."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace

from vietquant.studio.facts import FactSheet
from vietquant.studio.market.compute import (
    CHART_NAMES,
    RANK_MIN,
    _any,
    _known,
    chart_name,
)
from vietquant.studio.textcheck import SYNTHETIC_PREFIX, image_marker
from vietquant.studio.writer import article_markdown, render


def _marker(name: str, lang: str, images: Collection[str]) -> str:
    if name not in images:
        return ""
    return " " + image_marker(name, lang)


def _top_list(tag: str, sheet: FactSheet, limit: int) -> str:
    return ", ".join(
        f"{{{tag}{r}_symbol}} ({{{tag}{r}_value}})"
        for r in range(1, limit + 1)
        if sheet.value(f"{tag}{r}_symbol") is not None
    )


def _contrib_list(side: str, sheet: FactSheet, limit: int) -> str:
    return ", ".join(
        f"{{contrib_{side}{r}_symbol}} ({{contrib_{side}{r}_points:+}})"
        for r in range(1, limit + 1)
        if sheet.value(f"contrib_{side}{r}_symbol") is not None
    )


def _sector_list(side: str, sheet: FactSheet, limit: int, lang: str) -> str:
    suffix = "vi" if lang == "vi" else "name"
    return ", ".join(
        f"{{sector_{side}{r}_{suffix}}} ({{sector_{side}{r}_ret:+}})"
        for r in range(1, limit + 1)
        if sheet.value(f"sector_{side}{r}_name") is not None
    )


def market_posts(
    sheet: FactSheet, lang: str, *, images: Collection[str] | None = None
) -> list[str]:
    """Unfinalized template posts (4-8 for a complete dataset); numbers come from ``sheet``.

    ``images`` lists the chart names that exist (default: all of :data:`CHART_NAMES`); only
    those get an ``[ảnh: name]`` marker.  Groups whose inputs are missing (no foreign data,
    short history) are skipped rather than printed as dashes.
    """
    images = CHART_NAMES if images is None else images
    if lang not in ("vi", "en"):
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    vi = lang == "vi"
    posts: list[str] = []

    def mark(name: str) -> str:
        return _marker(name, lang, images)

    synthetic = sheet.provenance.get("source") == "synthetic"
    if vi:
        head = (
            SYNTHETIC_PREFIX["vi"] + "Thị trường kiểu Việt Nam"
            if synthetic
            else "Thống kê thị trường chứng khoán Việt Nam"
        )
        posts.append(
            head + ", phiên {as_of}: {index_name} đóng cửa "
            "{index_close} điểm ({index_ret_1d:+} trong ngày, {index_ret_5d:+} sau {win_5} phiên, "
            "{index_ret_20d:+} sau {win_20} phiên). Số liệu chi tiết bên dưới." + mark("summary")
        )
        posts.append(
            "Độ rộng: {advances} mã tăng, {declines} mã giảm, {unchanged} mã đứng giá "
            "({advance_share} số mã tăng). Đóng cửa ở giá trần: HOSE {ceiling_hose}, HNX "
            "{ceiling_hnx}, UPCOM {ceiling_upcom}. Giá sàn: HOSE {floor_hose}, HNX {floor_hnx}, "
            "UPCOM {floor_upcom}." + mark("breadth") + mark("market_map")
        )
    else:
        head = (
            SYNTHETIC_PREFIX["en"] + "Vietnam-style market"
            if synthetic
            else "Vietnam equity market statistics"
        )
        posts.append(
            head + ", session {as_of}: {index_name} closed at "
            "{index_close} ({index_ret_1d:+} on the day, {index_ret_5d:+} over {win_5} sessions, "
            "{index_ret_20d:+} over {win_20}). Details below." + mark("summary")
        )
        posts.append(
            "Breadth: {advances} advancers, {declines} decliners, {unchanged} unchanged "
            "({advance_share} of stocks up). Closed at ceiling: HOSE {ceiling_hose}, HNX "
            "{ceiling_hnx}, UPCOM {ceiling_upcom}. At floor: HOSE {floor_hose}, HNX {floor_hnx}, "
            "UPCOM {floor_upcom}." + mark("breadth") + mark("market_map")
        )
    if _known(sheet, "contrib_up1_symbol", "index_points_1d"):
        if vi:
            text = (
                "Điểm đóng góp (ước tính) vào {index_name} {index_points_1d:+} điểm: kéo lên "
                + _contrib_list("up", sheet, 3)
            )
            if _known(sheet, "contrib_down1_symbol"):
                text += "; kéo xuống " + _contrib_list("down", sheet, 3)
            text += "."
        else:
            text = (
                "Estimated index points: {index_name} {index_points_1d:+} points; lifted by "
                + _contrib_list("up", sheet, 3)
            )
            if _known(sheet, "contrib_down1_symbol"):
                text += "; pulled down by " + _contrib_list("down", sheet, 3)
            text += "."
        posts.append(text + mark("contributions"))
    if _any(sheet, "pct_above_ma20", "pct_above_ma50", "pct_above_ma200"):
        if vi:
            text = (
                "Xu hướng nội tại: {pct_above_ma20} số mã đóng cửa trên MA20, "
                "{pct_above_ma50} trên MA50, {pct_above_ma200} trên MA200."
            )
            if _known(sheet, "new_highs_52w", "new_lows_52w"):
                text += " Số mã chạm đỉnh một năm: {new_highs_52w}; đáy một năm: {new_lows_52w}."
        else:
            text = (
                "Internal trend: {pct_above_ma20} of stocks closed above MA20, "
                "{pct_above_ma50} above MA50, {pct_above_ma200} above MA200."
            )
            if _known(sheet, "new_highs_52w", "new_lows_52w"):
                text += " One-year highs: {new_highs_52w}; one-year lows: {new_lows_52w}."
        posts.append(text + mark("above_ma"))
    liquidity = []
    if _known(sheet, "value_total"):
        if vi:
            liquidity.append("Giá trị khớp lệnh {value_total}")
            if _known(sheet, "value_ratio_20d"):
                liquidity[-1] += ", bằng {value_ratio_20d} lần trung bình {win_20} phiên trước"
            liquidity[-1] += "."
        else:
            liquidity.append("Matched value {value_total}")
            if _known(sheet, "value_ratio_20d"):
                liquidity[-1] += ", {value_ratio_20d}x the average of the prior {win_20} sessions"
            liquidity[-1] += "."
    if _known(sheet, "foreign_net_today"):
        if vi:
            text = "Khối ngoại ròng: {foreign_net_today:+} hôm nay"
            if _known(sheet, "foreign_net_5d"):
                text += ", {foreign_net_5d:+} sau {win_5} phiên"
            liquidity.append(text + " (dương là mua ròng).")
        else:
            text = "Foreign net flow: {foreign_net_today:+} today"
            if _known(sheet, "foreign_net_5d"):
                text += ", {foreign_net_5d:+} over {win_5} sessions"
            liquidity.append(text + " (positive = net buying).")
    if liquidity:
        posts.append(" ".join(liquidity) + mark("foreign_flow"))
    if _known(sheet, "fbuy1_symbol") and _known(sheet, "fsell1_symbol"):
        buyers, sellers = _top_list("fbuy", sheet, 3), _top_list("fsell", sheet, 3)
        posts.append(
            ("Khối ngoại mua ròng nhiều nhất: " if vi else "Largest foreign net buying: ")
            + buyers
            + (". Bán ròng nhiều nhất: " if vi else ". Largest net selling: ")
            + sellers
            + (
                ". Đây là số liệu giao dịch, không phải khuyến nghị."
                if vi
                else ". Trading data, not advice."
            )
        )
    if _known(sheet, "sector_best1_name", "sector_worst1_name"):
        best, worst = _sector_list("best", sheet, 2, lang), _sector_list("worst", sheet, 2, lang)
        if vi:
            text = (
                "Ngành (trung vị lợi suất một phiên): cao nhất "
                + best
                + "; thấp nhất "
                + worst
                + "."
            )
        else:
            text = "Sectors (median one-day return): highest " + best + "; lowest " + worst + "."
        posts.append(text + mark("sectors"))
    risk = []
    if _known(sheet, "vol_20d"):
        if vi:
            text = "Biến động thực hiện {win_20} phiên của {index_name} (quy năm): {vol_20d}"
            if _known(sheet, "vol_percentile"):
                text += ", ở phân vị {vol_percentile} so với một năm qua"
            risk.append(text + ".")
        else:
            text = "{index_name} {win_20}-session realised volatility (annualised): {vol_20d}"
            if _known(sheet, "vol_percentile"):
                text += ", one-year percentile rank {vol_percentile}"
            risk.append(text + ".")
    if _known(sheet, "regime_spell"):
        if vi:
            risk.append(
                "Mô hình jump (chỉ huấn luyện trên dữ liệu đến hôm nay) xếp chỉ số vào trạng thái "
                "{regime_vi}, {regime_spell} phiên liên tiếp."
            )
        else:
            risk.append(
                "Jump model (fitted on data up to today only): index regime {regime_en}, "
                "{regime_spell} sessions in a row."
            )
    if risk:
        posts.append(" ".join(risk) + mark("index_regime"))
    return [render(post, sheet, lang) for post in posts]


def market_article(sheet: FactSheet, lang: str, *, charts: Collection[str] | None = None) -> str:
    """Markdown article (every number a sheet fact).

    ``charts`` lists the chart names that exist (default: all of :data:`CHART_NAMES`); only
    those are linked.
    """
    if lang not in ("vi", "en"):
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    vi = lang == "vi"
    sections: list[tuple[str, str]] = []
    synthetic = sheet.provenance.get("source") == "synthetic"

    def add(heading_vi: str, heading_en: str, vi_text: str, en_text: str) -> None:
        sections.append(
            (heading_vi if vi else heading_en, render(vi_text if vi else en_text, sheet, lang))
        )

    add(
        "Tổng quan",
        "Overview",
        ("Đây là dữ liệu mô phỏng, không phải dữ liệu thị trường thật. " if synthetic else "")
        + "Phiên {as_of}, {index_name} đóng cửa tại {index_close} điểm: {index_ret_1d:+} so với "
        "phiên "
        "trước, {index_ret_5d:+} so với {win_5} phiên trước và {index_ret_20d:+} so với {win_20} "
        "phiên trước. Bài viết chỉ tổng hợp thống kê mô tả từ dữ liệu giao dịch đã chốt, không "
        "đưa ra nhận định về từng mã.",
        ("This is synthetic data, not real market data. " if synthetic else "")
        + "In the {as_of} session {index_name} closed at {index_close}: "
        "{index_ret_1d:+} versus the "
        "previous session, {index_ret_5d:+} versus {win_5} sessions ago and {index_ret_20d:+} "
        "versus {win_20} sessions ago. This article only summarises descriptive statistics from "
        "settled trading data and says nothing about individual stocks.",
    )
    add(
        "Độ rộng thị trường",
        "Market breadth",
        "Trong {n_stocks} mã có dữ liệu có {advances} mã tăng, {declines} mã giảm và "
        "{unchanged} mã "
        "đứng giá, tức {advance_share} số mã tăng. Số mã đóng cửa ở giá trần là {ceiling_total} "
        "(HOSE {ceiling_hose}, HNX {ceiling_hnx}, UPCOM {ceiling_upcom}); ở giá sàn là "
        "{floor_total} (HOSE {floor_hose}, HNX {floor_hnx}, UPCOM {floor_upcom}).",
        "Among {n_stocks} stocks with data, {advances} advanced, {declines} declined and "
        "{unchanged} were unchanged, so {advance_share} of stocks rose. Stocks closing at the "
        "ceiling: {ceiling_total} (HOSE {ceiling_hose}, HNX {ceiling_hnx}, UPCOM "
        "{ceiling_upcom}); at the floor: {floor_total} (HOSE {floor_hose}, HNX {floor_hnx}, "
        "UPCOM {floor_upcom}).",
    )
    if _any(sheet, "pct_above_ma20", "pct_above_ma50", "pct_above_ma200"):
        extra_vi = extra_en = ""
        if _known(sheet, "new_highs_52w", "new_lows_52w"):
            extra_vi = (
                " Có {new_highs_52w} mã chạm đỉnh một năm và {new_lows_52w} mã chạm đáy một năm "
                "(trong {n_52w_eligible} mã đủ dữ liệu)."
            )
            extra_en = (
                " {new_highs_52w} stocks set a one-year high and {new_lows_52w} a one-year low "
                "(out of {n_52w_eligible} with enough history)."
            )
        add(
            "Xu hướng nội tại",
            "Internal trend",
            "{pct_above_ma20} số mã đóng cửa trên đường trung bình động MA20, "
            "{pct_above_ma50} trên "
            "MA50 và {pct_above_ma200} trên MA200 (giá đóng cửa đã điều chỉnh)." + extra_vi,
            "{pct_above_ma20} of stocks closed above their MA20 moving average, {pct_above_ma50} "
            "above MA50 and {pct_above_ma200} above MA200 (adjusted closes)." + extra_en,
        )
    if _any(sheet, "value_total", "foreign_net_today"):
        parts_vi, parts_en = [], []
        if _known(sheet, "value_total"):
            parts_vi.append("Giá trị khớp lệnh đạt {value_total}")
            parts_en.append("Matched value was {value_total}")
            if _known(sheet, "value_ratio_20d"):
                parts_vi[-1] += ", bằng {value_ratio_20d} lần trung bình {win_20} phiên trước"
                parts_en[-1] += ", {value_ratio_20d}x the average of the prior {win_20} sessions"
            parts_vi[-1] += "."
            parts_en[-1] += "."
        if _known(sheet, "foreign_net_today"):
            parts_vi.append(
                "Giá trị ròng của khối ngoại là {foreign_net_today:+} trong phiên"
                + (
                    ", {foreign_net_5d:+} sau {win_5} phiên"
                    if _known(sheet, "foreign_net_5d")
                    else ""
                )
                + " (dương là mua ròng)."
            )
            parts_en.append(
                "Foreign net value was {foreign_net_today:+} on the day"
                + (
                    ", {foreign_net_5d:+} over {win_5} sessions"
                    if _known(sheet, "foreign_net_5d")
                    else ""
                )
                + " (positive = net buying)."
            )
        if _known(sheet, "fbuy1_symbol") and _known(sheet, "fsell1_symbol"):
            parts_vi.append(
                "Các mã khối ngoại mua ròng nhiều nhất: "
                + _top_list("fbuy", sheet, 3)
                + ". Các mã bị bán ròng nhiều nhất: "
                + _top_list("fsell", sheet, 3)
                + ". Đây là số liệu giao dịch, không phải khuyến nghị."
            )
            parts_en.append(
                "Largest foreign net buying: "
                + _top_list("fbuy", sheet, 3)
                + ". Largest net selling: "
                + _top_list("fsell", sheet, 3)
                + ". These are trading data, not advice."
            )
        add(
            "Thanh khoản và khối ngoại",
            "Liquidity and foreign flow",
            " ".join(parts_vi),
            " ".join(parts_en),
        )
    if _known(sheet, "sector_best1_name", "sector_worst1_name"):
        add(
            "Ngành",
            "Sectors",
            "Theo trung vị lợi suất một phiên của các mã trong ngành, nhóm cao nhất gồm "
            + _sector_list("best", sheet, 3, "vi")
            + "; nhóm thấp nhất gồm "
            + _sector_list("worst", sheet, 3, "vi")
            + ". Chỉ tính ngành có ít nhất ba mã.",
            "By the median one-day return of member stocks, the highest sectors were "
            + _sector_list("best", sheet, 3, "en")
            + "; the lowest were "
            + _sector_list("worst", sheet, 3, "en")
            + ". Only sectors with at least three stocks are ranked.",
        )
    if _known(sheet, "vol_20d") or _known(sheet, "dispersion"):
        parts_vi, parts_en = [], []
        if _known(sheet, "vol_20d"):
            parts_vi.append(
                "Biến động thực hiện {win_20} phiên của {index_name} (quy năm) là {vol_20d}"
                + (
                    ", ở phân vị {vol_percentile} so với một năm qua"
                    if _known(sheet, "vol_percentile")
                    else ""
                )
                + "."
            )
            parts_en.append(
                "The {win_20}-session realised volatility of {index_name} (annualised) is {vol_20d}"
                + (
                    ", with a one-year percentile rank of {vol_percentile}"
                    if _known(sheet, "vol_percentile")
                    else ""
                )
                + "."
            )
        if _known(sheet, "dispersion"):
            parts_vi.append(
                "Độ phân tán lợi suất giữa các mã trong phiên là {dispersion}, lợi suất trung vị "
                "của mã là {stock_median_ret}."
            )
            parts_en.append(
                "Cross-sectional dispersion of stock returns was {dispersion}, with a median stock "
                "return of {stock_median_ret}."
            )
        if _known(sheet, "regime_spell"):
            parts_vi.append(
                "Mô hình chuyển trạng thái thống kê (jump model hai trạng thái, chỉ huấn "
                "luyện trên "
                "dữ liệu đến hết ngày {as_of}) xếp chỉ số vào trạng thái {regime_vi}, kéo dài "
                "{regime_spell} phiên liên tiếp; trong {win_60} phiên gần nhất có "
                "{regime_turb_share_60} "
                "số phiên ở trạng thái biến động cao."
            )
            parts_en.append(
                "The two-state statistical jump model (fitted only on data up to {as_of}) "
                "places the "
                "index in the {regime_en} regime for {regime_spell} sessions in a row; "
                "{regime_turb_share_60} of the last {win_60} sessions were in the turbulent state."
            )
        add(
            "Biến động và chế độ thị trường",
            "Volatility and regime",
            " ".join(parts_vi),
            " ".join(parts_en),
        )
    if _known(sheet, "contrib_up1_symbol", "index_points_1d"):
        down_vi = (
            "; các mã kéo xuống nhiều nhất: " + _contrib_list("down", sheet, 5)
            if _known(sheet, "contrib_down1_symbol")
            else ""
        )
        down_en = (
            "; the largest negative contributors: " + _contrib_list("down", sheet, 5)
            if _known(sheet, "contrib_down1_symbol")
            else ""
        )
        add(
            "Điểm đóng góp (ước tính)",
            "Index points contributed (estimated)",
            "{index_name} thay đổi {index_points_1d:+} điểm. Ước tính điểm đóng góp của "
            "{contrib_n} mã cùng sàn dùng quyền số là giá trị vốn hóa của phiên trước (giá "
            "tham chiếu nhân số cổ phiếu niêm yết), nhân lợi suất một phiên, rồi quy về đúng số "
            "điểm chỉ số thay đổi. Các mã kéo lên nhiều nhất: "
            + _contrib_list("up", sheet, 5)
            + down_vi
            + ". Đây là ước tính, chỉ số thực dùng tỷ lệ cổ phiếu tự do chuyển nhượng.",
            "{index_name} changed by {index_points_1d:+} points. The estimate covers "
            "{contrib_n} stocks of the same venue, weighted by the previous session's market "
            "capitalisation (reference price times listed shares), multiplied by the one-day "
            "return and rescaled to the actual index change in points. Largest positive "
            "contributors: "
            + _contrib_list("up", sheet, 5)
            + down_en
            + ". This is an estimate; the real index weights by free float.",
        )
    available = CHART_NAMES if charts is None else charts
    names = [chart_name(n, lang) for n in CHART_NAMES if n in available]
    shown = replace(sheet, notes=_article_notes(sheet, lang))
    return article_markdown(shown, lang, sections, charts=names)


def _article_notes(sheet: FactSheet, lang: str) -> list[str]:
    """The method notes of the article in ``lang``: the ``lang: …`` entries of the sheet.

    Other notes (images skipped, LLM rewrites) are for the publisher and stay in ``facts.json``.
    """
    prefix = f"{lang}: "
    return [note.removeprefix(prefix) for note in sheet.notes if note.startswith(prefix)]


def market_titles(sheet: FactSheet, lang: str) -> dict[str, str]:
    """Takeaway sentence per chart (``cover`` and chart names); numbers come from ``sheet``.

    Entries are omitted when their inputs are unknown.  A rank clause ("best breadth in N
    sessions") is added only when at least :data:`RANK_MIN` prior sessions back it.
    """
    if lang not in ("vi", "en"):
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")
    vi = lang == "vi"
    out: dict[str, str] = {}

    def put(name: str, vi_text: str, en_text: str, *keys: str) -> None:
        if _known(sheet, *keys):
            out[name] = render(vi_text if vi else en_text, sheet, lang)

    def at_least(key: str, n: int) -> bool:
        value = sheet.value(key)
        return value is not None and value >= n

    vi_text = "{advances} mã tăng, {declines} mã giảm"
    en_text = "{advances} stocks up, {declines} down"
    if at_least("breadth_best_sessions", RANK_MIN):
        vi_text += ": độ rộng tốt nhất trong {breadth_best_sessions} phiên"
        en_text += ": best breadth in {breadth_best_sessions} sessions"
    elif at_least("breadth_worst_sessions", RANK_MIN):
        vi_text += ": độ rộng yếu nhất trong {breadth_worst_sessions} phiên"
        en_text += ": weakest breadth in {breadth_worst_sessions} sessions"
    put("cover", vi_text, en_text, "advances", "declines")
    put(
        "market_map",
        "{index_name} {index_ret_1d:+}: {advances} mã tăng, {declines} mã giảm, "
        "{unchanged} mã đứng giá",
        "{index_name} {index_ret_1d:+}: {advances} stocks up, {declines} down, "
        "{unchanged} unchanged",
        "index_ret_1d",
        "advances",
        "declines",
        "unchanged",
    )
    down_vi = down_en = ""
    if _known(sheet, "contrib_down1_symbol"):
        down_vi = ", {contrib_down1_symbol} ({contrib_down1_points:+} điểm) kéo xuống"
        down_en = ", {contrib_down1_symbol} ({contrib_down1_points:+} points) pulls down"
    put(
        "contributions",
        "{contrib_up1_symbol} ({contrib_up1_points:+} điểm) kéo {index_name} lên" + down_vi,
        "{contrib_up1_symbol} ({contrib_up1_points:+} points) lifts {index_name}" + down_en,
        "contrib_up1_symbol",
    )
    put(
        "breadth",
        "{advance_share} số mã tăng; {ceiling_total} mã đóng cửa giá trần, "
        "{floor_total} mã giá sàn",
        "{advance_share} of stocks rose; {ceiling_total} closed at ceiling, {floor_total} at floor",
        "advance_share",
        "ceiling_total",
        "floor_total",
    )
    five = " ({foreign_net_5d:+} sau {win_5} phiên)" if _known(sheet, "foreign_net_5d") else ""
    five_en = " ({foreign_net_5d:+} over {win_5} sessions)" if five else ""
    if at_least("foreign_sell_streak", 3):
        put(
            "foreign_flow",
            "Khối ngoại bán ròng {foreign_sell_streak} phiên liên tiếp, hôm nay "
            "{foreign_net_today:+}",
            "Foreign net selling for {foreign_sell_streak} sessions in a row, "
            "{foreign_net_today:+} today",
            "foreign_net_today",
        )
    elif at_least("foreign_buy_streak", 3):
        put(
            "foreign_flow",
            "Khối ngoại mua ròng {foreign_buy_streak} phiên liên tiếp, hôm nay "
            "{foreign_net_today:+}",
            "Foreign net buying for {foreign_buy_streak} sessions in a row, "
            "{foreign_net_today:+} today",
            "foreign_net_today",
        )
    else:
        put(
            "foreign_flow",
            "Khối ngoại ròng {foreign_net_today:+} trong phiên" + five,
            "Foreign net {foreign_net_today:+} on the day" + five_en,
            "foreign_net_today",
        )
    put(
        "sectors",
        "{sector_best1_vi} dẫn đầu ({sector_best1_ret:+}), {sector_worst1_vi} thấp nhất "
        "({sector_worst1_ret:+})",
        "{sector_best1_name} leads ({sector_best1_ret:+}), {sector_worst1_name} lags "
        "({sector_worst1_ret:+})",
        "sector_best1_name",
        "sector_worst1_name",
    )
    put(
        "above_ma",
        "{pct_above_ma50} số mã trên MA50, {pct_above_ma200} trên MA200",
        "{pct_above_ma50} of stocks above MA50, {pct_above_ma200} above MA200",
        "pct_above_ma50",
        "pct_above_ma200",
    )
    regime_vi = ", mô hình xếp trạng thái {regime_vi}" if _known(sheet, "regime_vi") else ""
    regime_en = ", jump model regime: {regime_en}" if regime_vi else ""
    if _known(sheet, "index_dd_252"):
        if sheet.value("index_dd_252") == 0:
            put(
                "index_regime",
                "{index_name} đóng cửa ở mức cao nhất {win_252} phiên" + regime_vi,
                "{index_name} closed at its {win_252}-session high" + regime_en,
                "index_name",
            )
        else:
            put(
                "index_regime",
                "{index_name} ở mức {index_dd_252} so với đỉnh {win_252} phiên" + regime_vi,
                "{index_name} at {index_dd_252} versus its {win_252}-session high" + regime_en,
                "index_name",
            )
    return out
