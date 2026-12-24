"""Fact sheet of the daily market report: constants, index and breadth statistics, market_facts."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, date, datetime

from vietquant.analytics import annualized_volatility
from vietquant.studio.facts import FactSheet, format_value
from vietquant.studio.panel import MarketDataset, above, adjusted_closes, daily_returns

VENUES = ("HOSE", "HNX", "UPCOM")
MA_WINDOWS = (20, 50, 200)
WINDOW_52W = 252
BREADTH_DAYS = 60
FOREIGN_DAYS = 20
HISTORY_DAYS = 252
MIN_SECTOR_STOCKS = 3
CHART_NAMES = (
    "summary",
    "market_map",
    "contributions",
    "breadth",
    "above_ma",
    "foreign_flow",
    "sectors",
    "index_regime",
)
INDEX_VENUE = {"VNINDEX": "HOSE", "HNXINDEX": "HNX", "UPCOMINDEX": "UPCOM"}
CONTRIB_TOP = 5
CONTRIB_RATIO = (0.2, 5.0)  # accepted scale between the estimate and the real index move
RANK_MIN = 10  # a "best in N sessions" claim needs at least this many sessions
MAP_MAX_TILES = 250
_UNCHANGED_EPS = 1e-12
_SECTOR_VI = {
    "Banks": "Ngân hàng",
    "Real Estate": "Bất động sản",
    "Financial Services": "Dịch vụ tài chính",
    "Basic Resources": "Tài nguyên cơ bản",
    "Food & Beverage": "Thực phẩm và đồ uống",
    "Technology": "Công nghệ thông tin",
    "Retail": "Bán lẻ",
    "Oil & Gas": "Dầu khí",
    "Utilities": "Tiện ích",
    "Construction & Materials": "Xây dựng và vật liệu",
    "Chemicals": "Hóa chất",
    "Insurance": "Bảo hiểm",
    "Personal & Household Goods": "Hàng cá nhân và gia dụng",
    "Health Care": "Y tế",
    "Travel & Leisure": "Du lịch và giải trí",
    "Industrial Goods & Services": "Hàng và dịch vụ công nghiệp",
    "Telecommunications": "Viễn thông",
    "Media": "Truyền thông",
    "Automobiles & Parts": "Ô tô và phụ tùng",
}


def chart_name(name: str, lang: str) -> str:
    """Bundle chart name for ``name`` in ``lang``: ``<name>.<lang>`` for every language."""
    return f"{name}.{lang}"


def _resolve_as_of(dataset: MarketDataset, as_of: date | None) -> date:
    days = dataset.dates()
    if not days:
        raise ValueError("dataset has no panel rows")
    if as_of is None:
        return days[-1]
    eligible = [d for d in days if d <= as_of]
    if not eligible:
        raise ValueError(f"dataset has no session on or before {as_of.isoformat()}")
    return eligible[-1]


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6)


def _pct_change(closes: Sequence[float], n: int) -> float | None:
    if len(closes) <= n:
        return None
    return closes[-1] / closes[-1 - n] - 1.0


def _day_stats(panel, rets: dict[str, list[tuple[date, float]]]):
    """Per-date breadth, limit-hit, value and foreign aggregates."""
    breadth: dict[date, list[int]] = defaultdict(lambda: [0, 0, 0])
    for series in rets.values():
        for day, ret in series:
            slot = breadth[day]
            if ret > _UNCHANGED_EPS:
                slot[0] += 1
            elif ret < -_UNCHANGED_EPS:
                slot[1] += 1
            else:
                slot[2] += 1
    limits: dict[date, dict[str, dict[str, int]]] = {}
    has_limits: dict[date, bool] = defaultdict(bool)
    value: dict[date, float] = {}
    foreign: dict[date, float] = {}
    cols = [
        panel[c]
        for c in (
            "date",
            "symbol",
            "venue",
            "close",
            "ceiling",
            "floor",
            "value",
            "foreign_buy_value",
            "foreign_sell_value",
        )
    ]
    for day, _sym, venue, close, ceiling, floor, val, buy, sell in zip(*cols, strict=True):
        slot = limits.setdefault(day, {"ceiling": defaultdict(int), "floor": defaultdict(int)})
        if ceiling is not None:
            has_limits[day] = True
            if _close(close, ceiling):
                slot["ceiling"][venue] += 1
        if floor is not None:
            has_limits[day] = True
            if _close(close, floor):
                slot["floor"][venue] += 1
        if val is not None:
            value[day] = value.get(day, 0.0) + val
        if buy is not None and sell is not None:
            foreign[day] = foreign.get(day, 0.0) + (buy - sell)
    return breadth, limits, has_limits, value, foreign


def _ma_above(
    series_map: dict[str, list[tuple[date, float]]], targets: set[date], first_target: date
) -> dict[int, dict[date, list[int]]]:
    """``{window: {date: [above, eligible]}}`` using prefix sums per symbol."""
    out: dict[int, dict[date, list[int]]] = {w: defaultdict(lambda: [0, 0]) for w in MA_WINDOWS}
    for series in series_map.values():
        n = len(series)
        prefix = [0.0]
        for _, level in series:
            prefix.append(prefix[-1] + level)
        for i in range(n - 1, -1, -1):
            day, level = series[i]
            if day < first_target:
                break
            if day not in targets:
                continue
            for w in MA_WINDOWS:
                if i + 1 < w:
                    continue
                mean = (prefix[i + 1] - prefix[i + 1 - w]) / w
                slot = out[w][day]
                slot[1] += 1
                if above(level, mean):
                    slot[0] += 1
    return out


def _vol_percentile(returns: Sequence[float]) -> tuple[float | None, float | None]:
    """Latest 20-session annualised vol and its percentile among the last 252 windows."""
    if len(returns) < 20:
        return None, None
    vols = []
    for end in range(max(20, len(returns) - HISTORY_DAYS + 1), len(returns) + 1):
        vol = annualized_volatility(returns[end - 20 : end])
        if vol is not None:
            vols.append(vol)
    if not vols:
        return None, None
    current = vols[-1]
    if len(vols) < 60:
        return current, None
    return current, sum(1 for v in vols if v <= current + 1e-15) / len(vols)


def _regime(index_rows: list[tuple[date, float]], as_of: date) -> tuple[dict[date, int], list[str]]:
    """Online jump-model state per index date (fit on history <= ``as_of``), or skip notes."""
    from vietquant.core.domain import Bar, to_ns
    from vietquant.data.bars import MarketData
    from vietquant.regimes import jump_regimes

    bars = []
    for day, close in index_rows:
        ts = to_ns(datetime(day.year, day.month, day.day, tzinfo=UTC))
        price = _decimal(close)
        bars.append(Bar("IDX", ts, price, price, price, price))
    train_end = datetime(as_of.year, as_of.month, as_of.day, tzinfo=UTC)
    try:
        result = jump_regimes(MarketData.from_bars(bars), "IDX", train_end=train_end, online=True)
    except ValueError as exc:
        return {}, _note(
            f"Index regime skipped: {exc}",
            "Bỏ qua chế độ của chỉ số: không ước lượng được mô hình trên dữ liệu này.",
        )
    states = {
        ts.date(): int(s) for ts, s in zip(result.table["ts"], result.table["state"], strict=True)
    }
    return states, []


def _decimal(value: float):
    from decimal import Decimal

    return Decimal(repr(float(value)))


def market_facts(
    dataset: MarketDataset, as_of: date | None = None, *, index: str = "VNINDEX"
) -> FactSheet:
    """Fact sheet of the session ``as_of`` (default: last session), causal in the data used."""
    day = _resolve_as_of(dataset, as_of)
    view = dataset.until(day)
    panel, indices = view.panel, view.indices
    sessions = view.dates()
    notes: list[str] = []

    index_rows = sorted(
        (d, c)
        for d, i, c in zip(indices["date"], indices["index"], indices["close"], strict=True)
        if i == index
    )
    if not index_rows or index_rows[-1][0] != day:
        raise ValueError(f"index {index!r} has no row on {day.isoformat()}")
    closes = [c for _, c in index_rows]

    rets = daily_returns(panel)
    breadth, limits, has_limits, value, foreign = _day_stats(panel, rets)
    today_adv, today_dec, today_unch = breadth.get(day, [0, 0, 0])
    n_stocks = today_adv + today_dec + today_unch

    synthetic = view.meta.get("source") == "synthetic"
    sheet = FactSheet(
        "market",
        day,
        (
            "Dữ liệu mô phỏng kiểu thị trường Việt Nam"
            if synthetic
            else "Thống kê thị trường chứng khoán Việt Nam"
        )
        + f", phiên {format_value(day, 'date', 'vi')}",
        ("Synthetic Vietnam-style market data" if synthetic else "Vietnam equity market statistics")
        + f", session {format_value(day, 'date', 'en')}",
    )

    def add(key, value_, kind, vi, en, decimals=2):
        sheet.add(key, value_, kind, label_vi=vi, label_en=en, decimals=decimals)

    add("as_of", day, "date", "Phiên", "Session")
    add("index_name", index, "text", "Chỉ số", "Index")
    add("n_stocks", n_stocks, "int", "Số mã có dữ liệu", "Stocks with data")
    add("n_sessions", len(sessions), "int", "Số phiên dữ liệu", "Sessions of data")
    for n in (5, 20, 60):
        add(f"win_{n}", n, "int", f"Cửa sổ {n} phiên", f"{n}-session window")
    add("win_252", HISTORY_DAYS, "int", "Cửa sổ 252 phiên", "252-session window")
    add("index_close", closes[-1], "number", f"{index} đóng cửa", f"{index} close")
    for n in (1, 5, 20):
        add(
            f"index_ret_{n}d",
            _pct_change(closes, n),
            "pct",
            f"{index} {n} phiên",
            f"{index} {n}-session change",
        )

    add("advances", today_adv, "int", "Mã tăng", "Advancers")
    add("declines", today_dec, "int", "Mã giảm", "Decliners")
    add("unchanged", today_unch, "int", "Mã đứng giá", "Unchanged")
    add(
        "advance_share",
        today_adv / n_stocks if n_stocks else None,
        "pct",
        "Tỷ lệ mã tăng",
        "Advancer share",
        1,
    )

    day_limits = limits.get(day)
    for side, vi, en in (("ceiling", "trần", "ceiling"), ("floor", "sàn", "floor")):
        counts = day_limits[side] if day_limits and has_limits[day] else None
        total = sum(counts.values()) if counts is not None else None
        add(f"{side}_total", total, "int", f"Mã {vi}", f"At {en}")
        for venue in VENUES:
            add(
                f"{side}_{venue.lower()}",
                counts.get(venue, 0) if counts is not None else None,
                "int",
                f"Mã {vi} {venue}",
                f"{venue} at {en}",
            )

    # Trend: % above moving averages, 52-week extremes.
    adjusted = adjusted_closes(panel)
    history_days = sessions[-HISTORY_DAYS:]
    ma = _ma_above(adjusted, set(history_days), history_days[0])
    for w in MA_WINDOWS:
        n_above, eligible = ma[w].get(day, [0, 0])
        add(
            f"pct_above_ma{w}",
            n_above / eligible if eligible else None,
            "pct",
            f"Mã trên MA{w}",
            f"Above MA{w}",
            1,
        )
    highs = lows = eligible_52 = 0
    for series in adjusted.values():
        if series[-1][0] != day or len(series) < WINDOW_52W:
            continue
        window = [level for _, level in series[-WINDOW_52W:]]
        eligible_52 += 1
        top, bottom = max(window), min(window)
        if above(top, bottom):  # a flat year has neither a high nor a low
            highs += not above(top, window[-1])
            lows += not above(window[-1], bottom)
    add("n_52w_eligible", eligible_52, "int", "Mã đủ dữ liệu 52 tuần", "Stocks with 52w history")
    add(
        "new_highs_52w",
        highs if eligible_52 else None,
        "int",
        "Đỉnh một năm",
        "One-year highs",
    )
    add(
        "new_lows_52w",
        lows if eligible_52 else None,
        "int",
        "Đáy một năm",
        "One-year lows",
    )

    # Liquidity and foreign flow.
    value_days = [d for d in sessions if d in value]
    today_value = value.get(day)
    prior = [value[d] for d in value_days if d < day][-20:]
    add("value_total", today_value, "vnd", "Giá trị khớp lệnh", "Matched value", 1)
    add(
        "value_ratio_20d",
        today_value / (sum(prior) / 20) if today_value is not None and len(prior) == 20 else None,
        "ratio",
        "Thanh khoản so với trung bình 20 phiên",
        "Value vs 20-session average",
    )
    foreign_days = [d for d in sessions if d in foreign]
    last5 = [d for d in sessions[-5:] if d in foreign]
    add("foreign_net_today", foreign.get(day), "vnd", "Khối ngoại ròng", "Foreign net", 1)
    add(
        "foreign_net_5d",
        sum(foreign[d] for d in last5) if len(last5) == 5 else None,
        "vnd",
        "Khối ngoại ròng 5 phiên",
        "Foreign net, 5 sessions",
        1,
    )
    flows = _foreign_top(panel, day)
    buyers = [(s, v) for s, v in reversed(flows) if v > 0][:3]
    sellers = [(s, v) for s, v in flows if v < 0][:3]
    for tag, rows, vi, en in (
        ("fbuy", buyers, "mua ròng", "net buyer"),
        ("fsell", sellers, "bán ròng", "net seller"),
    ):
        for rank in range(1, 4):
            symbol, amount = rows[rank - 1] if rank <= len(rows) else (None, None)
            add(
                f"{tag}{rank}_symbol",
                symbol,
                "text",
                f"Khối ngoại {vi} #{rank}",
                f"Foreign {en} #{rank}",
            )
            add(
                f"{tag}{rank}_value",
                amount,
                "vnd",
                f"Giá trị {vi} #{rank}",
                f"{en} value #{rank}",
                1,
            )

    # Sectors.
    sector_rows = _sector_returns(panel, rets, day)
    add("n_sectors", len(sector_rows), "int", "Số ngành", "Sectors")
    best = sector_rows[:3]
    worst = list(reversed(sector_rows[len(best) :]))[:3]
    for tag, rows in (("best", best), ("worst", worst)):
        for rank in range(1, 4):
            name, ret, _n = rows[rank - 1] if rank <= len(rows) else (None, None, None)
            add(
                f"sector_{tag}{rank}_name",
                name,
                "text",
                f"Ngành #{rank} ({tag})",
                f"Sector #{rank} ({tag})",
            )
            add(
                f"sector_{tag}{rank}_ret",
                ret,
                "pct",
                f"Lợi suất ngành #{rank}",
                f"Sector return #{rank}",
            )
            add(
                f"sector_{tag}{rank}_vi",
                None if name is None else _SECTOR_VI.get(name, name),
                "text",
                f"Ngành #{rank} ({tag}), tiếng Việt",
                f"Sector #{rank} ({tag}), Vietnamese",
            )

    # Risk: index volatility, dispersion, regime.
    index_returns = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
    vol, percentile = _vol_percentile(index_returns)
    add(
        "vol_20d",
        vol,
        "pct",
        "Biến động thực hiện 20 phiên (quy năm)",
        "20-session realised vol (ann.)",
        1,
    )
    add(
        "vol_percentile",
        percentile,
        "pct",
        "Phân vị biến động trong một năm",
        "Vol percentile, one year",
        0,
    )
    today_returns = [r for series in rets.values() for d, r in series[-1:] if d == day]
    add(
        "dispersion",
        statistics.stdev(today_returns) if len(today_returns) > 1 else None,
        "pct",
        "Phân tán lợi suất chéo mã",
        "Cross-sectional dispersion",
    )
    add(
        "stock_median_ret",
        statistics.median(today_returns) if today_returns else None,
        "pct",
        "Lợi suất trung vị của mã",
        "Median stock return",
    )

    states, regime_notes = _regime(index_rows, day)
    state = states.get(day)
    spell = None
    if state is not None:
        ordered = [states[d] for d, _ in index_rows if d in states]
        spell = 0
        for s in reversed(ordered):
            if s != state:
                break
            spell += 1
    recent = [states[d] for d, _ in index_rows[-60:] if d in states]
    notes.extend(regime_notes)
    add("regime_state", state, "int", "Trạng thái chế độ", "Regime state")
    add(
        "regime_vi",
        None if state is None else ("biến động cao" if state else "bình ổn"),
        "text",
        "Chế độ",
        "Regime (vi)",
    )
    add(
        "regime_en",
        None if state is None else ("turbulent" if state else "calm"),
        "text",
        "Chế độ (en)",
        "Regime",
    )
    add("regime_spell", spell, "int", "Số phiên liên tiếp trong chế độ", "Sessions in regime")
    add(
        "regime_turb_share_60",
        sum(recent) / len(recent) if recent else None,
        "pct",
        "Tỷ lệ phiên biến động cao (60 phiên)",
        "Turbulent share (60 sessions)",
        0,
    )

    # Rank context for takeaway titles.
    net_days = [breadth[d][0] - breadth[d][1] for d in sessions if d in breadth]
    add(
        "breadth_best_sessions",
        _run(net_days, higher=True),
        "int",
        "Số phiên liền trước có độ rộng không tốt hơn hôm nay",
        "Prior sessions with breadth no better than today",
        0,
    )
    add(
        "breadth_worst_sessions",
        _run(net_days, higher=False),
        "int",
        "Số phiên liền trước có độ rộng không kém hơn hôm nay",
        "Prior sessions with breadth no worse than today",
        0,
    )
    value_series = [value[d] for d in value_days]
    add(
        "value_high_sessions",
        _run(value_series, higher=True),
        "int",
        "Số phiên liền trước có giá trị khớp không cao hơn hôm nay",
        "Prior sessions with matched value no higher than today",
        0,
    )
    add(
        "value_low_sessions",
        _run(value_series, higher=False),
        "int",
        "Số phiên liền trước có giá trị khớp không thấp hơn hôm nay",
        "Prior sessions with matched value no lower than today",
        0,
    )
    flow_series = [foreign[d] for d in foreign_days]
    flow_today = bool(foreign_days) and foreign_days[-1] == day
    for key, positive, vi, en in (
        ("foreign_buy_streak", True, "mua ròng", "net buying"),
        ("foreign_sell_streak", False, "bán ròng", "net selling"),
    ):
        streak = _streak(flow_series, positive) if flow_today else 0
        add(
            key,
            streak or None,
            "int",
            f"Số phiên liên tiếp khối ngoại {vi}",
            f"Sessions in a row of foreign {en}",
            0,
        )
    window = closes[-HISTORY_DAYS:]
    add(
        "index_dd_252",
        closes[-1] / max(window) - 1.0,
        "pct",
        f"{index} so với đỉnh 252 phiên",
        f"{index} versus its 252-session high",
    )

    # Estimated index points contributed per member stock.
    contrib, contrib_notes = _contributions(panel, index, day, index_rows)
    points_1d = closes[-1] - closes[-2] if len(closes) >= 2 else None
    add(
        "index_points_1d",
        points_1d,
        "number",
        f"{index} thay đổi (điểm)",
        f"{index} change (points)",
    )
    gainers = [r for r in (contrib or ()) if r[1] > 0][:CONTRIB_TOP]
    losers = [r for r in reversed(contrib or ()) if r[1] < 0][:CONTRIB_TOP]
    for tag, rows, vi, en in (
        ("up", gainers, "kéo chỉ số lên", "lifting the index"),
        ("down", losers, "kéo chỉ số xuống", "pulling the index down"),
    ):
        for rank in range(1, CONTRIB_TOP + 1):
            symbol, points, _ret = rows[rank - 1] if rank <= len(rows) else (None, None, None)
            add(
                f"contrib_{tag}{rank}_symbol",
                symbol,
                "text",
                f"Mã {vi} #{rank}",
                f"Stock {en} #{rank}",
            )
            add(
                f"contrib_{tag}{rank}_points",
                points,
                "number",
                f"Điểm đóng góp ước tính #{rank} ({tag})",
                f"Estimated points contributed #{rank} ({tag})",
            )
    add(
        "contrib_n",
        len(contrib) if contrib is not None else None,
        "int",
        "Số mã dùng để ước tính điểm đóng góp",
        "Stocks used for the points estimate",
    )
    notes.extend(contrib_notes)

    # Tables.
    breadth_days = sessions[-BREADTH_DAYS:]
    rows = []
    for d in breadth_days:
        adv, dec, unch = breadth.get(d, [0, 0, 0])
        counted = has_limits[d]
        rows.append(
            (
                d,
                adv,
                dec,
                unch,
                adv - dec,
                sum(limits[d]["ceiling"].values()) if counted else None,
                sum(limits[d]["floor"].values()) if counted else None,
            )
        )
    sheet.tables["breadth_history"] = _table(
        rows,
        ("date", "advances", "declines", "unchanged", "net", "ceilings", "floors"),
        "breadth_history",
    )
    sheet.tables["foreign_history"] = _table(
        [(d, foreign[d]) for d in foreign_days[-FOREIGN_DAYS:]],
        ("date", "net_value"),
        "foreign_history",
    )
    sheet.tables["foreign_top"] = _table(
        [("buy", i, s, v) for i, (s, v) in enumerate(buyers, 1)]
        + [("sell", i, s, v) for i, (s, v) in enumerate(sellers, 1)],
        ("side", "rank", "symbol", "net_value"),
        "foreign_top",
    )
    sheet.tables["sector_returns"] = _table(
        [(s, r, n) for s, r, n in sector_rows],
        ("sector", "median_return", "n_stocks"),
        "sector_returns",
    )
    sheet.tables["above_ma_history"] = _table(
        [
            (
                d,
                *[
                    (ma[w][d][0] / ma[w][d][1]) if d in ma[w] and ma[w][d][1] else None
                    for w in MA_WINDOWS
                ],
            )
            for d in history_days
        ],
        ("date", "pct_above_ma20", "pct_above_ma50", "pct_above_ma200"),
        "above_ma_history",
    )
    sheet.tables["index_regime"] = _table(
        [(d, c, states.get(d)) for d, c in index_rows[-HISTORY_DAYS:]],
        ("date", "close", "state"),
        "index_regime",
    )
    sheet.tables["contributions"] = _table(
        list(contrib or ()), ("symbol", "points", "ret"), "contributions"
    )

    notes += _note(
        "Breadth, limit hits and sectors use only symbols in the dataset.",
        "Độ rộng, trần/sàn và ngành chỉ tính trên các mã có trong dữ liệu.",
    )
    notes += _note(
        "Moving averages and 52-week extremes use reference-price-adjusted closes.",
        "MA và đỉnh/đáy 52 tuần dùng giá đóng cửa đã điều chỉnh theo giá tham chiếu.",
    )
    notes += _note(
        "Regime: two-state statistical jump model fitted on index history up to the session only.",
        "Chế độ: mô hình jump hai trạng thái, chỉ huấn luyện trên lịch sử chỉ số đến phiên này.",
    )
    notes += _note(
        "Every fact uses data up to and including the session date.",
        "Mọi số liệu chỉ dùng dữ liệu đến hết ngày của phiên.",
    )
    if view.meta.get("source") == "synthetic":
        notes += _note(
            "SYNTHETIC demo data, not real market data.",
            "Dữ liệu mô phỏng, không phải dữ liệu thị trường thật.",
        )
    sheet.notes = notes
    sheet.provenance = {
        "data_sha256": view.sha256(),
        "source": view.meta.get("source", "unknown"),
        "index": index,
        "symbols": len(view.symbols()),
        "sessions": len(sessions),
    }
    return sheet


def _note(en: str, vi: str) -> list[str]:
    """One method note as two entries, ``en: …`` and ``vi: …``; each article shows the notes
    of its own language."""
    return [f"en: {en}", f"vi: {vi}"]


def _table(rows, columns, name):
    from vietquant.tables import Table

    return Table({c: [r[i] for r in rows] for i, c in enumerate(columns)}, name=name)


def _foreign_top(panel, day: date) -> list[tuple[str, float]]:
    """Today's ``(symbol, net value)`` sorted ascending by value then symbol."""
    out = []
    for d, symbol, buy, sell in zip(
        panel["date"],
        panel["symbol"],
        panel["foreign_buy_value"],
        panel["foreign_sell_value"],
        strict=True,
    ):
        if d == day and buy is not None and sell is not None:
            out.append((symbol, buy - sell))
    out.sort(key=lambda t: (t[1], t[0]))
    return out


def _sector_returns(panel, rets, day: date) -> list[tuple[str, float, int]]:
    """``(sector, median 1-day return, n)`` for sectors with enough stocks, best first."""
    sector_of = {}
    for d, symbol, sector in zip(panel["date"], panel["symbol"], panel["sector"], strict=True):
        if d == day and sector is not None:
            sector_of[symbol] = sector
    groups: dict[str, list[float]] = defaultdict(list)
    for symbol, series in rets.items():
        if symbol in sector_of and series and series[-1][0] == day:
            groups[sector_of[symbol]].append(series[-1][1])
    rows = [
        (name, statistics.median(values), len(values))
        for name, values in groups.items()
        if len(values) >= MIN_SECTOR_STOCKS
    ]
    rows.sort(key=lambda t: (-t[1], t[0]))
    return rows


def _run(values: Sequence[float], *, higher: bool) -> int | None:
    """Prior sessions in a row (looking back) whose value is not better than today's."""
    if len(values) < 2:
        return None
    today = values[-1]
    count = 0
    for v in reversed(values[:-1]):
        if (v > today) if higher else (v < today):
            break
        count += 1
    return count


def _streak(values: Sequence[float], positive: bool) -> int:
    count = 0
    for v in reversed(values):
        if (v > 0) if positive else (v < 0):
            count += 1
        else:
            break
    return count


def _contributions(
    panel, index: str, day: date, index_rows: list[tuple[date, float]]
) -> tuple[list[tuple[str, float, float]] | None, list[str]]:
    """Estimated index points per member: ``([(symbol, points, ret)] best first, notes)``.

    Weights are the previous-day capitalisation (reference price x listed shares) of the
    venue's stocks; ``points = prev_level * weight * ret * k`` with ``k`` chosen so the points
    sum to the actual index change.  Returns ``(None, notes)`` when it cannot be estimated.
    """
    skip = "Index points contributions skipped"
    venue = INDEX_VENUE.get(index)
    if venue is None:
        return None, _note(
            f"{skip}: members of {index} are not defined.",
            f"Bỏ qua điểm đóng góp: chưa xác định mã thành phần của {index}.",
        )
    if len(index_rows) < 2:
        return None, _note(
            f"{skip}: one index row.", "Bỏ qua điểm đóng góp: chỉ có một phiên chỉ số."
        )
    today: dict[str, tuple[float, float | None, float | None]] = {}
    prev: dict[str, float] = {}
    for d, symbol, v, close, ref, shares in zip(
        panel["date"],
        panel["symbol"],
        panel["venue"],
        panel["close"],
        panel["ref"],
        panel["listed_shares"],
        strict=True,
    ):
        if v != venue:
            continue
        if d == day:
            today[symbol] = (close, ref, shares)
        elif d < day:
            prev[symbol] = close
    members: list[tuple[str, float, float]] = []  # symbol, previous capitalisation, return
    missing = 0
    for symbol, (close, ref, shares) in today.items():
        base = ref if ref is not None and ref > 0 else prev.get(symbol)
        if close is None or not base:
            continue
        if shares is None or shares <= 0:
            missing += 1
            continue
        members.append((symbol, base * shares, close / base - 1.0))
    if not members:
        return None, _note(
            f"{skip}: listed_shares missing.", "Bỏ qua điểm đóng góp: thiếu số cổ phiếu niêm yết."
        )
    total = sum(cap for _, cap, _ in members)
    weighted = sum(cap * r for _, cap, r in members) / total
    level = index_rows[-2][1]
    index_ret = index_rows[-1][1] / level - 1.0
    if weighted == 0 or index_ret == 0 or weighted * index_ret < 0:
        return None, _note(
            f"{skip}: cap-weighted move and index move disagree.",
            "Bỏ qua điểm đóng góp: biến động theo vốn hóa và chỉ số không khớp.",
        )
    ratio = index_ret / weighted
    if not CONTRIB_RATIO[0] <= ratio <= CONTRIB_RATIO[1]:
        return None, _note(
            f"{skip}: estimate is {ratio:.2f}x the index move.",
            "Bỏ qua điểm đóng góp: ước tính lệch quá xa biến động chỉ số.",
        )
    rows = [(s, level * cap / total * r * ratio, r) for s, cap, r in members]
    rows.sort(key=lambda t: (-t[1], t[0]))
    if missing:
        return rows, _note(
            f"Points estimate excludes {missing} {venue} stocks without listed_shares.",
            f"Ước tính điểm đóng góp bỏ qua {missing} mã {venue} thiếu số cổ phiếu niêm yết.",
        )
    return rows, []


def _map_rows(panel, day: date) -> list[tuple[str, str, float, float, str]]:
    """Market-map tiles ``(symbol, sector, matched value, 1-day return, state)``, largest first.

    Every stock with a positive matched value and a 1-day return on ``day`` (capped at
    :data:`MAP_MAX_TILES` by value); ``state`` is ``"ceiling"`` / ``"floor"`` or ``""``.
    """
    ret_today = {
        s: series[-1][1] for s, series in daily_returns(panel).items() if series[-1][0] == day
    }
    rows = []
    for d, symbol, close, ceiling, floor, traded, sector in zip(
        panel["date"],
        panel["symbol"],
        panel["close"],
        panel["ceiling"],
        panel["floor"],
        panel["value"],
        panel["sector"],
        strict=True,
    ):
        if d != day or traded is None or traded <= 0 or symbol not in ret_today:
            continue
        ret = ret_today[symbol]
        state = ""
        if ceiling is not None and ret > 0 and _close(close, ceiling):
            state = "ceiling"
        elif floor is not None and ret < 0 and _close(close, floor):
            state = "floor"
        rows.append((symbol, sector or "", float(traded), ret, state))
    rows.sort(key=lambda t: (-t[2], t[0]))
    return rows[:MAP_MAX_TILES]


def _known(sheet: FactSheet, *keys: str) -> bool:
    return all(sheet.value(k) is not None for k in keys)


def _any(sheet: FactSheet, *keys: str) -> bool:
    return any(sheet.value(k) is not None for k in keys)
