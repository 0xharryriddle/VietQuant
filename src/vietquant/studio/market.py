"""Daily post-session market report: facts, X threads (vi/en), article and charts.

Everything is computed from ``dataset.until(as_of)``, so facts at day D never see later rows.
Numbers in the text come only from the :class:`~vietquant.studio.facts.FactSheet` built by
:func:`market_facts`; the content is descriptive statistics, never advice on any symbol.

Fact keys (``kind``).  Optional groups are ``None`` when the dataset lacks the input.

* ``as_of`` (date), ``index_name`` (text), ``n_stocks`` (int, stocks with a 1-day return),
  ``n_sessions`` (int, sessions in the dataset up to ``as_of``).
* Window constants for prose: ``win_5``, ``win_20``, ``win_60`` (int).
* Index: ``index_close`` (number), ``index_ret_1d`` / ``index_ret_5d`` / ``index_ret_20d`` (pct).
* Breadth (from the panel, close vs. reference price): ``advances``, ``declines``,
  ``unchanged`` (int), ``advance_share`` (pct of ``n_stocks``).
* Limit hits (close == ceiling / floor): ``ceiling_total``, ``ceiling_hose``, ``ceiling_hnx``,
  ``ceiling_upcom``, ``floor_total``, ``floor_hose``, ``floor_hnx``, ``floor_upcom`` (int).
* Trend: ``pct_above_ma20`` / ``pct_above_ma50`` / ``pct_above_ma200`` (pct of stocks whose
  adjusted close is above its simple moving average of that many sessions; only stocks with
  enough history count), ``new_highs_52w`` / ``new_lows_52w`` (int; adjusted close equals the
  max / min of the last 252 sessions; only stocks with a full 252-session history count) and
  ``n_52w_eligible`` (int).
* Liquidity: ``value_total`` (vnd, matched value), ``value_ratio_20d`` (ratio to the mean of the
  prior 20 sessions' totals).
* Foreign flow (net = buy - sell value): ``foreign_net_today``, ``foreign_net_5d`` (vnd);
  ``fbuy1..3_symbol`` (text) / ``fbuy1..3_value`` (vnd) for the largest net buyers and
  ``fsell1..3_symbol`` / ``fsell1..3_value`` for the largest net sellers (data, not advice).
* Sectors (median 1-day return of stocks, sectors with at least 3 stocks):
  ``n_sectors`` (int), ``sector_best1..3_name`` (text) / ``sector_best1..3_ret`` (pct) and
  ``sector_worst1..3_name`` / ``sector_worst1..3_ret``.
* Risk: ``vol_20d`` (pct, annualised 20-session realised volatility of the index),
  ``vol_percentile`` (pct, share of the last 252 sessions' 20-day vols at or below today's),
  ``dispersion`` (pct, cross-sectional sample std of 1-day stock returns), ``stock_median_ret``.
* Regime (two-state online statistical jump model from :func:`vietquant.regimes.jump_regimes`,
  centroids fitted on index history up to ``as_of`` only): ``regime_state`` (int, 1 =
  turbulent), ``regime_vi`` / ``regime_en`` (text), ``regime_spell`` (int sessions in the
  current state), ``regime_turb_share_60`` (pct of the last 60 sessions flagged turbulent).
  Skipped with a note when the history is too short.

Tables: ``sector_returns`` (sector, median_return, n_stocks), ``foreign_top`` (side, rank,
symbol, net_value), ``breadth_history`` (last 60 sessions: date, advances, declines, unchanged,
net, ceilings, floors), ``foreign_history`` (last 20 sessions: date, net_value),
``above_ma_history`` (last 252 sessions: date, pct_above_ma20/50/200) and ``index_regime``
(last 252 sessions: date, close, state).

Images are referenced in threads as ``[ảnh: breadth.vi]`` / ``[image: breadth.en]``; every
language gets its own chart set, ``charts/<name>.<lang>.png`` (:func:`chart_name`).
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Collection, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from vietquant.analytics import annualized_volatility
from vietquant.studio.bundle import write_bundle
from vietquant.studio.facts import FactSheet, format_value
from vietquant.studio.panel import MarketDataset, adjusted_closes, daily_returns
from vietquant.studio.textcheck import finalize_thread
from vietquant.studio.writer import Draft, article_markdown, render

if TYPE_CHECKING:
    from vietquant.studio.llm import LLMConfig

VENUES = ("HOSE", "HNX", "UPCOM")
MA_WINDOWS = (20, 50, 200)
WINDOW_52W = 252
BREADTH_DAYS = 60
FOREIGN_DAYS = 20
HISTORY_DAYS = 252
MIN_SECTOR_STOCKS = 3
CHART_NAMES = ("summary", "breadth", "above_ma", "foreign_flow", "sectors", "index_regime")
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


# --------------------------------------------------------------------------- facts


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
                if level > mean:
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


def _regime(
    index_rows: list[tuple[date, float]], as_of: date
) -> tuple[dict[date, int], str | None]:
    """Online jump-model state per index date (fit on history <= ``as_of``) or a skip note."""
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
        return {}, f"index regime skipped: {exc}"
    states = {
        ts.date(): int(s) for ts, s in zip(result.table["ts"], result.table["state"], strict=True)
    }
    return states, None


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
        above, eligible = ma[w].get(day, [0, 0])
        add(
            f"pct_above_ma{w}",
            above / eligible if eligible else None,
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
        highs += window[-1] >= max(window)
        lows += window[-1] <= min(window)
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

    states, skip_note = _regime(index_rows, day)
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
    if skip_note:
        notes.append(skip_note)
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

    notes.extend(
        [
            "Breadth, limit hits and sectors use only symbols in the dataset; "
            "Độ rộng, trần/sàn và ngành chỉ tính trên các mã có trong dữ liệu.",
            "Moving averages and 52-week extremes use reference-price-adjusted closes; "
            "MA và đỉnh/đáy 52 tuần dùng giá đóng cửa đã điều chỉnh theo giá tham chiếu.",
            "Regime: two-state statistical jump model fitted on index history up to the "
            "session only; "
            "Chế độ: mô hình jump hai trạng thái, chỉ huấn luyện trên lịch sử chỉ số "
            "đến phiên này.",
            "Every fact uses data up to and including the session date; "
            "Mọi số liệu chỉ dùng dữ liệu đến hết ngày của phiên.",
        ]
    )
    if view.meta.get("source") == "synthetic":
        notes.append(
            "SYNTHETIC demo data, not real market data / "
            "Dữ liệu mô phỏng, không phải dữ liệu thị trường thật."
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


# --------------------------------------------------------------------------- text


def _known(sheet: FactSheet, *keys: str) -> bool:
    return all(sheet.value(k) is not None for k in keys)


def _any(sheet: FactSheet, *keys: str) -> bool:
    return any(sheet.value(k) is not None for k in keys)


def _marker(name: str, lang: str, images: Collection[str]) -> str:
    if name not in images:
        return ""
    label = "ảnh" if lang == "vi" else "image"
    return f" [{label}: {chart_name(name, lang)}]"


def _top_list(tag: str, sheet: FactSheet, limit: int) -> str:
    return ", ".join(
        f"{{{tag}{r}_symbol}} ({{{tag}{r}_value}})"
        for r in range(1, limit + 1)
        if sheet.value(f"{tag}{r}_symbol") is not None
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
    """Unfinalized template posts (4-7 for a complete dataset); numbers come from ``sheet``.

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
            "[Dữ liệu mô phỏng] Thị trường kiểu Việt Nam"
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
            "UPCOM {floor_upcom}." + mark("breadth")
        )
    else:
        head = (
            "[Synthetic data] Vietnam-style market"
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
            "UPCOM {floor_upcom}." + mark("breadth")
        )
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
    available = CHART_NAMES if charts is None else charts
    names = [chart_name(n, lang) for n in CHART_NAMES if n in available]
    return article_markdown(sheet, lang, sections, charts=names)


# --------------------------------------------------------------------------- charts


def market_charts(
    dataset: MarketDataset,
    sheet: FactSheet,
    *,
    brand: str = "VietQuant",
    langs: Sequence[str] = ("vi", "en"),
) -> dict[str, bytes]:
    """PNG charts per language (:func:`chart_name`); raises ``ImportError`` without matplotlib.

    Charts whose inputs are missing (no foreign data, no regime) are omitted.
    """
    from vietquant.studio import charts as ch

    source = str(sheet.provenance.get("source") or dataset.meta.get("source", "unknown"))
    sha = str(sheet.provenance.get("data_sha256", ""))
    out: dict[str, bytes] = {}
    for lang in langs:
        vi = lang == "vi"
        meta = ch.ChartMeta(lang, sheet.as_of, source, sha, brand)
        index = str(sheet.value("index_name"))

        def put(name: str, data: bytes, lang: str = lang) -> None:
            out[chart_name(name, lang)] = data

        rows = list(sheet.tables["breadth_history"].rows())
        if rows:
            put(
                "breadth",
                ch.time_bars(
                    [(r["date"], float(r["net"])) for r in rows],
                    title="Mã tăng trừ mã giảm" if vi else "Advancers minus decliners",
                    subtitle=(
                        f"{len(rows)} phiên gần nhất" if vi else f"Last {len(rows)} sessions"
                    ),
                    meta=meta,
                    value_kind="int",
                ),
            )
        rows = list(sheet.tables["foreign_history"].rows())
        if rows:
            put(
                "foreign_flow",
                ch.time_bars(
                    [(r["date"], float(r["net_value"])) for r in rows],
                    title="Giá trị ròng của khối ngoại" if vi else "Foreign net value",
                    subtitle=f"{len(rows)} phiên gần nhất" if vi else f"Last {len(rows)} sessions",
                    meta=meta,
                    value_kind="vnd",
                ),
            )
        rows = list(sheet.tables["sector_returns"].rows())
        if len(rows) > 20:
            rows = rows[:10] + rows[-10:]
        if rows:
            put(
                "sectors",
                ch.bar_chart(
                    [
                        _SECTOR_VI.get(str(r["sector"]), str(r["sector"]))
                        if vi
                        else str(r["sector"])
                        for r in rows
                    ],
                    [float(r["median_return"]) for r in rows],
                    title="Lợi suất trung vị theo ngành" if vi else "Median return by sector",
                    subtitle="Phiên " + format_value(sheet.as_of, "date", "vi")
                    if vi
                    else "Session " + format_value(sheet.as_of, "date", "en"),
                    meta=meta,
                    value_kind="pct",
                ),
            )
        ma_rows = list(sheet.tables["above_ma_history"].rows())
        series = {
            f"MA{w}": [
                (r["date"], float(r[f"pct_above_ma{w}"]))
                for r in ma_rows
                if r[f"pct_above_ma{w}"] is not None
            ]
            for w in (50, 200)
        }
        series = {k: v for k, v in series.items() if v}
        if series:
            put(
                "above_ma",
                ch.line_chart(
                    series,
                    title="Tỷ lệ mã trên đường trung bình động"
                    if vi
                    else "Share of stocks above moving average",
                    subtitle="MA50 và MA200, giá đóng cửa đã điều chỉnh"
                    if vi
                    else "MA50 and MA200, adjusted closes",
                    meta=meta,
                    value_kind="pct",
                ),
            )
        regime_rows = list(sheet.tables["index_regime"].rows())
        if regime_rows:
            spans = _turbulent_spans(regime_rows)
            put(
                "index_regime",
                ch.line_chart(
                    {index: [(r["date"], float(r["close"])) for r in regime_rows]},
                    title=f"{index} và các giai đoạn biến động cao"
                    if vi
                    else f"{index} and turbulent regimes",
                    subtitle=(
                        "Vùng tô: mô hình jump báo trạng thái biến động cao "
                        "(chỉ dùng dữ liệu quá khứ)"
                        if vi
                        else "Shaded: jump model flags the turbulent state (past data only)"
                    ),
                    meta=meta,
                    value_kind="number",
                    shade=spans,
                ),
            )
        card = [
            (
                f"{index}",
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
        put(
            "summary",
            ch.stat_card(
                "Thị trường phiên " + sheet.fmt("as_of", lang)
                if vi
                else "Market session " + sheet.fmt("as_of", lang),
                card,
                subtitle="Thống kê tổng hợp" if vi else "Summary statistics",
                meta=meta,
            ),
        )
    return out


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


# --------------------------------------------------------------------------- report


def build_market_report(
    dataset: MarketDataset,
    out_dir: str | Path,
    *,
    as_of: date | None = None,
    langs: Sequence[str] = ("vi", "en"),
    llm: LLMConfig | None = None,
    brand: str = "VietQuant",
) -> Path:
    """Write the daily market bundle (threads, articles, charts, facts) and return its path.

    Without matplotlib the report is written without charts and a note says so.  With ``llm``
    each thread goes through :func:`vietquant.studio.llm.polish`; rejected rewrites keep the
    template draft and are recorded in ``sheet.notes``.
    """
    sheet = market_facts(dataset, as_of)
    charts: dict[str, bytes] = {}
    try:
        charts = market_charts(dataset, sheet, brand=brand, langs=tuple(langs))
    except ImportError as exc:
        sheet.notes.append(f"charts skipped: {exc}")
    images = sorted({name.split(".")[0] for name in charts})
    threads: dict[str, list[str]] = {}
    for lang in langs:
        draft = market_posts(sheet, lang, images=images)
        if llm is None:
            threads[lang] = finalize_thread(draft, lang, sheet)
        else:
            from vietquant.studio.llm import polish

            threads[lang], llm_notes = polish(draft, sheet, lang, llm)
            sheet.notes.extend(f"{lang}: {note}" for note in llm_notes)
    articles = {lang: market_article(sheet, lang, charts=images) for lang in langs}
    return write_bundle(out_dir, sheet, Draft(threads, articles), charts=charts)
