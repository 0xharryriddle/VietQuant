"""Index history report ("VN-Index trong lịch sử"): drawdown episodes, big days, monthly quilt.

Descriptive statistics of one index from the dataset's index table (default ``VNINDEX``), in the
Bilello framing: historical context, never a forecast.  Everything is computed from
``dataset.until(as_of)`` over daily closes, so facts at day D never see later rows.

Definitions (closes only):

* **Drawdown episode**: starts at a running peak (a close that equals or exceeds every earlier
  close), ends at the first later close that is back at or above that peak (``recovered_date``);
  the trough is the lowest close in between (first occurrence).  Only episodes whose depth
  ``trough / peak - 1`` is at least ``threshold`` deep are kept.  ``to_trough`` counts sessions
  from the peak to the trough, ``to_recover`` sessions from the trough to the recovery (``None``
  while the final episode is still open).
* **Monthly return**: last close of the month over the last close of the previous month, so it
  equals the compounding of the daily returns.  The first calendar month of the data has no
  previous close and is dropped; the current month is month-to-date.
* **Yearly return**: last close of the year over the last close of the previous year.  The first
  year has no earlier close, so it runs from the first close; the last year is year-to-date
  unless the data reach the year's last HOSE session.  Such partial years are labelled
  (``yr{n}_partial``) and left out of ``years_n``, ``years_pos`` and the best and worst year.
* **Moves**: close-to-close daily returns; ``up_share`` is the share of sessions that closed higher.

Fact keys (stable): ``index`` (text), ``index_close``, ``first_date``, ``last_date``, ``sessions``,
``threshold``, ``ep_count``, ``ep_deepest_{depth,peak,trough,to_trough}``,
``ep_last_{depth,peak,trough,to_trough,to_recover}``, ``ep_recovered_n``, ``ep_median_recover``,
``ep{n}_{peak,trough,depth,to_trough,to_recover,recovered}`` (``n`` = 1 oldest of the shown
episodes), ``dd_current``, ``peak_date``, ``peak_close``, ``sessions_since_peak``,
``{up,down}{n}_{date,move}`` (n = 1..5), ``up_share``, ``avg_move``, ``median_move``,
``months_n``, ``pos_month_share``, ``best_month_{vi,en,return}``, ``worst_month_{vi,en,return}``,
``years_n``, ``years_pos`` (full calendar years only), ``yr{n}_{label,return,partial}``
(``partial`` is ``start``, ``end``, ``both`` or ``no``), ``best_year_{label,return}``,
``worst_year_{label,return}`` and ``mo_<year>_<mm>`` for the years shown in the quilt.
Tables: ``episodes``, ``moves``.

Charts (``<name>.<lang>``): ``drawdowns``, ``index``, ``big_moves``, ``quilt``, ``yearly``.
Carousel per language: cover, index, drawdowns, moves, quilt, yearly, closing.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from vietquant.studio.bundle import write_bundle
from vietquant.studio.facts import FactSheet, format_value
from vietquant.studio.llm import LLMConfig, polish
from vietquant.studio.panel import MarketDataset
from vietquant.studio.textcheck import DISCLAIMER, SYNTHETIC_PREFIX, finalize_thread, image_marker
from vietquant.studio.writer import Draft, article_markdown, render
from vietquant.tables import Table

if TYPE_CHECKING:
    from vietquant.studio.carousel import Carousel

CHART_NAMES = ("drawdowns", "index", "big_moves", "quilt", "yearly")
MAX_EPISODES = 20
QUILT_YEARS = 12
MOVES = 5
_MONTHS_EN = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTHS_VI = tuple(f"T{m}" for m in range(1, 13))


# --------------------------------------------------------------------------- pure computation


@dataclass(frozen=True)
class Episode:
    """One drawdown episode (see the module docstring for the definitions)."""

    peak_date: date
    peak: float
    trough_date: date
    trough: float
    depth: float
    to_trough: int
    to_recover: int | None
    recovered_date: date | None


def drawdown_episodes(
    dates: Sequence[date], closes: Sequence[float], threshold: float = 0.10
) -> list[Episode]:
    """Drawdown episodes at least ``threshold`` deep, oldest first; the last may be unrecovered."""
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be a fraction between 0 and 1")
    if len(dates) != len(closes):
        raise ValueError("dates and closes differ in length")
    episodes: list[Episode] = []

    def emit(peak: int, trough: int, recovery: int | None) -> None:
        depth = closes[trough] / closes[peak] - 1.0
        if depth <= -threshold:
            episodes.append(
                Episode(
                    dates[peak],
                    closes[peak],
                    dates[trough],
                    closes[trough],
                    depth,
                    trough - peak,
                    None if recovery is None else recovery - trough,
                    None if recovery is None else dates[recovery],
                )
            )

    peak = trough = 0
    for i in range(1, len(closes)):
        if closes[i] >= closes[peak]:
            if trough > peak:
                emit(peak, trough, i)
            peak = trough = i
        elif closes[i] < closes[trough]:
            trough = i
    if trough > peak:
        emit(peak, trough, None)
    return episodes


def monthly_returns(dates: Sequence[date], closes: Sequence[float]) -> list[tuple[int, int, float]]:
    """``(year, month, return)``: last close over the previous month's last close.

    A month whose previous month has no data (the first, or one after a gap) is dropped.
    """
    ends: list[tuple[int, int, float]] = []
    for day, close in zip(dates, closes, strict=True):
        if ends and ends[-1][:2] == (day.year, day.month):
            ends[-1] = (day.year, day.month, close)
        else:
            ends.append((day.year, day.month, close))
    return [
        (year, month, close / ends[k - 1][2] - 1.0)
        for k, (year, month, close) in enumerate(ends)
        if k > 0 and year * 12 + month == ends[k - 1][0] * 12 + ends[k - 1][1] + 1
    ]


def _series(dataset: MarketDataset, index: str, as_of: date | None) -> list[tuple[date, float]]:
    """Strictly increasing ``(date, close)`` of ``index`` up to ``as_of``."""
    table = dataset.indices
    if not {"date", "index", "close"} <= set(table.columns):
        raise ValueError("dataset.indices needs date, index and close columns")
    seen: dict[date, float] = {}
    for day, name, close in zip(table["date"], table["index"], table["close"], strict=True):
        if name != index or not isinstance(close, int | float) or not math.isfinite(close):
            continue
        if as_of is not None and day > as_of:  # type: ignore[operator]
            continue
        seen[day] = float(close)  # type: ignore[index]
    if not seen:
        raise ValueError(f"no rows for index {index!r} on or before the as-of date")
    out = sorted(seen.items())
    if any(close <= 0 for _, close in out):
        raise ValueError(f"index {index!r} has a non-positive close")
    return out


def _year_returns(
    dates: Sequence[date], closes: Sequence[float]
) -> list[tuple[int, float, str, date, date]]:
    """``(year, return, partial, first_date, last_date)``: last close over the previous year's.

    A year with no December close in the year before (the first year, or one after a gap) runs
    from its own first close and is partial at the ``"start"``.  One that stops before December,
    or a last year that stops before the year's last HOSE session (year to date), is partial at
    the ``"end"``.  ``partial`` is ``"start"``, ``"end"``, ``"both"`` or ``"no"``.
    """
    from vietquant.markets.vn import hose

    firsts: dict[int, tuple[date, float]] = {}
    ends: dict[int, tuple[date, float]] = {}
    for day, close in zip(dates, closes, strict=True):
        firsts.setdefault(day.year, (day, close))
        ends[day.year] = (day, close)
    years = sorted(ends)
    calendar = hose().calendar
    year_end = date(years[-1], 12, 31)
    while not calendar.is_trading_day(year_end):
        year_end -= timedelta(days=1)
    out = []
    for year in years:
        before = ends.get(year - 1)
        start = before is None or before[0].month != 12
        end = dates[-1] < year_end if year == years[-1] else ends[year][0].month != 12
        partial = "both" if start and end else "start" if start else "end" if end else "no"
        base = firsts[year][1] if start else before[1]  # type: ignore[index]
        out.append((year, ends[year][1] / base - 1.0, partial, firsts[year][0], ends[year][0]))
    return out


# --------------------------------------------------------------------------- facts


def history_facts(
    dataset: MarketDataset,
    as_of: date | None = None,
    *,
    index: str = "VNINDEX",
    threshold: float = 0.10,
) -> FactSheet:
    """Fact sheet (kind ``history``) of ``index`` over rows up to ``as_of`` (default: the last)."""
    series = _series(dataset, index, as_of)
    if len(series) < 3:
        raise ValueError("need at least 3 index sessions")
    dates = [d for d, _ in series]
    closes = [c for _, c in series]
    day = dates[-1]
    view = dataset.until(day)
    synthetic = dataset.meta.get("source") == "synthetic"
    prefix_vi = SYNTHETIC_PREFIX["vi"] * synthetic
    prefix_en = SYNTHETIC_PREFIX["en"] * synthetic
    sheet = FactSheet(
        "history",
        day,
        f"{prefix_vi}{index} trong lịch sử: các đợt giảm, phiên biến động mạnh "
        "và lợi suất theo tháng",
        f"{prefix_en}{index} in history: drawdowns, big days and monthly returns",
    )
    add = sheet.add
    add("index", index, "text", label_vi="Chỉ số", label_en="Index")
    add("index_close", closes[-1], "number", label_vi="Đóng cửa", label_en="Close")
    add("first_date", dates[0], "date", label_vi="Dữ liệu từ", label_en="Data from")
    add("last_date", day, "date", label_vi="Dữ liệu đến", label_en="Data to")
    add("sessions", len(series), "int", label_vi="Số phiên", label_en="Sessions")
    add("threshold", threshold, "pct", decimals=0, label_vi="Ngưỡng giảm", label_en="Threshold")

    # drawdown episodes
    episodes = drawdown_episodes(dates, closes, threshold)
    add("ep_count", len(episodes), "int", label_vi="Số đợt giảm", label_en="Drawdown episodes")
    shown = episodes[-MAX_EPISODES:]
    for n, ep in enumerate(shown, 1):
        add(f"ep{n}_peak", ep.peak_date, "date")
        add(f"ep{n}_trough", ep.trough_date, "date")
        add(f"ep{n}_depth", ep.depth, "pct", decimals=1)
        add(f"ep{n}_to_trough", ep.to_trough, "int")
        add(f"ep{n}_to_recover", ep.to_recover, "int")
        add(f"ep{n}_recovered", ep.recovered_date, "date")
    sheet.tables["episodes"] = Table.from_rows(
        [
            {
                "peak": e.peak_date,
                "trough": e.trough_date,
                "depth": e.depth,
                "to_trough": e.to_trough,
                "to_recover": e.to_recover,
                "recovered": e.recovered_date,
            }
            for e in shown
        ],
        ("peak", "trough", "depth", "to_trough", "to_recover", "recovered"),
        name="episodes",
    )
    if episodes:
        deepest = min(episodes, key=lambda e: e.depth)
        last = episodes[-1]
        add("ep_deepest_depth", deepest.depth, "pct", decimals=1)
        add("ep_deepest_peak", deepest.peak_date, "date")
        add("ep_deepest_trough", deepest.trough_date, "date")
        add("ep_deepest_to_trough", deepest.to_trough, "int")
        add("ep_last_depth", last.depth, "pct", decimals=1)
        add("ep_last_peak", last.peak_date, "date")
        add("ep_last_trough", last.trough_date, "date")
        add("ep_last_to_trough", last.to_trough, "int")
        add("ep_last_to_recover", last.to_recover, "int")
        recovered = [e.to_recover for e in episodes if e.to_recover is not None]
        add("ep_recovered_n", len(recovered), "int")
        if recovered:
            add("ep_median_recover", statistics.median(recovered), "number", decimals=0)

    # current drawdown
    top = max(closes)
    peak_i = max(i for i, c in enumerate(closes) if c == top)
    add(
        "dd_current",
        closes[-1] / top - 1.0,
        "pct",
        decimals=1,
        label_vi="So với đỉnh",
        label_en="From peak",
    )
    add("peak_date", dates[peak_i], "date", label_vi="Ngày đỉnh", label_en="Peak date")
    add("peak_close", top, "number")
    add("sessions_since_peak", len(closes) - 1 - peak_i, "int")

    # daily moves
    moves = [(dates[i], closes[i] / closes[i - 1] - 1.0) for i in range(1, len(closes))]
    ups = sorted(moves, key=lambda m: (-m[1], m[0]))[:MOVES]
    downs = sorted(moves, key=lambda m: (m[1], m[0]))[:MOVES]
    for tag, items in (("up", ups), ("down", downs)):
        for n, (mday, move) in enumerate(items, 1):
            add(f"{tag}{n}_date", mday, "date")
            add(f"{tag}{n}_move", move, "pct", decimals=2)
    values = [m for _, m in moves]
    add("up_share", sum(1 for v in values if v > 0) / len(values), "pct", decimals=1)
    add("avg_move", statistics.fmean(values), "pct", decimals=2)
    add("median_move", statistics.median(values), "pct", decimals=2)
    sheet.tables["moves"] = Table.from_rows(
        [{"date": d, "move": m} for d, m in sorted(ups + downs, key=lambda m: -m[1])],
        ("date", "move"),
        name="moves",
    )

    # months and years
    months = monthly_returns(dates, closes)
    if months:
        add("months_n", len(months), "int")
        add("pos_month_share", sum(1 for *_, v in months if v > 0) / len(months), "pct", decimals=1)
        best = max(months, key=lambda m: (m[2], m[0], m[1]))
        worst = min(months, key=lambda m: (m[2], m[0], m[1]))
        for tag, (year, month, value) in (("best", best), ("worst", worst)):
            add(f"{tag}_month_vi", f"{_MONTHS_VI[month - 1]}/{year}", "text")
            add(f"{tag}_month_en", f"{_MONTHS_EN[month - 1]} {year}", "text")
            add(f"{tag}_month_return", value, "pct", decimals=1)
        years = _year_returns(dates, closes)
        full = [(year, value) for year, value, partial, *_ in years if partial == "no"]
        add("years_n", len(full), "int")
        add("years_pos", sum(1 for _, v in full if v > 0), "int")
        for n, (year, value, partial, first, last) in enumerate(years, 1):
            add(f"yr{n}_label", str(year), "text")
            add(f"yr{n}_return", value, "pct", decimals=1)
            add(f"yr{n}_partial", partial, "text")
            if partial in ("start", "both"):
                add(f"yr{n}_from", first, "date")
            if partial in ("end", "both") and n < len(years):  # only the last year is to date
                add(f"yr{n}_to", last, "date")
        if full:
            for tag, (year, value) in (
                ("best", max(full, key=lambda y: y[1])),
                ("worst", min(full, key=lambda y: y[1])),
            ):
                add(f"{tag}_year_label", str(year), "text")
                add(f"{tag}_year_return", value, "pct", decimals=1)
        keep = {year for year, *_ in years[-QUILT_YEARS:]}
        for year, month, value in months:
            if year in keep:
                add(f"mo_{year}_{month:02d}", value, "pct", decimals=1)

    sheet.notes += [
        f"Index {index}; {len(series)} sessions from {dates[0].isoformat()} to {day.isoformat()}; "
        "daily closes only.",
        f"A drawdown episode runs from a running peak to the first close back at or above it; "
        f"only episodes of at least {threshold:.0%} are listed. Sessions to recover count from the "
        "trough.",
        "Monthly return = last close of the month over the previous month's last close; the "
        "first calendar month of the data has no previous close and is omitted, and the "
        "current month is to date.",
        "Yearly return = last close of the year over the previous year's last close. A year "
        "without that close (the first, or one after a gap) runs from its own first close, and "
        "the last is to date unless the data reach the year's last HOSE session; such partial "
        "years are labelled and not counted in the number of years or the best and worst year.",
        "Descriptive history only: it does not forecast and is not advice.",
    ]
    if synthetic:
        sheet.notes.append(
            "The dataset is synthetic: results illustrate the method, not the market."
        )
    sheet.provenance.update(
        {
            "data_sha256": view.sha256(),
            "source": dataset.meta.get("source", ""),
            "index": index,
        }
    )
    return sheet


# --------------------------------------------------------------------------- sheet readers


def _has(sheet: FactSheet, *keys: str) -> bool:
    return all(key in sheet.facts for key in keys)


def _n_episodes(sheet: FactSheet) -> int:
    n = 0
    while f"ep{n + 1}_depth" in sheet.facts:
        n += 1
    return n


def _yearly(sheet: FactSheet, lang: str) -> list[tuple[str, str, float]]:
    """``(year, label, return)`` of every year; a partial year's label says which part."""
    out = []
    n = 1
    while _has(sheet, f"yr{n}_label"):
        year, partial = str(sheet.value(f"yr{n}_label")), sheet.value(f"yr{n}_partial")
        spans = []
        if partial in ("start", "both"):
            first = date.fromisoformat(str(sheet.value(f"yr{n}_from")))
            spans.append(
                f"từ {first.day:02d}/{first.month:02d}"
                if lang == "vi"
                else f"from {first.day} {_MONTHS_EN[first.month - 1]}"
            )
        if _has(sheet, f"yr{n}_to"):
            last = date.fromisoformat(str(sheet.value(f"yr{n}_to")))
            spans.append(
                f"đến {last.day:02d}/{last.month:02d}"
                if lang == "vi"
                else f"to {last.day} {_MONTHS_EN[last.month - 1]}"
            )
        elif partial in ("end", "both"):
            spans.append("đến nay" if lang == "vi" else "YTD")
        label = f"{year} ({', '.join(spans)})" if spans else year
        out.append((year, label, sheet.value(f"yr{n}_return")))
        n += 1
    return out


def _in_correction(sheet: FactSheet) -> bool:
    return bool(sheet.value("dd_current") <= -sheet.value("threshold"))


# --------------------------------------------------------------------------- threads

_P = {
    "vi": {
        "hook": (
            "{index} có {ep_count} đợt giảm từ {threshold} trở lên từ {first_date} đến "
            "{last_date}. Hiện ở mức {dd_current} so với đỉnh ngày {peak_date}.{now} "
            "Đây là bối cảnh lịch sử, không phải dự báo.{mark}"
        ),
        "hook_none": (
            "{index} chưa có đợt giảm nào từ {threshold} trở lên trong {sessions} phiên từ "
            "{first_date}. Hiện ở mức {dd_current} so với đỉnh ngày {peak_date}. "
            "Đây là bối cảnh lịch sử, không phải dự báo.{mark}"
        ),
        "now": " Mức này nằm trong đợt giảm thứ {ep_count}.",
        "deep": (
            "Sâu nhất: {ep_deepest_depth}, đỉnh {ep_deepest_peak}, đáy {ep_deepest_trough} "
            "({ep_deepest_to_trough} phiên).{recover}{mark}"
        ),
        "recover": (
            " {ep_recovered_n} đợt đã hồi phục về đỉnh cũ, trung vị {ep_median_recover} phiên "
            "tính từ đáy."
        ),
        "last_open": " Đợt gần nhất ({ep_last_depth}) chưa hồi phục về đỉnh cũ.",
        "last_done": (
            " Đợt gần nhất ({ep_last_depth}) hồi phục sau {ep_last_to_recover} phiên từ đáy."
        ),
        "days": (
            "Trong {sessions} phiên: {up_share} phiên tăng, trung bình {avg_move:+} mỗi phiên, "
            "trung vị {median_move:+}. Giảm mạnh nhất {down1_move} ({down1_date}), tăng mạnh "
            "nhất {up1_move:+} ({up1_date}).{mark}"
        ),
        "months": (
            "Theo tháng: {pos_month_share} trong {months_n} tháng đóng cửa tăng. Tốt nhất "
            "{best_month_vi} ({best_month_return:+}), tệ nhất {worst_month_vi} "
            "({worst_month_return}).{mark}"
        ),
        "years": (
            "Theo năm: {years_pos} trên {years_n} năm trọn vẹn tăng. Cao nhất {best_year_label} "
            "({best_year_return:+}), thấp nhất {worst_year_label} ({worst_year_return}).{mark}"
        ),
        "years_one": (
            "Theo năm: năm trọn vẹn duy nhất, {best_year_label}, có lợi suất "
            "{best_year_return:+}.{mark}"
        ),
        "close": (
            "Các con số mô tả dữ liệu quá khứ của {index} theo giá đóng cửa. Cùng một mức giảm "
            "từng kết thúc theo nhiều cách khác nhau; thống kê này không nói điều gì về phiên "
            "tới."
        ),
    },
    "en": {
        "hook": (
            "Drawdowns of {threshold} or more in {index} from {first_date} to {last_date}: "
            "{ep_count}. It now sits {dd_current} from its {peak_date} peak.{now} "
            "Historical context, not a forecast.{mark}"
        ),
        "hook_none": (
            "{index} has had no drawdown of {threshold} or more in {sessions} sessions since "
            "{first_date}. It now sits {dd_current} from its {peak_date} peak. "
            "Historical context, not a forecast.{mark}"
        ),
        "now": " That makes it drawdown number {ep_count}.",
        "deep": (
            "Deepest: {ep_deepest_depth}, peak {ep_deepest_peak}, trough {ep_deepest_trough} "
            "({ep_deepest_to_trough} sessions).{recover}{mark}"
        ),
        "recover": (
            " Drawdowns back at the old peak: {ep_recovered_n}, median {ep_median_recover} "
            "sessions from the trough."
        ),
        "last_open": " The latest ({ep_last_depth}) has not regained its old peak.",
        "last_done": (
            " The latest ({ep_last_depth}) regained its peak {ep_last_to_recover} sessions "
            "after the trough."
        ),
        "days": (
            "Over {sessions} sessions: {up_share} closed higher, average {avg_move:+} a session, "
            "median {median_move:+}. Worst day {down1_move} ({down1_date}), best {up1_move:+} "
            "({up1_date}).{mark}"
        ),
        "months": (
            "By month: {pos_month_share} of {months_n} months closed higher. Best "
            "{best_month_en} ({best_month_return:+}), worst {worst_month_en} "
            "({worst_month_return}).{mark}"
        ),
        "years": (
            "By year: {years_pos} of {years_n} full calendar years rose. Best {best_year_label} "
            "({best_year_return:+}), worst {worst_year_label} ({worst_year_return}).{mark}"
        ),
        "years_one": (
            "By year: the only full calendar year, {best_year_label}, returned "
            "{best_year_return:+}.{mark}"
        ),
        "close": (
            "These figures describe past {index} closes. The same size of drawdown has ended in "
            "many different ways; the statistics say nothing about the next session."
        ),
    },
}


def _check_lang(lang: str) -> None:
    if lang not in _P:
        raise ValueError(f"unsupported language {lang!r}; use 'vi' or 'en'")


def _years_key(sheet: FactSheet) -> str:
    """The years template: comparing full calendar years needs two of them."""
    return "years" if sheet.value("years_n") > 1 else "years_one"


def history_posts(
    sheet: FactSheet, lang: str, *, images: Collection[str] | None = None
) -> list[str]:
    """Template posts (unfinalized): hook, deepest, big days, months, years, closing.

    ``images`` lists the available base chart names (default: all); markers are omitted for
    charts that were not made.
    """
    _check_lang(lang)
    tpl = _P[lang]
    have = set(CHART_NAMES if images is None else images)

    def mark(name: str) -> str:
        return " " + image_marker(name, lang) if name in have else ""

    def fill(key: str, **extra: str) -> str:
        text = tpl[key]
        for name, value in extra.items():
            text = text.replace("{" + name + "}", value)
        return render(text, sheet, lang)

    posts: list[str] = []
    if sheet.value("ep_count") > 0:
        now = render(tpl["now"], sheet, lang) if _in_correction(sheet) else ""
        posts.append(fill("hook", now=now, mark=mark("drawdowns")))
        recover = render(tpl["recover"], sheet, lang) if _has(sheet, "ep_median_recover") else ""
        last = tpl["last_open"] if sheet.value("ep_last_to_recover") is None else tpl["last_done"]
        recover += render(last, sheet, lang)
        posts.append(fill("deep", recover=recover, mark=mark("index")))
    else:
        posts.append(fill("hook_none", mark=mark("index")))
    posts.append(fill("days", mark=mark("big_moves")))
    if _has(sheet, "months_n"):
        posts.append(fill("months", mark=mark("quilt")))
    if _has(sheet, "best_year_label"):
        posts.append(fill(_years_key(sheet), mark=mark("yearly")))
    posts.append(fill("close"))
    if sheet.provenance.get("source") == "synthetic":
        posts[0] = SYNTHETIC_PREFIX[lang] + posts[0]
    return posts


# --------------------------------------------------------------------------- article


def _recover_text(value: object, lang: str) -> str:
    if value is None:
        return "chưa hồi phục" if lang == "vi" else "not recovered"
    return format_value(value, "int", lang)


def _episode_rows(sheet: FactSheet, lang: str) -> list[list[str]]:
    rows = []
    for n in range(1, _n_episodes(sheet) + 1):
        rows.append(
            [
                sheet.fmt(f"ep{n}_peak", lang),
                sheet.fmt(f"ep{n}_trough", lang),
                sheet.fmt(f"ep{n}_depth", lang),
                sheet.fmt(f"ep{n}_to_trough", lang),
                _recover_text(sheet.value(f"ep{n}_to_recover"), lang),
            ]
        )
    return rows


_HEAD = {
    "vi": ("Đỉnh", "Đáy", "Mức giảm", "Phiên giảm", "Phiên hồi phục"),
    "en": ("Peak", "Trough", "Depth", "Sessions down", "Sessions to recover"),
}


def _md_table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def history_article(sheet: FactSheet, lang: str, *, charts: Collection[str] | None = None) -> str:
    """Markdown article via :func:`vietquant.studio.writer.article_markdown`."""
    _check_lang(lang)
    posts = [p.split(" [", 1)[0] for p in history_posts(sheet, lang, images=())]
    vi = lang == "vi"
    sections: list[tuple[str, str]] = []
    if sheet.provenance.get("source") == "synthetic":
        sections.append(
            (
                "Lưu ý về dữ liệu" if vi else "Data notice",
                "Dữ liệu trong bài là dữ liệu mô phỏng, không phải thị trường thật; kết quả chỉ "
                "minh họa phương pháp."
                if vi
                else "The data in this article is synthetic, not the real market; results only "
                "illustrate the method.",
            )
        )
    sections.append(("Tóm tắt" if vi else "Summary", posts[0].removeprefix(SYNTHETIC_PREFIX[lang])))
    if sheet.value("ep_count") > 0:
        shown = _n_episodes(sheet)
        note = (
            render("Bảng liệt kê {ep_count} đợt giảm.", sheet, lang)
            if vi
            else render("The table lists {ep_count} drawdowns.", sheet, lang)
        )
        if shown < sheet.value("ep_count"):
            note += " (Chỉ hiện các đợt gần nhất.)" if vi else " (Most recent only.)"
        sections.append(
            (
                "Các đợt giảm" if vi else "Drawdown episodes",
                note
                + "\n\n"
                + _md_table(_HEAD[lang], _episode_rows(sheet, lang))
                + "\n\n"
                + posts[1],
            )
        )
    day_rows = [
        [sheet.fmt(f"{tag}{n}_date", lang), sheet.fmt(f"{tag}{n}_move", lang, signed=tag == "up")]
        for tag in ("down", "up")
        for n in range(1, MOVES + 1)
    ]
    sections.append(
        (
            "Phiên biến động mạnh" if vi else "Biggest days",
            _md_table(("Ngày", "Biến động") if vi else ("Date", "Move"), day_rows)
            + "\n\n"
            + render(_P[lang]["days"].replace("{mark}", ""), sheet, lang),
        )
    )
    if _has(sheet, "months_n"):
        year_rows = [
            [label, sheet.fmt(f"yr{n}_return", lang, signed=True)]
            for n, (_, label, _) in enumerate(_yearly(sheet, lang), 1)
        ]
        years_text = (
            "\n\n" + render(_P[lang][_years_key(sheet)].replace("{mark}", ""), sheet, lang)
            if _has(sheet, "best_year_label")
            else ""
        )
        sections.append(
            (
                "Theo tháng và theo năm" if vi else "Months and years",
                render(_P[lang]["months"].replace("{mark}", ""), sheet, lang)
                + "\n\n"
                + _md_table(("Năm", "Lợi suất") if vi else ("Year", "Return"), year_rows)
                + years_text,
            )
        )
    sections.append(
        (
            "Giới hạn" if vi else "Caveats",
            (
                "Chỉ dùng giá đóng cửa, bỏ qua biến động trong phiên. Lịch sử một chỉ số không "
                "đại diện cho từng cổ phiếu, và quá khứ không nói trước tương lai."
                if vi
                else "Closes only, intraday moves are ignored. One index's history does not "
                "describe single stocks, and the past does not predict the future."
            ),
        )
    )
    made = [f"{n}.{lang}" for n in (CHART_NAMES if charts is None else charts)]
    return article_markdown(sheet, lang, sections, charts=made)


# --------------------------------------------------------------------------- charts


def _source(sheet: FactSheet) -> str:
    return str(sheet.provenance.get("source") or "dataset")


def _frame(sheet: FactSheet, lang: str, brand: str, **kw: str):  # type: ignore[no-untyped-def]
    from vietquant.studio.formats import Frame

    synthetic = sheet.provenance.get("source") == "synthetic"
    kicker = kw.pop("kicker", "")
    if synthetic:
        kicker = (SYNTHETIC_PREFIX[lang] + kicker).strip()
    return Frame(
        lang=lang,
        as_of=sheet.as_of,
        source=_source(sheet),
        data_sha256=str(sheet.provenance.get("data_sha256", "")),
        brand=brand,
        kicker=kicker,
        **kw,
    )


_TITLES = {
    "vi": {
        "drawdowns": "{ep_count} đợt giảm từ {threshold} trở lên; sâu nhất {ep_deepest_depth}",
        "index": "{index} hiện {dd_current} so với đỉnh ngày {peak_date}",
        "big_moves": "Phiên giảm mạnh nhất {down1_move}, tăng mạnh nhất {up1_move:+}",
        "quilt": "{pos_month_share} số tháng {index} đóng cửa tăng",
        "yearly": "{years_pos} trên {years_n} năm trọn vẹn {index} tăng",
        "cover": "{index} có {ep_count} đợt giảm từ {threshold} trở lên kể từ {first_date}",
    },
    "en": {
        "drawdowns": "Drawdowns of {threshold} or more: {ep_count}; deepest {ep_deepest_depth}",
        "index": "{index} is {dd_current} from its peak of {peak_date}",
        "big_moves": "Worst day {down1_move}, best day {up1_move:+}",
        "quilt": "{pos_month_share} of months closed higher for {index}",
        "yearly": "{years_pos} of {years_n} full years rose for {index}",
        "cover": "{index}: drawdowns of {threshold} or more since {first_date}: {ep_count}",
    },
}
_SUBTITLES = {
    "vi": {
        "drawdowns": "Đỉnh đến đáy theo giá đóng cửa; phiên hồi phục tính từ đáy",
        "index": "Điểm đóng cửa; vùng tô là các đợt giảm, nhãn là mức giảm ở đáy",
        "big_moves": "Biến động đóng cửa so với phiên trước",
        "quilt": "Lợi suất theo tháng và cả năm (năm đầu tính từ phiên đầu tiên)",
        "yearly": "Lợi suất theo năm dương lịch; năm chưa trọn có ghi chú, không được tính",
    },
    "en": {
        "drawdowns": "Peak to trough on closes; recovery sessions count from the trough",
        "index": "Closing level; shaded spans are drawdowns, labels show the depth at the trough",
        "big_moves": "Close-to-close change versus the previous session",
        "quilt": "Monthly and full-year returns (first year from its first close)",
        "yearly": "Calendar-year returns; partial years are labelled and not counted",
    },
}
_KICKER = {"vi": "{index} TRONG LỊCH SỬ", "en": "{index} IN HISTORY"}
_NOTE = {
    "vi": "Bối cảnh lịch sử, không phải dự báo",
    "en": "Historical context, not a forecast",
}


def _titles(sheet: FactSheet, lang: str, name: str) -> dict[str, str]:
    return {
        "kicker": _KICKER[lang].format(index=sheet.value("index")),
        "title": render(_TITLES[lang][name], sheet, lang),
        "subtitle": _SUBTITLES[lang].get(name, ""),
        "note": _NOTE[lang],
    }


_COMPACT_HEAD = {
    "vi": ("Đỉnh", "Giảm", "Phiên giảm", "Hồi phục"),
    "en": ("Peak", "Drop", "Days down", "Recovery"),
}


def _episode_table(sheet: FactSheet, lang: str, limit: int = 12, *, compact: bool = False):  # type: ignore[no-untyped-def]
    """Newest-first rows; ``compact`` drops the trough date for narrow (story) canvases."""
    from vietquant.studio.formats import Column

    if compact:
        head = _COMPACT_HEAD[lang]
        columns = [
            Column(head[0], "date"),
            Column(head[1], "pct", heat=True, decimals=1),
            Column(head[2], "int"),
            Column(head[3], "text"),
        ]
    else:
        head = _HEAD[lang]
        columns = [
            Column(head[0], "date"),
            Column(head[1], "date"),
            Column(head[2], "pct", heat=True, decimals=1),
            Column(head[3], "int"),
            Column(head[4], "text"),
        ]
    rows: list[list[object]] = []
    for n in range(_n_episodes(sheet), 0, -1):
        full = [
            sheet.value(f"ep{n}_peak"),
            sheet.value(f"ep{n}_trough"),
            sheet.value(f"ep{n}_depth"),
            sheet.value(f"ep{n}_to_trough"),
            _recover_text(sheet.value(f"ep{n}_to_recover"), lang),
        ]
        rows.append([full[0], *full[2:]] if compact else full)
    depth_at = 1 if compact else 2
    if len(rows) > limit:  # keep the deepest episodes, newest first
        keep = sorted(range(len(rows)), key=lambda i: rows[i][depth_at])[:limit]  # type: ignore[arg-type,return-value]
        rows = [rows[i] for i in sorted(keep)]
    deepest = min(range(len(rows)), key=lambda i: rows[i][depth_at])  # type: ignore[arg-type,return-value]
    text = list(head)
    for r in rows:
        cells = []
        for c in r:
            if isinstance(c, date):
                cells.append(format_value(c, "date", lang))
            elif isinstance(c, float):
                cells.append(format_value(c, "pct", lang, decimals=1))
            elif isinstance(c, int):
                cells.append(format_value(c, "int", lang))
            else:
                cells.append(str(c))
        text.append(" ".join(cells))
    return columns, rows, [deepest], text


def _moves_table(sheet: FactSheet, lang: str):  # type: ignore[no-untyped-def]
    from vietquant.studio.formats import Column

    vi = lang == "vi"
    kinds = ("Tăng", "Giảm") if vi else ("Up", "Down")
    columns = [
        Column("Loại" if vi else "Type", "text"),
        Column("Ngày" if vi else "Date", "date"),
        Column("Biến động" if vi else "Move", "pct", heat=True, decimals=2),
    ]
    moves = sheet.tables["moves"]
    rows = [
        [kinds[0] if m > 0 else kinds[1], d, m]
        for d, m in zip(moves["date"], moves["move"], strict=True)
    ]
    text = [c.name for c in columns] + [
        f"{r[0]} {format_value(r[1], 'date', lang)} "
        f"{format_value(r[2], 'pct', lang, decimals=2, signed=True)}"
        for r in rows
    ]
    return columns, rows, text


def _quilt_data(sheet: FactSheet, lang: str, *, years: int = QUILT_YEARS, transpose: bool = False):  # type: ignore[no-untyped-def]
    """``(row_labels, col_labels, values, text)``; ``transpose`` puts months in rows."""
    months = list(_MONTHS_VI if lang == "vi" else _MONTHS_EN)
    total_label = "Cả năm" if lang == "vi" else "Year"
    labels, grid, text = [], [], []
    for year, label, total in _yearly(sheet, lang)[-years:]:
        cells = [
            sheet.value(f"mo_{year}_{m:02d}") if _has(sheet, f"mo_{year}_{m:02d}") else None
            for m in range(1, 13)
        ]
        labels.append(label)  # a partial year's total says which part it covers
        grid.append([*cells, total])
        text += [format_value(c, "pct", lang, decimals=1) for c in (*cells, total) if c is not None]
    names = [*months, total_label]
    if transpose:
        grid = [list(col) for col in zip(*grid, strict=True)]
        return names, labels, grid, [*labels, *names, *text]
    return labels, names, grid, [*names, *labels, *text]


def _yearly_items(sheet: FactSheet, lang: str) -> tuple[list[tuple[str, float]], list[str]]:
    items = [(label, value) for _, label, value in _yearly(sheet, lang)]
    text = [f"{lab} {format_value(v, 'pct', lang, decimals=1, signed=True)}" for lab, v in items]
    return items, text


def _index_line_args(dataset: MarketDataset, sheet: FactSheet, lang: str):  # type: ignore[no-untyped-def]
    from vietquant.studio.formats import Annotation

    index = sheet.value("index")
    series = _series(dataset, index, sheet.as_of)
    n_all = _n_episodes(sheet)
    order = sorted(range(1, n_all + 1), key=lambda n: sheet.value(f"ep{n}_depth"))[:6]
    notes, shade = [], []
    for n in range(1, n_all + 1):
        end = sheet.value(f"ep{n}_recovered") or sheet.as_of
        shade.append((sheet.value(f"ep{n}_peak"), end))
    for n in order:
        notes.append(Annotation(sheet.value(f"ep{n}_trough"), sheet.fmt(f"ep{n}_depth", lang)))
    text = [sheet.fmt(f"ep{n}_depth", lang) for n in order]
    return {index: series}, index, notes, shade, text


def history_charts(
    dataset: MarketDataset,
    sheet: FactSheet,
    *,
    brand: str = "VietQuant",
    langs: Sequence[str] = ("vi", "en"),
) -> dict[str, bytes]:
    """X charts (1600x900, via :mod:`vietquant.studio.formats`) named ``<base>.<lang>``.

    Raises ``ImportError`` (naming the ``studio`` extra) when matplotlib is missing.
    """
    from vietquant.studio import formats

    out: dict[str, bytes] = {}
    for lang in langs:
        _check_lang(lang)
        has_ep = sheet.value("ep_count") > 0
        if has_ep:
            columns, rows, hi, _ = _episode_table(sheet, lang)
            out[f"drawdowns.{lang}"] = formats.table_card(
                _frame(sheet, lang, brand, **_titles(sheet, lang, "drawdowns")),
                columns,
                rows,
                highlight_rows=hi,
            )
        series, name, notes, shade, _ = _index_line_args(dataset, sheet, lang)
        out[f"index.{lang}"] = formats.annotated_line(
            _frame(sheet, lang, brand, **_titles(sheet, lang, "index")),
            series,
            highlight=name,
            annotations=notes,
            shade=shade,
        )
        columns, rows, _ = _moves_table(sheet, lang)
        out[f"big_moves.{lang}"] = formats.table_card(
            _frame(sheet, lang, brand, **_titles(sheet, lang, "big_moves")), columns, rows
        )
        if _has(sheet, "months_n"):
            labels, cols, values, _ = _quilt_data(sheet, lang)
            out[f"quilt.{lang}"] = formats.quilt(
                _frame(sheet, lang, brand, **_titles(sheet, lang, "quilt")),
                labels,
                cols,
                values,
                decimals=1,
            )
        if _has(sheet, "best_year_label"):
            items, _ = _yearly_items(sheet, lang)
            out[f"yearly.{lang}"] = formats.ranked_bars(
                _frame(sheet, lang, brand, **_titles(sheet, lang, "yearly")),
                items,
                decimals=1,
            )
    return out


# --------------------------------------------------------------------------- carousel

_TAGS = {
    "vi": ("#chungkhoan", "#lichsu", "#dulieu"),
    "en": ("#stocks", "#vietnam", "#data"),
}
_CLOSING = {
    "vi": (
        "{index}: {sessions} phiên từ {first_date} đến {last_date}",
        "Chỉ dùng giá đóng cửa; đợt giảm tính từ {threshold} trở lên",
        "Phiên hồi phục tính từ đáy về lại đỉnh cũ",
        "Bối cảnh lịch sử, không phải dự báo",
    ),
    "en": (
        "{index}: {sessions} sessions from {first_date} to {last_date}",
        "Closes only; drawdowns of {threshold} or more",
        "Recovery counts sessions from the trough back to the old peak",
        "Historical context, not a forecast",
    ),
}
_COVER_CAPTION = {
    "vi": "so với đỉnh ngày {peak_date}",
    "en": "from the peak of {peak_date}",
}


def history_carousel(
    dataset: MarketDataset,
    sheet: FactSheet,
    lang: str,
    *,
    brand: str = "VietQuant",
) -> Carousel:
    """TikTok carousel (1080x1920 JPEG slides) with a gated caption for ``lang``.

    Raises ``ImportError`` (naming the ``studio`` extra) when matplotlib is missing.
    """
    from vietquant.studio import formats
    from vietquant.studio.carousel import Carousel, Slide, finalize_caption

    _check_lang(lang)
    story = formats.STORY

    def joined(*parts: str) -> str:
        return "\n".join(p for p in parts if p)

    plan: list[tuple[str, dict[str, str], object, str]] = []
    base = {"kicker": _KICKER[lang].format(index=sheet.value("index"))}
    cover_kw = {**_titles(sheet, lang, "cover"), "subtitle": "", "note": ""}
    big = sheet.fmt("dd_current", lang)
    caption = render(_COVER_CAPTION[lang], sheet, lang)
    tone = "down" if sheet.value("dd_current") < 0 else "neutral"
    plan.append(
        (
            "cover",
            cover_kw,
            lambda fr: formats.cover(
                fr, big=big, big_caption=caption, tone=tone, canvas=story, fmt="jpeg"
            ),
            joined(big, caption),
        )
    )
    series, name, notes, shade, ann_text = _index_line_args(dataset, sheet, lang)
    plan.append(
        (
            "index",
            _titles(sheet, lang, "index"),
            lambda fr: formats.annotated_line(
                fr, series, highlight=name, annotations=notes, shade=shade, canvas=story, fmt="jpeg"
            ),
            joined(*ann_text),
        )
    )
    if sheet.value("ep_count") > 0:
        columns, rows, hi, text = _episode_table(sheet, lang, limit=8, compact=True)
        plan.append(
            (
                "drawdowns",
                _titles(sheet, lang, "drawdowns"),
                lambda fr: formats.table_card(
                    fr, columns, rows, highlight_rows=hi, canvas=story, fmt="jpeg"
                ),
                joined(*text),
            )
        )
    mcolumns, mrows, mtext = _moves_table(sheet, lang)
    plan.append(
        (
            "moves",
            _titles(sheet, lang, "big_moves"),
            lambda fr: formats.table_card(fr, mcolumns, mrows, canvas=story, fmt="jpeg"),
            joined(*mtext),
        )
    )
    if _has(sheet, "months_n"):
        labels, cols, values, qtext = _quilt_data(sheet, lang, years=5, transpose=True)
        plan.append(
            (
                "quilt",
                _titles(sheet, lang, "quilt"),
                lambda fr: formats.quilt(
                    fr, labels, cols, values, decimals=1, canvas=story, fmt="jpeg"
                ),
                joined(*qtext),
            )
        )
    if _has(sheet, "best_year_label"):
        items, ytext = _yearly_items(sheet, lang)
        plan.append(
            (
                "yearly",
                _titles(sheet, lang, "yearly"),
                lambda fr: formats.ranked_bars(fr, items, decimals=1, canvas=story, fmt="jpeg"),
                joined(*ytext),
            )
        )
    lines = [render(line, sheet, lang) for line in _CLOSING[lang]]
    plan.append(
        (
            "closing",
            {
                **base,
                "title": "Cách đọc" if lang == "vi" else "How to read this",
                "subtitle": "",
                "note": "",
            },
            lambda fr: formats.closing(fr, lines=lines, canvas=story, fmt="jpeg"),
            joined(*lines, DISCLAIMER[lang]),
        )
    )
    total = len(plan)
    out: list[Slide] = []
    for i, (slide_name, kw, draw, extra) in enumerate(plan, 1):
        frame = _frame(
            sheet, lang, brand, page=f"{i}/{total}", **{**kw, "kicker": str(sheet.value("index"))}
        )
        image = draw(frame)  # type: ignore[operator]
        text = joined(frame.kicker, frame.title, frame.subtitle, frame.note, extra)
        out.append(Slide(slide_name, image, text))

    synthetic = sheet.provenance.get("source") == "synthetic"
    prefix = SYNTHETIC_PREFIX[lang] if synthetic else ""
    if sheet.value("ep_count") > 0:
        title = prefix + render(
            "{index}: {ep_count} đợt giảm từ {threshold} trở lên từ {first_date}"
            if lang == "vi"
            else "{index}: drawdowns of {threshold}+ since {first_date}: {ep_count}",
            sheet,
            lang,
        )
    else:
        title = prefix + render(
            "{index}: chưa có đợt giảm từ {threshold} trở lên từ {first_date}"
            if lang == "vi"
            else "{index}: no drawdown of {threshold}+ since {first_date}",
            sheet,
            lang,
        )
    body = [
        render(
            "Hiện {dd_current} so với đỉnh ngày {peak_date}."
            if lang == "vi"
            else "Now {dd_current} from the peak of {peak_date}.",
            sheet,
            lang,
        )
    ]
    if sheet.value("ep_count") > 0:
        body.append(
            render(
                "Đợt sâu nhất {ep_deepest_depth}, đỉnh {ep_deepest_peak}, đáy {ep_deepest_trough}."
                if lang == "vi"
                else "Deepest {ep_deepest_depth}, peak {ep_deepest_peak}, "
                "trough {ep_deepest_trough}.",
                sheet,
                lang,
            )
        )
    body.append(
        render(
            "{up_share} trong {sessions} phiên đóng cửa tăng; giảm mạnh nhất {down1_move}."
            if lang == "vi"
            else "{up_share} of {sessions} sessions closed higher; worst day {down1_move}.",
            sheet,
            lang,
        )
    )
    body.append(_NOTE[lang] + ".")
    if synthetic:
        body.insert(0, SYNTHETIC_PREFIX[lang].strip())
    tags = list(_TAGS[lang])
    index = str(sheet.value("index"))
    if index.isalpha():
        tags.append("#" + index)
    title, description = finalize_caption(title, " ".join(body), lang, sheet, hashtags=tags)
    return Carousel(lang, title, description, tuple(out))


def history_carousels(
    dataset: MarketDataset,
    sheet: FactSheet,
    *,
    brand: str = "VietQuant",
    langs: Sequence[str] = ("vi", "en"),
) -> dict[str, Carousel]:
    return {lang: history_carousel(dataset, sheet, lang, brand=brand) for lang in langs}


# --------------------------------------------------------------------------- report


def build_history_report(
    dataset: MarketDataset,
    out_dir: str | Path,
    *,
    index: str = "VNINDEX",
    as_of: date | None = None,
    threshold: float = 0.10,
    langs: Sequence[str] = ("vi", "en"),
    llm: LLMConfig | None = None,
    brand: str = "VietQuant",
) -> Path:
    """Write the history bundle (threads, articles, X charts, carousels) and return its path.

    Without matplotlib the report is written without images and a note says so.
    """
    sheet = history_facts(dataset, as_of, index=index, threshold=threshold)
    charts: dict[str, bytes] = {}
    carousels: dict[str, Carousel] = {}
    try:
        charts = history_charts(dataset, sheet, brand=brand, langs=tuple(langs))
        carousels = history_carousels(dataset, sheet, brand=brand, langs=tuple(langs))
    except ImportError as exc:
        charts, carousels = {}, {}
        sheet.notes.append(f"Images skipped: {exc}")
    images = sorted({name.split(".")[0] for name in charts})
    threads: dict[str, list[str]] = {}
    for lang in langs:
        draft = history_posts(sheet, lang, images=images)
        if llm is None:
            threads[lang] = finalize_thread(draft, lang, sheet)
        else:
            threads[lang], notes = polish(draft, sheet, lang, llm)
            sheet.notes.extend(f"LLM ({lang}): {note}" for note in notes)
    articles = {lang: history_article(sheet, lang, charts=images) for lang in langs}
    return write_bundle(
        out_dir, sheet, Draft(threads, articles), charts=charts, carousels=carousels
    )


__all__ = [
    "CHART_NAMES",
    "Episode",
    "build_history_report",
    "drawdown_episodes",
    "history_article",
    "history_carousel",
    "history_carousels",
    "history_charts",
    "history_facts",
    "history_posts",
    "monthly_returns",
]
