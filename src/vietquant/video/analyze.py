"""Analysis: turn a brief's series and news into facts, linked news and ranked insights.

:func:`analyze` reads a :class:`~vietquant.video.brief.Brief` and returns an :class:`Analysis`:

* **Facts** (:class:`~vietquant.video.storyboard.Fact`): every number the video may say, with a
  key such as ``vnindex_chg_period`` and a label in the brief's language.  ``pct`` facts hold
  fractions, as in :mod:`vietquant.studio.facts`.  The subject and the benchmark get the full
  set; other series get the core set (last value and date, changes, volatility, drawdown).
* **Series statistics** (``series_stats[series_id]``): last value, change over the whole period
  and over 1 day, 1 week (7 calendar days), 1 month (30 calendar days) and year to date when the
  data reach back that far, maximum drawdown, annualised realised volatility, best and worst day,
  current streak, distance from the period high and low, and the z-score of the last move against
  the preceding (up to 60) daily moves.  Four reserved keys hold cross-series results:
  ``_window`` (the comparison window and the series compared over it), ``_ranking`` (series by
  change over that window), ``_relative`` (subject minus benchmark over it) and ``_correlation``
  (labels and matrix of daily-return correlations).
* **Comparison window**: every comparison of series (subject against benchmark, the ranking,
  the line chart) uses the dates the subject and the benchmark share: from the later first date
  to the earlier last date, each series measured from its last observation on or before the
  start.  A benchmark with fewer than two observations there is not compared, a peer is compared
  only when it covers the whole window, and both cases are named in ``warnings`` with the date
  ranges.  The two volatilities are compared only when the series cover the same dates.
* **News links** (``news_links``): headlines are de-duplicated (token Jaccard >= 0.8, earliest
  kept), sorted by time, and each is linked to the first observation of its series (default: the
  subject) dated on or after its publication date.  The report is *what the series did on that
  observation and how unusual it was*: the move **coincided with** the news.  Nothing here says
  the news caused it; there is no event study, no control for other news and no intraday timing.
  Items with no observation after them are flagged ``no_data_after``.
* **Insights**, ranked by a documented score (see :data:`SCORE_WEIGHTS`) and phrased only with
  fact-formatted numbers.

Conventions: daily returns are simple returns between consecutive observations; volatility
annualises with ``sqrt(252)`` (252 trading days a year, whatever the market's real calendar);
correlations use the dates two series share.  A series whose unit is ``%`` or whose values are
not all positive is analysed in differences instead of returns (changes are then ``pp`` or plain
numbers and drawdown, volatility, best/worst day and ranking are skipped).

Honest limits: these are descriptive statistics of a short window.  A z-score of one day says how
unusual a move was against its recent past, not why it happened.  Thin data (fewer than 30
observations), stale data (last point more than 5 days before ``as_of``), a missing benchmark and
news without data are reported in ``warnings`` and never papered over.
"""

from __future__ import annotations

import math
import re
import statistics
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from vietquant.studio.facts import format_value
from vietquant.video.brief import (
    Brief,
    Series,
    published_date,
    published_datetime,
)
from vietquant.video.storyboard import Fact, VideoError

__all__ = [
    "SCORE_WEIGHTS",
    "TRADING_DAYS",
    "Analysis",
    "Insight",
    "analyze",
]

#: trading days per year used to annualise volatility
TRADING_DAYS = 252
#: the insight score: ``sum(weight * component)``, each component in [0, 1]
SCORE_WEIGHTS = {"magnitude": 0.40, "recency": 0.20, "relevance": 0.25, "novelty": 0.15}
_Z_WINDOW = 60
_Z_MIN = 20
_CORR_MIN_RETURNS = 20
_VOL_MIN_RETURNS = 10
_THIN = 30
_STALE_DAYS = 5
_DUP_JACCARD = 0.8
_MATRIX_MAX = 8


@dataclass(frozen=True)
class Insight:
    """One finding, ready to say: ``text`` uses only the formatted values of ``facts``."""

    id: str
    kind: str
    score: float
    text: str
    facts: tuple[str, ...]
    series: tuple[str, ...] = ()
    news: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "score": self.score,
            "text": self.text,
            "facts": list(self.facts),
            "series": list(self.series),
            "news": list(self.news),
        }


@dataclass(frozen=True)
class Analysis:
    as_of: date
    lang: str
    facts: tuple[Fact, ...]
    insights: tuple[Insight, ...]
    series_stats: Mapping[str, Any]
    news_links: tuple[Mapping[str, Any], ...]
    warnings: tuple[str, ...]

    def fact(self, key: str) -> Fact:
        for item in self.facts:
            if item.key == key:
                return item
        raise VideoError(f"analysis has no fact {key!r}")

    def has(self, key: str) -> bool:
        return any(item.key == key for item in self.facts)

    def fmt(self, key: str, *, signed: bool = False, magnitude: bool = False) -> str:
        """Fact ``key`` formatted in the analysis language (``magnitude`` drops the sign)."""
        item = self.fact(key)
        value = item.value
        if magnitude and isinstance(value, int | float):
            value = abs(value)
        return format_value(value, item.kind, self.lang, decimals=item.decimals, signed=signed)

    def sign(self, key: str) -> int:
        """-1, 0 or 1 for fact ``key`` as displayed (zero when it rounds to zero)."""
        return fact_sign(self.fact(key))

    def move(self, name: str, key: str) -> str:
        """'<name> tăng 1,23%' / '<name> rose 1.23%' for a change fact (unsigned number)."""
        return _phrase(self.lang, self.fact(key), name)

    def delta(self, key: str) -> str:
        """'tăng 1,23%' / 'up 1.23%' for a change fact."""
        return _phrase(self.lang, self.fact(key), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "as_of": self.as_of.isoformat(),
            "lang": self.lang,
            "facts": [
                {
                    "key": f.key,
                    "value": f.value,
                    "kind": f.kind,
                    "label": f.label,
                    "decimals": f.decimals,
                    "source": f.source,
                }
                for f in self.facts
            ],
            "insights": [i.to_dict() for i in self.insights],
            "series_stats": _json(self.series_stats),
            "news_links": [_json(n) for n in self.news_links],
            "warnings": list(self.warnings),
        }


def _json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_json(v) for v in value]
    if isinstance(value, date):
        return value.isoformat()
    return value


# --------------------------------------------------------------------------- series maths


def _mode(series: Series) -> str:
    if series.unit.strip() == "%" or any(v <= 0 for _, v in series.points):
        return "difference"
    return "return"


def _moves(levels: list[float], mode: str) -> list[float]:
    if mode == "return":
        return [levels[i] / levels[i - 1] - 1.0 for i in range(1, len(levels))]
    return [levels[i] - levels[i - 1] for i in range(1, len(levels))]


def _change(new: float, old: float, mode: str) -> float:
    return new / old - 1.0 if mode == "return" else new - old


def _base_index(dates: list[date], target: date) -> int | None:
    """Index of the last observation on or before ``target``; None if data start later."""
    if dates[0] > target:
        return None
    lo, hi = 0, len(dates) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if dates[mid] <= target:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _zscore(moves: list[float], index: int) -> float | None:
    """z of ``moves[index]`` against the up to 60 moves before it (needs at least 20)."""
    prior = moves[max(0, index - _Z_WINDOW) : index]
    if len(prior) < _Z_MIN:
        return None
    spread = statistics.stdev(prior)
    if spread == 0.0:
        return None
    return (moves[index] - statistics.fmean(prior)) / spread


def _series_stats(series: Series) -> dict[str, Any]:
    dates = [d for d, _ in series.points]
    levels = [v for _, v in series.points]
    mode = _mode(series)
    moves = _moves(levels, mode)
    last_date, last = dates[-1], levels[-1]
    stats: dict[str, Any] = {
        "name": series.name,
        "role": series.role,
        "unit": series.unit,
        "mode": mode,
        "n": len(levels),
        "first_date": dates[0].isoformat(),
        "first": levels[0],
        "last_date": last_date.isoformat(),
        "last": last,
        "high": max(levels),
        "low": min(levels),
        "chg_period": _change(last, levels[0], mode),
        "chg_1d": _change(last, levels[-2], mode),
    }
    for key, target in (
        ("chg_1w", last_date - timedelta(days=7)),
        ("chg_1m", last_date - timedelta(days=30)),
        ("chg_ytd", date(last_date.year - 1, 12, 31)),
    ):
        base = _base_index(dates, target)
        stats[key] = None if base is None else _change(last, levels[base], mode)
    stats["zscore"] = _zscore(moves, len(moves) - 1)
    streak = 0
    for move in reversed(moves):
        sign = 1 if move > 0 else -1 if move < 0 else 0
        if sign == 0 or (streak and (sign > 0) != (streak > 0)):
            break
        streak += sign
    stats["streak"] = streak
    stats["dist_high"] = _change(last, stats["high"], mode)
    stats["dist_low"] = _change(last, stats["low"], mode)
    daily_sd = statistics.stdev(moves) if len(moves) >= 2 else None
    stats["daily_sd"] = daily_sd
    stats["vol_annual"] = None
    stats["max_drawdown"] = None
    stats["max_drawdown_date"] = None
    stats["best_day"] = stats["worst_day"] = None
    if mode == "return":
        if daily_sd is not None and len(moves) >= _VOL_MIN_RETURNS:
            stats["vol_annual"] = daily_sd * math.sqrt(TRADING_DAYS)
        peak, worst, trough = levels[0], 0.0, dates[0]
        for d, v in series.points:
            peak = max(peak, v)
            if v / peak - 1.0 < worst:
                worst, trough = v / peak - 1.0, d
        stats["max_drawdown"] = worst
        stats["max_drawdown_date"] = trough.isoformat()
        best = max(range(len(moves)), key=lambda i: (moves[i], -i))
        worse = min(range(len(moves)), key=lambda i: (moves[i], i))
        stats["best_day"] = {"date": dates[best + 1].isoformat(), "move": moves[best]}
        stats["worst_day"] = {"date": dates[worse + 1].isoformat(), "move": moves[worse]}
    return stats


def _aligned_moves(a: Series, b: Series) -> tuple[list[date], list[float], list[float]]:
    """Returns of both series between consecutive dates that they share."""
    da, db = dict(a.points), dict(b.points)
    common = sorted(set(da) & set(db))
    ra = [da[common[i]] / da[common[i - 1]] - 1.0 for i in range(1, len(common))]
    rb = [db[common[i]] / db[common[i - 1]] - 1.0 for i in range(1, len(common))]
    return common[1:], ra, rb


def _span(series: Series) -> str:
    return f"{series.points[0][0].isoformat()} to {series.points[-1][0].isoformat()}"


def _inside(series: Series, start: date, end: date) -> int:
    return sum(1 for day, _ in series.points if start <= day <= end)


def _compare_window(
    subject: Series, benchmark: Series | None, peers: list[Series], warnings: list[str]
) -> tuple[date, date, list[Series]]:
    """``(start, end, compared)``: the dates every comparison uses and the series compared.

    The window is the overlap of the subject and the benchmark.  A benchmark with fewer than two
    observations in that overlap (or the subject with fewer) is not compared; a peer is compared
    only when it covers the whole window.  A compared series whose own dates differ from the
    window, and every series left out, is named in ``warnings`` with both date ranges.
    """
    start, end = subject.points[0][0], subject.points[-1][0]
    compared = [subject]
    if benchmark is not None:
        lo = max(start, benchmark.points[0][0])
        hi = min(end, benchmark.points[-1][0])
        both = (
            f"subject {subject.id!r} covers {_span(subject)} and benchmark {benchmark.id!r} "
            f"{_span(benchmark)}"
        )
        if _inside(subject, lo, hi) >= 2 and _inside(benchmark, lo, hi) >= 2:
            if _span(benchmark) != _span(subject):
                warnings.append(
                    f"{both}: they are compared from {lo.isoformat()} to {hi.isoformat()} only"
                )
            start, end = lo, hi
            compared.append(benchmark)
        else:
            warnings.append(
                f"{both}: they share fewer than two observations, so they are not compared"
            )
    window = f"{start.isoformat()} to {end.isoformat()}"
    for peer in peers:
        first, last = peer.points[0][0], peer.points[-1][0]
        if first <= start and last >= end and _inside(peer, start, end) >= 2:
            if (first, last) != (start, end):
                warnings.append(f"series {peer.id!r} covers {_span(peer)}: compared on {window}")
            compared.append(peer)
        else:
            warnings.append(
                f"series {peer.id!r} covers {_span(peer)}, not all of {window}: it is left out "
                "of the comparisons"
            )
    return start, end, compared


def _change_over(series: Series, mode: str, start: date, end: date) -> float:
    """Change from the last observation on or before ``start`` to the last on or before ``end``."""
    dates = [d for d, _ in series.points]
    first = _base_index(dates, start)
    last = _base_index(dates, end)
    assert first is not None and last is not None  # the window lies inside the series
    return _change(series.points[last][1], series.points[first][1], mode)


def _correlation(a: Series, b: Series) -> float | None:
    if _mode(a) != "return" or _mode(b) != "return":
        return None
    _, ra, rb = _aligned_moves(a, b)
    if len(ra) < _CORR_MIN_RETURNS:
        return None
    try:
        return statistics.correlation(ra, rb)
    except statistics.StatisticsError:
        return None  # a constant series has no correlation


# --------------------------------------------------------------------------- language


_LABELS: dict[str, dict[str, str]] = {
    "vi": {
        "last": "{n}: mức cuối kỳ",
        "last_date": "{n}: ngày dữ liệu cuối",
        "obs": "{n}: số phiên có dữ liệu",
        "chg_period": "{n}: thay đổi cả giai đoạn",
        "chg_1d": "{n}: thay đổi một phiên",
        "chg_1w": "{n}: thay đổi một tuần",
        "chg_1m": "{n}: thay đổi một tháng",
        "chg_ytd": "{n}: thay đổi từ đầu năm",
        "vol": "{n}: biến động quy năm",
        "maxdd": "{n}: mức sụt giảm tối đa từ đỉnh",
        "maxdd_date": "{n}: ngày chạm đáy sụt giảm",
        "best_day": "{n}: phiên tăng mạnh nhất",
        "best_day_date": "{n}: ngày phiên tăng mạnh nhất",
        "worst_day": "{n}: phiên giảm mạnh nhất",
        "worst_day_date": "{n}: ngày phiên giảm mạnh nhất",
        "streak": "{n}: chuỗi phiên cùng chiều",
        "dist_high": "{n}: khoảng cách tới đỉnh kỳ",
        "dist_low": "{n}: khoảng cách tới đáy kỳ",
        "zscore": "{n}: độ lệch chuẩn của phiên cuối",
        "high": "{n}: đỉnh kỳ",
        "low": "{n}: đáy kỳ",
        "rank": "{n}: thứ hạng theo thay đổi trong giai đoạn so sánh",
        "chg_cmp": "{n}: thay đổi trong giai đoạn so sánh",
        "rel": "{n} so với {m}: chênh lệch trong giai đoạn so sánh",
        "first": "{n}: ngày đầu của dữ liệu",
        "cmp_start": "Ngày đầu giai đoạn so sánh",
        "cmp_end": "Ngày cuối giai đoạn so sánh",
        "corr": "Tương quan lợi suất ngày: {n} và {m}",
        "start": "Ngày đầu giai đoạn",
        "end": "Ngày cuối giai đoạn",
        "news_date": "Tin {n}: ngày xuất bản",
        "news_move": "Tin {n}: biến động cùng ngày",
        "news_z": "Tin {n}: độ lệch chuẩn của biến động cùng ngày",
    },
    "en": {
        "last": "{n}: latest value",
        "last_date": "{n}: date of last data",
        "obs": "{n}: observations",
        "chg_period": "{n}: change over the period",
        "chg_1d": "{n}: one-day change",
        "chg_1w": "{n}: one-week change",
        "chg_1m": "{n}: one-month change",
        "chg_ytd": "{n}: year-to-date change",
        "vol": "{n}: annualised volatility",
        "maxdd": "{n}: maximum drawdown",
        "maxdd_date": "{n}: date of the drawdown low",
        "best_day": "{n}: best day",
        "best_day_date": "{n}: date of best day",
        "worst_day": "{n}: worst day",
        "worst_day_date": "{n}: date of worst day",
        "streak": "{n}: current streak",
        "dist_high": "{n}: distance from period high",
        "dist_low": "{n}: distance from period low",
        "zscore": "{n}: z-score of the last move",
        "high": "{n}: period high",
        "low": "{n}: period low",
        "rank": "{n}: rank by change over the comparison window",
        "chg_cmp": "{n}: change over the comparison window",
        "rel": "{n} vs {m}: difference over the comparison window",
        "first": "{n}: first date of the data",
        "cmp_start": "First date of the comparison window",
        "cmp_end": "Last date of the comparison window",
        "corr": "Daily-return correlation: {n} and {m}",
        "start": "First date of the period",
        "end": "Last date of the period",
        "news_date": "News {n}: publication date",
        "news_move": "News {n}: move on the day",
        "news_z": "News {n}: z-score of the move on the day",
    },
}


class _Facts:
    """Ordered fact collector that formats values the way the storyboard will."""

    def __init__(self, lang: str) -> None:
        self.lang = lang
        self.items: dict[str, Fact] = {}

    def add(
        self, key: str, value: Any, kind: str, label: str, *, decimals: int = 2, source: str = ""
    ) -> bool:
        if value is None or key in self.items:
            return False
        if isinstance(value, float):
            value = round(value, 8)
        self.items[key] = Fact(key, value, kind, label, decimals, source)
        return True

    def has(self, key: str) -> bool:
        return key in self.items

    def fmt(self, key: str, *, magnitude: bool = False, signed: bool = False) -> str:
        item = self.items[key]
        value = item.value
        if magnitude and isinstance(value, int | float):
            value = abs(value)
        return format_value(value, item.kind, self.lang, decimals=item.decimals, signed=signed)

    def sign(self, key: str) -> int:
        return fact_sign(self.items[key])


_UP = {"vi": "tăng", "en": "rose"}
_DOWN = {"vi": "giảm", "en": "fell"}
_FLAT = {"vi": "gần như đi ngang", "en": "was roughly flat"}


def fact_sign(item: Fact) -> int:
    """-1, 0 or 1 for a numeric fact *as displayed* (a value that rounds to zero is 0)."""
    value = float(item.value)  # type: ignore[arg-type]
    scale = 100.0 if item.kind == "pct" else 1.0
    if round(abs(value) * scale, item.decimals) == 0:
        return 0
    return 1 if value > 0 else -1


def _phrase(lang: str, item: Fact, name: str | None) -> str:
    """'<name> tăng 1,23%' / '<name> rose 1.23%'; without a name 'tăng 1,23%' / 'up 1.23%'.

    Flat when the value displays as zero.  The number is the fact's unsigned display form.
    """
    sign = fact_sign(item)
    shown = format_value(abs(float(item.value)), item.kind, lang, decimals=item.decimals)  # type: ignore[arg-type]
    if name is None:
        if lang == "vi":
            word = "tăng" if sign > 0 else "giảm" if sign < 0 else "đi ngang"
        else:
            word = "up" if sign > 0 else "down" if sign < 0 else "flat"
        return word if sign == 0 else f"{word} {shown}"
    if sign == 0:
        return f"{name} {_FLAT[lang]}"
    return f"{name} {_UP[lang] if sign > 0 else _DOWN[lang]} {shown}"


def _delta_phrase(facts: _Facts, key: str) -> str:
    return _phrase(facts.lang, facts.items[key], None)


def _move_phrase(facts: _Facts, name: str, key: str) -> str:
    return _phrase(facts.lang, facts.items[key], name)


# --------------------------------------------------------------------------- news


def _tokens(text: str) -> frozenset[str]:
    folded = unicodedata.normalize("NFC", text).casefold()
    return frozenset(re.findall(r"\w+", folded))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _link_news(
    brief: Brief, stats: dict[str, dict[str, Any]], warnings: list[str]
) -> list[dict[str, Any]]:
    by_id = {s.id: s for s in brief.series}
    subject = brief.subject()
    ordered = sorted(brief.news, key=lambda n: (published_datetime(n.published), n.id))
    kept: list[tuple[Any, frozenset[str], list[str]]] = []
    for item in ordered:
        tokens = _tokens(item.headline)
        for other, other_tokens, dupes in kept:
            if _jaccard(tokens, other_tokens) >= _DUP_JACCARD:
                dupes.append(item.id)
                warnings.append(
                    f"news {item.id!r} duplicates {other.id!r} (headline overlap >= "
                    f"{_DUP_JACCARD:g}); only {other.id!r} is used"
                )
                break
        else:
            kept.append((item, tokens, []))
    links: list[dict[str, Any]] = []
    for item, _, dupes in kept:
        series = by_id[item.series[0]] if item.series else subject
        dates = [d for d, _ in series.points]
        levels = [v for _, v in series.points]
        mode = stats[series.id]["mode"]
        moves = _moves(levels, mode)
        day = published_date(item.published)
        index = next((i for i, d in enumerate(dates) if d >= day), None)
        link: dict[str, Any] = {
            "news_id": item.id,
            "headline": item.headline,
            "source": item.source,
            "published": item.published,
            "date": day.isoformat(),
            "series": series.id,
            "series_name": series.name,
            "mode": mode,
            "obs_date": None,
            "gap_days": None,
            "move": None,
            "z": None,
            "status": "linked",
            "duplicates": dupes,
        }
        if index is None:
            link["status"] = "no_data_after"
            warnings.append(
                f"news {item.id!r} ({day.isoformat()}): no observation of {series.id!r} on or "
                "after its date; no move is reported"
            )
        elif index == 0:
            link["status"] = "no_baseline"
            link["obs_date"] = dates[0].isoformat()
            warnings.append(
                f"news {item.id!r} ({day.isoformat()}): it falls on or before the first "
                f"observation of {series.id!r}, so there is no previous level to compare"
            )
        else:
            gap = (dates[index] - day).days
            link["obs_date"] = dates[index].isoformat()
            link["gap_days"] = gap
            link["move"] = moves[index - 1]
            link["z"] = _zscore(moves, index - 1)
            if gap > 4:
                warnings.append(
                    f"news {item.id!r}: the next observation of {series.id!r} is {gap} days "
                    "after publication, so the move is weakly related to it"
                )
        links.append(link)
    return links


# --------------------------------------------------------------------------- analysis


def _core_and_full(
    facts: _Facts, series: Series, stats: dict[str, Any], full: bool, lang: str
) -> None:
    lab = _LABELS[lang]
    n, sid, src = series.name, series.id, series.source
    mode = stats["mode"]
    change_kind = "pct" if mode == "return" else ("pp" if series.unit.strip() == "%" else "number")
    facts.add(f"{sid}_last", stats["last"], "number", lab["last"].format(n=n), source=src)
    facts.add(
        f"{sid}_last_date",
        stats["last_date"],
        "date",
        lab["last_date"].format(n=n),
        source=src,
    )
    facts.add(f"{sid}_obs", stats["n"], "int", lab["obs"].format(n=n), source=src)
    for suffix in ("chg_period", "chg_1d", "chg_1w", "chg_1m", "chg_ytd"):
        facts.add(
            f"{sid}_{suffix}",
            stats[suffix],
            change_kind,
            lab[suffix].format(n=n),
            source=src,
        )
    facts.add(f"{sid}_vol", stats["vol_annual"], "pct", lab["vol"].format(n=n), source=src)
    facts.add(f"{sid}_maxdd", stats["max_drawdown"], "pct", lab["maxdd"].format(n=n), source=src)
    facts.add(
        f"{sid}_maxdd_date",
        stats["max_drawdown_date"],
        "date",
        lab["maxdd_date"].format(n=n),
        source=src,
    )
    if not full:
        return
    for which in ("best_day", "worst_day"):
        entry = stats[which]
        if entry:
            facts.add(f"{sid}_{which}", entry["move"], "pct", lab[which].format(n=n), source=src)
            facts.add(
                f"{sid}_{which}_date",
                entry["date"],
                "date",
                lab[f"{which}_date"].format(n=n),
                source=src,
            )
    facts.add(f"{sid}_streak", stats["streak"], "int", lab["streak"].format(n=n), source=src)
    facts.add(f"{sid}_dist_high", stats["dist_high"], change_kind, lab["dist_high"].format(n=n))
    facts.add(f"{sid}_dist_low", stats["dist_low"], change_kind, lab["dist_low"].format(n=n))
    facts.add(f"{sid}_zscore", stats["zscore"], "number", lab["zscore"].format(n=n))
    facts.add(f"{sid}_high", stats["high"], "number", lab["high"].format(n=n), source=src)
    facts.add(f"{sid}_low", stats["low"], "number", lab["low"].format(n=n), source=src)


@dataclass
class _Candidate:
    kind: str
    key: str
    z: float
    event: date | None
    series: tuple[str, ...]
    news: tuple[str, ...]
    facts: tuple[str, ...]
    text: str
    relevance_ids: tuple[str, ...]


def analyze(brief: Brief) -> Analysis:
    """Analyse ``brief``; deterministic, no I/O."""
    lang = brief.lang
    lab = _LABELS[lang]
    warnings: list[str] = []
    subject = brief.subject()
    benchmark = brief.benchmark()
    names = {s.id: s.name for s in brief.series}
    roles = {s.id: s.role for s in brief.series}
    stats: dict[str, dict[str, Any]] = {s.id: _series_stats(s) for s in brief.series}
    facts = _Facts(lang)

    for s in brief.series:
        st = stats[s.id]
        if st["n"] < _THIN:
            warnings.append(
                f"series {s.id!r} has only {st['n']} observations: volatility needs "
                f"{_VOL_MIN_RETURNS + 1}, the z-score {_Z_MIN + 1} and correlation "
                f"{_CORR_MIN_RETURNS + 1}"
            )
        lag = (brief.as_of - date.fromisoformat(st["last_date"])).days
        if lag > _STALE_DAYS:
            warnings.append(
                f"series {s.id!r} is stale: last observation {st['last_date']} is {lag} days "
                f"before as_of {brief.as_of.isoformat()}"
            )
        if st["mode"] == "difference":
            warnings.append(
                f"series {s.id!r} is analysed in differences (unit '%' or non-positive values): "
                "no volatility, drawdown, best/worst day or ranking"
            )
        _core_and_full(facts, s, st, s.role in ("subject", "benchmark"), lang)
    if benchmark is None:
        warnings.append("no series has role 'benchmark': relative-performance insights are skipped")
    if not brief.news:
        warnings.append("the brief has no news items: the video will have no news scene")

    sub_stats = stats[subject.id]
    facts.add("period_start", sub_stats["first_date"], "date", lab["start"])
    facts.add("period_end", sub_stats["last_date"], "date", lab["end"])
    for s in brief.series:
        if stats[s.id]["first_date"] != sub_stats["first_date"]:
            first = stats[s.id]["first_date"]
            facts.add(f"{s.id}_first_date", first, "date", lab["first"].format(n=s.name))

    # ---- cross-series: every comparison uses one window of dates
    others = [s for s in brief.series if s.role == "peer"]
    start, end, compared = _compare_window(subject, benchmark, others, warnings)
    facts.add("cmp_start", start.isoformat(), "date", lab["cmp_start"])
    facts.add("cmp_end", end.isoformat(), "date", lab["cmp_end"])
    chg_cmp: dict[str, float] = {}
    for s in compared:
        mode = stats[s.id]["mode"]
        chg_cmp[s.id] = _change_over(s, mode, start, end)
        kind = "pct" if mode == "return" else ("pp" if s.unit.strip() == "%" else "number")
        facts.add(f"{s.id}_chg_cmp", chg_cmp[s.id], kind, lab["chg_cmp"].format(n=s.name))
    ranking = sorted(
        (s for s in compared if stats[s.id]["mode"] == "return"),
        key=lambda s: (-chg_cmp[s.id], s.id),
    )
    for rank, s in enumerate(ranking, 1):
        facts.add(f"{s.id}_rank", rank, "int", lab["rank"].format(n=s.name))
    relative: dict[str, Any] | None = None
    rel_z = 1.0
    if (
        benchmark in compared
        and sub_stats["mode"] == "return"
        and stats[benchmark.id]["mode"] == "return"
    ):
        diff = chg_cmp[subject.id] - chg_cmp[benchmark.id]
        key = f"{subject.id}_vs_{benchmark.id}_rel"
        facts.add(key, diff * 100.0, "pp", lab["rel"].format(n=subject.name, m=benchmark.name))
        relative = {"subject": subject.id, "benchmark": benchmark.id, "difference": diff}
        _, rs, rb = _aligned_moves(subject, benchmark)
        if len(rs) >= _CORR_MIN_RETURNS:
            deltas = [x - y for x, y in zip(rs, rb, strict=True)]
            spread = statistics.stdev(deltas)
            if spread > 0:
                rel_z = abs(sum(deltas)) / (spread * math.sqrt(len(deltas)))
    corr_labels = [s.id for s in sorted(brief.series, key=lambda s: _role_order(s.role))][
        :_MATRIX_MAX
    ]
    by_id = {s.id: s for s in brief.series}
    matrix: list[list[float | None]] = []
    for a in corr_labels:
        row: list[float | None] = []
        for b in corr_labels:
            row.append(1.0 if a == b else _correlation(by_id[a], by_id[b]))
        matrix.append(row)
    corr_with_subject: dict[str, float] = {}
    for other in brief.series:
        if other.id == subject.id:
            continue
        value = _correlation(subject, other)
        if value is None:
            if len(subject.points) >= 2 and len(other.points) >= 2:
                warnings.append(
                    f"correlation of {subject.id!r} and {other.id!r} skipped: fewer than "
                    f"{_CORR_MIN_RETURNS} overlapping daily returns or a constant series"
                )
            continue
        corr_with_subject[other.id] = value
        facts.add(
            f"corr_{subject.id}_{other.id}",
            value,
            "ratio",
            lab["corr"].format(n=subject.name, m=other.name),
        )

    # ---- news
    links = _link_news(brief, stats, warnings)
    for link in links:
        nid = link["news_id"]
        facts.add(
            f"news_{nid}_date",
            link["date"],
            "date",
            lab["news_date"].format(n=nid),
            source=link["source"],
        )
        kind = "pct" if link["mode"] == "return" else "number"
        facts.add(
            f"news_{nid}_move",
            link["move"],
            kind,
            lab["news_move"].format(n=nid),
            source=by_id[link["series"]].source,
        )
        facts.add(f"news_{nid}_z", link["z"], "number", lab["news_z"].format(n=nid))

    candidates = _candidates(
        brief, stats, facts, names, ranking, chg_cmp, relative, rel_z, corr_with_subject, links
    )
    insights = _rank(candidates, roles, subject.id, brief.as_of)

    series_stats: dict[str, Any] = {sid: _round_stats(st) for sid, st in stats.items()}
    series_stats["_ranking"] = [
        {"id": s.id, "name": s.name, "chg_cmp": round(chg_cmp[s.id], 8)} for s in ranking
    ]
    series_stats["_window"] = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "series": [s.id for s in compared],
    }
    series_stats["_relative"] = relative
    series_stats["_correlation"] = {
        "labels": corr_labels,
        "names": [names[i] for i in corr_labels],
        "matrix": [[None if v is None else round(v, 6) for v in row] for row in matrix],
    }
    return Analysis(
        as_of=brief.as_of,
        lang=lang,
        facts=tuple(facts.items.values()),
        insights=tuple(insights),
        series_stats=series_stats,
        news_links=tuple(links),
        warnings=tuple(warnings),
    )


def _role_order(role: str) -> int:
    return {"subject": 0, "benchmark": 1, "peer": 2}[role]


def _round_stats(stats: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in stats.items():
        if isinstance(value, float):
            out[key] = round(value, 8)
        elif isinstance(value, dict):
            out[key] = {k: round(v, 8) if isinstance(v, float) else v for k, v in value.items()}
        else:
            out[key] = value
    return out


# --------------------------------------------------------------------------- insights


def _candidates(
    brief: Brief,
    stats: dict[str, dict[str, Any]],
    facts: _Facts,
    names: dict[str, str],
    ranking: list[Series],
    chg_cmp: dict[str, float],
    relative: dict[str, Any] | None,
    rel_z: float,
    corr: dict[str, float],
    links: list[dict[str, Any]],
) -> list[_Candidate]:
    lang = brief.lang
    vi = lang == "vi"
    subject = brief.subject()
    benchmark = brief.benchmark()
    out: list[_Candidate] = []
    f = facts.fmt

    def drift_z(st: dict[str, Any], value: float) -> float:
        sd = st["daily_sd"]
        if not sd:
            return 1.0
        return abs(value) / (sd * math.sqrt(max(st["n"] - 1, 1)))

    # period move
    for s in (subject, benchmark):
        if s is None:
            continue
        st, sid = stats[s.id], s.id
        key = f"{sid}_chg_period"
        move = _move_phrase(facts, s.name, key)
        if sid == subject.id:
            start, end = f("period_start"), f("period_end")
            text = (
                f"{move} trong cả giai đoạn, từ {start} đến {end}."
                if vi
                else f"{move} over the period, from {start} to {end}."
            )
            used = [key, "period_start", "period_end"]
        elif facts.has(f"{sid}_first_date"):  # its own dates differ from the subject's
            first, last = f(f"{sid}_first_date"), f(f"{sid}_last_date")
            text = (
                f"{move} trong giai đoạn dữ liệu của mình, từ {first} đến {last}."
                if vi
                else f"{move} over its own data, from {first} to {last}."
            )
            used = [key, f"{sid}_first_date", f"{sid}_last_date"]
        else:
            last = f(f"{sid}_last_date")
            text = (
                f"{move} trong cả giai đoạn, theo dữ liệu đến {last}."
                if vi
                else f"{move} over the period, with data to {last}."
            )
            used = [key, f"{sid}_last_date"]
        out.append(
            _Candidate(
                "period_move",
                sid,
                drift_z(st, st["chg_period"]),
                None,
                (sid,),
                (),
                tuple(used),
                text,
                (sid,),
            )
        )

    # last-move outlier, streak, extremes, drawdown, volatility per subject/benchmark
    for s in (subject, benchmark):
        if s is None:
            continue
        st, sid = stats[s.id], s.id
        z = st["zscore"]
        last_date = date.fromisoformat(st["last_date"])
        if z is not None and abs(z) >= 1.5 and facts.has(f"{sid}_zscore"):
            move = _move_phrase(facts, s.name, f"{sid}_chg_1d")
            zmag = f(f"{sid}_zscore", magnitude=True)
            text = (
                f"Phiên gần nhất, {move}, lệch {zmag} độ lệch chuẩn so với các phiên trước đó."
                if vi
                else f"On the latest day, {move}, {zmag} standard deviations from the "
                "preceding days."
            )
            out.append(
                _Candidate(
                    "outlier_move",
                    sid,
                    abs(z),
                    last_date,
                    (sid,),
                    (),
                    (f"{sid}_chg_1d", f"{sid}_zscore"),
                    text,
                    (sid,),
                )
            )
        streak = st["streak"]
        if abs(streak) >= 3 and facts.has(f"{sid}_streak"):
            n = f(f"{sid}_streak", magnitude=True)
            if vi:
                word = "tăng" if streak > 0 else "giảm"
                text = f"{s.name} có {n} phiên {word} liên tiếp tính đến {f(f'{sid}_last_date')}."
            else:
                word = "up" if streak > 0 else "down"
                text = (
                    f"{s.name} has closed {word} for {n} sessions in a row as of "
                    f"{f(f'{sid}_last_date')}."
                )
            out.append(
                _Candidate(
                    "streak",
                    sid,
                    abs(streak) / 2.0,
                    last_date,
                    (sid,),
                    (),
                    (f"{sid}_streak", f"{sid}_last_date"),
                    text,
                    (sid,),
                )
            )
        if st["mode"] == "return":
            near_high = abs(st["dist_high"]) <= 0.01
            near_low = abs(st["dist_low"]) <= 0.01
            if near_high or near_low:
                key = f"{sid}_dist_high" if near_high else f"{sid}_dist_low"
                if vi:
                    text = (
                        f"{s.name} đang ở sát {'đỉnh' if near_high else 'đáy'} của giai đoạn, "
                        f"cách {f(key, magnitude=True)}."
                    )
                else:
                    text = (
                        f"{s.name} is close to its period {'high' if near_high else 'low'}, "
                        f"{f(key, magnitude=True)} away."
                    )
                out.append(
                    _Candidate("extreme", sid, 2.0, last_date, (sid,), (), (key,), text, (sid,))
                )
            dd = st["max_drawdown"]
            if dd is not None and dd <= -0.02 and facts.has(f"{sid}_maxdd"):
                low = date.fromisoformat(st["max_drawdown_date"])
                if vi:
                    text = (
                        f"Mức sụt giảm sâu nhất từ đỉnh của {s.name} là "
                        f"{f(f'{sid}_maxdd', magnitude=True)}, chạm đáy ngày "
                        f"{f(f'{sid}_maxdd_date')}."
                    )
                else:
                    text = (
                        f"The deepest fall from a peak for {s.name} was "
                        f"{f(f'{sid}_maxdd', magnitude=True)}, bottoming on "
                        f"{f(f'{sid}_maxdd_date')}."
                    )
                out.append(
                    _Candidate(
                        "drawdown",
                        sid,
                        drift_z(st, dd),
                        low,
                        (sid,),
                        (),
                        (f"{sid}_maxdd", f"{sid}_maxdd_date"),
                        text,
                        (sid,),
                    )
                )
    st_s = stats[subject.id]
    sid = subject.id
    if st_s["vol_annual"] is not None and facts.has(f"{sid}_vol"):
        ratio_z = 1.0
        text = (
            f"Biến động quy năm của {subject.name} là {f(f'{sid}_vol')}, tính trên "
            f"{f(f'{sid}_obs')} phiên."
            if vi
            else f"Annualised volatility of {subject.name} is {f(f'{sid}_vol')}, measured over "
            f"{f(f'{sid}_obs')} sessions."
        )
        used = [f"{sid}_vol", f"{sid}_obs"]
        if (
            benchmark is not None
            and facts.has(f"{benchmark.id}_vol")
            and _span(benchmark) == _span(subject)  # the two volatilities cover the same dates
        ):
            bid = benchmark.id
            ratio = st_s["vol_annual"] / stats[bid]["vol_annual"]
            ratio_z = abs(math.log(ratio)) * 3.0
            rel = (
                ("gần bằng" if vi else "about the same as")
                if abs(ratio - 1) < 0.05
                else ("cao hơn" if vi else "higher than")
                if ratio > 1
                else ("thấp hơn" if vi else "lower than")
            )
            text = (
                f"Biến động quy năm của {subject.name} là {f(f'{sid}_vol')}, {rel} "
                f"{benchmark.name} ({f(f'{bid}_vol')})."
                if vi
                else f"Annualised volatility of {subject.name} is {f(f'{sid}_vol')}, {rel} "
                f"{benchmark.name} ({f(f'{bid}_vol')})."
            )
            used.append(f"{bid}_vol")
        out.append(
            _Candidate("volatility", sid, ratio_z, None, (sid,), (), tuple(used), text, (sid,))
        )

    # relative performance
    if relative is not None and benchmark is not None:
        bid = benchmark.id
        key = f"{sid}_vs_{bid}_rel"
        sign = facts.sign(key)
        if vi:
            verb = "vượt" if sign > 0 else "kém" if sign < 0 else "ngang với"
            lead = (
                f"{subject.name} {verb} {benchmark.name} {f(key, magnitude=True)}"
                if sign
                else f"{subject.name} {verb} {benchmark.name}"
            )
            text = (
                f"{lead}: {_move_phrase(facts, subject.name, f'{sid}_chg_cmp')}, "
                f"còn {_move_phrase(facts, benchmark.name, f'{bid}_chg_cmp')}."
            )
        else:
            verb = "outperformed" if sign > 0 else "lagged" if sign < 0 else "matched"
            lead = (
                f"{subject.name} {verb} {benchmark.name} by {f(key, magnitude=True)}"
                if sign
                else f"{subject.name} {verb} {benchmark.name}"
            )
            text = (
                f"{lead}: {_move_phrase(facts, subject.name, f'{sid}_chg_cmp')}, while "
                f"{_move_phrase(facts, benchmark.name, f'{bid}_chg_cmp')}."
            )
        out.append(
            _Candidate(
                "relative",
                f"{sid}-{bid}",
                rel_z,
                None,
                (sid, bid),
                (),
                (key, f"{sid}_chg_cmp", f"{bid}_chg_cmp"),
                text,
                (sid, bid),
            )
        )

    # correlation: strongest with the subject
    if corr:
        other = max(sorted(corr), key=lambda i: abs(corr[i]))
        key = f"corr_{sid}_{other}"
        oname = [s.name for s in brief.series if s.id == other][0]
        text = (
            f"Lợi suất ngày của {subject.name} và {oname} có tương quan {f(key)}."
            if vi
            else f"Daily returns of {subject.name} and {oname} have a correlation of {f(key)}."
        )
        out.append(
            _Candidate(
                "correlation",
                f"{sid}-{other}",
                abs(corr[other]) * 3.0,
                None,
                (sid, other),
                (),
                (key,),
                text,
                (sid, other),
            )
        )

    # ranking
    shown = [round(chg_cmp[s.id], 4) for s in ranking]  # as displayed, in percent
    if len(ranking) >= 2 and shown[0] != shown[1] and shown[-1] != shown[-2]:  # no tied ends
        lead, tail = ranking[0], ranking[-1]
        lk, tk = f"{lead.id}_chg_cmp", f"{tail.id}_chg_cmp"
        returns = [chg_cmp[s.id] for s in ranking]
        z = 1.0
        if len(returns) >= 3 and statistics.pstdev(returns) > 0:
            z = abs(returns[0] - statistics.fmean(returns)) / statistics.pstdev(returns)
        if vi:
            text = (
                f"Trong nhóm, {lead.name} dẫn đầu ({_delta_phrase(facts, lk)}), còn "
                f"{tail.name} đứng cuối ({_delta_phrase(facts, tk)})."
            )
        else:
            text = (
                f"Across the group, {lead.name} led ({_delta_phrase(facts, lk)}), while "
                f"{tail.name} trailed ({_delta_phrase(facts, tk)})."
            )
        out.append(
            _Candidate(
                "ranking",
                "all",
                z,
                None,
                tuple(s.id for s in ranking),
                (),
                (lk, tk),
                text,
                tuple(s.id for s in ranking),
            )
        )

    # news moves
    for link in links:
        if link["move"] is None:
            continue
        nid, series_id = link["news_id"], link["series"]
        mk = f"news_{nid}_move"
        z = link["z"]
        used = [f"news_{nid}_date", mk]
        zbit = ""
        if z is not None:
            used.append(f"news_{nid}_z")
            zbit = (
                f", lệch {facts.fmt(f'news_{nid}_z', magnitude=True)} độ lệch chuẩn so với các "
                "phiên trước"
                if vi
                else f", {facts.fmt(f'news_{nid}_z', magnitude=True)} standard deviations "
                "from the preceding days"
            )
        mover = _move_phrase(facts, names[series_id], mk)
        day = facts.fmt(f"news_{nid}_date")
        text = (
            f"Ngày {day}, {mover}{zbit}, cùng lúc với một tin được ghi nhận."
            if vi
            else f"On {day}, {mover}{zbit}, coinciding with a news item."
        )
        out.append(
            _Candidate(
                "news_move",
                nid,
                abs(z) if z is not None else 1.0,
                date.fromisoformat(link["obs_date"]),
                (series_id,),
                (nid,),
                tuple(used),
                text,
                (series_id,),
            )
        )
    return out


def _rank(
    candidates: list[_Candidate], roles: dict[str, str], subject_id: str, as_of: date
) -> list[Insight]:
    """Greedy ranking: score = sum(weight * component); novelty falls with each pick of a kind.

    magnitude = min(|z|, 4) / 4; recency = 1 - age_days / 30 (floored at 0; 0.5 for findings
    about the whole period); relevance = 1 for the subject, 0.6 for the benchmark, 0.4 otherwise
    (best of the series involved); novelty = 1 / (1 + picks of the same kind so far).
    """
    weights = SCORE_WEIGHTS
    relevance_of = {"subject": 1.0, "benchmark": 0.6, "peer": 0.4}
    remaining = list(candidates)
    picked: dict[str, int] = {}
    out: list[Insight] = []

    def score(c: _Candidate) -> float:
        magnitude = min(abs(c.z), 4.0) / 4.0
        recency = 0.5 if c.event is None else max(0.0, 1.0 - (as_of - c.event).days / 30.0)
        relevance = max((relevance_of[roles[i]] for i in c.relevance_ids), default=0.4)
        novelty = 1.0 / (1 + picked.get(c.kind, 0))
        return (
            weights["magnitude"] * magnitude
            + weights["recency"] * recency
            + weights["relevance"] * relevance
            + weights["novelty"] * novelty
        )

    while remaining:
        best = max(range(len(remaining)), key=lambda i: (score(remaining[i]), -i))
        cand = remaining.pop(best)
        value = round(score(cand), 4)
        picked[cand.kind] = picked.get(cand.kind, 0) + 1
        out.append(
            Insight(
                id=f"{cand.kind}-{cand.key}",
                kind=cand.kind,
                score=value,
                text=cand.text,
                facts=cand.facts,
                series=cand.series,
                news=cand.news,
            )
        )
    return out
