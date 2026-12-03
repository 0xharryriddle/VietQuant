"""Event study: do events (news) come with abnormal returns?

Given daily bars (:class:`~vietquant.data.bars.MarketData`) and events ``(symbol, published_at)``
the study measures, for each event, the *abnormal return* ``AR = R - E[R]`` in a window of
trading days around the event, where ``E[R]`` is fitted on an estimation window that ends before
the event window starts, then tests whether the average cumulative abnormal return (CAR) differs
from zero.

Point-in-time discipline
    * The event time is ``published_at`` (UTC).  Events taken from a
      :class:`~vietquant.news.store.NewsStore` are the items captured at or before ``as_of``;
      bars after ``as_of`` are cut off before anything is computed.
    * Bars carry their *close* time.  ``R_t`` is the close-to-close return of the bar closing at
      ``t``.  ``convention`` fixes **day 0**:

      - ``next_close`` (default): day 0 is the first bar that closes strictly after
        ``published_at``.  The news is public before that close, so a holder could have traded at
        it.  If the news appeared during that session the day-0 return also contains the part of
        the session *before* the news; at daily resolution that cannot be separated, so day-0
        results are biased towards zero or noise for intraday news and exact for news published
        outside trading hours;
      - ``following_close``: day 0 is the bar after that one, so day 0 starts from a close that
        is already after the news.  Strictly tradable and free of pre-news movement, but the
        first reaction (the rest of the session of publication) is not measured.

      Windows ``(a, b)`` are trading days relative to day 0.  A window starting before 0
      (``a < 0``) is a leakage diagnostic, not a tradable result, and is flagged as such.
    * The estimation window is ``estimation`` returns long and ends ``gap`` returns before the
      earliest day of any event window, so event returns never enter the fit.
    * Every used event is checked against these rules (``lookahead_ok``): day 0's close is after
      ``published_at`` and the estimation window ends before the event window.

Models
    ``market``: ``AR = R - (alpha + beta * R_m)`` fitted by OLS on the estimation window; ``R_m``
    is the return of the ``market`` symbol or, when none is named, the equal-weighted mean return
    of all *other* symbols in the data.  ``mean``: ``AR = R - mean(R over the estimation window)``.

Tests (per window, over the events kept)
    * cross-sectional t: ``mean(CAR) / (std(CAR) / sqrt(N))`` with ``N - 1`` degrees of freedom;
      it uses the dispersion of CARs across events, so it tolerates event-induced variance;
    * sign test: exact two-sided binomial test of ``P(CAR > 0) = 1/2`` (CARs exactly 0 dropped);
    * date-clustered t: the same t-test on CARs averaged by day 0, which does not count events of
      different stocks on the same day as independent.

Events of one symbol whose windows overlap are not independent: the earliest is kept and the
others are dropped (listed in ``skipped``).  Events the data cannot support (unknown symbol, no
bar after the news, window outside the data, too few estimation returns) are dropped with their
reason; nothing is imputed.

Honest limits: the t-test assumes independent events and ignores estimation error; coincidence is
not causation (other news on the same days can drive the move); with several windows the card
applies a Bonferroni correction and says so; a significant CAR is a statistic about the past, not
a forecast.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from vietquant.card import Cost, Metric, ResearchCard
from vietquant.core.domain import from_ns, to_ns
from vietquant.data.bars import MarketData
from vietquant.news.store import NewsError, NewsItem, format_time, parse_time

__all__ = [
    "CONVENTIONS",
    "DEFAULT_WINDOWS",
    "MODELS",
    "Event",
    "EventResult",
    "EventStudy",
    "StudyError",
    "WindowStats",
    "event_study_card",
    "events_from_file",
    "events_from_items",
    "parse_windows",
    "run_event_study",
]

CONVENTIONS = ("next_close", "following_close")
MODELS = ("market", "mean")
DEFAULT_WINDOWS: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (0, 5))


class StudyError(ValueError):
    """The event study's inputs or settings are invalid; the message names the setting."""


@dataclass(frozen=True)
class Event:
    id: str
    symbol: str
    published_at: datetime  # aware, UTC
    label: str = ""


@dataclass(frozen=True)
class EventResult:
    event: Event
    day0: str  # ISO close time of the day-0 bar
    n_estimation: int
    alpha: float
    beta: float
    sigma: float  # residual standard deviation on the estimation window
    first_day: int  # relative day of ar[0]
    ar: tuple[float, ...]  # abnormal returns for relative days first_day .. first_day+len-1
    estimation_overlap: bool

    def car(self, a: int, b: int) -> float:
        lo = a - self.first_day
        return math.fsum(self.ar[lo : b - self.first_day + 1])


@dataclass(frozen=True)
class WindowStats:
    a: int
    b: int
    n: int
    mean_car: float | None
    median_car: float | None
    std_car: float | None
    t_stat: float | None
    p_value: float | None
    positive: int
    negative: int
    sign_p: float | None
    dates: int
    t_date: float | None
    p_date: float | None

    @property
    def label(self) -> str:
        return f"[{self.a},{self.b}]"

    def to_dict(self) -> dict[str, Any]:
        return {
            "window": [self.a, self.b],
            "n": self.n,
            "mean_car": self.mean_car,
            "median_car": self.median_car,
            "std_car": self.std_car,
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "positive": self.positive,
            "negative": self.negative,
            "sign_p": self.sign_p,
            "dates": self.dates,
            "t_date": self.t_date,
            "p_date": self.p_date,
        }


@dataclass(frozen=True)
class EventStudy:
    config: Mapping[str, Any]
    results: tuple[EventResult, ...]
    skipped: tuple[tuple[str, str, str], ...]  # (event id, symbol, reason)
    windows: tuple[WindowStats, ...]
    aar: tuple[tuple[int, float, float, int], ...]  # (day, average AR, cumulative, n)
    lookahead_ok: bool
    estimation_overlaps: int
    data_fingerprint: str
    data_period: tuple[str, str]
    events_sha256: str

    def primary(self) -> WindowStats:
        a, b = self.config["primary"]
        return next(w for w in self.windows if (w.a, w.b) == (a, b))

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": dict(self.config),
            "events_used": len(self.results),
            "skipped": [{"event": e, "symbol": s, "reason": r} for e, s, r in self.skipped],
            "windows": [w.to_dict() for w in self.windows],
            "aar": [{"day": d, "aar": x, "caar": c, "n": n} for d, x, c, n in self.aar],
            "lookahead_ok": self.lookahead_ok,
            "estimation_overlaps": self.estimation_overlaps,
            "data_fingerprint": self.data_fingerprint,
            "data_period": list(self.data_period),
            "events_sha256": self.events_sha256,
            "events": [
                {
                    "id": r.event.id,
                    "symbol": r.event.symbol,
                    "published_at": format_time(r.event.published_at),
                    "day0": r.day0,
                    "n_estimation": r.n_estimation,
                    "alpha": r.alpha,
                    "beta": r.beta,
                    "sigma": r.sigma,
                    "car": {f"{w.a}:{w.b}": r.car(w.a, w.b) for w in self.windows},
                }
                for r in self.results
            ],
        }


# --------------------------------------------------------------------------- events in


def events_from_items(
    items: Iterable[NewsItem],
    symbols: Iterable[str],
    *,
    tickers: Sequence[str] | None = None,
) -> tuple[list[Event], list[tuple[str, str]]]:
    """One event per (item, ticker) whose ticker is a symbol of the data.

    ``tickers`` restricts to those tickers.  Returns ``(events, dropped)`` where ``dropped``
    lists ``(item id, reason)`` for items that produced no event (untagged, or tagged only with
    tickers absent from the data or outside the filter).
    """
    by_upper = {s.upper(): s for s in symbols}
    wanted = None if tickers is None else {t.strip().upper() for t in tickers}
    events: list[Event] = []
    dropped: list[tuple[str, str]] = []
    for item in items:
        if not item.tickers:
            dropped.append((item.id, "item has no tickers"))
            continue
        made = False
        for ticker in item.tickers:
            if wanted is not None and ticker not in wanted:
                continue
            if ticker in by_upper:
                events.append(
                    Event(
                        f"{item.id}:{by_upper[ticker]}",
                        by_upper[ticker],
                        item.published,
                        item.headline,
                    )
                )
                made = True
        if not made:
            dropped.append((item.id, "no ticker is a symbol of the data (or in the filter)"))
    return events, dropped


def events_from_file(path: str | Path, *, tz: Any = None) -> list[Event]:
    """Events from JSONL or CSV rows ``symbol``, ``published_at`` and optional ``id``, ``label``.

    ``published_at`` needs a UTC offset unless ``tz`` is given.  Ids default to ``e<row>``.
    """
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8-sig")
    except OSError:
        raise StudyError(f"{target}: cannot read the events file") from None
    rows: list[Mapping[str, Any]] = []
    if target.suffix.lower() == ".csv":
        rows = list(csv.DictReader(text.splitlines()))
    else:
        for number, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except ValueError:
                    raise StudyError(f"{target.name} line {number}: not valid JSON") from None
                if not isinstance(row, dict):
                    raise StudyError(f"{target.name} line {number}: expected an object")
                rows.append(row)
    events = []
    for i, row in enumerate(rows, 1):
        where = f"{target.name} row {i}"
        extra = sorted(set(row) - {"symbol", "published_at", "id", "label"})
        if extra:
            raise StudyError(f"{where}: unknown field(s) {', '.join(extra)}")
        symbol = row.get("symbol")
        if not isinstance(symbol, str) or not symbol.strip():
            raise StudyError(f"{where}: symbol is missing")
        if not row.get("published_at"):
            raise StudyError(f"{where}: published_at is missing")
        try:
            moment = parse_time(str(row["published_at"]), tz=tz, where=f"{where} published_at")
        except NewsError as exc:
            raise StudyError(str(exc)) from None
        events.append(
            Event(
                str(row.get("id") or f"e{i}"), symbol.strip(), moment, str(row.get("label") or "")
            )
        )
    return events


def parse_windows(text: str) -> tuple[tuple[int, int], ...]:
    """``"0:0,0:1,-1:1"`` to ``((0, 0), (0, 1), (-1, 1))``."""
    out = []
    for part in text.split(","):
        a, sep, b = part.strip().partition(":")
        try:
            window = (int(a), int(b))
        except ValueError:
            raise StudyError(f"windows: {part.strip()!r} is not A:B with whole numbers") from None
        if not sep or window[0] > window[1]:
            raise StudyError(f"windows: {part.strip()!r} needs A:B with A <= B")
        out.append(window)
    return tuple(out)


# --------------------------------------------------------------------------- statistics


def _t_test(values: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    """``(std, t, two-sided p)`` of a one-sample t-test of mean 0 (None when undefined)."""
    from vietquant.stats.distributions import t_sf

    n = len(values)
    if n < 2:
        return None, None, None
    std = statistics.stdev(values)
    if std == 0.0:
        return std, None, None
    t = statistics.fmean(values) / (std / math.sqrt(n))
    return std, t, min(1.0, 2.0 * t_sf(abs(t), n - 1))


def _sign_p(positive: int, negative: int) -> float | None:
    n = positive + negative
    if n == 0:
        return None
    k = max(positive, negative)
    tail = sum(math.comb(n, i) for i in range(k, n + 1))
    return min(1.0, 2.0 * tail / 2**n)


def _window_stats(results: Sequence[EventResult], a: int, b: int) -> WindowStats:
    cars = [r.car(a, b) for r in results]
    n = len(cars)
    std, t, p = _t_test(cars)
    by_day: dict[str, list[float]] = defaultdict(list)
    for r, car in zip(results, cars, strict=True):
        by_day[r.day0].append(car)
    day_means = [statistics.fmean(v) for _, v in sorted(by_day.items())]
    _, t_date, p_date = _t_test(day_means)
    positive = sum(1 for c in cars if c > 0)
    negative = sum(1 for c in cars if c < 0)
    return WindowStats(
        a=a,
        b=b,
        n=n,
        mean_car=statistics.fmean(cars) if n else None,
        median_car=statistics.median(cars) if n else None,
        std_car=std,
        t_stat=t,
        p_value=p,
        positive=positive,
        negative=negative,
        sign_p=_sign_p(positive, negative),
        dates=len(by_day),
        t_date=t_date,
        p_date=p_date,
    )


# --------------------------------------------------------------------------- the study


def run_event_study(
    data: MarketData,
    events: Sequence[Event],
    *,
    model: str = "market",
    market: str | None = None,
    windows: Sequence[tuple[int, int]] = DEFAULT_WINDOWS,
    primary: tuple[int, int] | None = None,
    estimation: int = 120,
    gap: int = 10,
    min_estimation: int = 60,
    convention: str = "next_close",
    as_of: datetime | None = None,
) -> EventStudy:
    """Run the study; see the module docstring for every convention.

    ``as_of`` (aware) cuts the bars: nothing after it is used.  ``market`` names the market
    symbol of the data (default: equal-weighted mean of the other symbols).
    """
    from vietquant.experiments.registry import fingerprint

    if model not in MODELS:
        raise StudyError(f"model: choose from {', '.join(MODELS)}")
    if convention not in CONVENTIONS:
        raise StudyError(f"convention: choose from {', '.join(CONVENTIONS)}")
    wins = tuple((int(a), int(b)) for a, b in windows)
    if not wins or any(a > b for a, b in wins) or len(set(wins)) != len(wins):
        raise StudyError("windows: a non-empty list of distinct (a, b) with a <= b")
    main_window = wins[0] if primary is None else (int(primary[0]), int(primary[1]))
    if main_window not in wins:
        raise StudyError(f"primary: {main_window} is not one of the windows")
    if estimation < 10 or gap < 0 or not 10 <= min_estimation <= estimation:
        raise StudyError(
            "estimation: need estimation >= 10, gap >= 0 and 10 <= min_estimation <= estimation"
        )
    if market is not None and market not in data.symbols:
        raise StudyError(f"market: {market!r} is not a symbol of the data")
    if model == "market" and market is None and len(data.symbols) < 2:
        raise StudyError(
            "model 'market' needs a market series: name one with market=SYMBOL, give the data "
            "at least two symbols, or use model='mean'"
        )
    if not events:
        raise StudyError("events: none given")
    if as_of is not None:
        data = data.between(data.timeline[0], to_ns(as_of))

    returns: dict[str, dict[int, float]] = {}
    series: dict[str, tuple[list[int], list[float | None]]] = {}
    for symbol in data.symbols:
        ts, closes = data.series(symbol, "close")
        prices = [float(c) for c in closes]
        rets: list[float | None] = [None] + [
            prices[i] / prices[i - 1] - 1.0 if prices[i - 1] > 0 else None
            for i in range(1, len(prices))
        ]
        series[symbol] = (ts, rets)
        returns[symbol] = {t: r for t, r in zip(ts, rets, strict=True) if r is not None}
    sums: dict[int, float] = defaultdict(float)
    counts: dict[int, int] = defaultdict(int)
    for rets_by_ts in returns.values():
        for t, r in rets_by_ts.items():
            sums[t] += r
            counts[t] += 1

    def market_return(symbol: str, t: int) -> float | None:
        if model == "mean":
            return 0.0
        if market is not None:
            return returns[market].get(t)
        own = returns[symbol].get(t)
        left = counts[t] - (1 if own is not None else 0)
        if left < 1:
            return None
        return (sums[t] - (own or 0.0)) / left

    a_min = min(a for a, _ in wins)
    b_max = max(b for _, b in wins)
    ordered = sorted(events, key=lambda e: (e.symbol, e.published_at, e.id))
    kept_blocks: dict[str, list[tuple[int, int]]] = defaultdict(list)
    results: list[EventResult] = []
    skipped: list[tuple[str, str, str]] = []
    lookahead_ok = True
    overlaps = 0
    for event in ordered:
        reason = None
        if event.symbol not in series:
            skipped.append((event.id, event.symbol, "symbol is not in the data"))
            continue
        if market is not None and model == "market" and event.symbol == market:
            skipped.append((event.id, event.symbol, "the event symbol is the market series"))
            continue
        ts, rets = series[event.symbol]
        published = to_ns(event.published_at)
        j = bisect_right(ts, published)
        if j >= len(ts):
            skipped.append((event.id, event.symbol, "no bar closes after the news"))
            continue
        k0 = j if convention == "next_close" else j + 1
        lo, hi = k0 + a_min, k0 + b_max
        est_end = lo - gap - 1
        est_start = est_end - estimation + 1
        if hi >= len(ts):
            reason = "the event window runs past the end of the data"
        elif est_start < 1:
            reason = "not enough history before the event for the estimation window"
        elif lo < 1:
            reason = "the event window starts before the first return"
        if reason:
            skipped.append((event.id, event.symbol, reason))
            continue
        if any(lo <= h and hi >= low for low, h in kept_blocks[event.symbol]):
            skipped.append(
                (event.id, event.symbol, "window overlaps an earlier event of the same symbol")
            )
            continue
        xs: list[float] = []
        ys: list[float] = []
        for i in range(est_start, est_end + 1):
            y = rets[i]
            x = market_return(event.symbol, ts[i])
            if y is not None and x is not None:
                xs.append(x)
                ys.append(y)
        if len(ys) < min_estimation:
            skipped.append(
                (
                    event.id,
                    event.symbol,
                    f"only {len(ys)} usable estimation returns (need {min_estimation})",
                )
            )
            continue
        n = len(ys)
        my = math.fsum(ys) / n
        if model == "market":
            mx = math.fsum(xs) / n
            sxx = math.fsum((x - mx) ** 2 for x in xs)
            if sxx <= 0.0:
                skipped.append((event.id, event.symbol, "the market return has no variance"))
                continue
            beta = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / sxx
            alpha = my - beta * mx
            dof = n - 2
        else:
            beta, alpha, dof = 0.0, my, n - 1
        ssr = math.fsum((y - alpha - beta * x) ** 2 for x, y in zip(xs, ys, strict=True))
        sigma = math.sqrt(ssr / dof)
        ars: list[float] = []
        missing = False
        for i in range(lo, hi + 1):
            y = rets[i]
            x = market_return(event.symbol, ts[i])
            if y is None or x is None:
                missing = True
                break
            ars.append(y - alpha - beta * x)
        if missing:
            skipped.append((event.id, event.symbol, "a return in the event window is missing"))
            continue
        # point-in-time checks, made on the numbers actually used
        entry = ts[k0 - 1] if convention == "following_close" else ts[k0]
        if not (ts[k0] > published and entry > published and ts[est_end] < ts[lo]):
            lookahead_ok = False
        touches = any(est_start <= h and est_end >= low for low, h in kept_blocks[event.symbol])
        overlaps += int(touches)
        kept_blocks[event.symbol].append((lo, hi))
        results.append(
            EventResult(
                event=event,
                day0=format_time(from_ns(ts[k0])),
                n_estimation=n,
                alpha=alpha,
                beta=beta,
                sigma=sigma,
                first_day=a_min,
                ar=tuple(ars),
                estimation_overlap=touches,
            )
        )
    stats = tuple(_window_stats(results, a, b) for a, b in wins)
    aar: list[tuple[int, float, float, int]] = []
    running = 0.0
    for offset, day in enumerate(range(a_min, b_max + 1)):
        if results:
            mean = math.fsum(r.ar[offset] for r in results) / len(results)
            running += mean
            aar.append((day, mean, running, len(results)))
    ids = sorted((e.id, e.symbol, format_time(e.published_at)) for e in events)
    start, end = from_ns(data.timeline[0]), from_ns(data.timeline[-1])
    config = {
        "model": model,
        "market": market,
        "windows": [list(w) for w in wins],
        "primary": list(main_window),
        "estimation": estimation,
        "gap": gap,
        "min_estimation": min_estimation,
        "convention": convention,
        "as_of": None if as_of is None else format_time(as_of),
        "events_in": len(events),
    }
    return EventStudy(
        config=config,
        results=tuple(results),
        skipped=tuple(skipped),
        windows=stats,
        aar=tuple(aar),
        lookahead_ok=lookahead_ok,
        estimation_overlaps=overlaps,
        data_fingerprint=fingerprint(data),
        data_period=(format_time(start), format_time(end)),
        events_sha256=hashlib.sha256(
            json.dumps(ids, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
    )


# --------------------------------------------------------------------------- the card


def _p_text(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _key(a: int, b: int) -> str:
    def part(x: int) -> str:
        return f"m{-x}" if x < 0 else str(x)

    return f"car_{part(a)}_{part(b)}"


_TEXT = {
    "en": {
        "title": "Event study: {label} events and abnormal returns",
        "question": "Do {label} events come with a non-zero average cumulative abnormal "
        "return over days {a} to {b}?",
        "hypothesis": "H0: the mean CAR over days {a} to {b} is zero across events. Rejected "
        "when the two-sided cross-sectional t-test gives p < {alpha:.4f} ({base} / {k} "
        "window(s), Bonferroni) with at least {min_events} events.",
        "supported": "Over {n} events the mean cumulative abnormal return for days {a} to {b} "
        "was {car:+.2f}% (t = {t:.2f}, p {p}); zero is rejected at the {alpha:.3f} level. "
        "This is a statistic about past data: it shows association, not that the news caused "
        "the move.",
        "not_supported": "Over {n} events the mean cumulative abnormal return for days {a} to "
        "{b} was {car:+.2f}% (t = {t:.2f}, p {p}); it cannot be told apart from zero at "
        "the {alpha:.3f} level.",
        "few": "Only {n} usable events (at least {min_events} are needed): too few to test "
        "whether the mean abnormal return for days {a} to {b} differs from zero.{car}",
        "car_part": " Observed mean CAR {car:+.2f}%.",
        "m_events": "Events used",
        "m_car": "Mean CAR {w}",
        "m_t": "t-statistic {w}",
        "m_p": "p-value {w}",
        "m_pos": "Share of events with CAR > 0 {w}",
        "m_sign": "Sign-test p-value {w}",
        "m_tdate": "Date-clustered t {w}",
        "m_car_ctx": "average over {n} events; model {model}",
        "m_events_ctx": "of {n_in} given; {skipped} dropped",
        "l_cause": "Coincidence is not causation: abnormal returns around news show association; "
        "other information on the same days can drive them.",
        "l_overlap": "Events of one symbol with overlapping windows are dropped (earliest "
        "kept); events of different symbols on the same day share market shocks: read the "
        "date-clustered t-statistic next to the plain one.",
        "l_daily": "Daily bars cannot separate moves within a session. Convention "
        "{convention}: {conv_text}",
        "conv_next_close": "day 0 is the first close after publication; the day-0 return may "
        "include movement before the news if it appeared during the session.",
        "conv_following_close": "day 0 is the close after the next one; the first reaction "
        "(the rest of the publication session) is not measured.",
        "l_model": "Model {model}: estimation window of {estimation} returns ending {gap} "
        "returns before the event window. The t-test assumes independent events and ignores "
        "estimation error.",
        "l_multi": "{k} windows were tested; the significance level is divided by {k}.",
        "l_pre": "Windows starting before day 0 test for leakage; they are not tradable results.",
        "f_few": "Too few usable events for a reliable test",
        "f_few_fix": "Add events or a longer history, or widen the data to more symbols.",
        "f_cluster": "Events cluster on few dates ({dates} dates for {n} events)",
        "f_cluster_fix": "Prefer the date-clustered t-statistic; the plain t is overstated.",
        "f_skipped": "{skipped} of {n_in} events were dropped (see evidence.skipped_reasons)",
        "f_skipped_fix": "Check symbol mapping, history length and window settings.",
        "f_est": "{n} event(s) have an estimation window touching an earlier event window",
        "f_est_fix": "Shorten the estimation window or accept the contamination.",
        "f_pre": "A window starts before day 0",
        "f_pre_fix": "Treat it as a leakage diagnostic only.",
        "f_multi": "Several windows were tested",
        "f_multi_fix": "Rely on the primary window; the level is Bonferroni-adjusted.",
    },
    "vi": {
        "title": "Nghiên cứu sự kiện: sự kiện {label} và lợi suất bất thường",
        "question": "Các sự kiện {label} có đi kèm lợi suất bất thường tích lũy trung bình khác "
        "0 trong ngày {a} đến {b} không?",
        "hypothesis": "H0: CAR trung bình trong ngày {a} đến {b} bằng 0 trên các sự kiện. Bác "
        "bỏ khi kiểm định t chéo hai phía cho p < {alpha:.4f} ({base} / {k} cửa sổ, hiệu chỉnh "
        "Bonferroni) và có ít nhất {min_events} sự kiện.",
        "supported": "Trên {n} sự kiện, lợi suất bất thường tích lũy trung bình trong ngày {a} "
        "đến {b} là {car:+.2f}% (t = {t:.2f}, p {p}); bác bỏ giả thuyết bằng 0 ở mức "
        "{alpha:.3f}. Đây là thống kê của dữ liệu quá khứ: cho thấy mối liên hệ, không chứng "
        "minh tin tức gây ra biến động.",
        "not_supported": "Trên {n} sự kiện, lợi suất bất thường tích lũy trung bình trong ngày "
        "{a} đến {b} là {car:+.2f}% (t = {t:.2f}, p {p}); không phân biệt được với 0 ở "
        "mức {alpha:.3f}.",
        "few": "Chỉ có {n} sự kiện dùng được (cần ít nhất {min_events}): quá ít để kiểm tra lợi "
        "suất bất thường trung bình trong ngày {a} đến {b} có khác 0 hay không.{car}",
        "car_part": " CAR trung bình quan sát được là {car:+.2f}%.",
        "m_events": "Số sự kiện dùng",
        "m_car": "CAR trung bình {w}",
        "m_t": "Thống kê t {w}",
        "m_p": "Giá trị p {w}",
        "m_pos": "Tỷ lệ sự kiện có CAR > 0 {w}",
        "m_sign": "Giá trị p kiểm định dấu {w}",
        "m_tdate": "t gộp theo ngày {w}",
        "m_car_ctx": "trung bình trên {n} sự kiện; mô hình {model}",
        "m_events_ctx": "trong {n_in} sự kiện đầu vào; loại {skipped}",
        "l_cause": "Trùng hợp không phải nhân quả: lợi suất bất thường quanh tin tức chỉ cho "
        "thấy mối liên hệ; thông tin khác trong cùng những ngày đó có thể là nguyên nhân.",
        "l_overlap": "Các sự kiện của cùng một mã có cửa sổ chồng lấn bị loại (giữ sự kiện sớm "
        "nhất); sự kiện của các mã khác nhau trong cùng ngày chịu chung cú sốc thị trường: hãy "
        "đọc thống kê t gộp theo ngày cạnh thống kê t thường.",
        "l_daily": "Dữ liệu ngày không tách được biến động trong phiên. Quy ước {convention}: "
        "{conv_text}",
        "conv_next_close": "ngày 0 là phiên đóng cửa đầu tiên sau khi đăng tin; lợi suất ngày "
        "0 có thể gồm biến động trước tin nếu tin ra trong phiên.",
        "conv_following_close": "ngày 0 là phiên đóng cửa sau phiên kế tiếp; phản ứng đầu tiên "
        "(phần còn lại của phiên đăng tin) không được đo.",
        "l_model": "Mô hình {model}: cửa sổ ước lượng {estimation} lợi suất, kết thúc {gap} "
        "lợi suất trước cửa sổ sự kiện. Kiểm định t giả định các sự kiện độc lập và bỏ qua sai "
        "số ước lượng.",
        "l_multi": "Đã kiểm định {k} cửa sổ; mức ý nghĩa được chia cho {k}.",
        "l_pre": "Cửa sổ bắt đầu trước ngày 0 dùng để kiểm tra rò rỉ thông tin; không phải kết "
        "quả có thể giao dịch.",
        "f_few": "Quá ít sự kiện dùng được để kiểm định đáng tin cậy",
        "f_few_fix": "Thêm sự kiện hoặc lịch sử dài hơn, hoặc mở rộng dữ liệu sang nhiều mã hơn.",
        "f_cluster": "Sự kiện tập trung vào ít ngày ({dates} ngày cho {n} sự kiện)",
        "f_cluster_fix": "Ưu tiên thống kê t gộp theo ngày; t thường bị phóng đại.",
        "f_skipped": "{skipped} trong {n_in} sự kiện bị loại (xem evidence.skipped_reasons)",
        "f_skipped_fix": "Kiểm tra ánh xạ mã, độ dài lịch sử và cấu hình cửa sổ.",
        "f_est": "{n} sự kiện có cửa sổ ước lượng chạm cửa sổ của sự kiện trước",
        "f_est_fix": "Rút ngắn cửa sổ ước lượng hoặc chấp nhận sai lệch này.",
        "f_pre": "Có cửa sổ bắt đầu trước ngày 0",
        "f_pre_fix": "Chỉ xem đó là phép kiểm tra rò rỉ thông tin.",
        "f_multi": "Đã kiểm định nhiều cửa sổ",
        "f_multi_fix": "Dựa vào cửa sổ chính; mức ý nghĩa đã hiệu chỉnh Bonferroni.",
    },
}


def event_study_card(
    study: EventStudy,
    *,
    lang: str = "en",
    label: str | None = None,
    alpha: float = 0.05,
    min_events: int = 20,
    command: str = "",
    data_source: str = "",
    dataset: str = "",
    pack: str | None = None,
    cost: Cost | None = None,
) -> ResearchCard:
    """Seal the study as a Research Card of kind ``event_study``.

    Verdict: ``inconclusive`` with fewer than ``min_events`` events (or an undefined t),
    ``supported`` when the primary window's cross-sectional t-test has ``p`` below ``alpha``
    divided by the number of windows, else ``not_supported``.
    """
    if lang not in _TEXT:
        raise StudyError("lang: vi or en")
    if not 0.0 < alpha < 1.0 or min_events < 2:
        raise StudyError("alpha must be in (0, 1) and min_events at least 2")
    from vietquant.experiments.registry import code_version, config_hash
    from vietquant.studio.textcheck import DISCLAIMER

    text = _TEXT[lang]
    label = label or ("news" if lang == "en" else "tin tức")
    cfg = study.config
    primary = study.primary()
    k = len(study.windows)
    level = alpha / k
    n_in = int(cfg["events_in"])
    n = primary.n
    a, b = primary.a, primary.b
    if n < min_events or primary.t_stat is None or primary.p_value is None:
        verdict = "inconclusive"
    elif primary.p_value < level:
        verdict = "supported"
    else:
        verdict = "not_supported"
    car_pct = None if primary.mean_car is None else primary.mean_car * 100.0
    if verdict == "inconclusive":
        extra = "" if car_pct is None else text["car_part"].format(car=car_pct)
        claim = text["few"].format(n=n, min_events=min_events, a=a, b=b, car=extra)
    else:
        claim = text[verdict].format(
            n=n, a=a, b=b, car=car_pct, t=primary.t_stat, p=_p_text(primary.p_value), alpha=level
        )
    skipped_reasons: dict[str, int] = defaultdict(int)
    for _, _, reason in study.skipped:
        skipped_reasons[reason.split(" (need")[0] if reason.startswith("only ") else reason] += 1
    findings: list[dict[str, str]] = []
    if n < min_events:
        findings.append(
            {
                "id": "few_events",
                "severity": "high",
                "title": text["f_few"],
                "fix": text["f_few_fix"],
            }
        )
    if n >= 2 and primary.dates < 0.8 * n:
        findings.append(
            {
                "id": "clustered_dates",
                "severity": "medium",
                "title": text["f_cluster"].format(dates=primary.dates, n=n),
                "fix": text["f_cluster_fix"],
            }
        )
    if study.skipped and len(study.skipped) * 10 > n_in * 3:
        findings.append(
            {
                "id": "many_skipped",
                "severity": "low",
                "title": text["f_skipped"].format(skipped=len(study.skipped), n_in=n_in),
                "fix": text["f_skipped_fix"],
            }
        )
    if study.estimation_overlaps:
        findings.append(
            {
                "id": "estimation_overlap",
                "severity": "medium",
                "title": text["f_est"].format(n=study.estimation_overlaps),
                "fix": text["f_est_fix"],
            }
        )
    pre = any(w.a < 0 for w in study.windows)
    if pre:
        findings.append(
            {
                "id": "pre_event_window",
                "severity": "low",
                "title": text["f_pre"],
                "fix": text["f_pre_fix"],
            }
        )
    if k > 1:
        findings.append(
            {
                "id": "multiple_windows",
                "severity": "low",
                "title": text["f_multi"],
                "fix": text["f_multi_fix"],
            }
        )
    limits = [
        text["l_cause"],
        text["l_overlap"],
        text["l_daily"].format(
            convention=cfg["convention"], conv_text=text[f"conv_{cfg['convention']}"]
        ),
        text["l_model"].format(model=cfg["model"], estimation=cfg["estimation"], gap=cfg["gap"]),
    ]
    if k > 1:
        limits.append(text["l_multi"].format(k=k))
    if pre:
        limits.append(text["l_pre"])
    limits.append(DISCLAIMER[lang])

    def metric(
        key: str,
        name: str,
        value: float | int | None,
        unit: str,
        decimals: int,
        ctx: str = "",
        head: bool = False,
    ) -> Metric:
        return Metric(key, name, value, unit, decimals, ctx, head)

    model_text = cfg["model"] if cfg["market"] is None else f"{cfg['model']} ({cfg['market']})"
    metrics = [
        metric(
            "n_events",
            text["m_events"],
            n,
            "int",
            0,
            text["m_events_ctx"].format(n_in=n_in, skipped=len(study.skipped)),
            True,
        ),
        metric(
            "car_primary",
            text["m_car"].format(w=primary.label),
            primary.mean_car,
            "pct",
            2,
            text["m_car_ctx"].format(n=n, model=model_text),
            True,
        ),
        metric(
            "t_stat", text["m_t"].format(w=primary.label), primary.t_stat, "number", 2, "", True
        ),
        metric(
            "p_value", text["m_p"].format(w=primary.label), primary.p_value, "number", 3, "", True
        ),
        metric(
            "positive_share",
            text["m_pos"].format(w=primary.label),
            None if n == 0 else primary.positive / n,
            "ratio",
            2,
        ),
        metric("sign_p", text["m_sign"].format(w=primary.label), primary.sign_p, "number", 3),
        metric(
            "t_date_clustered",
            text["m_tdate"].format(w=primary.label),
            primary.t_date,
            "number",
            2,
            f"{primary.dates} dates",
        ),
    ]
    for w in study.windows:
        metrics.append(
            metric(
                _key(w.a, w.b), text["m_car"].format(w=w.label), w.mean_car, "pct", 2, f"n={w.n}"
            )
        )
    evidence = {
        "trials": {"n": k, "budget": None},
        "deflated_sharpe": None,
        "pbo": None,
        "lookahead_audit": "pass" if study.lookahead_ok else "fail",
        "lockbox": "not_used",
        "findings": findings,
        "n_obs": n,
        "events": {"given": n_in, "used": n, "skipped": len(study.skipped)},
        "skipped_reasons": dict(sorted(skipped_reasons.items())),
        "windows": [w.to_dict() for w in study.windows],
        "primary_window": [a, b],
        "alpha": alpha,
        "alpha_adjusted": level,
        "min_events": min_events,
        "model": cfg["model"],
        "market": cfg["market"],
        "convention": cfg["convention"],
        "estimation": {
            "length": cfg["estimation"],
            "gap": cfg["gap"],
            "min": cfg["min_estimation"],
        },
        "as_of": cfg["as_of"],
        "estimation_overlaps": study.estimation_overlaps,
        "aar_path": [{"day": d, "aar": x, "caar": c} for d, x, c, _ in study.aar],
    }
    provenance: dict[str, Any] = {
        "data": {
            "source": data_source,
            "fingerprint": study.data_fingerprint,
            "period": f"{study.data_period[0]}..{study.data_period[1]}",
        },
        "dataset": dataset,
        "seed": None,
        "config_hash": config_hash(dict(cfg)),
        "code_version": code_version(),
        "command": command,
        "events_sha256": study.events_sha256,
    }
    if pack:
        provenance["pack"] = pack
    return ResearchCard(
        kind="event_study",
        title=text["title"].format(label=label),
        question=text["question"].format(label=label, a=a, b=b),
        claim=claim,
        verdict=verdict,
        lang=lang,
        hypothesis=text["hypothesis"].format(
            a=a, b=b, alpha=level, base=f"{alpha:g}", k=k, min_events=min_events
        ),
        metrics=tuple(metrics),
        evidence=evidence,
        limits=tuple(limits),
        provenance=provenance,
        cost=cost or Cost(),
        tags=("event_study", "news", cfg["model"]),
    ).sealed()
