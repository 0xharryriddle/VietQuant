"""Planning: turn a brief and its analysis into a storyboard of typed scenes.

:func:`plan` picks a template (``brief.template`` unless overridden), writes every scene's
headline, narration and data, sizes each scene from the estimated voice-over, and drops the least
important optional scenes until the video fits the target length (``brief.target_seconds``, else
the template's maximum, never more than the platform allows).  The scene sequences:

``market_wrap``  45-75 s, portrait: hook (title), kpi of the subject, line chart subject vs
    benchmark with the news dates marked, bars ranking, news (1-3 items with the move on their
    day), callout of the best remaining insight, sources, outro.
``news_brief``  20-45 s: hook, news, kpi, callout, sources, outro.  Needs at least one news item.
``explainer``  2-4 min, landscape: market_wrap plus compare, table, heatmap and timeline, and
    two callouts.
``deep_dive``  4-8 min, landscape: the explainer plus a profile (kpi and line chart) for every
    series, four callouts and a "how to read these numbers" note.

Scenes whose data are missing (no benchmark, no news, fewer than two comparable series) are left
out rather than faked; the lengths above are targets: thin data gives a shorter video, and the
shortfall is recorded in ``meta["notes"]``.

Writing rules: a headline states what the viewer should notice, in sentence case, at most 60
characters landscape and 42 otherwise, without emoji or exclamation marks; narration is short
sentences whose numbers all come from the analysis facts exactly as formatted; news is described as
a move that *coincided with* (``cùng lúc với``) an item, never as its cause; the outro carries the
disclaimer.  Numbers that a brief puts in its own text (a series name, a headline) are registered
as ``quoted_*`` text facts so that provenance checks can tell them from invented ones.

Scene data shapes (extending :data:`vietquant.video.storyboard.SCENE_KINDS`): ``line`` series
carry ``name, x (ISO dates), y, role``, ``unit``, ``baseline`` (100 when series are rebased to a
common start), ``annotations`` ``[{x, label}]`` with letters A, B, C matching the news items'
``tag``; ``bars`` values are percent numbers with the formatted ``display`` and ``highlight`` the
subject's label; ``news`` items add ``tag``, ``date`` (display) and ``published`` (ISO);
``kpi`` items carry the ``fact`` key they display.

Honest limits: the text is templated, not written by a model; it is accurate to the analysis but
plain.  Durations are estimates; use :func:`vietquant.video.narration.retime` with the measured
voice-over.  The planner makes no claim about why markets moved.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_right
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from vietquant.studio.textcheck import DISCLAIMER, number_tokens
from vietquant.video.analyze import Analysis, Insight, analyze
from vietquant.video.brief import TEMPLATE_NAMES, Brief, Series, is_synthetic
from vietquant.video.narration import (
    TAIL_SECONDS,
    estimate_seconds,
    onscreen_reading_seconds,
)
from vietquant.video.storyboard import PLATFORMS, Fact, Scene, Storyboard, VideoError
from vietquant.viz.svg import decimate

__all__ = [
    "SHORT_PLATFORMS",
    "TEMPLATES",
    "Template",
    "headline_limit",
    "plan",
]

GENERATOR = "vietquant.video.plan"
#: platforms where the first three seconds decide whether viewers stay
SHORT_PLATFORMS = ("shorts", "tiktok", "reels")
_MAX_POINTS = 400
_MAX_NEWS_SCENE = 3


@dataclass(frozen=True)
class Template:
    """A scene sequence with its target length (seconds) and preferred canvas."""

    name: str
    summary: str
    min_seconds: float
    max_seconds: float
    format: str
    scenes: tuple[str, ...]


TEMPLATES: dict[str, Template] = {
    "market_wrap": Template(
        "market_wrap",
        "Vertical wrap of the subject: hook, KPIs, subject vs benchmark, ranking, news, one "
        "more insight, sources, outro.",
        45.0,
        75.0,
        "portrait",
        ("hook", "kpi", "line", "bars", "news", "callout", "sources", "outro"),
    ),
    "news_brief": Template(
        "news_brief",
        "Short news round-up: the news and the moves that coincided with it, KPIs, one insight.",
        20.0,
        45.0,
        "portrait",
        ("hook", "news", "kpi", "callout", "sources", "outro"),
    ),
    "explainer": Template(
        "explainer",
        "Landscape explainer: the market wrap plus comparison, table, correlation heatmap and "
        "news timeline.",
        120.0,
        240.0,
        "landscape",
        (
            "hook",
            "kpi",
            "line",
            "compare",
            "bars",
            "table",
            "heatmap",
            "timeline",
            "news",
            "callout",
            "callout-2",
            "sources",
            "outro",
        ),
    ),
    "deep_dive": Template(
        "deep_dive",
        "Landscape deep dive: the explainer plus a profile of every series, four insights and a "
        "note on how to read the statistics.",
        240.0,
        480.0,
        "landscape",
        (
            "hook",
            "kpi",
            "line",
            "compare",
            "profiles",
            "bars",
            "table",
            "heatmap",
            "timeline",
            "news",
            "callout",
            "callout-2",
            "callout-3",
            "callout-4",
            "method",
            "sources",
            "outro",
        ),
    ),
}
assert tuple(TEMPLATES) == TEMPLATE_NAMES  # the brief and the planner agree on the names

#: minimum seconds per scene kind (before the template's pacing factor)
_MIN_SECONDS = {
    "title": 2.5,
    "kpi": 6.0,
    "line": 9.0,
    "bars": 7.0,
    "news": 4.0,
    "timeline": 8.0,
    "table": 9.0,
    "callout": 6.0,
    "compare": 7.0,
    "heatmap": 9.0,
    "sources": 3.5,
    "outro": 4.5,
}
_PACE = {"market_wrap": 1.0, "news_brief": 1.0, "explainer": 1.3, "deep_dive": 1.7}
_FIXED_PACE = ("title", "sources", "outro")
_LETTERS = "ABC"
_ORDINAL = {
    "vi": ("thứ nhất", "thứ hai", "thứ ba"),
    "en": ("first", "second", "third"),
}


def headline_limit(format_name: str) -> int:
    """Longest headline in characters: 60 landscape, 42 otherwise."""
    return 60 if format_name == "landscape" else 42


def _short(name: str) -> str:
    """Display name without a trailing parenthetical such as '(mô phỏng)'."""
    return re.sub(r"\s*\([^)]*\)", "", name).strip() or name


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _direction(sign: int) -> str:
    return "up" if sign > 0 else "down" if sign < 0 else "flat"


@dataclass
class _Entry:
    slot: str
    scene: Scene
    priority: int | None  # None: required; otherwise higher stays longer


class _Planner:
    def __init__(self, brief: Brief, analysis: Analysis, template: Template) -> None:
        self.brief = brief
        self.A = analysis
        self.template = template
        self.lang = brief.lang
        self.vi = brief.lang == "vi"
        self.limit = headline_limit(brief.format)
        self.narrow = brief.format != "landscape"  # the 1080 px wide canvases
        self.subject = brief.subject()
        self.benchmark = brief.benchmark()
        self.sid = self.subject.id
        self.sn = _short(self.subject.name)
        self.by_id = {s.id: s for s in brief.series}
        self.source_names = {s.id: s.name for s in brief.sources}
        self.quoted: list[Fact] = []
        self._quote_all()
        self.news_limit = _MAX_NEWS_SCENE if brief.format == "landscape" else 1
        self.news = self._select_news()
        self.used_kinds: set[str] = set()
        self.exclude: set[str] = set()
        self.insights_left: list[Insight] = []

    # ------------------------------------------------------------------ helpers
    def t(self, vi: str, en: str) -> str:
        return vi if self.vi else en

    def f(self, key: str, **kw: Any) -> str:
        return self.A.fmt(key, **kw)

    def has(self, key: str) -> bool:
        return self.A.has(key)

    def _quote_all(self) -> None:
        """Register numbers the brief writes in its own text as ``quoted_*`` text facts."""
        texts = [self.brief.title]
        texts += [s.name for s in self.brief.series]
        texts += [s.name for s in self.brief.sources]
        for n in self.brief.news:
            texts += [n.headline, n.summary]
        seen: set[str] = set()
        for text in texts:
            for token in number_tokens(text):
                if token in seen:
                    continue
                seen.add(token)
                self.quoted.append(
                    Fact(f"quoted_{len(seen)}", token, "text", "Number quoted from the brief", 2)
                )

    def fit(self, candidates: list[str]) -> str:
        """First candidate within the headline limit, else the shortest one."""
        cleaned = [_sentence(" ".join(c.split())) for c in candidates if c.strip()]
        for c in cleaned:
            if len(c) <= self.limit:
                return c
        return min(cleaned, key=len)

    def _select_news(self) -> list[dict[str, Any]]:
        linked = [
            (i, n)
            for i, n in enumerate(self.A.news_links)
            if n["status"] == "linked" and n["move"] is not None
        ]
        ranked = sorted(
            linked,
            key=lambda p: (
                -abs(p[1]["z"]) if p[1]["z"] is not None else 0.0,
                -abs(p[1]["move"]),
                p[0],
            ),
        )[: self.news_limit]
        chosen = sorted(ranked, key=lambda p: p[0])
        out = []
        for letter, (_, link) in zip(_LETTERS, chosen, strict=False):
            out.append({**link, "tag": letter})
        return out

    def src(self, *ids: str) -> tuple[str, ...]:
        out: list[str] = []
        for i in ids:
            if i and i not in out:
                out.append(i)
        return tuple(out)

    def series_src(self, *series_ids: str) -> tuple[str, ...]:
        return self.src(*(self.by_id[i].source for i in series_ids))

    def make(
        self,
        slot: str,
        kind: str,
        headline: str,
        narration: str,
        data: dict[str, Any],
        sources: tuple[str, ...],
        *,
        builds: int = 1,
        priority: int | None = None,
        minimum: float | None = None,
        scene_id: str | None = None,
    ) -> _Entry:
        narration = " ".join(narration.split())
        scene = Scene(
            id=scene_id or slot,
            kind=kind,
            duration=1.0,
            headline=headline,
            narration=narration,
            data=data,
            sources=sources,
            builds=builds,
        )
        floor = (minimum if minimum is not None else _MIN_SECONDS[kind]) * (
            1.0 if kind in _FIXED_PACE else _PACE[self.template.name]
        )
        voice = estimate_seconds(narration, self.lang) + TAIL_SECONDS if narration else 0.0
        seconds = max(floor, voice, onscreen_reading_seconds(scene))
        seconds = math.ceil(seconds * 10 - 1e-9) / 10
        return _Entry(slot, replace(scene, duration=seconds), priority)

    # ------------------------------------------------------------------ slots
    def slot_hook(self) -> list[_Entry]:
        key = f"{self.sid}_chg_period"
        move = self.A.move(self.sn, key)
        headline = self.fit([self.t(f"{move} trong giai đoạn", f"{move} over the period"), move])
        kicker = {
            "market_wrap": self.t("Điểm nhanh thị trường", "Market snapshot"),
            "news_brief": self.t("Bản tin thị trường", "Market news brief"),
            "explainer": self.t("Giải thích số liệu", "Data explainer"),
            "deep_dive": self.t("Phân tích chuyên sâu", "Deep dive"),
        }[self.template.name]
        if self.brief.platform in SHORT_PLATFORMS:
            narration = kicker + "."
        else:
            narration = headline + "."
        data = {
            "kicker": kicker,
            "subtitle": self.t(
                f"Dữ liệu đến {self.f(f'{self.sid}_last_date')}",
                f"Data to {self.f(f'{self.sid}_last_date')}",
            ),
        }
        return [self.make("hook", "title", headline, narration, data, ())]

    def _kpi_items(self, series: Series) -> list[dict[str, Any]]:
        sid = series.id
        A = self.A
        items: list[dict[str, Any]] = []
        if A.has(f"{sid}_last"):
            item: dict[str, Any] = {
                "label": self.t("Mức đóng cửa", "Latest close"),
                "value": self.f(f"{sid}_last"),
                "fact": f"{sid}_last",
                "context": self.f(f"{sid}_last_date"),
            }
            if A.has(f"{sid}_chg_1d"):
                item["delta"] = self.f(f"{sid}_chg_1d", signed=True)
                item["direction"] = _direction(A.sign(f"{sid}_chg_1d"))
            items.append(item)
        if A.has(f"{sid}_chg_period"):
            start = self.f("period_start") if sid == self.sid else self.f(f"{sid}_last_date")
            items.append(
                {
                    "label": self.t("Cả giai đoạn", "Whole period"),
                    "value": self.f(f"{sid}_chg_period", signed=True),
                    "fact": f"{sid}_chg_period",
                    "direction": _direction(A.sign(f"{sid}_chg_period")),
                    "context": self.t(f"Từ {start}", f"Since {start}") if sid == self.sid else "",
                }
            )
        if A.has(f"{sid}_maxdd"):
            items.append(
                {
                    "label": self.t("Sụt giảm tối đa", "Max drawdown"),
                    "value": self.f(f"{sid}_maxdd"),
                    "fact": f"{sid}_maxdd",
                    "direction": "down",
                    "context": self.f(f"{sid}_maxdd_date"),
                }
            )
        elif A.has(f"{sid}_chg_1m"):
            items.append(
                {
                    "label": self.t("Một tháng", "One month"),
                    "value": self.f(f"{sid}_chg_1m", signed=True),
                    "fact": f"{sid}_chg_1m",
                    "direction": _direction(A.sign(f"{sid}_chg_1m")),
                    "context": "",
                }
            )
        return [{k: v for k, v in it.items() if v != ""} for it in items[:3]]

    def slot_kpi(self) -> list[_Entry]:
        sid, A = self.sid, self.A
        mv = A.move(self.sn, f"{sid}_chg_1d")
        headline = self.fit(
            [
                self.t(f"{mv} ở phiên gần nhất", f"{mv} on the latest day"),
                self.t(f"Phiên cuối: {mv}", f"Latest day: {mv}"),
            ]
        )
        narration = self.t(
            f"{mv} so với phiên trước, đóng cửa ở {self.f(f'{sid}_last')}. "
            f"Tính cả giai đoạn, {A.delta(f'{sid}_chg_period')}.",
            f"{mv} from the previous session and closed at {self.f(f'{sid}_last')}. "
            f"Over the whole period it is {A.delta(f'{sid}_chg_period')}.",
        )
        self.used_kinds |= {"period_move", "outlier_move"}
        priority = 40 if self.template.name == "news_brief" else None
        return [
            self.make(
                "kpi",
                "kpi",
                headline,
                narration,
                {"items": self._kpi_items(self.subject)},
                self.series_src(sid),
                priority=priority,
            )
        ]

    def _shared_dates(self, ids: list[str]) -> tuple[str, str] | None:
        """The comparison window's dates, when a series of ``ids`` (those a scene shows) covers
        other dates than it."""
        window, stats = self.A.series_stats["_window"], self.A.series_stats
        ends = (window["start"], window["end"])
        if all((stats[s]["first_date"], stats[s]["last_date"]) == ends for s in ids):
            return None
        return self.f("cmp_start"), self.f("cmp_end")

    def _series_payload(
        self, series: Series, *, window: tuple[date, date] | None, keep_dates: set[str]
    ) -> dict[str, Any]:
        """Chart points of ``series``; with a ``window`` they run from the last observation on
        or before its start to its end and are rebased to 100 at that first point."""
        pts = list(series.points)
        if window is not None:
            dates = [d for d, _ in pts]
            pts = pts[bisect_right(dates, window[0]) - 1 : bisect_right(dates, window[1])]
        keep = {i for i, (d, _) in enumerate(pts) if d.isoformat() in keep_dates}
        idx = decimate([[v for _, v in pts]], _MAX_POINTS, keep)
        base = pts[0][1]
        ys = [round(pts[i][1] / base * 100.0, 4) if window else pts[i][1] for i in idx]
        return {
            "name": series.name,
            "x": [pts[i][0].isoformat() for i in idx],
            "y": ys,
            "role": series.role,
        }

    def slot_line(self) -> list[_Entry]:
        A, sid = self.A, self.sid
        bench = self.benchmark
        compare = (
            bench is not None
            and A.has(f"{sid}_vs_{bench.id}_rel")
            and self.A.series_stats[sid]["mode"] == "return"
        )
        window = None
        if compare:
            span = A.series_stats["_window"]
            window = (date.fromisoformat(span["start"]), date.fromisoformat(span["end"]))
        news = [] if "news" in self.exclude else self.news
        chart = [self.subject] + ([bench] if compare and bench else [])
        chart_ids = {s.id for s in chart}
        marked = [
            n
            for n in news
            if n["series"] in chart_ids
            and (window is None or window[0] <= date.fromisoformat(n["obs_date"]) <= window[1])
        ]
        keep = {n["obs_date"] for n in marked}
        series = [self._series_payload(s, window=window, keep_dates=keep) for s in chart]
        dates = self._shared_dates([s.id for s in chart]) if compare else None
        unit = self.subject.unit
        if compare:  # the dates alone fit a narrow canvas; with the words they do not
            unit = (
                f"{dates[0]} – {dates[1]}"
                if dates
                else self.t("quy đổi về cùng mốc đầu kỳ", "rebased to a common start")
            )
        data: dict[str, Any] = {"series": series, "unit": unit}
        if compare:
            data["baseline"] = 100.0
        if marked:
            data["annotations"] = [{"x": n["obs_date"], "label": n["tag"]} for n in marked]
        if compare and bench is not None:
            key = f"{sid}_vs_{bench.id}_rel"
            sign = A.sign(key)
            b = _short(bench.name)
            gap = self.f(key, magnitude=True)
            if sign == 0:
                heads = [
                    self.t(f"{self.sn} ngang {b} cả giai đoạn", f"{self.sn} matched {b} overall")
                ]
                lead = self.t(
                    f"Đặt cạnh {b}, {self.sn} gần như ngang bằng.",
                    f"Next to {b}, {self.sn} finished about level.",
                )
                if dates:
                    lead = self.t(
                        f"Từ {dates[0]} đến {dates[1]}, {self.sn} gần như ngang bằng {b}.",
                        f"From {dates[0]} to {dates[1]}, {self.sn} finished about level with {b}.",
                    )
            else:
                verb = self.t("vượt" if sign > 0 else "kém", "beat" if sign > 0 else "trailed")
                heads = [
                    self.t(f"{self.sn} {verb} {b} {gap}", f"{self.sn} {verb} {b} by {gap}"),
                    f"{self.sn} {verb} {b}",
                ]
                when = self.t("Trong giai đoạn này", "Over this period")
                if dates:
                    when = self.t(f"Từ {dates[0]} đến {dates[1]}", f"From {dates[0]} to {dates[1]}")
                lead = self.t(
                    f"{when}, {self.sn} {verb} {b} {gap}.",
                    f"{when}, {self.sn} {verb} {b} by {gap}.",
                )
            narration = self.t(
                f"{lead} {A.move(self.sn, f'{sid}_chg_cmp')}, còn "
                f"{A.move(b, f'{bench.id}_chg_cmp')}.",
                f"{lead} {A.move(self.sn, f'{sid}_chg_cmp')}, while "
                f"{A.move(b, f'{bench.id}_chg_cmp')}.",
            )
            self.used_kinds |= {"relative"}
            used_series = (sid, bench.id)
        else:
            heads = [self.t(f"{self.sn} qua cả giai đoạn", f"{self.sn} across the period")]
            if A.has(f"{sid}_maxdd"):
                dd = self.f(f"{sid}_maxdd", magnitude=True)
                heads = [
                    self.t(f"{self.sn} từng sụt {dd} từ đỉnh", f"{self.sn} fell {dd} from a peak")
                ] + heads
                narration = self.t(
                    f"Biểu đồ {self.sn} cho cả giai đoạn. Mức sụt giảm sâu nhất từ đỉnh là {dd}.",
                    f"The chart shows {self.sn} over the whole period. The deepest fall from a "
                    f"peak was {dd}.",
                )
                self.used_kinds |= {"drawdown"}
            else:
                narration = self.t(
                    f"Biểu đồ {self.sn} cho cả giai đoạn.", f"The chart shows {self.sn}."
                )
            used_series = (sid,)
        if marked and self.narrow:  # a narrow canvas numbers its marks
            narration += self.t(
                " Các số trên biểu đồ đánh dấu ngày có tin.",
                " The numbers on the chart mark the dates of news items.",
            )
        elif marked:
            narration += self.t(
                " Các chữ cái trên biểu đồ đánh dấu ngày có tin.",
                " The letters on the chart mark the dates of news items.",
            )
        return [
            self.make(
                "line",
                "line",
                self.fit(heads),
                narration,
                data,
                self.series_src(*used_series),
                builds=3 if marked else 2,
            )
        ]

    def slot_bars(self) -> list[_Entry]:
        ranking = self.A.series_stats["_ranking"]
        if len(ranking) < 2:
            return []
        rows = ranking if len(ranking) <= 8 else ranking[:5] + ranking[-3:]
        items = [
            {
                "label": _short(r["name"]),
                "value": round(r["chg_cmp"] * 100.0, 4),
                "display": self.f(f"{r['id']}_chg_cmp", signed=True),
            }
            for r in rows
        ]
        lead, tail = ranking[0], ranking[-1]
        shown = [self.f(f"{r['id']}_chg_cmp", signed=True) for r in ranking]
        top = [_short(r["name"]) for r, v in zip(ranking, shown, strict=True) if v == shown[0]]
        bottom = [_short(r["name"]) for r, v in zip(ranking, shown, strict=True) if v == shown[-1]]
        ls = self.t(" và ", " and ").join(top)
        ts = self.t(" và ", " and ").join(bottom)
        dates = self._shared_dates([r["id"] for r in rows])
        how = self.t("Xếp theo thay đổi cả giai đoạn", "Ranked by change over the period")
        if dates:
            how = self.t(
                f"Xếp theo thay đổi từ {dates[0]} đến {dates[1]}",
                f"Ranked by change from {dates[0]} to {dates[1]}",
            )
        best = self.A.delta(lead["id"] + "_chg_cmp")
        worst = self.A.delta(tail["id"] + "_chg_cmp")
        if shown[0] == shown[-1]:  # equal as displayed: nobody leads or trails
            heads = [
                self.t("Các chỉ số thay đổi như nhau", "The series changed by the same amount"),
                self.t("Không chỉ số nào dẫn đầu", "No series leads"),
            ]
            narration = self.t(
                f"{how}, không chỉ số nào dẫn đầu: mỗi chỉ số đều {best}.",
                f"{how}, no series leads: every one is {best}.",
            )
        else:
            leads, trails = (
                "leads" if len(top) == 1 else "lead",
                ("trails" if len(bottom) == 1 else "trail"),
            )
            heads = [
                self.t(f"{ls} dẫn đầu, {ts} đứng cuối", f"{ls} {leads}, {ts} {trails}"),
                self.t(f"{ls} dẫn đầu nhóm", f"{ls} {leads} the group"),
                self.t("Xếp hạng thay đổi", "How the series rank"),
            ]
            narration = self.t(
                f"{how}, {ls} dẫn đầu, {best}. {ts} đứng cuối, {worst}.",
                f"{how}, {ls} {leads}, {best}. {ts} {trails}, {worst}.",
            )
        self.used_kinds |= {"ranking"}
        unit = f"%, {dates[0]} – {dates[1]}" if dates else "%"
        data = {"items": items, "unit": unit, "highlight": self.sn}
        return [
            self.make(
                "bars",
                "bars",
                self.fit(heads),
                narration,
                data,
                self.series_src(*(r["id"] for r in rows)),
                builds=2,
                priority=20,
            )
        ]

    def _news_move(self, link: dict[str, Any]) -> str:
        key = f"news_{link['news_id']}_move"
        return self.A.move(_short(link["series_name"]), key)

    def slot_news(self) -> list[_Entry]:
        if not self.news:
            return []
        news = self.news
        by_news = {n.id: n for n in self.brief.news}
        items = []
        parts: list[str] = []
        for i, link in enumerate(news):
            item = by_news[link["news_id"]]
            when = self.f(f"news_{link['news_id']}_date")
            record: dict[str, Any] = {
                "tag": link["tag"],
                "headline": item.headline,
                "source": item.source,
                "published": item.published,
                "date": when,
                "move": self.A.fmt(f"news_{link['news_id']}_move", signed=True),
            }
            if item.summary and self.brief.format == "landscape" and len(item.summary) <= 140:
                record["summary"] = item.summary
            record["move"] = {
                "text": f"{_short(link['series_name'])} {record['move']}",
                "direction": _direction(self.A.sign(f"news_{link['news_id']}_move")),
            }
            items.append(record)
            headline_text = item.headline.strip().rstrip(".!?…")
            move = self._news_move(link)
            parts.append(
                self.t(
                    f"Tin {_ORDINAL['vi'][i]}: {headline_text}. Ngày {when}, {move}, cùng lúc "
                    "với tin này.",
                    f"{_ORDINAL['en'][i].capitalize()} item: {headline_text}. On {when}, {move}, "
                    "at the same time as this item.",
                )
            )
        if len(news) == 1:
            heads = [
                self.t(
                    f"{self._news_move(news[0])} cùng ngày có tin",
                    f"{self._news_move(news[0])} on a news day",
                ),
                self.t("Một ngày có tin, một biến động", "A news day and a move"),
            ]
        else:
            heads = [
                self.t("Biến động cùng ngày với tin tức", "Moves on the same days as the news"),
                self.t("Ngày có tin, ngày có biến động", "News days and price moves"),
            ]
        parts.append(
            self.t(
                "Đây chỉ là sự trùng thời điểm, không phải bằng chứng về nguyên nhân.",
                "That is timing only, not evidence of a cause.",
            )
        )
        self.used_kinds |= {"news_move"}
        return [
            self.make(
                "news",
                "news",
                self.fit(heads),
                " ".join(parts),
                {"items": items},
                self.src(
                    *(n["source"] for n in news), *self.series_src(*{n["series"] for n in news})
                ),
                minimum=_MIN_SECONDS["news"] + 3.0 * len(news),
                priority=None if self.template.name == "news_brief" else 30,
            )
        ]

    # ---- insights --------------------------------------------------------
    def _callout_headline(self, ins: Insight) -> list[str]:
        A, kind = self.A, ins.kind
        t = self.t
        sid = ins.series[0] if ins.series else self.sid
        name = _short(self.by_id[sid].name) if sid in self.by_id else self.sn
        if kind == "correlation":
            other = _short(self.by_id[ins.series[1]].name)
            value = A.fact(ins.facts[0]).value
            assert isinstance(value, float)
            if value >= 0.5:
                return [
                    t(
                        f"{name} và {other} thường đi cùng chiều",
                        f"{name} and {other} tend to move together",
                    ),
                    t(f"{name}, {other} cùng chiều", f"{name} tracks {other}"),
                ]
            if value <= -0.5:
                return [
                    t(
                        f"{name} và {other} thường ngược chiều",
                        f"{name} and {other} tend to diverge",
                    ),
                    t(f"{name}, {other} ngược chiều", f"{name} diverges from {other}"),
                ]
            return [
                t(f"{name} và {other} ít đi cùng nhau", f"{name} and {other} move fairly apart"),
                t("Hai chỉ số ít đi cùng nhau", "The two move fairly apart"),
            ]
        if kind == "outlier_move":
            return [
                t(f"Phiên cuối của {name} khác thường", f"{name}'s latest day was unusual"),
                t("Phiên cuối khác thường", "An unusual latest day"),
            ]
        if kind == "drawdown":
            dd = A.fmt(ins.facts[0], magnitude=True)
            return [
                t(f"{name} từng sụt {dd} từ đỉnh", f"{name} once fell {dd} from a peak"),
                t(f"Từng sụt {dd} từ đỉnh", f"Once fell {dd} from a peak"),
            ]
        if kind == "streak":
            return [
                t(f"{name} có chuỗi phiên cùng chiều", f"{name} has a one-way streak"),
                t("Chuỗi phiên cùng chiều", "A one-way streak"),
            ]
        if kind == "extreme":
            near_high = ins.facts[0].endswith("dist_high")
            return [
                t(
                    f"{name} đang sát {'đỉnh' if near_high else 'đáy'} kỳ",
                    f"{name} sits near its period {'high' if near_high else 'low'}",
                ),
                t(
                    f"Sát {'đỉnh' if near_high else 'đáy'} kỳ",
                    f"Near the period {'high' if near_high else 'low'}",
                ),
            ]
        if kind == "volatility":
            vol = A.fmt(ins.facts[0])
            return [
                t(f"Biến động của {name}: {vol} mỗi năm", f"{name} swings {vol} a year"),
                t(f"Biến động quy năm {vol}", f"Volatility {vol} a year"),
            ]
        if kind == "news_move":
            mv = A.move(name, ins.facts[1])
            return [
                t(f"{mv} cùng ngày có tin", f"{mv} on a news day"),
                t("Một ngày có tin", "A news day"),
            ]
        if kind == "period_move":
            mv = A.move(name, ins.facts[0])
            return [t(f"{mv} cả giai đoạn", f"{mv} over the period"), mv]
        if kind == "relative":
            return [t("So với chỉ số tham chiếu", "Against the benchmark")]
        if kind == "ranking":
            return [t("Xếp hạng trong nhóm", "Ranking in the group")]
        return [t("Điểm đáng chú ý", "Worth noticing")]

    _CAVEAT = {
        "correlation": (
            "Tương quan chỉ đo mức hai chuỗi đi cùng chiều, không nói về nguyên nhân.",
            "Correlation only measures how closely two series move together, not why.",
        ),
        "outlier_move": (
            "Độ lệch chuẩn cho biết một phiên khác thường đến mức nào, không cho biết nguyên nhân.",
            "The standard-deviation figure says how unusual a day was, not why it happened.",
        ),
        "drawdown": (
            "Đây là mô tả quá khứ, không dự báo điều sắp xảy ra.",
            "This describes the past; it does not forecast what comes next.",
        ),
        "volatility": (
            "Biến động quy năm được tính từ lợi suất ngày của giai đoạn này.",
            "Annualised volatility is computed from the daily returns of this period.",
        ),
    }

    def _pop_insight(self) -> Insight | None:
        for ins in self.insights_left:
            if ins.kind not in self.used_kinds:
                self.insights_left.remove(ins)
                return ins
        # all kinds used: fall back to the best unused insight of any kind
        if self.insights_left:
            return self.insights_left.pop(0)
        return None

    def _callout(self, slot: str, priority: int | None) -> list[_Entry]:
        ins = self._pop_insight()
        if ins is None:
            return []
        self.used_kinds.add(ins.kind)
        caveat = self._CAVEAT.get(ins.kind)
        narration = ins.text + (" " + caveat[0 if self.vi else 1] if caveat else "")
        used_series = tuple(i for i in ins.series if i in self.by_id)
        news_src = tuple(self.by_news_source[n] for n in ins.news if n in self.by_news_source)
        src_names = self.src(*self.series_src(*used_series), *news_src)
        attribution = ", ".join(self.source_names[i] for i in src_names)
        data = {"text": ins.text}
        if attribution:
            data["attribution"] = attribution
        return [
            self.make(
                slot,
                "callout",
                self.fit(self._callout_headline(ins)),
                narration,
                data,
                src_names,
                priority=priority,
            )
        ]

    @property
    def by_news_source(self) -> dict[str, str]:
        return {n.id: n.source for n in self.brief.news}

    def slot_callout(self) -> list[_Entry]:
        return self._callout("callout", 10)

    def slot_callout_2(self) -> list[_Entry]:
        return self._callout("callout-2", 9)

    def slot_callout_3(self) -> list[_Entry]:
        return self._callout("callout-3", 8)

    def slot_callout_4(self) -> list[_Entry]:
        return self._callout("callout-4", 7)

    # ---- explainer / deep dive --------------------------------------------
    def slot_compare(self) -> list[_Entry]:
        bench, sid, A = self.benchmark, self.sid, self.A
        if bench is None or not A.has(f"{bench.id}_chg_cmp"):
            return []  # the benchmark is compared only when it shares the subject's dates
        b = _short(bench.name)
        key = f"{sid}_vs_{bench.id}_rel"
        rel = (
            self.t(
                f" Chênh lệch giữa hai chỉ số là {self.f(key, magnitude=True)}.",
                f" The gap between the two is {self.f(key, magnitude=True)}.",
            )
            if A.has(key) and A.sign(key) != 0
            else ""
        )
        dates = self._shared_dates([sid, bench.id])
        when = self.t("trong cùng giai đoạn", "over the same period")
        caption = self.t("Cùng giai đoạn", "Same period")
        if dates:
            when = self.t(f"từ {dates[0]} đến {dates[1]}", f"from {dates[0]} to {dates[1]}")
            caption = f"{dates[0]} – {dates[1]}"
        narration = self.t(
            f"Đặt hai chỉ số cạnh nhau {when}: "
            f"{A.move(self.sn, f'{sid}_chg_cmp')}, "
            f"còn {A.move(b, f'{bench.id}_chg_cmp')}.{rel}",
            f"Side by side {when}: {A.move(self.sn, f'{sid}_chg_cmp')}, while "
            f"{A.move(b, f'{bench.id}_chg_cmp')}.{rel}",
        )
        data = {
            "left": {
                "label": self.sn,
                "value": self.f(f"{sid}_chg_cmp", signed=True),
                "caption": caption,
            },
            "right": {
                "label": b,
                "value": self.f(f"{bench.id}_chg_cmp", signed=True),
                "caption": caption,
            },
        }
        heads = [
            self.t(f"{self.sn} và {b} đi khác nhau", f"{self.sn} and {b} went different ways")
            if A.has(key) and abs(float(A.fact(key).value)) >= 1.0  # type: ignore[arg-type]
            else self.t(f"{self.sn} và {b} đi gần nhau", f"{self.sn} and {b} stayed close"),
            self.t("Hai chỉ số, một giai đoạn", "Two indices, one period"),
        ]
        return [
            self.make(
                "compare",
                "compare",
                self.fit(heads),
                narration,
                data,
                self.series_src(sid, bench.id),
                priority=15,
            )
        ]

    def slot_table(self) -> list[_Entry]:
        A = self.A
        rows_series = [s for s in self.brief.series if A.has(f"{s.id}_chg_cmp")][:8]
        if len(rows_series) < 2:
            return []
        spans = {
            (A.series_stats[s.id]["first_date"], A.series_stats[s.id]["last_date"])
            for s in rows_series
        }
        same_dates = len(spans) == 1  # else the period column is the comparison window
        period = self.t("Cả kỳ", "Period") if same_dates else self.t("Kỳ so sánh", "Same span")
        # label, fact key, signed
        shown = [
            (self.t("Mức cuối", "Last"), "last", False),
            (period, "chg_cmp", True),
            (self.t("Một tháng", "One month"), "chg_1m", True),
            (self.t("Biến động năm", "Annual vol"), "vol", False),
            (self.t("Sụt giảm tối đa", "Max drawdown"), "maxdd", False),
        ]
        if self.narrow:  # four short columns fit: the latest level and one-month change go
            shown = [
                (self.t("Cả kỳ", "Period"), "chg_cmp", True)
                if same_dates
                else (self.t("Cùng kỳ", "Same span"), "chg_cmp", True),
                (self.t("Biến động", "Vol"), "vol", False),
                (self.t("Sụt giảm", "Drawdown"), "maxdd", False),
            ]
        columns = [{"label": self.t("Chỉ số", "Series"), "align": "left"}]
        columns += [{"label": label, "align": "right"} for label, _, _ in shown]

        def cell(key: str, *, signed: bool = False) -> str:
            return self.f(key, signed=signed) if A.has(key) else "—"

        rows = [
            [_short(s.name), *(cell(f"{s.id}_{key}", signed=signed) for _, key, signed in shown)]
            for s in rows_series
        ]
        ranked = [s for s in rows_series if A.series_stats[s.id]["mode"] == "return"]
        best = max(
            ranked,
            key=lambda s: float(A.fact(f"{s.id}_chg_cmp").value),  # type: ignore[arg-type]
            default=None,
        )
        # volatilities over different dates are not compared
        vols = [s for s in rows_series if A.has(f"{s.id}_vol")] if same_dates else []
        wild = max(vols, key=lambda s: A.series_stats[s.id]["vol_annual"], default=None)
        # "most" needs something to be more than: no single series, no tie as displayed
        changes = [self.f(f"{s.id}_chg_cmp", signed=True) for s in ranked]
        if best and (len(ranked) < 2 or changes.count(changes[ranked.index(best)]) > 1):
            best = None
        swings = [self.f(f"{s.id}_vol") for s in vols]
        if wild and (len(vols) < 2 or swings.count(swings[vols.index(wild)]) > 1):
            wild = None
        heads = [self.t("Các chỉ số chính trong một bảng", "The key numbers in one table")]
        narration = self.t(
            "Bảng gom các số liệu chính của từng chỉ số.", "The table gathers the key numbers."
        )
        ws = _short(wild.name) if wild else ""
        vol = self.f(f"{wild.id}_vol") if wild else ""
        if best:
            bs = _short(best.name)
            gain = A.delta(f"{best.id}_chg_cmp")
            # the best of a falling group fell the least; it did not gain
            top_vi, top_en, of_vi, of_en = {
                1: ("tăng nhiều nhất", "gained most", "cao nhất nhóm", "the most in the group"),
                -1: (
                    "giảm ít nhất",
                    "fell least",
                    "mức giảm ít nhất nhóm",
                    "the smallest fall in the group",
                ),
                0: (
                    "giữ giá tốt nhất",
                    "held up best",
                    "tốt nhất nhóm",
                    "the best in the group",
                ),
            }[A.sign(f"{best.id}_chg_cmp")]
            clause = self.t(f" {bs} {gain}, {of_vi}", f" {bs} was {gain}, {of_en}")
            if wild and wild.id == best.id:
                heads.insert(
                    0,
                    self.t(f"{bs} {top_vi}, biến động mạnh nhất", f"{bs} {top_en} and swung most"),
                )
                narration += clause + self.t(
                    f", và cũng biến động mạnh nhất, ở mức {vol} mỗi năm.",
                    f", and also swung the most, at {vol} a year.",
                )
            elif wild:
                heads.insert(
                    0,
                    self.t(
                        f"{bs} {top_vi}, {ws} biến động nhất", f"{bs} {top_en}, {ws} swung most"
                    ),
                )
                narration += clause + self.t(
                    f". {ws} biến động mạnh nhất, ở mức {vol} mỗi năm.",
                    f". {ws} swung the most, at {vol} a year.",
                )
            else:
                heads.insert(0, self.t(f"{bs} {top_vi}", f"{bs} {top_en}"))
                narration += clause + "."
        elif wild:
            heads.insert(0, self.t(f"{ws} biến động mạnh nhất", f"{ws} swung most"))
            narration += self.t(
                f" {ws} biến động mạnh nhất, ở mức {vol} mỗi năm.",
                f" {ws} swung the most, at {vol} a year.",
            )
        return [
            self.make(
                "table",
                "table",
                self.fit(heads),
                narration,
                {"columns": columns, "rows": rows},
                self.series_src(*(s.id for s in rows_series)),
                priority=12,
            )
        ]

    def slot_heatmap(self) -> list[_Entry]:
        corr = self.A.series_stats["_correlation"]
        labels, matrix = corr["labels"], corr["matrix"]
        pairs = [
            matrix[i][j]
            for i in range(len(labels))
            for j in range(i + 1, len(labels))
            if matrix[i][j] is not None
        ]
        if len(labels) < 3 or not pairs:
            return []
        mean = sum(pairs) / len(pairs)
        strong = [i for i in labels if i != self.sid and self.has(f"corr_{self.sid}_{i}")]
        narration = self.t(
            "Bản đồ nhiệt cho thấy tương quan lợi suất ngày giữa các chỉ số.",
            "The heatmap shows the correlation of daily returns between the series.",
        )
        used: tuple[str, ...] = tuple(labels)
        if strong:
            top = max(strong, key=lambda i: abs(self.A.fact(f"corr_{self.sid}_{i}").value))  # type: ignore[arg-type]
            tn = _short(self.by_id[top].name)
            narration += self.t(
                f" Với {self.sn}, cặp có tương quan mạnh nhất là {tn}, ở mức "
                f"{self.f(f'corr_{self.sid}_{top}')}.",
                f" For {self.sn}, the strongest pair is {tn}, at "
                f"{self.f(f'corr_{self.sid}_{top}')}.",
            )
        narration += self.t(
            " Tương quan không nói điều gì về nguyên nhân.",
            " Correlation says nothing about cause.",
        )
        heads = (
            [
                self.t("Các chỉ số phần lớn đi cùng chiều", "Most of these series move together"),
                self.t("Phần lớn đi cùng chiều", "Mostly moving together"),
            ]
            if mean >= 0.5
            else [
                self.t("Các chỉ số ít đi cùng nhau", "These series move fairly apart"),
                self.t("Ít đi cùng nhau", "Fairly apart"),
            ]
        )
        data = {
            "labels": [_short(n) for n in corr["names"]],
            "matrix": matrix,
            "scale": "corr",
        }
        return [
            self.make(
                "heatmap",
                "heatmap",
                self.fit(heads),
                narration,
                data,
                self.series_src(*used),
                priority=11,
            )
        ]

    def slot_timeline(self) -> list[_Entry]:
        links = self.A.news_links[: 3 if self.narrow else 8]
        if len(links) < 2:
            return []
        by_news = {n.id: n for n in self.brief.news}
        events = []
        for link in links:
            item = by_news[link["news_id"]]
            event: dict[str, Any] = {
                "date": link["date"],
                "label": item.headline,
            }
            if link["move"] is not None:
                event["detail"] = f"{_short(link['series_name'])} " + self.A.fmt(
                    f"news_{link['news_id']}_move", signed=True
                )
            events.append(event)
        narration = self.t(
            "Dòng thời gian gom các tin trong giai đoạn. Mỗi tin đi kèm biến động cùng ngày của "
            "chỉ số liên quan, như một sự trùng thời điểm.",
            "The timeline lines up the news of the period. Each item carries the same-day move of "
            "the related series, as a coincidence in time.",
        )
        heads = [
            self.t("Tin tức và biến động theo thời gian", "News and moves through time"),
            self.t("Tin tức theo thời gian", "News over time"),
        ]
        return [
            self.make(
                "timeline",
                "timeline",
                self.fit(heads),
                narration,
                {"events": events},
                self.src(*(n["source"] for n in links)),
                priority=13,
            )
        ]

    def slot_profiles(self) -> list[_Entry]:
        A = self.A
        entries: list[_Entry] = []
        for rank, s in enumerate(self.brief.series[:6]):
            sid = s.id
            if not A.has(f"{sid}_chg_period") or f"profile-{sid}" in self.exclude:
                continue
            n = _short(s.name)
            parts = [A.move(n, f"{sid}_chg_period")]
            tail = ""
            if A.has(f"{sid}_vol"):
                tail += self.t(
                    f" Biến động quy năm là {self.f(f'{sid}_vol')}.",
                    f" Annualised volatility is {self.f(f'{sid}_vol')}.",
                )
            if A.has(f"{sid}_maxdd"):
                tail += self.t(
                    f" Mức sụt giảm sâu nhất từ đỉnh là {self.f(f'{sid}_maxdd', magnitude=True)}.",
                    f" The deepest fall from a peak was {self.f(f'{sid}_maxdd', magnitude=True)}.",
                )
            narration = self.t(
                f"Hồ sơ của {n}: {parts[0]} trong giai đoạn.{tail}",
                f"Profile of {n}: {parts[0]} over the period.{tail}",
            )
            heads = [
                self.t(f"{parts[0]} cả giai đoạn", f"{parts[0]} over the period"),
                parts[0],
            ]
            entries.append(
                self.make(
                    f"profile-{sid}",
                    "kpi",
                    self.fit(heads),
                    narration,
                    {"items": self._kpi_items(s)},
                    self.series_src(sid),
                    priority=6 - min(rank, 5),
                    scene_id=f"{sid}-kpi",
                )
            )
            line = self._series_payload(s, window=None, keep_dates=set())
            if A.has(f"{sid}_maxdd"):
                dd = self.f(f"{sid}_maxdd", magnitude=True)
                line_heads = [
                    self.t(f"{n} từng sụt {dd} từ đỉnh", f"{n} once fell {dd} from a peak"),
                    self.t(f"{n} qua cả giai đoạn", f"{n} across the period"),
                ]
                line_narr = self.t(
                    f"Biểu đồ {n}: đáy của mức sụt giảm sâu nhất rơi vào ngày "
                    f"{self.f(f'{sid}_maxdd_date')}.",
                    f"Chart of {n}: the low of the deepest fall came on "
                    f"{self.f(f'{sid}_maxdd_date')}.",
                )
            else:
                line_heads = [self.t(f"{n} qua cả giai đoạn", f"{n} across the period")]
                line_narr = self.t(f"Biểu đồ {n} cho cả giai đoạn.", f"The chart shows {n}.")
            entries.append(
                self.make(
                    f"profile-{sid}",
                    "line",
                    self.fit(line_heads),
                    line_narr,
                    {"series": [line], "unit": s.unit},
                    self.series_src(sid),
                    builds=2,
                    priority=6 - min(rank, 5),
                    scene_id=f"{sid}-line",
                )
            )
        return entries

    def slot_method(self) -> list[_Entry]:
        narration = self.t(
            "Cách đọc các số liệu. Biến động quy năm là độ lệch chuẩn của lợi suất ngày, nhân với "
            "căn bậc hai của số phiên giao dịch trong một năm. Mức sụt giảm tối đa là khoảng cách "
            "lớn nhất từ một đỉnh xuống đáy kế tiếp. Tất cả chỉ mô tả dữ liệu quá khứ.",
            "How to read the numbers. Annualised volatility is the standard deviation of daily "
            "returns times the square root of the number of trading days in a year. Maximum "
            "drawdown is the largest fall from a peak to the next low. All of it only describes "
            "past data.",
        )
        shown = narration
        if self.narrow:  # the whole paragraph does not fit on screen
            shown = self.t(
                "Biến động năm: độ lệch chuẩn lợi suất ngày, nhân căn số phiên trong năm. Sụt "
                "giảm tối đa: từ đỉnh xuống đáy. Chỉ mô tả quá khứ.",
                "Annual volatility: daily standard deviation times the root of sessions a year. "
                "Maximum drawdown: peak to low. Past data only.",
            )
        data = {"text": shown}
        return [
            self.make(
                "method",
                "callout",
                self.t("Cách đọc các số liệu", "How to read the numbers"),
                narration,
                data,
                (),
                priority=4,
                minimum=8.0,
            )
        ]

    def slot_sources(self, others: list[_Entry]) -> list[_Entry]:
        ids: list[str] = []
        for entry in others:
            for s in entry.scene.sources:
                if s not in ids:
                    ids.append(s)
        if not ids:
            ids = [s.id for s in self.brief.sources[:1]]
        synthetic = is_synthetic(self.brief.sources)
        data: dict[str, Any] = {"items": ids}
        narration = self.t(
            "Nguồn ghi trên màn hình.",
            "Sources are on screen.",
        )
        if synthetic:
            note = self.t(
                "Dữ liệu trong video này là dữ liệu mô phỏng.",
                "The data in this video is synthetic.",
            )
            data["note"] = note
            narration += " " + note
        return [
            self.make(
                "sources",
                "sources",
                self.t("Nguồn dữ liệu", "Sources"),
                narration,
                data,
                tuple(ids),
            )
        ]

    def slot_outro(self) -> list[_Entry]:
        disclaimer = DISCLAIMER[self.lang]
        return [
            self.make(
                "outro",
                "outro",
                self.t("Thống kê, không phải khuyến nghị", "Statistics, not advice"),
                disclaimer,
                {"disclaimer": disclaimer, "credit": "VietQuant"},
                (),
            )
        ]

    # ------------------------------------------------------------------ assembly
    def assemble(self, exclude: set[str]) -> list[_Entry]:
        self.exclude = exclude
        self.used_kinds = set()
        self.insights_left = list(self.A.insights)
        entries: list[_Entry] = []
        for slot in self.template.scenes:
            if slot in ("sources", "outro"):
                continue
            if slot in exclude:
                if slot == "news":  # the news scene still claims its insight kind
                    self.used_kinds.add("news_move")
                continue
            method = getattr(self, "slot_" + slot.replace("-", "_"))
            entries.extend(method())
        entries.extend(self.slot_sources(entries))
        entries.extend(self.slot_outro())
        return entries


def _slot_names(entries: list[_Entry]) -> list[str]:
    return [e.slot for e in entries]


def plan(
    brief: Brief, analysis: Analysis | None = None, *, template: str | None = None
) -> Storyboard:
    """Build the storyboard for ``brief``; deterministic, no I/O.

    ``template`` overrides ``brief.template``.  ``analysis`` defaults to ``analyze(brief)``; one
    passed in must come from the same brief (language and date are checked).  Optional scenes are
    dropped, least important first, until the total fits ``brief.target_seconds`` (else the
    template's maximum, capped by the platform's limit).
    """
    name = template or brief.template
    if name not in TEMPLATES:
        raise VideoError(f"plan.template: {name!r} is not one of {', '.join(TEMPLATES)}")
    tpl = TEMPLATES[name]
    if analysis is None:
        analysis = analyze(brief)
    if analysis.lang != brief.lang or analysis.as_of != brief.as_of:
        raise VideoError("plan.analysis: it was made from a different brief (lang or as_of differ)")
    planner = _Planner(brief, analysis, tpl)
    if name == "news_brief" and not planner.news:
        raise VideoError(
            "plan.template: news_brief needs at least one news item with data on or after its "
            "date; add news to the brief or pick another template"
        )
    platform_max = float(PLATFORMS[brief.platform]["max_seconds"])
    limit = min(brief.target_seconds or tpl.max_seconds, platform_max)
    exclude: set[str] = set()
    notes: list[str] = []
    reduce_priority = 45 if name == "news_brief" else 18
    while True:
        entries = planner.assemble(exclude)
        total = sum(e.scene.duration for e in entries)
        if total <= limit:
            break
        options: list[tuple[int, int, str]] = []  # (priority, -position, action)
        for position, entry in enumerate(entries):
            if entry.priority is None or (entry.slot == "news" and planner.news_limit > 1):
                continue
            options.append((entry.priority, -position, entry.slot))
        if any(e.slot == "news" for e in entries) and planner.news_limit > 1:
            options.append((reduce_priority, 0, "reduce-news"))
        if not options:
            break
        action = min(options)[2]
        if action == "reduce-news":
            planner.news_limit -= 1
            planner.news = planner._select_news()
            notes.append(f"kept {len(planner.news)} news item(s) to fit {limit:g} s")
        else:
            exclude.add(action)
            notes.append(f"dropped scene {action!r} to fit {limit:g} s")
    if total > limit:
        notes.append(f"total {total:.1f} s is over the {limit:g} s limit with only required scenes")
    if total < tpl.min_seconds:
        notes.append(
            f"total {total:.1f} s is under the {name} target of {tpl.min_seconds:g}-"
            f"{tpl.max_seconds:g} s: the brief has too little data for more scenes"
        )
    meta: dict[str, Any] = {
        "brief_sha256": brief.sha256(),
        "template": name,
        "generator": GENERATOR,
        "synthetic": is_synthetic(brief.sources),
        "analysis_warnings": list(analysis.warnings),
        "notes": notes,
    }
    return Storyboard(
        title=brief.title,
        lang=brief.lang,
        format=brief.format,
        platform=brief.platform,
        theme=brief.theme,
        as_of=brief.as_of,
        scenes=tuple(e.scene for e in entries),
        facts=tuple(analysis.facts) + tuple(planner.quoted),
        sources=brief.sources,
        meta=meta,
    )
