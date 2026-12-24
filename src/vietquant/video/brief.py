"""The brief: the JSON an AI agent hands to VietQuant to make a finance explainer video.

An agent (Claude Code, Codex, ...) collects market data and the latest news with its own tools
and writes one JSON document, the *brief*: a title, a language, the series to talk about (daily
observations, one marked ``subject``), the news items it found, and the sources both came from.
:func:`parse_brief` validates it strictly and returns an immutable :class:`Brief`;
:data:`BRIEF_SCHEMA` is the JSON Schema (draft 2020-12) an agent can read to write one.

Defaults are explicit and documented, never guessed: ``platform`` ``generic``; ``theme``
``dark``; ``template`` ``market_wrap``; ``format`` the template's preferred canvas when the
platform accepts it, else the platform's first; ``as_of`` the latest date of any series.  Every
other optional field defaults to empty.  Everything else invalid raises
:class:`~vietquant.video.storyboard.VideoError` naming the field: unknown fields, non-ISO dates,
unsorted or duplicated dates, NaN or infinite values, fewer than two points, more than 20
series, 5000 points or 40 news items, unknown source or series ids, a format the platform does
not accept, and any observation or news item dated after ``as_of`` (no look-ahead).

Honest limits: the parser checks shape and consistency, not truth.  It cannot tell whether the
numbers or the headlines are real; the sources the agent lists are what the video will cite.
:func:`example_brief` is generated, synthetic data and says so everywhere it can.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

from vietquant.studio.facts import LANGS
from vietquant.video.storyboard import (
    FORMATS,
    PLATFORMS,
    THEMES,
    Source,
    VideoError,
    _choice,
    _get,
    _ident,
    _keys,
    _source,
    _text,
)

__all__ = [
    "BRIEF_SCHEMA",
    "MAX_NEWS",
    "MAX_POINTS",
    "MAX_SERIES",
    "ROLES",
    "TEMPLATE_NAMES",
    "Brief",
    "NewsItem",
    "Series",
    "example_brief",
    "is_synthetic",
    "parse_brief",
    "published_date",
    "published_datetime",
]

MAX_SERIES = 20
MAX_POINTS = 5000
MAX_NEWS = 40
ROLES = ("subject", "benchmark", "peer")
#: template names accepted by the brief; :data:`vietquant.video.plan.TEMPLATES` has the same keys
TEMPLATE_NAMES = ("market_wrap", "news_brief", "explainer", "deep_dive")
_TEMPLATE_FORMAT = {
    "market_wrap": "portrait",
    "news_brief": "portrait",
    "explainer": "landscape",
    "deep_dive": "landscape",
}
_SERIES_ID_MAX = 20
_NEWS_ID_MAX = 24
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_PUBLISHED = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:\d{2})?)?$")


@dataclass(frozen=True)
class Series:
    """One time series of observations (one per trading day, ascending)."""

    id: str
    name: str
    unit: str
    points: tuple[tuple[date, float], ...]
    source: str
    role: str = "peer"


@dataclass(frozen=True)
class NewsItem:
    """One news item the agent found; ``published`` is an ISO date or datetime as written."""

    id: str
    headline: str
    source: str
    published: str
    summary: str = ""
    url: str = ""
    series: tuple[str, ...] = ()


@dataclass(frozen=True)
class Brief:
    title: str
    lang: str
    format: str
    platform: str
    theme: str
    as_of: date
    template: str
    series: tuple[Series, ...]
    news: tuple[NewsItem, ...]
    sources: tuple[Source, ...]
    notes: tuple[str, ...] = ()
    audience: str = ""
    target_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Canonical JSON-ready form; ``parse_brief(brief.to_dict())`` equals the brief."""
        return {
            "title": self.title,
            "lang": self.lang,
            "format": self.format,
            "platform": self.platform,
            "theme": self.theme,
            "as_of": self.as_of.isoformat(),
            "template": self.template,
            "series": [
                {
                    "id": s.id,
                    "name": s.name,
                    "unit": s.unit,
                    "role": s.role,
                    "source": s.source,
                    "points": [[d.isoformat(), v] for d, v in s.points],
                }
                for s in self.series
            ],
            "news": [
                {
                    "id": n.id,
                    "headline": n.headline,
                    "source": n.source,
                    "published": n.published,
                    "summary": n.summary,
                    "url": n.url,
                    "series": list(n.series),
                }
                for n in self.news
            ],
            "sources": [
                {
                    "id": s.id,
                    "name": s.name,
                    "url": s.url,
                    "published": s.published,
                    "accessed": s.accessed,
                }
                for s in self.sources
            ],
            "notes": list(self.notes),
            "audience": self.audience,
            "target_seconds": self.target_seconds,
        }

    def sha256(self) -> str:
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def subject(self) -> Series:
        for item in self.series:
            if item.role == "subject":
                return item
        raise VideoError("brief.series: no series has role 'subject'")  # unreachable if parsed

    def benchmark(self) -> Series | None:
        for item in self.series:
            if item.role == "benchmark":
                return item
        return None


_SYNTHETIC_WORDS = ("synthetic", "mô phỏng", "giả lập")


def says_synthetic(text: str) -> bool:
    """True when ``text`` calls data synthetic, in English or Vietnamese."""
    folded = unicodedata.normalize("NFC", text).casefold()
    return any(word in folded for word in _SYNTHETIC_WORDS)


def is_synthetic(sources: tuple[Source, ...] | list[Source]) -> bool:
    """True when any source name says the data is synthetic (:func:`says_synthetic`)."""
    return any(says_synthetic(s.name) for s in sources)


def published_date(published: str) -> date:
    """Calendar date of an ISO ``published`` string as written (no time-zone conversion)."""
    return date.fromisoformat(published[:10])


def published_datetime(published: str) -> datetime:
    """Naive UTC datetime of an ISO ``published`` string; a bare date is midnight."""
    if len(published) == 10:
        return datetime.fromisoformat(published)
    moment = datetime.fromisoformat(published)
    if moment.tzinfo is not None:
        moment = moment.astimezone(UTC).replace(tzinfo=None)
    return moment


# --------------------------------------------------------------------------- parsing


def _iso_date(value: Any, where: str) -> date:
    if not isinstance(value, str) or not _DATE.match(value):
        raise VideoError(f"{where}: {value!r} is not an ISO date such as 2026-12-03")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise VideoError(f"{where}: {value!r} is not a real calendar date") from None


def _points(raw: Any, where: str) -> tuple[tuple[date, float], ...]:
    if not isinstance(raw, list) or not 2 <= len(raw) <= MAX_POINTS:
        raise VideoError(f"{where}: a list of 2 to {MAX_POINTS} [date, value] pairs")
    points: list[tuple[date, float]] = []
    for i, pair in enumerate(raw):
        spot = f"{where}[{i}]"
        if not isinstance(pair, list | tuple) or len(pair) != 2:
            raise VideoError(f"{spot}: expected [date, value]")
        day = _iso_date(pair[0], f"{spot}[0]")
        value = pair[1]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise VideoError(f"{spot}[1]: expected a number, got {value!r}")
        if not math.isfinite(float(value)):
            raise VideoError(f"{spot}[1]: NaN and infinity are not allowed (omit the day)")
        if points and day <= points[-1][0]:
            order = "duplicated" if day == points[-1][0] else "not in ascending order"
            raise VideoError(f"{spot}[0]: date {day.isoformat()} is {order}")
        points.append((day, float(value)))
    return tuple(points)


def _series(raw: Any, i: int, source_ids: set[str]) -> Series:
    where = f"series[{i}]"
    obj = _keys(raw, {"id", "name", "unit", "points", "source", "role"}, where)
    sid = _ident(_get(obj, "id", where), f"{where}.id")
    if len(sid) > _SERIES_ID_MAX:
        raise VideoError(f"{where}.id: at most {_SERIES_ID_MAX} characters")
    source = _ident(_get(obj, "source", where), f"{where}.source")
    if source not in source_ids:
        raise VideoError(f"{where}.source: {source!r} is not an id in sources")
    return Series(
        id=sid,
        name=_text(_get(obj, "name", where), f"{where}.name", empty=False, limit=80),
        unit=_text(obj.get("unit", ""), f"{where}.unit", limit=40),
        points=_points(_get(obj, "points", where), f"{where}.points"),
        source=source,
        role=_choice(obj.get("role", "peer"), ROLES, f"{where}.role"),
    )


def _news(raw: Any, i: int, source_ids: set[str], series_ids: set[str]) -> NewsItem:
    where = f"news[{i}]"
    obj = _keys(raw, {"id", "headline", "source", "published", "summary", "url", "series"}, where)
    nid = _ident(_get(obj, "id", where), f"{where}.id")
    if len(nid) > _NEWS_ID_MAX:
        raise VideoError(f"{where}.id: at most {_NEWS_ID_MAX} characters")
    source = _ident(_get(obj, "source", where), f"{where}.source")
    if source not in source_ids:
        raise VideoError(f"{where}.source: {source!r} is not an id in sources")
    published = _text(_get(obj, "published", where), f"{where}.published", limit=40)
    if not _PUBLISHED.match(published):
        raise VideoError(
            f"{where}.published: ISO date or datetime such as 2026-12-03T09:30:00+07:00"
        )
    try:
        published_datetime(published)
    except ValueError:
        raise VideoError(f"{where}.published: {published!r} is not a real date") from None
    url = _text(obj.get("url", ""), f"{where}.url", limit=2000)
    if url and not url.startswith(("https://", "http://")):
        raise VideoError(f"{where}.url: must start with https:// or http://")
    refs = obj.get("series", [])
    if not isinstance(refs, list):
        raise VideoError(f"{where}.series: expected a list of series ids")
    for ref in refs:
        if ref not in series_ids:
            raise VideoError(f"{where}.series: {ref!r} is not a series id")
    return NewsItem(
        id=nid,
        headline=_text(_get(obj, "headline", where), f"{where}.headline", empty=False, limit=300),
        source=source,
        published=published,
        summary=_text(obj.get("summary", ""), f"{where}.summary", limit=1000),
        url=url,
        series=tuple(refs),
    )


def _unique(values: list[str], what: str) -> None:
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise VideoError(f"brief: duplicate {what} id {value!r}")
        seen.add(value)


def parse_brief(obj: Any) -> Brief:
    """Validate a brief dict and return a :class:`Brief`; :class:`VideoError` names the field."""
    top = _keys(
        obj,
        {
            "title",
            "lang",
            "format",
            "platform",
            "theme",
            "as_of",
            "template",
            "series",
            "news",
            "sources",
            "notes",
            "audience",
            "target_seconds",
        },
        "brief",
    )
    title = _text(_get(top, "title", "brief"), "brief.title", empty=False, limit=200)
    lang = _choice(_get(top, "lang", "brief"), LANGS, "brief.lang")
    platform = _choice(top.get("platform", "generic"), tuple(PLATFORMS), "brief.platform")
    template = _choice(top.get("template", "market_wrap"), TEMPLATE_NAMES, "brief.template")
    allowed = PLATFORMS[platform]["formats"]
    if "format" in top:
        fmt = _choice(top["format"], tuple(FORMATS), "brief.format")
        if fmt not in allowed:
            raise VideoError(f"brief.format: {platform} takes {', '.join(allowed)}, not {fmt}")
    else:
        preferred = _TEMPLATE_FORMAT[template]
        fmt = preferred if preferred in allowed else allowed[0]
    theme = _choice(top.get("theme", "dark"), THEMES, "brief.theme")

    raw_sources = _get(top, "sources", "brief")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise VideoError("brief.sources: a non-empty list of {id, name, ...}")
    sources = tuple(_source(raw, i) for i, raw in enumerate(raw_sources))
    _unique([s.id for s in sources], "source")
    source_ids = {s.id for s in sources}

    raw_series = _get(top, "series", "brief")
    if not isinstance(raw_series, list) or not 1 <= len(raw_series) <= MAX_SERIES:
        raise VideoError(f"brief.series: a list of 1 to {MAX_SERIES} series")
    series = tuple(_series(raw, i, source_ids) for i, raw in enumerate(raw_series))
    _unique([s.id for s in series], "series")
    series_ids = {s.id for s in series}
    for role in ("subject", "benchmark"):
        count = sum(1 for s in series if s.role == role)
        if count > 1:
            raise VideoError(f"brief.series: at most one series may have role {role!r}")
    if not any(s.role == "subject" for s in series):
        raise VideoError("brief.series: exactly one series must have role 'subject'")

    raw_news = top.get("news", [])
    if not isinstance(raw_news, list) or len(raw_news) > MAX_NEWS:
        raise VideoError(f"brief.news: a list of at most {MAX_NEWS} items")
    news = tuple(_news(raw, i, source_ids, series_ids) for i, raw in enumerate(raw_news))
    _unique([n.id for n in news], "news")

    last_day = max(s.points[-1][0] for s in series)
    as_of = _iso_date(top["as_of"], "brief.as_of") if "as_of" in top else last_day
    for s in series:
        if s.points[-1][0] > as_of:
            raise VideoError(
                f"brief.series[{s.id}].points: {s.points[-1][0].isoformat()} is after "
                f"as_of {as_of.isoformat()}"
            )
    for n in news:
        if published_date(n.published) > as_of:
            raise VideoError(f"brief.news[{n.id}].published: after as_of {as_of.isoformat()}")

    raw_notes = top.get("notes", [])
    if not isinstance(raw_notes, list):
        raise VideoError("brief.notes: expected a list of text")
    notes = tuple(_text(n, f"brief.notes[{i}]", limit=500) for i, n in enumerate(raw_notes))
    target = top.get("target_seconds")
    if target is not None and (
        isinstance(target, bool)
        or not isinstance(target, int | float)
        or not (math.isfinite(target) and 10 <= target <= 3600)
    ):
        raise VideoError("brief.target_seconds: null or seconds from 10 to 3600")
    if target is not None and target > PLATFORMS[platform]["max_seconds"]:
        raise VideoError(
            f"brief.target_seconds: {platform} accepts at most "
            f"{PLATFORMS[platform]['max_seconds']:g} seconds"
        )
    return Brief(
        title=title,
        lang=lang,
        format=fmt,
        platform=platform,
        theme=theme,
        as_of=as_of,
        template=template,
        series=series,
        news=news,
        sources=sources,
        notes=notes,
        audience=_text(top.get("audience", ""), "brief.audience", limit=300),
        target_seconds=None if target is None else float(target),
    )


# --------------------------------------------------------------------------- schema


def _schema() -> dict[str, Any]:
    source_id = {
        "type": "string",
        "pattern": "^[a-z0-9][a-z0-9_-]{0,47}$",
        "description": "Lower-case id: letters, digits, '_' or '-'.",
    }
    iso_date = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://vietquant.dev/schema/video-brief.json",
        "title": "VietQuant video brief",
        "description": (
            "Input of `vietquant video`: the market data and news an agent collected for one "
            "finance or quant explainer video. VietQuant analyses it, writes the narration and "
            "designs the frames. Everything is statistics about the past: never put advice, "
            "recommendations or return promises in titles, headlines or summaries. Every number "
            "the video shows must come from the series or be quoted from a news headline. "
            "Unknown fields are rejected."
        ),
        "type": "object",
        "additionalProperties": False,
        "required": ["title", "lang", "series", "sources"],
        "properties": {
            "title": {
                "type": "string",
                "minLength": 1,
                "maxLength": 200,
                "description": "Video title. If the data is synthetic, say so here.",
            },
            "lang": {
                "enum": list(LANGS),
                "description": "Language of the whole video: narration, captions, frames.",
            },
            "platform": {
                "enum": list(PLATFORMS),
                "default": "generic",
                "description": (
                    "Where it will be published; sets accepted formats and the longest length "
                    "(shorts 180 s, reels 180 s, x 140 s, tiktok 600 s, youtube 1800 s)."
                ),
            },
            "format": {
                "enum": list(FORMATS),
                "description": (
                    "Canvas: landscape 1920x1080, portrait 1080x1920, square 1080x1080, feed "
                    "1080x1350. Must be accepted by the platform. Default: the template's "
                    "preferred canvas (portrait for market_wrap/news_brief, landscape for "
                    "explainer/deep_dive) when the platform takes it."
                ),
            },
            "theme": {
                "enum": list(THEMES),
                "default": "dark",
                "description": "Colour theme of the frames.",
            },
            "as_of": {
                **iso_date,
                "description": (
                    "Date the video speaks about. No observation or news item may be dated "
                    "after it. Default: the latest date of any series."
                ),
            },
            "template": {
                "enum": list(TEMPLATE_NAMES),
                "default": "market_wrap",
                "description": (
                    "market_wrap: 45-75 s vertical wrap of the subject. news_brief: up to 45 s, "
                    "news and what moved. explainer: 2-4 min landscape with table, heatmap and "
                    "timeline. deep_dive: 4-8 min landscape, one profile per series."
                ),
            },
            "series": {
                "type": "array",
                "minItems": 1,
                "maxItems": MAX_SERIES,
                "description": (
                    "Daily observations to analyse. Exactly one has role 'subject' (what the "
                    "video is about); at most one has role 'benchmark' (what it is compared "
                    "with). The whole span you provide is 'the period': trim it to the window "
                    "the video talks about."
                ),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "name", "points", "source"],
                    "properties": {
                        "id": {
                            "type": "string",
                            "pattern": "^[a-z0-9][a-z0-9_-]{0,19}$",
                            "description": "Short lower-case id, at most 20 characters.",
                        },
                        "name": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 80,
                            "description": "Display name, e.g. 'VN-Index'. Keep it short.",
                        },
                        "unit": {
                            "type": "string",
                            "maxLength": 40,
                            "description": (
                                "Unit of the values, e.g. 'points', 'VND'. Use '%' for a rate "
                                "such as a yield: changes are then reported in percentage "
                                "points instead of percent."
                            ),
                        },
                        "role": {"enum": list(ROLES), "default": "peer"},
                        "source": {
                            **source_id,
                            "description": "Id of the entry in `sources` the data came from.",
                        },
                        "points": {
                            "type": "array",
                            "minItems": 2,
                            "maxItems": MAX_POINTS,
                            "description": (
                                "[date, value] pairs, strictly ascending dates, one per trading "
                                "day, finite numbers (omit a day rather than writing NaN). "
                                "Prefer closing levels; at least 60 points enable the z-score."
                            ),
                            "items": {
                                "type": "array",
                                "prefixItems": [iso_date, {"type": "number"}],
                                "minItems": 2,
                                "maxItems": 2,
                            },
                        },
                    },
                },
            },
            "news": {
                "type": "array",
                "maxItems": MAX_NEWS,
                "default": [],
                "description": (
                    "News items found for the period. The video states which market move "
                    "coincided with each one; it never claims the news caused the move. Write "
                    "headlines neutrally, without advice."
                ),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "headline", "source", "published"],
                    "properties": {
                        "id": {
                            "type": "string",
                            "pattern": "^[a-z0-9][a-z0-9_-]{0,23}$",
                            "description": "Short lower-case id, at most 24 characters.",
                        },
                        "headline": {"type": "string", "minLength": 1, "maxLength": 300},
                        "source": {
                            **source_id,
                            "description": "Id of the publisher in `sources`.",
                        },
                        "published": {
                            "type": "string",
                            "description": (
                                "ISO date or datetime, e.g. 2026-12-03 or "
                                "2026-12-03T09:30:00+07:00. Not after as_of."
                            ),
                        },
                        "summary": {"type": "string", "maxLength": 1000},
                        "url": {"type": "string", "pattern": "^https?://"},
                        "series": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": (
                                "Ids of the series the item is about; the first is used to "
                                "measure the move. Default: the subject."
                            ),
                        },
                    },
                },
            },
            "sources": {
                "type": "array",
                "minItems": 1,
                "description": ("Every publisher or data vendor used; shown on the sources scene."),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "name"],
                    "properties": {
                        "id": source_id,
                        "name": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 200,
                            "description": (
                                "Display name. Synthetic data MUST contain the word "
                                "'Synthetic' so the video is flagged."
                            ),
                        },
                        "url": {"type": "string", "pattern": "^https?://"},
                        "published": {"type": "string", "maxLength": 40},
                        "accessed": {"type": "string", "maxLength": 40},
                    },
                },
            },
            "notes": {
                "type": "array",
                "items": {"type": "string", "maxLength": 500},
                "description": "Caveats for the editor, e.g. 'synthetic data'.",
            },
            "audience": {
                "type": "string",
                "maxLength": 300,
                "description": "Who the video is for; informs tone only.",
            },
            "target_seconds": {
                "type": ["number", "null"],
                "minimum": 10,
                "maximum": 3600,
                "description": (
                    "Wanted length. The planner drops its least important scenes to fit; "
                    "null uses the template's own range."
                ),
            },
        },
    }


BRIEF_SCHEMA: dict[str, Any] = _schema()


# --------------------------------------------------------------------------- example

_EXAMPLE_TEXT = {
    "vi": {
        "title": "Chứng khoán Việt Nam ba tháng qua (dữ liệu mô phỏng)",
        "audience": "Nhà đầu tư cá nhân muốn đọc thống kê thị trường",
        "note": "Dữ liệu mô phỏng cho mục đích minh họa, không phải số liệu thị trường thật.",
        "vnindex": "VN-Index (mô phỏng)",
        "vn30": "VN30 (mô phỏng)",
        "banks": "Nhóm NH (mô phỏng)",
        "data": "Synthetic data",
        "news_src": "Synthetic news",
        "news": (
            "Tin mẫu: thanh khoản tăng mạnh đầu phiên",
            "Tin mẫu: lãi suất điều hành giữ ở mức 4,5%",
            "Tin mẫu: vốn ngoại quay lại cổ phiếu lớn",
            "Tin mẫu: ngân hàng công bố kết quả quý",
        ),
        "summary": "Bản tin mô phỏng, không có thật.",
    },
    "en": {
        "title": "Vietnam equities, the last three months (synthetic data)",
        "audience": "Retail investors who want to read market statistics",
        "note": "Synthetic data for illustration only; not real market data.",
        "vnindex": "VN-Index (synthetic)",
        "vn30": "VN30 (synthetic)",
        "banks": "Banks (synthetic)",
        "data": "Synthetic data",
        "news_src": "Synthetic news",
        "news": (
            "Sample news: turnover jumps at the open",
            "Sample news: policy rate held at 4.5%",
            "Sample news: foreign money returns to large caps",
            "Sample news: banks publish quarterly results",
        ),
        "summary": "A simulated item; it does not exist.",
    },
}


def _uniform(seed: int):
    """Deterministic uniform(0,1) stream (LCG; pure integer arithmetic, same everywhere)."""
    state = seed & 0xFFFFFFFF

    def draw() -> float:
        nonlocal state
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        return state / 4294967296.0

    return draw


def example_brief(lang: str = "vi") -> dict[str, Any]:
    """A synthetic, deterministic market-wrap brief (3 series, 4 news items) for ``lang``.

    The data are generated from a fixed integer recurrence, are labelled synthetic in the title,
    the notes and the source names, and describe no real market.  ``parse_brief`` accepts it.
    """
    if lang not in LANGS:
        raise VideoError(f"example_brief.lang: {lang!r} is not one of {', '.join(LANGS)}")
    text = _EXAMPLE_TEXT[lang]
    draw = _uniform(20261203)

    def normal() -> float:
        return sum(draw() for _ in range(12)) - 6.0

    days: list[date] = []
    day = date(2026, 9, 1)
    while day <= date(2026, 12, 3):
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    shocks = {date(2026, 10, 8): -0.021, date(2026, 11, 12): 0.017, date(2026, 11, 26): -0.012}
    levels = {"vnindex": 1650.0, "vn30": 1810.0, "banks": 1320.0}
    rows: dict[str, list[list[Any]]] = {key: [] for key in levels}
    for i, d in enumerate(days):
        market = 0.0085 * normal() + 0.0004 + shocks.get(d, 0.0)
        moves = {
            "vnindex": 0.9 * market + 0.003 * normal(),
            "vn30": 1.0 * market + 0.002 * normal(),
            "banks": 1.3 * market + 0.007 * normal(),
        }
        for key, move in moves.items():
            if i:
                levels[key] *= 1.0 + move
            rows[key].append([d.isoformat(), round(levels[key], 2)])
    news_days = (
        "2026-10-08T09:15:00+07:00",
        "2026-10-20",
        "2026-11-12T10:05:00+07:00",
        "2026-11-26",
    )
    news_series = (["vnindex"], [], ["vnindex", "vn30"], ["banks"])
    news_ids = ("swings", "policy-rate", "foreign-flow", "bank-results")
    return {
        "title": text["title"],
        "lang": lang,
        "platform": "shorts",
        "format": "portrait",
        "theme": "dark",
        "as_of": "2026-12-03",
        "template": "market_wrap",
        "series": [
            {
                "id": "vnindex",
                "name": text["vnindex"],
                "unit": "points",
                "role": "subject",
                "source": "synthetic-data",
                "points": rows["vnindex"],
            },
            {
                "id": "vn30",
                "name": text["vn30"],
                "unit": "points",
                "role": "benchmark",
                "source": "synthetic-data",
                "points": rows["vn30"],
            },
            {
                "id": "banks",
                "name": text["banks"],
                "unit": "points",
                "role": "peer",
                "source": "synthetic-data",
                "points": rows["banks"],
            },
        ],
        "news": [
            {
                "id": news_ids[i],
                "headline": text["news"][i],
                "source": "synthetic-news",
                "published": news_days[i],
                "summary": text["summary"],
                "series": news_series[i],
            }
            for i in range(4)
        ],
        "sources": [
            {"id": "synthetic-data", "name": text["data"], "published": "2026-12-03"},
            {"id": "synthetic-news", "name": text["news_src"], "published": "2026-12-03"},
        ],
        "notes": [text["note"]],
        "audience": text["audience"],
        "target_seconds": None,
    }
