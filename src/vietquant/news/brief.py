"""Bridge from the news store to :mod:`vietquant.video`: build a brief from stored news and bars.

An agent's video pipeline needs a *brief* (:func:`vietquant.video.brief.parse_brief`): daily
series plus the news items found.  :func:`build_brief` assembles one from a bars file and a
:class:`~vietquant.news.store.NewsStore`, with the point-in-time rule applied to both halves:

* bars are those closing on or before ``as_of`` (a date; the UTC date of each bar close is its
  day, so the series must be daily: two bars on one UTC date raise);
* news is what had been *captured* by the end of ``as_of`` (UTC), and, by default, only items
  tagged with the subject's ticker and written in the brief's language, at most ``max_news`` most
  recent ones.  Headlines are cut to 300 characters and summaries to 1000 (with ``…``), the brief
  schema's limits.

The result is validated with ``parse_brief`` before it is returned, so what comes out is a brief
the video commands accept.  The brief states what it is built from in ``notes``; whether the bars
are real or synthetic is not knowable here, so ``data_source`` (default: the file name) is what
the video will cite: say "Synthetic data" there when it is.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from datetime import UTC, date
from pathlib import Path
from typing import Any

from vietquant.core.domain import from_ns
from vietquant.news.store import NewsError, NewsStore, parse_time

__all__ = ["build_brief"]

_SLUG = re.compile(r"[^a-z0-9]+")
_TITLES = {
    "en": "{symbol}: news and price moves up to {as_of}",
    "vi": "{symbol}: tin tức và diễn biến giá đến {as_of}",
}
_NOTES = {
    "en": [
        "News: {n} item(s) from the VietQuant news store, captured at or before the end of "
        "{as_of} (UTC).",
        "Series: daily closes of {symbol} from {file}, up to {as_of}.",
    ],
    "vi": [
        "Tin tức: {n} mục từ kho tin của VietQuant, được thu thập không muộn hơn cuối ngày "
        "{as_of} (UTC).",
        "Chuỗi: giá đóng cửa hằng ngày của {symbol} từ {file}, đến {as_of}.",
    ],
}


def _slug(text: str, limit: int) -> str:
    folded = unicodedata.normalize("NFKD", text.replace("đ", "d").replace("Đ", "D"))
    plain = "".join(c for c in folded if not unicodedata.combining(c)).lower()
    slug = _SLUG.sub("-", plain).strip("-")[:limit].strip("-")
    return slug or "source"


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _points(data: Any, symbol: str, as_of: date, days: int | None) -> list[list[Any]]:
    ts, closes = data.series(symbol, "close")
    points: list[list[Any]] = []
    last: date | None = None
    for t, close in zip(ts, closes, strict=True):
        day = from_ns(t).astimezone(UTC).date()
        if day > as_of:
            break
        if last is not None and day <= last:
            raise NewsError(
                f"series {symbol}: more than one bar on {day.isoformat()} (UTC); the brief needs "
                "daily bars: resample with `vietquant data resample --rule 1d`"
            )
        points.append([day.isoformat(), float(close)])
        last = day
    if days is not None:
        if days < 2:
            raise NewsError("days: at least 2")
        points = points[-days:]
    if len(points) < 2:
        raise NewsError(f"series {symbol}: fewer than 2 daily bars on or before {as_of}")
    return points


def build_brief(
    store: NewsStore,
    series_path: str | Path,
    *,
    as_of: date,
    symbol: str | None = None,
    benchmark: str | None = None,
    lang: str = "en",
    title: str | None = None,
    tickers: Sequence[str] | None = None,
    any_ticker: bool = False,
    any_lang: bool = False,
    days: int | None = None,
    max_news: int = 10,
    platform: str = "generic",
    template: str = "news_brief",
    theme: str = "dark",
    unit: str = "",
    data_source: str | None = None,
) -> dict[str, Any]:
    """Build and validate a brief dict (see the module docstring)."""
    from vietquant.data.io import read_bars
    from vietquant.video.brief import parse_brief
    from vietquant.video.storyboard import VideoError

    if lang not in _TITLES:
        raise NewsError("lang: vi or en")
    if not isinstance(as_of, date):
        raise NewsError("as_of: a date")
    if not 0 <= max_news <= 40:
        raise NewsError("max_news: 0 to 40")
    path = Path(series_path)
    try:
        data = read_bars(path)
    except (OSError, ValueError) as exc:
        raise NewsError(f"{path}: cannot read the bars ({exc})") from None
    if symbol is None:
        if len(data.symbols) != 1:
            raise NewsError(f"symbol: the file has {', '.join(data.symbols)}; choose one")
        symbol = data.symbols[0]
    for name in (symbol, benchmark):
        if name is not None and name not in data.symbols:
            raise NewsError(f"symbol {name!r} is not in {path.name} ({', '.join(data.symbols)})")
    sid = _slug(symbol, 20)
    series = [
        {
            "id": sid,
            "name": symbol,
            "unit": unit,
            "role": "subject",
            "source": "bars",
            "points": _points(data, symbol, as_of, days),
        }
    ]
    if benchmark is not None:
        bid = _slug(benchmark, 20)
        if bid == sid:
            raise NewsError("benchmark: must differ from the subject")
        series.append(
            {
                "id": bid,
                "name": benchmark,
                "unit": unit,
                "role": "benchmark",
                "source": "bars",
                "points": _points(data, benchmark, as_of, days),
            }
        )
    first_day = date.fromisoformat(series[0]["points"][0][0])
    wanted = None if any_ticker else (list(tickers) if tickers else [symbol])
    items = (
        store.query(
            as_of,
            since=first_day,
            tickers=wanted,
            lang=None if any_lang else lang,
            limit=max_news,
        )
        if max_news
        else []
    )
    sources = [{"id": "bars", "name": data_source or f"Bars file {path.name}"}]
    source_ids: dict[str, str] = {}
    news = []
    for item in items:
        if item.source not in source_ids:
            base = _slug(item.source, 40)
            candidate, n = base, 1
            used = {"bars", *source_ids.values()}
            while candidate in used:
                n += 1
                candidate = f"{base}-{n}"
            source_ids[item.source] = candidate
            sources.append({"id": candidate, "name": item.source})
        news.append(
            {
                "id": f"n{item.id[:15]}",
                "headline": _cut(item.headline, 300),
                "source": source_ids[item.source],
                "published": parse_time(item.published_at).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "summary": _cut(item.summary, 1000),
                "url": item.url,
                "series": [sid] if symbol.upper() in item.tickers else [],
            }
        )
    raw: dict[str, Any] = {
        "title": title or _TITLES[lang].format(symbol=symbol, as_of=as_of.isoformat()),
        "lang": lang,
        "platform": platform,
        "theme": theme,
        "as_of": as_of.isoformat(),
        "template": template,
        "series": series,
        "news": news,
        "sources": sources,
        "notes": [
            note.format(n=len(news), as_of=as_of.isoformat(), symbol=symbol, file=path.name)
            for note in _NOTES[lang]
        ],
    }
    try:
        return parse_brief(raw).to_dict()
    except VideoError as exc:
        raise NewsError(f"brief: {exc}") from None
