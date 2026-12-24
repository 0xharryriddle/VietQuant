"""FRED (St. Louis Fed) macro series: ``series(...)`` returns ``date, value, realtime_start``.

FRED is not price data, so ``bars`` raises ``AdapterError`` rather than inventing OHLCV; use
:meth:`FredData.series`.  ``api_key`` comes from ``FRED_API_KEY`` (free, 120 requests/min).

Causality: a FRED observation dated 2026-09-30 may only have been published weeks later and
revised since.  Each row carries ``realtime_start``, the first day inside the requested
real-time window on which the value was current.  The default window is today only, so every
row then carries today's date and the latest revised values, which are look-ahead for
historical decisions.  Pass ``realtime_start``/``realtime_end`` (vintage dates) to get values as
known on past days; a window over several vintages returns one row per vintage, oldest first.
Missing observations (FRED's ``"."``) are dropped, not filled.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from vietquant.adapters import _global as g
from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError, ProviderInfo, credential
from vietquant.runtime.events import Event
from vietquant.tables import Table

KEY_ENV = "FRED_API_KEY"
URL = "https://api.stlouisfed.org/fred/series/observations"


def parse_observations(payload: dict[str, Any]) -> list[tuple[date, Decimal, date]]:
    """``(date, value, realtime_start)`` rows; ``"."`` (missing) rows are skipped."""
    observations = payload.get("observations")
    if not isinstance(observations, list):
        raise AdapterError(f"FRED response lacks 'observations': {payload.get('error_message')}")
    rows = []
    for item in observations:
        if item["value"] == ".":
            continue
        try:
            when = date.fromisoformat(item["date"])
            known = date.fromisoformat(item["realtime_start"])
        except (KeyError, ValueError):
            raise AdapterError(f"FRED observation has an invalid date: {item!r}") from None
        rows.append((when, g.dec(item["value"], "value"), known))
    return rows


class FredData:
    """FRED series observations."""

    info = ProviderInfo(
        name="fred",
        title="FRED macro series",
        markets=(),
        data=True,
        streaming=False,
        trading=False,
        paper_trading=False,
        requires_key=True,
        free_tier="free API key; 120 requests/min; macro series, not prices",
        terms_url="https://fred.stlouisfed.org/docs/api/terms_of_use.html",
        docs_url="https://fred.stlouisfed.org/docs/api/fred/series_observations.html",
        env=(KEY_ENV,),
        extras=(),
        verified="",
        notes=(
            "use series(); bars() raises because macro series are not OHLCV",
            "rows carry realtime_start; with the default window it is today, so pass "
            "realtime_start/realtime_end to respect publication dates",
        ),
    )

    def __init__(self, *, base_url: str = URL) -> None:
        self._url = base_url
        self._limiter = RateLimiter(2.0)

    def series(
        self,
        series_id: str,
        start: date | datetime | None = None,
        end: date | datetime | None = None,
        *,
        realtime_start: date | None = None,
        realtime_end: date | None = None,
    ) -> Table:
        """Observations of ``series_id`` (e.g. ``"DGS10"``, ``"CPIAUCSL"``) by date, then by
        ``realtime_start``."""
        if not isinstance(series_id, str) or not series_id.strip():
            raise ValueError("series_id must be a nonempty string")
        key = credential(KEY_ENV)
        params: dict[str, Any] = {
            "series_id": series_id.strip(),
            "api_key": key,
            "file_type": "json",
            "observation_start": _day(start, "start"),
            "observation_end": _day(end, "end"),
            "realtime_start": _day(realtime_start, "realtime_start"),
            "realtime_end": _day(realtime_end, "realtime_end"),
        }
        raw = request("GET", self._url, params=params, limiter=self._limiter)
        rows = sorted(parse_observations(g.loads(raw)), key=lambda r: (r[0], r[2]))
        return Table(
            {
                "date": [r[0] for r in rows],
                "value": [r[1] for r in rows],
                "realtime_start": [r[2] for r in rows],
            },
            name=params["series_id"],
        )

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        raise AdapterError(
            "FRED series are macro data, not OHLCV bars; call FredData.series(series_id, ...)"
        )

    def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        raise AdapterError("FRED has no streaming feed")

    async def close(self) -> None:
        return None


def _day(value: date | datetime | None, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, date):
        raise ValueError(f"{field} must be a date or datetime")
    return value.date().isoformat() if isinstance(value, datetime) else value.isoformat()
