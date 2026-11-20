"""Stooq daily history (CSV) for US/global equities, indices, FX and commodities.

Endpoint: ``https://stooq.com/q/d/l/?s=<symbol>&i=d&d1=YYYYMMDD&d2=YYYYMMDD``.  Daily bars only.
Symbol conventions (lower-case): ``aapl.us`` US stock, ``vod.uk`` London, ``sap.de`` Xetra,
``7203.jp`` Tokyo, ``0700.hk`` Hong Kong, ``eurusd`` FX pair, ``^spx`` / ``^dji`` / ``^ndx``
indices, ``gc.f`` futures, ``btc.v`` crypto.  A bare 1-5 letter ticker gets ``default_suffix``
(``"us"``); anything with ``.`` or ``^`` and 6-letter FX codes pass through unchanged.

Access changed in 2026: Stooq now asks for an ``apikey`` (obtained by hand in a browser with a
captcha at ``https://stooq.com/q/d/?s=aapl.us&get_apikey``; set it in ``STOOQ_API_KEY``) and
fronts the site with a JavaScript proof-of-work browser check.  This adapter does **not**
solve that check: when Stooq answers with the HTML check page instead of CSV it raises an
``AdapterError`` saying so.  Daily bars are stamped at the next 00:00 UTC after the session
date (a bar is never visible earlier than its close); FX/index rows without volume get volume 0.
"""

from __future__ import annotations

import csv
import io
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any

from vietquant.adapters import _global as g
from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters.base import AdapterError, ProviderInfo, credential
from vietquant.runtime.events import Event
from vietquant.tables import Table

KEY_ENV = "STOOQ_API_KEY"
URL = "https://stooq.com/q/d/l/"


def stooq_symbol(symbol: str, default_suffix: str = "us") -> str:
    """Normalise a user symbol to Stooq's lower-case convention (see module docstring)."""
    text = g.strip_venue(symbol, "STOOQ").strip().lower()
    if "." in text or text.startswith("^") or (len(text) == 6 and text.isalpha()):
        return text
    if 1 <= len(text) <= 5 and text.isalpha():
        return f"{text}.{default_suffix}"
    raise ValueError(
        f"cannot normalise {symbol!r}: write the Stooq symbol (aapl.us, eurusd, ^spx, ...)"
    )


def parse_csv(
    text: str, symbol: str
) -> list[tuple[datetime, Decimal, Decimal, Decimal, Decimal, Decimal]]:
    """Rows of a Stooq daily CSV; raises ``AdapterError`` for the HTML check page or no data."""
    head = text.lstrip()[:200].lower()
    if head.startswith(("<!doctype", "<html", "<")):
        raise AdapterError(
            "Stooq answered with an HTML page (browser check or API-key notice), not CSV. "
            f"Stooq now requires an apikey in {KEY_ENV} and a real browser session; this "
            "adapter does not bypass the browser check"
        )
    if head.startswith("no data") or not head:
        raise AdapterError(f"Stooq has no data for {symbol!r} in this range (or unknown symbol)")
    reader = csv.DictReader(io.StringIO(text))
    fields = {name.strip().lower(): name for name in reader.fieldnames or []}
    missing = [c for c in ("date", "open", "high", "low", "close") if c not in fields]
    if missing:
        raise AdapterError(f"Stooq CSV lacks columns {missing}; header was {list(fields)}")
    rows = []
    for line in reader:
        try:
            session = date.fromisoformat(line[fields["date"]].strip())
        except ValueError:
            raise AdapterError(f"Stooq CSV has an invalid date {line[fields['date']]!r}") from None
        close_ts = datetime(session.year, session.month, session.day, tzinfo=UTC) + timedelta(
            days=1
        )
        volume_cell = (line.get(fields["volume"]) if "volume" in fields else "") or "0"
        o, h, low, c = (g.dec(line[fields[k]], k) for k in ("open", "high", "low", "close"))
        rows.append((close_ts, o, h, low, c, g.dec(volume_cell, "volume")))
    return rows


class StooqData:
    """Daily bars from Stooq; no streaming."""

    info = ProviderInfo(
        name="stooq",
        title="Stooq daily CSV",
        markets=("us.equity", "fx.spot"),
        data=True,
        streaming=False,
        trading=False,
        paper_trading=False,
        requires_key=True,
        free_tier=(
            "free daily history for stocks/indices/FX/commodities; since 2026 an apikey from a "
            "manual captcha is required and a JS browser check fronts the site"
        ),
        terms_url="https://stooq.com/",
        docs_url="https://stooq.com/db/h/",
        env=(KEY_ENV,),
        extras=(),
        verified=(
            "2026-11-20: keyless CSV request returned the JavaScript proof-of-work browser check "
            "page (HTTP 200 HTML), no CSV; adapter reports that as an error and does not "
            "bypass it; CSV parsing is fixture-tested only"
        ),
        notes=(
            "daily bars only; ts = 00:00 UTC after the session date",
            "volume is 0 where Stooq gives none (FX, some indices)",
        ),
    )

    def __init__(self, *, default_suffix: str = "us", base_url: str = URL) -> None:
        self.default_suffix = default_suffix
        self._url = base_url
        self._limiter = RateLimiter(1.0)

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        if interval != "1d":
            raise ValueError("Stooq adapter supports interval '1d' only")
        start, end = g.check_window(start, end)
        ticker = stooq_symbol(symbol, self.default_suffix)
        params: dict[str, Any] = {
            "s": ticker,
            "i": "d",
            "d1": (start - timedelta(days=1)).strftime("%Y%m%d"),
            "d2": end.strftime("%Y%m%d"),
            "apikey": credential(KEY_ENV, required=False),
        }
        raw = request(
            "GET", self._url, params=params, headers={"Accept": "text/csv"}, limiter=self._limiter
        )
        return g.bars_table(ticker, parse_csv(raw.decode("utf-8", "replace"), ticker), start, end)

    def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        raise AdapterError("Stooq provides daily history only; it has no streaming feed")

    async def close(self) -> None:
        return None
