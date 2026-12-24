"""Yahoo Finance history through the ``yfinance`` package (``providers`` extra).

Unofficial scraping of Yahoo's public endpoints: Yahoo's terms allow personal use only, give no
SLA, and the data may be delayed, revised or silently incomplete.  Treat it as a research
convenience, not a production feed; prefer a licensed provider for anything you pay or trade on.

``bars`` asks for unadjusted prices (``auto_adjust=False``) so history does not change when a
dividend is paid later (adjusted series leak future information into past bars).  Yahoo stamps a
bar with its *start* in the exchange time zone; ``ts`` is start + interval in UTC.  A daily bar of
a New York-zone symbol (US stocks, ETFs and indices) is stamped at 16:00 New York time of its
date instead, the US daily close of :mod:`vietquant.data.sessions`, so the bar engine keeps its
trading date; other daily bars keep start + 24 h (the ``"end"`` label of that module: normalize
them with ``normalize_daily(bars, "end", market)``).  Yahoo's depth limits apply: 1m about 7
days, other intraday 60 days, 1h 730 days.
There is no streaming here (Yahoo's WebSocket is undocumented); ``stream`` raises.
"""

from __future__ import annotations

import warnings
from collections.abc import AsyncIterator, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from vietquant.adapters import _global as g
from vietquant.adapters.base import AdapterError, ProviderInfo
from vietquant.data.sessions import daily_close
from vietquant.distribution import extra_install_command
from vietquant.runtime.events import Event
from vietquant.tables import Table

_INTERVALS = {"1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m", "1h": "1h", "1d": "1d"}


def _yfinance() -> Any:
    try:
        import yfinance
    except ImportError:
        raise AdapterError(
            f"the yfinance adapter needs the providers extra: {extra_install_command('providers')}"
        ) from None
    return yfinance


def frame_rows(
    frame: Any, seconds: int
) -> list[tuple[datetime, Decimal, Decimal, Decimal, Decimal, Decimal]]:
    """Rows from a yfinance history frame (tz-aware bar-start index, Open/High/Low/Close/Volume)."""
    needed = ("Open", "High", "Low", "Close", "Volume")
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise AdapterError(f"yfinance frame lacks columns {missing}")
    rows = []
    for stamp, o, h, low, c, v in zip(frame.index, *(frame[k] for k in needed), strict=True):
        if getattr(stamp, "tzinfo", None) is None:
            raise AdapterError("yfinance returned a timestamp without a time zone")
        values = (o, h, low, c)
        if any(x != x for x in values):  # NaN: Yahoo's placeholder for a missing bar
            continue
        opened = stamp.to_pydatetime()
        if seconds == 86400 and str(opened.tzinfo) == "America/New_York":
            close = daily_close(opened.date(), "us")  # the session's close, not next midnight
        else:
            close = opened + timedelta(seconds=seconds)
        rows.append(
            (
                close,
                *(g.dec(float_repr(x), "price") for x in values),
                g.dec(float_repr(v), "volume"),
            )
        )
    return rows


def float_repr(value: Any) -> str:
    """Decimal text of a Yahoo float; float32-origin values use float32's shortest form.

    Yahoo serves float32 data widened to float64 (``352.8299865722656``); those values are
    exactly representable in float32, so the shortest float32 text (``352.83``) is the value
    Yahoo meant.  Anything not exactly float32 keeps its float64 repr.
    """
    import numpy as np

    number = float(value)
    narrow = np.float32(number)
    if float(narrow) == number:
        return np.format_float_positional(narrow, unique=True, trim="-")
    return repr(number)


class YFinanceData:
    """Yahoo Finance bars via ``yfinance``; personal use, unofficial."""

    info = ProviderInfo(
        name="yfinance",
        title="Yahoo Finance via yfinance",
        markets=("us.equity", "fx.spot", "crypto.spot"),
        data=True,
        streaming=False,
        trading=False,
        paper_trading=False,
        requires_key=False,
        free_tier="no key; unofficial, rate-limited by Yahoo, intraday depth 7-730 days",
        terms_url="https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html",
        docs_url="https://ranaroussi.github.io/yfinance/",
        env=(),
        extras=("providers",),
        verified=(
            "2026-11-20: yfinance 1.7.0 Ticker('AAPL').history 1d (Nov 2026 rows) and "
            "Ticker('EURUSD=X').history 1h returned data with tz-aware indexes"
        ),
        notes=(
            "Yahoo terms: personal use only; no redistribution; no SLA",
            "unadjusted prices; ts = bar start + interval (New York daily bars: 16:00 ET close)",
        ),
    )

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        start, end = g.check_window(start, end)
        seconds = g.interval_seconds(interval, tuple(_INTERVALS))
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be a nonempty string")
        yf = _yfinance()
        try:
            with warnings.catch_warnings():
                # newer yfinance deprecates raise_errors but older ones need it
                warnings.simplefilter("ignore", DeprecationWarning)
                frame = yf.Ticker(symbol).history(
                    start=start - timedelta(seconds=seconds),
                    end=end + timedelta(seconds=1),
                    interval=_INTERVALS[interval],
                    auto_adjust=False,
                    actions=False,
                    raise_errors=True,
                )
        except Exception as exc:  # yfinance raises assorted network/parse errors
            raise AdapterError(f"yfinance history for {symbol!r} failed: {exc}") from None
        return g.bars_table(symbol, frame_rows(frame, seconds), start, end)

    def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        raise AdapterError("the yfinance adapter has no streaming; use bars()")

    async def close(self) -> None:
        return None
