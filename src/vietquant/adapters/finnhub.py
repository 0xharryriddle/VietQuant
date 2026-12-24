"""Finnhub: real-time trade WebSocket and REST candles.

* Stream: ``wss://ws.finnhub.io?token=...`` pushes ``{"type":"trade","data":[{p,s,t,v,c}]}``;
  subscribe per symbol with ``{"type":"subscribe","symbol":"AAPL"}``.  Only the ``trades``
  channel exists.  Free plan limits (per Finnhub docs): 60 REST calls/min (30/s hard cap) and
  50 WebSocket symbols; US stocks, ``OANDA:EUR_USD`` style forex and ``BINANCE:BTCUSDT`` style
  crypto symbols.  The token travels in the URL as Finnhub requires, so any error text coming
  out of this module has it redacted.
* ``bars``: ``/stock/candle`` (also ``/forex/candle``, ``/crypto/candle`` via ``asset=``).
  Finnhub lists candles as **Premium**; on a free key the call fails with HTTP 403 and this
  adapter says so instead of returning partial data.  Finnhub stamps a candle with its *start*;
  ``ts`` is start + interval (the close).

Credential: ``FINNHUB_API_KEY`` (read at call time).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from vietquant.adapters import _global as g
from vietquant.adapters._http import RateLimiter, request
from vietquant.adapters._ws import RECONNECTED, stream_messages
from vietquant.adapters.base import AdapterError, ProviderInfo, credential
from vietquant.runtime.events import Event, LogEvent, TradeTick, instrument_id
from vietquant.tables import Table

KEY_ENV = "FINNHUB_API_KEY"
VENUE = "FINNHUB"
REST_URL = "https://finnhub.io/api/v1"
WS_URL = "wss://ws.finnhub.io"
_RESOLUTIONS = {"1m": "1", "5m": "5", "15m": "15", "30m": "30", "1h": "60", "1d": "D", "1w": "W"}
_ASSETS = {"stock": "/stock/candle", "forex": "/forex/candle", "crypto": "/crypto/candle"}


def parse_candles(
    payload: dict[str, Any], seconds: int
) -> list[tuple[datetime, Decimal, Decimal, Decimal, Decimal, Decimal]]:
    """Rows of a ``/candle`` response ``{s, t, o, h, l, c, v}`` (``no_data`` -> empty)."""
    status = payload.get("s")
    if status == "no_data":
        return []
    if status != "ok":
        raise AdapterError(f"Finnhub candle status {status!r}: {payload.get('error', '')}")
    columns = [payload.get(k) for k in ("t", "o", "h", "l", "c", "v")]
    arrays = [c for c in columns if isinstance(c, list)]
    if len(arrays) != len(columns) or len({len(c) for c in arrays}) != 1:
        raise AdapterError("Finnhub candle arrays are missing or differ in length")
    rows = []
    for t, o, h, low, c, v in zip(*arrays, strict=True):
        close = g.ns_to_datetime((int(g.dec(t, "t")) + seconds) * 1_000_000_000)
        rows.append(
            (close, g.dec(o, "o"), g.dec(h, "h"), g.dec(low, "l"), g.dec(c, "c"), g.dec(v, "v"))
        )
    return rows


def trade_events(message: dict[str, Any], ts_init: int) -> list[Event]:
    """Map one decoded stream message to ``TradeTick``s (ping -> none, error -> raises)."""
    kind = message.get("type")
    if kind == "error":
        raise AdapterError(f"Finnhub stream error: {message.get('msg')}")
    if kind != "trade":
        return []
    out: list[Event] = []
    for trade in message.get("data") or []:
        out.append(
            TradeTick(
                ts_event=int(g.dec(trade["t"], "t")) * 1_000_000,  # epoch milliseconds
                ts_init=ts_init,
                instrument=instrument_id(VENUE, str(trade["s"])),
                price=g.dec(trade["p"], "p"),
                size=g.dec(trade["v"], "v"),
            )
        )
    return out


class FinnhubData:
    """Finnhub trades stream and (premium) candles."""

    info = ProviderInfo(
        name="finnhub",
        title="Finnhub",
        markets=("us.equity", "fx.spot", "crypto.spot"),
        data=True,
        streaming=True,
        trading=False,
        paper_trading=False,
        requires_key=True,
        free_tier=(
            "free key: 60 REST calls/min, 50 WebSocket symbols, real-time US trades; "
            "candles are a Premium endpoint (HTTP 403 on free keys)"
        ),
        terms_url="https://finnhub.io/terms-of-service",
        docs_url="https://finnhub.io/docs/api",
        env=(KEY_ENV,),
        extras=("live",),
        verified="",
        notes=("only the trades channel; no quotes or books", "bar ts = candle start + interval"),
    )

    def __init__(
        self,
        *,
        asset: str = "stock",
        rest_url: str = REST_URL,
        ws_url: str = WS_URL,
        max_reconnects: int | None = None,
    ) -> None:
        if asset not in _ASSETS:
            raise ValueError(f"asset must be one of {sorted(_ASSETS)}")
        self.asset = asset
        self._rest = rest_url.rstrip("/")
        self._ws = ws_url
        self._max_reconnects = max_reconnects
        self._limiter = RateLimiter(1.0)

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        start, end = g.check_window(start, end)
        seconds = g.interval_seconds(interval, tuple(_RESOLUTIONS))
        token = credential(KEY_ENV)
        assert token is not None
        params = {
            "symbol": symbol,
            "resolution": _RESOLUTIONS[interval],
            "from": int((start - timedelta(seconds=seconds)).timestamp()),
            "to": int(end.timestamp()),
        }
        try:
            raw = request(
                "GET",
                f"{self._rest}{_ASSETS[self.asset]}",
                params=params,
                headers={"X-Finnhub-Token": token},
                limiter=self._limiter,
            )
        except AdapterError as exc:
            status, _ = g.http_failure(exc)
            if status == 403:
                raise AdapterError(
                    "Finnhub refused the candle request (HTTP 403): candles need a Premium "
                    "plan; free keys only get quotes, news and the trade WebSocket"
                ) from None
            raise
        return g.bars_table(symbol, parse_candles(g.loads(raw), seconds), start, end)

    async def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        if not symbols:
            raise ValueError("symbols must not be empty")
        if list(channels) != ["trades"]:
            raise AdapterError(f"Finnhub streams only the 'trades' channel, got {list(channels)}")
        token = credential(KEY_ENV)
        assert token is not None
        subscriptions = [{"type": "subscribe", "symbol": s} for s in symbols]
        try:
            async for message in stream_messages(
                f"{self._ws}?token={token}",
                subscriptions,
                decode=g.loads,
                max_reconnects=self._max_reconnects,
            ):
                if message is RECONNECTED:
                    now = g.now_ns()
                    yield LogEvent(
                        ts_event=now,
                        ts_init=now,
                        level="warning",
                        message="finnhub stream reconnected; trades in the gap are lost",
                        source="finnhub",
                    )
                    continue
                for event in trade_events(message, g.now_ns()):
                    yield event
        except AdapterError as exc:
            raise AdapterError(str(exc).replace(token, "***")) from None

    async def close(self) -> None:
        return None


__all__ = ["FinnhubData", "parse_candles", "trade_events"]
