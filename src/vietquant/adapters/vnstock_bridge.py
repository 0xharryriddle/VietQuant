"""Optional bridge to a user-installed ``vnstock`` for Vietnamese historical bars.

``vnstock`` is **not** a VietQuant dependency and no extra installs it: its licence
(https://vnstocks.com/policies/license, effective 2026-11-30) allows the Community features for
personal, learning and research use only and forbids redistributing the software or selling data
access built on it, so VietQuant never bundles, vendors or imports it at module level.  Install
it yourself, in your own environment, from the vnstocks.com package index::

    pip install -U --extra-index-url https://vnstocks.com/api/packages \\
        "vnstock>=6.0.0,<7" "vnstock-oapi>=0.1.0,<1"

Generation 6 (the current one; generations 4 and 5, including ``Vnstock().stock(...)``, were
discontinued on 2026-11-10) has no default data source: it connects directly to a source with
*your own* Open API key (``dnse``, ``fhsc``, ``ssi`` or ``tcbs``; store it with
``vnstock keys set <source>``) and returns ``pandas.DataFrame``s.  The bars call used here is
the documented unified one, ``Market(source).equity(symbol).ohlcv(start, end, interval)`` (and
``.index`` / ``.future`` for indices and VN30 futures).

**Units and time.**  vnstock's default (``compat="v5"``) profile reports candle prices in
thousands of VND for stocks and in points for indices and futures; stock prices are multiplied
by 1000 here (VND), the others are unchanged.  Daily and weekly candles carry a 07:00+07:00
stamp and are dated by their calendar day.  A daily bar's ``ts`` is 15:00 Vietnam time (08:00
UTC) of that day, the Vietnamese daily close of :mod:`vietquant.data.sessions`; a weekly bar's is
the Monday that opens it plus 7 days.  Intraday candles are taken to be stamped with their
*open*, so the emitted ``ts`` (bar close) is ``open + interval``.  vnstock does not state the
intraday stamp convention in the pages read: verify it against your source before use.

Nothing here was run against a real vnstock installation: ``verified`` is empty.  ``VnstockData``
has no streaming (``stream`` raises).
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from vietquant.adapters import _global as g
from vietquant.adapters.base import AdapterError, ProviderInfo
from vietquant.data.sessions import daily_close
from vietquant.runtime.events import Event, split_instrument
from vietquant.tables import Table

INSTALL = (
    "pip install -U --extra-index-url https://vnstocks.com/api/packages "
    '"vnstock>=6.0.0,<7" "vnstock-oapi>=0.1.0,<1"'
)
SOURCES = ("dnse", "fhsc", "ssi", "tcbs")

_ICT = timezone(timedelta(hours=7))  # Vietnam has no DST
_INTERVALS = {
    "1m": ("1m", 60),
    "5m": ("5m", 300),
    "15m": ("15m", 900),
    "30m": ("30m", 1800),
    "1h": ("1H", 3600),
    "1d": ("1D", 86400),
    "1w": ("1W", 604800),
}
_KINDS = {"HOSE": "equity", "HNX": "equity", "UPCOM": "equity", "HNXDS": "future", "INDEX": "index"}
_SCALES = {"equity": 1000, "future": 1, "index": 1}  # candle price unit -> VND / points


def _vnstock() -> Any:
    try:
        import vnstock
    except ImportError:
        raise AdapterError(
            f"vnstock is not installed; install it yourself with: {INSTALL}"
        ) from None
    if not hasattr(vnstock, "Market"):
        raise AdapterError(
            "the installed vnstock has no Market class: generations 4 and 5 were discontinued on "
            f"2026-11-10, install generation 6 with: {INSTALL}"
        )
    return vnstock


def _moment(value: object) -> datetime:
    """Aware datetime of a candle ``time`` (pandas Timestamp, datetime or ISO string)."""
    to_py = getattr(value, "to_pydatetime", None)
    if to_py is not None:
        value = to_py()
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.strip())
        except ValueError:
            raise AdapterError(f"vnstock candle time is not a timestamp: {value!r}") from None
    if not isinstance(value, datetime):
        raise AdapterError(f"vnstock candle time is not a timestamp: {value!r}")
    return value if value.tzinfo else value.replace(tzinfo=_ICT)


def rows_to_bars(
    records: Sequence[dict[str, Any]], scale: int, seconds: int, daily: bool
) -> list[tuple[Any, ...]]:
    """``(close, o, h, l, c, v)`` rows from vnstock OHLCV records: close = open + interval, or
    the Vietnamese daily close (15:00 ICT) of a daily candle's date."""
    rows = []
    for record in records:
        try:
            opened = _moment(record["time"])
            values = (record["open"], record["high"], record["low"], record["close"])
            volume = record["volume"]
        except KeyError as exc:
            raise AdapterError(f"vnstock OHLCV record lacks column {exc.args[0]!r}") from None
        if daily:  # daily candles carry a 07:00 stamp: date them by their calendar day
            local = opened.astimezone(_ICT)
            opened = local.replace(hour=0, minute=0, second=0, microsecond=0)
        if seconds == 86400:
            close = daily_close(opened.astimezone(_ICT).date(), "vn")
        else:
            close = opened.astimezone(UTC) + timedelta(seconds=seconds)
        o, h, low, c = (
            _scaled(v, scale, n)
            for v, n in zip(values, ("open", "high", "low", "close"), strict=True)
        )
        rows.append((close, o, h, low, c, g.dec(volume, "volume")))
    return rows


def _scaled(value: object, scale: int, field: str) -> Decimal:
    number = g.dec(value, field) * scale
    whole = number.to_integral_value()
    return whole if number == whole else number.normalize()


class VnstockData:
    """Historical bars through a user-installed ``vnstock`` (generation 6).

    ``source`` is mandatory (vnstock 6 never picks one): ``"dnse"``, ``"fhsc"``, ``"ssi"`` or
    ``"tcbs"``.  The key for that source is configured in vnstock itself, not in VietQuant.
    """

    info = ProviderInfo(
        name="vnstock",
        title="vnstock bridge (user-installed, personal/research use)",
        markets=("vn.hose", "vn.hnx", "vn.upcom", "vn.vn30f"),
        data=True,
        streaming=False,
        trading=False,
        paper_trading=False,
        requires_key=True,
        free_tier=(
            "vnstock Community is free for personal, learning and research use only; you need "
            "your own Open API key at the chosen source (dnse, fhsc, ssi, tcbs) and the source's "
            "terms apply to the data"
        ),
        terms_url="https://vnstocks.com/policies/license",
        docs_url="https://vnstocks.com/docs/vnstock/v6/gioi-thieu",
        env=(),
        extras=(),
        verified="",
        notes=(
            "vnstock is not a VietQuant dependency: install it yourself (see module docstring)",
            "licence: Community use is personal, learning and research only; no redistribution of "
            "the software or of data access built on it without written agreement",
            "generation 6 only (4 and 5 were discontinued 2026-11-10); source is mandatory",
            "stock candle prices are thousands of VND in vnstock and are multiplied by 1000",
            "bar ts = bar close; daily bars are dated by calendar day, intraday stamps are taken "
            "as the bar open (unverified); dates are sent as ISO days and filtered afterwards",
            "no streaming; the key lives in vnstock's keyring, never in VietQuant",
        ),
    )

    def __init__(self, source: str) -> None:
        if not isinstance(source, str) or source.lower() not in SOURCES:
            raise ValueError(f"source must be one of {list(SOURCES)}, got {source!r}")
        self.source = source.lower()

    def bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> Table:
        """OHLCV bars, close-stamped, prices in VND (stocks) or points.

        ``symbol`` is ``HOSE:FPT``, ``HNXDS:VN30F2612`` or ``INDEX:VNINDEX``; intervals 1m, 5m,
        15m, 30m, 1h, 1d, 1w (vnstock has no 3-minute candle).
        """
        start, end = g.check_window(start, end)
        if interval not in _INTERVALS:
            raise ValueError(f"interval must be one of {sorted(_INTERVALS)}, got {interval!r}")
        try:
            venue, ticker = split_instrument(symbol)
        except ValueError:
            raise ValueError(
                f"symbol must look like 'HOSE:FPT' (venues {sorted(_KINDS)}), got {symbol!r}"
            ) from None
        if venue not in _KINDS:
            raise ValueError(f"unknown venue {venue!r}; use one of {sorted(_KINDS)}")
        kind = _KINDS[venue]
        resolution, seconds = _INTERVALS[interval]
        vnstock = _vnstock()
        first = (start - timedelta(seconds=seconds)).astimezone(_ICT).date()
        last = end.astimezone(_ICT).date()
        try:
            node = getattr(vnstock.Market(self.source), kind)(ticker.upper())
            frame = node.ohlcv(start=first.isoformat(), end=last.isoformat(), interval=resolution)
            records = frame.to_dict("records")
        except AdapterError:
            raise
        except Exception as exc:  # vnstock raises its own typed errors (VnstockError, ...)
            raise AdapterError(f"vnstock {type(exc).__name__}: {exc}") from None
        rows = rows_to_bars(records, _SCALES[kind], seconds, interval in ("1d", "1w"))
        return g.bars_table(symbol, rows, start, end)

    def stream(self, symbols: Sequence[str], channels: Sequence[str]) -> AsyncIterator[Event]:
        raise AdapterError("vnstock is a historical-data library: it has no streaming API")

    async def close(self) -> None:
        return None
