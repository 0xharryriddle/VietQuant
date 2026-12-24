"""Load real Vietnamese market data into a :class:`~vietquant.studio.panel.MarketDataset`.

Three sources: SSI FastConnect (:func:`fetch_ssi`, richest: foreign flows, room, sector, index
breadth), DNSE OHLCV bars (:func:`fetch_dnse`, prices only) and CSV files (:func:`from_csv`).
All network code takes an injectable client, so the tests run offline against synthetic JSON
shaped like the documented replies.

Unverified assumptions about SSI (no API key was available; endpoints and fields mirror the
official SDK ``SSI-Securities-Inc/ssi-sdk-python`` and its docs, nothing here was run against
the live service):

* ``GET /api/v3/data/securitiesSummary`` takes ``from``/``to`` as ``YYYY/MM/DD`` plus exactly one
  of ``symbol``/``index`` and ``pageIndex``/``pageSize``, and answers
  ``{"data": [...], "pagesCount": n}``.  Fields read: ``symbol``, ``tradingDate``, ``open``,
  ``high``, ``low``, ``close``, ``totalMatch`` (shares), ``totalMatchValue`` (VND),
  ``totalForeignBuyValue``, ``totalForeignSellValue``, ``remainForeignRoom`` (shares),
  ``refPrice``, ``ceiling``, ``floor``.  The SDK says the last three are *not* sent by this
  endpoint: when absent or zero the reference is derived as the previous close within the
  fetched range (wrong on ex-dividend days and blank on the first day) and ceiling/floor are
  computed from the venue band rules.
* Prices are in **thousands of VND** (``REST_PRICE_SCALE``) and are multiplied by 1000; values
  and volumes are taken as given (VND, shares).  Pass ``price_scale=1`` if a reply is in VND.
* ``tradingDate`` may be ``dd/MM/yyyy``, ``yyyy/MM/dd``, ``yyyy-MM-dd`` or ``yyyyMMdd``,
  optionally followed by a time; ``MM/dd/yyyy`` is *not* accepted (ambiguous with dd/MM).
* ``GET /api/v3/data/securitiesByBoard`` (``symbol`` or ``index`` filter, a bare list or
  ``{"data": [...]}``) gives ``board`` (HOSE/HNX/UPCOM), ``icbName`` and ``listedShare``.
* ``GET /api/v3/data/indexSummary`` (``index``, ``tradingDate`` as ``YYYY/MM/DD``) is queried
  once per weekday that is not a Vietnamese holiday, so a long range means many requests; it
  gives ``indexValue``, ``totalMatch``, ``totalMatchValue``, ``totalAdvanceStock``,
  ``totalDeclineStock``, ``totalNoChangeStock``, ``totalCeilingStock``, ``totalFloorStock`` and
  ``netPurchasesForeignValue``.  Index open/high/low are not provided (``None``).
* Authentication is the repository's SSI adapter (``SSI_API_KEY`` / ``SSI_API_SECRET``).

DNSE limits: only OHLCV is available.  ``ref`` is the previous close, so it is **not** adjusted
on ex-rights days (and the first requested day gets a reference from a short look-back); ceiling
and floor are derived from it with the HOSE/HNX/UPCoM band rules and ignore first-day and
long-suspension wide bands; value, foreign columns, sector and listed shares are ``None``.  The
adapter stamps a daily bar at the Vietnamese close (15:00 Vietnam time) of its trading date, so a
bar is dated by the Vietnam-time date of its stamp (:func:`vietquant.data.sessions.session_date`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.adapters.ssi import (
    _BOARD_VENUES,
    API_URL,
    REST_PRICE_SCALE,
    _Api,
    _page_rows,
    _Session,
)
from vietquant.core.domain import to_ns
from vietquant.data.io import read_table
from vietquant.data.sessions import DailyLabel, daily_clock, session_date
from vietquant.markets import vn
from vietquant.markets.vn_calendar import vn_is_holiday
from vietquant.markets.vn_history import HNX_TO_HOSE_DATE
from vietquant.studio.panel import (
    INDEX_COLUMNS,
    PANEL_COLUMNS,
    VENUES,
    MarketDataset,
    check_shares,
    check_vnd_prices,
    ungrouped,
)
from vietquant.tables import Table

_ICT = timezone(timedelta(hours=7))
_MAX_PAGES = 10_000
_PRICE_COLUMNS = ("open", "high", "low", "close", "ref", "ceiling", "floor")
_UNITS = {"vnd": 1.0, "thousand_vnd": 1000.0}
_DATE_PATTERNS = (
    re.compile(r"^(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:[ T].*)?$"),  # yyyy/MM/dd, yyyy-MM-dd
    re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})(?:[ T].*)?$"),  # dd/MM/yyyy
    re.compile(r"^(\d{4})(\d{2})(\d{2})$"),  # yyyyMMdd
)


def parse_date(value: object) -> date:
    """A ``date`` from ``dd/MM/yyyy``, ``yyyy/MM/dd``, ISO or ``yyyyMMdd`` text (time ignored)."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    for index, pattern in enumerate(_DATE_PATTERNS):
        match = pattern.match(text)
        if match is None:
            continue
        a, b, c = (int(g) for g in match.groups())
        try:
            return date(c, b, a) if index == 1 else date(a, b, c)
        except ValueError:
            break
    raise ValueError(f"unrecognised date {value!r}; use dd/MM/yyyy, yyyy/MM/dd or yyyy-MM-dd")


def _number(value: object, where: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(ungrouped(value)) if isinstance(value, str) else float(value)  # type: ignore[arg-type]
    except ValueError as error:
        raise ValueError(f"{where} is not a number: {error}") from None


def _meta(source: str, params: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    return {
        "source": source,
        "params": params,
        "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "notes": notes,
    }


_RULES: dict[str, Any] = {}


def _venue_on(venue: str, day: date) -> str:
    """The venue of a share row dated ``day``.  Every HNX share trades on HOSE from 2026-12-28
    ("toàn bộ cổ phiếu niêm yết ... sẽ được tổ chức giao dịch tập trung tại HOSE",
    ``tbtc_all_shares_2026``), so ``HNX`` reads ``HOSE`` from that day."""
    return "HOSE" if venue == "HNX" and day >= HNX_TO_HOSE_DATE else venue


def _derived_limits(venue: str, ref: float, day: date) -> tuple[float, float] | None:
    """Floor and ceiling from the band of ``venue`` on ``day`` (:func:`_venue_on`)."""
    if not _RULES:
        _RULES.update(HOSE=vn.hose(), HNX=vn.hnx(), UPCOM=vn.upcom())
    try:
        floor, ceiling = vn.price_limits(_RULES[_venue_on(venue, day)], Decimal(repr(round(ref))))
    except ValueError:
        return None
    return float(floor), float(ceiling)


def _fill_reference(rows: list[dict[str, Any]]) -> None:
    """Derive missing ref (previous close), ceiling and floor per symbol, in place."""
    previous: dict[str, float] = {}
    for row in sorted(rows, key=lambda r: (r["symbol"], r["date"])):
        symbol = row["symbol"]
        if row.get("ref") is None and symbol in previous:
            row["ref"] = previous[symbol]
        ref = row.get("ref")
        if ref is not None and (row.get("ceiling") is None or row.get("floor") is None):
            limits = _derived_limits(row["venue"], ref, row["date"])
            if limits is not None:
                row["floor"], row["ceiling"] = limits
        previous[symbol] = row["close"]


# --------------------------------------------------------------------------- SSI


def _chunks(start: date, end: date, days: int) -> list[tuple[date, date]]:
    out = []
    cursor = start
    while cursor <= end:
        last = min(end, cursor + timedelta(days=days - 1))
        out.append((cursor, last))
        cursor = last + timedelta(days=1)
    return out


def _paged(api: Any, path: str, query: Mapping[str, Any], page_size: int) -> list[dict[str, Any]]:
    """All rows of a paged SSI endpoint, following ``pagesCount`` (else until a short page)."""
    rows: list[dict[str, Any]] = []
    for page in range(1, _MAX_PAGES):
        reply = api.call("GET", path, query={**query, "pageIndex": page, "pageSize": page_size})
        data = _page_rows(reply)
        rows.extend(data)
        pages = reply.get("pagesCount") if isinstance(reply, dict) else None
        if not data or (pages is not None and page >= int(pages)):
            break
        if pages is None and len(data) < page_size:
            break
    return rows


def _venue_of(board: object, symbol: str) -> str:
    venue = _BOARD_VENUES.get(str(board or "").upper())
    if venue not in VENUES:
        raise ValueError(f"cannot tell the venue of {symbol}: SSI board {board!r}")
    return venue


def fetch_ssi(
    *,
    start: date,
    end: date,
    index: str | None = "VN30",
    symbols: Sequence[str] | None = None,
    indices: Sequence[str] = ("VNINDEX",),
    api_url: str = API_URL,
    session: Any = None,
    chunk_days: int = 30,
    page_size: int = 1000,
    price_scale: int = REST_PRICE_SCALE,
) -> MarketDataset:
    """Daily panel and index breadth from SSI FastConnect for ``start``..``end`` (inclusive).

    The universe is ``symbols`` when given, else the constituents of ``index``.  ``session`` is
    any object with ``call(method, path, *, query=None)`` returning the decoded JSON (default:
    the authenticated SSI adapter client); tests pass a fake.  Ranges are requested in windows
    of ``chunk_days``.  See the module docstring for the unverified assumptions.
    """
    if start > end:
        raise ValueError("start must not be after end")
    if not symbols and not index:
        raise ValueError("give symbols or an index to define the universe")
    api = session if session is not None else _Api(api_url, _Session(api_url, trading=False))

    info: dict[str, dict[str, Any]] = {}
    queries: list[dict[str, str]] = []
    if symbols:
        for symbol in dict.fromkeys(s.upper() for s in symbols):
            for item in _page_rows(
                api.call("GET", "/api/v3/data/securitiesByBoard", query={"symbol": symbol})
            ):
                info[str(item.get("symbol", symbol)).upper()] = item
            queries.append({"symbol": symbol})
    else:
        for item in _page_rows(
            api.call("GET", "/api/v3/data/securitiesByBoard", query={"index": index})
        ):
            info[str(item["symbol"]).upper()] = item
        queries.append({"index": str(index)})

    rows: list[dict[str, Any]] = []
    for first, last in _chunks(start, end, chunk_days):
        window = {"from": first.strftime("%Y/%m/%d"), "to": last.strftime("%Y/%m/%d")}
        for who in queries:
            for item in _paged(api, "/api/v3/data/securitiesSummary", {**window, **who}, page_size):
                row = _ssi_row(item, info, price_scale)
                if row is not None and start <= row["date"] <= end:
                    rows.append(row)
    unique = {(r["date"], r["symbol"]): r for r in rows}
    rows = list(unique.values())
    _fill_reference(rows)

    index_rows = _ssi_indices(api, indices, start, end)
    panel = Table.from_rows(rows, PANEL_COLUMNS, name="panel")
    return MarketDataset(
        panel,
        Table.from_rows(index_rows, INDEX_COLUMNS, name="indices"),
        _meta(
            "ssi",
            {
                "start": start.isoformat(),
                "end": end.isoformat(),
                "index": index,
                "symbols": list(symbols) if symbols else None,
                "indices": list(indices),
                "api_url": api_url,
                "price_scale": price_scale,
            },
            [
                "Prices converted from thousands of VND to VND.",
                "Reference/ceiling/floor missing from the reply are derived (see sources docs).",
            ],
        ),
    )


def _ssi_row(
    item: Mapping[str, Any], info: Mapping[str, Mapping[str, Any]], scale: int
) -> dict[str, Any] | None:
    symbol = str(item.get("symbol", "")).upper()
    close = _number(item.get("close"), "close")
    if not symbol or close is None or close <= 0:
        return None  # no trade that day
    meta = info.get(symbol)
    if meta is None:
        raise ValueError(f"no securitiesByBoard entry for {symbol}; cannot tell its venue")

    def price(name: str) -> float | None:
        value = _number(item.get(name), name)
        return None if value is None or value <= 0 else value * scale

    def amount(name: str) -> float | None:
        return _number(item.get(name), name)

    close = close * scale
    return {
        "date": parse_date(item["tradingDate"]),
        "symbol": symbol,
        "venue": _venue_of(meta.get("board"), symbol),
        "open": price("open") or close,
        "high": price("high") or close,
        "low": price("low") or close,
        "close": close,
        "volume": amount("totalMatch") or 0.0,
        "value": amount("totalMatchValue"),
        "ref": price("refPrice"),
        "ceiling": price("ceiling"),
        "floor": price("floor"),
        "foreign_buy_value": amount("totalForeignBuyValue"),
        "foreign_sell_value": amount("totalForeignSellValue"),
        "foreign_room": amount("remainForeignRoom"),
        "sector": meta.get("icbName") or None,
        "listed_shares": _number(meta.get("listedShare"), "listedShare"),
    }


def _ssi_indices(api: Any, indices: Sequence[str], start: date, end: date) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name in indices:
        day = start
        while day <= end:
            if day.weekday() < 5 and not vn_is_holiday(day):
                reply = api.call(
                    "GET",
                    "/api/v3/data/indexSummary",
                    query={"index": name, "tradingDate": day.strftime("%Y/%m/%d")},
                )
                for item in _page_rows(reply)[:1]:
                    close = _number(item.get("indexValue"), "indexValue")
                    if close is None or close <= 0:
                        continue
                    counts = {
                        "advances": "totalAdvanceStock",
                        "declines": "totalDeclineStock",
                        "unchanged": "totalNoChangeStock",
                        "ceilings": "totalCeilingStock",
                        "floors": "totalFloorStock",
                    }
                    row: dict[str, Any] = {
                        "date": parse_date(item["tradingDate"]) if item.get("tradingDate") else day,
                        "index": name,
                        "close": close,
                        "volume": _number(item.get("totalMatch"), "totalMatch"),
                        "value": _number(item.get("totalMatchValue"), "totalMatchValue"),
                        "foreign_net_value": _number(
                            item.get("netPurchasesForeignValue"), "netPurchasesForeignValue"
                        ),
                    }
                    for column, field in counts.items():
                        value = _number(item.get(field), field)
                        row[column] = None if value is None else int(value)
                    out.append(row)
            day += timedelta(days=1)
    return out


# --------------------------------------------------------------------------- DNSE


def fetch_dnse(
    *,
    start: date,
    end: date,
    symbols: Sequence[str],
    indices: Sequence[str] = ("VNINDEX",),
    venue: str = "HOSE",
    data: Any = None,
) -> MarketDataset:
    """Daily OHLCV from DNSE for ``symbols`` (``"HNX:SHS"`` or plain tickers on ``venue``); a
    row of an HNX share dated from 2026-12-28 is filed under HOSE, where it trades then.

    ``data`` is any object with ``bars(symbol, interval, start, end) -> Table`` (default
    :class:`vietquant.adapters.dnse.DnseData`).  See the module docstring for what DNSE lacks.
    """
    if start > end:
        raise ValueError("start must not be after end")
    if data is None:
        from vietquant.adapters.dnse import DnseData

        data = DnseData()
    window_start = datetime.combine(start - timedelta(days=10), datetime.min.time(), tzinfo=_ICT)
    window_end = datetime.combine(end + timedelta(days=2), datetime.min.time(), tzinfo=_ICT)

    rows: list[dict[str, Any]] = []
    for item in symbols:
        where, _, ticker = item.rpartition(":")
        market = (where or venue).upper()
        if market not in VENUES:
            raise ValueError(f"unknown venue {market!r} for {item!r}; use one of {VENUES}")
        table = data.bars(f"{market}:{ticker.upper()}", "1d", window_start, window_end)
        previous: float | None = None
        for bar in table.rows():
            day = _bar_date(bar["ts"])
            close = float(bar["close"])  # type: ignore[arg-type]
            if start <= day <= end:
                row: dict[str, Any] = {
                    "date": day,
                    "symbol": ticker.upper(),
                    "venue": _venue_on(market, day),
                    "open": float(bar["open"]),  # type: ignore[arg-type]
                    "high": float(bar["high"]),  # type: ignore[arg-type]
                    "low": float(bar["low"]),  # type: ignore[arg-type]
                    "close": close,
                    "volume": float(bar["volume"]),  # type: ignore[arg-type]
                    "ref": previous,
                }
                if previous is not None:
                    limits = _derived_limits(market, previous, day)
                    if limits is not None:
                        row["floor"], row["ceiling"] = limits
                rows.append(row)
            previous = close

    index_rows: list[dict[str, Any]] = []
    for name in indices:
        table = data.bars(f"INDEX:{name.upper()}", "1d", window_start, window_end)
        for bar in table.rows():
            day = _bar_date(bar["ts"])
            if start <= day <= end:
                index_rows.append(
                    {
                        "date": day,
                        "index": name.upper(),
                        "close": float(bar["close"]),  # type: ignore[arg-type]
                        "open": float(bar["open"]),  # type: ignore[arg-type]
                        "high": float(bar["high"]),  # type: ignore[arg-type]
                        "low": float(bar["low"]),  # type: ignore[arg-type]
                        "volume": float(bar["volume"]),  # type: ignore[arg-type]
                    }
                )
    return MarketDataset(
        Table.from_rows(rows, PANEL_COLUMNS, name="panel"),
        Table.from_rows(index_rows, INDEX_COLUMNS, name="indices"),
        _meta(
            "dnse",
            {
                "start": start.isoformat(),
                "end": end.isoformat(),
                "symbols": list(symbols),
                "indices": list(indices),
            },
            [
                "OHLCV only: ref is the previous close (not adjusted on ex-rights days), "
                "ceiling/floor derived from band rules, foreign flows/sector unavailable.",
            ],
        ),
    )


def _bar_date(ts: object) -> date:
    """Trading date of a daily bar stamped at the Vietnamese close of that date."""
    assert isinstance(ts, datetime)
    return session_date(to_ns(ts), DailyLabel.CLOSE, daily_clock("vn")[0])


# --------------------------------------------------------------------------- CSV


def _read_mapped(
    path: str | Path, columns: Mapping[str, str] | None, known: Sequence[str], what: str
) -> Table:
    table = read_table(path)
    mapping = dict(columns or {})
    unknown = [src for src in mapping if src not in table.columns]
    if unknown:
        raise ValueError(f"{what} CSV has no column(s) {unknown}; found {list(table.columns)}")
    data: dict[str, tuple[object, ...]] = {}
    for name in table.columns:
        target = mapping.get(name, name)
        if target in known and target not in data:
            data[target] = table[name]
    return Table(data)


def from_csv(
    panel_path: str | Path,
    indices_path: str | Path | None = None,
    *,
    columns: Mapping[str, str] | None = None,
    index_columns: Mapping[str, str] | None = None,
    price_unit: str = "vnd",
    venue: str | None = None,
) -> MarketDataset:
    """Dataset from CSV files.

    ``columns`` renames ``{source column: canonical column}`` for the panel file
    (``index_columns`` for the indices file); columns that are not canonical are dropped.
    Dates accept dd/MM/yyyy, yyyy/MM/dd and ISO.  ``price_unit="thousand_vnd"`` multiplies
    open/high/low/close/ref/ceiling/floor by 1000 (index levels are never scaled); ``venue``
    fills a missing ``venue`` column.  Empty cells are ``None``.
    """
    if price_unit not in _UNITS:
        raise ValueError(f"price_unit must be one of {sorted(_UNITS)}, got {price_unit!r}")
    scale = _UNITS[price_unit]
    raw = _read_mapped(panel_path, columns, PANEL_COLUMNS, "panel")
    n = len(raw)
    data: dict[str, Sequence[object]] = {}
    for name in raw.columns:
        values = raw[name]
        if name == "date":
            data[name] = [parse_date(v) for v in values if v is not None]
            if len(data[name]) != n:
                raise ValueError("panel CSV has an empty date")
        elif name in ("symbol", "venue", "sector"):
            data[name] = [None if v is None else str(v).strip() for v in values]
        else:
            if price_unit == "thousand_vnd" and name in _PRICE_COLUMNS:
                # "25,500" thousand VND is 25.5 with a decimal comma or 25.5 million VND
                for i, v in enumerate(values):
                    if isinstance(v, str) and "," in v and "." not in v:
                        raise ValueError(
                            f"panel row {i + 2} {name!r}: {v!r} is ambiguous in thousands of "
                            "VND; write 25.5 for twenty-five and a half, or 25500.0"
                        )
            numbers = [_number(v, f"panel row {i + 2} {name!r}") for i, v in enumerate(values)]
            if name in ("volume", "foreign_room", "listed_shares"):
                # adjusted feeds rescale volume, so it may hold a fraction
                check_shares(values, numbers, f"panel {name!r}", whole=name != "volume")
            if name == "close" and price_unit == "vnd":
                advice = "write 25500, or load a file in thousands of VND with "
                advice += "price_unit='thousand_vnd'"
                check_vnd_prices(values, numbers, "panel 'close'", advice)
            if name in _PRICE_COLUMNS:
                numbers = [None if v is None else v * scale for v in numbers]
            data[name] = numbers
    if "venue" not in data:
        if venue is None:
            raise ValueError("panel CSV has no venue column; map one or pass venue=")
        data["venue"] = [venue] * n
    elif venue is not None:
        data["venue"] = [v or venue for v in data["venue"]]
    panel = Table(data, name="panel")

    if indices_path is None:
        indices = Table({c: [] for c in INDEX_COLUMNS}, name="indices")
    else:
        raw_idx = _read_mapped(indices_path, index_columns, INDEX_COLUMNS, "indices")
        idx: dict[str, Sequence[object]] = {}
        for name in raw_idx.columns:
            values = raw_idx[name]
            if name == "date":
                idx[name] = [parse_date(v) for v in values]
            elif name == "index":
                idx[name] = [None if v is None else str(v).strip() for v in values]
            else:
                numbers = [
                    _number(v, f"indices row {i + 2} {name!r}") for i, v in enumerate(values)
                ]
                idx[name] = (
                    [None if v is None else int(v) for v in numbers]
                    if name in ("advances", "declines", "unchanged", "ceilings", "floors")
                    else numbers
                )
        indices = Table(idx, name="indices")
    return MarketDataset(
        panel,
        indices,
        _meta(
            "csv",
            {
                "panel_path": str(panel_path),
                "indices_path": None if indices_path is None else str(indices_path),
                "price_unit": price_unit,
            },
            ["Loaded from user-supplied CSV; values are as in the files (after unit scaling)."],
        ),
    )
