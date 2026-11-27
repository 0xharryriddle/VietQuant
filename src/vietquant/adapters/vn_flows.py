"""Vietnam flow data behind one protocol: foreign flow and room, proprietary flow, put-through
(block) trades and volume profile.

Implemented by :class:`vietquant.adapters.ssi.SsiVnData` (daily aggregates from the Market Data
REST API) and :class:`vietquant.adapters.dnse.DnseVnData` (intraday series and trades from the
OpenAPI), written from the official documentation only.  Conventions are those of
:mod:`vietquant.adapters.vn_reference`: ``Table`` results with ``available_at`` and a citation,
:class:`~vietquant.adapters.vn_reference.NotAvailable` for what a provider does not document,
``AdapterError`` for rows that break an invariant.

``available_at`` of a daily row is the close of its trading day (15:00 Vietnam time) plus the
adapter's ``publication_lag`` (default zero; the providers do not document when daily figures
are final [unverified]).

Invariants checked on every result: ``net = buy - sell`` for volume and value, volumes and values
non-negative, ``remaining room >= 0``, and the volume profile adds up to the sum of its parts.
"""

from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from vietquant.tables import Table

__all__ = [
    "BLOCK_COLUMNS",
    "FOREIGN_FLOW_COLUMNS",
    "FOREIGN_ROOM_COLUMNS",
    "PROFILE_COLUMNS",
    "PROP_FLOW_COLUMNS",
    "VnFlows",
    "check_block_trades",
    "check_flow",
    "check_foreign_room",
    "check_profile",
    "check_room_vs_total",
]

_SIDES = ("buy_volume", "buy_value", "sell_volume", "sell_value")
FOREIGN_FLOW_COLUMNS = (
    "symbol",
    "date",
    "buy_volume",
    "buy_value",
    "sell_volume",
    "sell_value",
    "net_volume",
    "net_value",
    "available_at",
)
PROP_FLOW_COLUMNS = ("index", *FOREIGN_FLOW_COLUMNS[1:])
FOREIGN_ROOM_COLUMNS = ("symbol", "date", "room_total", "room_remaining", "available_at")
BLOCK_COLUMNS = (
    "symbol",
    "date",
    "ts",
    "board",
    "price",
    "quantity",
    "value",
    "granularity",
    "available_at",
)
PROFILE_COLUMNS = (
    "symbol",
    "date",
    "board",
    "price",
    "volume",
    "buy_volume",
    "sell_volume",
    "other_volume",
    "trades",
    "available_at",
)


@runtime_checkable
class VnFlows(Protocol):
    """Flow data of the Vietnamese market.  See the module docstring."""

    def foreign_flow(self, symbol: str, start: date, end: date) -> Table:
        """Foreign buy and sell volume and value per trading day for ``HOSE:SSI``-style
        ``symbol`` (SSI) or a bare ticker (DNSE), with ``net = buy - sell``."""
        ...

    def foreign_room(self, symbol: str, start: date, end: date) -> Table:
        """Total and remaining foreign room (shares) per trading day."""
        ...

    def proprietary_flow(self, index: str, start: date, end: date) -> Table:
        """Proprietary-desk buy/sell of the whole ``index`` universe per trading day (the
        providers document no per-symbol proprietary flow)."""
        ...

    def block_trades(self, symbol: str, start: date, end: date) -> Table:
        """Put-through (negotiated) trades: per trade (DNSE) or per day (SSI)."""
        ...

    def volume_profile(self, symbol: str, on: date, board: str = "G1") -> Table:
        """Traded volume per price on trading day ``on``."""
        ...


def _close(a: object, b: object, tolerance: float) -> bool:
    return abs(float(a) - float(b)) <= tolerance  # type: ignore[arg-type]


def check_flow(table: Table, *, tolerance: float = 1e-6) -> list[str]:
    """Rows with a negative leg, or where ``net != buy - sell`` for volume or value."""
    out = []
    for row in table.rows():
        key = f"{row.get('symbol') or row.get('index')} {row['date']}"
        if any(row[c] is None or row[c] < 0 for c in _SIDES):  # type: ignore[operator]
            out.append(f"{key}: missing or negative buy/sell leg")
            continue
        for leg in ("volume", "value"):
            net = row[f"net_{leg}"]
            expected = row[f"buy_{leg}"] - row[f"sell_{leg}"]  # type: ignore[operator]
            if net is None or not _close(net, expected, tolerance):
                out.append(f"{key}: net_{leg} {net} != buy - sell {expected}")
    return out


def check_foreign_room(table: Table) -> list[str]:
    """Negative room.  ``remaining > total`` is reported too: DNSE's own documentation sample has
    it, so adapters do not refuse that case [unverified meaning of the two fields]."""
    out = []
    for row in table.rows():
        total, left = row["room_total"], row["room_remaining"]
        if left is None or left < 0 or (total is not None and total < 0):  # type: ignore[operator]
            out.append(f"{row['symbol']} {row['date']}: negative or missing room")
    return out


def check_room_vs_total(table: Table) -> list[str]:
    """Rows where remaining room exceeds the total (see :func:`check_foreign_room`)."""
    return [
        f"{r['symbol']} {r['date']}: remaining {r['room_remaining']} > total {r['room_total']}"
        for r in table.rows()
        if r["room_total"] is not None and r["room_remaining"] > r["room_total"]  # type: ignore[operator]
    ]


def check_block_trades(table: Table) -> list[str]:
    """Non-positive quantity, negative value, and ``value != price * quantity`` on per-trade
    rows (daily rows have no price)."""
    out = []
    for row in table.rows():
        key = f"{row['symbol']} {row['ts'] or row['date']}"
        if row["quantity"] is None or row["quantity"] < 0:  # type: ignore[operator]
            out.append(f"{key}: bad quantity {row['quantity']}")
        elif row["value"] is not None and row["value"] < 0:  # type: ignore[operator]
            out.append(f"{key}: negative value")
        elif row["price"] is not None and row["value"] is not None:
            if not _close(row["value"], float(row["price"]) * float(row["quantity"]), 0.5):  # type: ignore[arg-type]
                out.append(f"{key}: value {row['value']} != price x quantity")
    return out


def check_profile(table: Table, *, tolerance: float = 1e-6) -> list[str]:
    """``volume = buy + sell + other`` per price, positive prices, no duplicate price."""
    out = []
    seen: set[tuple[object, object]] = set()
    for row in table.rows():
        key = (row["date"], row["price"])
        if key in seen:
            out.append(f"{row['symbol']}: duplicate price {row['price']}")
        seen.add(key)
        if row["price"] is None or row["price"] <= 0:  # type: ignore[operator]
            out.append(f"{row['symbol']}: bad price {row['price']}")
        parts = row["buy_volume"] + row["sell_volume"] + row["other_volume"]  # type: ignore[operator]
        if not _close(row["volume"], parts, tolerance):
            out.append(f"{row['symbol']} {row['price']}: volume {row['volume']} != {parts}")
    return out
