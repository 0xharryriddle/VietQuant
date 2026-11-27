"""Foreign-ownership room: daily records and an exact integer room ledger.

**Records.**  :class:`ForeignRoomRecord` is one symbol-day of the data vendors publish
(vnstock ``foreign_room``/``foreign_flow``, SSI ``room`` stream, FiinQuantX ``fb``/``fs``/``fn``
and foreign room): foreign buy/sell volume and value, the remaining room in shares and
optionally the listed shares and the foreign ownership limit (FOL) in percent.
:func:`load_foreign_csv` reads them; :func:`to_table` returns a :class:`~vietquant.tables.Table`.
The FOL percentages themselves are legal limits that differ per company and sector and are
**data you supply; none are hard-coded here**.  Rule in force (Decree 155/2020/ND-CP art.
139(1), from 2021-01-01, https://lawplayer.com/vn/article/vn-vbpl-146467/e0139): the limit is the
one set by a treaty, else by the sector's law, else by the list of sectors with conditional market
access (50% of charter capital when the list sets none), else **unrestricted**; a company with
several sectors takes the lowest.  Decree 245/2025/ND-CP of 2025-09-11 amended the decree and
repealed point (e), the company's own lower cap set in its charter (reported on
chinhphu.vn / thuvienphapluat.vn; the amending text itself was not read, **[unverified]**).
The often-quoted 49% default and the 30% bank cap come from the earlier regime (Decree
60/2015/ND-CP art. 1(2), applied through Circular 123/2015/TT-BTC art. 11, https://lawplayer.com/
vn/act/vn-vbpl-110892/section/chapter-4) and the banking law; their text was not read, so those
two figures and their end dates are **[unverified]**.

**Ledger.**  :class:`RoomLedger` replays the KRX-era room rules, from VNDirect's "Nhung thay doi
quan trong cua he thong KRX", item 8 (https://support.vndirect.com.vn/hc/vi/articles/
46212519665689), all in whole shares (``int``):

* the room is **reduced when a foreign buy order is entered**; an order is not accepted when
  ``room < quantity`` (:meth:`RoomLedger.buy_order`);
* decreasing an order's quantity **returns** the difference at once; increasing it takes the
  difference at once and is refused when ``room`` is smaller than the increase
  (:meth:`RoomLedger.amend_order`);
* cancelling an order (by the investor or the system) returns its unfilled remainder
  (:meth:`RoomLedger.cancel_order`);
* a **foreign sale** raises the room only **after settlement** (:meth:`RoomLedger.sell`
  schedules it, :meth:`RoomLedger.settle` applies it);
* negotiated trades: a foreign buyer against a domestic seller consumes room on entry; a foreign
  seller against a domestic buyer releases room after settlement; foreign-to-foreign trades leave
  it unchanged (:meth:`RoomLedger.negotiated_buy`, :meth:`RoomLedger.negotiated_sell`).

Two behaviours are assumptions and **[unverified]**: unfilled buy orders lapse at the end of the
day and give their room back (:meth:`RoomLedger.end_of_day`; VNDirect's KRX list item 7 says an
unfilled LO/ATC/PLO order *expires* without being cancelled, and item 8 returns room only on
an investor or system *cancellation*, so whether expiry returns the room is not stated; searched
HOSE/HNX notices, Decision 22/QD-HDTV and VSDC texts without finding it), and the ledger may
optionally be capped (``cap``) so that releases cannot push the room above the limit.

The identity ``room == initial_room - reserved - consumed + released`` holds after every
operation (:meth:`RoomLedger.check`); the room never goes negative.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TextIO

from vietquant.tables import Table


class RoomRejected(ValueError):
    """An operation the venue would refuse because the foreign room is insufficient."""


def _shares(value: object, name: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer number of shares")
    if value < (1 if positive else 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")
    return value


@dataclass(frozen=True, slots=True)
class ForeignRoomRecord:
    """One symbol-day of foreign flow and room.

    ``room`` is the foreign room remaining in shares; ``fol_pct`` the foreign ownership limit as
    a fraction (``0.49``) and ``listed_shares`` the share count it applies to; both optional.
    Volumes are shares, values VND.
    """

    symbol: str
    day: date
    buy_volume: int
    sell_volume: int
    buy_value: Decimal
    sell_value: Decimal
    room: int
    listed_shares: int | None = None
    fol_pct: Decimal | None = None

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("symbol must be non-empty")
        if not isinstance(self.day, date):
            raise TypeError("day must be a date")
        for name in ("buy_volume", "sell_volume", "room"):
            _shares(getattr(self, name), name)
        for name in ("buy_value", "sell_value"):
            v = getattr(self, name)
            if not isinstance(v, Decimal) or not v.is_finite() or v < 0:
                raise ValueError(f"{name} must be a nonnegative finite Decimal")
        if self.listed_shares is not None:
            _shares(self.listed_shares, "listed_shares", positive=True)
        if self.fol_pct is not None and not Decimal(0) < self.fol_pct <= 1:
            raise ValueError("fol_pct must be a fraction in (0, 1]")
        if self.limit_shares is not None and self.room > self.limit_shares:
            raise ValueError(
                f"{self.symbol} {self.day}: room {self.room} exceeds the limit {self.limit_shares}"
            )

    @property
    def net_value(self) -> Decimal:
        """Foreign net buy value (``buy_value - sell_value``)."""
        return self.buy_value - self.sell_value

    @property
    def net_volume(self) -> int:
        return self.buy_volume - self.sell_volume

    @property
    def limit_shares(self) -> int | None:
        """Foreign ownership limit in whole shares: ``floor(listed_shares * fol_pct)``."""
        if self.listed_shares is None or self.fol_pct is None:
            return None
        return int((Decimal(self.listed_shares) * self.fol_pct).to_integral_value("ROUND_FLOOR"))

    @property
    def foreign_owned(self) -> int | None:
        """Shares foreigners hold, implied by ``limit - room``."""
        limit = self.limit_shares
        return None if limit is None else limit - self.room

    @property
    def pressure(self) -> float | None:
        """Used share of the limit, ``1 - room / limit`` (``None`` without a limit)."""
        limit = self.limit_shares
        return None if not limit else 1.0 - self.room / limit


_COLUMNS = ["symbol", "date", "buy_volume", "sell_volume", "buy_value", "sell_value", "room"]


def load_foreign_csv(source: TextIO | str | Path) -> list[ForeignRoomRecord]:
    """Parse ``symbol,date,buy_volume,sell_volume,buy_value,sell_value,room[,listed_shares,
    fol_pct]`` rows (ISO dates, whole-share integers, exact decimals).  Rows are returned in file
    order; a malformed row raises ``ValueError`` naming its line."""
    close = False
    if isinstance(source, str | Path):
        handle: TextIO = open(source, newline="", encoding="utf-8")  # noqa: SIM115
        close = True
    else:
        handle = source
    try:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or list(reader.fieldnames[: len(_COLUMNS)]) != _COLUMNS:
            raise ValueError(f"foreign csv: header must start with {','.join(_COLUMNS)}")
        out = []
        for row in reader:
            try:
                listed = (row.get("listed_shares") or "").strip()
                pct = (row.get("fol_pct") or "").strip()
                out.append(
                    ForeignRoomRecord(
                        row["symbol"].strip(),
                        date.fromisoformat(row["date"].strip()),
                        int(row["buy_volume"]),
                        int(row["sell_volume"]),
                        Decimal(row["buy_value"]),
                        Decimal(row["sell_value"]),
                        int(row["room"]),
                        int(listed) if listed else None,
                        Decimal(pct) if pct else None,
                    )
                )
            except (ValueError, TypeError, InvalidOperation) as exc:
                raise ValueError(f"foreign csv line {reader.line_num}: {exc}") from None
        return out
    finally:
        if close:
            handle.close()


def to_table(records: Iterable[ForeignRoomRecord]) -> Table:
    """Records as a table with ``net_value`` and ``pressure`` added (floats, like every table)."""
    cols: dict[str, list[object]] = {
        k: []
        for k in (
            "symbol",
            "date",
            "buy_volume",
            "sell_volume",
            "buy_value",
            "sell_value",
            "net_value",
            "room",
            "pressure",
        )
    }
    for r in records:
        cols["symbol"].append(r.symbol)
        cols["date"].append(r.day.isoformat())
        cols["buy_volume"].append(r.buy_volume)
        cols["sell_volume"].append(r.sell_volume)
        cols["buy_value"].append(float(r.buy_value))
        cols["sell_value"].append(float(r.sell_value))
        cols["net_value"].append(float(r.net_value))
        cols["room"].append(r.room)
        cols["pressure"].append(r.pressure)
    return Table(cols, name="foreign_room")


def room_from_limit(listed_shares: int, fol_pct: Decimal | str, foreign_owned: int) -> int:
    """Remaining room ``floor(listed_shares * fol_pct) - foreign_owned`` (never negative)."""
    _shares(listed_shares, "listed_shares", positive=True)
    _shares(foreign_owned, "foreign_owned")
    limit = int((Decimal(listed_shares) * Decimal(str(fol_pct))).to_integral_value("ROUND_FLOOR"))
    return max(limit - foreign_owned, 0)


@dataclass(slots=True)
class _Open:
    quantity: int  # entered, still counted against the room (open + filled)
    filled: int = 0


@dataclass(frozen=True, slots=True)
class LedgerEvent:
    """One ledger operation and the room right after it."""

    kind: str
    quantity: int
    room: int
    ref: str = ""


class RoomLedger:
    """Foreign room under the KRX rules, in exact integers (see the module docstring)."""

    def __init__(self, room: int, *, cap: int | None = None) -> None:
        self.initial_room = _shares(room, "room")
        if cap is not None:
            _shares(cap, "cap")
            if room > cap:
                raise ValueError("room cannot exceed cap")
        self.cap = cap
        self.room = room
        self.reserved = 0  # unfilled quantity of open buy orders
        self.consumed = 0  # filled buys and executed negotiated buys
        self.released = 0  # settled sales
        self._orders: dict[str, _Open] = {}
        self._pending: list[tuple[date, int]] = []
        self.events: list[LedgerEvent] = []

    @classmethod
    def from_record(cls, record: ForeignRoomRecord) -> RoomLedger:
        """A ledger starting from a record's room, capped at its limit when it has one."""
        return cls(record.room, cap=record.limit_shares)

    # ------------------------------------------------------------------------------------ helpers
    def _log(self, kind: str, quantity: int, ref: str = "") -> None:
        self.events.append(LedgerEvent(kind, quantity, self.room, ref))

    def can_buy(self, quantity: int) -> bool:
        """Whether a foreign buy order of ``quantity`` shares would be accepted now."""
        return 0 < quantity <= self.room

    def _take(self, quantity: int) -> None:
        if quantity > self.room:
            raise RoomRejected(f"foreign room {self.room} is below the quantity {quantity}")
        self.room -= quantity

    def _give(self, quantity: int) -> None:
        if self.cap is not None and self.room + quantity > self.cap:
            raise ValueError(f"room {self.room + quantity} would exceed the cap {self.cap}")
        self.room += quantity

    # ---------------------------------------------------------------------------------- orders
    def buy_order(self, order_id: str, quantity: int) -> None:
        """Enter a foreign buy order: the room drops by ``quantity`` at once;
        :class:`RoomRejected` (room unchanged) when ``room < quantity``."""
        q = _shares(quantity, "quantity", positive=True)
        if order_id in self._orders:
            raise ValueError(f"order {order_id!r} already exists")
        self._take(q)
        self._orders[order_id] = _Open(q)
        self.reserved += q
        self._log("buy_order", q, order_id)

    def amend_order(self, order_id: str, new_quantity: int) -> None:
        """Change an order's total quantity: a decrease returns the difference at once, an
        increase takes it at once (:class:`RoomRejected` when ``room`` is smaller).  The new
        quantity cannot be below what has already been filled."""
        order = self._order(order_id)
        q = _shares(new_quantity, "new_quantity", positive=True)
        if q < order.filled:
            raise ValueError(f"new quantity {q} is below the filled {order.filled}")
        delta = q - order.quantity
        if delta > 0:
            self._take(delta)
        elif delta < 0:
            self._give(-delta)
        order.quantity = q
        self.reserved += delta
        self._log("amend", delta, order_id)

    def fill(self, order_id: str, quantity: int) -> None:
        """Part or all of an order executes: the room was taken on entry, so it does not change;
        the quantity moves from reserved to consumed."""
        order = self._order(order_id)
        q = _shares(quantity, "quantity", positive=True)
        if order.filled + q > order.quantity:
            raise ValueError(f"fill {q} exceeds the unfilled quantity of order {order_id!r}")
        order.filled += q
        self.reserved -= q
        self.consumed += q
        self._log("fill", q, order_id)

    def cancel_order(self, order_id: str) -> int:
        """Cancel (by the investor or the system): the unfilled remainder goes back to the
        room.  Returns the quantity returned."""
        order = self._order(order_id)
        remainder = order.quantity - order.filled
        if remainder:
            self._give(remainder)
            self.reserved -= remainder
        del self._orders[order_id]
        self._log("cancel", remainder, order_id)
        return remainder

    def _order(self, order_id: str) -> _Open:
        try:
            return self._orders[order_id]
        except KeyError:
            raise ValueError(f"unknown order {order_id!r}") from None

    # --------------------------------------------------------------------------------- sales
    def sell(self, quantity: int, settle_on: date) -> None:
        """A foreign sale executed against a domestic buyer: the room is released on
        ``settle_on`` (the settlement date, see :meth:`settle`)."""
        q = _shares(quantity, "quantity", positive=True)
        self._pending.append((settle_on, q))
        self._log("sell", q)

    def settle(self, day: date) -> int:
        """Apply every pending sale whose settlement date is on or before ``day``.  Returns
        the shares released."""
        due = [(d, q) for d, q in self._pending if d <= day]
        self._pending = [(d, q) for d, q in self._pending if d > day]
        total = sum(q for _, q in due)
        if total:
            self._give(total)
            self.released += total
            self._log("settle", total)
        return total

    @property
    def pending_release(self) -> int:
        """Shares sold but not yet settled (not available as room)."""
        return sum(q for _, q in self._pending)

    # -------------------------------------------------------------------------- negotiated
    def negotiated_buy(self, quantity: int, *, seller_foreign: bool = False) -> None:
        """A negotiated trade bought by a foreigner: with a domestic seller the room is
        consumed at once (:class:`RoomRejected` when short); with a foreign seller nothing
        changes."""
        q = _shares(quantity, "quantity", positive=True)
        if not seller_foreign:
            self._take(q)
            self.consumed += q
        self._log("negotiated_buy", q)

    def negotiated_sell(
        self, quantity: int, settle_on: date, *, buyer_foreign: bool = False
    ) -> None:
        """A negotiated trade sold by a foreigner: with a domestic buyer the room is released
        on ``settle_on``; with a foreign buyer nothing changes."""
        q = _shares(quantity, "quantity", positive=True)
        if not buyer_foreign:
            self._pending.append((settle_on, q))
        self._log("negotiated_sell", q)

    # ------------------------------------------------------------------------------- close
    def end_of_day(self) -> int:
        """Unfilled buy orders lapse and return their room **[unverified]**.  Returns the
        shares returned."""
        returned = 0
        for order_id in list(self._orders):
            returned += self.cancel_order(order_id)
        return returned

    def check(self) -> None:
        """Assert the accounting identity and the room bounds (raises ``AssertionError``)."""
        expected = self.initial_room - self.reserved - self.consumed + self.released
        assert self.room == expected, f"room {self.room} != {expected}"
        assert self.room >= 0 and self.reserved >= 0
        assert self.reserved == sum(o.quantity - o.filled for o in self._orders.values())
        if self.cap is not None:
            assert self.room <= self.cap


__all__ = [
    "ForeignRoomRecord",
    "LedgerEvent",
    "RoomLedger",
    "RoomRejected",
    "load_foreign_csv",
    "room_from_limit",
    "to_table",
]
