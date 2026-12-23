"""Point-in-time universe: which symbols were listed, where, and in which index, on each date.

A backtest that picks its symbols from *today's* listings or *today's* index members has already
seen the future: it never holds a stock that later went bankrupt, was delisted or dropped out of
the index (survivorship bias).  A :class:`Universe` answers those questions *as of* a date, so a
strategy can only see what was knowable then.

* :class:`Listing` -- one listing spell of a symbol on a market: ``[start, end)``.  A venue
  transfer (for example HNX -> HOSE on 2026-12-28) is two spells; a delisting is a final spell
  with an ``end``.  A spell with an ``end`` may say what a holder gets when it ends:
  ``delist_value`` is the per-share cash (``0`` = a total loss), ``successor`` the symbol the
  shares become (a ticker change or share exchange, ``ratio`` new shares per old share).  The
  final spell without either pays the last traded close.
* :class:`Membership` -- one spell of a symbol in an index: ``[start, end)``.

A spell *ends the security* held under its symbol when it carries ``delist_value`` or
``successor``, or when it is the final spell and has an ``end`` (:meth:`Universe.ends`); the same
ticker may list again later as another company.  Between two other spells the shares carry over
(a venue transfer); a gap between two such spells on the same market is unexplained
(:meth:`Universe.gaps`).

Dates are calendar dates in the venue's local time; spells are half-open, so a symbol whose
spell ends on ``D`` is not listed on ``D``.

CSV loaders (:func:`load_listings_csv`, :func:`load_memberships_csv`, :func:`universe_from_csv`)
and the record parsers (:func:`parse_listing`, :func:`parse_membership`) read ISO dates and exact
``Decimal`` values and name the offending line or record on any error.
"""

from __future__ import annotations

import csv
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TextIO


def _check_spell(start: object, end: object, what: str) -> None:
    if not isinstance(start, date):
        raise ValueError(f"{what}: start must be a date")
    if end is not None and (not isinstance(end, date) or not start < end):
        raise ValueError(f"{what}: end must be a date after start")


@dataclass(frozen=True, slots=True)
class Listing:
    """``symbol`` traded on ``market`` (a market id like ``"vn.hose"``) during ``[start, end)``.

    When the spell ends, a holder receives ``delist_value`` cash per share, or ``ratio`` (default
    1) shares of ``successor`` per share; the two exclude each other and both need an ``end``."""

    symbol: str
    market: str
    start: date
    end: date | None = None
    delist_value: Decimal | None = None
    reason: str = ""
    successor: str | None = None
    ratio: Decimal | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("listing symbol must be a non-empty string")
        if not isinstance(self.market, str) or not self.market:
            raise ValueError(f"{self.symbol}: listing market must be a non-empty string")
        _check_spell(self.start, self.end, f"{self.symbol} listing")
        if self.delist_value is not None:
            if not isinstance(self.delist_value, Decimal) or not self.delist_value.is_finite():
                raise ValueError(f"{self.symbol}: delist_value must be a finite Decimal")
            if self.delist_value < 0:
                raise ValueError(f"{self.symbol}: delist_value must be nonnegative")
            if self.end is None:
                raise ValueError(f"{self.symbol}: delist_value needs an end date")
        if self.successor is not None:
            if not isinstance(self.successor, str) or not self.successor:
                raise ValueError(f"{self.symbol}: successor must be a non-empty string")
            if self.successor == self.symbol:
                raise ValueError(f"{self.symbol}: successor must be another symbol")
            if self.end is None:
                raise ValueError(f"{self.symbol}: successor needs an end date")
            if self.delist_value is not None:
                raise ValueError(f"{self.symbol}: give delist_value or successor, not both")
        if self.ratio is not None:
            if self.successor is None:
                raise ValueError(f"{self.symbol}: ratio needs a successor")
            if not isinstance(self.ratio, Decimal) or not self.ratio.is_finite() or self.ratio <= 0:
                raise ValueError(f"{self.symbol}: ratio must be a positive finite Decimal")

    def covers(self, day: date) -> bool:
        return self.start <= day and (self.end is None or day < self.end)

    @property
    def share_ratio(self) -> Decimal:
        """Successor shares per share (``ratio``, default 1)."""
        return Decimal(1) if self.ratio is None else self.ratio


@dataclass(frozen=True, slots=True)
class Membership:
    """``symbol`` was a member of ``index`` during ``[start, end)``."""

    index: str
    symbol: str
    start: date
    end: date | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.index, str) or not self.index:
            raise ValueError("membership index must be a non-empty string")
        if not isinstance(self.symbol, str) or not self.symbol:
            raise ValueError("membership symbol must be a non-empty string")
        _check_spell(self.start, self.end, f"{self.index}/{self.symbol} membership")

    def covers(self, day: date) -> bool:
        return self.start <= day and (self.end is None or day < self.end)


def _no_overlap(spells: list, what: str) -> None:
    for a, b in zip(spells, spells[1:], strict=False):
        if a.end is None or b.start < a.end:
            raise ValueError(f"{what}: spells overlap ({a.start} and {b.start})")


class Universe:
    """Listings and index memberships, queried as of a date."""

    def __init__(
        self, listings: Iterable[Listing] = (), memberships: Iterable[Membership] = ()
    ) -> None:
        by_symbol: dict[str, list[Listing]] = {}
        for listing in listings:
            if not isinstance(listing, Listing):
                raise ValueError("listings must be Listing records")
            by_symbol.setdefault(listing.symbol, []).append(listing)
        for symbol, spells in by_symbol.items():
            spells.sort(key=lambda s: s.start)
            _no_overlap(spells, f"{symbol} listings")
        continued: set[str] = set()
        for symbol, spells in by_symbol.items():
            for spell in spells:
                successor = spell.successor
                if successor is None:
                    continue
                assert spell.end is not None
                later = by_symbol.get(successor, [])
                if not any(s.end is None or s.end > spell.end for s in later):
                    raise ValueError(
                        f"{symbol}: successor {successor} has no listing on or after {spell.end}"
                    )
                if later[0].start >= spell.end:
                    continued.add(successor)
        by_index: dict[str, dict[str, list[Membership]]] = {}
        for member in memberships:
            if not isinstance(member, Membership):
                raise ValueError("memberships must be Membership records")
            by_index.setdefault(member.index, {}).setdefault(member.symbol, []).append(member)
        for index, symbols in by_index.items():
            for symbol, spells in symbols.items():
                spells.sort(key=lambda s: s.start)
                _no_overlap(spells, f"{index}/{symbol} membership")
        self._listings = {s: tuple(v) for s, v in sorted(by_symbol.items())}
        self._continued = frozenset(continued)
        self._starts = {s: [x.start for x in v] for s, v in self._listings.items()}
        self._members = {
            i: {s: tuple(v) for s, v in sorted(m.items())} for i, m in sorted(by_index.items())
        }

    # -- listings ---------------------------------------------------------------------

    @property
    def symbols(self) -> tuple[str, ...]:
        """Every symbol with at least one listing spell, ever (survivors and the delisted)."""
        return tuple(self._listings)

    @property
    def indices(self) -> tuple[str, ...]:
        return tuple(self._members)

    def listings(self, symbol: str) -> tuple[Listing, ...]:
        return self._listings.get(symbol, ())

    def _spell(self, symbol: str, day: date) -> Listing | None:
        spells = self._listings.get(symbol)
        if not spells:
            return None
        i = bisect_right(self._starts[symbol], day) - 1
        if i >= 0 and spells[i].covers(day):
            return spells[i]
        return None

    def knows(self, symbol: str) -> bool:
        return symbol in self._listings

    def is_listed(self, symbol: str, day: date) -> bool:
        return self._spell(symbol, day) is not None

    def market_at(self, symbol: str, day: date) -> str | None:
        """The market the symbol traded on that day, or ``None`` if it was not listed."""
        spell = self._spell(symbol, day)
        return None if spell is None else spell.market

    def listed(self, day: date, market: str | None = None) -> tuple[str, ...]:
        """Symbols listed on ``day`` (optionally only on ``market``), sorted."""
        out = []
        for symbol in self._listings:
            spell = self._spell(symbol, day)
            if spell is not None and (market is None or spell.market == market):
                out.append(symbol)
        return tuple(out)

    def first_listed(self, symbol: str) -> date | None:
        spells = self._listings.get(symbol)
        return spells[0].start if spells else None

    def delisting(self, symbol: str) -> Listing | None:
        """The final spell if the symbol was delisted (its ``end`` is set), else ``None``."""
        spells = self._listings.get(symbol)
        if not spells or spells[-1].end is None:
            return None
        return spells[-1]

    def ends(self, symbol: str) -> tuple[Listing, ...]:
        """The spells whose end ends the security held under ``symbol``, in date order: every
        spell with a ``delist_value`` or a ``successor``, and the final spell if it has an
        ``end``.  Shares held then are paid out or converted; a later spell is a new security."""
        spells = self._listings.get(symbol, ())
        last = len(spells) - 1
        return tuple(
            s
            for i, s in enumerate(spells)
            if s.end is not None
            and (i == last or s.delist_value is not None or s.successor is not None)
        )

    def gaps(self, symbol: str) -> tuple[tuple[Listing, Listing], ...]:
        """Consecutive spells on the same market with days between them and nothing ending the
        security in between (no ``delist_value``, no ``successor``): the shares carry over,
        although the ticker may name another company after the gap."""
        spells = self._listings.get(symbol, ())
        return tuple(
            (a, b)
            for a, b in zip(spells, spells[1:], strict=False)
            if a.end is not None
            and a.end < b.start
            and a.market == b.market
            and a.delist_value is None
            and a.successor is None
        )

    def known_before(self, known: Callable[[str, date], bool]) -> Universe:
        """The universe as known at some time: ``known(symbol, day)`` tells whether an end of a
        listing of ``symbol`` on ``day`` (a date of its venue) was known then.  A listing whose
        end was not known continues: its end, ``delist_value``, ``successor``, ``ratio`` and
        ``reason`` are dropped, and so are the symbol's later listings.  Memberships are kept
        (they are read for one date at a time)."""
        listings: list[Listing] = []
        for symbol, spells in self._listings.items():
            for spell in spells:
                if spell.end is None or known(symbol, spell.end):
                    listings.append(spell)
                    continue
                listings.append(Listing(symbol, spell.market, spell.start))
                break
        members = [m for index in self._members.values() for ms in index.values() for m in ms]
        return Universe(listings, members)

    def is_new_listing(self, symbol: str, day: date) -> bool:
        """True on the first day of the symbol's first listing spell, unless that spell continues
        another symbol's listing: it began on or after the end of a spell naming ``symbol`` as
        its ``successor`` (a ticker change trades on, it does not list anew)."""
        return self.first_listed(symbol) == day and symbol not in self._continued

    # -- index membership -------------------------------------------------------------

    def members(self, index: str, day: date) -> tuple[str, ...]:
        """Members of ``index`` on ``day``, sorted; raises for an unknown index."""
        try:
            symbols = self._members[index]
        except KeyError:
            raise ValueError(f"unknown index {index!r}; known: {list(self._members)}") from None
        return tuple(s for s, spells in symbols.items() if any(m.covers(day) for m in spells))

    def was_member(self, index: str, symbol: str, day: date) -> bool:
        spells = self._members.get(index, {}).get(symbol, ())
        return any(m.covers(day) for m in spells)

    def ever_members(self, index: str) -> tuple[str, ...]:
        """Everyone who was ever in the index: the survivorship-free research set."""
        return tuple(self._members.get(index, {}))

    def describe(self) -> dict[str, object]:
        delisted = [s for s in self._listings if self.delisting(s) is not None]
        return {
            "symbols": len(self._listings),
            "delisted": len(delisted),
            "indices": {i: len(m) for i, m in self._members.items()},
        }


_LISTING_HEADER = [
    "symbol",
    "market",
    "start",
    "end",
    "delist_value",
    "reason",
    "successor",
    "ratio",
]
_MEMBERSHIP_HEADER = ["index", "symbol", "start", "end"]


def _rows(
    source: TextIO, required: list[str], optional: list[str], what: str
) -> Iterable[tuple[int, dict[str, str]]]:
    reader = csv.reader(source)
    header = [h.strip() for h in next(reader, [])]
    columns = required + optional
    if (
        header[: len(required)] != required
        or len(set(header)) != len(header)
        or not set(header) <= set(columns)
    ):
        shown = ",".join(required) + "".join(f"[,{c}]" for c in optional)
        raise ValueError(f"{what} csv header must be {shown}; got {','.join(header)!r}")
    for row in reader:
        if not row or all(not cell.strip() for cell in row):
            continue
        if len(row) != len(header):
            raise ValueError(
                f"line {reader.line_num}: expected {len(header)} columns, got {len(row)}"
            )
        yield reader.line_num, {k: v.strip() for k, v in zip(header, row, strict=True)}


def _fields(
    record: Mapping[str, object], header: list[str], required: int, where: str
) -> dict[str, str]:
    """The record's fields as stripped strings; empty optional fields are left out."""
    unknown = sorted(set(record) - set(header))
    if unknown:
        raise ValueError(f"{where}: unknown fields {unknown}")
    missing = sorted(set(header[:required]) - set(record))
    if missing:
        raise ValueError(f"{where}: missing fields {missing}")
    out = {}
    for key, value in record.items():
        text = "" if value is None else str(value).strip()
        if text:
            out[key] = text
    return out


def _iso_date(fields: Mapping[str, str], name: str, where: str) -> date | None:
    text = fields.get(name)
    if text is None:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"{where}: {name} must be YYYY-MM-DD, got {text!r}") from None


def _decimal(fields: Mapping[str, str], name: str, where: str) -> Decimal | None:
    text = fields.get(name)
    if text is None:
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        raise ValueError(f"{where}: {name} must be a decimal number, got {text!r}") from None


def parse_listing(record: Mapping[str, object], *, where: str = "listing") -> Listing:
    """Build a :class:`Listing` from ``{"symbol", "market", "start", "end"?, "delist_value"?,
    "reason"?, "successor"?, "ratio"?}`` (strings; empty optional fields count as absent)."""
    fields = _fields(record, _LISTING_HEADER, 3, where)
    start = _iso_date(fields, "start", where)
    if start is None:
        raise ValueError(f"{where}: start must be YYYY-MM-DD, got ''")
    end = _iso_date(fields, "end", where)
    value = _decimal(fields, "delist_value", where)
    ratio = _decimal(fields, "ratio", where)
    try:
        return Listing(
            fields.get("symbol", ""),
            fields.get("market", ""),
            start,
            end,
            value,
            fields.get("reason", ""),
            fields.get("successor"),
            ratio,
        )
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None


def parse_membership(record: Mapping[str, object], *, where: str = "membership") -> Membership:
    """Build a :class:`Membership` from ``{"index", "symbol", "start", "end"?}`` (strings)."""
    fields = _fields(record, _MEMBERSHIP_HEADER, 3, where)
    start = _iso_date(fields, "start", where)
    if start is None:
        raise ValueError(f"{where}: start must be YYYY-MM-DD, got ''")
    try:
        return Membership(
            fields.get("index", ""),
            fields.get("symbol", ""),
            start,
            _iso_date(fields, "end", where),
        )
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None


def load_listings_csv(source: TextIO | str | Path) -> list[Listing]:
    """Parse ``symbol,market,start`` rows plus any of the optional columns ``end``,
    ``delist_value``, ``reason``, ``successor``, ``ratio`` (header required).

    Optional cells may be empty.  Dates are ISO ``YYYY-MM-DD``; ``delist_value`` and ``ratio`` are
    exact ``Decimal`` values.  Files written for fewer columns read unchanged.
    """
    if isinstance(source, str | Path):
        with open(source, newline="", encoding="utf-8") as handle:
            return load_listings_csv(handle)
    return [
        parse_listing(row, where=f"line {line}")
        for line, row in _rows(source, _LISTING_HEADER[:3], _LISTING_HEADER[3:], "listings")
    ]


def load_memberships_csv(source: TextIO | str | Path) -> list[Membership]:
    """Parse ``index,symbol,start[,end]`` rows (header required, ISO dates, ``end`` optional)."""
    if isinstance(source, str | Path):
        with open(source, newline="", encoding="utf-8") as handle:
            return load_memberships_csv(handle)
    return [
        parse_membership(row, where=f"line {line}")
        for line, row in _rows(
            source, _MEMBERSHIP_HEADER[:3], _MEMBERSHIP_HEADER[3:], "memberships"
        )
    ]


def universe_from_csv(
    listings: TextIO | str | Path, memberships: TextIO | str | Path | None = None
) -> Universe:
    """Build a :class:`Universe` from a listings CSV and an optional memberships CSV."""
    return Universe(
        load_listings_csv(listings),
        () if memberships is None else load_memberships_csv(memberships),
    )
