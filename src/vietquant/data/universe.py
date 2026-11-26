"""Point-in-time universe: which symbols were listed, where, and in which index, on each date.

A backtest that picks its symbols from *today's* listings or *today's* index members has already
seen the future: it never holds a stock that later went bankrupt, was delisted or dropped out of
the index (survivorship bias).  A :class:`Universe` answers those questions *as of* a date, so a
strategy can only see what was knowable then.

* :class:`Listing` -- one listing spell of a symbol on a market: ``[start, end)``.  A venue
  transfer (for example HNX -> HOSE on 2026-12-28) is two spells; a delisting is a final spell
  with an ``end``.  ``delist_value`` is the per-share cash a holder receives when the final spell
  ends (``None`` = the last traded close; ``0`` = a total loss).
* :class:`Membership` -- one spell of a symbol in an index: ``[start, end)``.

Dates are calendar dates in the venue's local time; spells are half-open, so a symbol whose
spell ends on ``D`` is not listed on ``D``.

CSV loaders (:func:`load_listings_csv`, :func:`load_memberships_csv`, :func:`universe_from_csv`)
read ISO dates and exact ``Decimal`` values and name the offending line on any error.
"""

from __future__ import annotations

import csv
from bisect import bisect_right
from collections.abc import Iterable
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
    """``symbol`` traded on ``market`` (a market id like ``"vn.hose"``) during ``[start, end)``."""

    symbol: str
    market: str
    start: date
    end: date | None = None
    delist_value: Decimal | None = None
    reason: str = ""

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

    def covers(self, day: date) -> bool:
        return self.start <= day and (self.end is None or day < self.end)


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
            if any(s.delist_value is not None for s in spells[:-1]):
                raise ValueError(f"{symbol}: only the final listing spell may carry delist_value")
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

    def is_new_listing(self, symbol: str, day: date) -> bool:
        """True on the first day of the symbol's first listing spell."""
        return self.first_listed(symbol) == day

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


_LISTING_HEADER = ["symbol", "market", "start", "end", "delist_value", "reason"]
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


def _iso_date(text: str, name: str, line: int) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise ValueError(f"line {line}: {name} must be YYYY-MM-DD, got {text!r}") from None


def load_listings_csv(source: TextIO | str | Path) -> list[Listing]:
    """Parse ``symbol,market,start[,end[,delist_value[,reason]]]`` rows (header required).

    ``end``, ``delist_value`` and ``reason`` may be empty or omitted from the header.  Dates are
    ISO ``YYYY-MM-DD``; ``delist_value`` is an exact ``Decimal``.
    """
    if isinstance(source, str | Path):
        with open(source, newline="", encoding="utf-8") as handle:
            return load_listings_csv(handle)
    out = []
    for line, row in _rows(source, _LISTING_HEADER[:3], _LISTING_HEADER[3:], "listings"):
        start = _iso_date(row["start"], "start", line)
        end = _iso_date(row["end"], "end", line) if row.get("end") else None
        value = None
        if row.get("delist_value"):
            try:
                value = Decimal(row["delist_value"])
            except InvalidOperation:
                raise ValueError(
                    f"line {line}: delist_value must be a decimal number, "
                    f"got {row['delist_value']!r}"
                ) from None
        try:
            out.append(
                Listing(row["symbol"], row["market"], start, end, value, row.get("reason", ""))
            )
        except ValueError as exc:
            raise ValueError(f"line {line}: {exc}") from None
    return out


def load_memberships_csv(source: TextIO | str | Path) -> list[Membership]:
    """Parse ``index,symbol,start[,end]`` rows (header required, ISO dates, ``end`` optional)."""
    if isinstance(source, str | Path):
        with open(source, newline="", encoding="utf-8") as handle:
            return load_memberships_csv(handle)
    out = []
    for line, row in _rows(source, _MEMBERSHIP_HEADER[:3], _MEMBERSHIP_HEADER[3:], "memberships"):
        start = _iso_date(row["start"], "start", line)
        end = _iso_date(row["end"], "end", line) if row.get("end") else None
        try:
            out.append(Membership(row["index"], row["symbol"], start, end))
        except ValueError as exc:
            raise ValueError(f"line {line}: {exc}") from None
    return out


def universe_from_csv(
    listings: TextIO | str | Path, memberships: TextIO | str | Path | None = None
) -> Universe:
    """Build a :class:`Universe` from a listings CSV and an optional memberships CSV."""
    return Universe(
        load_listings_csv(listings),
        () if memberships is None else load_memberships_csv(memberships),
    )
