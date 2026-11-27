"""Continuous futures series from individual contract series, with an exact roll log.

``VN30F1M`` style series are built by stitching contracts: use the front contract until a roll
rule fires, then the next one.  :func:`continuous_series` does the stitching and (optionally)
back-adjusts the earlier segments so that the stitched series carries **no roll jump**.

Roll rules (``roll=``)
----------------------
* ``"expiry"``: roll ``days_before`` sessions before the contract's expiry.  Sessions are the
  union of the dates present in the data; the expiry session is the last session on or before
  the expiry date.  ``days_before=0`` switches on the expiry session itself, ``1`` (default) the
  session before.
* ``"volume"``: roll on the first session where the next contract's volume exceeds the current
  one's (never back).  ``"oi"``: the same with open interest.
* Every rule also forces a roll after a contract's expiry date has passed.

A roll that happens at session ``r`` means ``r`` is the *first* session shown from the new
contract.  The roll gap is measured at the previous session ``p`` (the last one shown from the
old contract) as ``new_close(p) - old_close(p)``; both contracts must have a bar on ``p``,
otherwise ``ValueError`` (a gap cannot be measured without an overlap).

Adjustment (``adjust=``), applied to open/high/low/close of earlier segments (volume and open
interest are never touched), anchored on the latest contract so the most recent prices equal the
raw ones:

* ``"none"``: raw splice; the roll-day return includes the spread jump.
* ``"difference"``: add the sum of the later roll gaps.  The stitched return (price difference)
  equals the live contract's own return on every session including roll sessions.
* ``"ratio"``: multiply by the product of the later ``new_close(p) / old_close(p)``, so the
  stitched *percentage* return equals the live contract's own.

Each :class:`RollEvent` records the date, both contracts, the reason, both closes at ``p``, the
gap and the ratio, so every adjustment can be reproduced by hand.  Prices are exact ``Decimal``;
nothing here needs NumPy.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TextIO

from vietquant.tables import Table

ROLL_RULES = ("expiry", "volume", "oi")
ADJUSTMENTS = ("none", "difference", "ratio")


@dataclass(frozen=True, slots=True)
class ContractBar:
    """One daily bar of one contract."""

    day: date
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal = Decimal(0)
    open_interest: Decimal = Decimal(0)

    def __post_init__(self) -> None:
        if not isinstance(self.day, date):
            raise TypeError("day must be a date")
        for name in ("open", "high", "low", "close"):
            value = getattr(self, name)
            if not isinstance(value, Decimal) or not value.is_finite() or not value > 0:
                raise ValueError(f"{name} must be a positive finite Decimal")
        if self.high < max(self.open, self.close) or self.low > min(self.open, self.close):
            raise ValueError(f"inconsistent OHLC on {self.day}")
        for name in ("volume", "open_interest"):
            value = getattr(self, name)
            if not isinstance(value, Decimal) or not value.is_finite() or value < 0:
                raise ValueError(f"{name} must be a nonnegative finite Decimal")


@dataclass(frozen=True, slots=True)
class ContractSeries:
    """The daily bars of one contract and its last trading day."""

    symbol: str
    expiry: date
    bars: tuple[ContractBar, ...]

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("symbol must be non-empty")
        days = [b.day for b in self.bars]
        if days != sorted(set(days)):
            raise ValueError(f"{self.symbol}: bars must have strictly increasing dates")

    @classmethod
    def vn30f(cls, symbol: str, bars: Iterable[ContractBar]) -> ContractSeries:
        """A VN30F contract (legacy ``VN30F2612`` or KRX ``41I1GC000`` code) with its expiry."""
        from vietquant.markets.vn import parse_vn30f_symbol, vn30f_expiry

        year, month = parse_vn30f_symbol(symbol)
        return cls(symbol, vn30f_expiry(year, month), tuple(bars))


@dataclass(frozen=True, slots=True)
class ContinuousRow:
    """A stitched session: prices are adjusted, ``close_raw`` is the contract's own close."""

    day: date
    contract: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    open_interest: Decimal
    close_raw: Decimal


@dataclass(frozen=True, slots=True)
class RollEvent:
    """A roll: ``day`` is the first session of ``to_contract``; the gap is read at ``gap_day``."""

    day: date
    gap_day: date
    from_contract: str
    to_contract: str
    reason: str
    old_close: Decimal
    new_close: Decimal

    @property
    def gap(self) -> Decimal:
        return self.new_close - self.old_close

    @property
    def ratio(self) -> Decimal:
        return self.new_close / self.old_close


@dataclass(frozen=True, slots=True)
class ContinuousSeries:
    rows: tuple[ContinuousRow, ...]
    rolls: tuple[RollEvent, ...]
    roll: str
    adjust: str

    def to_table(self) -> Table:
        """Columns ``day, contract, open, high, low, close, volume, open_interest, close_raw``
        (prices as ``float``, as every :class:`~vietquant.tables.Table`)."""
        cols: dict[str, list[object]] = {
            "day": [],
            "contract": [],
            "open": [],
            "high": [],
            "low": [],
            "close": [],
            "volume": [],
            "open_interest": [],
            "close_raw": [],
        }
        for r in self.rows:
            cols["day"].append(r.day.isoformat())
            cols["contract"].append(r.contract)
            for k in ("open", "high", "low", "close", "volume", "open_interest", "close_raw"):
                cols[k].append(float(getattr(r, k)))
        return Table(cols, name="continuous")

    def roll_table(self) -> Table:
        """The roll log: ``day, gap_day, from, to, reason, old_close, new_close, gap``."""
        cols: dict[str, list[object]] = {
            k: []
            for k in ("day", "gap_day", "from", "to", "reason", "old_close", "new_close", "gap")
        }
        for e in self.rolls:
            cols["day"].append(e.day.isoformat())
            cols["gap_day"].append(e.gap_day.isoformat())
            cols["from"].append(e.from_contract)
            cols["to"].append(e.to_contract)
            cols["reason"].append(e.reason)
            cols["old_close"].append(float(e.old_close))
            cols["new_close"].append(float(e.new_close))
            cols["gap"].append(float(e.gap))
        return Table(cols, name="rolls")


def continuous_series(
    contracts: Iterable[ContractSeries] | Mapping[str, ContractSeries],
    *,
    roll: str = "expiry",
    days_before: int = 1,
    adjust: str = "difference",
) -> ContinuousSeries:
    """Stitch ``contracts`` into one continuous series (see the module docstring)."""
    if roll not in ROLL_RULES:
        raise ValueError(f"roll must be one of {ROLL_RULES}")
    if adjust not in ADJUSTMENTS:
        raise ValueError(f"adjust must be one of {ADJUSTMENTS}")
    if isinstance(days_before, bool) or not isinstance(days_before, int) or days_before < 0:
        raise ValueError("days_before must be a nonnegative integer")
    series = list(contracts.values() if isinstance(contracts, Mapping) else contracts)
    series = [s for s in series if s.bars]
    if not series:
        raise ValueError("need at least one contract with bars")
    if len({s.symbol for s in series}) != len(series):
        raise ValueError("duplicate contract symbols")
    chain = sorted(series, key=lambda s: (s.expiry, s.symbol))
    by_day = [{b.day: b for b in s.bars} for s in chain]
    sessions = sorted({b.day for s in chain for b in s.bars})

    def roll_session(i: int) -> date:
        """First session on which contract ``i`` is due to be left (``expiry`` rule)."""
        expiry = chain[i].expiry
        at_or_before = [k for k, d in enumerate(sessions) if d <= expiry]
        if not at_or_before:
            return sessions[0]
        return sessions[max(0, at_or_before[-1] - days_before)]

    due_day = [roll_session(i) for i in range(len(chain))] if roll == "expiry" else []

    def metric(i: int, d: date) -> Decimal:
        bar = by_day[i][d]
        return bar.volume if roll == "volume" else bar.open_interest

    current = next(i for i in range(len(chain)) if sessions[0] in by_day[i])
    picked: list[tuple[date, int]] = []
    rolls: list[RollEvent] = []
    previous: date | None = None
    for d in sessions:
        if d > chain[-1].expiry:
            break
        reason = ""
        while current < len(chain) - 1:
            nxt = current + 1
            if roll == "expiry" and d >= due_day[current]:
                reason = "expiry"
            elif d > chain[current].expiry:
                reason = "expired"
            elif (
                roll != "expiry"
                and d in by_day[current]
                and d in by_day[nxt]
                and metric(nxt, d) > metric(current, d)
            ):
                reason = roll
            else:
                break
            if d not in by_day[nxt]:
                if reason in ("expiry", "expired") and d > chain[current].expiry:
                    raise ValueError(
                        f"{chain[nxt].symbol} has no bar on {d} but {chain[current].symbol} expired"
                    )
                reason = ""
                break
            if previous is None:
                raise ValueError("cannot roll on the first session")
            if previous not in by_day[current] or previous not in by_day[nxt]:
                raise ValueError(
                    f"cannot roll {chain[current].symbol} -> {chain[nxt].symbol} on {d}: both "
                    f"need a bar on the previous session {previous} to measure the gap"
                )
            rolls.append(
                RollEvent(
                    d,
                    previous,
                    chain[current].symbol,
                    chain[nxt].symbol,
                    reason,
                    by_day[current][previous].close,
                    by_day[nxt][previous].close,
                )
            )
            current = nxt
            reason = ""
        if d in by_day[current] and d <= chain[current].expiry:
            picked.append((d, current))
            previous = d
        elif d in by_day[current]:
            previous = d

    offsets = _offsets(picked, chain, rolls, adjust)
    rows = []
    for (d, i), off in zip(picked, offsets, strict=True):
        b = by_day[i][d]
        if adjust == "ratio":
            px = (b.open * off, b.high * off, b.low * off, b.close * off)
        else:
            px = (b.open + off, b.high + off, b.low + off, b.close + off)
        rows.append(ContinuousRow(d, chain[i].symbol, *px, b.volume, b.open_interest, b.close))
    return ContinuousSeries(tuple(rows), tuple(rolls), roll, adjust)


def _offsets(
    picked: Sequence[tuple[date, int]],
    chain: Sequence[ContractSeries],
    rolls: Sequence[RollEvent],
    adjust: str,
) -> list[Decimal]:
    """Cumulative adjustment of each picked session (0 / 1 for the latest segment)."""
    neutral = Decimal(1) if adjust == "ratio" else Decimal(0)
    if adjust == "none" or not rolls:
        return [neutral] * len(picked)
    # Adjustment of a row = combination of the roll factors dated after the row's own segment.
    by_symbol = {s.symbol: k for k, s in enumerate(chain)}
    after: dict[int, Decimal] = {}
    total = neutral
    for event in reversed(rolls):
        after[by_symbol[event.from_contract]] = total = (
            total * event.ratio if adjust == "ratio" else total + event.gap
        )
    out = []
    for _, i in picked:
        out.append(after.get(i, neutral))
    return out


# --- CSV ----------------------------------------------------------------------------------

_CSV_HEADER = ["symbol", "expiry", "date", "open", "high", "low", "close", "volume"]


def load_contracts_csv(source: TextIO | str | Path) -> list[ContractSeries]:
    """Parse ``symbol,expiry,date,open,high,low,close,volume[,open_interest]`` rows.

    Dates are ISO ``YYYY-MM-DD``; every row of a symbol must carry the same expiry.  A malformed
    row raises ``ValueError`` naming its line.
    """
    close = False
    if isinstance(source, str | Path):
        handle: TextIO = open(source, newline="", encoding="utf-8")  # noqa: SIM115
        close = True
    else:
        handle = source
    try:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or list(reader.fieldnames[: len(_CSV_HEADER)]) != _CSV_HEADER:
            raise ValueError(f"contracts csv: header must start with {','.join(_CSV_HEADER)}")
        expiries: dict[str, date] = {}
        bars: dict[str, list[ContractBar]] = {}
        for row in reader:
            line = reader.line_num
            try:
                symbol = row["symbol"].strip()
                expiry = date.fromisoformat(row["expiry"].strip())
                if expiries.setdefault(symbol, expiry) != expiry:
                    raise ValueError("expiry differs between rows of one symbol")
                bars.setdefault(symbol, []).append(
                    ContractBar(
                        date.fromisoformat(row["date"].strip()),
                        Decimal(row["open"]),
                        Decimal(row["high"]),
                        Decimal(row["low"]),
                        Decimal(row["close"]),
                        Decimal(row["volume"] or "0"),
                        Decimal(row.get("open_interest") or "0"),
                    )
                )
            except (ValueError, InvalidOperation, TypeError) as exc:
                raise ValueError(f"contracts csv line {line}: {exc}") from None
        return [ContractSeries(s, expiries[s], tuple(b)) for s, b in bars.items()]
    finally:
        if close:
            handle.close()


__all__ = [
    "ADJUSTMENTS",
    "ROLL_RULES",
    "ContinuousRow",
    "ContinuousSeries",
    "ContractBar",
    "ContractSeries",
    "RollEvent",
    "continuous_series",
    "load_contracts_csv",
]
