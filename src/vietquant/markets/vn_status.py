"""Stock-status timelines and the rules of restricted stocks (HOSE).

HOSE flags every security with a status symbol (HOSE rulebook, Feb 2026, section 10;
:data:`SOURCES` ``hose_rules``):

========  ==============================================================  ==================
symbol    meaning                                                         :class:`Status`
========  ==============================================================  ==================
WID       warned, disclosure-related                                      ``WARNING``
WFR       warned, financial-statement related                             ``WARNING``
WOV       warned, other reasons                                           ``WARNING``
CTR       under control                                                   ``CONTROL``
RES       trading restricted                                              ``RESTRICTED``
C&R       under control **and** trading restricted                        ``CONTROL_RESTRICTED``
SUS       trading suspended / halted                                      ``SUSPENDED``
SLS       suspended / halted for 25 or more consecutive trading days      ``SUSPENDED``
NWE/NWN   newly listed stock, fund or ETF / newly listed covered warrant  ``NORMAL``
========  ==============================================================  ==================

:class:`Status.DELISTING_PENDING` has no exchange symbol; it is accepted by name only.  Art. 45(5)
of Decision 22 says a stock whose delisting was decided keeps trading for at most 30 days from the
decision (except the cases of art. 120(4) of Decree 155/2020/ND-CP, which were not read), so no
board rule changes while it is pending and none is applied; the last trading day and the exception
are **[unverified]**.

**Restricted stocks** (``RES`` and ``C&R``) trade only whole lots by *periodic* call auctions
(HOSE rulebook section 3, VNDirect KRX list item 4): the opening auction 09:00-09:15 (LO and
ATO), then **15 periodic auctions of 15 minutes each** - 09:15-11:30 (nine of them) and
13:00-14:30 (six) - with LO only, and the closing auction 14:30-14:45 (LO and ATC): 17 uncrossings a
day.  No orders may be edited or cancelled during the opening and closing auctions, nor in the
**last 5 minutes** of each periodic auction.  :func:`restricted_schedule` lists the windows and
:func:`rules_for_status` turns a HOSE profile into the restricted-stock profile (LO/ATO/ATC only,
no MTL, no odd lots).  ``CONTROL`` and ``WARNING`` stocks trade normally on the board.  Odd lots of
a restricted stock are refused: annex III 1(a) of Decision 22/QD-HDTV of the Vietnam Exchange
(2025-04-18, ``sgdcvn_qd22``) says a restricted stock "trades only round lots by periodic call
auction" (VNDirect FAQ item 4 repeats it).  The annex does not say whether a negotiated
(put-through) trade of a restricted stock is allowed, so that is **[unverified]**.  Restricted
status itself follows art. 38: audited annual or reviewed half-year statements filed more than 45
days after their deadline, or further disclosure breaches after the stock was put under control.

The core :class:`~vietquant.markets.base.Phase` enum has no periodic-auction phase; the
restricted sessions use ``Phase.OPENING_AUCTION`` ("call auction that uncrosses at its end") for
the opening and the 15 periodic auctions and ``Phase.CLOSING_AUCTION`` for the last one
(:data:`PERIODIC_PHASE`).
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta
from enum import Enum
from pathlib import Path
from typing import TextIO

from vietquant.markets.base import MarketRules, Phase, Session
from vietquant.markets.rulebook import (
    Rulebook,
    RulebookCoverageError,
    RuleVersion,
    as_rulebook,
    rule_fields,
)
from vietquant.markets.vn import SOURCES as _VN_SOURCES
from vietquant.markets.vn_calendar import vn_trading_calendar

SOURCES: dict[str, str] = {
    "hose_rules": _VN_SOURCES["hose_rules"],
    "vndirect_krx": (
        "https://support.vndirect.com.vn/hc/vi/articles/"
        "46212519665689-Nh%E1%BB%AFng-thay-%C4%91%E1%BB%95i-quan-tr%E1%BB%8Dng-c%E1%BB%A7a-h%E1%BB%87-th%E1%BB%91ng-KRX"
    ),
    "sgdcvn_qd22": (
        "https://dulieuphapluat.vn/van-ban/van-ban-moi/quyet-dinh-22qd-hdtv-nam-2025-ve-quy-che-"
        "niem-yet-va-giao-dich-chung-khoan-niem-yet-do-so-giao-dich-chung-khoan-viet-nam-ban-"
        "hanh-1222606.html"
    ),  # Vietnam Exchange Decision 22/QD-HDTV, 2025-04-18: art. 38, 45(5), annex III 1(a)
    # HOSE restricted stocks traded in the afternoon session only from 2022-05-25 (news report
    # of the HOSE decision; the HOSE text itself was not read)
    "vietnamplus_restricted_2022": (
        "https://www.vietnamplus.vn/hose-quy-dinh-thoi-gian-giao-dich-voi-co-phieu-thuoc-dien-"
        "bi-han-che-post792581.vnp"
    ),
}

#: KRX go-live on HOSE: restricted stocks trade in periodic call auctions from this date on.
PERIODIC_AUCTIONS_FROM = date(2025, 5, 5)
#: Why a restricted spell before :data:`PERIODIC_AUCTIONS_FROM` cannot be simulated.
RESTRICTED_BEFORE_KRX = (
    "HOSE restricted stocks before 2025-05-05 traded in the afternoon session only (from "
    "2022-05-25; earlier arrangements not read); that schedule is not encoded, and the periodic "
    "call auctions of the KRX rules did not exist yet"
)

#: Length of one periodic call auction of a restricted stock.
PERIODIC_MINUTES = 15
#: Orders cannot be edited or cancelled in the last minutes of each periodic auction.
AMEND_LOCK_MINUTES = 5
#: Phase used for the periodic call auctions (the core enum has no dedicated member).
PERIODIC_PHASE = Phase.OPENING_AUCTION


class Status(Enum):
    NORMAL = "normal"
    WARNING = "warning"
    CONTROL = "control"
    RESTRICTED = "restricted"
    CONTROL_RESTRICTED = "control_restricted"
    SUSPENDED = "suspended"
    DELISTING_PENDING = "delisting_pending"


#: HOSE status symbol -> status (HOSE rulebook section 10).
HOSE_STATUS_CODES: dict[str, Status] = {
    "WID": Status.WARNING,
    "WFR": Status.WARNING,
    "WOV": Status.WARNING,
    "CTR": Status.CONTROL,
    "RES": Status.RESTRICTED,
    "C&R": Status.CONTROL_RESTRICTED,
    "SUS": Status.SUSPENDED,
    "SLS": Status.SUSPENDED,
    "NWE": Status.NORMAL,
    "NWN": Status.NORMAL,
}
#: Statuses whose stocks trade by periodic call auctions only.
RESTRICTED_STATUSES = frozenset({Status.RESTRICTED, Status.CONTROL_RESTRICTED})


def parse_status(text: str) -> Status:
    """A :class:`Status` from its name (``"restricted"``) or a HOSE symbol (``"C&R"``)."""
    key = text.strip()
    if key.upper() in HOSE_STATUS_CODES:
        return HOSE_STATUS_CODES[key.upper()]
    try:
        return Status(key.lower())
    except ValueError:
        raise ValueError(
            f"unknown status {text!r}; use one of {[s.value for s in Status]} or a HOSE symbol "
            f"{sorted(HOSE_STATUS_CODES)}"
        ) from None


@dataclass(frozen=True, slots=True)
class StatusSpell:
    """``symbol`` has ``status`` on ``[start, end)`` (``end=None``: until further notice)."""

    symbol: str
    start: date
    end: date | None
    status: Status
    code: str = ""

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("symbol must be non-empty")
        if not isinstance(self.status, Status):
            raise TypeError("status must be a Status")
        if not isinstance(self.start, date) or isinstance(self.start, datetime):
            raise TypeError("start must be a date")
        if self.end is not None and not self.start < self.end:
            raise ValueError(
                f"{self.symbol}: spell end {self.end} must be after start {self.start}"
            )


class StatusTimeline:
    """Status spells per symbol; a day with no spell is ``Status.NORMAL``."""

    def __init__(self, spells: Iterable[StatusSpell] = ()) -> None:
        by_symbol: dict[str, list[StatusSpell]] = {}
        for spell in spells:
            by_symbol.setdefault(spell.symbol, []).append(spell)
        self._spells: dict[str, tuple[StatusSpell, ...]] = {}
        for symbol, rows in by_symbol.items():
            rows.sort(key=lambda s: s.start)
            for a, b in zip(rows, rows[1:], strict=False):
                if a.end is None or a.end > b.start:
                    raise ValueError(
                        f"{symbol}: status spells overlap ({a.status.value} from {a.start} and "
                        f"{b.status.value} from {b.start})"
                    )
            self._spells[symbol] = tuple(rows)

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(sorted(self._spells))

    def spells(self, symbol: str) -> tuple[StatusSpell, ...]:
        return self._spells.get(symbol, ())

    def status_on(self, symbol: str, day: date) -> Status:
        for spell in self._spells.get(symbol, ()):
            if spell.start <= day and (spell.end is None or day < spell.end):
                return spell.status
        return Status.NORMAL

    def rulebook(
        self, symbol: str, base: MarketRules | Rulebook, id: str | None = None
    ) -> Rulebook:
        """Symbol-level :class:`Rulebook`: ``base``'s version in force while normal,
        restricted-stock rules during ``RES``/``C&R`` spells (:func:`rules_for_status`).

        ``base`` may be dated (``get_rulebook("vn.hose")``): the book starts at its first
        version, keeps its coverage and strictness, and a restricted spell before
        :data:`PERIODIC_AUCTIONS_FROM` is a version marked not simulable
        (:data:`RESTRICTED_BEFORE_KRX`).  Status versions over an unsourced ``base`` (a plain
        profile) carry every field the status sources do not set.  Suspended days keep
        ``base`` (a suspended stock has no bars; the engine's wide-band return rule handles the
        way back)."""
        book = as_rulebook(base)
        spells = self.spells(symbol)
        points = {v.effective for v in book.versions}
        for spell in spells:
            points.add(spell.start)
            if spell.end is not None:
                points.add(spell.end)
            if (
                spell.status in RESTRICTED_STATUSES
                and spell.start < PERIODIC_AUCTIONS_FROM
                and (spell.end is None or spell.end > PERIODIC_AUCTIONS_FROM)
            ):
                points.add(PERIODIC_AUCTIONS_FROM)
        status_sources = (SOURCES["hose_rules"], SOURCES["vndirect_krx"])
        versions: list[RuleVersion] = []
        was_restricted = False
        for point in sorted(p for p in points if p >= book.versions[0].effective):
            held = [v for v in book.versions if v.effective <= point][-1]
            status = self.status_on(symbol, point)
            restricted = status in RESTRICTED_STATUSES
            if not restricted and held.effective == point:
                versions.append(held)
                was_restricted = False
                continue
            if not restricted and not was_restricted:
                continue  # a status that trades under the base rules: nothing changes
            was_restricted = restricted
            summary = f"status {status.value}"
            if restricted and point < PERIODIC_AUCTIONS_FROM:
                rules = held.rules
                documented: frozenset[str] = frozenset()
                sources = (SOURCES["vietnamplus_restricted_2022"],)
                unsupported = (*held.unsupported, RESTRICTED_BEFORE_KRX)
                simulable = False
            else:
                rules = rules_for_status(held.rules, status, on=point) or held.rules
                documented = (
                    frozenset({"calendar", "order_types", "odd_lot_allowed"})
                    if restricted
                    else frozenset()
                )
                sources = status_sources
                unsupported, simulable = held.unsupported, held.simulable
            if held.sources:
                carried = held.carried
                sources = (*held.sources, *sources)
            else:  # the base rules are unsourced: only the status fields are documented
                undocumented = rule_fields(rules) - {"currency", "multiplier"} - documented
                carried = tuple(sorted(undocumented))
            versions.append(
                replace(
                    held,
                    effective=point,
                    rules=rules,
                    sources=sources,
                    summary=summary,
                    carried=carried,
                    unsupported=unsupported,
                    simulable=simulable,
                )
            )
        return Rulebook(
            id or f"{symbol}:{book.id}", versions, strict=book.strict, before=book.before
        )


_CSV_HEADER = ["symbol", "start", "end", "status"]


def load_status_csv(source: TextIO | str | Path) -> StatusTimeline:
    """Parse ``symbol,start,end,status[,code]`` rows (header required; ``end`` may be empty).

    ``status`` is a name or a HOSE symbol.  A malformed row raises ``ValueError`` with its line.
    """
    close = False
    if isinstance(source, str | Path):
        handle: TextIO = open(source, newline="", encoding="utf-8")
        close = True
    else:
        handle = source
    try:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or list(reader.fieldnames[:4]) != _CSV_HEADER:
            raise ValueError(f"status csv: header must start with {','.join(_CSV_HEADER)}")
        spells = []
        for row in reader:
            try:
                end = row["end"].strip()
                spells.append(
                    StatusSpell(
                        row["symbol"].strip(),
                        date.fromisoformat(row["start"].strip()),
                        date.fromisoformat(end) if end else None,
                        parse_status(row["status"]),
                        (row.get("code") or "").strip(),
                    )
                )
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"status csv line {reader.line_num}: {exc}") from None
        return StatusTimeline(spells)
    finally:
        if close:
            handle.close()


# --- restricted-stock periodic auctions ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AuctionWindow:
    """One call auction of a restricted stock: ``kind`` is ``"opening"``, ``"periodic"`` (index
    1-15) or ``"closing"``; ``amend_locked_from`` is when edits/cancels stop (``start`` for the
    opening and closing auctions, 5 minutes before ``end`` for periodic ones)."""

    index: int
    kind: str
    start: time
    end: time
    order_types: tuple[str, ...]
    amend_locked_from: time


def _plus(t: time, minutes: int) -> time:
    return (datetime.combine(date.min, t) + timedelta(minutes=minutes)).time()


def restricted_schedule() -> tuple[AuctionWindow, ...]:
    """The 17 auctions of a restricted stock's day (HOSE rulebook section 3)."""
    out = [AuctionWindow(0, "opening", time(9, 0), time(9, 15), ("LO", "ATO"), time(9, 0))]
    index = 0
    for start, stop in ((time(9, 15), time(11, 30)), (time(13, 0), time(14, 30))):
        t = start
        while t < stop:
            index += 1
            end = _plus(t, PERIODIC_MINUTES)
            out.append(
                AuctionWindow(index, "periodic", t, end, ("LO",), _plus(end, -AMEND_LOCK_MINUTES))
            )
            t = end
    out.append(
        AuctionWindow(index + 1, "closing", time(14, 30), time(14, 45), ("LO", "ATC"), time(14, 30))
    )
    return tuple(out)


def can_amend(at: time) -> bool:
    """Whether a restricted stock's order may be edited or cancelled at venue-local ``at``:
    only inside a periodic auction and before its last 5 minutes."""
    for window in restricted_schedule():
        if window.start <= at < window.end:
            return window.kind == "periodic" and at < window.amend_locked_from
    return False


def rules_for_status(
    rules: MarketRules, status: Status, *, on: date | None = None
) -> MarketRules | None:
    """The venue rules a stock in ``status`` trades under; ``None`` if it cannot trade.

    * ``SUSPENDED`` -> ``None``.
    * ``RESTRICTED`` / ``CONTROL_RESTRICTED`` -> ``rules`` with the periodic-auction sessions of
      :func:`restricted_schedule`, ``order_types=("LO", "ATO", "ATC")`` and no odd lots.  Only
      the HOSE profile is sourced: other venues raise ``ValueError``.  The auctions exist from
      the KRX go-live (:data:`PERIODIC_AUCTIONS_FROM`): a day ``on`` before it, or HOSE rules of
      that era (they list ``MP``, renamed ``MTL`` at the go-live), raise
      :class:`~vietquant.markets.rulebook.RulebookCoverageError` (:data:`RESTRICTED_BEFORE_KRX`).
    * everything else (``NORMAL``, ``WARNING``, ``CONTROL``, ``DELISTING_PENDING``) -> ``rules``.
    """
    if status is Status.SUSPENDED:
        return None
    if status not in RESTRICTED_STATUSES:
        return rules
    if not rules.id.startswith("vn.hose"):
        raise ValueError(
            f"restricted-stock periodic auctions are sourced for HOSE only, not {rules.id!r}"
        )
    if (on is not None and on < PERIODIC_AUCTIONS_FROM) or "MTL" not in rules.order_types:
        when = f"on {on}" if on is not None else "under pre-KRX HOSE rules"
        raise RulebookCoverageError(
            f"restricted-stock rules {when} cannot be simulated: {RESTRICTED_BEFORE_KRX} "
            f"({SOURCES['vietnamplus_restricted_2022']})"
        )
    sessions: list[Session] = []
    for window in restricted_schedule():
        if window.kind == "opening" or window.kind == "periodic":
            phase = PERIODIC_PHASE
        else:
            phase = Phase.CLOSING_AUCTION
        if window.kind == "periodic" and window.start == time(13, 0):
            sessions.append(Session(Phase.BREAK, time(11, 30), time(13, 0)))
        sessions.append(Session(phase, window.start, window.end))
    return replace(
        rules,
        name=f"{rules.name} (restricted: periodic call auctions)",
        calendar=vn_trading_calendar(rules.id, sessions),
        order_types=("LO", "ATO", "ATC"),
        odd_lot_allowed=False,
        notes=(
            *rules.notes,
            "Restricted/controlled-and-restricted status: opening auction, 15 periodic call "
            "auctions of 15 minutes and the closing auction; LO only except ATO/ATC in the "
            "opening/closing auction; no edits or cancels in the opening and closing auctions "
            f"or the last 5 minutes of a periodic one: {SOURCES['hose_rules']}; "
            f"{SOURCES['vndirect_krx']} (item 4).",
        ),
    )


__all__ = [
    "AMEND_LOCK_MINUTES",
    "HOSE_STATUS_CODES",
    "PERIODIC_AUCTIONS_FROM",
    "PERIODIC_MINUTES",
    "PERIODIC_PHASE",
    "RESTRICTED_BEFORE_KRX",
    "RESTRICTED_STATUSES",
    "SOURCES",
    "AuctionWindow",
    "Status",
    "StatusSpell",
    "StatusTimeline",
    "can_amend",
    "load_status_csv",
    "parse_status",
    "restricted_schedule",
    "rules_for_status",
]
