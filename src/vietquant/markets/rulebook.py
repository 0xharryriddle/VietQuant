"""Effective-dated venue rules: what the venue enforced on each date, not just today.

A venue's rules change: Vietnam's settlement lag shortened, HOSE's board lot went from 10 to 100,
US equities moved from T+3 to T+2 to T+1, HNX stocks move to HOSE on 2026-12-28.  A backtest of
2019 under 2026 rules is anachronistic.  A :class:`Rulebook` is a dated sequence of
:class:`RuleVersion` s; :meth:`Rulebook.at` returns the version in force on a date and the bar
engine resolves it bar by bar (``BacktestConfig.markets`` accepts a rulebook wherever it accepts
:class:`~vietquant.markets.base.MarketRules`).

* A version is in force from its ``effective`` date (inclusive) until the next version's.
* Before the first version the rulebook raises :class:`RulebookDateError`: it never guesses
  rules it has no record of.  :meth:`Rulebook.single` (``effective=date.min``, no source) is the
  "one rule set for all time" case: the current profile applied to every date, labelled as such.
* All versions share one currency, one timezone and one contract multiplier, so cash and sizing
  stay consistent across a change.
* :func:`venue_transfer` joins the rulebook of the old venue and the new one at a date: the
  symbol-level book of a stock that moves exchange, optionally with a restricted first session.

**Coverage.**  A version records what its sources establish, not only a rule set:

* ``sources`` are the URLs it was read in and ``published`` the date the source fixing it was
  published (an announcement, notice or rule release; ``None`` when not recorded);
* ``carried`` names the :class:`MarketRules` fields whose value is *not* documented for the
  version's period: they are copied from another version (usually the current profile);
* ``unsupported`` lists rules the sources impose in the period that :class:`MarketRules` and
  the engines cannot enforce (for example no negotiated trades on a transferred stock's first
  session).  Standing model limits written in a profile's notes are not repeated here.
* ``simulable=False`` marks a version recorded for its documented facts whose period the
  engines cannot simulate at all (for example a fee schedule :class:`FeeSchedule
  <vietquant.markets.base.FeeSchedule>` cannot express); ``unsupported`` says why.
* ``suspended=True`` marks a period in which the venue (or the symbol of a symbol-level book)
  takes no order at all, for example the HNX share market after its last session
  (2026-12-23).  :func:`halt_reason` words the refusal from the version's ``summary``; the bar
  engine, the simulated venue and the runtime risk engine reject every order with it, also one
  that was already waiting when the suspension began.

A version is *certified* when it has sources, carries no field, lists nothing unsupported and is
not a what-if scenario.  :meth:`Rulebook.at` returns the version in force when it is simulable
(read ``carried`` and ``unsupported`` on it) and raises :class:`RulebookCoverageError` when it is
not; a *strict* rulebook (:meth:`Rulebook.strictly`,
``vietquant.markets.get_rulebook(id, policy="strict")``) also raises instead of returning a
version that is not certified, so a strict backtest only runs on dates whose rules are
documented in full.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import KW_ONLY, dataclass, fields, replace
from datetime import date
from typing import Any

from vietquant.markets.base import MarketRules

#: Fields that name or annotate a rule set rather than state a rule.
_LABELS = frozenset({"id", "name", "notes"})
#: Fields every version of a rulebook shares (checked by :class:`Rulebook`).
_SHARED = frozenset({"currency", "multiplier"})


class RulebookDateError(ValueError):
    """A date before a rulebook's first sourced version: no documented rules were in force."""


class RulebookCoverageError(RulebookDateError):
    """The version in force cannot be used: it is marked not simulable, or the rulebook is strict
    and the version is not certified (no source, carried fields or unsupported rules)."""


def rule_fields(rules: MarketRules) -> frozenset[str]:
    """The fields of ``rules`` that state a rule (every dataclass field but id, name, notes)."""
    return frozenset(f.name for f in fields(rules)) - _LABELS


@dataclass(frozen=True, slots=True)
class RuleVersion:
    """``rules`` in force from ``effective`` on; ``sources`` are the URLs a change was read in.

    ``published`` is when the source that fixes the version was published, ``carried`` the
    fields whose value is not documented for this period, ``unsupported`` the rules of the
    period that the engines cannot enforce and ``simulable=False`` a period they cannot simulate
    (see the module docstring).  ``summary_vi`` is the summary in Vietnamese, for Vietnamese
    answers (empty when none was written)."""

    effective: date
    rules: MarketRules
    sources: tuple[str, ...] = ()
    summary: str = ""
    _: KW_ONLY
    published: date | None = None
    carried: tuple[str, ...] = ()
    unsupported: tuple[str, ...] = ()
    simulable: bool = True
    suspended: bool = False
    matching_only: bool = False
    summary_vi: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.effective, date):
            raise TypeError("effective must be a date")
        if not isinstance(self.rules, MarketRules):
            raise TypeError("rules must be MarketRules")
        if isinstance(self.sources, str) or not all(isinstance(s, str) for s in self.sources):
            raise TypeError("sources must be a tuple of strings")
        if self.published is not None and not isinstance(self.published, date):
            raise TypeError("published must be a date or None")
        for name, value in (("carried", self.carried), ("unsupported", self.unsupported)):
            if not isinstance(value, tuple) or not all(isinstance(s, str) and s for s in value):
                raise TypeError(f"{name} must be a tuple of non-empty strings")
        unknown = set(self.carried) - rule_fields(self.rules)
        if unknown:
            raise ValueError(f"carried names fields MarketRules does not have: {sorted(unknown)}")
        if len(set(self.carried)) != len(self.carried):
            raise ValueError("carried names a field twice")
        if not isinstance(self.simulable, bool):
            raise TypeError("simulable must be a bool")
        if not isinstance(self.suspended, bool) or not isinstance(self.matching_only, bool):
            raise TypeError("suspended and matching_only must be bools")
        if not self.simulable and not self.unsupported:
            raise ValueError("a version that is not simulable must say why in unsupported")

    @classmethod
    def partial(
        cls,
        effective: date,
        rules: MarketRules,
        documented: Iterable[str],
        sources: tuple[str, ...],
        summary: str = "",
        *,
        published: date | None = None,
        unsupported: tuple[str, ...] = (),
        simulable: bool = True,
    ) -> RuleVersion:
        """A version whose sources document only the ``documented`` fields: every other rule
        field (bar the currency and multiplier a rulebook shares) is ``carried``."""
        named = frozenset(documented)
        unknown = named - rule_fields(rules)
        if unknown:
            raise ValueError(
                f"documented names fields MarketRules does not have: {sorted(unknown)}"
            )
        carried = tuple(sorted(rule_fields(rules) - _SHARED - named))
        return cls(
            effective,
            rules,
            sources,
            summary,
            published=published,
            carried=carried,
            unsupported=unsupported,
            simulable=simulable,
        )

    @property
    def certified(self) -> bool:
        """Sourced, nothing carried, nothing unsupported, not a scenario."""
        return not self.gaps()

    def gaps(self) -> tuple[str, ...]:
        """Why the version is not certified (empty when it is)."""
        out: list[str] = []
        if getattr(self, "scenario", False):
            out.append("it is a what-if scenario, not an official rule")
        if not self.sources:
            out.append("no source is recorded")
        if self.carried:
            out.append(f"fields carried from another version: {', '.join(self.carried)}")
        if self.unsupported:
            out.append(f"restrictions the engines cannot enforce: {'; '.join(self.unsupported)}")
        return tuple(out)


class Rulebook:
    """Dated rule versions of one venue (or one symbol's venue history).

    :meth:`at` refuses a version marked not simulable and, with ``strict=True``, every version
    that is not certified (:class:`RulebookCoverageError`); ``before`` is appended to the error
    raised before the first version (what is known about earlier dates and how to proceed)."""

    __slots__ = ("_days", "_ok", "before", "id", "strict", "versions")

    def __init__(
        self,
        id: str,
        versions: Iterable[RuleVersion],
        *,
        strict: bool = False,
        before: str = "",
    ) -> None:
        if not isinstance(id, str) or not id:
            raise ValueError("rulebook id must be a non-empty string")
        if not isinstance(strict, bool):
            raise TypeError("strict must be a bool")
        if not isinstance(before, str):
            raise TypeError("before must be a string")
        ordered = tuple(sorted(versions, key=lambda v: v.effective))
        if not ordered:
            raise ValueError(f"rulebook {id!r} needs at least one version")
        for version in ordered:
            if not isinstance(version, RuleVersion):
                raise ValueError("rulebook versions must be RuleVersion records")
        days = [v.effective for v in ordered]
        if len(set(days)) != len(days):
            raise ValueError(f"rulebook {id!r}: two versions share an effective date")
        first = ordered[0].rules
        for version in ordered[1:]:
            rules = version.rules
            if rules.currency != first.currency:
                raise ValueError(
                    f"rulebook {id!r}: currency changes from {first.currency} to {rules.currency} "
                    f"at {version.effective}"
                )
            if str(rules.calendar.tz) != str(first.calendar.tz):
                raise ValueError(f"rulebook {id!r}: timezone changes at {version.effective}")
            if rules.multiplier != first.multiplier:
                raise ValueError(
                    f"rulebook {id!r}: contract multiplier changes at {version.effective}"
                )
        self.id = id
        self.versions = ordered
        self.strict = strict
        self.before = before
        self._days = tuple(days)
        self._ok = tuple(v.certified if strict else v.simulable for v in ordered)

    @classmethod
    def single(cls, rules: MarketRules) -> Rulebook:
        """One rule set for all time (``effective=date.min``, no source: never certified)."""
        return cls(
            rules.id,
            [
                RuleVersion(
                    date.min,
                    rules,
                    summary="single version: the current profile applied to every date "
                    "(no dated history recorded)",
                )
            ],
        )

    def strictly(self) -> Rulebook:
        """This rulebook with ``strict=True`` (itself if it already is)."""
        if self.strict:
            return self
        return Rulebook(self.id, self.versions, strict=True, before=self.before)

    @property
    def latest(self) -> RuleVersion:
        return self.versions[-1]

    @property
    def currency(self) -> str:
        return self.versions[0].rules.currency

    def at(self, day: date) -> RuleVersion:
        """The version in force on ``day``; ``RulebookDateError`` before the first one and
        ``RulebookCoverageError`` when that version is not simulable (or, for a strict rulebook,
        not certified)."""
        at = self._index(day)
        version = self.versions[at]
        if not self._ok[at]:
            since = "always" if version.effective == date.min else f"since {version.effective}"
            if version.simulable:
                raise RulebookCoverageError(
                    f"strict rulebook {self.id!r} has no certified rules on {day} (version in "
                    f"force {since}): {'; '.join(version.gaps())}"
                )
            note = f" {self.before}" if self.before else ""
            raise RulebookCoverageError(
                f"rulebook {self.id!r} cannot simulate {day}: the version in force {since} "
                f"records rules the engines cannot express: {'; '.join(version.unsupported)}"
                f".{note}"
            )
        return version

    def in_force(self, day: date) -> RuleVersion:
        """The version in force on ``day``, also one that is not simulable or not certified: for
        stating the rules of a date, never for trading under them.  ``RulebookDateError`` before
        the first version."""
        return self.versions[self._index(day)]

    def _index(self, day: date) -> int:
        if not isinstance(day, date):
            raise TypeError("day must be a date")
        lo, hi = 0, len(self._days)
        while lo < hi:  # rightmost version with effective <= day
            mid = (lo + hi) // 2
            if self._days[mid] <= day:
                lo = mid + 1
            else:
                hi = mid
        if lo == 0:
            note = f" {self.before}" if self.before else ""
            raise RulebookDateError(
                f"rulebook {self.id!r} has no rules in force on {day}: "
                f"its first version is effective {self._days[0]}.{note}"
            )
        return lo - 1

    def changes_between(self, start: date, end: date) -> tuple[RuleVersion, ...]:
        """Versions that take effect after ``start`` up to and including ``end``."""
        return tuple(v for v in self.versions if start < v.effective <= end)

    def describe(self) -> list[dict[str, Any]]:
        """JSON-ready list: each version's date, summary, sources, coverage, rules and what it
        changed."""
        out: list[dict[str, Any]] = []
        previous: dict[str, Any] | None = None
        for version in self.versions:
            rules = version.rules.describe()
            changed: dict[str, list[Any]] = {}
            if previous is not None:
                for key, value in rules.items():
                    if key != "notes" and value != previous.get(key):
                        changed[key] = [previous.get(key), value]
            out.append(
                {
                    "effective": None
                    if version.effective == date.min
                    else version.effective.isoformat(),
                    "published": None
                    if version.published is None
                    else version.published.isoformat(),
                    "summary": version.summary,
                    "sources": list(version.sources),
                    "carried": list(version.carried),
                    "unsupported": list(version.unsupported),
                    "simulable": version.simulable,
                    "suspended": version.suspended,
                    "matching_only": version.matching_only,
                    "certified": version.certified,
                    "changed": changed,
                    "rules": rules,
                }
            )
            previous = rules
        return out

    def __repr__(self) -> str:
        mode = ", strict" if self.strict else ""
        return f"Rulebook({self.id!r}, {len(self.versions)} version(s) from {self._days[0]}{mode})"


def halt_reason(book_id: str, version: RuleVersion, lang: str = "en") -> str | None:
    """Why no order is accepted under ``version`` of the rulebook ``book_id``, or ``None`` when
    the version is not suspended.  The only wording of a rule-version suspension: every engine
    that refuses an order for it uses this text.  ``lang="vi"`` words it in Vietnamese from
    ``summary_vi``; a version without one keeps its English summary, marked as such."""
    if lang not in ("en", "vi"):
        raise ValueError(f"lang must be 'en' or 'vi', not {lang!r}")
    if not version.suspended:
        return None
    if lang == "en":
        return f"{book_id} takes no orders from {version.effective}: {version.summary}"
    summary = version.summary_vi or f"(tiếng Anh) {version.summary}"
    return f"{book_id} không nhận lệnh từ ngày {version.effective}: {summary}"


def halt_on(rules: MarketRules | Rulebook, day: date) -> str | None:
    """:func:`halt_reason` of the version in force on ``day`` (``None`` for plain rules, which
    are never suspended).  Raises like :meth:`Rulebook.at` for a date it cannot resolve."""
    if not isinstance(rules, Rulebook):
        return None
    return halt_reason(rules.id, rules.at(day))


def resumes_on(rules: MarketRules | Rulebook, day: date) -> date | None:
    """The first day on or after ``day`` whose version is not suspended: ``day`` itself when it
    trades, the start of the next trading version inside a suspension that ends (2026-12-28 for
    a mover's 2026-12-24/25 on ``hnx_to_hose()``), ``None`` when the book never trades again
    (``vn.hnx`` from 2026-12-24).  An order waits through a suspension that ends, as through a
    stock-status suspension, and only one that does not end refuses it (:func:`halt_on` gives
    the reason).  Plain rules always trade.  Raises like :meth:`Rulebook.at`."""
    if not isinstance(rules, Rulebook):
        return day
    version = rules.at(day)
    if not version.suspended:
        return day
    at = next(i for i, v in enumerate(rules.versions) if v is version)
    return next((v.effective for v in rules.versions[at + 1 :] if not v.suspended), None)


def halt_status(
    rules: MarketRules | Rulebook, day: date | None = None, lang: str = "en"
) -> dict[str, Any]:
    """JSON-ready trading status for a rule page: ``suspended``, ``suspended_from`` (ISO date of
    the first version of the suspension the version belongs to) and ``halt_reason``
    (:func:`halt_reason`, in ``lang``).  ``day`` picks the version in force on it; ``None`` the
    latest one, the version ``get_market`` describes, so ``vn.hnx`` reads suspended from
    2026-12-24.  Plain rules are never suspended."""
    if not isinstance(rules, Rulebook):
        return {"suspended": False, "suspended_from": None, "halt_reason": None}
    version = rules.latest if day is None else rules.in_force(day)
    if not version.suspended:
        return {"suspended": False, "suspended_from": None, "halt_reason": None}
    start = rules.versions.index(version)
    while start > 0 and rules.versions[start - 1].suspended:
        start -= 1
    return {
        "suspended": True,
        "suspended_from": rules.versions[start].effective.isoformat(),
        "halt_reason": halt_reason(rules.id, version, lang),
    }


def as_rulebook(rules: MarketRules | Rulebook) -> Rulebook:
    """``rules`` itself if it is a rulebook, else its single-version book."""
    if isinstance(rules, Rulebook):
        return rules
    if isinstance(rules, MarketRules):
        return Rulebook.single(rules)
    raise TypeError("expected MarketRules or Rulebook")


def rules_on(rules: MarketRules | Rulebook, day: date) -> MarketRules:
    """The :class:`MarketRules` in force on ``day`` (a plain ``MarketRules`` is always in force)."""
    return rules.at(day).rules if isinstance(rules, Rulebook) else rules


def latest_rules(rules: MarketRules | Rulebook) -> MarketRules:
    return rules.latest.rules if isinstance(rules, Rulebook) else rules


def all_rules(rules: MarketRules | Rulebook) -> tuple[MarketRules, ...]:
    """Every rule set a source can resolve to (one for plain rules)."""
    if isinstance(rules, Rulebook):
        return tuple(v.rules for v in rules.versions)
    return (rules,)


def venue_transfer(
    before: MarketRules | Rulebook,
    after: MarketRules | Rulebook,
    on: date,
    id: str | None = None,
    *,
    sources: tuple[str, ...] = (),
    summary: str = "",
    published: date | None = None,
    first_session: Callable[[RuleVersion], RuleVersion] | None = None,
) -> Rulebook:
    """Symbol-level book of a stock that trades under ``before`` until the day before ``on`` and
    under ``after`` from ``on``.

    The version in force on ``on`` is ``after``'s version for that date (keeping its coverage)
    with ``sources``, ``summary`` and ``published`` when given; ``after``'s own dated changes
    after ``on`` follow and ``before``'s versions from ``on`` on are dropped.  ``before`` must
    have rules before ``on``.

    ``first_session`` maps that landing version to the one of the first session alone (for
    example ``odd_lot_allowed=False`` and an ``unsupported`` note); ``after``'s rules then apply
    again from its next trading day.  The book is strict if either input is."""
    if not isinstance(on, date):
        raise TypeError("on must be a date")
    old, new = as_rulebook(before), as_rulebook(after)
    prior = tuple(v for v in old.versions if v.effective < on)
    if not prior:
        raise ValueError(f"{old.id!r} has no rules in force before {on}")
    landed = new.at(on)
    landing = replace(
        landed,
        effective=on,
        sources=sources or landed.sources,
        summary=summary or f"moves from {old.id} to {new.id}",
        published=published if published is not None else landed.published,
    )
    versions = [*prior]
    resume = on
    if first_session is None:
        versions.append(landing)
    else:
        first = first_session(landing)
        if not isinstance(first, RuleVersion) or first.effective != on:
            raise ValueError("first_session must return a RuleVersion effective on the move date")
        resume = landing.rules.calendar.next_trading_day(on)
        full = new.at(resume)
        versions += [
            first,
            replace(
                full,
                effective=resume,
                sources=landing.sources,
                summary=f"second session on {new.id}: the first-session restrictions end",
                published=landing.published,
            ),
        ]
    versions += [v for v in new.versions if v.effective > resume]
    return Rulebook(id or f"{old.id}->{new.id}", versions, strict=old.strict or new.strict)


__all__ = [
    "RuleVersion",
    "Rulebook",
    "RulebookCoverageError",
    "RulebookDateError",
    "all_rules",
    "as_rulebook",
    "halt_on",
    "halt_reason",
    "halt_status",
    "latest_rules",
    "resumes_on",
    "rule_fields",
    "rules_on",
    "venue_transfer",
]
