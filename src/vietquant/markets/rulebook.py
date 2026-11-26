"""Effective-dated venue rules: what the venue enforced on each date, not just today.

A venue's rules change: Vietnam's settlement lag shortened, HOSE's board lot went from 10 to 100,
HNX stocks move to HOSE on 2026-12-28.  A backtest of 2019 under 2026 rules is anachronistic.  A
:class:`Rulebook` is a dated sequence of :class:`RuleVersion` s; :meth:`Rulebook.at` returns the
version in force on a date and the bar engine resolves it bar by bar
(``BacktestConfig.markets`` accepts a rulebook wherever it accepts
:class:`~vietquant.markets.base.MarketRules`).

* A version is in force from its ``effective`` date (inclusive) until the next version's.
* Before the first version the rulebook raises: it never guesses rules it has no record of.
  :meth:`Rulebook.single` (``effective=date.min``) is the "one rule set for all time" case.
* All versions share one currency, one timezone and one contract multiplier, so cash and sizing
  stay consistent across a change.
* :func:`venue_transfer` joins the rulebook of the old venue and the new one at a date: the
  symbol-level book of a stock that moves exchange.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any

from vietquant.markets.base import MarketRules


class RulebookDateError(ValueError):
    """A date before a rulebook's first sourced version: no documented rules were in force."""


@dataclass(frozen=True, slots=True)
class RuleVersion:
    """``rules`` in force from ``effective`` on; ``sources`` are the URLs a change was read in."""

    effective: date
    rules: MarketRules
    sources: tuple[str, ...] = ()
    summary: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.effective, date):
            raise TypeError("effective must be a date")
        if not isinstance(self.rules, MarketRules):
            raise TypeError("rules must be MarketRules")
        if isinstance(self.sources, str) or not all(isinstance(s, str) for s in self.sources):
            raise TypeError("sources must be a tuple of strings")


class Rulebook:
    """Dated rule versions of one venue (or one symbol's venue history)."""

    __slots__ = ("_days", "id", "versions")

    def __init__(self, id: str, versions: Iterable[RuleVersion]) -> None:
        if not isinstance(id, str) or not id:
            raise ValueError("rulebook id must be a non-empty string")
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
        self._days = tuple(days)

    @classmethod
    def single(cls, rules: MarketRules) -> Rulebook:
        """One rule set for all time (``effective=date.min``)."""
        return cls(rules.id, [RuleVersion(date.min, rules, summary="single version")])

    @property
    def latest(self) -> RuleVersion:
        return self.versions[-1]

    @property
    def currency(self) -> str:
        return self.versions[0].rules.currency

    def at(self, day: date) -> RuleVersion:
        """The version in force on ``day``; ``ValueError`` before the first one."""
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
            raise RulebookDateError(
                f"rulebook {self.id!r} has no rules in force on {day}: "
                f"its first version is effective {self._days[0]}"
            )
        return self.versions[lo - 1]

    def changes_between(self, start: date, end: date) -> tuple[RuleVersion, ...]:
        """Versions that take effect after ``start`` up to and including ``end``."""
        return tuple(v for v in self.versions if start < v.effective <= end)

    def describe(self) -> list[dict[str, Any]]:
        """JSON-ready list: each version's date, summary, sources, rules and what it changed."""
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
                    "summary": version.summary,
                    "sources": list(version.sources),
                    "changed": changed,
                    "rules": rules,
                }
            )
            previous = rules
        return out

    def __repr__(self) -> str:
        return f"Rulebook({self.id!r}, {len(self.versions)} version(s) from {self._days[0]})"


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
) -> Rulebook:
    """Symbol-level book of a stock that trades under ``before`` until the day before ``on`` and
    under ``after`` from ``on``.

    The first version in force on ``on`` is ``after``'s version for that date (its own dated
    changes after ``on`` follow); ``before``'s versions from ``on`` on are dropped.  ``before``
    must have rules before ``on``."""
    if not isinstance(on, date):
        raise TypeError("on must be a date")
    old, new = as_rulebook(before), as_rulebook(after)
    prior = tuple(v for v in old.versions if v.effective < on)
    if not prior:
        raise ValueError(f"{old.id!r} has no rules in force before {on}")
    landed = new.at(on)
    versions = [
        *prior,
        RuleVersion(
            on,
            landed.rules,
            sources=sources or landed.sources,
            summary=summary or f"moves from {old.id} to {new.id}",
        ),
        *(v for v in new.versions if v.effective > on),
    ]
    return Rulebook(id or f"{old.id}->{new.id}", versions)


__all__ = [
    "RuleVersion",
    "Rulebook",
    "RulebookDateError",
    "all_rules",
    "as_rulebook",
    "latest_rules",
    "rules_on",
    "venue_transfer",
]
