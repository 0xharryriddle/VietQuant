"""Structured checks of a card's claim and evidence against the card's own figures and verdict.

The claim is one sentence of prose.  Nothing here reads it as a whole or asks a language model.
:func:`check_claim` looks for three fixed phrasings that VietQuant's generators write, in English
and Vietnamese, and checks only those:

* ``<metric label> [of|was|is|…] <number>``: where a metric's label first appears and a number
  follows it directly (or after one or two linking words), the number must be that metric's value
  as displayed: the same sign, the same unit (``pct`` metrics are written with ``%``) and equal at
  the precision written;
* ``<number>, above|below|meeting the <bar> bar`` (``vượt|dưới|đạt ngưỡng <bar>``): the stated
  relation must not be broken by the two numbers as written (equal figures are not a
  contradiction, since both are rounded), and when the number is a metric whose context names a
  bar (``bar 95%``, ``ngưỡng 95%``), the bar must be that one;
* ``so the hypothesis is <verdict>`` (``nên giả thuyết <kết luận>``): the verdict named must be the
  card's.

A phrasing that is found and agrees goes to ``checked``; one that disagrees to
``contradictions``.  Everything else in the claim is not checked, so the status is never
"verified": it is ``contradicted``, ``partly_checked`` or ``unchecked``.  A free-text claim, such
as "NAV increased by 20 percent." next to a metric labelled "Net return", matches no phrasing and
stays ``unchecked``.

:func:`check_evidence` compares fields of ``evidence`` that have a fixed meaning: a whole-number
``trials.n`` above a whole-number ``trials.budget`` (more trials counted than the budget allowed),
impossible look-ahead coverage, and a ``supported`` verdict with ``blocked`` eligibility.
Without coverage fields no coverage can be inferred.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache, lru_cache
from typing import Any, TypeGuard

from vietquant.card.model import Metric, ResearchCard

__all__ = ["CLAIM_STATES", "VERDICT_PHRASES", "ClaimCheck", "check_claim", "check_evidence"]

CLAIM_STATES = ("contradicted", "partly_checked", "unchecked")

# The verdict words of ``so the hypothesis is …`` / ``nên giả thuyết …`` (vietquant.ask.run and
# vietquant.ask.auto write them; tests/test_card_claims.py keeps the two tables equal).
VERDICT_PHRASES = {
    "vi": {
        "supported": "được ủng hộ",
        "not_supported": "không được ủng hộ",
        "inconclusive": "chưa đủ bằng chứng",
    },
    "en": {
        "supported": "supported",
        "not_supported": "not supported",
        "inconclusive": "inconclusive",
    },
}

_UNITS = {  # unit word after a number, by the kind of value it marks; longest forms first
    "en": (
        ("percent", r"\s?%|\s+percent\b"),
        ("pp", r"\s?pp\b"),
        ("bps", r"\s?bps\b"),
        ("days", r"\s+days?\b"),
        ("years", r"\s+years?\b"),
        ("usd", r"\s+USD\b"),
    ),
    "vi": (
        ("pp", r"\s+điểm\s?%"),
        ("percent", r"\s?%|\s+phần trăm\b"),
        ("bps", r"\s?bps\b"),
        ("days", r"\s+ngày\b"),
        ("years", r"\s+năm\b"),
        ("usd", r"\s+USD\b"),
    ),
}
_DIGITS = {  # thousands then decimal separator, as vietquant.studio.facts.format_value writes
    "en": r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?",
    "vi": r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?",
}
_LINKS = {"en": "of|was|is|were|at", "vi": "là|đạt|bằng"}
_RELATIONS = {
    "en": (r"(?:but\s+|and\s+)?", r"(?P<rel>above|below|meeting)\s+the\s+", r"\s+bar\b"),
    "vi": (r"(?:nhưng\s+|và\s+)?", r"(?P<rel>vượt|dưới|đạt)\s+ngưỡng\s+", ""),
}
_REL = {"above": ">", "below": "<", "meeting": ">=", "vượt": ">", "dưới": "<", "đạt": ">="}
_CONTEXT_BAR = {"en": r"\bbar\s+", "vi": r"ngưỡng\s+"}
_ACCEPTS = {  # metric unit -> (scale to the written figure, unit words that may follow it)
    "pct": (100.0, ("percent",)),
    "pp": (1.0, ("pp",)),
    "bps": (1.0, (None, "bps")),
    "days": (1.0, (None, "days")),
    "years": (1.0, (None, "years")),
    "usd": (1.0, (None, "usd")),
    "number": (1.0, (None,)),
    "ratio": (1.0, (None,)),
    "int": (1.0, (None,)),
}


@dataclass(frozen=True)
class ClaimCheck:
    """What :func:`check_claim` found: the status, the phrasings that agree and those that do
    not.  ``status`` is ``contradicted``, ``partly_checked`` or ``unchecked``; the wording of the
    claim as a whole is never checked."""

    status: str
    checked: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "checked": list(self.checked),
            "contradictions": list(self.contradictions),
        }


@dataclass(frozen=True)
class _Figure:
    value: float  # as written, sign applied (magnitude only for ±)
    decimals: int
    unit: str | None
    magnitude: bool
    text: str


def _number(lang: str, prefix: str = "") -> str:
    units = "|".join(f"(?P<{prefix}u_{name}>{pattern})" for name, pattern in _UNITS[lang])
    return (
        rf"(?<![\w.,])(?P<{prefix}sign>[−\-+±])?(?P<{prefix}num>{_DIGITS[lang]})"
        rf"(?:{units})?(?=$|\s|[;:)\]]|[.,](?!\d))"
    )


@cache
def _number_re(lang: str) -> re.Pattern[str]:
    return re.compile(_number(lang), re.IGNORECASE)


@cache
def _relation_re(lang: str) -> re.Pattern[str]:
    glue, rel, tail = _RELATIONS[lang]
    return re.compile(
        _number(lang, "a_") + rf"\s*(?:,\s*{glue}|\(\s*){rel}" + _number(lang, "b_") + tail,
        re.IGNORECASE,
    )


@cache
def _verdict_re(lang: str) -> re.Pattern[str]:
    words = sorted(VERDICT_PHRASES[lang].values(), key=len, reverse=True)
    lead = r"\bso the hypothesis is " if lang == "en" else r"nên giả thuyết "
    return re.compile(lead + "(" + "|".join(map(re.escape, words)) + r")(?!\w)", re.IGNORECASE)


def _figure(match: re.Match[str], lang: str, prefix: str = "") -> _Figure:
    digits = match.group(f"{prefix}num")
    thousands, point = (",", ".") if lang == "en" else (".", ",")
    plain = digits.replace(thousands, "").replace(point, ".")
    decimals = len(plain.partition(".")[2])
    sign = match.group(f"{prefix}sign") or ""
    value = float(plain) * (-1.0 if sign in ("−", "-") else 1.0)
    unit = next(
        (name for name, _ in _UNITS[lang] if match.group(f"{prefix}u_{name}") is not None), None
    )
    start = match.start(f"{prefix}sign" if sign else f"{prefix}num")
    end = match.end(f"{prefix}u_{unit}" if unit else f"{prefix}num")
    return _Figure(value, decimals, unit, sign == "±", match.string[start:end].strip())


def _shown(metric: Metric) -> tuple[float, tuple[str | None, ...]] | None:
    """The figure a claim writes for ``metric`` and the unit words it may carry, or None when the
    metric is not a number checked here (text, VND amounts, missing or non-finite values)."""
    value = metric.value
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    accepts = _ACCEPTS.get(metric.unit)
    if accepts is None:
        return None
    scale, units = accepts
    return value * scale, units


def _agrees(figure: _Figure, target: float) -> bool:
    goal = abs(target) if figure.magnitude else target
    tolerance = 0.5 * 10.0**-figure.decimals + 1e-9 * max(1.0, abs(goal))
    return abs(figure.value - goal) <= tolerance


@lru_cache(maxsize=1024)
def _label_re(label: str, lang: str) -> re.Pattern[str]:
    links = _LINKS[lang]
    return re.compile(
        rf"(?<!\w){re.escape(label)}(?!\w)(?:\s*[:=]\s*|\s+(?:(?:{links})\s+){{0,2}})"
        + _number(lang),
        re.IGNORECASE,
    )


def _label_mentions(card: ResearchCard) -> Iterator[tuple[bool, str]]:
    claim, lang = card.claim, card.lang
    for metric in card.metrics:
        shown = _shown(metric)
        label = metric.label.strip()
        if shown is None or len(label) < 3:
            continue
        first = re.search(rf"(?<!\w){re.escape(label)}(?!\w)", claim, re.IGNORECASE)
        if first is None:
            continue
        match = _label_re(label, lang).match(claim, first.start())
        if match is None:
            continue
        figure, (target, units) = _figure(match, lang), shown
        text = match.group(0)
        if figure.unit not in units:
            written = "no unit" if figure.unit is None else figure.unit
            yield (
                False,
                f"the claim writes {text!r} with {written}, but metric {metric.key} is in "
                f"{metric.unit}",
            )
        elif not _agrees(figure, target):
            yield (
                False,
                f"the claim writes {text!r}, but metric {metric.key} is {metric.value!r} "
                f"({metric.unit})",
            )
        else:
            yield True, f"{text!r} agrees with metric {metric.key}"


def _context_bar(metric: Metric, lang: str) -> _Figure | None:
    match = re.search(_CONTEXT_BAR[lang] + _number(lang), metric.context, re.IGNORECASE)
    return None if match is None else _figure(match, lang)


def _thresholds(card: ResearchCard) -> Iterator[tuple[bool, str]]:
    lang = card.lang
    for match in _relation_re(lang).finditer(card.claim):
        subject, bar = _figure(match, lang, "a_"), _figure(match, lang, "b_")
        if subject.unit != bar.unit:
            continue
        relation = _REL[match.group("rel").lower()]
        text = match.group(0)
        # Both figures are rounded as written, so equal figures cannot contradict any relation.
        broken = subject.value > bar.value if relation == "<" else subject.value < bar.value
        if broken:
            yield False, f"the claim writes {text!r}, which does not hold"
            continue
        bars = set()
        for metric in card.metrics:
            shown, recorded = _shown(metric), _context_bar(metric, lang)
            if shown is None or recorded is None or subject.unit not in shown[1]:
                continue
            if _agrees(subject, shown[0]) and recorded.unit == bar.unit:
                bars.add((recorded.value, metric.key))
        values = {value for value, _ in bars}
        if len(values) == 1:
            recorded_value, key = next(iter(bars))
            if not _agrees(bar, recorded_value):
                yield (
                    False,
                    f"the claim writes {text!r}, but metric {key} records the bar as "
                    f"{recorded_value:g}",
                )
                continue
        yield True, f"{text!r} holds"


def _verdict(card: ResearchCard) -> Iterator[tuple[bool, str]]:
    match = _verdict_re(card.lang).search(card.claim)
    if match is None:
        return
    words = match.group(1).lower()
    named = next(v for v, w in VERDICT_PHRASES[card.lang].items() if w == words)
    if named != card.verdict:
        yield (
            False,
            f"the claim says the hypothesis is {words!r}, but the verdict is {card.verdict}",
        )
    else:
        yield True, f"the verdict phrase {words!r} agrees with the verdict"


def _whole(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def check_evidence(card: ResearchCard) -> tuple[str, ...]:
    """Contradictions between fields of ``card.evidence`` and its verdict (see the module
    docstring); empty when none is found or the fields are absent.  Pure: reads only the card."""
    found: list[str] = []
    trials = card.evidence.get("trials")
    if isinstance(trials, Mapping):
        n, budget = trials.get("n"), trials.get("budget")
        if _whole(n) and _whole(budget) and n > budget:
            found.append(
                f"evidence.trials.n is {n} but evidence.trials.budget is {budget}: more trials "
                "were counted than the budget allowed"
            )
    ev = card.evidence
    if any(k in ev for k in ("lookahead_checked", "lookahead_candidates", "lookahead_scope")):
        checked, total = ev.get("lookahead_checked"), ev.get("lookahead_candidates")
        if not (_whole(checked) and _whole(total) and 0 <= checked <= total):
            found.append("look-ahead counts must satisfy 0 <= checked <= candidates")
        else:
            scope = "none" if not checked else "exhaustive" if checked == total else "sampled"
            if ev.get("lookahead_scope", scope) != scope:
                found.append(f"look-ahead scope disagrees with {checked}/{total} checked times")
            if not checked and ev.get("lookahead_audit") == "pass":
                found.append("look-ahead audit reports a pass without checking any time")
    if card.verdict == "supported" and card.evidence.get("eligibility") == "blocked":
        found.append(
            "the verdict is supported but evidence.eligibility is blocked: the study's own record "
            "does not allow that reading"
        )
    return tuple(found)


def check_claim(card: ResearchCard) -> ClaimCheck:
    """Check the phrasings of ``card.claim`` described in the module docstring.  Pure: reads
    only the card, runs nothing."""
    checked: list[str] = []
    contradictions: list[str] = []
    for ok, text in (*_label_mentions(card), *_thresholds(card), *_verdict(card)):
        (checked if ok else contradictions).append(text)
    if contradictions:
        status = "contradicted"
    elif checked:
        status = "partly_checked"
    else:
        status = "unchecked"
    return ClaimCheck(status, tuple(checked), tuple(contradictions))
