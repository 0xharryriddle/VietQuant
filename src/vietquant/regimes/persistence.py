"""Regime persistence: transition matrix, spell durations and indicator lag.

Regimes only help if they persist longer than the lag of the indicator that detects them.
:func:`regime_persistence` measures how sticky each label is; :func:`indicator_lag` estimates
how many bars late a smoothed indicator reports a change.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from datetime import datetime

from vietquant.tables import Table

_KINDS = ("rolling_mean", "wilder", "ema")


@dataclass(frozen=True, slots=True)
class RegimePersistence:
    """``transition``: ``from, to, prob, count``; ``durations``: ``regime, spells, mean, median,
    max``; ``spells``: ``regime, start, end, length`` (``start``/``end`` are the first and last
    bar of the spell: timestamps when ``ts`` was given, else indices)."""

    transition: Table
    durations: Table
    spells: Table
    n_switches: int


def _order(labels: Sequence[Hashable]) -> list[Hashable]:
    return sorted(set(labels), key=lambda x: (str(type(x)), str(x)))


def regime_persistence(
    labels: Sequence[str | None], *, ts: Sequence[datetime] | None = None
) -> RegimePersistence:
    """Transition probabilities and spell statistics of a label sequence.

    ``None`` labels (warm-up) break spells and are not counted as transitions.  Transitions
    are counted between consecutive defined bars, self-transitions included, so each row of
    the matrix sums to 1; ``n_switches`` counts the off-diagonal ones.  Spells still open at
    the end of the data are included (right-censored).
    """
    if ts is not None and len(ts) != len(labels):
        raise ValueError("ts and labels must have equal length")
    counts: Counter[tuple[str, str]] = Counter()
    spells: list[tuple[str, int, int]] = []
    start: int | None = None
    for i, label in enumerate(labels):
        previous = labels[i - 1] if i else None
        if label is None:
            if start is not None:
                spells.append((previous, start, i - 1))  # type: ignore[arg-type]
                start = None
            continue
        if previous is not None:
            counts[(previous, label)] += 1
        if start is None:
            start = i
        elif label != previous:
            spells.append((previous, start, i - 1))  # type: ignore[arg-type]
            start = i
    if start is not None:
        spells.append((labels[-1], start, len(labels) - 1))  # type: ignore[arg-type]

    regimes = _order([x for x in labels if x is not None])
    rows = []
    for a in regimes:
        total = sum(counts[(a, b)] for b in regimes)
        for b in regimes:
            c = counts[(a, b)]
            rows.append({"from": a, "to": b, "prob": c / total if total else None, "count": c})
    transition = Table.from_rows(rows, ["from", "to", "prob", "count"], name="transition")

    def stamp(i: int) -> object:
        return i if ts is None else ts[i]

    spell_rows = [
        {"regime": r, "start": stamp(s), "end": stamp(e), "length": e - s + 1} for r, s, e in spells
    ]
    spell_table = Table.from_rows(spell_rows, ["regime", "start", "end", "length"], name="spells")
    duration_rows = []
    for r in regimes:
        lengths = [e - s + 1 for q, s, e in spells if q == r]
        duration_rows.append(
            {
                "regime": r,
                "spells": len(lengths),
                "mean": statistics.fmean(lengths),
                "median": float(statistics.median(lengths)),
                "max": max(lengths),
            }
        )
    durations = Table.from_rows(
        duration_rows, ["regime", "spells", "mean", "median", "max"], name="durations"
    )
    switches = sum(c for (a, b), c in counts.items() if a != b)
    return RegimePersistence(transition, durations, spell_table, switches)


def indicator_lag(
    window: int, *, kind: str = "rolling_mean", min_duration: int = 1, shift: int = 1
) -> float:
    """Approximate bars between a regime change and the decision that can act on it.

    The centre of mass of the indicator's weights sits ``(window - 1) / 2`` bars back for a
    simple rolling mean and for an EMA with span ``window``, and ``window - 1`` bars back for
    Wilder smoothing (``alpha = 1 / window``, as in ATR and ADX).  A ``min_duration`` filter can
    hold a switch back by up to ``min_duration - 1`` more bars, and acting on the closed bar
    costs ``shift`` more.  Compare the result with the mean spell length from
    :func:`regime_persistence`: a regime shorter than its lag is gone before it is detected.
    """
    for name, value, low in (("window", window, 1), ("min_duration", min_duration, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise ValueError(f"{name} must be an integer >= {low}")
    if isinstance(shift, bool) or not isinstance(shift, int) or shift < 0:
        raise ValueError("shift must be an integer >= 0")
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}")
    base = float(window - 1) if kind == "wilder" else (window - 1) / 2
    return base + (min_duration - 1) + shift
