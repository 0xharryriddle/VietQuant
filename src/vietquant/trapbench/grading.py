"""Trap Bench grading, version 2: a verdict, the direction of a miss, and a no-trade control.

Grading 1 had two outcomes for a measured cell, ``caught`` (within tolerance) and ``missed``
(anything else), and described ``missed`` as "reports the inflated result".  A result below the
oracle, a book that never traded and a cell only read from documentation all ended up under that
label.  Grading 2 keeps the three verdicts and adds what each one means:

* ``caught``: the graded metric is within the trap's tolerance of the oracle (categorical traps:
  every key in ``exact`` matches, which includes refusing or flagging), a task that trades did
  trade, and where a flat book would land within the tolerance too, the book shows that it ran
  the task: at least :data:`ACTIVITY_FLOOR` of the oracle's trades, and each refusal the
  oracle's book records (rejected sells, margin calls) at least once.
* ``missed``: measured, and not caught.  ``direction`` says which way: ``inflated`` (on the
  naive path's side of the oracle, or the naive categorical answer), ``conservative`` (on the
  other side), ``no_trade`` (the book did not trade, so its metric says nothing about the trap),
  ``no_evidence`` (within the tolerance, but a flat book lands there too and the book shows
  neither the task's trading nor its refusals: a book that trades once and sits in cash) or
  ``divergent`` (an answer that is neither the oracle's nor the naive one, or a world whose
  naive path equals the oracle).
* ``n/a``: the framework cannot express the task, gives no answer to the graded question (no
  significance verdict, no metric), or the cell was only read from documentation.  A documented
  cell is never a measured miss.

``signed_delta`` is ``metric - truth``.  ``inflation_share`` is ``(metric - truth) / (inflated -
truth)``: 1 is the naive path's whole inflation, 0 the oracle, a negative share a conservative
miss.  ``null_within_tolerance`` says whether a book that never trades would land within the
tolerance; there the metric alone cannot tell the realistic run from doing nothing, and the
verdict rests on the trade count and the refusals.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any, TypeGuard

GRADING_VERSION = 2

#: The ways a measured miss can point (see the module docstring).
DIRECTIONS = ("inflated", "conservative", "no_trade", "no_evidence", "divergent")

#: Where a flat book lands within the tolerance, the share of the oracle's trades a caught book
#: must make: a loose floor that counting differences between frameworks (a last bar, a lot
#: rounded away) stay above, and a book that trades once and then sits in cash falls below.
ACTIVITY_FLOOR = 0.5

#: Run profiles of VietQuant: ``guarded`` turns on the trap's opt-in settings (the published
#: column), ``default`` leaves them at their defaults (``markets={}``, ``universe=None``,
#: ``margin=None``, no ``study=``, no audit call, no ``--max-trials``).
PROFILES = ("guarded", "default")

#: What a book that never trades reports: its equity stays at the initial cash.
NO_TRADE_BOOK: dict[str, float | int] = {
    "final_multiple": 1.0,
    "annual_return": 0.0,
    "sharpe": 0.0,
    "trades": 0,
}

SCOPE = (
    "Seeded synthetic worlds, one task each. The oracle is a separate pure-Python reference "
    "written by the same author from the same task statement, so 'caught' means agreement with "
    "that reference on this task, profile and seed: not external validation, not a claim beyond "
    "these traps and not a ranking of frameworks."
)

Grade = dict[str, Any]


def _finite(value: Any) -> TypeGuard[float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _grade(
    verdict: str, direction: str | None, delta: float | None = None, share: float | None = None
) -> Grade:
    return {
        "verdict": verdict,
        "direction": direction,
        "signed_delta": delta,
        "inflation_share": share,
    }


def grade_numeric(
    value: Any,
    truth: float,
    inflated: Any,
    tolerance: float,
    *,
    traded: bool | None = None,
    task_trades: bool | None = None,
    ran_task: bool | None = None,
) -> Grade:
    """Grade a numeric metric against the oracle ``truth`` and the naive path's ``inflated``.

    ``traded`` is whether the graded book traded (``None``: not reported); ``task_trades`` whether
    the oracle's book does (``None``: not known, then every task is taken to trade); ``ran_task``
    whether the book shows that it ran the task where a flat book would also land within the
    tolerance (``None``: not needed, since the metric tells them apart; see :func:`ran_task`)."""
    if not _finite(value):
        return _grade("n/a", None)
    delta = value - truth
    span = inflated - truth if _finite(inflated) else 0.0
    share = delta / span if span else None
    if traded is False and task_trades is not False:
        return _grade("missed", "no_trade", delta, share)
    if abs(delta) <= tolerance and ran_task is False:
        return _grade("missed", "no_evidence", delta, share)
    if abs(delta) <= tolerance:
        return _grade("caught", "within", delta, share)
    if not span:
        return _grade("missed", "divergent", delta, share)
    return _grade("missed", "inflated" if delta * span > 0 else "conservative", delta, share)


def grade_exact(
    metrics: Mapping[str, Any],
    truth: Mapping[str, Any],
    inflated: Mapping[str, Any] | None,
    keys: Iterable[str],
    primary: str,
) -> Grade:
    """Grade a categorical answer: ``caught`` if every key in ``keys`` equals the truth.

    No answer to ``primary`` (``None``, for example no significance verdict) is ``n/a``."""
    answer = metrics.get(primary)
    if answer is None:
        return _grade("n/a", None)
    if all(metrics.get(k) == truth[k] for k in keys):
        return _grade("caught", "within")
    naive = None if inflated is None else inflated.get(primary)
    return _grade("missed", "inflated" if answer == naive else "divergent")


def ran_task(
    metrics: Mapping[str, Any], truth: Mapping[str, Any], refusals: Iterable[str]
) -> bool | None:
    """Whether a book shows that it ran the task: at least :data:`ACTIVITY_FLOOR` of the
    oracle's ``trades``, and every count in ``refusals`` (``rejected_sells``, ``calls``) that the
    oracle's book records at least once.  ``None`` when the oracle's book reports none of them;
    a count the book does not report is taken as none."""
    checks = []
    if _finite(truth.get("trades")) and truth["trades"] > 0:
        trades = metrics.get("trades")
        checks.append(_finite(trades) and trades >= ACTIVITY_FLOOR * truth["trades"])
    for key in refusals:
        if _finite(truth.get(key)) and truth[key] > 0:
            count = metrics.get(key)
            checks.append(_finite(count) and count > 0)
    return all(checks) if checks else None


def null_within_tolerance(primary: str | None, truth: Any, tolerance: float | None) -> bool | None:
    """Whether a book that never trades lands within ``tolerance`` of ``truth`` (numeric traps
    whose graded metric a no-trade book reports; ``None`` otherwise)."""
    if tolerance is None or primary is None or primary not in NO_TRADE_BOOK or not _finite(truth):
        return None
    return abs(NO_TRADE_BOOK[primary] - truth) <= tolerance


def regrade(record: Mapping[str, Any]) -> dict[str, Any]:
    """A stored grading-1 record (``benchmarks/trapbench/results/*.json``) under grading 2.

    The file is not changed: the copy keeps the old verdict in ``previous_verdict`` and adds
    ``direction``, ``signed_delta``, ``inflation_share``, ``null_within_tolerance`` and
    ``grading``.  Explicit ``n/a`` and ``error`` stay; a documented ``missed`` becomes ``n/a``;
    a categorical cell without an answer (``significant: None``) becomes ``n/a``; a numeric
    miss gets its direction.  A ``caught`` cell stays caught unless it reports zero trades.
    Where a flat book lands within the tolerance, the ``no_evidence`` rule needs the oracle's
    trade and refusal counts, which a stored record does not carry: such a caught cell says so
    with ``evidence: "not_recorded"`` instead of being graded on a guess."""
    old = record.get("verdict")
    metrics = record.get("metrics") or {}
    primary, tolerance = record.get("primary"), record.get("tolerance")
    metric, truth, inflated = record.get("metric"), record.get("truth"), record.get("inflated")
    trades = metrics.get("trades")
    if old in ("n/a", "error"):
        grade = _grade(old, None)
    elif record.get("mode") == "documented" and old == "missed":
        grade = _grade("n/a", None)
    elif tolerance is not None and _finite(metric) and _finite(truth):
        grade = grade_numeric(
            metric, truth, inflated, tolerance, traded=None if trades is None else trades > 0
        )
    elif tolerance is None and metric is None:
        grade = _grade("n/a", None)
    elif old == "caught":
        grade = _grade("caught", "within")
    elif tolerance is None:
        grade = _grade("missed", "inflated" if metric == inflated else "divergent")
    else:  # a numeric trap graded on a component check, without the graded metric
        grade = _grade("missed", None)
    flat_passes = null_within_tolerance(primary, truth, tolerance)
    return {
        **record,
        **grade,
        "previous_verdict": old,
        "null_within_tolerance": flat_passes,
        "evidence": "not_recorded" if flat_passes and grade["verdict"] == "caught" else None,
        "grading": GRADING_VERSION,
    }
