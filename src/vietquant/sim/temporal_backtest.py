"""Connect point-in-time temporal observations to hypothetical backtests.

The tape consists only of caller-selected decision instants; an observation is
not evidence of executable liquidity, source rights or real-market performance.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from itertools import islice
from typing import Any

from vietquant.core.identity import ResourceRef, TemporalObservation, _require_aware_datetime
from vietquant.research.decision import _visible_temporal
from vietquant.sim.quote_backtest import (
    moving_average_backtest,
    select_backtest,
    walk_forward_backtest,
)


def _temporal_quote_tape(
    records: Iterable[TemporalObservation],
    series: ResourceRef,
    decisions: Iterable[datetime],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Resolve exact-time prices and revision provenance on selected instants."""
    if not isinstance(series, ResourceRef):
        raise TypeError("series must be a ResourceRef")
    rows = tuple(islice(records, 100_001))
    if len(rows) > 100_000 or any(not isinstance(row, TemporalObservation) for row in rows):
        raise ValueError("records must contain at most 100000 TemporalObservation instances")
    instants = []
    for item in decisions:
        if len(instants) >= 100:
            raise ValueError("at most 100 decision times are supported")
        instant = _require_aware_datetime(item, "decision")
        if instants and instant <= instants[-1]:
            raise ValueError("decision times must be strictly increasing")
        instants.append(instant)
    if not instants:
        raise ValueError("at least one decision time is required")

    quotes = []
    selected_rows = []
    for instant in instants:
        # A historical observation is not an executable quote. Require an exact,
        # newly effective caller-asserted observation at every decision instant.
        candidates = tuple(
            item
            for item in _visible_temporal(rows, series, instant)
            if _require_aware_datetime(item.effective_at, "effective_at") == instant
        )
        if len(candidates) != 1:
            raise ValueError("each decision requires one unique price effective at that instant")
        row = candidates[0]
        effective = instant
        observation = row.observation
        quotes.append(
            {
                "at": instant.isoformat(),
                "effective_at": effective.isoformat(),
                "available_at": _require_aware_datetime(
                    observation.available_at, "available_at"
                ).isoformat(),
                "ingested_at": _require_aware_datetime(row.ingested_at, "ingested_at").isoformat(),
                "price": str(observation.value),
            }
        )
        selected_rows.append(
            {
                "decision_at": instant.isoformat(),
                "period": observation.period,
                "revision": observation.revision,
                "effective_at": effective.isoformat(),
                "available_at": quotes[-1]["available_at"],
                "ingested_at": quotes[-1]["ingested_at"],
            }
        )
    return quotes, selected_rows


def _attach_temporal_tape_info(
    report: dict[str, Any], series: ResourceRef, selected_rows: list[dict[str, str]]
) -> None:
    report["input"] = {
        "series": series.to_dict(),
        "selected_revisions": selected_rows,
        "tape_selection": "caller_supplied_decision_times_only",
    }
    report["warnings"].extend(
        [
            "decision-time observation timestamps are caller assertions, not proof of liquidity",
            "historical strategy inputs retain their originally selected revisions",
            "the next tape quote is the next supplied decision time; intermediate rows are ignored",
            "visible duplicates are rejected at each decision; snapshots reject all duplicates",
        ]
    )


def backtest_temporal_observations(
    records: Iterable[TemporalObservation],
    series: ResourceRef,
    decisions: Iterable[datetime],
    *,
    initial_cash: str,
    currency: str,
    instrument: str,
    quantity: str,
    fee: str,
    fast_window: int,
    slow_window: int,
    profile: dict[str, Any] | None = None,
    slippage: str = "0",
) -> dict[str, Any]:
    """Evaluate exact-time prices sampled at caller-supplied decision instants.

    No prior price is carried forward and intermediate quotes are omitted.
    Timestamps, price semantics, rights and fillability are caller assertions.
    """
    quotes, selected_rows = _temporal_quote_tape(records, series, decisions)
    report = moving_average_backtest(
        {
            "initial_cash": initial_cash,
            "currency": currency,
            "instrument": instrument,
            "quantity": quantity,
            "fee": fee,
            "fast_window": fast_window,
            "slow_window": slow_window,
            "quotes": quotes,
            "slippage": slippage,
            **({"profile": profile} if profile is not None else {}),
        }
    )
    _attach_temporal_tape_info(report, series, selected_rows)
    return report


def select_temporal_backtest(
    records: Iterable[TemporalObservation],
    series: ResourceRef,
    decisions: Iterable[datetime],
    *,
    candidates: list[dict[str, int]],
    test_size: int,
    gap: int = 0,
    initial_cash: str,
    currency: str,
    instrument: str,
    quantity: str,
    fee: str,
    profile: dict[str, Any] | None = None,
    slippage: str = "0",
) -> dict[str, Any]:
    """Select windows on sampled temporal prices and evaluate a later holdout."""
    quotes, selected_rows = _temporal_quote_tape(records, series, decisions)
    report = select_backtest(
        {
            "scenario": {
                "initial_cash": initial_cash,
                "currency": currency,
                "instrument": instrument,
                "quantity": quantity,
                "fee": fee,
                "quotes": quotes,
                "slippage": slippage,
                **({"profile": profile} if profile is not None else {}),
            },
            "candidates": candidates,
            "test_size": test_size,
            "gap": gap,
        }
    )
    _attach_temporal_tape_info(report, series, selected_rows)
    return report


def walk_forward_temporal_backtest(
    records: Iterable[TemporalObservation],
    series: ResourceRef,
    decisions: Iterable[datetime],
    *,
    candidates: list[dict[str, int]],
    train_size: int,
    test_size: int,
    holdout_size: int,
    gap: int = 0,
    step_size: int | None = None,
    initial_cash: str,
    currency: str,
    instrument: str,
    quantity: str,
    fee: str,
    profile: dict[str, Any] | None = None,
    slippage: str = "0",
) -> dict[str, Any]:
    """Run rolling selection and a trailing holdout on exact-time sampled prices."""
    quotes, selected_rows = _temporal_quote_tape(records, series, decisions)
    report = walk_forward_backtest(
        {
            "scenario": {
                "initial_cash": initial_cash,
                "currency": currency,
                "instrument": instrument,
                "quantity": quantity,
                "fee": fee,
                "quotes": quotes,
                "slippage": slippage,
                **({"profile": profile} if profile is not None else {}),
            },
            "candidates": candidates,
            "train_size": train_size,
            "test_size": test_size,
            "holdout_size": holdout_size,
            "gap": gap,
            **({"step_size": step_size} if step_size is not None else {}),
        }
    )
    _attach_temporal_tape_info(report, series, selected_rows)
    return report
