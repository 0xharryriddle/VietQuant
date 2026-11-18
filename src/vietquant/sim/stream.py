"""Offline event-driven simulation with explicitly supplied hypothetical fills.

This module has no broker, network, or live-execution integration. A fill is a
scenario assumption, not a claim about executable market liquidity.
"""

from __future__ import annotations

from bisect import bisect_right as bisect_right
from collections import deque as deque
from dataclasses import dataclass as dataclass
from datetime import UTC as UTC
from datetime import datetime
from decimal import Context as Context
from decimal import Decimal as Decimal
from decimal import DecimalException as DecimalException
from decimal import Inexact as Inexact
from decimal import localcontext as localcontext
from heapq import heappop as heappop
from heapq import heappush as heappush
from typing import Any

from vietquant.core.identity import _parse_iso_instant as _parse_iso_instant
from vietquant.market.profile import FillPriceError as FillPriceError
from vietquant.market.profile import MarketProfile as MarketProfile
from vietquant.market.profile import ProfileConstraintError as ProfileConstraintError
from vietquant.market.profile import SimulationError as SimulationError
from vietquant.market.profile import _decimal as _decimal
from vietquant.market.profile import _fields as _fields
from vietquant.market.profile import _instant as _instant
from vietquant.market.profile import _text as _text
from vietquant.sim.episode import QuoteTapeEnvironment as QuoteTapeEnvironment
from vietquant.sim.episode import replay_policy_tape as replay_policy_tape
from vietquant.sim.ledger import simulate_scenario as simulate_scenario

_STREAM_CHECKPOINT_SCHEMA = "vietquant.numeric-stream-checkpoint.v1"


def _replay_numeric_events(
    source: str, events: object, checkpoint: object | None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Process one bounded chunk from structurally validated caller state."""
    if not isinstance(events, list) or not events or len(events) > 10_000:
        raise SimulationError("events must contain between 1 and 10000 entries")
    previous_sequence: int | None = None
    previous_receive: datetime | None = None
    previous_event: datetime | None = None
    synchronized = False
    if checkpoint is not None:
        saved = _fields(
            checkpoint,
            {
                "schema",
                "source",
                "last_sequence",
                "last_received_at",
                "event_high_water",
                "synchronized",
            },
        )
        if saved["schema"] != _STREAM_CHECKPOINT_SCHEMA or saved["source"] != source:
            raise SimulationError("stream checkpoint schema or source mismatch")
        previous_sequence = saved["last_sequence"]
        if type(previous_sequence) is not int or previous_sequence < 0:
            raise SimulationError("stream checkpoint sequence must be a nonnegative integer")
        if type(saved["synchronized"]) is not bool:
            raise SimulationError("stream checkpoint synchronized must be a boolean")
        previous_receive = _instant(saved["last_received_at"], "last_received_at")
        previous_event = _instant(saved["event_high_water"], "event_high_water")
        if (
            saved["last_received_at"] != previous_receive.isoformat()
            or saved["event_high_water"] != previous_event.isoformat()
            or previous_event > previous_receive
        ):
            raise SimulationError("stream checkpoint timestamps must be canonical and consistent")
        synchronized = saved["synchronized"]
    trace = []
    for event in events:
        item = _fields(event, {"type", "sequence", "event_at", "received_at", "value"})
        kind = item["type"]
        if not isinstance(kind, str) or kind not in {"snapshot", "update"}:
            raise SimulationError("stream type must be snapshot or update")
        seq = item["sequence"]
        if type(seq) is not int or seq < 0:
            raise SimulationError("stream sequence must be a nonnegative integer")
        event_at = _instant(item["event_at"], "event_at")
        received = _instant(item["received_at"], "received_at")
        value = _decimal(item["value"], "value")
        if event_at > received:
            raise SimulationError("stream event time cannot be after receive time")
        if previous_receive is not None and received < previous_receive:
            raise SimulationError("stream must be ordered by receive time")
        if previous_sequence is not None and seq <= previous_sequence:
            raise SimulationError("stream sequence must increase without duplicates")
        gap = previous_sequence is not None and seq != previous_sequence + 1
        stale = previous_event is not None and event_at < previous_event
        if stale:
            synchronized = False
            state = "stale_event"
        elif kind == "snapshot":
            synchronized = True
            state = "synchronized"
        elif gap:
            synchronized = False
            state = "sequence_gap"
        elif not synchronized:
            state = "awaiting_snapshot"
        else:
            state = "synchronized"
        trace.append(
            {
                "type": kind,
                "sequence": seq,
                "event_at": event_at.isoformat(),
                "received_at": received.isoformat(),
                "state": state,
                "value": str(value) if synchronized else None,
            }
        )
        previous_sequence = seq
        previous_receive = received
        if previous_event is None or event_at > previous_event:
            previous_event = event_at
    if previous_sequence is None or previous_receive is None or previous_event is None:
        raise SimulationError("stream chunk must contain at least one event")
    return trace, {
        "schema": _STREAM_CHECKPOINT_SCHEMA,
        "source": source,
        "last_sequence": previous_sequence,
        "last_received_at": previous_receive.isoformat(),
        "event_high_water": previous_event.isoformat(),
        "synchronized": synchronized,
    }


def replay_numeric_stream(stream: object) -> dict[str, Any]:
    """Replay a local single-source stream; sequence gaps require a new snapshot.

    Values are full replacements, not order-book deltas. Receive time determines
    processing order; source sequence must increase. This is not a live feed.
    """
    data = _fields(stream, {"source", "events"})
    source = _text(data["source"], "source")
    trace, checkpoint = _replay_numeric_events(source, data["events"], None)
    return {
        "mode": "local_stream_replay",
        "source": source,
        "events": trace,
        "synchronized": checkpoint["synchronized"],
        "warnings": [
            "sequence and time semantics are caller-declared, not verified for a real feed",
            "updates replace values and do not model an order book",
            "missing messages and stale events require a fresh snapshot",
        ],
    }


def replay_numeric_stream_chunk(request: object) -> dict[str, Any]:
    """Replay one chunk from caller-supplied state without saving or authenticating it.

    Reuse the exact prior checkpoint to retry a chunk. Passing the returned
    checkpoint twice for the same chunk is refused as duplicate sequence input.
    """
    data = _fields(request, {"source", "events"}, optional=frozenset({"checkpoint"}))
    source = _text(data["source"], "source")
    if "checkpoint" in data and data["checkpoint"] is None:
        raise SimulationError("omit checkpoint for a new stream; null is not valid")
    trace, checkpoint = _replay_numeric_events(source, data["events"], data.get("checkpoint"))
    return {
        "mode": "local_stream_chunk_replay",
        "source": source,
        "events": trace,
        "synchronized": checkpoint["synchronized"],
        "checkpoint": checkpoint,
        "warnings": [
            "checkpoint is caller-supplied and unauthenticated; "
            "rollback and tampering are not detected",
            "caller must atomically retain checkpoint and downstream results; "
            "no state is stored here",
            "sequence and time semantics are caller declarations, not a qualified feed",
            "replacement values are not an order book, paper trading or live execution",
        ],
    }


def replay_stream_episode(request: object) -> dict[str, Any]:
    """Run fixed hypothetical actions only on the first uninterrupted stream segment.

    This offline adapter assumes synchronized replacement values are quotes and
    assumes availability and ingestion at receive time. It stops before the
    first gap or stale event, even if a later snapshot could resynchronize.
    """
    data = _fields(request, {"stream", "account", "actions"})
    account = _fields(
        data["account"],
        {"initial_cash", "currency", "instrument", "quantity", "fee"},
        optional=frozenset({"profile", "slippage"}),
    )
    actions = data["actions"]
    if not isinstance(actions, list) or len(actions) > 255:
        raise SimulationError("actions must be a list of at most 255 entries")
    stream = replay_numeric_stream(data["stream"])
    accepted = []
    halt = None
    previous_sequence = None
    for event in stream["events"]:
        if event["state"] != "synchronized":
            halt = {key: event[key] for key in ("sequence", "event_at", "received_at", "state")}
            break
        if previous_sequence is not None and event["sequence"] != previous_sequence + 1:
            halt = {
                "sequence": event["sequence"],
                "event_at": event["event_at"],
                "received_at": event["received_at"],
                "state": "sequence_gap_before_snapshot",
            }
            break
        _decimal(event["value"], "assumed quote price", positive=True)
        accepted.append(event)
        if len(accepted) > 256:
            raise SimulationError("stream episode supports at most 256 consecutive quotes")
        previous_sequence = event["sequence"]
    if len(actions) != max(0, len(accepted) - 1):
        raise SimulationError("one action is required per quote before the final trusted mark")
    quotes = [
        {
            "at": event["received_at"],
            "effective_at": event["event_at"],
            "available_at": event["received_at"],
            "ingested_at": event["received_at"],
            "price": event["value"],
        }
        for event in accepted
    ]
    # Validate even when there is no executable episode, without fabricating a quote.
    if len(quotes) < 2:
        _decimal(account["initial_cash"], "initial_cash")
        _text(account["currency"], "currency")
        _text(account["instrument"], "instrument")
        _decimal(account["quantity"], "quantity", positive=True)
        _decimal(account["fee"], "fee")
        _decimal(account.get("slippage", "0"), "slippage")
        if "profile" in account:
            MarketProfile.from_dict(account["profile"])
        episode = None
    else:
        episode = replay_policy_tape({**account, "quotes": quotes, "actions": actions})
        if halt is not None:
            # The quote tape ended because the stream lost trust, not because
            # the caller's complete data stream naturally ended.
            episode["steps"][-1]["terminated"] = False
            episode["steps"][-1]["truncated"] = True
    return {
        "mode": "offline_stream_episode",
        "source": stream["source"],
        "trusted_sequences": [event["sequence"] for event in accepted],
        "trusted_events": accepted,
        "halt": halt,
        "stop_reason": "untrusted_stream" if halt is not None else "input_exhausted",
        "episode": episode,
        "warnings": [
            "caller-declared replacement values are hypothetical quotes, not verified market data",
            "receive time is assumed to be availability and ingestion, not independently observed",
            "decisions use fixed caller-supplied actions and execute at the current assumed quote",
            "first gap or stale event halts the episode even if a later snapshot resynchronizes",
            "the last trusted quote marks the position; no post-gap price or exit is assumed",
            "stream loss is reported as truncation; exhaustion of the supplied tape is termination",
            "the complete input is validated up front, including events after a halt",
            "offline simulation only: no real feed, paper trading, broker or live execution",
        ],
    }
