"""The venue rules a session started with, kept in ``state_dir/rules.json``.

A session with ``rules: provider`` reads each instrument's tick, lot and fees from the venue's
public API when it starts.  When the container restarts during a network or DNS outage that
read fails and the session would stay down; with this cache it starts on the rules read last
time, which change rarely.  Only the rules of 24/7 perpetual markets are cached (a calendar
with no sessions, no price band): the provider rules of the venues the bot supports.
"""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Iterable, Mapping
from datetime import UTC
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.markets.base import FeeSchedule, MarketRules, TickLadder
from vietquant.markets.crypto import calendar

__all__ = ["load_rules", "save_rules"]

_FEES = ("commission_bps", "sell_tax_bps", "per_contract", "min_commission", "maker_bps")
_OPTIONAL_DECIMALS = ("max_order_quantity", "margin")


def _text(value: Decimal | None) -> str | None:
    return None if value is None else str(value)


def _encode(rules: MarketRules) -> dict[str, Any] | None:
    cal = rules.calendar
    if (
        cal.regular
        or cal.tz is not UTC
        or cal.holidays
        or cal.special
        or cal.weekmask != frozenset(range(7))
        or rules.band is not None
        or rules.wide_band is not None
        or rules.wide_band_after_days is not None
    ):
        return None
    return {
        "id": rules.id,
        "name": rules.name,
        "currency": rules.currency,
        "calendar": cal.name,
        "ticks": [[str(bound), str(tick)] for bound, tick in rules.ticks.steps],
        "lot_size": str(rules.lot_size),
        "odd_lot_allowed": rules.odd_lot_allowed,
        "settlement_days": rules.settlement_days,
        "sell_unsettled": rules.sell_unsettled,
        "allow_short": rules.allow_short,
        "fees": {name: _text(getattr(rules.fees, name)) for name in _FEES},
        "order_types": list(rules.order_types),
        "multiplier": str(rules.multiplier),
        "notes": list(rules.notes),
        **{name: _text(getattr(rules, name)) for name in _OPTIONAL_DECIMALS},
    }


def _decode(data: Mapping[str, Any]) -> MarketRules:
    def dec(value: Any) -> Decimal | None:
        return None if value is None else Decimal(value)

    fees = {name: dec(data["fees"][name]) for name in _FEES}
    return MarketRules(
        id=data["id"],
        name=data["name"],
        currency=data["currency"],
        calendar=calendar(data["calendar"]),
        ticks=TickLadder(tuple((Decimal(b), Decimal(t)) for b, t in data["ticks"])),
        lot_size=Decimal(data["lot_size"]),
        odd_lot_allowed=bool(data["odd_lot_allowed"]),
        settlement_days=int(data["settlement_days"]),
        sell_unsettled=bool(data["sell_unsettled"]),
        allow_short=bool(data["allow_short"]),
        fees=FeeSchedule(
            commission_bps=fees["commission_bps"] or Decimal(0),
            sell_tax_bps=fees["sell_tax_bps"] or Decimal(0),
            per_contract=fees["per_contract"] or Decimal(0),
            min_commission=fees["min_commission"] or Decimal(0),
            maker_bps=fees["maker_bps"],
        ),
        order_types=tuple(data["order_types"]),
        multiplier=Decimal(data["multiplier"]),
        notes=tuple(data["notes"]),
        max_order_quantity=dec(data.get("max_order_quantity")),
        margin=dec(data.get("margin")),
    )


def _read(path: Path) -> dict[str, Any]:
    with contextlib.suppress(OSError, ValueError):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("rules"), dict):
            return data["rules"]
    return {}


def save_rules(path: Path, rules: Mapping[str, MarketRules]) -> None:
    """Merge ``rules`` (instrument -> rules) into the cache file; rules that cannot be cached
    are skipped.  A write failure is the caller's to ignore: it only costs the fallback."""
    stored = _read(path)
    for instrument, entry in rules.items():
        encoded = _encode(entry)
        if encoded is not None:
            stored[instrument] = {"saved": time.time(), "rules": encoded}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"rules": stored}, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def load_rules(path: Path, instruments: Iterable[str]) -> dict[str, MarketRules] | None:
    """Cached rules for every instrument in ``instruments``, or ``None`` when any is missing
    or unreadable (a partial answer would start a session with the wrong rules)."""
    stored = _read(path)
    out: dict[str, MarketRules] = {}
    try:
        for instrument in dict.fromkeys(instruments):
            out[instrument] = _decode(stored[instrument]["rules"])
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return None
    return out
