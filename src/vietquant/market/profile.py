"""Caller-declared market profile and shared simulation input contracts.

These bounded rules are hypothetical and do not establish venue semantics.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Context, Decimal, DecimalException, Inexact, localcontext
from typing import Any

from vietquant.core.identity import _parse_iso_instant


class SimulationError(ValueError):
    """A scenario cannot be safely interpreted under this simulation model."""


class FillPriceError(SimulationError):
    """The assumed execution price cannot be represented as a positive price."""


class ProfileConstraintError(SimulationError):
    """An assumed fill violates the caller's declared market profile."""


def _text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value or len(value) > 128:
        raise SimulationError(f"{field} must be a nonempty bounded exact string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise SimulationError(f"{field} must contain valid Unicode scalar values") from None
    return value


def _decimal(value: object, field: str, *, positive: bool = False) -> Decimal:
    if not isinstance(value, str) or not value or value.strip() != value or len(value) > 64:
        raise SimulationError(f"{field} must be a bounded decimal string")
    try:
        number = Decimal(value)
    except DecimalException:
        raise SimulationError(f"{field} must be a finite decimal string") from None
    _, digits, exponent = number.as_tuple()
    if (
        not isinstance(exponent, int)  # a NaN or an infinity
        or number < 0
        or (positive and number == 0)
        or len(digits) > 18
        or not -12 <= exponent <= 12
    ):
        raise SimulationError(f"{field} is outside the supported nonnegative decimal range")
    return number


def _instant(value: object, field: str) -> datetime:
    text = _text(value, field)
    try:
        return _parse_iso_instant(text)
    except (ValueError, OverflowError):
        raise SimulationError(
            f"{field} must be an ISO datetime with offset and at most six fractional digits"
        ) from None


def _fields(
    value: object, required: set[str], *, optional: frozenset[str] = frozenset()
) -> dict[str, Any]:
    if (
        not isinstance(value, dict)
        or not required <= set(value)
        or set(value) - required - optional
    ):
        raise SimulationError("invalid scenario or event fields")
    return value


@dataclass(frozen=True, slots=True)
class MarketProfile:
    """Caller-declared coverage, sessions and optional positive price/size increments."""

    name: str
    version: str
    coverage_start: datetime
    coverage_end: datetime
    sessions: tuple[tuple[datetime, datetime], ...] | None
    tick_size: str | None = None
    lot_size: str | None = None

    def __post_init__(self) -> None:
        _text(self.name, "profile name")
        _text(self.version, "profile version")
        for value, field in ((self.tick_size, "tick_size"), (self.lot_size, "lot_size")):
            if value is not None:
                _decimal(value, field, positive=True)
        for value in (self.coverage_start, self.coverage_end):
            if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
                raise SimulationError("coverage must use timezone-aware datetimes")
        object.__setattr__(self, "coverage_start", self.coverage_start.astimezone(UTC))
        object.__setattr__(self, "coverage_end", self.coverage_end.astimezone(UTC))
        if self.coverage_start >= self.coverage_end:
            raise SimulationError("profile coverage must be a nonempty interval")
        if self.sessions is not None:
            if not isinstance(self.sessions, tuple) or len(self.sessions) > 10_000:
                raise SimulationError("sessions must be an immutable bounded tuple")
            last_close = self.coverage_start
            normalized = []
            for interval in self.sessions:
                if not isinstance(interval, tuple) or len(interval) != 2:
                    raise SimulationError("session must be a timestamp pair")
                opening, closing = interval
                for value in interval:
                    if (
                        not isinstance(value, datetime)
                        or value.tzinfo is None
                        or value.utcoffset() is None
                    ):
                        raise SimulationError("session timestamps must be timezone-aware")
                opening, closing = opening.astimezone(UTC), closing.astimezone(UTC)
                if not (last_close <= opening < closing <= self.coverage_end):
                    raise SimulationError(
                        "sessions must be ordered, nonoverlapping and in coverage"
                    )
                last_close = closing
                normalized.append((opening, closing))
            object.__setattr__(self, "sessions", tuple(normalized))

    @classmethod
    def from_dict(cls, value: object) -> MarketProfile:
        data = _fields(
            value,
            {"name", "version", "coverage_start", "coverage_end", "sessions"},
            optional=frozenset({"tick_size", "lot_size"}),
        )
        name = _text(data["name"], "profile name")
        version = _text(data["version"], "profile version")
        start = _instant(data["coverage_start"], "coverage_start")
        end = _instant(data["coverage_end"], "coverage_end")
        if start >= end:
            raise SimulationError("profile coverage must be a nonempty interval")
        raw = data["sessions"]
        if raw is None:
            return cls(name, version, start, end, None, data.get("tick_size"), data.get("lot_size"))
        if not isinstance(raw, list) or len(raw) > 10_000:
            raise SimulationError("sessions must be null or a list of at most 10000 intervals")
        sessions = []
        for item in raw:
            if not isinstance(item, list) or len(item) != 2:
                raise SimulationError("session must be a pair of timestamps")
            opening = _instant(item[0], "session start")
            closing = _instant(item[1], "session end")
            if not (start <= opening < closing <= end):
                raise SimulationError("session must be nonempty and within profile coverage")
            if sessions and opening < sessions[-1][1]:
                raise SimulationError("sessions must be ordered and nonoverlapping")
            sessions.append((opening, closing))
        return cls(
            name, version, start, end, tuple(sessions), data.get("tick_size"), data.get("lot_size")
        )

    def require_quantity(self, quantity: Decimal) -> None:
        """Refuse a hypothetical order or fill that violates the declared lot increment."""
        self._require_increment(quantity, self.lot_size, "quantity", "lot_size")

    def require_price(self, price: Decimal) -> None:
        """Refuse a hypothetical fill that violates the declared tick increment."""
        self._require_increment(price, self.tick_size, "fill price", "tick_size")

    @staticmethod
    def _require_increment(value: Decimal, increment: str | None, field: str, name: str) -> None:
        if not isinstance(value, Decimal) or not value.is_finite() or value <= 0:
            raise SimulationError(f"{field} must be a positive finite Decimal")
        if increment is not None:
            try:
                with localcontext(Context(prec=64, traps=[Inexact])):
                    if value % Decimal(increment) != 0:
                        raise SimulationError(f"{field} is not aligned with declared {name}")
            except DecimalException:
                raise SimulationError(f"{field} exceeds supported increment precision") from None

    def is_open(self, instant: datetime) -> bool | None:
        """Return None outside declared coverage, never extrapolate a calendar."""
        if (
            not isinstance(instant, datetime)
            or instant.tzinfo is None
            or instant.utcoffset() is None
        ):
            raise SimulationError("instant must be a datetime with offset")
        at = instant.astimezone(UTC)
        if at < self.coverage_start or at >= self.coverage_end:
            return None
        if self.sessions is None:
            return True
        index = bisect_right(self.sessions, at, key=lambda interval: interval[0])
        return index > 0 and at < self.sessions[index - 1][1]

    def to_dict(self) -> dict[str, Any]:
        """Return the caller-declared profile with timestamps normalized to UTC."""
        result: dict[str, Any] = {
            "name": self.name,
            "version": self.version,
            "coverage_start": self.coverage_start.isoformat(),
            "coverage_end": self.coverage_end.isoformat(),
            "sessions": (
                [[opening.isoformat(), closing.isoformat()] for opening, closing in self.sessions]
                if self.sessions is not None
                else None
            ),
        }
        if self.tick_size is not None:
            result["tick_size"] = self.tick_size
        if self.lot_size is not None:
            result["lot_size"] = self.lot_size
        return result

    def require_fill(self, at: datetime, quantity: Decimal, price: Decimal) -> None:
        """Validate an assumed fill against declared coverage, session and increments."""
        status = self.is_open(at)
        if status is None:
            raise SimulationError("event is outside profile coverage")
        if not status:
            raise SimulationError("event is outside declared session")
        self.require_quantity(quantity)
        self.require_price(price)
