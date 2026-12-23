"""Protections: trading locks that stop new entries after a bad run (freqtrade semantics).

Modelled on freqtrade's ``plugins/protections`` (``CooldownPeriod``, ``StoplossGuard``,
``MaxDrawdown``, ``LowProfitPairs``; https://www.freqtrade.io/en/stable/includes/protections/)
plus one Vietnam-specific guard, :class:`ConsecutiveLimitDownGuard`.

The pieces:

* :class:`ClosedTrade` -- one round trip (flat to flat) with its profit ratio and exit reason.
* :class:`TradeTracker` -- turns signed fills into closed trades (average-cost accounting).
* :class:`Lock` -- a lock record: scope (``symbol`` or global, optionally one ``side``), the
  half-open window ``[start_ns, until_ns)`` and the reason.
* :class:`Protection` subclasses -- pure rules over closed trades.
* :class:`ProtectionManager` -- holds trades and locks; :meth:`ProtectionManager.allows` answers
  ``(bool, reason)`` for a would-be entry.  It is deterministic: the answer at ``ts`` depends only
  on trades closed at or before ``ts`` and on bars observed so far.
* :class:`ProtectionHook` -- manager plus tracker behind one object a live node or the bar-engine
  wrapper (:mod:`vietquant.backtest.protect`) calls: ``on_fill``, ``observe_bar``,
  ``check_order``.

Locks reject *entries* only (orders that open or add to a position); orders that reduce a
position always pass, as in freqtrade.  Durations are strings with a unit: ``"30m"``, ``"4h"``,
``"2d"``, ``"1w"``, ``"3 bars"`` (needs ``bar_ns``) or ``"2 sessions"`` (needs a
:class:`~vietquant.markets.base.TradingCalendar`; the session of the base timestamp counts as the
first one, so ``"1 session"`` after a stop-out on Monday blocks the rest of Monday).  A lock ends
at ``base + duration`` where ``base`` is the latest closing time of the trades that triggered it;
on bar data the lock therefore lifts at the first bar at or after that time, which is freqtrade's
"round up to the next candle" rule.

Method names are resolved by :data:`protections` (slot ``protections`` of
:mod:`vietquant.layers`): a :class:`Protection` subclass registered there, or installed under the
entry-point group ``vietquant.protections``, is accepted by :func:`build_protection` like a
built-in.

Stdlib only; money is ``Decimal`` in the tracker and plain ``float`` ratios in the rules.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta, tzinfo
from decimal import Decimal
from typing import TYPE_CHECKING, Any, ClassVar

from vietquant.core.domain import NS_PER_SECOND, Bar, from_ns, to_ns
from vietquant.plugins import Registry

if TYPE_CHECKING:
    from vietquant.markets.base import TradingCalendar

_ZERO = Decimal(0)
LONG, SHORT = "long", "short"
_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86_400, "w": 604_800}
_DURATION = re.compile(r"^\s*(\d+)\s*(s|m|h|d|w|bars?|sessions?)\s*$", re.IGNORECASE)
#: Exit reasons that freqtrade's StoplossGuard counts (plus the tags strategies commonly use).
DEFAULT_STOP_REASONS = (
    "stop_loss",
    "stoploss",
    "stoploss_on_exchange",
    "trailing_stop_loss",
    "liquidation",
)


# ---------------------------------------------------------------------------- durations


@dataclass(frozen=True, slots=True)
class Duration:
    """A span: ``amount`` of ``unit`` (``s m h d w`` calendar time, ``bars``, ``sessions``)."""

    amount: int
    unit: str

    @classmethod
    def parse(cls, value: object) -> Duration:
        if isinstance(value, Duration):
            return value
        if isinstance(value, timedelta):
            seconds = value.total_seconds()
            if seconds < 0 or seconds != int(seconds):
                raise ValueError("duration must be a whole nonnegative number of seconds")
            return cls(int(seconds), "s")
        match = _DURATION.match(value) if isinstance(value, str) else None
        if match is None:
            raise ValueError(
                f"invalid duration {value!r}; use e.g. '30m', '4h', '2d', '1w', '3 bars', "
                "'2 sessions'"
            )
        unit = match.group(2).lower()
        unit = (
            "bars" if unit.startswith("bar") else "sessions" if unit.startswith("session") else unit
        )
        return cls(int(match.group(1)), unit)

    def __str__(self) -> str:
        return (
            f"{self.amount}{self.unit}" if self.unit in _SECONDS else f"{self.amount} {self.unit}"
        )

    def after(self, ts_ns: int, env: Environment) -> int:
        """``ts_ns`` plus this span."""
        if self.unit in _SECONDS:
            return ts_ns + self.amount * _SECONDS[self.unit] * NS_PER_SECOND
        if self.unit == "bars":
            return ts_ns + self.amount * env.need_bar_ns()
        calendar = env.need_calendar()
        day = from_ns(ts_ns).astimezone(env.tz).date()
        return _local_midnight(calendar.add_trading_days(day, self.amount), env.tz)

    def before(self, ts_ns: int, env: Environment) -> int:
        """The start of the look-back window of this span that ends at ``ts_ns``."""
        if self.unit in _SECONDS:
            return ts_ns - self.amount * _SECONDS[self.unit] * NS_PER_SECOND
        if self.unit == "bars":
            return ts_ns - self.amount * env.need_bar_ns()
        calendar = env.need_calendar()
        day = from_ns(ts_ns).astimezone(env.tz).date()
        counted = 0
        while counted < self.amount - 1:
            day -= timedelta(days=1)
            if calendar.is_trading_day(day):
                counted += 1
        return _local_midnight(day, env.tz)


def _local_midnight(day: Any, tz: tzinfo) -> int:
    return to_ns(datetime.combine(day, time(0), tzinfo=tz))


@dataclass(frozen=True, slots=True)
class Environment:
    """What durations need to be resolved: the bar length and/or a trading calendar."""

    bar_ns: int | None = None
    calendar: TradingCalendar | None = None
    tz: tzinfo = UTC
    rules: Mapping[str, Any] | None = None  # symbol -> MarketRules | Rulebook

    def need_bar_ns(self) -> int:
        if self.bar_ns is None:
            raise ValueError("a 'bars' duration needs bar_ns")
        return self.bar_ns

    def need_calendar(self) -> TradingCalendar:
        if self.calendar is None:
            raise ValueError("a 'sessions' duration needs a trading calendar")
        return self.calendar


# ---------------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class ClosedTrade:
    """A round trip.  ``profit_ratio`` is net profit over entry notional; ``side`` is the
    direction of the position that was closed."""

    symbol: str
    side: str
    open_ns: int
    close_ns: int
    profit_ratio: float
    profit_abs: float
    exit_reason: str = ""


@dataclass(frozen=True, slots=True)
class Lock:
    """No new entries for ``symbol`` (``None`` = every symbol) while ``start_ns <= t < until_ns``.

    ``side`` limits the lock to ``"long"`` or ``"short"`` entries (``None`` = both)."""

    protection: str
    symbol: str | None
    side: str | None
    start_ns: int
    until_ns: int
    reason: str

    def covers(self, symbol: str, side: str | None, ts_ns: int) -> bool:
        return (
            self.start_ns <= ts_ns < self.until_ns
            and self.symbol in (None, symbol)
            and (self.side is None or side is None or self.side == side)
        )


# ---------------------------------------------------------------------------- trade tracking


class _Open:
    __slots__ = ("avg", "entry_notional", "fees", "open_ns", "pnl", "qty")

    def __init__(self, ts_ns: int) -> None:
        self.qty = _ZERO
        self.avg = _ZERO
        self.entry_notional = _ZERO
        self.fees = _ZERO
        self.pnl = _ZERO
        self.open_ns = ts_ns


class TradeTracker:
    """Average-cost round-trip accounting from signed fills.

    A trade opens on the first fill from flat and closes when the position returns to zero; a
    fill that flips through zero closes the old trade (with the closing share of its fee) and
    opens the new one.  ``exit_reason`` is the tag of the closing order."""

    def __init__(self) -> None:
        self._open: dict[str, _Open] = {}

    def reset(self) -> None:
        self._open.clear()

    def update(
        self,
        symbol: str,
        signed_qty: Decimal,
        price: Decimal,
        ts_ns: int,
        *,
        fee: Decimal = _ZERO,
        tag: str = "",
        multiplier: Decimal = Decimal(1),
    ) -> list[ClosedTrade]:
        if signed_qty == 0:
            return []
        out: list[ClosedTrade] = []
        trade = self._open.get(symbol)
        if trade is None or trade.qty == 0:
            trade = self._open[symbol] = _Open(ts_ns)
        remaining = signed_qty
        total = abs(signed_qty)
        while remaining != 0:
            share = abs(remaining) / total
            if trade.qty == 0 or (trade.qty > 0) == (remaining > 0):
                # opening or adding
                add = abs(remaining)
                if trade.qty == 0:
                    trade.open_ns = ts_ns
                new_qty = abs(trade.qty) + add
                trade.avg = (trade.avg * abs(trade.qty) + price * add) / new_qty
                trade.qty += remaining
                trade.entry_notional += price * add * multiplier
                trade.fees += fee * share
                remaining = _ZERO
            else:
                closing = min(abs(remaining), abs(trade.qty))
                direction = 1 if trade.qty > 0 else -1
                trade.pnl += (price - trade.avg) * closing * direction * multiplier
                trade.fees += fee * closing / total
                trade.qty -= closing * direction
                remaining += closing * direction
                if trade.qty == 0:
                    profit = trade.pnl - trade.fees
                    ratio = profit / trade.entry_notional if trade.entry_notional else _ZERO
                    out.append(
                        ClosedTrade(
                            symbol,
                            LONG if direction > 0 else SHORT,
                            trade.open_ns,
                            ts_ns,
                            float(ratio),
                            float(profit),
                            tag,
                        )
                    )
                    trade = self._open[symbol] = _Open(ts_ns)
        return out

    def open_symbols(self) -> tuple[str, ...]:
        return tuple(s for s, t in sorted(self._open.items()) if t.qty != 0)


# ---------------------------------------------------------------------------- protections


def _number(value: object, name: str, *, low: float, high: float = math.inf, strict: bool = False):
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < low or (strict and value == low) or value > high:
        raise ValueError(f"{name} out of range")
    return float(value)


def _count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class Protection:
    """One rule.  Subclasses implement ``check_global`` and/or ``check_symbol`` (pure functions of
    the trades passed in) and, for bar-driven rules, ``observe``."""

    kind: ClassVar[str] = "protection"
    per_side: bool = False  # evaluate separately for long and short entries

    def __init__(self, config: Mapping[str, Any]) -> None:
        self._config = dict(config)

    def config(self) -> dict[str, Any]:
        """The constructor arguments (JSON-safe) including ``method``."""
        return {"method": self.kind, **self._config}

    def check_global(
        self, trades: Sequence[ClosedTrade], now_ns: int, side: str | None, env: Environment
    ) -> Lock | None:
        return None

    def check_symbol(
        self,
        symbol: str,
        trades: Sequence[ClosedTrade],
        now_ns: int,
        side: str | None,
        env: Environment,
    ) -> Lock | None:
        return None

    def lookback_ns(self, now_ns: int, env: Environment) -> int | None:
        """Start of the trade window this rule reads, or ``None`` if it reads no trades."""
        return None

    def observe(self, symbol: str, ts_ns: int, limit_down: bool, env: Environment) -> Lock | None:
        return None

    @staticmethod
    def _filter_side(trades: Sequence[ClosedTrade], side: str | None) -> list[ClosedTrade]:
        return [t for t in trades if side is None or t.side == side]


class _Windowed(Protection):
    def __init__(self, config: Mapping[str, Any], lookback: object, stop_duration: object) -> None:
        super().__init__(config)
        self.lookback = Duration.parse(lookback)
        self.stop_duration = Duration.parse(stop_duration)

    def lookback_ns(self, now_ns: int, env: Environment) -> int | None:
        return self.lookback.before(now_ns, env)

    def _lock(
        self,
        symbol: str | None,
        side: str | None,
        trades: Sequence[ClosedTrade],
        env: Environment,
        reason: str,
    ) -> Lock:
        base = max(t.close_ns for t in trades)
        return Lock(self.kind, symbol, side, base, self.stop_duration.after(base, env), reason)


class CooldownPeriod(Protection):
    """No re-entry in a symbol for ``stop_duration`` after its last trade closed
    (freqtrade ``CooldownPeriod``)."""

    kind = "CooldownPeriod"

    def __init__(self, stop_duration: object) -> None:
        self.stop_duration = Duration.parse(stop_duration)
        super().__init__({"stop_duration": str(self.stop_duration)})

    def lookback_ns(self, now_ns: int, env: Environment) -> int | None:
        return self.stop_duration.before(now_ns, env)

    def check_symbol(self, symbol, trades, now_ns, side, env):  # type: ignore[no-untyped-def]
        mine = [t for t in trades if t.symbol == symbol]
        if not mine:
            return None
        last = max(mine, key=lambda t: t.close_ns)
        until = self.stop_duration.after(last.close_ns, env)
        return Lock(
            self.kind,
            symbol,
            None,
            last.close_ns,
            until,
            f"cooldown after {symbol} trade closed (until {from_ns(until).isoformat()})",
        )


class StoplossGuard(_Windowed):
    """Lock after ``trade_limit`` stop-outs inside ``lookback`` (freqtrade ``StoplossGuard``).

    A trade counts when its exit reason is in ``reasons`` (default
    :data:`DEFAULT_STOP_REASONS`; an empty list counts every trade) and
    ``profit_ratio < required_profit``.  Global lock unless ``only_per_symbol``; with
    ``only_per_side`` only trades of the entry's direction count and only that side is locked."""

    kind = "StoplossGuard"

    def __init__(
        self,
        lookback: object,
        trade_limit: int,
        stop_duration: object,
        *,
        only_per_symbol: bool = False,
        only_per_side: bool = False,
        required_profit: float = 0.0,
        reasons: Sequence[str] = DEFAULT_STOP_REASONS,
    ) -> None:
        super().__init__(
            {
                "lookback": str(Duration.parse(lookback)),
                "trade_limit": _count(trade_limit, "trade_limit"),
                "stop_duration": str(Duration.parse(stop_duration)),
                "only_per_symbol": bool(only_per_symbol),
                "only_per_side": bool(only_per_side),
                "required_profit": _number(required_profit, "required_profit", low=-math.inf),
                "reasons": list(reasons),
            },
            lookback,
            stop_duration,
        )
        self.trade_limit = trade_limit
        self.only_per_symbol = bool(only_per_symbol)
        self.per_side = self.only_per_side = bool(only_per_side)
        self.required_profit = float(required_profit)
        self.reasons = frozenset(r.lower() for r in reasons)

    def _hits(self, trades: Sequence[ClosedTrade], side: str | None) -> list[ClosedTrade]:
        hits = [
            t
            for t in self._filter_side(trades, side if self.only_per_side else None)
            if (not self.reasons or t.exit_reason.lower() in self.reasons)
            and t.profit_ratio < self.required_profit
        ]
        return hits

    def check_global(self, trades, now_ns, side, env):  # type: ignore[no-untyped-def]
        if self.only_per_symbol:
            return None
        hits = self._hits(trades, side)
        if len(hits) < self.trade_limit:
            return None
        return self._lock(
            None,
            side if self.only_per_side else None,
            hits,
            env,
            f"{len(hits)} stop-outs within {self.lookback} (limit {self.trade_limit})",
        )

    def check_symbol(self, symbol, trades, now_ns, side, env):  # type: ignore[no-untyped-def]
        if not self.only_per_symbol:
            return None
        hits = self._hits([t for t in trades if t.symbol == symbol], side)
        if len(hits) < self.trade_limit:
            return None
        return self._lock(
            symbol,
            side if self.only_per_side else None,
            hits,
            env,
            f"{len(hits)} stop-outs of {symbol} within {self.lookback} (limit {self.trade_limit})",
        )


class MaxDrawdown(_Windowed):
    """Global lock when the closed-trade drawdown inside ``lookback`` exceeds
    ``max_allowed_drawdown`` (freqtrade ``MaxDrawdown``; needs at least ``trade_limit`` trades).

    ``mode="ratios"`` accumulates ``profit_ratio`` from 0 and measures the largest peak-to-trough
    fall of the running sum (the peak starts at 0).  ``mode="equity"`` accumulates ``profit_abs``
    on ``starting_equity`` and measures the relative fall ``(peak - value) / peak``.  Freqtrade
    measures the drawdown of the cumulative ``close_profit``; the exact normalisation there
    differs by version [unverified], so the formulation here is VietQuant's own, stated above."""

    kind = "MaxDrawdown"

    def __init__(
        self,
        lookback: object,
        trade_limit: int,
        stop_duration: object,
        max_allowed_drawdown: float,
        *,
        mode: str = "ratios",
        starting_equity: float = 1.0,
    ) -> None:
        if mode not in ("ratios", "equity"):
            raise ValueError("mode must be 'ratios' or 'equity'")
        super().__init__(
            {
                "lookback": str(Duration.parse(lookback)),
                "trade_limit": _count(trade_limit, "trade_limit"),
                "stop_duration": str(Duration.parse(stop_duration)),
                "max_allowed_drawdown": _number(
                    max_allowed_drawdown, "max_allowed_drawdown", low=0.0, strict=True
                ),
                "mode": mode,
                "starting_equity": _number(
                    starting_equity, "starting_equity", low=0.0, strict=True
                ),
            },
            lookback,
            stop_duration,
        )
        self.trade_limit = trade_limit
        self.max_allowed = float(max_allowed_drawdown)
        self.mode = mode
        self.starting_equity = float(starting_equity)

    def drawdown(self, trades: Sequence[ClosedTrade]) -> float:
        """Largest drawdown of ``trades`` taken in closing order (see the class docstring)."""
        ordered = sorted(trades, key=lambda t: t.close_ns)
        if self.mode == "ratios":
            level, peak, worst = 0.0, 0.0, 0.0
            for trade in ordered:
                level += trade.profit_ratio
                peak = max(peak, level)
                worst = max(worst, peak - level)
            return worst
        level = peak = self.starting_equity
        worst = 0.0
        for trade in ordered:
            level += trade.profit_abs
            peak = max(peak, level)
            worst = max(worst, (peak - level) / peak)
        return worst

    def check_global(self, trades, now_ns, side, env):  # type: ignore[no-untyped-def]
        if len(trades) < self.trade_limit:
            return None
        drawdown = self.drawdown(trades)
        if drawdown <= self.max_allowed:
            return None
        return self._lock(
            None,
            None,
            trades,
            env,
            f"drawdown {drawdown:.4f} over {len(trades)} trades exceeds {self.max_allowed:g}",
        )


class LowProfitPairs(_Windowed):
    """Lock a symbol whose summed ``profit_ratio`` inside ``lookback`` is below
    ``required_profit`` (freqtrade ``LowProfitPairs``; needs ``trade_limit`` trades)."""

    kind = "LowProfitPairs"

    def __init__(
        self,
        lookback: object,
        trade_limit: int,
        stop_duration: object,
        *,
        required_profit: float = 0.0,
        only_per_side: bool = False,
    ) -> None:
        super().__init__(
            {
                "lookback": str(Duration.parse(lookback)),
                "trade_limit": _count(trade_limit, "trade_limit"),
                "stop_duration": str(Duration.parse(stop_duration)),
                "required_profit": _number(required_profit, "required_profit", low=-math.inf),
                "only_per_side": bool(only_per_side),
            },
            lookback,
            stop_duration,
        )
        self.trade_limit = trade_limit
        self.required_profit = float(required_profit)
        self.per_side = self.only_per_side = bool(only_per_side)

    def check_symbol(self, symbol, trades, now_ns, side, env):  # type: ignore[no-untyped-def]
        mine = self._filter_side(
            [t for t in trades if t.symbol == symbol], side if self.only_per_side else None
        )
        if len(mine) < self.trade_limit:
            return None
        profit = math.fsum(t.profit_ratio for t in mine)
        if profit >= self.required_profit:
            return None
        return self._lock(
            symbol,
            side if self.only_per_side else None,
            mine,
            env,
            f"{symbol} profit {profit:.4f} over {len(mine)} trades is below "
            f"{self.required_profit:g}",
        )


def rules_tz(source: Any) -> tzinfo:
    """Venue time zone of a ``MarketRules`` or ``Rulebook`` (its latest version's calendar)."""
    rules = source.latest.rules if hasattr(source, "latest") else source
    return rules.calendar.tz


class ConsecutiveLimitDownGuard(Protection):
    """Vietnam: lock a symbol's entries after ``days`` consecutive limit-down sessions.

    The floor comes from the symbol's market rules, the same source and definition the bar engine
    uses (``backtest/venue.py``): ``rules.limits(previous_close)`` (the dated price band of the
    :class:`~vietquant.markets.rulebook.Rulebook` version in force on the bar's venue date,
    floor rounded up to the tick).  Pass the rules to the manager:
    ``ProtectionManager(..., rules={"HPG": get_rulebook("vn.hose")})`` (or ``ProtectedStrategy(...,
    rules=config.markets)``).  A session is limit-down when the bar is *locked* at the floor:
    ``open == high == low == close <= floor`` (nobody could sell), the engine's ``locked_down``.
    ``require_locked=False`` accepts any close at or below the floor.  A symbol without rules is
    never limit-down.

    ``band`` is an explicit override: a fraction (0.07 = 7%) used *instead of* the rules, with
    the floor rounded up to the instrument tick.  The wide first-day band is not applied.

    The lock extends by ``stop_duration`` from each qualifying session while the streak is at least
    ``days`` long, so it lifts ``stop_duration`` after the last limit-down session.  The guard
    itself is a risk heuristic, not an exchange or broker rule, and not something freqtrade
    offers."""

    kind = "ConsecutiveLimitDownGuard"

    def __init__(
        self,
        days: int,
        stop_duration: object,
        *,
        band: float | None = None,
        require_locked: bool = True,
    ) -> None:
        self.days = _count(days, "days")
        self.stop_duration = Duration.parse(stop_duration)
        self.band = None if band is None else _number(band, "band", low=0.0, high=1.0, strict=True)
        if self.band is not None and self.band >= 1:
            raise ValueError("band must be below 1")
        self.require_locked = bool(require_locked)
        super().__init__(
            {
                "days": self.days,
                "stop_duration": str(self.stop_duration),
                "band": self.band,
                "require_locked": self.require_locked,
            }
        )
        self._streak: dict[str, int] = {}

    def reset(self) -> None:
        self._streak.clear()

    def floor(
        self, symbol: str, bar: Bar, prev_close: Decimal, tick: Decimal, env: Environment
    ) -> Decimal | None:
        """The floor for ``bar`` given ``prev_close``, or ``None`` if it cannot be determined."""
        if self.band is not None:
            raw = prev_close * (1 - Decimal(str(self.band)))
            return (raw / tick).to_integral_value(rounding="ROUND_CEILING") * tick
        source = (env.rules or {}).get(symbol)
        if source is None:
            return None
        from vietquant.markets.rulebook import rules_on

        rules = rules_on(source, from_ns(bar.ts_ns).astimezone(rules_tz(source)).date())
        limits = rules.limits(prev_close)
        return None if limits is None else limits[0]

    def is_limit_down(
        self,
        symbol: str,
        bar: Bar,
        prev_close: Decimal | None,
        tick: Decimal,
        env: Environment,
    ) -> bool:
        """Whether ``bar`` closed at the floor implied by ``prev_close`` (``False`` without one)."""
        if prev_close is None:
            return False
        floor = self.floor(symbol, bar, prev_close, tick, env)
        if floor is None or bar.close > floor:
            return False
        return not self.require_locked or bar.open == bar.high == bar.low == bar.close

    def observe(self, symbol, ts_ns, limit_down, env):  # type: ignore[no-untyped-def]
        if not limit_down:
            self._streak[symbol] = 0
            return None
        streak = self._streak[symbol] = self._streak.get(symbol, 0) + 1
        if streak < self.days:
            return None
        return Lock(
            self.kind,
            symbol,
            None,
            ts_ns,
            self.stop_duration.after(ts_ns, env),
            f"{symbol} limit-down {streak} sessions in a row (limit {self.days})",
        )


#: Second spellings of built-in methods.  Switching the method off refuses its alias too.
ALIASES: Mapping[str, str] = {
    "Cooldown": "CooldownPeriod",
    "LowProfitSymbols": "LowProfitPairs",
}


def _builtin_protections() -> dict[str, type[Protection]]:
    return {
        "CooldownPeriod": CooldownPeriod,
        "StoplossGuard": StoplossGuard,
        "MaxDrawdown": MaxDrawdown,
        "LowProfitPairs": LowProfitPairs,
        "ConsecutiveLimitDownGuard": ConsecutiveLimitDownGuard,
    }


def _is_protection(value: object) -> bool:
    return isinstance(value, type) and issubclass(value, Protection)


protections: Registry[type[Protection]] = Registry(
    "protection",
    "vietquant.protections",
    _is_protection,
    "a Protection subclass that overrides check_global, check_symbol or observe (each returns "
    "a Lock or None) and is built as cls(**spec) from the spec without its 'method' key",
    _builtin_protections,
    reserved=tuple(ALIASES),
    reserved_in="vietquant.runtime.protections",
    usage='node config: "protections": [{"method": N, ...}]; '
    "ProtectedStrategy(inner, [...]); build_protection({...})",
    name_pattern=r"[A-Za-z][A-Za-z0-9_]{0,47}",
)


def build_protection(spec: Mapping[str, Any] | Protection) -> Protection:
    """``{"method": "StoplossGuard", "lookback": "2d", ...}`` -> a protection.

    Unknown methods and unknown or missing keys raise ``ValueError``."""
    if isinstance(spec, Protection):
        return spec
    if not isinstance(spec, Mapping) or "method" not in spec:
        raise ValueError("a protection spec is an object with a 'method' key")
    kwargs = {k: v for k, v in spec.items() if k != "method"}
    method = spec["method"]
    if not isinstance(method, str) or method not in protections.known():
        raise ValueError(f"unknown protection {method!r}; known: {protections.names()}")
    protections.require_enabled(method)
    cls = protections.get(ALIASES.get(method, method))
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise ValueError(f"invalid parameters for {spec['method']}: {exc}") from None


# ---------------------------------------------------------------------------- manager


class ProtectionManager:
    """Closed trades + lock records; :meth:`allows` is the only question strategies ask.

    Feed it with :meth:`record_trade` (closed trades, non-decreasing ``close_ns``) and
    :meth:`observe_bar` (bar-driven rules).  Locks are appended as records and never edited; a lock
    for the same protection, scope and side that does not extend the lock already held is not
    recorded again."""

    def __init__(
        self,
        protections: Sequence[Protection | Mapping[str, Any]] = (),
        *,
        bar_ns: int | None = None,
        calendar: TradingCalendar | None = None,
        tz: tzinfo | None = None,
        rules: Mapping[str, Any] | None = None,
    ) -> None:
        self.protections = tuple(build_protection(p) for p in protections)
        self.env = Environment(
            bar_ns,
            calendar,
            tz if tz is not None else (calendar.tz if calendar is not None else UTC),
            rules,
        )
        self._trades: list[ClosedTrade] = []
        self._closes: list[int] = []
        self._locks: list[Lock] = []
        self._until: dict[tuple[str, str | None, str | None], int] = {}

    def reset(self) -> None:
        self._trades.clear()
        self._closes.clear()
        self._locks.clear()
        self._until.clear()
        for protection in self.protections:
            reset = getattr(protection, "reset", None)
            if reset is not None:
                reset()

    @property
    def locks(self) -> tuple[Lock, ...]:
        """Every lock ever recorded, in creation order."""
        return tuple(self._locks)

    @property
    def trades(self) -> tuple[ClosedTrade, ...]:
        return tuple(self._trades)

    def active_locks(self, ts_ns: int) -> tuple[Lock, ...]:
        return tuple(lock for lock in self._locks if lock.start_ns <= ts_ns < lock.until_ns)

    def restore(self, locks: Iterable[Lock]) -> None:
        """Install locks saved before a restart (a node keeps its active locks in its risk state
        file); a lock that does not extend the one already held is not recorded again."""
        for lock in locks:
            self._add(lock)

    def record_trade(self, trade: ClosedTrade) -> None:
        if self._closes and trade.close_ns < self._closes[-1]:
            raise ValueError("trades must be recorded in closing order")
        self._trades.append(trade)
        self._closes.append(trade.close_ns)

    def observe_bar(
        self,
        symbol: str,
        ts_ns: int,
        bar: Bar,
        prev_close: Decimal | None,
        tick: Decimal,
    ) -> None:
        """Feed one finished bar of ``symbol`` to the bar-driven rules."""
        for protection in self.protections:
            guard = protection if isinstance(protection, ConsecutiveLimitDownGuard) else None
            if guard is None:
                continue
            lock = protection.observe(
                symbol,
                ts_ns,
                guard.is_limit_down(symbol, bar, prev_close, tick, self.env),
                self.env,
            )
            if lock is not None:
                self._add(lock)

    def evaluate(self, symbol: str, ts_ns: int, side: str | None = None) -> None:
        """Run every trade-based rule as of ``ts_ns`` for an entry of ``symbol`` on ``side``."""
        hi = bisect_right(self._closes, ts_ns)
        for protection in self.protections:
            lo_ns = protection.lookback_ns(ts_ns, self.env)
            if lo_ns is None:
                continue
            lo = bisect_left(self._closes, lo_ns)
            window = self._trades[lo:hi]
            if not window:
                continue
            sides = (side,) if side is not None or not protection.per_side else (LONG, SHORT)
            for one in sides:
                for lock in (
                    protection.check_global(window, ts_ns, one, self.env),
                    protection.check_symbol(symbol, window, ts_ns, one, self.env),
                ):
                    if lock is not None:
                        self._add(lock)

    def allows(self, symbol: str, ts_ns: int, side: str | None = None) -> tuple[bool, str]:
        """``(True, "")`` or ``(False, reason)`` for a new entry of ``symbol`` at ``ts_ns``.

        ``side`` is ``"long"`` or ``"short"``; ``None`` means any side (a side-scoped lock then
        blocks)."""
        self.evaluate(symbol, ts_ns, side)
        for lock in self._locks:
            if lock.covers(symbol, side if side is not None else lock.side, ts_ns):
                return False, f"{lock.protection}: {lock.reason}"
        return True, ""

    def _add(self, lock: Lock) -> None:
        key = (lock.protection, lock.symbol, lock.side)
        if lock.until_ns <= self._until.get(key, -(1 << 62)):
            return
        self._until[key] = lock.until_ns
        self._locks.append(lock)


# ---------------------------------------------------------------------------- hook


class ProtectionHook:
    """What a runtime node (or the bar-engine wrapper) calls: fills in, bars in, orders checked.

    ``check_order`` returns ``None`` (allowed) or a reason string suited to a risk rejection;
    orders that only reduce ``held`` always pass, an order that crosses through zero is allowed only
    if the entry side it opens is allowed."""

    def __init__(
        self,
        protections: Sequence[Protection | Mapping[str, Any]] | ProtectionManager,
        **env: Any,
    ) -> None:
        self.manager = (
            protections
            if isinstance(protections, ProtectionManager)
            else ProtectionManager(protections, **env)
        )
        self.tracker = TradeTracker()

    def reset(self) -> None:
        self.manager.reset()
        self.tracker.reset()

    def on_fill(
        self,
        symbol: str,
        signed_qty: Decimal,
        price: Decimal,
        ts_ns: int,
        *,
        fee: Decimal = _ZERO,
        tag: str = "",
        multiplier: Decimal = Decimal(1),
    ) -> list[ClosedTrade]:
        trades = self.tracker.update(
            symbol, signed_qty, price, ts_ns, fee=fee, tag=tag, multiplier=multiplier
        )
        for trade in trades:
            self.manager.record_trade(trade)
        return trades

    def observe_bar(
        self, symbol: str, ts_ns: int, bar: Bar, prev_close: Decimal | None, tick: Decimal
    ) -> None:
        self.manager.observe_bar(symbol, ts_ns, bar, prev_close, tick)

    def check_order(
        self, symbol: str, signed_qty: Decimal, held: Decimal, ts_ns: int
    ) -> str | None:
        """Reason an order of ``signed_qty`` (``> 0`` buys) must be blocked, else ``None``."""
        if signed_qty == 0 or (
            held != 0 and (held > 0) != (signed_qty > 0) and abs(signed_qty) <= abs(held)
        ):
            return None
        side = LONG if signed_qty > 0 else SHORT
        ok, reason = self.manager.allows(symbol, ts_ns, side)
        return None if ok else reason
