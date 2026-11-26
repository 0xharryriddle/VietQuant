"""Pre-trade risk: every order passes here before any venue sees it.

:meth:`RiskEngine.check` returns ``None`` (accept) or the reason for the first failed rule; the
runtime turns a reason into an ``OrderEvent(REJECTED, reason=...)`` plus a ``LogEvent``.  Rules
in order:

1. kill switch armed; 2. daily loss limit reached; 3. order well-formed and its type allowed
by the market; 4. market rules (lot, tick, order cap, daily price band from the instrument's
latest ``StatusEvent`` floor/ceiling or reference); 5. trading session and instrument status
(only when ``check_sessions``; backtests on bars leave it off); 6. selling: no unsettled
quantity under T+n, no shorting where the market forbids it; 7. ``max_order_notional``;
8. ``max_position`` (quantity) and ``max_position_notional`` projected with open orders;
9. ``max_gross_exposure``; 10. ``require_buying_power`` (cash accounts); 11.
``max_orders_per_second``.

Limits that need a price (notional, exposure) use the order price, else the cache's latest
price; with no price the order is rejected rather than waved through.  The kill switch state
lives here; the runtime's ``kill_switch()`` also cancels open orders.  The daily loss limit
compares equity with equity at the first check of the (``timezone``) day; with
``auto_kill_on_daily_loss`` a breach found by :meth:`on_account` arms the kill switch.

``rules_of`` may return a :class:`~vietquant.markets.rulebook.Rulebook`: the version in force on
the venue-local date of the event clock is used (an order dated before the book's first version
is rejected, "no market rules").  The position ledger's own settlement rules
(:class:`~vietquant.runtime.accounting.Accounting`) still come from its ``rules_of``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, time
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

from vietquant.adapters.base import OrderRequest
from vietquant.core.domain import NS_PER_SECOND, Side, from_ns, to_ns
from vietquant.markets.base import MarketRules, Phase
from vietquant.markets.rulebook import Rulebook, rules_on
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.cache import Cache
from vietquant.runtime.events import InstrumentStatus
from vietquant.runtime.oms import ManagedOrder, OrderManager

_ZERO = Decimal(0)
_TIF = frozenset({"day", "gtc", "ioc", "fok"})
_AUCTION_OPEN = frozenset({Phase.PRE_OPEN, Phase.OPENING_AUCTION})
_AUCTION_CLOSE = frozenset({Phase.CLOSING_AUCTION})
_BASE_TYPES = frozenset({"market", "limit"})


def _decimal(value: Any, name: str) -> Decimal | None:
    if value is None:
        return None
    try:
        out = Decimal(str(value))
    except Exception:
        raise ValueError(f"risk.{name} must be a number, got {value!r}") from None
    if not out.is_finite() or out <= 0:
        raise ValueError(f"risk.{name} must be positive and finite")
    return out


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Limits; ``None`` disables a limit.  ``from_dict`` rejects unknown keys."""

    max_order_notional: Decimal | None = None
    max_position: Decimal | None = None
    max_position_notional: Decimal | None = None
    max_gross_exposure: Decimal | None = None
    max_orders_per_second: int | None = None
    daily_loss_limit: Decimal | None = None
    auto_kill_on_daily_loss: bool = True
    max_consecutive_rejects: int | None = None
    check_sessions: bool = False
    require_buying_power: bool = False
    timezone: str = "UTC"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> RiskConfig:
        data = dict(data or {})
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"risk: unknown keys {unknown}; allowed: {sorted(known)}")
        for key in ("max_orders_per_second", "max_consecutive_rejects"):
            value = data.get(key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"risk.{key} must be a positive integer")
        for key in ("auto_kill_on_daily_loss", "check_sessions", "require_buying_power"):
            if key in data and not isinstance(data[key], bool):
                raise ValueError(f"risk.{key} must be true or false")
        for key in (
            "max_order_notional",
            "max_position",
            "max_position_notional",
            "max_gross_exposure",
            "daily_loss_limit",
        ):
            if key in data:
                data[key] = _decimal(data[key], key)
        ZoneInfo(data.get("timezone", "UTC"))
        return cls(**data)


class RiskEngine:
    """Stateful pre-trade checks plus the kill switch."""

    def __init__(
        self,
        config: RiskConfig,
        *,
        rules_of: Callable[[str], MarketRules | Rulebook],
        cache: Cache,
        accounting: Accounting,
        oms: OrderManager,
        now_ns: Callable[[], int],
    ) -> None:
        self.config = config
        self._rules_of = rules_of
        self._cache = cache
        self._accounting = accounting
        self._oms = oms
        self._now = now_ns
        self._tz = ZoneInfo(config.timezone)
        self._sent: deque[int] = deque()
        self._day: object = None
        self._day_start_equity = _ZERO
        self._consecutive_rejects = 0
        self.killed = False
        self.kill_reason = ""

    # -- kill switch ------------------------------------------------------------------

    def kill(self, reason: str) -> None:
        """Arm the kill switch (idempotent).  Cancelling open orders is the runtime's job."""
        if not self.killed:
            self.killed = True
            self.kill_reason = reason

    def rearm(self) -> None:
        """Clear the kill switch after a human decision."""
        self.killed = False
        self.kill_reason = ""
        self._consecutive_rejects = 0

    # -- daily loss -------------------------------------------------------------------

    def daily_pnl(self) -> Decimal:
        self._roll_day()
        return self._accounting.equity - self._day_start_equity

    def _roll_day(self) -> None:
        day = from_ns(self._now()).astimezone(self._tz).date()
        if day != self._day:
            self._day = day
            self._day_start_equity = self._accounting.equity

    def on_account(self) -> str | None:
        """Re-evaluate account-level limits after marks or fills; arms the kill switch and
        returns the reason when ``daily_loss_limit`` is breached and auto-kill is on."""
        limit = self.config.daily_loss_limit
        if limit is None or self.killed:
            return None
        if self.daily_pnl() <= -limit:
            reason = f"daily loss limit {limit} breached (pnl {self.daily_pnl()})"
            if self.config.auto_kill_on_daily_loss:
                self.kill(reason)
                return reason
        return None

    # -- checks -----------------------------------------------------------------------

    def check(self, request: OrderRequest) -> str | None:
        """The reason ``request`` must not be sent, or ``None``.  Accepting an order counts it
        toward ``max_orders_per_second``."""
        reason = self._check(request)
        if reason is None:
            self._consecutive_rejects = 0
        else:
            self._consecutive_rejects += 1
            cap = self.config.max_consecutive_rejects
            if cap is not None and self._consecutive_rejects >= cap and not self.killed:
                self.kill(f"{self._consecutive_rejects} consecutive risk rejections")
        return reason

    def _check(self, request: OrderRequest) -> str | None:
        cfg = self.config
        if self.killed:
            return f"kill switch active: {self.kill_reason}"
        if cfg.daily_loss_limit is not None and self.daily_pnl() <= -cfg.daily_loss_limit:
            return f"daily loss limit {cfg.daily_loss_limit} reached"
        try:
            source = self._rules_of(request.instrument)
            rules = self._resolve(source)
        except (KeyError, ValueError) as exc:
            return f"no market rules for {request.instrument}: {exc}"
        reason = self._well_formed(request, rules)
        if reason:
            return reason
        status = self._cache.status(request.instrument)
        reason = self._market_rules(request, rules, status)
        if reason:
            return reason
        if cfg.check_sessions:
            reason = self._session(request, rules, status)
            if reason:
                return reason
        reason = self._selling(request, rules)
        if reason:
            return reason
        return self._limits(request, rules)

    def _resolve(self, source: MarketRules | Rulebook) -> MarketRules:
        """Rules in force on the (venue-local) date of the event clock; a plain
        :class:`MarketRules` is always in force."""
        if not isinstance(source, Rulebook):
            return source
        tz = source.latest.rules.calendar.tz
        return rules_on(source, from_ns(self._now()).astimezone(tz).date())

    @staticmethod
    def _well_formed(request: OrderRequest, rules: MarketRules) -> str | None:
        qty = request.quantity
        if not isinstance(qty, Decimal) or not qty.is_finite() or qty <= 0:
            return "quantity must be a positive finite number"
        kind = request.order_type
        if kind not in _BASE_TYPES and kind not in rules.order_types:
            return f"order type {kind!r} is not supported by {rules.id}"
        if request.time_in_force not in _TIF:
            return f"unknown time in force {request.time_in_force!r}"
        if kind == "limit":
            price = request.price
            if price is None or not price.is_finite() or price <= 0:
                return "limit order needs a positive price"
        elif request.price is not None:
            return f"{kind} order must not carry a price"
        return None

    def _market_rules(self, request: OrderRequest, rules: MarketRules, status: Any) -> str | None:
        reference = None
        if status is not None:
            if request.price is not None and status.floor is not None:
                if request.price < status.floor:
                    return f"price {request.price} is below the floor {status.floor}"
            if request.price is not None and status.ceiling is not None:
                if request.price > status.ceiling:
                    return f"price {request.price} is above the ceiling {status.ceiling}"
            if status.floor is None and status.ceiling is None:
                reference = status.reference
        return rules.check_order(request.side, request.quantity, request.price, reference)

    def _session(self, request: OrderRequest, rules: MarketRules, status: Any) -> str | None:
        if status is not None and status.status in (
            InstrumentStatus.HALTED,
            InstrumentStatus.CLOSED,
        ):
            return f"{request.instrument} is {status.status.value}"
        phase = rules.calendar.phase_at(from_ns(self._now()))
        kind = request.order_type
        if phase in (Phase.CLOSED, Phase.BREAK):
            return f"{rules.id} is {phase.value}; no orders accepted"
        if kind == "ATO" and phase not in _AUCTION_OPEN:
            return f"ATO orders are only accepted in the opening session (now {phase.value})"
        if kind == "ATC" and phase not in _AUCTION_CLOSE:
            return f"ATC orders are only accepted in the closing auction (now {phase.value})"
        if kind == "market" and phase is not Phase.CONTINUOUS:
            return f"market orders need continuous trading (now {phase.value})"
        return None

    def _selling(self, request: OrderRequest, rules: MarketRules) -> str | None:
        if request.side is not Side.SELL:
            return None
        acct = self._accounting
        position = acct.quantity(request.instrument)
        pending = sum(
            (o.remaining for o in self._others(request) if o.side is Side.SELL),
            _ZERO,
        )
        if rules.settlement_days > 0 and not rules.sell_unsettled:
            available = self._settled_by_next_session(request.instrument, rules) - pending
            if request.quantity > available and (position > 0 or not rules.allow_short):
                return (
                    f"sell {request.quantity} exceeds settled quantity "
                    f"{max(available, _ZERO)} (T+{rules.settlement_days})"
                )
        if not rules.allow_short and request.quantity > max(position, _ZERO) - pending:
            return (
                f"short selling is not allowed on {rules.id}: sell {request.quantity} "
                f"exceeds position {max(position, _ZERO)} less open sells {pending}"
            )
        return None

    def _settled_by_next_session(self, instrument: str, rules: MarketRules) -> Decimal:
        """Long quantity settled when an order sent now can first trade.

        Bar-fed instruments trade from the next bar (the bar engine's rule), so settlement is
        judged at the start of the next trading day; tick-fed ones can fill at once and are
        judged now."""
        acct = self._accounting
        pos = acct._positions.get(instrument)
        if pos is None or pos.quantity <= 0:
            return _ZERO
        cache = self._cache
        if (
            cache.bar(instrument) is None
            or cache.quote(instrument) is not None
            or cache.trade(instrument) is not None
        ):
            return acct.settled_quantity(instrument)  # tick-fed: an order can fill at once
        cal = rules.calendar
        today = from_ns(self._now()).astimezone(cal.tz).date()
        horizon = to_ns(datetime.combine(cal.next_trading_day(today), time(0), tzinfo=cal.tz))
        locked = sum((lot[1] for lot in pos.lots if lot[0] > horizon), _ZERO)
        return pos.quantity - locked

    def _others(self, request: OrderRequest) -> list[ManagedOrder]:
        """Open orders on the instrument other than the one being checked (it is already in
        the OMS as SUBMITTED when the check runs)."""
        return [
            o
            for o in self._oms.open_orders(request.instrument)
            if o.client_order_id != request.client_order_id
        ]

    def _price(self, request: OrderRequest) -> Decimal | None:
        return request.price if request.price is not None else self._cache.price(request.instrument)

    def _limits(self, request: OrderRequest, rules: MarketRules) -> str | None:
        cfg = self.config
        mult = rules.multiplier
        sign = request.side.sign
        needs_price = (
            cfg.max_order_notional is not None
            or cfg.max_position_notional is not None
            or cfg.max_gross_exposure is not None
            or cfg.require_buying_power
        )
        price = self._price(request) if needs_price else None
        if needs_price and price is None:
            return f"no price available for {request.instrument} to evaluate risk limits"
        notional = None if price is None else request.quantity * price * mult
        if cfg.max_order_notional is not None and notional > cfg.max_order_notional:  # type: ignore[operator]
            return f"order notional {notional} exceeds max_order_notional {cfg.max_order_notional}"
        if cfg.max_position is not None or cfg.max_position_notional is not None:
            held = self._accounting.quantity(request.instrument)
            working = sum(
                (o.remaining * o.side.sign for o in self._others(request)),
                _ZERO,
            )
            projected = held + working + sign * request.quantity
            if cfg.max_position is not None and abs(projected) > cfg.max_position:
                return f"projected position {projected} exceeds max_position {cfg.max_position}"
            if cfg.max_position_notional is not None:
                value = abs(projected) * price * mult  # type: ignore[operator]
                if value > cfg.max_position_notional:
                    return (
                        f"projected position notional {value} exceeds "
                        f"max_position_notional {cfg.max_position_notional}"
                    )
        if cfg.max_gross_exposure is not None:
            held = self._accounting.quantity(request.instrument)
            growth = max(abs(held + sign * request.quantity) - abs(held), _ZERO) * price * mult  # type: ignore[operator]
            gross = self._accounting.gross_exposure + growth
            if gross > cfg.max_gross_exposure:
                return (
                    f"gross exposure {gross} would exceed "
                    f"max_gross_exposure {cfg.max_gross_exposure}"
                )
        if cfg.require_buying_power and request.side is Side.BUY and rules.margin is None:
            cost = notional + rules.fees.fee(request.side, request.quantity, price, mult)  # type: ignore[operator,arg-type]
            if cost > self._accounting.buying_power:
                return f"order cost {cost} exceeds buying power {self._accounting.buying_power}"
        return self._rate_limit()

    def _rate_limit(self) -> str | None:
        cap = self.config.max_orders_per_second
        if cap is None:
            return None
        now = self._now()
        sent = self._sent
        while sent and sent[0] <= now - NS_PER_SECOND:
            sent.popleft()
        if len(sent) >= cap:
            return f"order rate limit {cap}/s exceeded"
        sent.append(now)
        return None
