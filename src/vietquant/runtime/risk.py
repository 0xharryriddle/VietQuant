"""Pre-trade risk: every order passes here before any venue sees it.

:meth:`RiskEngine.check` returns ``None`` (accept) or the reason for the first failed rule; the
runtime turns a reason into an ``OrderEvent(REJECTED, reason=...)`` plus a ``LogEvent``.  Rules
in order:

1. kill switch armed; 1b. a protection lock (``protection`` hook) blocks the entry; 2. daily loss
limit reached (reduce-only orders pass); 3. order well-formed and its type allowed
by the market; 4. market rules (lot, tick, order cap, daily price band from the instrument's
latest ``StatusEvent`` floor/ceiling or reference); 4b. ``price_collar_bps``: a limit / trigger
price within that many bps of the last price (else the status reference); 5. trading session and
instrument status
(only when ``check_sessions``; backtests on bars leave it off); 6. selling: no unsettled
quantity under T+n, no shorting where the market forbids it; 7. ``max_order_notional``;
8. ``max_position`` (quantity; ``max_position_by_instrument`` overrides it per instrument) and
``max_position_notional`` projected with open orders: each side is checked on its own worst
case (a buy: position + every working buy + the order; a sell: position - every working sell -
the order), because working orders of opposite sides never offset each other when a market
moves one way;
9. ``max_gross_exposure`` and ``max_leverage`` (projected gross exposure over equity, same
per-side worst case);
8b. ``max_margin_ratio`` (margin used over equity, the venue's own ``AccountEvent`` figures
when a broker reported them, else the ledger's): no new exposure at or above it, reduce-only
orders always pass; 10. ``require_buying_power`` (cash accounts); 11.
``max_open_orders`` / ``max_open_orders_per_instrument`` (orders already working, not counting
the one being checked); 12. ``max_orders_per_second``.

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
from vietquant.markets.base import CONDITIONAL_ORDER_TYPES, MarketRules, Phase
from vietquant.markets.rulebook import Rulebook, rules_on
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.cache import Cache
from vietquant.runtime.events import AccountEvent, InstrumentStatus, split_instrument
from vietquant.runtime.killswitch import Code
from vietquant.runtime.oms import ManagedOrder, OrderManager

_ZERO = Decimal(0)
_TIF = frozenset({"day", "gtc", "ioc", "fok", "gtd"})
_LIMIT_TYPES = frozenset({"limit", "STOP_LIMIT", "LIT", "NEGOTIATED"})
_TRIGGER_TYPES = frozenset({"STOP", "STOP_LIMIT", "MIT", "LIT"})
_TRAIL_TYPES = frozenset({"TRAILING_STOP", "TRAILING_STOP_LIMIT"})
_MARKETABLE = frozenset({"market", "MTL", "MOK", "MAK"})
_AUCTION_OPEN = frozenset({Phase.PRE_OPEN, Phase.OPENING_AUCTION})
_AUCTION_CLOSE = frozenset({Phase.CLOSING_AUCTION})
_BASE_TYPES = frozenset({"market", "limit"})


def _spec(request: OrderRequest) -> Any:
    return getattr(request, "spec", None)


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
    emulate_conditional: bool = True
    max_open_orders: int | None = None
    max_open_orders_per_instrument: int | None = None
    price_collar_bps: Decimal | None = None
    max_position_by_instrument: Mapping[str, Decimal] | None = None
    max_leverage: Decimal | None = None
    max_margin_ratio: Decimal | None = None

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
        for key in ("max_open_orders", "max_open_orders_per_instrument"):
            value = data.get(key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"risk.{key} must be a positive integer")
        for key in (
            "auto_kill_on_daily_loss",
            "check_sessions",
            "require_buying_power",
            "emulate_conditional",
        ):
            if key in data and not isinstance(data[key], bool):
                raise ValueError(f"risk.{key} must be true or false")
        for key in (
            "max_order_notional",
            "max_position",
            "max_position_notional",
            "max_gross_exposure",
            "daily_loss_limit",
            "price_collar_bps",
            "max_leverage",
            "max_margin_ratio",
        ):
            if key in data:
                data[key] = _decimal(data[key], key)
        per = data.get("max_position_by_instrument")
        if per is not None:
            if not isinstance(per, Mapping):
                raise ValueError("risk.max_position_by_instrument must be an object")
            data["max_position_by_instrument"] = {
                str(k): _decimal(v, f"max_position_by_instrument.{k}") for k, v in per.items()
            }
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
        protection: Any = None,
    ) -> None:
        self.config = config
        self._rules_of = rules_of
        self._cache = cache
        self._accounting = accounting
        self._oms = oms
        self._now = now_ns
        self.protection = protection  # a ProtectionHook (or anything with ``check_order``)
        self._tz = ZoneInfo(config.timezone)
        self._sent: deque[int] = deque()
        self._day: object = None
        self._day_second = -1  # the clock second ``_day`` was computed for
        self._day_start_equity = _ZERO
        self._last_equity: Decimal | None = None
        self._consecutive_rejects = 0
        self.killed = False
        self.kill_reason = ""
        self.kill_code = ""
        self._venue_margin: tuple[Decimal, Decimal] | None = None  # (margin_used, equity)

    # -- kill switch ------------------------------------------------------------------

    def kill(self, reason: str, code: str = Code.MANUAL) -> None:
        """Arm the kill switch (idempotent).  Cancelling open orders is the runtime's job."""
        if not self.killed:
            self.killed = True
            self.kill_reason = reason
            self.kill_code = code

    def rearm(self) -> None:
        """Clear the kill switch after a human decision."""
        self.killed = False
        self.kill_reason = ""
        self.kill_code = ""
        self._consecutive_rejects = 0

    # -- venue margin -----------------------------------------------------------------

    def on_venue_account(self, account: AccountEvent) -> None:
        """Remember the venue's own ``margin_used`` and equity (perpetuals: the exchange, not
        the ledger, knows the margin after funding, fees and cross-margin effects)."""
        self._venue_margin = (account.margin_used, account.equity)

    def margin_ratio(self) -> Decimal | None:
        """``margin_used / equity``: the venue's figures when it reported an account, else the
        ledger's.  ``Infinity`` when margin is used on nonpositive equity, ``None`` with no
        margin in use."""
        used, equity = self._venue_margin or (self._accounting.margin_used, self._accounting.equity)
        if used <= 0:
            return None
        return used / equity if equity > 0 else Decimal("Infinity")

    def position_limit(self, instrument: str) -> Decimal | None:
        """The quantity limit that applies to ``instrument`` (per-instrument override, else
        ``max_position``), ``None`` when unlimited."""
        per = self.config.max_position_by_instrument
        if per is not None and instrument in per:
            return per[instrument]
        return self.config.max_position

    # -- daily loss -------------------------------------------------------------------

    def daily_pnl(self) -> Decimal:
        return self._roll_day() - self._day_start_equity

    def _roll_day(self) -> Decimal:
        """Start a new daily-loss window on the first call of a new (``timezone``) day and
        return the equity now.  Its baseline is the equity seen at the last call of the previous
        day, so a gap between the sessions counts as that day's loss instead of being absorbed
        by the first mark.  A zone's offset is whole seconds, so the date is computed once per
        clock second."""
        now = self._now()
        equity = self._accounting.equity
        second = now // 1_000_000_000
        if second != self._day_second:
            self._day_second = second
            day = from_ns(now).astimezone(self._tz).date()
            if day != self._day:
                self._day = day
                self._day_start_equity = equity if self._last_equity is None else self._last_equity
        self._last_equity = equity
        return equity

    def on_account(self) -> str | None:
        """Re-evaluate account-level limits after marks or fills; arms the kill switch and
        returns the reason when ``daily_loss_limit`` is breached and auto-kill is on."""
        limit = self.config.daily_loss_limit
        if limit is None or self.killed:
            return None
        if self.daily_pnl() <= -limit:
            reason = f"daily loss limit {limit} breached (pnl {self.daily_pnl()})"
            if self.config.auto_kill_on_daily_loss:
                self.kill(reason, Code.DAILY_LOSS)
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
                self.kill(
                    f"{self._consecutive_rejects} consecutive risk rejections",
                    Code.CONSECUTIVE_REJECTS,
                )
        return reason

    def _check(self, request: OrderRequest) -> str | None:
        cfg = self.config
        if self.killed:
            return f"kill switch active: {self.kill_reason}"
        hook = self.protection
        if hook is not None and not self._reducing(request):
            reason = hook.check_order(
                split_instrument(request.instrument)[1],
                request.side.sign * request.quantity,
                self._accounting.quantity(request.instrument),
                self._now(),
            )
            if reason:
                return f"protection: {reason}"
        if (
            cfg.daily_loss_limit is not None
            and not self._reducing(request)
            and self.daily_pnl() <= -cfg.daily_loss_limit
        ):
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
        reason = self._collar(request, status)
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

    def _well_formed(self, request: OrderRequest, rules: MarketRules) -> str | None:
        qty = request.quantity
        if not isinstance(qty, Decimal) or not qty.is_finite() or qty <= 0:
            return "quantity must be a positive finite number"
        kind = request.order_type
        if kind not in _BASE_TYPES and kind != "NEGOTIATED" and kind not in rules.order_types:
            emulated = kind in CONDITIONAL_ORDER_TYPES and self.config.emulate_conditional
            if not emulated:
                return f"order type {kind!r} is not supported by {rules.id}"
        if request.time_in_force not in _TIF:
            return f"unknown time in force {request.time_in_force!r}"
        spec = _spec(request)
        if request.time_in_force == "gtd" and (spec is None or spec.expire_ts_ns is None):
            return "gtd orders need an expiry"
        if kind in _LIMIT_TYPES:
            price = request.price
            if price is None or not price.is_finite() or price <= 0:
                return f"{kind} order needs a positive price"
        elif request.price is not None:
            return f"{kind} order must not carry a price"
        if kind in _TRIGGER_TYPES:
            trigger = None if spec is None else spec.trigger_price
            if trigger is None or not trigger.is_finite() or trigger <= 0:
                return f"{kind} order needs a positive trigger price"
        if kind in _TRAIL_TYPES and (spec is None or spec.trail is None):
            return f"{kind} order needs a trail"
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
        # a negotiated price steps in 1 VND and needs no lot: the venue checks its size and band
        reason = (
            None
            if request.order_type == "NEGOTIATED"
            else rules.check_order(request.side, request.quantity, request.price, reference)
        )
        trigger = self._trigger(request)
        if reason is None and trigger is not None:
            if status is not None and status.floor is not None and trigger < status.floor:
                return f"trigger price {trigger} is below the floor {status.floor}"
            if status is not None and status.ceiling is not None and trigger > status.ceiling:
                return f"trigger price {trigger} is above the ceiling {status.ceiling}"
            why = rules.check_order(request.side, request.quantity, trigger, reference)
            if why:
                return f"trigger {why}"
        return reason

    def _collar(self, request: OrderRequest, status: Any) -> str | None:
        """``price_collar_bps``: limit and trigger prices must be near the last price."""
        bps = self.config.price_collar_bps
        trigger = self._trigger(request)
        if bps is None or (request.price is None and trigger is None):
            return None
        ref = self._cache.price(request.instrument)
        if ref is None and status is not None:
            ref = status.reference
        if ref is None:
            return f"no reference price for {request.instrument} to apply the price collar"
        room = ref * bps / 10_000
        for label, price in (("price", request.price), ("trigger price", trigger)):
            if price is not None and abs(price - ref) > room:
                return f"{label} {price} is more than {bps} bps from the reference {ref}"
        return None

    @staticmethod
    def _trigger(request: OrderRequest) -> Decimal | None:
        spec = _spec(request)
        return None if spec is None else spec.trigger_price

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
        if kind == "PLO" and phase is not Phase.POST_CLOSE:
            return f"PLO orders are only accepted in the post-close session (now {phase.value})"
        if kind in _MARKETABLE and phase is not Phase.CONTINUOUS:
            return f"market orders need continuous trading (now {phase.value})"
        return None

    def _selling(self, request: OrderRequest, rules: MarketRules) -> str | None:
        if request.side is not Side.SELL or self._exit_like(request):
            return None  # exits wait at the venue (T+n) instead of being refused here
        if self._oms.hedging:  # a plain sell opens a short leg; reduce-only closes a long one
            if not rules.allow_short:
                return (
                    f"short selling is not allowed on {rules.id}: under hedging a sell opens a "
                    "short leg (use reduce_only to close a long)"
                )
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

    @staticmethod
    def _reducing(request: OrderRequest) -> bool:
        """Reduce-only orders and contingent children: they can only shrink a position."""
        spec = _spec(request)
        return spec is not None and (
            spec.reduce_only
            or (spec.contingency is not None and spec.contingency.parent_id is not None)
        )

    def _exit_like(self, request: OrderRequest) -> bool:
        return self._reducing(request) or request.order_type in CONDITIONAL_ORDER_TYPES

    def _others(self, request: OrderRequest, *, everywhere: bool = False) -> list[ManagedOrder]:
        """Open orders on the instrument (``everywhere``: on any instrument) other than the one
        being checked (it is already in the OMS as SUBMITTED when the check runs); reduce-only
        exits are not counted."""
        return [
            o
            for o in self._oms.open_orders(None if everywhere else request.instrument)
            if o.client_order_id != request.client_order_id
            and not (
                o.spec is not None
                and (
                    o.spec.reduce_only
                    or (o.spec.contingency is not None and o.spec.contingency.parent_id is not None)
                )
            )
        ]

    def _order_price(self, o: ManagedOrder) -> Decimal | None:
        """What a working order is worth per unit: its limit, else its trigger, else the latest
        price of its instrument."""
        if o.price is not None:
            return o.price
        if o.trigger_price is not None:
            return o.trigger_price
        latest = self._cache.price(o.instrument)
        return latest if latest is not None else self._accounting.mark_of(o.instrument)

    def _worst_case(self, request: OrderRequest) -> tuple[Decimal, Decimal, Decimal]:
        """``(held, base, projected)`` of the request's side: the position, the position if
        every working order on the request's side filled, and the same with the request on top.
        Opposite working orders never offset it: a one-sided move can fill every resting bid
        (or ask) while the other side stays unfilled."""
        sign = request.side.sign
        held = self._accounting.quantity(request.instrument)
        same = sum((o.remaining for o in self._others(request) if o.side is request.side), _ZERO)
        base = held + sign * same
        return held, base, base + sign * request.quantity

    def _pending_growth(self, request: OrderRequest) -> Decimal:
        """Gross exposure the working orders of *other* instruments would add if they all filled
        (per instrument, the worse of their buys alone and their sells alone on top of the
        position)."""
        by_instrument: dict[str, list[ManagedOrder]] = {}
        for o in self._others(request, everywhere=True):
            if o.instrument != request.instrument:
                by_instrument.setdefault(o.instrument, []).append(o)
        total = _ZERO
        for name, orders in by_instrument.items():
            held = self._accounting.quantity(name)
            buys = sum((o.remaining for o in orders if o.side is Side.BUY), _ZERO)
            sells = sum((o.remaining for o in orders if o.side is Side.SELL), _ZERO)
            price = self._order_price(orders[-1])
            if price is None:
                continue
            mult = self._resolve(self._rules_of(name)).multiplier
            worst = max(abs(held + buys), abs(held - sells))
            total += max(worst - abs(held), _ZERO) * price * mult
        return total

    def _price(self, request: OrderRequest) -> Decimal | None:
        if request.price is not None:
            return request.price
        trigger = self._trigger(request)
        if trigger is not None:
            return trigger
        return self._cache.price(request.instrument)

    def _limits(self, request: OrderRequest, rules: MarketRules) -> str | None:
        cfg = self.config
        mult = rules.multiplier
        needs_price = (
            cfg.max_order_notional is not None
            or cfg.max_position_notional is not None
            or cfg.max_gross_exposure is not None
            or cfg.max_leverage is not None
            or cfg.require_buying_power
        )
        price = self._price(request) if needs_price else None
        if needs_price and price is None:
            return f"no price available for {request.instrument} to evaluate risk limits"
        notional = None if price is None else request.quantity * price * mult
        if cfg.max_order_notional is not None and notional > cfg.max_order_notional:  # type: ignore[operator]
            return f"order notional {notional} exceeds max_order_notional {cfg.max_order_notional}"
        if self._reducing(request):
            return self._rate_limit()
        if cfg.max_margin_ratio is not None:
            ratio = self.margin_ratio()
            if ratio is not None and ratio >= cfg.max_margin_ratio:
                return (
                    f"margin used is {ratio:.4f} of equity, at or above "
                    f"max_margin_ratio {cfg.max_margin_ratio}"
                )
        per = cfg.max_position_by_instrument
        max_position = cfg.max_position
        if per is not None and request.instrument in per:
            max_position = per[request.instrument]
        if max_position is not None or cfg.max_position_notional is not None:
            if self._oms.hedging:  # gross: both legs count, whatever the net
                held = sum(self._oms.legs(request.instrument), _ZERO)
                working = sum((o.remaining for o in self._others(request)), _ZERO)
                base = held + working
                projected = base + request.quantity
            else:
                _, base, projected = self._worst_case(request)
            # an order that does not grow the projected position only reduces risk: it stays
            # allowed while the book is already above a (lowered) limit
            if abs(projected) > abs(base):
                if max_position is not None and abs(projected) > max_position:
                    return f"projected position {projected} exceeds max_position {max_position}"
                if cfg.max_position_notional is not None:
                    value = abs(projected) * price * mult  # type: ignore[operator]
                    if value > cfg.max_position_notional:
                        return (
                            f"projected position notional {value} exceeds "
                            f"max_position_notional {cfg.max_position_notional}"
                        )
        if cfg.max_gross_exposure is not None or cfg.max_leverage is not None:
            if self._oms.hedging:  # an order that is not reduce-only always adds gross exposure
                growth = request.quantity * price * mult  # type: ignore[operator]
                for o in self._others(request, everywhere=True):  # working orders add gross too
                    pending_price = self._order_price(o)
                    if pending_price is not None:
                        growth += (
                            o.remaining
                            * pending_price
                            * self._resolve(self._rules_of(o.instrument)).multiplier
                        )
                hidden = _ZERO  # notional held on both sides, which the net exposure hides
                for name in self._oms.hedged_instruments():
                    mark = self._accounting.mark_of(name)
                    if mark is not None:
                        both = 2 * min(self._oms.legs(name))
                        hidden += both * mark * self._resolve(self._rules_of(name)).multiplier
                gross = self._accounting.gross_exposure + hidden + growth
            else:
                held, _, projected = self._worst_case(request)
                added = max(abs(projected) - abs(held), _ZERO)
                growth = added * price * mult  # type: ignore[operator]
                gross = self._accounting.gross_exposure + growth + self._pending_growth(request)
            if cfg.max_gross_exposure is not None and gross > cfg.max_gross_exposure:
                return (
                    f"gross exposure {gross} would exceed "
                    f"max_gross_exposure {cfg.max_gross_exposure}"
                )
            if cfg.max_leverage is not None:
                equity = self._accounting.equity
                if equity <= 0:
                    return f"equity {equity} is not positive; no new exposure"
                if gross / equity > cfg.max_leverage:
                    return (
                        f"leverage {gross / equity:.4f} (gross {gross} / equity {equity}) "
                        f"would exceed max_leverage {cfg.max_leverage}"
                    )
        if cfg.require_buying_power and request.side is Side.BUY and rules.margin is None:
            cost = notional + rules.fees.fee(request.side, request.quantity, price, mult)  # type: ignore[operator,arg-type]
            for o in self._others(request, everywhere=True):  # cash already promised to buys
                other_rules = self._resolve(self._rules_of(o.instrument))
                pending_price = self._order_price(o)
                if o.side is Side.BUY and other_rules.margin is None and pending_price is not None:
                    cost += o.remaining * pending_price * other_rules.multiplier
                    cost += other_rules.fees.fee(
                        o.side, o.remaining, pending_price, other_rules.multiplier
                    )
            if cost > self._accounting.buying_power:
                return f"order cost {cost} exceeds buying power {self._accounting.buying_power}"
        reason = self._open_orders(request)
        if reason:
            return reason
        return self._rate_limit()

    def _open_orders(self, request: OrderRequest) -> str | None:
        cfg = self.config
        if cfg.max_open_orders is None and cfg.max_open_orders_per_instrument is None:
            return None
        working = [
            o for o in self._oms.open_orders() if o.client_order_id != request.client_order_id
        ]
        if cfg.max_open_orders is not None and len(working) >= cfg.max_open_orders:
            return f"{len(working)} open orders reach max_open_orders {cfg.max_open_orders}"
        cap = cfg.max_open_orders_per_instrument
        if cap is not None:
            same = sum(1 for o in working if o.instrument == request.instrument)
            if same >= cap:
                return f"{same} open {request.instrument} orders reach the per-instrument cap {cap}"
        return None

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
