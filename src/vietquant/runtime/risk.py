"""Pre-trade risk: every order passes here before any venue sees it.

:meth:`RiskEngine.check` returns ``None`` (accept) or the reason for the first failed rule; the
runtime turns a reason into an ``OrderEvent(REJECTED, reason=...)`` plus a ``LogEvent``.  Rules
in order:

1. kill switch armed; 1a. a market order where the venue has none
(:attr:`RiskEngine.venue_market_orders`), a time in force the venue does not take for an order
that can rest (:attr:`RiskEngine.venue_tifs`), a post-only order it cannot work as one
(:attr:`RiskEngine.venue_post_only`), a conditional order type or a contingency link (OCO / OUO /
OTO) the venue does not keep itself (:attr:`RiskEngine.venue_holds`: a broker that does not take
it; a broker venue emulates nothing); on a venue that does not enforce reduce-only itself
(:attr:`RiskEngine.native_reduce_only`), a reduce-only order larger than the opposite ledger
position less the working reduce-only orders of its side; 1b. a protection lock (``protection``
hook) blocks the entry; 2. daily loss limit reached (reduce-only orders pass); 3. order
well-formed and its type allowed
by the market; 4. market rules (lot, tick, order cap, the daily price band in force:
:meth:`RiskEngine.price_band`, the floor/ceiling or reference of the instrument's latest status
with prices of the current venue-local trading date); 4b. ``price_collar_bps``: a limit /
trigger price within that many bps of the last price (else that band's reference), save the
limit of a reduce-only order at the far end of today's band; 5. trading
session and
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

Reduce-only orders and contingent children skip 1b, 2 and 8 to 11: a limit meant for new risk
never holds back an order that can only shrink a position.  Limits that need a price
(notional, exposure) use the order price, else the cache's latest price; with no price the
order is rejected rather than waved through (a reduce-only order needs one only under
``max_order_notional``).  The kill switch state
lives here; the runtime's ``kill_switch()`` also cancels open orders.  The daily loss limit
compares equity with equity at the first check of the (``timezone``) day; with
``auto_kill_on_daily_loss`` a breach found by :meth:`on_account` arms the kill switch.  While a
position read from the broker at a start has no market mark yet (it is valued at its average
price until then), the day's profit is an estimate that leaves out the jump of each first mark
(:meth:`RiskEngine.await_marks`), and while such a position is on an instrument a strategy
trades (:attr:`RiskEngine.unpriced`) every order except a reduce-only one or an exit leg is
refused, naming the instruments without a price; that refusal does not count toward
``max_consecutive_rejects``.

``rules_of`` may return a :class:`~vietquant.markets.rulebook.Rulebook`: the version in force on
the venue-local date of the event clock is used (an order dated before the book's first version
is rejected, "no market rules"; on a date whose version is ``suspended`` and after which the book
never trades again (:func:`~vietquant.markets.rulebook.resumes_on` is ``None``), such as
``vn.hnx`` from 2026-12-24 when its shares moved to HOSE, every order is rejected with
:func:`~vietquant.markets.rulebook.halt_reason`, which names what to trade instead, and an exit
gets no room; a suspension that ends, such as a mover's 2026-12-24/25 on ``hnx_to_hose()``, is
left to the venue, where orders wait).  The position ledger's own settlement rules
(:class:`~vietquant.runtime.accounting.Accounting`) still come from its ``rules_of``.

A broker refuses what a simulated venue keeps waiting: a sell of shares not settled yet, a market
order outside continuous trading.  On such a venue (:attr:`RiskEngine.holds_exits` false)
:meth:`RiskEngine.exit_room` tells an exit how much it may send now, why not all of it and when
that changes, and :meth:`RiskEngine.opens_at` when the session next takes an order of a type,
without counting anything.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import Any, NamedTuple
from zoneinfo import ZoneInfo

from vietquant.adapters.base import OrderRequest
from vietquant.core.domain import NS_PER_SECOND, Side, from_ns, to_ns
from vietquant.markets.base import (
    CONDITIONAL_ORDER_TYPES,
    MarketRules,
    Phase,
    TradingCalendar,
)
from vietquant.markets.rulebook import Rulebook, halt_on, resumes_on, rules_on
from vietquant.runtime.accounting import Accounting
from vietquant.runtime.cache import Cache
from vietquant.runtime.events import (
    AccountEvent,
    InstrumentStatus,
    StatusEvent,
    split_instrument,
)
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
_CONTINUOUS = frozenset({Phase.CONTINUOUS})
_DAY_NS = 86_400 * 1_000_000_000
#: A market order is worth at most this share of a per-order notional cap at the last price: a
#: broker's own check values it with slippage.
CAP_SHARE = Decimal("0.9")
# phases a resting limit order can be placed in (a post-close session takes only its own type)
_TAKES_ORDERS = frozenset(Phase) - {Phase.CLOSED, Phase.BREAK, Phase.POST_CLOSE}
#: instrument statuses in which the book does not match continuously: a market order waits
_CALL_STATES = frozenset({InstrumentStatus.AUCTION, InstrumentStatus.PRE_OPEN})
#: instrument statuses in which nothing trades: an exit waits while one of today says so
_STOPPED_STATES = frozenset({InstrumentStatus.HALTED, InstrumentStatus.CLOSED})
#: how soon :meth:`RiskEngine.opens_at` looks again while a call auction the venue announced
#: runs (its end is not announced in advance; a status of continuous trading ends it at once)
_RECHECK_NS = 60 * NS_PER_SECOND
#: how long into a continuous session the calendar alone still believes the venue's word of an
#: auction, break or close (an overrun); after it the message that ended it is taken as lost
_OVERRUN = timedelta(minutes=10)
#: what the ``detail`` of a venue status says of an instrument that has no continuous trading
#: (a restricted share: periodic call auctions only); the DNSE adapter writes it
AUCTIONS_ONLY = "call auctions only"
#: what the ``detail`` of a halt says when the adapter kept it through a reconnect, in whose gap
#: the message that ended it can be lost: a print after it ends it
KEPT_THROUGH_RECONNECT = "kept through a reconnect"
#: the same of a halt of a whole exchange (SSI's flag is per board): a print of any share of the
#: exchange after it ends it
EXCHANGE_HALT_KEPT = f"exchange halt {KEPT_THROUGH_RECONNECT}"


class _Waiting(str):
    """A refusal while the node waits for market prices: nothing is wrong with the order, so it
    does not count toward ``max_consecutive_rejects``."""

    __slots__ = ()


class ExitRoom(NamedTuple):
    """What :meth:`RiskEngine.exit_room` allows an exit: ``quantity`` may go out now, ``held``
    is the position it closes, ``reason`` says why not all of it, ``ready_ns`` when that wait
    ends (``None``: not known) and ``level`` how loud a wait is (``"error"`` when nothing may
    go out: the kill switch, a node that shuts down; else ``"warning"``)."""

    quantity: Decimal
    held: Decimal
    reason: str = ""
    ready_ns: int | None = None
    level: str = "warning"


def _venue_enforces(_instrument: str) -> bool:
    """Default of :attr:`RiskEngine.native_reduce_only`: the venue enforces reduce-only."""
    return True


def _venue_keeps(_instrument: str, _kind: str) -> bool:
    """Default of :attr:`RiskEngine.venue_holds`: the venue keeps every conditional order and
    contingency link (a simulated venue emulates what the market lacks)."""
    return True


def _venue_waits(_instrument: str) -> bool:
    """Default of :attr:`RiskEngine.holds_exits`: the venue keeps an exit it cannot fill yet."""
    return True


def _every_tif(_instrument: str) -> tuple[str, ...]:
    """Default of :attr:`RiskEngine.venue_tifs`: the venue takes every time in force."""
    return ()


def _venue_posts(_instrument: str) -> bool:
    """Default of :attr:`RiskEngine.venue_post_only`: the venue works post-only orders."""
    return True


def _venue_markets(_instrument: str) -> bool:
    """Default of :attr:`RiskEngine.venue_market_orders`: the venue takes market orders."""
    return True


def _next_start(calendar: Any, now: datetime, phases: frozenset[Phase]) -> int | None:
    """The first instant at or after ``now`` (aware) at which a session of one of ``phases``
    is in force on ``calendar``, in ns; ``None`` when none starts within two weeks."""
    local = now.astimezone(calendar.tz)
    day = local.date()
    for _ in range(15):
        for session in calendar.sessions(day):
            start = datetime.combine(day, session.start, tzinfo=calendar.tz)
            end = session.ends_at(day, calendar.tz)
            if session.phase in phases and end > local:
                return to_ns(max(start, local))
        day += timedelta(days=1)
    return None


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
        #: Whether the venue that takes an instrument enforces reduce-only itself (refuses to
        #: let a reduce-only order grow or flip the position).  Simulated venues do; a node
        #: installs its brokers' ``ProviderInfo.reduce_only``.
        self.native_reduce_only: Callable[[str], bool] = _venue_enforces
        #: Whether the venue that takes an instrument keeps a conditional order type (``"STOP"``,
        #: ``"MIT"``, ...) or a contingency link (``"OCO"``, ``"OUO"``, ``"OTO"``) until it acts.
        #: Simulated venues do (they emulate what the market lacks); a node installs its brokers'
        #: ``ProviderInfo.conditional_orders``.
        self.venue_holds: Callable[[str, str], bool] = _venue_keeps
        #: Whether the venue that takes an instrument keeps an exit it cannot fill yet (shares
        #: not settled, a session that takes no market orders) instead of refusing it.
        #: Simulated venues do; a node sets it false for the instruments its brokers serve, and
        #: :meth:`exit_room` then tells what an exit may send now.
        self.holds_exits: Callable[[str], bool] = _venue_waits
        #: The times in force the venue that takes an instrument accepts (empty: every one).
        #: A node installs its brokers' ``ProviderInfo.time_in_force``.
        self.venue_tifs: Callable[[str], tuple[str, ...]] = _every_tif
        #: Whether the venue that takes an instrument works post-only orders.  Simulated venues
        #: do; a node installs its brokers' ``ProviderInfo.post_only``.
        self.venue_post_only: Callable[[str], bool] = _venue_posts
        #: Whether the venue that takes an instrument takes market orders for it.  Simulated
        #: venues do; a node installs its brokers' ``ProviderInfo.limit_only`` venues.
        self.venue_market_orders: Callable[[str], bool] = _venue_markets
        #: The instruments of positions read from the broker that have no market mark yet, valued
        #: at their average price (see :meth:`await_marks`); while it is not empty the day's
        #: profit is an estimate that leaves out the jump of each first mark.
        self.unmarked: set[str] = set()
        #: The part of :attr:`unmarked` a strategy trades: while it is not empty, a daily loss
        #: limit refuses every order that is not reduce-only or an exit leg.
        self.unpriced: set[str] = set()
        self._first_marks = _ZERO  # equity the first marks of unmarked positions added
        self._anchor = _ZERO  # restored last equity minus the ledger's equity at the start
        self._anchored = False  # the estimate continues a restored window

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

    def await_marks(self, seeded: Iterable[str], traded: Iterable[str]) -> None:
        """Start the daily-loss estimate: ``seeded`` names the positions read from the broker
        (valued at their average price), ``traded`` the instruments strategies trade.

        Until each seeded position has its first market mark (:meth:`first_mark`), the day's
        profit is the change of the ledger's equity since now without the jump of each first
        mark, on top of the profit of a restored window (:meth:`restore_daily`): a loss on a
        priced position counts, a first mark never does.  Seeded positions on ``traded``
        instruments hold entries back meanwhile (:attr:`unpriced`)."""
        self.unmarked = set(seeded)
        traded = set(traded)
        self.unpriced = {i for i in self.unmarked if i in traded}
        self._first_marks = _ZERO
        self._anchored = self._last_equity is not None
        if self._last_equity is not None:
            self._anchor = self._last_equity - self._accounting.equity
        else:
            self._anchor = _ZERO

    def first_mark(self, instrument: str, jump: Decimal) -> None:
        """The seeded position of ``instrument`` got its first market mark, which moved the
        ledger's equity by ``jump``.  After the last one the day's profit is measured in full.
        A window that opened during the estimate without a restored one is then moved by the
        jumps, so the switch neither books them as profit or loss nor drops a loss the estimate
        saw.  A restored window keeps its baseline: what the market did while the node was
        down counts, as it does without the estimate."""
        self.unmarked.discard(instrument)
        self.unpriced.discard(instrument)
        self._first_marks += jump
        if self.unmarked or self._anchored or not isinstance(self._day, date):
            return
        self._day_start_equity += self._first_marks
        if self._last_equity is not None:
            self._last_equity += self._first_marks

    def daily_state(self) -> dict[str, str] | None:
        """The daily-loss window to keep across a restart: ``day`` (ISO date in ``timezone``),
        its baseline ``start_equity`` and the latest ``last_equity`` seen; ``None`` before the
        first check opened a window, and while an estimate that continues no restored window
        runs (its figures are at average prices, see :meth:`await_marks`)."""
        if not isinstance(self._day, date) or (self.unmarked and not self._anchored):
            return None
        last = self._last_equity if self._last_equity is not None else self._day_start_equity
        return {
            "day": self._day.isoformat(),
            "timezone": self.config.timezone,
            "start_equity": str(self._day_start_equity),
            "last_equity": str(last),
        }

    def restore_daily(self, state: Mapping[str, Any]) -> None:
        """Continue a window saved by :meth:`daily_state` before a restart.  On the same day the
        baseline stays, so a restart grants no fresh loss budget; on a later day the window opens
        from the last equity saved, so the loss between the sessions counts.  ``ValueError`` on
        a malformed state."""
        try:
            day = date.fromisoformat(str(state["day"]))
            start = Decimal(str(state["start_equity"]))
            last = Decimal(str(state.get("last_equity", state["start_equity"])))
        except (KeyError, ValueError, ArithmeticError) as exc:
            raise ValueError(f"daily-loss state is malformed: {exc!r}") from None
        if not (start.is_finite() and last.is_finite()):
            raise ValueError("daily-loss state equities must be finite")
        self._day = day
        self._day_second = -1
        self._day_start_equity = start
        self._last_equity = last

    def _roll_day(self) -> Decimal:
        """Start a new daily-loss window on the first call of a new (``timezone``) day and
        return the equity now.  Its baseline is the equity seen at the last call of the previous
        day, so a gap between the sessions counts as that day's loss instead of being absorbed
        by the first mark.  A zone's offset is whole seconds, so the date is computed once per
        clock second.  While positions wait for their first mark the equity is the estimate's
        (see :meth:`await_marks`)."""
        now = self._now()
        equity = self._accounting.equity
        if self.unmarked:
            equity += self._anchor - self._first_marks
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
        elif not isinstance(reason, _Waiting):  # nothing is wrong with the order itself
            self._consecutive_rejects += 1
            cap = self.config.max_consecutive_rejects
            if cap is not None and self._consecutive_rejects >= cap and not self.killed:
                self.kill(
                    f"{self._consecutive_rejects} consecutive risk rejections",
                    Code.CONSECUTIVE_REJECTS,
                )
        return reason

    def exit_room(
        self,
        instrument: str,
        side: Side,
        quantity: Decimal,
        order_type: str,
        replacing: str = "",
        price: Decimal | None = None,
    ) -> ExitRoom | None:
        """How much of an exit (``quantity`` to ``side``, closing a position) can go out now
        in one order, and why not all of it; ``None`` on a venue that keeps such an exit itself
        (:attr:`holds_exits`).  A pure check: it counts no rejection and no order.

        ``held`` is the position the exit closes (the opposite leg under hedging); the room
        never exceeds it.  Nothing goes while the kill switch is armed.  A market-type exit
        waits for continuous trading and any other exit for a session that takes orders, by the
        venue calendar; nothing goes while the venue's latest status of the instrument, dated
        today, says it is halted (``level`` ``"error"``) or closed.  Where the broker takes no
        market order (:attr:`venue_market_orders`) a market exit goes as a limit at the far end
        of today's band (:meth:`band_edge`): it waits for a session that takes orders, and while
        that band is not known.  Nothing goes while
        ``max_orders_per_second`` orders went out in the last second (``ready_ns``: when the
        oldest leaves the window).  A sell of a long position under T+n settlement waits for its
        shares, less what the instrument's other working sells claim (``replacing``: the client
        order id of an exit being resized, whose own size is no claim).

        One order carries at most the venue's ``max_order_quantity`` and what is worth at most
        ``max_order_notional`` at the price the risk check values it: ``price`` (the limit, else
        the trigger, of the exit), the band edge for a market exit sent at the band, else the
        last price.  That size is rounded down to the lot; the caller sends the rest once the
        order fills.  When not one lot fits, the room is zero (``level`` ``"error"``) and the
        reason names the ``max_order_notional`` it takes."""
        if self.holds_exits(instrument):
            return None
        sell = side is Side.SELL
        if self._oms.hedging:
            long, short = self._oms.legs(instrument)
            held = long if sell else short
        else:
            net = self._accounting.quantity(instrument)
            held = max(net if sell else -net, _ZERO)
        want = min(quantity, held)
        if self.killed:
            return ExitRoom(_ZERO, held, f"kill switch active: {self.kill_reason}", None, "error")
        try:
            source = self._rules_of(instrument)
            rules = self._resolve(source)
        except (KeyError, ValueError):
            return ExitRoom(want, held)  # the order is refused with the reason when it is sent
        halt = self._halt(instrument, source)
        if halt is not None:
            return ExitRoom(_ZERO, held, halt, None, "error")
        pause = self._suspension(instrument, source)
        if pause is not None:  # nothing reaches the venue before the share trades again
            return ExitRoom(_ZERO, held, *pause)
        # where the broker has no market order the exit goes as a day limit at the band's end
        at_band = order_type == "market" and not self.venue_market_orders(instrument)
        now_ns = self._now()
        closed = self._closed_for(rules, "limit" if at_band else order_type)
        if closed is not None:
            return ExitRoom(_ZERO, held, *closed)
        status = self._cache.status(instrument)  # no known end: a status that trades wakes it
        if status is not None and status.status in _STOPPED_STATES:
            tz = rules.calendar.tz
            moment = from_ns(status.ts_event).astimezone(tz)
            halted = status.status is InstrumentStatus.HALTED
            # as the session check: an earlier day's status, or a close that continuous trading
            # followed, leaves it to the calendar
            if moment.date() == from_ns(now_ns).astimezone(tz).date() and (
                not self._over(instrument, rules, status)
            ):
                detail = f" ({status.detail})" if status.detail else ""
                why = (
                    f"the venue reports {instrument} {status.status.value} since "
                    f"{moment:%H:%M}{detail}; nothing can be sent until it trades again"
                )
                return ExitRoom(_ZERO, held, why, None, "error" if halted else "warning")
        announced = self._announced(instrument, "limit" if at_band else order_type, rules, True)
        if announced is not None:  # no known end: the executor looks again after a while
            never = announced.startswith("there is no continuous trading")
            return ExitRoom(_ZERO, held, announced, None, "error" if never else "warning")
        if at_band:
            price = self._edge(instrument, side, rules)
            if price is None:
                why = (
                    f"the broker of {instrument} takes no market orders and today's price band "
                    f"of {instrument} is not known (no status with a floor, ceiling or reference)"
                )
                return ExitRoom(_ZERO, held, why)
        rate = self.config.max_orders_per_second
        if rate is not None:
            window = [t for t in self._sent if t > now_ns - NS_PER_SECOND]
            if len(window) >= rate:
                why = f"order rate limit {rate}/s reached"
                return ExitRoom(_ZERO, held, why, window[0] + NS_PER_SECOND)
        room, reason, ready = self._settled(instrument, rules, sell, want, held, replacing)
        if room <= 0:
            return ExitRoom(room, held, reason, ready)
        if price is None:
            price = self._cache.price(instrument)
        most = self._one_order(instrument, rules, price)
        if most is None or most.quantity >= room:
            return ExitRoom(room, held, reason, ready)
        return most._replace(held=held)

    def _one_order(
        self, instrument: str, rules: MarketRules, price: Decimal | None
    ) -> ExitRoom | None:
        """The most of ``instrument`` one order carries at ``price``, rounded down to the lot,
        under the venue's ``max_order_quantity`` and ``max_order_notional``, with the limit
        that sets it as the reason (``held`` left zero); ``None`` without either limit."""
        lot = rules.lot_size
        most = rules.max_order_quantity
        why = f"the venue takes at most {most} {instrument} per order, the rest once it fills"
        cap = self.config.max_order_notional
        if cap is None:
            return None if most is None else ExitRoom((most // lot) * lot, _ZERO, why)
        if price is None:
            why = f"no price for {instrument} to size the exit under max_order_notional {cap}"
            return ExitRoom(_ZERO, _ZERO, why)
        unit = price * rules.multiplier
        fit = (cap / unit // lot) * lot
        if most is not None and most < fit:
            return ExitRoom((most // lot) * lot, _ZERO, why)
        if fit <= 0:
            why = (
                f"max_order_notional {cap} is below one lot of {instrument}: {lot} at {price} is "
                f"worth {lot * unit}; raise max_order_notional to at least {lot * unit}"
            )
            return ExitRoom(_ZERO, _ZERO, why, None, "error")
        why = (
            f"max_order_notional {cap}: {fit} {instrument} per order at {price}, the rest once "
            "it fills"
        )
        return ExitRoom(fit, _ZERO, why)

    def order_cap(self, instrument: str, price: Decimal | None = None) -> Decimal | None:
        """The most of ``instrument`` one new order may carry, not rounded to its lot: the
        venue's ``max_order_quantity`` and what is worth ``max_order_notional`` at the order's
        limit ``price``.  A market order (no ``price``) counts ``CAP_SHARE`` of that at the last
        price, or one lot where that share is less than one lot and one lot fits the whole cap.
        ``None`` where neither limit applies or no price is known."""
        rules = self._resolve(self._rules_of(instrument))
        caps = [] if rules.max_order_quantity is None else [rules.max_order_quantity]
        notional = self.config.max_order_notional
        at = price or self._cache.price(instrument)
        if notional is not None and at:
            fit = notional / (at * rules.multiplier)
            if price is None:
                share = fit * CAP_SHARE
                fit = rules.lot_size if share < rules.lot_size <= fit else share
            caps.append(fit)
        return min(caps) if caps else None

    def _settled(
        self,
        instrument: str,
        rules: MarketRules,
        sell: bool,
        want: Decimal,
        held: Decimal,
        replacing: str,
    ) -> tuple[Decimal, str, int | None]:
        """``(room, reason, ready_ns)`` of an exit of ``want`` under T+n settlement: a sell of a
        long position waits for its shares, less what the instrument's other working sells
        claim (all of ``want`` on a venue without settlement or that sells unsettled shares)."""
        if not sell or rules.settlement_days <= 0 or rules.sell_unsettled:
            return want, "", None
        now_ns = self._now()
        pos = self._accounting._positions.get(instrument)
        lots = () if pos is None else pos.lots
        unsettled = sum((lot[1] for lot in lots if lot[0] > now_ns), _ZERO)
        claimed = sum(
            (
                o.remaining
                for o in self._oms.open_orders(instrument)
                if o.side is Side.SELL and o.client_order_id != replacing
            ),
            _ZERO,
        )
        room = max(min(want, held - unsettled - claimed), _ZERO)
        if room >= want:
            return want, "", None
        ready = min((lot[0] for lot in lots if lot[0] > now_ns), default=None)
        parts = []
        if ready is not None:
            day = f"{from_ns(ready).astimezone(rules.calendar.tz):%Y-%m-%d %H:%M}"
            first = sum((lot[1] for lot in lots if lot[0] == ready), _ZERO)
            when = f"settle at {day} (T+{rules.settlement_days})"
            if first == unsettled:
                parts.append(f"{unsettled} {when}")
            else:
                parts.append(f"{unsettled} not settled, {first} {when}")
        if claimed:
            parts.append(f"working sells claim {claimed}")
        reason = f"{room} of {want} {instrument} can be sold now: " + ", ".join(parts)
        return room, reason, ready

    def opens_at(self, instrument: str, order_type: str) -> int | None:
        """When the venue next takes an ``order_type`` order for ``instrument`` (ns), if the
        calendar phase takes none now: a market-type order needs continuous trading, any other a
        session that takes orders.  ``None`` when it takes one now, on a venue that keeps such
        an order itself (:attr:`holds_exits`), and without market rules (the order is then
        refused with the reason when it is sent).  Without a session in the next two weeks it
        answers a day from now.  A pure check, like :meth:`exit_room`."""
        if self.holds_exits(instrument):
            return None
        try:
            source = self._rules_of(instrument)
            rules = self._resolve(source)
        except (KeyError, ValueError):
            return None
        pause = self._suspension(instrument, source)
        if pause is not None:
            return pause[1]
        if order_type == "market" and not self.venue_market_orders(instrument):
            order_type = "limit"  # sent as a limit at the band, in any session taking orders
        closed = self._closed_for(rules, order_type)
        if closed is not None:
            return closed[1] or self._now() + _DAY_NS
        if self._announced(instrument, order_type, rules) is not None:
            return self._now() + _RECHECK_NS
        return None

    def _announced(
        self, instrument: str, order_type: str, rules: MarketRules, exit: bool = False
    ) -> str | None:
        """Why a market-type order waits although the calendar says the book trades: the
        venue's latest status of ``instrument`` today says a call auction or a pre-open runs
        (a session moved by the venue), since the status's time.  The status may have missed
        its end: it holds nothing once continuous trading was seen after it
        (:meth:`_over`).  A status whose detail says
        :data:`AUCTIONS_ONLY` (a restricted share) never ends in continuous trading: the reason
        says so in plain words, for an ``exit`` that it must go as a limit order in the next
        auction.  ``None`` for any other order, without such a status, or with one of an
        earlier day: the calendar decides then."""
        if order_type not in _MARKETABLE:
            return None
        status = self._cache.status(instrument)
        if status is None or status.status not in _CALL_STATES:
            return None
        tz = rules.calendar.tz
        moment = from_ns(status.ts_event).astimezone(tz)
        if moment.date() != from_ns(self._now()).astimezone(tz).date():
            return None
        restricted = AUCTIONS_ONLY in status.detail
        if not restricted and self._over(instrument, rules, status):
            return None
        said = f"{status.status.value}{': ' + status.detail if status.detail else ''}"
        if restricted:
            what = (
                "this close cannot be sent as a market order; close it with a limit order in "
                "the next auction"
                if exit
                else "a market order cannot be sent; use a limit order in the next auction"
            )
            return (
                f"there is no continuous trading for {instrument} (venue status since "
                f"{moment:%H:%M}: {said}): {what}"
            )
        return (
            f"the venue announced a call auction for {instrument} since {moment:%H:%M} ({said}); "
            "market orders wait for continuous trading"
        )

    def _over(self, instrument: str, rules: MarketRules, status: StatusEvent) -> bool:
        """Whether what the venue said today is over without a later word.  A halt the adapter
        heard all along never is; one it kept through a reconnect
        (:data:`KEPT_THROUGH_RECONNECT`) ends with a print of the main order book in continuous
        trading after it (:meth:`Cache.prints`), of the instrument or, for a halt of the
        exchange (:data:`EXCHANGE_HALT_KEPT`), of any of its shares.  An auction, a break or a
        close ends with such a print, or by the calendar (:meth:`_trading_since`)."""
        halted = status.status is InstrumentStatus.HALTED
        if halted and KEPT_THROUGH_RECONNECT not in status.detail:
            return False
        of = instrument
        if halted and EXCHANGE_HALT_KEPT in status.detail:
            of = f"{split_instrument(instrument)[0]}:"
        calendar = rules.calendar
        if any(
            calendar.book_matches_at(from_ns(stamp))
            for stamp in self._cache.prints(of, status.ts_event)
        ):
            return True
        return not halted and self._trading_since(instrument, calendar, status)

    def _trading_since(
        self, instrument: str, calendar: TradingCalendar, status: StatusEvent
    ) -> bool:
        """Whether a continuous session of the calendar began after ``status`` today and
        :data:`_OVERRUN` ago, and the exchange has sent market data in it (of any instrument):
        the calendar alone does not show that the venue opened.  Quotes and book changes move
        during an auction, so for an auction only a trade or a bar with volume counts."""
        made = from_ns(status.ts_event).astimezone(calendar.tz)
        now = from_ns(self._now()).astimezone(calendar.tz)
        for session in calendar.sessions(now.date()):
            start = datetime.combine(now.date(), session.start, calendar.tz)
            if (
                (session.phase is Phase.CONTINUOUS or session.book_matches)
                and made < start
                and start + _OVERRUN <= now
            ):
                return self._cache.venue_data_since(
                    split_instrument(instrument)[0],
                    to_ns(start),
                    quotes=status.status is not InstrumentStatus.AUCTION,
                )
        return False

    def _closed_for(self, rules: MarketRules, order_type: str) -> tuple[str, int | None] | None:
        """``(reason, next start in ns)`` when the calendar phase now takes no ``order_type``
        order, else ``None``."""
        now = from_ns(self._now())
        marketable = order_type in _MARKETABLE
        phase = rules.calendar.phase_at(now)
        if rules.calendar.book_matches_at(now) if marketable else phase in _TAKES_ORDERS:
            return None
        what = "market orders" if marketable else "orders"
        ready = _next_start(rules.calendar, now, _CONTINUOUS if marketable else _TAKES_ORDERS)
        return f"{rules.id} takes no {what} now ({phase.value})", ready

    def _check(self, request: OrderRequest) -> str | None:
        cfg = self.config
        if self.killed:
            return f"kill switch active: {self.kill_reason}"
        reason = self._unheld(request) or self._unenforced_reduce_only(request)
        if reason:
            return reason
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
        if cfg.daily_loss_limit is not None and not self._reducing(request):
            if self.daily_pnl() <= -cfg.daily_loss_limit:
                return f"daily loss limit {cfg.daily_loss_limit} reached"
            if self.unpriced:
                return _Waiting(
                    f"daily loss limit {cfg.daily_loss_limit} cannot be checked yet: no market "
                    f"price for {', '.join(sorted(self.unpriced))} (positions read from the "
                    "broker); only reduce-only orders and exit legs pass until one arrives"
                )
        try:
            source = self._rules_of(request.instrument)
            rules = self._resolve(source)
        except (KeyError, ValueError) as exc:
            return f"no market rules for {request.instrument}: {exc}"
        reason = self._halt(request.instrument, source)
        if reason:
            return reason
        pause = self._suspension(request.instrument, source)
        if pause is not None:  # it ends: nothing is wrong with the order itself
            return _Waiting(pause[0])
        reason = self._well_formed(request, rules)
        if reason:
            return reason
        status = self._cache.status(request.instrument)
        band = self._band(request.instrument, rules)
        reason = self._market_rules(request, rules, band)
        if reason:
            return reason
        reason = self._collar(request, band, rules)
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

    def _halt(self, instrument: str, source: MarketRules | Rulebook) -> str | None:
        """Why no order on ``instrument`` is accepted today: the refusal of a suspended rulebook
        version in force on the event clock's venue date when the book never trades again
        (``None`` for plain rules and for a suspension that ends)."""
        if not isinstance(source, Rulebook):
            return None
        day = from_ns(self._now()).astimezone(source.latest.rules.calendar.tz).date()
        if resumes_on(source, day) is not None:
            return None
        return f"{instrument}: {halt_on(source, day)}"

    def _suspension(
        self, instrument: str, source: MarketRules | Rulebook
    ) -> tuple[str, int] | None:
        """``(reason, start of the first session after)`` while a suspension that ends is in
        force and the venue does not hold orders until then itself (:attr:`holds_exits`), as for
        a mover's last HNX days before HOSE; ``None`` otherwise."""
        if not isinstance(source, Rulebook) or self.holds_exits(instrument):
            return None
        day = from_ns(self._now()).astimezone(source.latest.rules.calendar.tz).date()
        back = resumes_on(source, day)
        if back is None or back == day:
            return None
        calendar = source.at(back).rules.calendar
        first = back if calendar.is_trading_day(back) else calendar.next_trading_day(back)
        start = datetime.combine(first, calendar.sessions(first)[0].start, calendar.tz)
        why = f"{instrument}: {halt_on(source, day)}; it trades again from {first:%Y-%m-%d}"
        return why, to_ns(start)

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

    def price_band(self, instrument: str) -> StatusEvent | None:
        """The status that sets the price band in force now for ``instrument``: its latest
        status that carried a reference, floor or ceiling price (a session flag or an auction
        status carries none and changes nothing here), if dated on the current venue-local
        trading date.  ``None`` without one: a band of an earlier day is no band."""
        try:
            rules = self._resolve(self._rules_of(instrument))
        except (KeyError, ValueError):
            return None
        return self._band(instrument, rules)

    def _band(self, instrument: str, rules: MarketRules) -> StatusEvent | None:
        status = self._cache.band(instrument)
        if status is None:
            return None
        tz = rules.calendar.tz
        today = from_ns(self._now()).astimezone(tz).date()
        return status if from_ns(status.ts_event).astimezone(tz).date() == today else None

    def band_edge(self, instrument: str, side: Side) -> Decimal | None:
        """The far end of the band in force (:meth:`price_band`) for an order to ``side``: the
        floor for a sell, the ceiling for a buy, else that end of the market rules' band around
        the status's reference (the venue's own reference price: the previous average on
        UPCoM).  ``None`` when today's band is not known."""
        try:
            rules = self._resolve(self._rules_of(instrument))
        except (KeyError, ValueError):
            return None
        return self._edge(instrument, side, rules)

    def _edge(self, instrument: str, side: Side, rules: MarketRules) -> Decimal | None:
        band = self._band(instrument, rules)
        if band is None:
            return None
        sell = side is Side.SELL
        edge = band.floor if sell else band.ceiling
        if edge is None and band.reference is not None:
            limits = rules.limits(band.reference)
            if limits is not None:
                edge = limits[0] if sell else limits[1]
        return edge

    def _market_rules(
        self, request: OrderRequest, rules: MarketRules, band: StatusEvent | None
    ) -> str | None:
        reference = None
        if band is not None:
            if request.price is not None and band.floor is not None:
                if request.price < band.floor:
                    return f"price {request.price} is below the floor {band.floor}"
            if request.price is not None and band.ceiling is not None:
                if request.price > band.ceiling:
                    return f"price {request.price} is above the ceiling {band.ceiling}"
            if band.floor is None and band.ceiling is None:
                reference = band.reference
        # a negotiated price steps in 1 VND and needs no lot: the venue checks its size and band
        reason = (
            None
            if request.order_type == "NEGOTIATED"
            else rules.check_order(request.side, request.quantity, request.price, reference)
        )
        trigger = self._trigger(request)
        if reason is None and trigger is not None:
            if band is not None and band.floor is not None and trigger < band.floor:
                return f"trigger price {trigger} is below the floor {band.floor}"
            if band is not None and band.ceiling is not None and trigger > band.ceiling:
                return f"trigger price {trigger} is above the ceiling {band.ceiling}"
            why = rules.check_order(request.side, request.quantity, trigger, reference)
            if why:
                return f"trigger {why}"
        return reason

    def _collar(
        self, request: OrderRequest, band: StatusEvent | None, rules: MarketRules
    ) -> str | None:
        """``price_collar_bps``: limit and trigger prices must be near the last price, else the
        reference of the band in force.  The limit price of a reduce-only order (or exit leg)
        at the far end of today's band (:meth:`band_edge`) is exempt: that is where an exit
        goes on a venue that takes no market order."""
        bps = self.config.price_collar_bps
        if bps is None:
            return None
        trigger = self._trigger(request)
        limit = request.price
        if (
            limit is not None
            and self._reducing(request)
            and limit == self._edge(request.instrument, request.side, rules)
        ):
            limit = None
        if limit is None and trigger is None:
            return None
        ref = self._cache.price(request.instrument)
        if ref is None and band is not None:
            ref = band.reference
        if ref is None:
            return f"no reference price for {request.instrument} to apply the price collar"
        room = ref * bps / 10_000
        for label, price in (("price", limit), ("trigger price", trigger)):
            if price is not None and abs(price - ref) > room:
                return f"{label} {price} is more than {bps} bps from the reference {ref}"
        return None

    @staticmethod
    def _trigger(request: OrderRequest) -> Decimal | None:
        spec = _spec(request)
        return None if spec is None else spec.trigger_price

    def _session(self, request: OrderRequest, rules: MarketRules, status: Any) -> str | None:
        now = from_ns(self._now())
        if (
            status is not None
            and status.status in (InstrumentStatus.HALTED, InstrumentStatus.CLOSED)
            # a status of an earlier day says nothing about today
            and from_ns(status.ts_event).astimezone(rules.calendar.tz).date()
            == now.astimezone(rules.calendar.tz).date()
            and not self._over(request.instrument, rules, status)
        ):
            return f"{request.instrument} is {status.status.value}"
        phase = rules.calendar.phase_at(now)
        kind = request.order_type
        if phase in (Phase.CLOSED, Phase.BREAK):
            return f"{rules.id} is {phase.value}; no orders accepted"
        if kind == "ATO" and phase not in _AUCTION_OPEN:
            return f"ATO orders are only accepted in the opening session (now {phase.value})"
        if kind == "ATC" and phase not in _AUCTION_CLOSE:
            return f"ATC orders are only accepted in the closing auction (now {phase.value})"
        if kind == "PLO" and phase is not Phase.POST_CLOSE:
            return f"PLO orders are only accepted in the post-close session (now {phase.value})"
        if kind in _MARKETABLE and not rules.calendar.book_matches_at(now):
            return f"market orders need continuous trading (now {phase.value})"
        return self._announced(request.instrument, kind, rules)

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

        Bar-fed instruments trade from the next bar (the bar engine's rule), and a daily bar
        covers the whole trading day, so a lot counts as settled when it is released during the
        next trading day, including a release at a time of day (13:00 for Vietnamese stocks);
        the venue's bar clock then decides whether an intraday bar comes before that time.
        Tick-fed instruments can fill at once and are judged now."""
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
        after = cal.next_trading_day(today) + timedelta(days=1)
        horizon = to_ns(datetime.combine(after, time(0), tzinfo=cal.tz))
        locked = sum((lot[1] for lot in pos.lots if lot[0] >= horizon), _ZERO)
        return pos.quantity - locked

    def _unheld(self, request: OrderRequest) -> str | None:
        """What the broker would refuse or not honour: a market order where it has none
        (:attr:`venue_market_orders`), a time in force it does not take for an order that can
        rest (:attr:`venue_tifs`), a post-only order it cannot send as one
        (:attr:`venue_post_only`), a conditional order type or a contingency link it does not
        keep itself (:attr:`venue_holds`): it would refuse the type, or work linked orders as
        unrelated ones."""
        kind = request.order_type
        instrument = request.instrument
        if kind == "market" and not self.venue_market_orders(instrument):
            return (
                f"market orders are not taken by the broker of {instrument}: send a limit order "
                "(an executor sends its market orders there as day limits at the day's floor or "
                "ceiling)"
            )
        tifs = self.venue_tifs(instrument)
        if tifs and kind not in _MARKETABLE and request.time_in_force not in tifs:
            return (
                f"time in force {request.time_in_force!r} is not taken by the broker of "
                f"{instrument}, which takes {', '.join(tifs)} only: use tif={tifs[0]!r}"
            )
        spec = _spec(request)
        if spec is not None and spec.post_only and not self.venue_post_only(instrument):
            return (
                f"post-only orders are not taken by the broker of {instrument}: send a plain "
                "limit order (an executor's entry='limit')"
            )
        if kind in CONDITIONAL_ORDER_TYPES and not self.venue_holds(instrument, kind):
            return (
                f"{kind} orders are not held by the broker of {instrument} and a broker venue "
                "does not emulate them: watch the price in the strategy and send a market or "
                "limit order when it crosses the level, or run the exit as an executor (it "
                "watches stop_loss, max_loss, trailing_delta and take_profit_order='market' "
                "itself)"
            )
        link = None if spec is None else spec.contingency
        if link is None:
            return None
        kinds = [link.kind.value.upper()]
        if link.parent_id is not None and kinds[0] != "OTO":
            kinds.append("OTO")
        missing = [k for k in kinds if not self.venue_holds(instrument, k)]
        if not missing:
            return None
        return (
            f"{' and '.join(missing)} links are not held by the broker of {instrument}, which "
            "would work linked orders as unrelated ones: send an exit once its entry has filled "
            "and cancel the other orders yourself when one fills, or run the exits as an executor"
        )

    def _unenforced_reduce_only(self, request: OrderRequest) -> str | None:
        """A reduce-only order skips the position and exposure limits.  On a venue that does
        not enforce reduce-only it is refused when it is larger than the opposite position the
        ledger holds less the working reduce-only orders of its side: that venue would open the
        opposite position with the rest."""
        spec = _spec(request)
        if spec is None or not spec.reduce_only or self.native_reduce_only(request.instrument):
            return None
        sell = request.side is Side.SELL
        if self._oms.hedging:
            long, short = self._oms.legs(request.instrument)
            opposite = long if sell else short
        else:
            held = self._accounting.quantity(request.instrument)
            opposite = max(held if sell else -held, _ZERO)
        others = [
            o
            for o in self._oms.open_orders(request.instrument)
            if o.client_order_id != request.client_order_id
            and o.side is request.side
            and o.spec is not None
            and o.spec.reduce_only
        ]
        working = sum((o.remaining for o in others), _ZERO)
        if request.quantity <= opposite - working:
            return None
        reason = (
            f"reduce-only {request.side.value} {request.quantity} exceeds the "
            f"{max(opposite - working, _ZERO)} of {request.instrument} it can close (opposite "
            f"position {opposite}, working reduce-only {working}) and the venue does not "
            "enforce reduce-only"
        )
        if not others:
            return reason
        ids = ", ".join(o.client_order_id for o in others)
        return f"{reason}: cancel {ids} first and send it once the venue confirms the cancel"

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
        # a reduce-only order meets only max_order_notional of the limits valued at a price
        needs_price = cfg.max_order_notional is not None or (
            not self._reducing(request)
            and (
                cfg.max_position_notional is not None
                or cfg.max_gross_exposure is not None
                or cfg.max_leverage is not None
                or cfg.require_buying_power
            )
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
