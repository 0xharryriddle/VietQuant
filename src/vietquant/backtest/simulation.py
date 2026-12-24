"""One backtest run: setup, the per-bar loop and the result."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, date, tzinfo
from decimal import Decimal
from typing import Any

from vietquant.backtest.account import BarAccount
from vietquant.backtest.account_events import AccountEvents
from vietquant.backtest.boards import (
    BoardRuntime,
    HedgeBook,
)
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.execution import (
    BarExecutionModel,
    MarketFees,
    TransientImpact,
    ZeroCost,
    on_ladder,
)
from vietquant.backtest.futures_lifecycle import RollSpec, futures_symbols
from vietquant.backtest.order_walk import OrderWalk
from vietquant.backtest.orders import (
    BarPolicy,
    BasketLink,
    ContingencyManager,
)
from vietquant.backtest.portfolio import Portfolio
from vietquant.backtest.result import BacktestResult, PositionEvent
from vietquant.backtest.simstate import Benchmark, DailyBars, InForce, Ticket
from vietquant.backtest.strategy import Context, Strategy
from vietquant.backtest.venue import SymbolClock, daily_timeline
from vietquant.core.domain import (
    Bar,
    Fill,
    Instrument,
    OrderStatus,
    from_ns,
)
from vietquant.data.bars import MarketData
from vietquant.data.corporate import (
    ActionType,
    CorporateAction,
    action_order,
)
from vietquant.data.sessions import (
    daily_bar_starts,
    daily_symbols,
    mixed_daily_clocks,
    off_calendar_daily,
)
from vietquant.data.universe import Listing, Universe
from vietquant.markets.base import MarketRules, TickLadder
from vietquant.markets.rulebook import (
    Rulebook,
    RulebookCoverageError,
    RulebookDateError,
    halt_on,
    latest_rules,
    resumes_on,
)

_ZERO = Decimal(0)


class Simulation(OrderWalk, AccountEvents):
    """One backtest run; also the order channel handed to the strategy context."""

    def __init__(
        self,
        data: MarketData,
        instruments: Mapping[str, Instrument],
        strategy: Strategy,
        config: BacktestConfig,
    ) -> None:
        self._data = data
        self._instruments = instruments
        self._strategy = strategy
        self._config = config
        timeline = data.timeline
        self._daily = daily_timeline(timeline)
        # in a run with intraday bars, the symbols whose own bars are daily (or coarser): when
        # each bar began and the trade date it holds (vietquant.data.sessions.daily_bar_starts)
        self._daily_bars: dict[str, DailyBars] = {}
        if not self._daily:  # daily series on two clocks would silently run as intraday bars
            mixed = mixed_daily_clocks(data)
            if mixed is not None:
                raise ValueError(mixed)
            calendars = {s: latest_rules(r).calendar for s, r in config.markets.items()}
            for symbol in sorted(daily_symbols(data, calendars)):
                stamps = [b.ts_ns for b in data.rows(symbol)]
                calendar = calendars.get(symbol)
                began, held = daily_bar_starts(stamps, calendar)
                self._daily_bars[symbol] = DailyBars(
                    stamps, began, dict(zip(stamps, held, strict=True)), calendar
                )
        self._clocks = self._build_clocks()
        cost = config.cost
        if cost is None:
            cost = (
                MarketFees(InForce(self._clocks, config.markets), ZeroCost())
                if config.markets
                else ZeroCost()
            )
        slip = config.slippage
        self._exchange = BarExecutionModel(
            cost,
            slip.fresh() if isinstance(slip, TransientImpact) else slip,
            config.max_participation,
            replace(config.fill),  # the queue policy keeps per-order state: one copy per run
            config.type_participation,
            config.slip_types,
            config.auction_bps,
            config.fill_zero_volume,
        )
        margined = (
            frozenset()
            if config.futures is None
            else futures_symbols(config.markets, config.futures)
        )
        self._portfolio = Portfolio(
            config.initial_cash, instruments, config.base_currency, margined
        )
        bench = (config.benchmark,) if config.benchmark else data.symbols
        self._benchmark = Benchmark(bench, config.initial_cash)
        self._ctx = None
        self.time_state: Any = None  # StrategyTime's TimeState, set in run() (Context reads it)
        # [symbol, rows, number of rows, cursor]: each symbol's cursor only ever moves forward
        self._walk = [[s, data.rows(s), len(data.rows(s)), 0] for s in data.symbols]
        self._bars: dict[str, Bar] = {}  # bars closing at the current timestamp
        self._ts = 0
        self._next_id = 1
        self._tickets: dict[int, Ticket] = {}
        self._ladders: dict[tuple[str, TickLadder, Decimal], Instrument] = {}
        self._pending: dict[int, Ticket] = {}
        self._policy = BarPolicy(config.intrabar, config.trail_update, config.stop_latency_bars)
        self._contingency: ContingencyManager[int] = ContingencyManager()
        self._linked = False  # any contingency link registered
        self._gtd: set[int] = set()
        self._trailing: dict[int, Ticket] = {}
        self._prio = 0
        self._groups = 0
        self._fills: list[Fill] = []
        self._records: dict[str, list[tuple[int, float]]] = {}
        self._ruined_at: int | None = None
        self._delist_at: dict[int, list[tuple[str, Listing]]] = {}
        self._delist_end: list[tuple[str, Listing]] = []
        self._joined: dict[str, date] = {}
        self._delist_warnings: list[str] = []
        self._plan_delistings()
        self._actions: dict[str, list[CorporateAction]] = {}
        for action in sorted(config.corporate_actions, key=action_order):
            self._actions.setdefault(action.symbol, []).append(action)
        self._acct: BarAccount | None = None
        # rights and cash dividends paid after the ex-date need the bar date every bar
        self._payments_possible = any(
            a.type is ActionType.RIGHTS or a.payment_date is not None
            for a in config.corporate_actions
        )
        self._tz_all = self._tz_of(None)
        self._today = date.min
        self._fprio = 0  # forced orders (margin_call) run before every other order
        # (action, rights shares or dividend amount, rights policy or "dividend") by payment date
        self._payments_due: list[tuple[CorporateAction, Decimal, str]] = []
        self._action_warnings: list[str] = []
        self._stale_references: set[str] = set()
        self._position_events: list[PositionEvent] = []
        self._futures_warnings: list[str] = []
        self._margin_state = "ok"
        self._roll_at: dict[int, list[RollSpec]] = {}
        self._boards = BoardRuntime(config.boards, self._exchange)
        self._hedge = HedgeBook() if config.oms == "hedging" else None
        self._baskets: dict[str, list[int]] = {}
        self._basket_links: dict[str, BasketLink] = {}
        for symbol, (quantity, cost_basis) in sorted(config.initial_positions.items()):
            self._portfolio.seed_position(symbol, quantity, cost_basis)
            if quantity:  # held from the first bar, opened at its cost (no cash moves)
                self._position_events.append(
                    PositionEvent(
                        data.timeline[0], "seed", symbol, symbol, _ZERO, quantity, cost_basis, _ZERO
                    )
                )
        if self._hedge is not None:
            for symbol, (quantity, cost_basis) in sorted(config.initial_positions.items()):
                self._hedge.seed(symbol, quantity, cost_basis)
        if (
            config.financing is not None
            or config.cash_settlement is not None
            or config.margin is not None
            or config.futures is not None
            or config.foreign is not None
            or config.cash_flows
        ):
            self._acct = BarAccount(
                config,
                self._portfolio,
                instruments,
                self._rules_of,
                margined,
            )
        if config.futures is not None:
            self._plan_rolls()

    def _build_clocks(self) -> dict[str, SymbolClock]:
        config = self._config
        symbols = set(config.markets) | {a.symbol for a in config.corporate_actions}
        universe = config.universe
        if universe is not None:
            symbols |= set(self._data.symbols)
        clocks: dict[str, SymbolClock] = {}
        book = config.statuses
        for symbol in sorted(symbols):
            source = config.markets.get(symbol)
            new_listing = None
            if universe is not None:
                new_listing = lambda day, s=symbol: universe.is_new_listing(s, day)  # noqa: E731
            statuses = None
            if book is not None and source is not None and book.spells(symbol):
                statuses = lambda day, s=symbol: book.status_on(s, day)  # noqa: E731
            daily = self._daily_bars.get(symbol)
            clocks[symbol] = SymbolClock(
                None if source is None else latest_rules(source),
                self._daily or daily is not None,
                book=source if isinstance(source, Rulebook) else None,
                new_listing=new_listing,
                statuses=statuses,
                held=None if daily is None else daily.held,
            )
        return clocks

    def _tz_of(self, symbol: str | None) -> tzinfo:
        """Venue timezone of ``symbol``'s rules; for no symbol the single common one, else UTC."""
        if symbol is not None:
            clock = self._clocks.get(symbol)
            return UTC if clock is None else clock.tz
        zones = {c.tz for c in self._clocks.values() if c.rules is not None}
        return zones.pop() if len(zones) == 1 else UTC

    def _local_date(self, ts_ns: int, tz: tzinfo) -> date:
        instant = ts_ns if self._daily else ts_ns - 1
        return from_ns(instant).astimezone(tz).date()

    def universe_at(self, ts_ns: int, symbol: str | None) -> tuple[Universe, date] | None:
        """``(universe, date)`` a context at ``ts_ns`` sees, or ``None`` without a universe."""
        universe = self._config.universe
        if universe is None:
            return None
        return universe, self._local_date(ts_ns, self._tz_of(symbol))

    def macro_provider(self) -> Any:
        """The configured macro feed (``BacktestConfig.macro``), or ``None``."""
        return self._config.macro

    def _rules_of(self, symbol: str) -> MarketRules | None:
        """Rules in force for ``symbol`` now (``None`` for an unruled symbol)."""
        clock = self._clocks.get(symbol)
        return None if clock is None else clock.rules

    def rules_in_force(self, symbol: str) -> MarketRules | None:
        """The rules the engine applies to ``symbol`` at the current bar: the rulebook version of
        the venue date and the stock status (``None`` for an unruled symbol).  Executors size and
        round with these, so they agree with the engine on the same bar."""
        return self._rules_of(symbol)

    def priced(self, symbol: str) -> Instrument:
        """``symbol`` on the tick ladder in force (``Context.priced``)."""
        return self._priced(self._instruments[symbol], self._clocks.get(symbol))

    def _priced(self, instrument: Instrument, clock: SymbolClock | None) -> Instrument:
        """``instrument`` as the fill models see it: for a ruled symbol, prices snap to the tick
        ladder in force (not to the flat ``Instrument.tick_size`` that sizes orders)."""
        rules = None if clock is None else clock.rules
        if rules is None:
            return instrument
        key = (instrument.symbol, rules.ticks, rules.lot_size)
        found = self._ladders.get(key)
        if found is None:
            found = self._ladders[key] = on_ladder(instrument, rules.ticks, rules.lot_size)
        return found

    # -- run -----------------------------------------------------------------------

    def run(
        self, timed: Callable[[Callable[[Context], None]], Callable[[Context], None]]
    ) -> BacktestResult:
        timeline = self._data.timeline
        self._enter(timeline[0])
        self.time_state = self._strategy._vq_start(self._ctx)
        self._strategy.on_start(self._ctx)
        rows: list[tuple[Decimal, ...]] = []
        weights: list[dict[str, float]] = []
        bench: list[Decimal] = []
        portfolio = self._portfolio
        acct = self._acct
        dated = acct is not None or self._payments_possible
        # Per-bar hot path: everything that never changes during the run is bound once.
        add_row, add_weights, add_bench = rows.append, weights.append, bench.append
        data, instruments = self._data, self._instruments
        pending, trailing = self._pending, self._trailing
        delist_at, roll_at = self._delist_at, self._roll_at
        clocks, hedge, strategy = self._clocks, self._hedge, self._strategy
        benchmark_equity = self._benchmark
        exposures, weights_of = portfolio.exposures, self._weights
        load_bars, mark = self._load_bars, self._mark
        before_bar = self.time_state.before_bar
        on_bar = timed(strategy.on_bar)
        margined = acct is not None and acct.margin is not None
        for index, ts in enumerate(timeline):
            self._ts = ts
            self._ctx = ctx = Context(ts, data, instruments, portfolio, self)
            closes = load_bars(ts)
            if dated:
                self._today = self._local_date(ts, self._tz_all)
            if acct is not None:
                acct.begin_bar(ts, self._today, closes)
            if delist_at:  # a listing end comes first: the bar's ex-dates see the successor
                ends = delist_at.get(ts)
                if ends:
                    self._end_spells(ends)
            if clocks:
                self._begin_bar()
            if self._payments_due:
                self._pay_due()
            if pending:
                self._execute_pending()
            if trailing:
                self._fold_trailing()
            mark(closes)
            if acct is not None:
                self._close_of_day(index, ts)
            equity, gross, net, values = exposures()
            if hedge is not None:
                gross += self._overlap_value()
            add_row((equity, portfolio.cash, gross, net))
            add_weights(weights_of(equity, values))
            add_bench(benchmark_equity.equity)
            if margined:
                self._margin_step(ts, equity)
            if equity <= 0:
                if acct is None or acct.margin is None or not portfolio.positions:
                    self._halt(ts)
                    break
                continue  # margin model: the forced liquidation is pending; no new decisions
            before_bar(ctx)
            on_bar(ctx)
            if roll_at:
                self._roll(ts)
        if self._ruined_at is None and self._delist_end:
            closed = [
                self._liquidate(symbol, spell, at_end=True) for symbol, spell in self._delist_end
            ]
            bench[-1] = benchmark_equity.equity  # the payoffs settle the benchmark slices too
            if any(closed):  # the last recorded state predates the liquidation
                equity, gross, net, values = portfolio.exposures()
                rows[-1] = (equity, portfolio.cash, gross, net)
                weights[-1] = self._weights(equity, values)
        self._strategy.on_end(self._ctx)
        equity, cash, gross, net = (tuple(col) for col in zip(*rows, strict=True))
        warnings = self._warnings()
        n = len(rows)
        return BacktestResult(
            timestamps=timeline[:n],
            equity=equity,
            cash=cash,
            benchmark_equity=tuple(bench),
            gross_exposure=gross,
            net_exposure=net,
            weights=tuple(weights),
            fills=tuple(self._fills),
            orders=tuple(t.record() for t in self._tickets.values()),
            records={k: tuple(v) for k, v in self._records.items()},
            strategy_name=self._strategy.name,
            strategy_params=self._strategy.params,
            warnings=warnings,
            final_positions=self._portfolio.positions,
            flows=tuple(acct.flows[:n]) if acct is not None and self._config.cash_flows else (),
            unsettled=tuple(acct.unsettled[:n])
            if acct is not None and self._config.cash_settlement is not None
            else (),
            ledger=() if acct is None else tuple(acct.ledger),
            margin_events=() if acct is None else tuple(acct.margin_events),
            baskets=self._basket_reports(),
            hedge_legs=self._hedge_legs(),
            zero_volume_refused=dict(self._exchange.guard.refused),
            volume_unknown=tuple(sorted(self._exchange.guard.unknown)),
            position_events=tuple(self._position_events),
        )

    def release(self) -> None:
        """Drop the references that tie the finished run into reference cycles, so the run's
        objects are freed by reference counting instead of waiting for a full garbage collection
        (the engine and its contexts point at each other)."""
        self._ctx = None

    def _enter(self, ts: int) -> None:
        self._ts = ts
        self._ctx = Context(ts, self._data, self._instruments, self._portfolio, self)

    def _load_bars(self, ts: int) -> dict[str, Decimal]:
        """Bars closing exactly at ``ts`` (each symbol's cursor only ever moves forward); returns
        their closes by symbol."""
        bars: dict[str, Bar] = {}
        closes: dict[str, Decimal] = {}
        observe = self._exchange.guard.observe
        for walk in self._walk:
            i = walk[3]
            if i < walk[2]:
                bar = walk[1][i]
                if bar.ts_ns == ts:
                    symbol = walk[0]
                    bars[symbol] = bar
                    closes[symbol] = bar.close
                    observe(symbol, bar.volume)
                    walk[3] = i + 1
        self._bars = bars
        return closes

    def _mark(self, closes: dict[str, Decimal]) -> None:
        self._portfolio.mark_bar_closes(closes)
        self._benchmark.update(closes)

    @staticmethod
    def _weights(equity: Decimal, values: list[tuple[str, Decimal]]) -> dict[str, float]:
        if equity <= 0 or not values:
            return {}
        return {symbol: float(value / equity) for symbol, value in values}

    def _begin_bar(self) -> None:
        bars = self._bars
        for symbol, clock in self._clocks.items():
            bar = bars.get(symbol)
            if bar is None:
                continue
            previous = clock.date
            clock.advance(bar)
            if clock.rolled:
                self._ex_dates(symbol, clock, previous)
            clock.finish(bar)

    def _halt(self, ts: int) -> None:
        """Account ruin: equity is exhausted, so the run stops and open orders are cancelled."""
        self._ruined_at = ts
        for ticket in list(self._pending.values()):
            self._finish(ticket, OrderStatus.CANCELLED, "account equity exhausted")

    def _partial_entry_warnings(self) -> list[str]:
        """Quantify the largest partial entry while its bracket exits were held."""
        parents = {
            c.parent_id
            for t in self._tickets.values()
            if (c := t.order.contingency) is not None
            and c.release == "on_fill"
            and isinstance(c.parent_id, int)
            and t.order.reduce_only
            and any(status is OrderStatus.HELD for _, status, _, _ in t.history)
        }
        messages = []
        for oid in sorted(parents):
            entry = self._tickets[oid]
            peak = max(
                (
                    qty
                    for _, status, _, qty in entry.history
                    if status is OrderStatus.PARTIALLY_FILLED
                ),
                default=_ZERO,
            )
            if peak:
                messages.append(
                    f"{entry.order.symbol}: entry {oid} filled up to {peak} while its on_fill "
                    "exits were held. Consider release=on_partial."
                )
        return messages

    def _warnings(self) -> tuple[str, ...]:
        for ticket in self._pending.values():
            ticket.reason = "unfilled at end of data"
        issues = Counter(
            t.reason for t in self._tickets.values() if t.status is OrderStatus.REJECTED
        )
        warnings = [f"{n} order(s) rejected: {reason}" for reason, n in sorted(issues.items())]
        warnings.extend(self._delist_warnings)
        warnings.extend(self._action_warnings)
        warnings.extend(self._futures_warnings)
        if self._daily or self._daily_bars:
            warnings.extend(
                off_calendar_daily(
                    self._data,
                    {
                        s: c.rules.calendar
                        for s, c in self._clocks.items()
                        if c.rules is not None and c.windows
                    },
                    None if self._daily else {s: d.held for s, d in self._daily_bars.items()},
                )
            )
        warnings.extend(self._exchange.guard.notes())
        if self._linked:
            warnings.extend(self._partial_entry_warnings())
        unsettled = self._unsettled_contracts()
        warnings.extend(unsettled.values())
        for position in self._portfolio.positions:
            symbol = position.symbol
            if symbol in unsettled:
                continue
            last = self._data.last_bar(symbol, self._ts)
            if last is None or last.ts_ns >= self._ts:
                continue
            zone = self._tz_of(symbol)
            marked = self._local_date(last.ts_ns, zone)
            end = self._local_date(self._ts, zone)
            rules = self._rules_of(symbol)
            if marked >= end or (
                rules is not None and rules.calendar.next_trade_date(marked) > end
            ):
                continue
            warnings.append(
                f"{symbol}: final position uses a mark from {marked}, before {end}. "
                "Check missing bars, suspensions and the delisting payoff."
            )
        warnings.extend(self._ended_book_warnings())
        acct = self._acct
        if acct is not None:
            warnings.extend(acct.warnings)
            calls = sum(1 for e in acct.margin_events if e.kind == "call")
            forced = sum(1 for t in self._tickets.values() if t.order.tag == "margin_call")
            if calls:
                warnings.append(f"{calls} margin call(s); {forced} forced order(s) sent")
            unmet = sum(1 for e in acct.margin_events if e.kind == "unmet")
            if unmet:
                warnings.append(f"{unmet} margin call(s) produced no liquidation order")
        if self._pending:
            warnings.append(f"{len(self._pending)} order(s) unfilled at end of data")
        blocked = sum(1 for t in self._tickets.values() if t.bo is not None and t.bo.settle_blocked)
        if blocked:
            warnings.append(
                f"{blocked} exit/conditional order(s) waited for settlement before they could sell"
            )
        if self._ruined_at is not None:
            warnings.append(
                f"equity exhausted at ts_ns={self._ruined_at}; simulation halted at that bar"
            )
        return tuple(warnings)

    def _ended_book_warnings(self) -> list[str]:
        """One warning per final position whose rulebook never trades again at the end of the
        run (``vn.hnx`` after 2026-12-23): equity still counts it at its last price, though the
        run could not sell it."""
        out = []
        for position in self._portfolio.positions:
            symbol = position.symbol
            clock = self._clocks.get(symbol)
            if clock is None or clock.book is None:
                continue
            end = self._local_date(self._ts, self._tz_of(symbol))
            try:
                if resumes_on(clock.book, end) is not None:
                    continue
            except (RulebookDateError, RulebookCoverageError):
                continue  # the symbol never reached that day: not known to have ended
            out.append(
                f"{symbol}: final position of {position.quantity} is valued at "
                f"{self._portfolio.mark_of(symbol)}, its last price, but cannot be traded: "
                f"{halt_on(clock.book, end)}"
            )
        return out
