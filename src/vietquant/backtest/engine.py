"""Event-driven bar backtest engine.

Timing contract: an order created while handling bar ``t`` (``on_start``, ``on_bar``
or ``on_fill``) is first eligible at the next bar of its symbol, so a strategy never
trades on information it could not have had.  Per timestamp the engine (1) executes
eligible pending orders, position-reducing ones first so proceeds fund the rest, (2) marks the
portfolio at the closes, (3) records the state and (4) calls ``Strategy.on_bar``.

Risk rules, checked per fill against a trial copy of the ledger:

* ``max_leverage`` bounds ``requirement / equity``, where ``requirement`` is
  ``sum(|market value|)`` over positions without a margin rate plus
  ``sum(margin * |market value|)`` over positions whose rules carry ``margin`` (futures); with no
  margined symbol it is the gross exposure.  Equity is cash plus marked positions, unchanged by
  margin.  A fill that increases the absolute position is rejected (the whole order, status
  ``REJECTED``) if it would leave the requirement above ``max_leverage * equity``.  With the
  default ``1.0`` a long-only cash book cannot borrow, shorts are limited to the equity they are
  collateralized by, and a 17% margin futures book may hold about 5.9x notional.  Fills that
  reduce a position are never rejected.  Ruin and halt behaviour is unchanged.
* ``allow_short=False`` rejects any fill that would leave a negative position.

Orders for a symbol with no bar at a timestamp wait (GTC) or expire (DAY/IOC/FOK).
GTC orders still open after the last bar are reported with reason ``unfilled at end of data``.
If marked equity reaches zero or below the account is ruined: open orders are cancelled and
the run stops at that bar (without a ``margin`` model there is no margin call or liquidation).

Market rules (opt-in, ``BacktestConfig.markets``): a symbol mapped to a
:class:`~vietquant.markets.base.MarketRules` or an effective-dated
:class:`~vietquant.markets.rulebook.Rulebook` follows its venue.  A rulebook is resolved by the bar
date whenever the date rolls: band, ticks, lots, settlement, sessions and fees all follow the
version in force that day, and a T+n release date uses the rules of the trade date (a bar dated
before a rulebook's first version is an error).  Symbols without rules, and runs without
``markets``, behave exactly as before.  For a ruled symbol:

* Order entry conforms to the venue.  ``rounding="round"`` (default) rounds quantity down to a
  board-lot multiple (an order below one lot is rejected unless the venue allows odd lots) and
  snaps limit prices to the tick ladder passively (buys down, sells up); ``rounding="reject"``
  leaves both to the checks below.  The order record shows the conformed quantity and price.
  ``Instrument.lot_size`` and ``tick_size`` still drive ``Context`` sizing; set them from the
  rules (the lab does) so the two agree.
* The first time an order meets a bar in which it could trade it is checked once with
  ``MarketRules.check_order`` (lot, order cap, tick grid, daily price band around the previous
  close, rescaled on ex-dates); a violation rejects the order with the venue's reason.
* Fill windows follow the calendar (see :mod:`vietquant.backtest.venue`): non-trading days and,
  for intraday bars, non-continuous phases do not trade; ``AT_OPEN``/``AT_CLOSE`` fill at the open
  of the day's first / close of its last eligible bar.  A bar locked at the ceiling (all four
  prices equal) fills no buys, one locked at the floor no sells: those orders wait, or lapse if
  DAY/IOC/FOK.  The rules' ``wide_band`` replaces the band on a symbol's first listing day (needs
  ``universe``) and on its first bar after ``wide_band_after_days`` missed trading days.
* Without an explicit ``cost`` model, fees come from ``rules.fees`` (including the sell tax).
* ``allow_short`` is the conjunction of the config and the rules.  With T+n settlement and
  ``sell_unsettled=False``, shares bought on date D are sellable from
  :func:`~vietquant.markets.vn_history.share_release` of D (``calendar.add_trading_days(D, n)``,
  and for the Vietnamese stock venues the documented cycle of D with its local release time on
  intraday bars); a sell of more settled shares is rejected.  Sale proceeds are usable
  immediately unless ``cash_settlement`` holds them back until the same date.

Corporate actions (opt-in, ``BacktestConfig.corporate_actions``) apply at the first bar dated on or
after the ex-date, before that bar's orders: cash dividends are earned by holders of the previous
close (net of ``dividend_tax``; shorts pay gross) and credited as cash on the ex-date, or, with a
later ``payment_date``, held as a receivable (equity, not usable cash) until that date;
bonus/split shares are added with the cost basis preserved and fractional shares paid in cash at
the ex-date reference price, unsettled lots scale with them, marks and benchmark are rescaled,
and resting limit orders are cancelled on share-changing actions.  Bonus
shares are credited on the ex-date; with ``CorporateAction.listing_date`` the new shares cannot be
sold before that date (real VN bonus shares list weeks after the ex-date).  Rights issues follow a
policy (``subscribe`` pays the subscription price on the payment date for the new shares, ``sell``
sells the entitlement at its theoretical value, ``lapse``): the price reference drops to the
theoretical ex-rights price and the new shares are locked until ``listing_date``.

Universe (opt-in, ``BacktestConfig.universe``): an order for a symbol that is not listed on its
bar date is rejected with ``"<symbol> not listed on <date>"``.  When a held symbol's final listing
spell ends (the first timeline bar dated on or after ``end``, else the end of the data) the
position is closed by a synthetic fill at the spell's ``delist_value`` (the last close if
``None``; ``0`` is a total loss) with zero fee and tag ``"delisting"``, recorded as a fill and as
an order with reason ``delisted``, and reported in ``warnings``.  ``Context.is_listed``,
``listed`` and ``members`` answer as of the context's date.

Macro (opt-in, ``BacktestConfig.macro``): any object with ``value(name, ts_ns) -> float | None``
and ``names() -> tuple[str, ...]``.  ``Context.macro(name)`` asks it as of the bar close
(``ctx.ts_ns``); the engine never imports the macro package.  ``None`` changes nothing.

Account realism (opt-in; every option defaults to off and then changes nothing, see
``docs/financing.md``): ``financing`` (interest on negative cash, cash interest, borrow fees and
locates, perpetual funding), ``cash_settlement`` (T+n cash with an optional advance fee),
``margin`` (initial margin on admission, warning / call, forced ``margin_call`` orders; with it
ruin liquidates instead of stopping), ``cash_flows`` and ``initial_positions`` (time-weighted
returns through ``BacktestResult.returns``), ``futures`` (daily variation, expiry at the final
settlement price, position limits, rolls), ``foreign`` (FOL room), ``statuses`` (suspended and
restricted stocks) and rights issues.  The cash-flow logic lives in
:class:`~vietquant.backtest.account.BarAccount`.

Order boards and venue faults (opt-in, :mod:`vietquant.backtest.boards`): ``boards`` turns on the
HNX post-close board (``OrderType.PLO``), negotiated put-through orders and a separate odd-lot
board; ``reject_prob`` / ``reject_seed`` make the venue refuse a seeded random share of orders;
``oms="hedging"`` keeps separate long and short legs per symbol (``reduce_only`` closes the
matching leg; leverage and margin see the gross exposure of both legs); ``Context.basket`` places
several legs as one group and, with ``all_or_none``, fills every leg on a bar or none.
"""

from __future__ import annotations

import gc
import os
import threading
from collections.abc import Mapping
from decimal import localcontext
from typing import TYPE_CHECKING, Any

from vietquant import diagnostics as diag
from vietquant.backtest.execution import BAR_CONTEXT
from vietquant.backtest.simulation import Simulation
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Instrument
from vietquant.data.bars import MarketData
from vietquant.data.corporate import check_symbols
from vietquant.markets.rulebook import all_rules

if TYPE_CHECKING:
    from vietquant.backtest.config import BacktestConfig
    from vietquant.backtest.result import BacktestResult

_RUN = diag.probe(__name__, "run")
_ON_BAR = diag.probe(__name__, "strategy.on_bar")


def _timed_on_bar(on_bar: Any) -> Any:
    """``on_bar`` timed per call while diagnostics are on; otherwise ``on_bar`` itself, so the
    loop stays bare."""
    if not diag.enabled():
        return on_bar

    def timed(ctx: Context) -> None:
        with _ON_BAR:
            on_bar(ctx)

    return timed


_FREEZE_LOCK = threading.Lock()
_FREEZE_DEPTH = 0
_FREEZE_OWNED = False  # this module froze the heap, so it must thaw it


def _freeze_heap() -> None:
    """Move the objects that exist now (the bar data, mostly) out of the collector's sight for the
    duration of a run: otherwise each full collection during the run re-scans every ``Bar``.

    Only the first of several concurrent runs freezes, and only when nothing is frozen yet (a heap
    someone else froze is left alone, now and afterwards).  ``VIETQUANT_GC_FREEZE=0`` turns it
    off.  Nothing is disabled or lost; the heap is thawed when the last concurrent run ends."""
    global _FREEZE_DEPTH, _FREEZE_OWNED
    with _FREEZE_LOCK:
        if _FREEZE_DEPTH == 0:
            _FREEZE_OWNED = False
            if os.environ.get("VIETQUANT_GC_FREEZE") != "0" and gc.get_freeze_count() == 0:
                gc.freeze()
                _FREEZE_OWNED = True
        _FREEZE_DEPTH += 1


def _thaw_heap() -> None:
    global _FREEZE_DEPTH, _FREEZE_OWNED
    with _FREEZE_LOCK:
        _FREEZE_DEPTH -= 1
        if _FREEZE_DEPTH == 0 and _FREEZE_OWNED:
            gc.unfreeze()
            _FREEZE_OWNED = False


def run_backtest(
    data: MarketData,
    instruments: Mapping[str, Instrument],
    strategy: Strategy,
    config: BacktestConfig,
) -> BacktestResult:
    """Run ``strategy`` over ``data``; the strategy object is reset through ``on_start``.

    A local Decimal context (28 digits, half even) covers the simulation and its callbacks.
    While a run is in progress the objects that already exist (the bars) are frozen out of the
    cyclic garbage collector with ``gc.freeze`` unless something is already frozen; set the
    environment variable ``VIETQUANT_GC_FREEZE=0`` to leave the collector untouched."""
    missing = sorted(set(data.symbols) - set(instruments))
    if missing:
        raise ValueError(f"no instrument for symbols: {', '.join(missing)}")
    if config.benchmark is not None and config.benchmark not in data.symbols:
        raise ValueError(f"benchmark {config.benchmark!r} is not in the data")
    outside = sorted(set(config.markets) - set(data.symbols))
    if outside:
        raise ValueError(f"market rules for symbols not in the data: {', '.join(outside)}")
    for symbol, source in config.markets.items():
        for rules in all_rules(source):
            if instruments[symbol].currency != rules.currency:
                raise ValueError(
                    f"{symbol}: instrument currency {instruments[symbol].currency} does not "
                    f"match {rules.id} ({rules.currency})"
                )
    check_symbols(config.corporate_actions, data.symbols)
    if config.statuses is not None:
        unknown = sorted(set(config.statuses.symbols) - set(data.symbols))
        if unknown:
            raise ValueError(f"statuses for symbols not in the data: {', '.join(unknown)}")
    if config.foreign is not None:
        unknown = sorted(set(config.foreign.rooms) - set(data.symbols))
        if unknown:
            raise ValueError(f"foreign room for symbols not in the data: {', '.join(unknown)}")
    unknown = sorted(set(config.initial_positions) - set(data.symbols))
    if unknown:
        raise ValueError(f"initial positions for symbols not in the data: {', '.join(unknown)}")
    if config.financing is not None:
        named = set(config.financing.borrow) | set(config.financing.locate)
        named |= set(config.financing.funding)
        unknown = sorted(named - set(data.symbols))
        if unknown:
            raise ValueError(f"financing names symbols not in the data: {', '.join(unknown)}")
    if config.futures is not None:
        named = set(config.futures.settle_prices) | set(config.futures.final_prices)
        named |= set(config.futures.expiries) | (config.futures.symbols or set())
        unknown = sorted(named - set(data.symbols))
        if unknown:
            raise ValueError(f"futures config names symbols not in the data: {', '.join(unknown)}")
    held = {s: instruments[s] for s in data.symbols}
    with localcontext(BAR_CONTEXT):
        sim = Simulation(data, held, strategy, config)
        _freeze_heap()
        try:
            with _RUN:
                result = sim.run(_timed_on_bar)
                diag.count(__name__, "bars", len(result.timestamps))
                diag.count(__name__, "fills", len(result.fills))
                return result
        finally:
            sim.release()
            _thaw_heap()
