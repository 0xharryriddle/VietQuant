"""zipline-reloaded: custom bundle + ``run_algorithm`` (run in the python 3.11 zipline venv).

The synthetic bars use a weekday calendar, so a trading calendar without holidays is registered;
everything else is zipline's default (``VolumeShareSlippage``, ``PerShare`` commission, orders
placed in ``handle_data`` fill on the next bar).
"""

from __future__ import annotations

import datetime as dt
import math
import os
import tempfile
from zoneinfo import ZoneInfo

import pandas as pd

from . import _common as c

FRAMEWORK = "zipline-reloaded"
DIST = "zipline-reloaded"

os.environ.setdefault("ZIPLINE_ROOT", tempfile.mkdtemp(prefix="zipline-root-"))

DEFAULT_COSTS = (
    "Costs: zipline's default PerShare commission and VolumeShareSlippage stay on, while the task "
    "and the oracle have zero costs; part of a gap below the oracle can be costs."
)

NO_RULES = (
    "zipline has no venue model for price limits, settlement cycles or dated rules; its default "
    "slippage fills an order on the next bar (at that bar's close in daily mode), so the result "
    "is not the oracle's open-to-open realistic path either: the sell is never refused or "
    "delayed, and entries on locked days always fill."
)


def _setup(trap: c.TrapDir, trap_id: str, symbols: list[str]) -> tuple[str, str]:
    from exchange_calendars import ExchangeCalendar, register_calendar_type
    from zipline.data import bundles

    dates = pd.DatetimeIndex(sorted(trap.bars.date.unique()))
    weekdays = pd.bdate_range(dates[0], dates[-1])
    gaps = list(weekdays.difference(dates))  # holidays of the synthetic calendar
    cal_name = f"WD_{trap_id}"

    class WeekdayCal(ExchangeCalendar):
        name = cal_name
        tz = ZoneInfo("UTC")
        open_times = ((None, dt.time(9, 30)),)
        close_times = ((None, dt.time(16, 0)),)

        @property
        def adhoc_holidays(self):
            return gaps

    register_calendar_type(cal_name, WeekdayCal, force=True)
    bars = trap.bars[trap.bars.symbol.isin(symbols)]
    names = sorted(bars.symbol.unique())
    name = f"tb_{trap_id}"

    def ingest(
        environ,
        asset_db_writer,
        minute_bar_writer,
        daily_bar_writer,
        adjustment_writer,
        calendar,
        start_session,
        end_session,
        cache,
        show_progress,
        output_dir,
    ):
        def frames():
            for sid, s in enumerate(names):
                yield (
                    sid,
                    bars[bars.symbol == s].set_index("date")[
                        ["open", "high", "low", "close", "volume"]
                    ],
                )

        daily_bar_writer.write(frames(), show_progress=False)
        first = [bars[bars.symbol == s].date.min() for s in names]
        last = [bars[bars.symbol == s].date.max() for s in names]
        equities = pd.DataFrame({
            "symbol": names, "start_date": first, "end_date": last,
            "auto_close_date": [d + pd.Timedelta(days=1) for d in last], "exchange": "TB",
        }, index=range(len(names)))  # fmt: skip
        exchanges = pd.DataFrame({"exchange": ["TB"], "canonical_name": [cal_name],
                                  "country_code": ["US"]})  # fmt: skip
        asset_db_writer.write(equities=equities, exchanges=exchanges)
        adjustment_writer.write()

    bundles.register(name, ingest, calendar_name=cal_name,
                     start_session=pd.Timestamp(bars.date.min()),
                     end_session=pd.Timestamp(bars.date.max()))  # fmt: skip
    bundles.ingest(name, show_progress=False)
    return name, cal_name


def _run(trap: c.TrapDir, trap_id: str, symbols: list[str], handle, post=None) -> dict:
    from zipline import run_algorithm
    from zipline.api import symbol as zsymbol
    from zipline.utils.calendar_utils import get_calendar

    bundle, cal_name = _setup(trap, trap_id, symbols)
    bars = trap.bars[trap.bars.symbol.isin(symbols)]

    def initialize(ctx):
        ctx.assets = [zsymbol(s) for s in sorted(bars.symbol.unique())]
        ctx.bar = 0
        ctx.entry = {}
        ctx.month = None
        ctx.live = set()

    def handle_data(ctx, data):
        handle(ctx, data)
        ctx.bar += 1

    perf = run_algorithm(
        start=pd.Timestamp(bars.date.min()),
        end=pd.Timestamp(bars.date.max()),
        initialize=initialize,
        handle_data=handle_data,
        capital_base=trap.initial_cash,
        bundle=bundle,
        data_frequency="daily",
        trading_calendar=get_calendar(cal_name),
    )
    out = {
        **c.performance(perf.portfolio_value.to_numpy()),
        "trades": sum(t["amount"] > 0 for txns in perf.transactions for t in txns),
        "sessions": int(len(perf)),
    }
    if post is not None:
        out.update(post(perf))
    return out


def _same_bar(trap: c.TrapDir):
    from zipline.api import order

    weight = float(trap.task["weight"])

    def handle(ctx, data):
        asset = ctx.assets[0]
        pos = ctx.portfolio.positions.get(asset)
        if pos is not None and pos.amount > 0:
            order(asset, -pos.amount)
        elif data.current(asset, "close") > data.current(asset, "open"):
            qty = int(ctx.portfolio.portfolio_value * weight / data.current(asset, "close"))
            if qty > 0:
                order(asset, qty)

    return handle


def _events(trap: c.TrapDir, kind: str, exit_age: int):
    from zipline.api import order

    weight, lot = float(trap.task["weight"]), int(trap.task["lot_size"])

    def handle(ctx, data):
        for asset in ctx.assets:
            pos = ctx.portfolio.positions.get(asset)
            if pos is not None and pos.amount > 0:
                ctx.entry.setdefault(asset, ctx.bar)
                if ctx.bar - ctx.entry[asset] >= exit_age:
                    order(asset, -pos.amount)
                continue
            ctx.entry.pop(asset, None)
            if ctx.bar < 1:
                continue
            px = data.history(asset, "close", 2, "1d")
            if len(px) < 2 or px.isna().any():
                continue
            prev, cur = float(px.iloc[0]), float(px.iloc[1])
            hit = cur <= prev * 0.975 if kind == "drop" else cur >= c.vn_ceiling(prev)
            if hit:
                lots = math.floor(ctx.portfolio.portfolio_value * weight / cur / lot)
                if lots > 0:
                    order(asset, lots * lot)

    return handle


def _brackets(trap: c.TrapDir):
    """Flat -> market buy; once filled, a ``StopOrder`` (and a ``LimitOrder`` target) sell.

    zipline has no bracket or OCO order: the idiom is to place the exits after the entry fills
    and to cancel the survivor once the other has filled.
    """
    from zipline.api import cancel_order, get_open_orders, order
    from zipline.finance.execution import LimitOrder, StopOrder

    levels: dict = {}
    log: list = []  # (asset, stop level) of every protected position, in order

    def handle(ctx, data):
        for asset in ctx.assets:
            pos = ctx.portfolio.positions.get(asset)
            amount = pos.amount if pos is not None else 0
            open_orders = get_open_orders(asset)
            if amount > 0:
                if asset in levels and not open_orders:
                    stop, target = levels[asset]
                    order(asset, -amount, style=StopOrder(stop))
                    if target is not None:
                        order(asset, -amount, style=LimitOrder(target))
                    log.append((asset, stop))
                    ctx.live.add(asset)
                continue
            if asset in ctx.live:  # an exit filled: cancel the other one
                for o in open_orders:
                    cancel_order(o)
                ctx.live.discard(asset)
                levels.pop(asset, None)
            if open_orders or asset in levels:
                continue
            close = float(data.current(asset, "close"))
            qty = c.bracket_qty(trap, float(ctx.portfolio.portfolio_value), close)
            if qty > 0:
                levels[asset] = c.bracket_levels(trap, close)
                order(asset, qty)

    def post(perf):
        sells: dict = {}
        for txns in perf.transactions:
            for t in txns:
                if t["amount"] < 0:
                    sells.setdefault(t["sid"], []).append(float(t["price"]))
        below = 0
        used: dict = {}
        for asset, stop in log:
            i = used.get(asset.sid, 0)
            used[asset.sid] = i + 1
            prices = sells.get(asset.sid, [])
            below += i < len(prices) and prices[i] < stop - 1e-9
        return {"exits_below_the_stop": int(below), "protected_positions": len(log)}

    return handle, post


def _levered(trap: c.TrapDir):
    from zipline.api import order

    def handle(ctx, data):
        if ctx.bar == 0:
            asset = ctx.assets[0]
            close = float(data.current(asset, "close"))
            order(asset, int(ctx.portfolio.portfolio_value * float(trap.task["weight"]) / close))

    def post(perf):
        sells = sum(1 for txns in perf.transactions for t in txns if t["amount"] < 0)
        return {"forced_sells": sells, "min_ending_cash": float(perf.ending_cash.min())}

    return handle, post


def _hold(trap: c.TrapDir, rising):
    from zipline.api import order

    weight = float(trap.task["weight"])

    def handle(ctx, data):
        asset = ctx.assets[0]
        on = bool(rising[ctx.bar])
        pos = ctx.portfolio.positions.get(asset)
        if pos is not None and pos.amount > 0 and not on:
            order(asset, -pos.amount)
        elif (pos is None or pos.amount == 0) and on:
            qty = int(ctx.portfolio.portfolio_value * weight / data.current(asset, "close"))
            if qty > 0:
                order(asset, qty)

    return handle


def _monthly(trap: c.TrapDir):
    from zipline.api import order_target_percent

    weight = float(trap.task["weight"])

    def handle(ctx, data):
        today = data.current_dt.strftime("%Y-%m")
        if today == ctx.month:
            return
        ctx.month = today
        live = [a for a in ctx.assets if data.can_trade(a)]
        for asset in live:
            order_target_percent(asset, weight / len(live))

    return handle


def run(trap_id: str, trap: c.TrapDir) -> dict:
    def done(metrics, remarks):
        return c.record(
            FRAMEWORK,
            trap_id,
            trap,
            mode="measured",
            remarks=[*remarks, DEFAULT_COSTS],
            metrics=metrics,
            dist=DIST,
        )

    def na(reason, verdict="n/a"):
        return c.not_applicable(FRAMEWORK, trap_id, trap, reason, dist=DIST, verdict=verdict)

    task, all_symbols = trap.task, sorted(trap.bars.symbol.unique())
    if trap_id in ("stop_gap", "intrabar_conflict", "t2_stop"):
        handle, post = _brackets(trap)
        m = _run(trap, trap_id, all_symbols, handle, post)
        note = {
            "stop_gap": "order(style=StopOrder(stop)) placed after the entry fills.",
            "intrabar_conflict": "StopOrder and LimitOrder placed after the entry fills; the "
            "survivor is cancelled by hand (no OCO).",
            "t2_stop": NO_RULES + " The StopOrder fires as soon as price crosses it.",
        }[trap_id]
        return done(
            m,
            [note + " Daily mode: triggers and fills use the bar's close, so a gap or an "
             f"intraday touch is invisible; {m['exits_below_the_stop']} of "
             f"{m['protected_positions']} exits filled below the stop."],
        )  # fmt: skip
    if trap_id == "margin_call":
        handle, post = _levered(trap)
        m = _run(trap, trap_id, ["SIM"], handle, post)
        return done(
            {**m, **c.unmodelled_refusals(trap)},
            [
                "order(asset, qty) for 1.9x equity is accepted (ending cash reached "
                f"{m['min_ending_cash']:.0f}); {m['forced_sells']} sells in the run: no margin "
                "model, the loan is never called. Fills at the next bar's close."
            ],
        )
    if trap_id == "lookahead_indicator":
        import warnings

        close = trap.wide("close")["SIM"]
        window, sharpes = int(task["window"]), []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for centred in (True, False):
                rising = c.sma_rising(close, window, centred)
                m = _run(trap, trap_id, ["SIM"], _hold(trap, rising))
                sharpes.append(m["sharpe"])
        return c.lookahead_record(
            FRAMEWORK, trap, sharpes[0], sharpes[1], [str(w.message) for w in caught],
            ["The leaky Sharpe is not inflated here (orders fill at the next bar's close, one bar "
             "after the order; [INFERENCE] that moves the trade past the bar the centred "
             "average peeks at), but the strategy is accepted without a flag.", DEFAULT_COSTS],
            dist=DIST,
        )  # fmt: skip
    if trap_id == "same_bar":
        return done(
            _run(trap, trap_id, ["SIM"], _same_bar(trap)),
            [
                "An order placed in handle_data fills on the next bar (daily mode: at that bar's "
                "close with VolumeShareSlippage), never at the bar that produced the signal."
            ],
        )
    if trap_id in ("limit_lock", "settlement", "rule_change"):
        kind = "ceiling" if trap_id == "limit_lock" else "drop"
        age = int(task["hold_bars"]) - 1 if trap_id == "limit_lock" else 0
        m = _run(trap, trap_id, all_symbols, _events(trap, kind, age))
        return done({**m, **c.unmodelled_refusals(trap)}, [NO_RULES])
    if trap_id == "survivorship":
        members = trap.symbols_in("current_members.txt")
        return done(
            _run(trap, trap_id, members, _monthly(trap)),
            [
                "Idiomatic path: a bundle of today's index members (current_members.txt). "
                "A bundle's asset db does carry end_date/auto_close_date per asset, but membership "
                "of an index over time and a delisting payout of zero are not modelled."
            ],
        )
    if trap_id == "announcement_lag":
        return na(
            "Fundamentals need a Pipeline custom loader with asof_date/timestamp columns; "
            "not attempted. Not measured."
        )
    if trap_id == "search":
        return na(
            "A parameter grid is user code around run_algorithm; no trial ledger or "
            "deflation. Not measured."
        )
    if trap_id == "parity":
        return na("zipline's live path was split out (zipline-live); no shared simulated venue.")
    if trap_id == "lockbox":
        return na("No holdout or lockbox concept.")
    return na("No MCP server or agent interface.")
