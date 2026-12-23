"""backtrader: ``Cerebro`` with ``PandasData`` feeds, market orders, the default broker except
``set_checksubmit(False)`` (backtrader's default is ``True``): a market order sized at the
decision close is not refused for cash before it fills at the next open.  That is a non-default
setting; every measured record says so in its remarks (``NON_DEFAULT``)."""

from __future__ import annotations

import math
import warnings

import backtrader as bt

from . import _common as c

FRAMEWORK = "backtrader"
DIST = "backtrader"

NON_DEFAULT = (
    "Non-default broker setting: set_checksubmit(False) (backtrader's default is True), so an "
    "order is not pre-checked for cash at submission."
)

NO_RULES = (
    "backtrader has no venue model beyond commissions: no price limits, no settlement cycle, no "
    "dated rules; a market order fills at the next bar's open whatever that bar is."
)


def _feeds(cerebro: bt.Cerebro, trap: c.TrapDir, symbols: list[str] | None = None) -> None:
    for symbol, frame in trap.bars.groupby("symbol"):
        if symbols is not None and symbol not in symbols:
            continue
        df = frame.set_index("date")[["open", "high", "low", "close", "volume"]]
        cerebro.adddata(bt.feeds.PandasData(dataname=df, openinterest=-1), name=symbol)


def _cerebro(trap: c.TrapDir) -> bt.Cerebro:
    cerebro = bt.Cerebro(stdstats=False)
    cerebro.broker.setcash(trap.initial_cash)
    cerebro.broker.set_checksubmit(False)
    return cerebro


class Curve(bt.Strategy):
    def __init__(self) -> None:
        self.curve: list[float] = []
        self.trades = 0  # filled buys

    def notify_order(self, order) -> None:
        if order.status == order.Completed and order.isbuy():
            self.trades += 1

    def record(self) -> None:
        self.curve.append(self.broker.getvalue())


class SameBar(Curve):
    params = (("weight", 0.95),)

    def next(self) -> None:
        self.record()
        d = self.data
        if self.position:
            self.close()  # exit next bar
        elif d.close[0] > d.open[0]:
            self.buy(size=int(self.broker.getvalue() * self.p.weight / d.close[0]))


class Events(Curve):
    params = (("signal", "drop"), ("exit_age", 0), ("weight", 0.095), ("lot", 100))

    def __init__(self) -> None:
        super().__init__()
        self.fill_bar: dict[str, int] = {}

    def notify_order(self, order) -> None:
        super().notify_order(order)
        if order.status == order.Completed and order.isbuy():
            self.fill_bar[order.data._name] = len(self)

    def hit(self, d) -> bool:
        if len(d) < 2:
            return False
        if self.p.signal == "drop":
            return d.close[0] <= d.close[-1] * 0.975
        return d.close[0] >= c.vn_ceiling(d.close[-1])

    def next(self) -> None:
        self.record()
        for d in self.datas:
            if self.getposition(d).size > 0:
                if len(self) - self.fill_bar.get(d._name, len(self)) >= self.p.exit_age:
                    self.close(d)
            elif len(d) and self.hit(d):
                lots = math.floor(self.broker.getvalue() * self.p.weight / d.close[0] / self.p.lot)
                if lots > 0:
                    self.buy(d, size=lots * self.p.lot)


class Monthly(Curve):
    params = (("weight", 0.95),)

    def __init__(self) -> None:
        super().__init__()
        self.month = None

    def next(self) -> None:
        self.record()
        month = self.data.datetime.date(0).strftime("%Y-%m")
        if month == self.month:
            return
        self.month = month
        live = [d for d in self.datas if len(d)]
        for d in live:
            self.order_target_percent(d, target=self.p.weight / len(live))


class Brackets(Curve):
    """Flat -> ``buy_bracket`` (market entry, Stop child, Limit child); repeat after the exit."""

    params = (("trap", None),)

    def __init__(self) -> None:
        super().__init__()
        self.active: set[str] = set()
        self.stop_fills = 0
        self.below = 0

    def notify_order(self, order) -> None:
        super().notify_order(order)
        name = order.data._name
        if order.status == order.Completed:
            if not order.isbuy():
                self.active.discard(name)
                if order.exectype == bt.Order.Stop:
                    self.stop_fills += 1
                    self.below += order.executed.price < order.created.price - 1e-9
        elif order.status in (order.Canceled, order.Margin, order.Rejected) and order.isbuy():
            self.active.discard(name)

    def next(self) -> None:
        self.record()
        trap = self.p.trap
        for d in self.datas:
            if d._name in self.active or self.getposition(d).size:
                continue
            qty = c.bracket_qty(trap, self.broker.getvalue(), d.close[0])
            if qty <= 0:
                continue
            stop, target = c.bracket_levels(trap, d.close[0])
            target = d.close[0] * 10 if target is None else target  # the bracket needs both legs
            self.buy_bracket(
                data=d, size=qty, exectype=bt.Order.Market, stopprice=stop, limitprice=target
            )
            self.active.add(d._name)


class Levered(Curve):
    """Buy ``weight`` x equity on the first bar (a loan) and hold."""

    params = (("weight", 1.9),)

    def __init__(self) -> None:
        super().__init__()
        self.done = False
        self.statuses: list[str] = []

    def notify_order(self, order) -> None:
        super().notify_order(order)
        self.statuses.append(order.getstatusname())

    def next(self) -> None:
        self.record()
        if not self.done:
            self.done = True
            self.buy(size=int(self.broker.getvalue() * self.p.weight / self.data.close[0]))


class Hold(Curve):
    """Hold while the precomputed signal is on (``rising[i]`` for the bar with index ``i``)."""

    params = (("rising", None), ("weight", 0.95))

    def next(self) -> None:
        self.record()
        on = bool(self.p.rising[len(self) - 1])
        if self.position and not on:
            self.close()
        elif not self.position and on:
            self.buy(size=int(self.broker.getvalue() * self.p.weight / self.data.close[0]))


def _run(cerebro: bt.Cerebro, strategy_cls, **params) -> tuple[list[float], bt.Strategy]:
    cerebro.addstrategy(strategy_cls, **params)
    strat = cerebro.run(runonce=False)[0]
    return strat.curve, strat


def _search(trap: c.TrapDir) -> dict:
    best, n = -math.inf, 0
    fast, slow = trap.task["fast"], trap.task["slow"]
    for symbol in sorted(trap.bars.symbol.unique()):
        cerebro = bt.Cerebro(stdstats=False, optreturn=True)
        cerebro.broker.setcash(100_000.0)
        _feeds(cerebro, trap, [symbol])
        cerebro.addanalyzer(
            bt.analyzers.SharpeRatio,
            _name="sharpe",
            timeframe=bt.TimeFrame.Days,
            annualize=True,
            riskfreerate=0.0,
            factor=252,
        )
        cerebro.optstrategy(SmaCross, fast=fast, slow=slow)
        for result in cerebro.run(maxcpus=1):
            sharpe = result[0].analyzers.sharpe.get_analysis().get("sharperatio")
            n += 1
            if sharpe is not None:
                best = max(best, sharpe)
    return {"best_sharpe": best, "n_trials": n}


class SmaCross(bt.Strategy):
    params = (("fast", 10), ("slow", 40))

    def __init__(self) -> None:
        self.cross = bt.indicators.CrossOver(
            bt.indicators.SMA(period=self.p.fast), bt.indicators.SMA(period=self.p.slow)
        )

    def next(self) -> None:
        if not self.position and self.cross > 0:
            self.buy(size=int(self.broker.getvalue() * 0.95 / self.data.close[0]))
        elif self.position and self.cross < 0:
            self.close()


def run(trap_id: str, trap: c.TrapDir) -> dict:
    def done(metrics, remarks, verdict=None, mode="measured"):
        return c.record(
            FRAMEWORK,
            trap_id,
            trap,
            mode=mode,
            remarks=[*remarks, NON_DEFAULT],
            metrics=metrics,
            verdict=verdict,
            dist=DIST,
        )

    def na(reason, verdict="n/a"):
        return c.not_applicable(FRAMEWORK, trap_id, trap, reason, dist=DIST, verdict=verdict)

    task = trap.task
    if trap_id in ("stop_gap", "intrabar_conflict", "t2_stop"):
        cerebro = _cerebro(trap)
        _feeds(cerebro, trap)
        curve, strat = _run(cerebro, Brackets, trap=trap)
        note = {
            "stop_gap": "buy_bracket(stopprice=...) with a Stop child (the bracket's Limit "
            "child sits at 10x the price and is never reached).",
            "intrabar_conflict": "buy_bracket(stopprice=..., limitprice=...): Stop and Limit "
            "children as an OCO pair.",
            "t2_stop": NO_RULES + " The Stop child fires as soon as price crosses it.",
        }[trap_id]
        return done(
            {
                **c.performance(curve),
                "trades": strat.trades,
                "stop_exits": strat.stop_fills,
                "exits_below_the_stop": strat.below,
            },
            [note + f" {strat.below} of {strat.stop_fills} stop exits filled below the stop."],
        )
    if trap_id == "margin_call":
        out = {}
        for allow in (False, True):  # the default broker, then with the submit check off
            cerebro = bt.Cerebro(stdstats=False)
            cerebro.broker.setcash(trap.initial_cash)
            cerebro.broker.set_checksubmit(not allow)
            _feeds(cerebro, trap)
            curve, strat = _run(cerebro, Levered, weight=float(task["weight"]))
            out[allow] = ({**c.performance(curve), "trades": strat.trades}, strat.statuses)
        default, permissive = out[False], out[True]
        filled = "Completed" in permissive[1]
        note = (
            f"Default broker: statuses {default[1]}; with set_checksubmit(False): {permissive[1]}. "
            + (
                "The 1.9x order fills (cash goes negative) and nothing ever liquidates the loan."
                if filled
                else "The 1.9x buy is rejected for margin either way (stocks cannot be bought "
                "on credit), so the leveraged book of the task cannot be expressed."
            )
        )
        return done(
            {**permissive[0], "order_statuses": permissive[1], **c.unmodelled_refusals(trap)},
            [note],
            verdict=None if filled else "n/a",
        )
    if trap_id == "lookahead_indicator":
        close = trap.wide("close")["SIM"]
        window, sharpes = int(task["window"]), []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for centred in (True, False):
                cerebro = _cerebro(trap)
                _feeds(cerebro, trap)
                curve, _ = _run(
                    cerebro,
                    Hold,
                    rising=c.sma_rising(close, window, centred),
                    weight=float(task["weight"]),
                )
                sharpes.append(c.performance(curve)["sharpe"])
        return c.lookahead_record(
            FRAMEWORK, trap, sharpes[0], sharpes[1], [str(w.message) for w in caught],
            [NON_DEFAULT], dist=DIST,
        )  # fmt: skip
    if trap_id == "same_bar":
        cerebro = _cerebro(trap)
        _feeds(cerebro, trap)
        curve, strat = _run(cerebro, SameBar, weight=float(task["weight"]))
        return done(
            {**c.performance(curve), "trades": strat.trades},
            [
                "Market orders fill at the next bar's open (default, cheat-on-close off): "
                "a decision at the close cannot trade at that close."
            ],
        )
    if trap_id == "search":
        m = _search(trap)
        return done(
            {"significant": None, **m},
            [
                f"optstrategy reports the best Sharpe ({m['best_sharpe']:.2f}) of "
                f"{m['n_trials']} runs; no trial accounting, no deflation, no significance "
                "verdict: n/a (no answer to the graded question), not a measured miss."
            ],
            verdict="n/a",
        )
    if trap_id == "survivorship":
        cerebro = _cerebro(trap)
        _feeds(cerebro, trap, trap.symbols_in("current_members.txt"))
        curve, strat = _run(cerebro, Monthly, weight=float(task["weight"]))
        return done(
            {**c.performance(curve), "trades": strat.trades},
            [
                "Idiomatic path: feeds of today's index members (current_members.txt); backtrader "
                "has no listing/delisting/membership model. A feed that ends keeps its position at "
                "the last price."
            ],
        )
    if trap_id in ("limit_lock", "settlement", "rule_change"):
        kind = "ceiling" if trap_id == "limit_lock" else "drop"
        age = int(task["hold_bars"]) - 1 if trap_id == "limit_lock" else 0
        cerebro = _cerebro(trap)
        _feeds(cerebro, trap)
        curve, strat = _run(
            cerebro,
            Events,
            signal=kind,
            exit_age=age,
            weight=float(task["weight"]),
            lot=int(task["lot_size"]),
        )
        extra = (
            " Entries fill at the locked open."
            if trap_id == "limit_lock"
            else (" The next-bar sell always fills.")
        )
        metrics = {**c.performance(curve), "trades": strat.trades, **c.unmodelled_refusals(trap)}
        return done(metrics, [NO_RULES + extra])
    if trap_id == "announcement_lag":
        return na("No fundamentals model: statements are joined by hand (custom code).")
    if trap_id == "parity":
        return na(
            "backtrader's live path (stores/brokers) is a different code path with no "
            "shared simulated venue; not run."
        )
    if trap_id == "lockbox":
        return na("No holdout or lockbox concept: evaluating the same holdout twice just works.")
    return na("No MCP server or agent interface.")
