"""Golden comparison of the event engine: digests of full BacktestResults over 840 cases.

Six seeds, each run on a USD universe (6 configs) and a VND universe under HOSE rules (8
configs), with 10 strategies per config.  Run `python golden_engine.py out.json` before and
after an engine change and `cmp` the two files.
"""

import hashlib
import json
import sys
from dataclasses import fields
from datetime import UTC, date, datetime
from decimal import Decimal as D

from vietquant import markets
from vietquant.backtest import strategy as S
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import *  # noqa
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import Bar, Instrument, TimeInForce
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.data.corporate import ActionType, CorporateAction
from vietquant.data.universe import Listing, Universe


class Messy(Strategy):
    name = "messy"

    def on_start(self, ctx):
        self.n = 0
        self.ids = []

    def on_bar(self, ctx):
        self.n += 1
        for k, s in enumerate(ctx.symbols):
            h = ctx.history(s, 10)
            if len(h) < 10:
                continue
            px = h[-1]
            r = (self.n * 7 + k * 3) % 11
            if r == 0:
                ctx.order_target_percent(s, 0.2)
            elif r == 1:
                ctx.order(s, D(-150), tif=TimeInForce.DAY)
            elif r == 2:
                self.ids.append(ctx.order(s, D(300), limit=px * D("0.99")))
            elif r == 3 and self.ids:
                ctx.cancel(self.ids.pop(0))
            elif r == 4:
                ctx.order(s, D(500), limit=px * D("1.01"), tif=TimeInForce.IOC)
            elif r == 5:
                ctx.order_target_quantity(s, D(0))
            elif r == 6:
                ctx.rebalance({s: 0.3})

    def on_fill(self, ctx, fill):
        self.last = fill.price


def digest(res):
    parts = []
    for f in fields(res):
        v = getattr(res, f.name)
        parts.append(f"{f.name}={v!r}")
    blob = "\n".join(parts)
    return hashlib.sha256(blob.encode()).hexdigest()[:16], len(blob)


def vnscale(bars, factor=1000):
    out = []
    for b in bars:

        def q(x):
            return (x * factor / 100).to_integral_value() * 100

        o, h, low, c = (max(D(100), q(x)) for x in (b.open, b.high, b.low, b.close))
        h = max(h, o, c)
        low = min(low, o, c)
        out.append(Bar(b.symbol, b.ts_ns, o, h, low, c, b.volume))
    return out


def make(seed, n, periods, vn=False):
    syms = [f"S{i:02d}" for i in range(n)]
    insts, bars = synthetic_universe(
        syms, start=datetime(2025, 1, 1, tzinfo=UTC), periods=periods, seed=seed
    )
    if vn:
        bars = vnscale(bars)
        insts = {s: Instrument(s, currency="VND", tick_size=D(100), lot_size=D(1)) for s in syms}
    return insts, MarketData.from_bars(bars)


def strategies():
    return [
        ("sma", lambda: S.SmaCrossover(5, 20, gross=0.9)),
        ("bh", lambda: S.BuyAndHold()),
        ("mom", lambda: S.CrossSectionalMomentum()),
        ("zs", lambda: S.ZScoreMeanReversion()),
        ("ivol", lambda: S.InverseVolatility(20, 5)),
        ("messy", lambda: Messy()),
        ("sma_short", lambda: S.SmaCrossover(2, 5, gross=0.8)),
        (
            "mom_ls",
            lambda: S.CrossSectionalMomentum(
                lookback=20, skip=3, top=2, bottom=2, rebalance_every=4
            ),
        ),
        ("zs_long", lambda: S.ZScoreMeanReversion(window=8, entry=1.2, exit=0.3, long_only=True)),
        ("ivol_short", lambda: S.InverseVolatility(7, 3)),
    ]


def _rows(data, symbol):
    return [b for b in (data.bar(symbol, t) for t in data.timeline) if b is not None]


def ragged(data, seed):
    """Drop ~15% of each symbol's bars and start some symbols late (gaps in the history)."""
    rng = __import__("random").Random(seed)
    bars = []
    for i, s in enumerate(data.symbols):
        rows = _rows(data, s)[(i * 7) % 30 :]
        bars += [b for b in rows if rng.random() > 0.15]
    return MarketData.from_bars(bars)


def precise(data, seed):
    """27-digit prices: running sums of 50 of them need more than the context precision."""
    rng = __import__("random").Random(seed)
    bars = []
    for s in data.symbols:
        for b in _rows(data, s):
            f = D(1) + D(rng.randrange(10**26)) / D(10**28)
            o, c = b.open * f, b.close * f
            h, lo = max(b.high * f, o, c), min(b.low * f, o, c)
            bars.append(Bar(b.symbol, b.ts_ns, +o, +h, +lo, +c, b.volume))
    return MarketData.from_bars(bars)


def main():
    out = {}
    for seed in range(6):
        n = 1 + seed % 4 * 2
        for vn in (False, True):
            insts, data = make(seed, n, 120, vn)
            if seed % 3 == 1 and not vn:
                data = ragged(data, seed)
            if seed % 3 == 2 and not vn:
                data = precise(data, seed)
            syms = data.symbols
            cfgs = {}
            cash = D(10**9) if vn else D(1_000_000)
            ccy = "VND" if vn else "USD"
            cfgs["plain"] = BacktestConfig(initial_cash=cash, base_currency=ccy)
            cfgs["bench"] = BacktestConfig(
                initial_cash=cash, base_currency=ccy, benchmark=syms[0], allow_short=False
            )
            cfgs["tight"] = BacktestConfig(
                initial_cash=cash // 50, base_currency=ccy, max_leverage=D("1.5")
            )
            if vn:
                mk = {s: markets.get_rulebook("vn.hose") for s in syms}
                mk1 = {s: markets.get_market("vn.hose") for s in syms}
                cfgs["vnbook"] = BacktestConfig(initial_cash=cash, base_currency=ccy, markets=mk)
                cfgs["vnrules"] = BacktestConfig(initial_cash=cash, base_currency=ccy, markets=mk1)
                cfgs["vnreject"] = BacktestConfig(
                    initial_cash=cash, base_currency=ccy, markets=mk1, rounding="reject"
                )
                d0 = datetime.fromtimestamp(data.timeline[30] / 1e9, UTC).date()
                d1 = datetime.fromtimestamp(data.timeline[70] / 1e9, UTC).date()
                acts = (
                    CorporateAction(syms[0], d0, ActionType.CASH_DIVIDEND, D(200)),
                    CorporateAction(syms[-1], d1, ActionType.SPLIT, D(2)),
                    CorporateAction(syms[0], d1, ActionType.STOCK_DIVIDEND, D("0.1")),
                )
                uni = Universe(
                    [Listing(syms[0], "vn.hose", start=date(2025, 1, 1), end=d1, delist_value=None)]
                    + [Listing(s, "vn.hose", start=date(2025, 1, 1)) for s in syms[1:]]
                )
                cfgs["vn_ca_uni"] = BacktestConfig(
                    initial_cash=cash,
                    base_currency=ccy,
                    markets=mk,
                    corporate_actions=acts,
                    universe=uni,
                    dividend_tax=D("0.05"),
                )
                cfgs["vn_ca_reinv"] = BacktestConfig(
                    initial_cash=cash,
                    base_currency=ccy,
                    markets=mk1,
                    corporate_actions=acts,
                    reinvest_dividends=True,
                )
            else:
                d0 = datetime.fromtimestamp(data.timeline[30] / 1e9, UTC).date()
                d1 = datetime.fromtimestamp(data.timeline[70] / 1e9, UTC).date()
                acts = (
                    CorporateAction(syms[0], d0, ActionType.CASH_DIVIDEND, D("1.5")),
                    CorporateAction(syms[-1], d1, ActionType.SPLIT, D(2)),
                )
                uni = Universe(
                    [Listing(syms[0], "us", start=date(2025, 1, 1), end=d1, delist_value=D(0))]
                    + [Listing(s, "us", start=date(2025, 3, 1)) for s in syms[1:]]
                )
                cfgs["ca"] = BacktestConfig(initial_cash=cash, corporate_actions=acts)
                cfgs["uni"] = BacktestConfig(
                    initial_cash=cash, universe=uni, corporate_actions=acts
                )
                cfgs["maxpart"] = BacktestConfig(initial_cash=cash, max_participation=D("0.0001"))
            for cname, cfg in cfgs.items():
                for sname, mk_s in strategies():
                    key = f"seed{seed}/vn={vn}/{cname}/{sname}"
                    try:
                        res = run_backtest(data, insts, mk_s(), cfg)
                        out[key] = digest(res) + (len(res.fills),)
                    except Exception as e:
                        out[key] = f"EXC {type(e).__name__}: {e}"[:200]
    json.dump(out, open(sys.argv[1], "w"), indent=0, sort_keys=True)
    nf = sum(1 for v in out.values() if isinstance(v, tuple) and v[2] > 0)
    print(
        len(out),
        "cases;",
        nf,
        "with fills;",
        sum(1 for v in out.values() if isinstance(v, str)),
        "exceptions",
    )


if __name__ == "__main__":
    main()
