"""Time the other frameworks on the shared workloads and write the merged result files.

Run with the external environment (never a project dependency)::

    $TMPDIR/vq-ext/.venv/bin/python benchmarks/speed/bench_external.py --date YYYY-MM-DD

It reads ``results/raw-<date>-vietquant.json`` (from ``bench_vietquant.py``) and writes
``results/<date>.json`` and ``results/<date>.md``: timings, speed ratios versus VietQuant and
the trade-count / final-equity cross-check against VietQuant.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import platform
import sys
import time
import warnings
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_vietquant import (
    EVENT_WORKLOADS,
    FAST,
    INITIAL_CASH,
    RESULTS,
    SIZE,
    SLOW,
    SWEEP_BARS,
    SWEEP_DATASET,
    SWEEP_FAST,
    SWEEP_INITIAL_CASH,
    SWEEP_SLOW,
    read_csv,
    time_runs,
)

HOUR_NS = 3_600_000_000_000
EQUITY_TOLERANCE = 1.0  # dollars on 1e8 of capital: float rounding only


def frames(stem: str) -> tuple[dict[str, Any], float]:
    """One OHLCV DataFrame per symbol indexed by UTC timestamp; also the build time."""
    import pandas as pd

    start = time.perf_counter()
    out = {}
    for sym, cols in read_csv(stem).items():
        df = pd.DataFrame(
            {k.capitalize(): v for k, v in cols.items() if k != "ts"},
            index=pd.DatetimeIndex(pd.to_datetime(cols["ts"], utc=True).tz_localize(None)),
        )
        out[sym] = df
    return out, time.perf_counter() - start


def row(framework: str, workload: str, variant: str, bars: int, timing: dict, **extra: Any) -> dict:
    return {
        "framework": framework,
        "workload": workload,
        "variant": variant,
        "bars": bars,
        **timing,
        **extra,
    }


# --------------------------------------------------------------------------- backtrader
def bench_backtrader(label: str) -> dict[str, Any]:
    import backtrader as bt

    stem, n, periods = EVENT_WORKLOADS[label]
    dfs, convert = frames(stem)

    class Sma(bt.Strategy):
        def __init__(self) -> None:
            self.sig = {
                d: bt.ind.SMA(d.close, period=FAST) > bt.ind.SMA(d.close, period=SLOW)
                for d in self.datas
            }
            self.long: set = set()
            self.entries = self.exits = 0

        def next(self) -> None:
            for d in self.datas:
                want = bool(self.sig[d][0])
                if want == (d in self.long):
                    continue
                if want:
                    self.buy(data=d, size=SIZE)
                    self.long.add(d)
                else:
                    self.sell(data=d, size=SIZE)
                    self.long.discard(d)

        def notify_order(self, order: Any) -> None:
            if order.status == order.Completed:
                if order.isbuy():
                    self.entries += 1
                else:
                    self.exits += 1

    def run() -> Any:
        cerebro = bt.Cerebro(stdstats=False)
        cerebro.broker.setcash(float(INITIAL_CASH))
        cerebro.broker.setcommission(commission=0.0)
        for sym, df in dfs.items():
            cerebro.adddata(bt.feeds.PandasData(dataname=df.rename(columns=str.lower)), name=sym)
        cerebro.addstrategy(Sma)
        strat = cerebro.run()[0]
        return strat.entries, strat.exits, cerebro.broker.getvalue()

    timing, (entries, exits, equity) = time_runs(run)
    return row(
        "backtrader",
        label,
        "Cerebro, default broker (market orders fill at the next open), preloaded feeds; "
        "feed objects are built inside the timed run",
        n * periods,
        timing,
        convert_seconds=convert,
        entries=entries,
        exits=exits,
        final_equity=float(equity),
    )


# --------------------------------------------------------------------------- backtesting.py
def bench_backtesting(label: str) -> dict[str, Any]:
    from backtesting import Backtest, Strategy

    stem, n, periods = EVENT_WORKLOADS[label]
    dfs, convert = frames(stem)

    def scaled_sum(values: Any, window: int, scale: int) -> Any:
        # Rolling sums of integer cents are exact in float64.  A rolling *mean* is not: on this
        # tick-grid data SMA(10) and SMA(50) tie exactly on some bars (S023 here), and pandas'
        # incremental rolling mean rounds the tie either way.  FAST * sum_fast > SLOW * sum_slow
        # is the same test as mean_fast > mean_slow, evaluated exactly.
        import pandas as pd

        cents = pd.Series(values * 100).round()
        # backtesting.py starts calling next() one bar after the first non-NaN indicator value,
        # which would delay an entry that is already due on the first complete bar.  Zeros for
        # the warm-up give "flat until both averages exist" from bar 0, as in the others.
        out = (cents.rolling(window).sum() * scale).fillna(0.0)
        out.iloc[: SLOW - 1] = 0.0  # fast and slow both flat until the slow window is full
        return out

    class Sma(Strategy):
        def init(self) -> None:
            self.fast = self.I(scaled_sum, self.data.Close, FAST, SLOW)
            self.slow = self.I(scaled_sum, self.data.Close, SLOW, FAST)
            self.is_long = False

        def next(self) -> None:
            want = self.fast[-1] > self.slow[-1]  # NaN compares False, as in the others
            if want and not self.is_long:
                self.buy(size=SIZE)
            elif self.is_long and not want:
                self.position.close()
            self.is_long = bool(want)

    def run() -> Any:
        entries = exits = 0
        equity = 0.0
        for df in dfs.values():
            bt = Backtest(
                df,
                Sma,
                cash=float(INITIAL_CASH),
                commission=0.0,
                trade_on_close=False,
                exclusive_orders=False,
                finalize_trades=False,
            )
            with contextlib.redirect_stderr(io.StringIO()):  # tqdm progress bar, still computed
                stats = bt.run()
            closed = len(stats["_trades"])
            held = 1 if stats["_strategy"].position else 0
            entries += closed + held
            exits += closed
            equity += float(stats["Equity Final [$]"]) - INITIAL_CASH
        return entries, exits, INITIAL_CASH + equity

    timing, (entries, exits, equity) = time_runs(run)
    return row(
        "backtesting.py",
        label,
        "Backtest.run, trade_on_close=False (fills at next open)"
        + (
            ""
            if n == 1
            else f"; {n} independent single-asset runs, PnL summed (no multi-asset mode)"
        ),
        n * periods,
        timing,
        convert_seconds=convert,
        entries=entries,
        exits=exits,
        final_equity=float(equity),
    )


# --------------------------------------------------------------------------- NautilusTrader
def bench_nautilus(label: str) -> dict[str, Any]:

    import numpy as np
    import pandas as pd
    from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
    from nautilus_trader.backtest.models import LatencyModel
    from nautilus_trader.config import LoggingConfig
    from nautilus_trader.indicators import SimpleMovingAverage
    from nautilus_trader.model.currencies import USD
    from nautilus_trader.model.data import Bar, BarType, QuoteTick
    from nautilus_trader.model.enums import AccountType, OmsType, OrderSide
    from nautilus_trader.model.identifiers import Venue
    from nautilus_trader.model.objects import Money, Price, Quantity
    from nautilus_trader.persistence.wranglers import BarDataWrangler
    from nautilus_trader.test_kit.providers import TestInstrumentProvider
    from nautilus_trader.trading.strategy import Strategy

    stem, n, periods = EVENT_WORKLOADS[label]
    dfs, _ = frames(stem)
    venue = Venue("SIM")

    start = time.perf_counter()
    instruments, bars, quotes = [], [], []
    for sym, df in dfs.items():
        instrument = TestInstrumentProvider.equity(symbol=sym, venue="SIM")
        bar_type = BarType.from_str(f"{instrument.id}-1-DAY-LAST-EXTERNAL")
        # pandas 3 hands out read-only arrays; the wrangler needs writable ones
        frame = df.rename(columns=str.lower).copy()
        for c in frame.columns:
            frame[c] = np.array(frame[c].values, dtype="float64", copy=True)
        frame.index = pd.DatetimeIndex(np.array(frame.index.values).copy())
        # ts_init_delta is zero: the bar timestamp is the close time, as in the CSV
        bars.extend(BarDataWrangler(bar_type, instrument).process(frame))
        # Nautilus fills a market order at the close of the bar that triggered it.  To fill at
        # the next bar's open, each bar's open is also published as a quote an hour after the
        # previous close, and the venue gets a two-hour order latency, so the order arrives
        # after that quote and fills against it.  Bars themselves do not move the market.
        opens = frame["open"].to_numpy()
        stamps = frame.index.as_unit("ns").asi8
        for i in range(1, len(frame)):
            px = Price.from_str(f"{opens[i]:.2f}")
            quotes.append(
                QuoteTick(
                    instrument.id,
                    px,
                    px,
                    Quantity.from_int(1_000_000),
                    Quantity.from_int(1_000_000),
                    int(stamps[i - 1]) + HOUR_NS,
                    int(stamps[i - 1]) + HOUR_NS,
                )
            )
        instruments.append((instrument, bar_type))
    convert = time.perf_counter() - start

    class Sma(Strategy):
        def __init__(self, bar_types: list) -> None:
            super().__init__()
            self.bar_types = bar_types
            self.fast = {bt: SimpleMovingAverage(FAST) for bt in bar_types}
            self.slow = {bt: SimpleMovingAverage(SLOW) for bt in bar_types}
            self.long: set = set()
            self.entries = self.exits = 0

        def on_start(self) -> None:
            for bt in self.bar_types:
                self.register_indicator_for_bars(bt, self.fast[bt])
                self.register_indicator_for_bars(bt, self.slow[bt])
                self.subscribe_bars(bt)

        def on_bar(self, bar: Bar) -> None:
            bt = bar.bar_type
            if not self.slow[bt].initialized:
                return
            want = self.fast[bt].value > self.slow[bt].value
            if want == (bt in self.long):
                return
            side = OrderSide.BUY if want else OrderSide.SELL
            order = self.order_factory.market(bt.instrument_id, side, Quantity.from_int(SIZE))
            self.submit_order(order)
            (self.long.add if want else self.long.discard)(bt)

        def on_order_filled(self, event: Any) -> None:
            if event.order_side == OrderSide.BUY:
                self.entries += 1
            else:
                self.exits += 1

    def run() -> Any:
        engine = BacktestEngine(
            config=BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True))
        )
        engine.add_venue(
            venue=venue,
            oms_type=OmsType.NETTING,
            account_type=AccountType.CASH,
            base_currency=USD,
            starting_balances=[Money(INITIAL_CASH, USD)],
            bar_execution=False,
            latency_model=LatencyModel(base_latency_nanos=2 * HOUR_NS),
        )
        for instrument, _ in instruments:
            engine.add_instrument(instrument)
        engine.add_data(bars)
        engine.add_data(quotes)
        strategy = Sma([bt for _, bt in instruments])
        engine.add_strategy(strategy)
        engine.run()
        account = engine.portfolio.account(venue)
        cash = float(account.balance_total(USD).as_decimal())
        # mark open long positions to the last close
        marked = 0.0
        for instrument, bt in instruments:
            pos = sum(
                float(p.signed_qty)
                for p in engine.cache.positions_open(instrument_id=instrument.id)
            )
            if pos:
                last = engine.cache.bar(bt)
                marked += pos * float(last.close)
        result = (strategy.entries, strategy.exits, cash + marked)
        engine.dispose()
        return result

    timing, (entries, exits, equity) = time_runs(run)
    return row(
        "NautilusTrader",
        label,
        "BacktestEngine, bars drive the strategy, one open quote per bar drives fills "
        "(market orders fill at the next bar's open via a 2 h order latency), "
        "logging bypassed; engine construction is inside the timed run",
        n * periods,
        timing,
        convert_seconds=convert,
        entries=entries,
        exits=exits,
        final_equity=float(equity),
    )


# --------------------------------------------------------------------------- vectorbt sweep
def bench_vectorbt() -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import vectorbt as vbt

    dfs, convert = frames(SWEEP_DATASET)
    df = next(iter(dfs.values()))
    open_, close = df["Open"], df["Close"]
    pairs = [(f, s) for f in SWEEP_FAST for s in SWEEP_SLOW]
    fast_w, slow_w = [p[0] for p in pairs], [p[1] for p in pairs]

    def run() -> Any:
        fast = vbt.MA.run(close, window=fast_w, short_name="fast").ma
        slow = vbt.MA.run(close, window=slow_w, short_name="slow").ma
        state = fast.values > slow.values  # NaN compares False: flat until both exist
        prev = np.vstack([np.zeros((1, state.shape[1]), dtype=bool), state[:-1]])
        # the decision is made at the close, the fill is the next bar's open: shift one bar
        entries = np.vstack([np.zeros((1, state.shape[1]), bool), (state & ~prev)[:-1]])
        exits = np.vstack([np.zeros((1, state.shape[1]), bool), (~state & prev)[:-1]])
        cols = pd.RangeIndex(len(pairs), name="pair")
        pf = vbt.Portfolio.from_signals(
            open_,
            entries=pd.DataFrame(entries, index=close.index, columns=cols),
            exits=pd.DataFrame(exits, index=close.index, columns=cols),
            price=open_,
            init_cash=SWEEP_INITIAL_CASH,
            size=np.inf,
            fees=0.0,
            slippage=0.0,
            freq="D",
        )
        return pf, pf.final_value().values

    timing, (pf, finals) = time_runs(run)
    entries = pf.trades.count().values  # untimed; includes a position still open at the end
    return row(
        "vectorbt",
        "sweep_120x5000",
        "MA.run over 120 (fast, slow) pairs + Portfolio.from_signals (all-in, fills at next open)",
        len(pairs) * SWEEP_BARS,
        timing,
        convert_seconds=convert,
        parameter_sets=len(pairs),
        final_equity_by_pair={
            f"{f}/{s}": float(e) for (f, s), e in zip(pairs, finals, strict=False)
        },
        entries_by_pair={f"{f}/{s}": int(n) for (f, s), n in zip(pairs, entries, strict=False)},
    )


def sizing_reference() -> dict[str, dict[str, float]]:
    """Untimed float64 loop, two sizing rules, one signal: ``{rule: {pair: final equity}}``.

    ``close``: shares = equity / close of the signal bar (VietQuant's documented fast-engine
    model).  ``open``: shares = cash / open of the fill bar (vectorbt all-in at ``price=open``).
    Both fill at the next open, so they differ only in the overnight gap used for sizing.
    """
    import numpy as np

    cols = next(iter(read_csv(SWEEP_DATASET).values()))
    o, c = np.array(cols["open"]), np.array(cols["close"])
    csum, n = np.cumsum(np.r_[0.0, c]), len(c)
    out: dict[str, dict[str, float]] = {"close": {}, "open": {}}
    for f in SWEEP_FAST:
        for s in SWEEP_SLOW:
            state = np.zeros(n, dtype=bool)
            i = np.arange(s - 1, n)
            state[s - 1 :] = (csum[i + 1] - csum[i + 1 - f]) / f > (
                csum[i + 1] - csum[i + 1 - s]
            ) / s
            for rule in out:
                cash, shares = SWEEP_INITIAL_CASH, 0.0
                for t in range(n - 1):
                    if state[t] and shares == 0.0:
                        shares = cash / (o[t + 1] if rule == "open" else c[t])
                        cash -= shares * o[t + 1]
                    elif not state[t] and shares > 0.0:
                        cash += shares * o[t + 1]
                        shares = 0.0
                out[rule][f"{f}/{s}"] = cash + shares * c[-1]
    return out


# --------------------------------------------------------------------------- merge
def merge(
    vq: dict[str, Any], ext: list[dict[str, Any]], sizing_ref: dict | None
) -> list[dict[str, Any]]:
    rows = [dict(r) for r in vq["rows"]] + [dict(r) for r in ext]
    ref = {r["workload"]: r for r in rows if r["framework"] == "VietQuant"}
    for r in rows:
        base = ref[r["workload"]]
        r["bars_per_second"] = r["bars"] / r["best_of_3_seconds"]
        r["bars_per_second_median"] = r["bars"] / r["median_of_5_seconds"]
        # > 1 means the row is slower than VietQuant by that factor; < 1 means it is faster
        r["time_vs_vietquant"] = r["best_of_3_seconds"] / base["best_of_3_seconds"]
        r["time_vs_vietquant_median"] = r["median_of_5_seconds"] / base["median_of_5_seconds"]
        if r["workload"].startswith("event") and "cross_check" not in r:
            ok_trades = (r["entries"], r["exits"]) == (base["entries"], base["exits"])
            diff = r["final_equity"] - base["final_equity"]
            r["cross_check"] = {
                "trades_match": ok_trades,
                "final_equity_diff": diff,
                "final_equity_match": abs(diff) <= EQUITY_TOLERANCE,
            }
        elif r["workload"].startswith("sweep") and r["framework"] != "VietQuant":
            a, b = base["final_equity_by_pair"], r["final_equity_by_pair"]
            rel = {k: abs(a[k] - b[k]) / b[k] for k in a}
            worst = max(rel, key=rel.get)
            counts = [base["entries_by_pair"][k] == r["entries_by_pair"][k] for k in a]
            sizing = {}
            if sizing_ref is not None:
                sizing = {
                    "vietquant_vs_close_sizing_reference_max_rel_diff": max(
                        abs(a[k] - sizing_ref["close"][k]) / sizing_ref["close"][k] for k in a
                    ),
                    "vectorbt_vs_open_sizing_reference_max_rel_diff": max(
                        abs(b[k] - sizing_ref["open"][k]) / sizing_ref["open"][k] for k in b
                    ),
                }
            r["cross_check"] = {
                **sizing,
                "pairs": len(rel),
                "pairs_with_equal_entry_count": sum(counts),
                "median_relative_final_equity_diff": sorted(rel.values())[len(rel) // 2],
                "max_relative_final_equity_diff": rel[worst],
                "worst_pair": worst,
                "pairs_within_1e-6": sum(1 for v in rel.values() if v <= 1e-6),
            }
    return rows


def to_markdown(report: dict[str, Any]) -> str:
    m = report["machine"]
    lines = [
        f"# VietQuant speed comparison, {report['date']}",
        "",
        f"{m['cpu']}, {m['cores']} cores, {m['os']}, Python {report['python']}. "
        f"Load average at start {', '.join(f'{x:.1f}' for x in m['load_average_start'])}.",
        "",
        "VietQuant environment: "
        + ", ".join(f"{k} {v}" for k, v in report["versions"].items())
        + f". External environment (Python {report['python_external_env']}): "
        + ", ".join(f"{k} {v}" for k, v in report["external_versions"].items())
        + ".",
        "",
        "Wall time covers the run only (data loading and conversion are in the JSON). Best of the "
        "first 3 timed runs and median of 5, after one warm-up. `x VietQuant` is the row's best "
        "time divided by VietQuant's: above 1 the row is slower than VietQuant, below 1 faster.",
        "",
        "| workload | framework | bars | best of 3 (s) | median of 5 (s) | bars/s (best) "
        "| x VietQuant | entries / exits | final equity | cross-check |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in report["rows"]:
        cc = r.get("cross_check")
        if isinstance(cc, dict) and "trades_match" in cc:
            check = (
                f"trades {'match' if cc['trades_match'] else 'DIFFER'}; equity diff "
                f"{cc['final_equity_diff']:+.2f}"
            )
        elif isinstance(cc, dict):
            check = (
                f"entry counts equal on {cc['pairs_with_equal_entry_count']}/{cc['pairs']} pairs; "
                f"final equity rel diff median {cc['median_relative_final_equity_diff']:.1e}, "
                f"max {cc['max_relative_final_equity_diff']:.1e}; each matches a float64 reference "
                f"of its own sizing rule to "
                f"{cc['vietquant_vs_close_sizing_reference_max_rel_diff']:.0e}"
                f" / {cc['vectorbt_vs_open_sizing_reference_max_rel_diff']:.0e}"
            )
        else:
            check = cc or "reference"
        if "entries" in r:
            trades, equity = f"{r['entries']} / {r['exits']}", f"{r['final_equity']:,.0f}"
        else:
            trades, equity = "n/a", "per pair in JSON"
        lines.append(
            f"| {r['workload']} | {r['framework']} | {r['bars']:,} | "
            f"{r['best_of_3_seconds']:.4f} | {r['median_of_5_seconds']:.4f} | "
            f"{r['bars_per_second']:,.0f} | {r['time_vs_vietquant']:.2f} | {trades} | "
            f"{equity} | {check} |"
        )
    lines += ["", "Variants:", ""]
    lines += [f"- {r['workload']} / {r['framework']}: {r['variant']}" for r in report["rows"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    parser.add_argument("--only", action="append", help="backtrader|backtesting|nautilus|vectorbt")
    parser.add_argument("--dry", action="store_true", help="print rows, write nothing")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    vq = json.loads((RESULTS / f"raw-{args.date}-vietquant.json").read_text(encoding="utf-8"))
    chosen = set(args.only or ["backtrader", "backtesting", "nautilus", "vectorbt"])
    jobs: list[tuple[str, Any, tuple]] = []
    for label in EVENT_WORKLOADS:
        jobs += [
            ("backtrader", bench_backtrader, (label,)),
            ("backtesting", bench_backtesting, (label,)),
            ("nautilus", bench_nautilus, (label,)),
        ]
    jobs.append(("vectorbt", bench_vectorbt, ()))
    ext = []
    for name, fn, fn_args in jobs:
        if name in chosen:
            ext.append(fn(*fn_args))
            print(f"done {name} {fn_args}", file=sys.stderr)
    packages = ("backtrader", "backtesting", "nautilus_trader", "vectorbt", "numpy", "pandas")
    external = {package: metadata.version(package.replace("_", "-")) for package in packages}
    report = {
        "date": args.date,
        "machine": {**vq["machine"], "load_average_end_external": __import__("os").getloadavg()},
        "python": vq["python"],
        "python_external_env": platform.python_version(),
        "versions": vq["versions"],
        "external_versions": external,
        "protocol": {
            "warmups": 1,
            "timed_runs": 5,
            "headline": "best of the first 3 timed runs; median of all 5 also reported",
            "event_strategy": f"long {SIZE} shares while SMA({FAST}) > SMA({SLOW}) of the close",
            "initial_cash": INITIAL_CASH,
            "sweep_pairs": len(SWEEP_FAST) * len(SWEEP_SLOW),
        },
        "rows": merge(vq, ext, sizing_reference() if "vectorbt" in chosen else None),
    }
    report["machine"]["load_average_start"] = list(report["machine"]["load_average_start"])
    if args.dry:
        print(to_markdown(report))
        return
    (RESULTS / f"{args.date}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    (RESULTS / f"{args.date}.md").write_text(to_markdown(report), encoding="utf-8")
    print(f"wrote {RESULTS / args.date}.json and .md", file=sys.stderr)


if __name__ == "__main__":
    main()
