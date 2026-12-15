"""Measure ``stat_arb_pca`` and ``pairs_trading`` net of costs, with the deflated Sharpe ratio.

Two modes (run from the repository root; stdlib plus VietQuant only):

    uv run --no-sync python examples/statarb/measure_statarb.py synthetic
    uv run --no-sync python examples/statarb/measure_statarb.py csv PRICES.csv \
        --sectors SECTORS.json --factor SPY

``synthetic`` builds seeded worlds with a planted mean-reverting component (and the same worlds
without it as a control), runs a parameter grid on seed 0, deflates the best Sharpe ratio by the
size of that grid and repeats the selected and the default configuration on seeds 1..N without
any further selection.  ``csv`` reads a wide file of adjusted closes (``date,SYM1,SYM2,...``),
runs a small grid on the whole sample and reports the same quantities; ``--sectors`` is a JSON
object symbol -> sector (pairs are formed inside a sector), ``--factor`` a symbol of the file
used as the ETF factor of the second ``stat_arb_pca`` variant.

Every run charges a commission of ``--bps`` basis points per side (Avellaneda and Lee assume 5)
on top of the engine's fills, which happen at the open of the bar after the decision; the
synthetic bars open at the previous close (no gap noise), so fills are at the decision close.
Sharpe ratios are annualised from daily equity returns; the deflated Sharpe ratio is
``vietquant.analytics.deflated_sharpe_ratio`` with ``n_trials`` equal to the number of
configurations run on that data and ``sr_variance`` their per-period Sharpe variance.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from datetime import UTC, datetime
from decimal import Decimal as D

from vietquant.analytics import (
    deflated_sharpe_ratio,
    excess_kurtosis,
    max_drawdown,
    skewness,
)
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BpsCommission
from vietquant.backtest.statarb import PairsTrading, StatArbPCA
from vietquant.core.domain import NS_PER_DAY, AssetClass, Instrument
from vietquant.portfolio.statarb import select_pairs
from vietquant.synth.scenarios import to_market_data

START = datetime(2020, 1, 1, tzinfo=UTC)
YEAR = 252.0


# ------------------------------------------------------------------------------------ worlds
def world_pca(
    n: int, t: int, seed: int, planted: bool = True, phi: float = 0.9
) -> list[list[float]]:
    """``n`` stocks on two common factors; planted: each also carries an OU deviation with
    stationary sd 1.5% and half-life ``ln 2 / -ln(phi)`` bars that its returns undo."""
    rng = random.Random(seed)
    loads = [[rng.uniform(0.5, 1.5), rng.gauss(0, 0.7)] for _ in range(n)]
    sig = 0.015 * math.sqrt(1 - phi * phi)
    dev = [0.0] * n
    paths = [[100.0] for _ in range(n)]
    for _ in range(t - 1):
        f = (rng.gauss(0, 0.010), rng.gauss(0, 0.006))
        for i in range(n):
            r = loads[i][0] * f[0] + loads[i][1] * f[1] + rng.gauss(0, 0.004)
            if planted:
                new = phi * dev[i] + sig * rng.gauss(0, 1)
                r += new - dev[i]
                dev[i] = new
            paths[i].append(paths[i][-1] * math.exp(r))
    return paths


def world_pairs(
    n: int,
    t: int,
    seed: int,
    planted: tuple[tuple[int, int, float], ...] = ((0, 1, 1.0), (2, 3, 0.8)),
    phi: float = 0.8,
) -> list[list[float]]:
    """Random-walk log prices with a common shock (daily sd 1.2% idiosyncratic, 0.8% common);
    each planted ``(a, b, beta)`` has ``log P_a = beta log P_b + OU`` (sd 3%, AR(1) ``phi``)."""
    rng = random.Random(seed)
    base = math.log(100.0)
    logs = [[base] for _ in range(n)]
    for _ in range(t - 1):
        m = rng.gauss(0, 0.008)
        for i in range(n):
            logs[i].append(logs[i][-1] + m + rng.gauss(0, 0.012))
    sig = 0.03 * math.sqrt(1 - phi * phi)
    for a, b, beta in planted:
        u = 0.0
        for j in range(t):
            u = phi * u + sig * rng.gauss(0, 1)
            logs[a][j] = base + beta * (logs[b][j] - base) + u
    return [[math.exp(v) for v in path] for path in logs]


# ------------------------------------------------------------------------------------ running
def market(paths: list[list[float]], symbols: list[str]):
    data = to_market_data(
        paths, symbols, START, NS_PER_DAY, gap_noise=0.0, wick=0.0, tick_size="0.000001"
    )
    inst = {
        s: Instrument(s, AssetClass.EQUITY, tick_size=D("0.000001"), lot_size=D("0.01"))
        for s in symbols
    }
    return data, inst


def run(data, inst, strategy, bps: float) -> dict:
    cfg = BacktestConfig(
        initial_cash=D(1_000_000), max_leverage=D(20), cost=BpsCommission(D(str(bps)))
    )
    t0 = time.time()
    result = run_backtest(data, inst, strategy, cfg)
    eq = [float(x) for x in result.equity]
    rets = [eq[i] / eq[i - 1] - 1.0 for i in range(1, len(eq))]
    traded = sum(float(f.quantity * f.price) for f in result.fills)
    return {
        "rets": rets,
        "seconds": time.time() - t0,
        "turnover": traded / (sum(eq) / len(eq)) / (len(rets) / YEAR),
        "fills": len(result.fills),
        "formed": (
            None
            if not hasattr(strategy, "formations")
            else (
                sum(1 for _, p in strategy.formations if p),
                len(strategy.formations),
                sum(len(p) for _, p in strategy.formations),
            )
        ),
        "max_dd": max_drawdown(eq)[0],
    }


def sharpe(rets: list[float]) -> float:
    n = len(rets)
    mean = sum(rets) / n
    var = sum((r - mean) ** 2 for r in rets) / (n - 1)
    return mean / math.sqrt(var) * math.sqrt(YEAR) if var > 0 else 0.0


def summary(rets: list[float]) -> dict:
    n = len(rets)
    mean = sum(rets) / n
    sd = math.sqrt(sum((r - mean) ** 2 for r in rets) / (n - 1))
    return {
        "sharpe": sharpe(rets),
        "ann_return": mean * YEAR,
        "ann_vol": sd * math.sqrt(YEAR),
        "n": n,
    }


def deflate(trials: list[list[float]], best: int) -> dict:
    """Deflated Sharpe ratio of trial ``best`` against all ``trials`` (daily return series)."""
    per = [
        sum(r) / len(r) / math.sqrt(sum((x - sum(r) / len(r)) ** 2 for x in r) / (len(r) - 1))
        for r in trials
    ]
    mean = sum(per) / len(per)
    var = sum((s - mean) ** 2 for s in per) / max(len(per) - 1, 1)
    r = trials[best]
    dsr = deflated_sharpe_ratio(
        per[best], len(r), skewness(r) or 0.0, (excess_kurtosis(r) or 0.0) + 3.0, len(trials), var
    )
    return {"n_trials": len(trials), "sr_variance": var, "dsr": dsr}


def fmt(x: float | None, digits: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


# ------------------------------------------------------------------------------------ grids
def pca_grid() -> list[tuple[str, dict]]:
    out = []
    for k in (1, 2, 3):
        for s in (1.0, 1.25, 1.5):
            for look in (40, 60):
                kw = {"n_factors": k, "buy_open": s, "sell_open": s, "lookback": look}
                out.append((f"k={k} open={s} look={look}", kw))
    return out


def pairs_grid() -> list[tuple[str, dict]]:
    out = []
    for method in ("coint", "ssd"):
        for z in (1.5, 2.0, 2.5):
            out.append((f"{method} z={z}", {"method": method, "entry_z": z}))
        for bands in ("bertram", "leung_li"):
            out.append((f"{method} {bands}", {"method": method, "bands": bands}))
        out.append((f"{method} kalman z=2", {"method": method, "hedge": "kalman"}))
    return out


def study(name, make, grid, data_for, seeds, bps, default_kw):
    """Grid on seed 0, deflate, then the best and the default config on ``seeds``."""
    print(f"\n### {name}\n")
    data, inst = data_for(0)
    results = []
    for label, kw in grid:
        res = run(data, inst, make(**kw), bps)
        results.append((label, kw, res))
    trials = [r["rets"] for _, _, r in results]
    best = max(range(len(results)), key=lambda i: sharpe(trials[i]))
    d = deflate(trials, best)
    print(f"Grid on seed 0, {bps:g} bps per side, {len(grid)} configurations:\n")
    print("| configuration | net Sharpe | ann. return | turnover (x/yr) | max drawdown |")
    print("|---|---|---|---|---|")
    for i, (label, _, r) in enumerate(results):
        s = summary(r["rets"])
        mark = " (best)" if i == best else ""
        print(
            f"| {label}{mark} | {s['sharpe']:.2f} | {s['ann_return']:.1%} | "
            f"{r['turnover']:.1f} | {r['max_dd']:.1%} |"
        )
    print(
        f"\nBest: {results[best][0]}; deflated Sharpe ratio {fmt(d['dsr'], 3)} with "
        f"n_trials = {d['n_trials']}, sr_variance = {d['sr_variance']:.2e} (per-period)."
    )
    print(f"\nHeld-out seeds {seeds[0]}..{seeds[-1]}, no further selection:\n")
    print("| config | seed | gross Sharpe | net Sharpe | planted-free control net Sharpe |")
    print("|---|---|---|---|---|")
    for label, kw in (("selected: " + results[best][0], results[best][1]), ("default", default_kw)):
        for seed in seeds:
            d1, i1 = data_for(seed)
            d0, i0 = data_for(seed, planted=False)
            gross = sharpe(run(d1, i1, make(**kw), 0.0)["rets"])
            net = sharpe(run(d1, i1, make(**kw), bps)["rets"])
            ctrl = sharpe(run(d0, i0, make(**kw), bps)["rets"])
            print(f"| {label} | {seed} | {gross:.2f} | {net:.2f} | {ctrl:.2f} |")


def guard_power(formation: int = 250, n: int = 12, draws: int = 40) -> None:
    """How often the Benjamini-Hochberg guard keeps the planted pair, and how often it
    returns a pair on a universe of random walks."""
    print("\n### Multiple-testing guard\n")
    print(
        f"{draws} independent formation windows of {formation} bars, {n} symbols, one planted "
        "pair (beta 1, 3% OU spread); `fdr=0.05`.\n"
    )
    print(
        "| AR(1) phi of the spread | half-life (bars) | planted pair kept | "
        "unguarded rank-1 is planted |"
    )
    print("|---|---|---|---|")
    for phi in (0.95, 0.9, 0.85, 0.8, 0.7):
        kept = top = 0
        for seed in range(draws):
            paths = world_pairs(n, formation, 1000 + seed, planted=((0, 1, 1.0),), phi=phi)
            prices = {f"S{i}": p for i, p in enumerate(paths)}
            guarded = select_pairs(prices, method="coint", fdr=0.05)
            kept += any({q.a, q.b} == {"S0", "S1"} for q in guarded)
            free = select_pairs(prices, method="coint", fdr=None, top=1)
            top += bool(free) and {free[0].a, free[0].b} == {"S0", "S1"}
        print(f"| {phi} | {math.log(2) / -math.log(phi):.1f} | {kept}/{draws} | {top}/{draws} |")
    false = unguarded = ssd = 0
    for seed in range(draws):
        paths = world_pairs(n, formation, 2000 + seed, planted=())
        prices = {f"S{i}": p for i, p in enumerate(paths)}
        false += bool(select_pairs(prices, method="coint", fdr=0.05))
        unguarded += len(select_pairs(prices, method="coint", fdr=None, top=3)) == 3
        ssd += len(select_pairs(prices, method="ssd", top=3)) == 3
    print(
        f"\nRandom walks only (no planted pair), same {draws} x {n} symbols: guarded selection "
        f"returned a pair in {false}/{draws} windows; unguarded p-value ranking returned 3 pairs "
        f"in {unguarded}/{draws}; the distance method returned 3 pairs in {ssd}/{draws}."
    )


def synthetic(args: argparse.Namespace) -> None:
    seeds = list(range(1, args.seeds + 1))
    symbols = [f"S{i:02d}" for i in range(args.n_pca)]

    def pca_data(seed: int, planted: bool = True):
        return market(world_pca(args.n_pca, args.t, seed, planted), symbols)

    study(
        f"stat_arb_pca on a planted OU residual world (N={args.n_pca}, T={args.t})",
        lambda **kw: StatArbPCA(**kw),
        pca_grid(),
        pca_data,
        seeds,
        args.bps,
        {},
    )
    psyms = [f"P{i:02d}" for i in range(args.n_pairs)]

    def pairs_data(seed: int, planted: bool = True):
        planted_pairs = ((0, 1, 1.0), (2, 3, 0.8)) if planted else ()
        return market(world_pairs(args.n_pairs, args.t_pairs, seed, planted_pairs), psyms)

    study(
        f"pairs_trading on a planted cointegration world (N={args.n_pairs}, T={args.t_pairs})",
        lambda **kw: PairsTrading(formation=250, trading=125, top=2, **kw),
        pairs_grid(),
        pairs_data,
        seeds,
        args.bps,
        {},
    )
    guard_power()


def read_csv(path: str) -> tuple[list[str], list[str], list[list[float]]]:
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    symbols = rows[0][1:]
    dates = [r[0] for r in rows[1:]]
    paths = [[float(r[i + 1]) for r in rows[1:]] for i in range(len(symbols))]
    return dates, symbols, paths


def real(args: argparse.Namespace) -> None:
    dates, symbols, paths = read_csv(args.csv)
    sectors = json.load(open(args.sectors)) if args.sectors else None
    data, inst = market(paths, symbols)
    print(f"\n### Real prices: {args.csv}\n")
    print(f"{len(symbols)} symbols, {len(dates)} bars, {dates[0]} to {dates[-1]}.\n")
    configs: list[tuple[str, object]] = []
    for look in (40, 60):
        for s in (1.0, 1.25):
            configs.append(
                (
                    f"stat_arb_pca pca open={s} look={look}",
                    StatArbPCA(
                        n_factors=3,
                        buy_open=s,
                        sell_open=s,
                        lookback=look,
                        refit_every=args.refit,
                        symbols=[x for x in symbols if x != args.factor],
                    ),
                )
            )
    if args.factor:
        configs.append(
            (
                "stat_arb_pca etf factor",
                StatArbPCA(factor_symbols=[args.factor], refit_every=args.refit),
            )
        )
    for method in ("coint", "ssd"):
        for z in (2.0,):
            configs.append(
                (
                    f"pairs_trading {method} z={z}",
                    PairsTrading(
                        method=method,
                        entry_z=z,
                        top=5,
                        groups=sectors,
                        symbols=[x for x in symbols if x != args.factor],
                    ),
                )
            )
        configs.append(
            (
                f"pairs_trading {method} bertram",
                PairsTrading(
                    method=method,
                    bands="bertram",
                    top=5,
                    groups=sectors,
                    symbols=[x for x in symbols if x != args.factor],
                ),
            )
        )
    configs.append(
        (
            "pairs_trading coint z=2.0 fdr off",
            PairsTrading(
                method="coint",
                fdr=None,
                top=5,
                groups=sectors,
                symbols=[x for x in symbols if x != args.factor],
            ),
        )
    )
    results = []
    for label, strat in configs:
        results.append(
            (
                label,
                run(data, inst, strat, args.bps),
                run(data, inst, strat.__class__(**strat.params), 0.0),
            )
        )
        print(f"  ran {label} in {results[-1][1]['seconds']:.0f}s", flush=True)
    print(
        f"\nNet of {args.bps:g} bps per side (gross = 0 bps), {len(configs)} configurations run:\n"
    )
    print(
        "| configuration | gross Sharpe | net Sharpe | net ann. return | ann. vol | "
        "turnover (x/yr) | fills | max drawdown | first-half net Sharpe | second-half net Sharpe |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label, net, gross in results:
        s = summary(net["rets"])
        half = len(net["rets"]) // 2
        print(
            f"| {label} | {sharpe(gross['rets']):.2f} | {s['sharpe']:.2f} | "
            f"{s['ann_return']:.1%} | {s['ann_vol']:.1%} | {net['turnover']:.1f} | "
            f"{net['fills']} | "
            f"{net['max_dd']:.1%} | {sharpe(net['rets'][:half]):.2f} | "
            f"{sharpe(net['rets'][half:]):.2f} |"
        )
    for label, net, _ in results:
        if net["formed"] is not None:
            with_pairs, total, pairs = net["formed"]
            print(f"\n{label}: pairs found in {with_pairs} of {total} formations ({pairs} pairs).")
    trials = [net["rets"] for _, net, _ in results]
    for family in ("stat_arb_pca", "pairs_trading"):
        idx = [i for i, (label, _, _) in enumerate(results) if label.startswith(family)]
        sub = [trials[i] for i in idx]
        best_local = max(range(len(sub)), key=lambda j: sharpe(sub[j]))
        d = deflate(sub, best_local)
        best = results[idx[best_local]][0]
        print(
            f"\n{family}: best net Sharpe {sharpe(sub[best_local]):.2f} ({best}); "
            f"deflated Sharpe ratio {fmt(d['dsr'], 3)} with n_trials = {d['n_trials']}, "
            f"sr_variance = {d['sr_variance']:.2e}."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    syn = sub.add_parser("synthetic")
    syn.add_argument("--seeds", type=int, default=5)
    syn.add_argument("--bps", type=float, default=5.0)
    syn.add_argument("--n-pca", type=int, default=20)
    syn.add_argument("--t", type=int, default=1250)
    syn.add_argument("--n-pairs", type=int, default=12)
    syn.add_argument("--t-pairs", type=int, default=1500)
    syn.set_defaults(func=synthetic)
    csvp = sub.add_parser("csv")
    csvp.add_argument("csv")
    csvp.add_argument("--sectors")
    csvp.add_argument("--factor")
    csvp.add_argument("--bps", type=float, default=5.0)
    csvp.add_argument("--refit", type=int, default=10)
    csvp.set_defaults(func=real)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
