"""Momentum upgrades on seeded synthetic worlds: crash guard, residual momentum, value blend.

Every world is simulated from a seed and the effects are planted by construction (market panics,
market betas, slow idiosyncratic drifts that carry momentum, a weak pull of each stock's
idiosyncratic level back to zero).  The numbers say what the code does on such a world, not what a
strategy would earn.  Each variant trades monthly at 10 bps per unit of turnover; Sharpe ratios are
net of that cost, annualised, over the dates on which every variant has weights.

    uv run python examples/fund/momentum_study.py --world moderate --seeds 20
"""

from __future__ import annotations

import argparse
import math
import random
import statistics

from vietquant.analytics import (
    deflated_sharpe_ratio,
    excess_kurtosis,
    haircut_sharpe,
    skewness,
)
from vietquant.fund.momentum import (
    dynamic_momentum_weights,
    residual_momentum_weights,
    value_momentum_weights,
)
from vietquant.fund.signals import Weights, backtest_weights, cross_sectional_momentum

N_STOCKS, N_DAYS, PERIODS = 30, 2900, 252
COST_BPS, REBALANCE = 10.0, 21
# (calm, bear, rebound) episode lengths in days
WORLDS = {
    "harsh": ((250, 500), (80, 140), (40, 70)),
    "moderate": ((400, 800), (60, 100), (30, 50)),
}
PANIC = {"harsh": (-0.003, 0.007), "moderate": (-0.0025, 0.006)}  # bear and rebound drift per day


def world(seed: int, name: str) -> dict[str, list[float | None]]:
    """Market regimes of calm, bear and rebound; stock = beta * market + idiosyncratic return."""
    rng = random.Random(seed)
    calm, bear, rebound = WORLDS[name]
    bear_drift, rebound_drift = PANIC[name]
    market: list[float] = []
    while len(market) < N_DAYS:
        for span, drift, vol in (
            (calm, 0.0005, 0.008),
            (bear, bear_drift, 0.020),
            (rebound, rebound_drift, 0.028),
        ):
            market.extend(rng.gauss(drift, vol) for _ in range(rng.randint(*span)))
    beta = [0.4 + 1.2 * i / (N_STOCKS - 1) for i in range(N_STOCKS)]
    drift, level = [0.0] * N_STOCKS, [0.0] * N_STOCKS
    panel: dict[str, list[float | None]] = {f"S{i:02d}": [] for i in range(N_STOCKS)}
    for t in range(N_DAYS):
        for i, column in enumerate(panel.values()):
            drift[i] = 0.99 * drift[i] + rng.gauss(0.0, 0.00012)  # slow idiosyncratic trend
            idio = drift[i] - level[i] / 1500 + rng.gauss(0.0, 0.009)  # weak pull back to zero
            level[i] += idio
            column.append(max(-0.5, beta[i] * market[t] + idio))
    return panel


def variants(panel: dict[str, list[float | None]]) -> dict[str, list[Weights]]:
    guard = {"vol_target": 0.15}
    return {
        "momentum 12-1": cross_sectional_momentum(panel, 252, 21, 2.0),
        "crash guard (paper)": dynamic_momentum_weights(panel, 252, 21, 2.0, **guard),
        "crash guard, floor 0": dynamic_momentum_weights(
            panel, 252, 21, 2.0, min_scale=0.0, **guard
        ),
        "residual momentum": residual_momentum_weights(panel, None, 756, 252, 21, 2.0),
        "value (5y)": value_momentum_weights(panel, 252, 21, weights=(1.0, 0.0), gross=2.0),
        "value + momentum": value_momentum_weights(panel, 252, 21, gross=2.0),
    }


def sharpe(returns: list[float]) -> float:
    return statistics.fmean(returns) / statistics.stdev(returns) * math.sqrt(PERIODS)


def run(name: str, seeds: int) -> None:
    net: dict[str, list[float]] = {}
    gross: dict[str, list[float]] = {}
    turnover: dict[str, list[float]] = {}
    value_momentum_corr: list[float] = []
    deflated: list[float] = []
    haircut: list[float] = []
    for seed in range(1, seeds + 1):
        panel = world(seed, name)
        books = variants(panel)
        start = max(next(t for t, w in enumerate(ws) if w) for ws in books.values())
        results = {}
        for label, weights in books.items():
            schedule = [w if t % REBALANCE == 0 else None for t, w in enumerate(weights)]
            bt = backtest_weights(panel, schedule, cost_bps=COST_BPS)
            results[label] = bt
            net.setdefault(label, []).append(sharpe(bt.returns[start:]))
            gross.setdefault(label, []).append(sharpe(bt.gross_returns[start:]))
            turnover.setdefault(label, []).append(
                sum(bt.turnover[start:]) / (len(bt.returns) - start) * PERIODS
            )
        value = results["value (5y)"].gross_returns[start:]
        momentum = results["momentum 12-1"].gross_returns[start:]
        value_momentum_corr.append(statistics.correlation(value, momentum))
        # six variants were tried on this world: deflate and haircut the best of them
        per_period = {k: statistics.fmean(v.returns[start:]) / statistics.stdev(v.returns[start:])
                      for k, v in results.items()}  # fmt: skip
        best = max(per_period, key=per_period.__getitem__)
        series = results[best].returns[start:]
        spread = statistics.variance(per_period.values())
        dsr = deflated_sharpe_ratio(
            per_period[best],
            len(series),
            skewness(series) or 0.0,
            (excess_kurtosis(series) or 0.0) + 3.0,
            len(per_period),
            spread,
        )
        deflated.append(dsr if dsr is not None else float("nan"))
        cut = haircut_sharpe(per_period[best], len(series), len(per_period), method="bhy")
        haircut.append((cut["adjusted_sharpe"] or 0.0) * math.sqrt(PERIODS))
    print(f"world={name}, {seeds} seeds, {N_STOCKS} stocks, {N_DAYS} days, cost {COST_BPS} bps")
    head = ("variant", "net mean", "median", ">0", "gross", "turnover/yr")
    print(f"{head[0]:22s} {head[1]:>9s} {head[2]:>7s} {head[3]:>5s} {head[4]:>6s} {head[5]:>12s}")
    for label in net:
        positive = sum(x > 0 for x in net[label])
        print(
            f"{label:22s} {statistics.fmean(net[label]):9.2f} {statistics.median(net[label]):7.2f}"
            f" {positive:3d}/{seeds} {statistics.fmean(gross[label]):6.2f}"
            f" {statistics.fmean(turnover[label]):12.1f}"
        )
    corr = statistics.fmean(value_momentum_corr)
    print(f"mean correlation of value and momentum returns: {corr:.2f}")
    print(
        f"best of {len(net)} variants per seed: median DSR {statistics.median(deflated):.3f}, "
        f"median BHY-haircut Sharpe {statistics.median(haircut):.2f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--world", choices=sorted(WORLDS), default="moderate")
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()
    run(args.world, args.seeds)
