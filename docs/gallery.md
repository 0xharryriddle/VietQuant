---
title: Gallery
description: Dashboards, charts and reports made by VietQuant on its bundled synthetic examples.
---

# Gallery

All panels below are exported from dashboards built on the bundled synthetic examples: the [quick-start](getting-started.md) commands, and for the market, runtime, portfolio and agent views the builders in the [visualization guide](visualization.md#portfolio-runtime-market-and-agent-dashboards). Dashboards are interactive (zoom, pan, orbit, sort) and fully offline.

## Backtest analytics

![Equity against the benchmark](assets/gallery/backtest-equity.webp)

| Underwater curve | Rolling Sharpe |
|---|---|
| ![Underwater curve](assets/gallery/backtest-underwater.webp) | ![Rolling Sharpe](assets/gallery/backtest-rolling-sharpe.webp) |
| **Monthly returns** | **Return distribution** |
| ![Monthly returns](assets/gallery/backtest-monthly-returns.webp) | ![Return distribution](assets/gallery/backtest-return-distribution.webp) |
| **Allocation over time** | **Trade analysis** |
| ![Allocation](assets/gallery/backtest-allocation.webp) | ![Trade return against holding period](assets/gallery/backtest-trade-analysis.webp) |

![Price with fills](assets/gallery/backtest-price-fills.webp)

## Parameter sweeps and factor research

| Sweep heatmap | Sweep surface |
|---|---|
| ![Sweep heatmap](assets/gallery/sweep-heatmap.webp) | ![3-D sweep surface](assets/gallery/sweep-surface.webp) |
| **Quantile mean returns** | **IC decay by horizon** |
| ![Quantile mean returns](assets/gallery/factor-quantile-returns.webp) | ![IC decay](assets/gallery/factor-ic-decay.webp) |

## Market regimes

![Price with causal regime bands](assets/gallery/regime-price-bands.webp)

![HMM state probabilities](assets/gallery/regime-hmm-probabilities.webp)

| ACF of returns | ACF of absolute returns |
|---|---|
| ![ACF of returns](assets/gallery/regime-acf-returns.webp) | ![ACF of absolute returns](assets/gallery/regime-acf-abs-returns.webp) |
| **Transition matrix** | **Spell durations against indicator lag** |
| ![Regime transition matrix](assets/gallery/regime-transition-matrix.webp) | ![Spell durations](assets/gallery/regime-spell-durations.webp) |
| **Whipsaw with and without hysteresis** | **Causal against look-ahead labels** |
| ![Whipsaw](assets/gallery/regime-whipsaw.webp) | ![Look-ahead comparison](assets/gallery/regime-lookahead.webp) |

![Equity under the four uses of a regime](assets/gallery/regime-four-uses.webp)

## Trade-level analysis and filter validation

| R-multiple by indicator bin | Mean R by two indicators |
|---|---|
| ![R by indicator bin with bootstrap CIs](assets/gallery/trades-r-by-bin.webp) | ![2-D heatmap of mean R](assets/gallery/trades-heatmap.webp) |
| **MAE against MFE** | **Threshold curve** |
| ![MAE against MFE](assets/gallery/trades-mae-mfe.webp) | ![Plateau-smoothed threshold curve](assets/gallery/validation-threshold-curve.webp) |
| **Walk-forward, out of sample** | **Random-filter benchmark** |
| ![Stitched out-of-sample equity](assets/gallery/validation-walk-forward.webp) | ![Random-filter benchmark](assets/gallery/validation-random-filters.webp) |

## Order book and market making

| 3-D order book | Cumulative depth |
|---|---|
| ![3-D order book](assets/gallery/book-3d.webp) | ![Cumulative depth](assets/gallery/book-depth.webp) |

![Liquidity heatmap](assets/gallery/book-liquidity-heatmap.webp)

![Avellaneda–Stoikov quotes on the mid](assets/gallery/book-maker-quotes.webp)

| Volume profile | Maker P&L decomposition |
|---|---|
| ![Volume profile](assets/gallery/book-volume-profile.webp) | ![Maker P&L decomposition](assets/gallery/book-maker-pnl.webp) |

## Reinforcement learning

![RL experiment dashboard](assets/viz-rl.webp)

| Mean test return against baselines | Per-episode test returns |
|---|---|
| ![Mean test return with confidence intervals](assets/gallery/rl-test-returns.webp) | ![Per-episode test returns](assets/gallery/rl-episode-returns.webp) |

![Execution episode: agent against TWAP, aggressive and passive baselines](assets/gallery/rl-execution-rollout.webp)

![Action distribution of the agent against a baseline](assets/gallery/rl-action-distribution.webp)

![Portfolio episode: agent against equal weight and inverse volatility](assets/gallery/rl-portfolio-rollout.webp)

![Market-making episode: agent against Avellaneda–Stoikov and fixed-spread quoting](assets/gallery/rl-market-making-rollout.webp)

![Deep hedging: a CEM hedger against Black–Scholes delta, Whalley–Wilmott, Leland and no hedge under 0.2% costs](assets/gallery/viz-rl-hedging.webp)

![RL walk-forward: per-fold returns and stitched out-of-sample equity of a retrained agent against buy-and-hold and flat](assets/gallery/viz-rl-walk-forward.webp)

![Offline RL: importance-sampling, doubly robust and fitted-Q estimates against the online truth, with effective sample sizes](assets/gallery/viz-rl-offline.webp)

![Hyperband tuning: score against budget per bracket and a selection-bias report](assets/gallery/viz-rl-tune.webp)

![Multi-agent training: two learning market makers among a trader, with spread, depth and volatility per round](assets/gallery/viz-rl-marl.webp)

## Market rules

![HOSE in 2026: official closures, session phases, the tick ladder and the ±7% price band around a 48,000 VND reference](assets/gallery/viz-markets.webp)

## Trading runtime

![A momentum backtest on the event runtime: a daily loss limit arms the kill switch (dashed line) and later orders are rejected](assets/gallery/viz-runtime.webp)

## Portfolio construction

![Eight synthetic sectors: efficient frontier with six optimisers, HRP-ordered correlations, weights, risk contributions and factor risk decomposition](assets/gallery/viz-portfolio.webp)

## Agent-based market

![A simulated multi-agent market: spread, imbalance and order flow, fat-tailed returns against a normal fit, and autocorrelation of absolute returns above the white-noise band](assets/gallery/viz-agents.webp)

## Data quality

![Data-quality dashboard](assets/viz-dataset.webp)

## Research Cards, registry and leaderboard

See the [home page](index.md#published-evidence) and the live [registry](https://0xharryriddle.github.io/VietQuant/research/) and [leaderboard](https://0xharryriddle.github.io/VietQuant/leaderboard/).
