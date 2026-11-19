# Methodology and limitations

VietQuant helps you test ideas honestly. It cannot make a simulation tell you what would have happened in a real market. Read this page before you interpret any number.

## What the simulators model

| Component | Modeled | Not modeled |
|---|---|---|
| Bar backtest | Next-bar execution, market and limit fills against OHLC, participation caps, commissions, sell taxes, fixed or square-root slippage, leverage and short limits, lot and tick rounding. | Queue position, intrabar path, auctions, price limits and halts, borrow costs, margin calls, corporate actions (unless your data already includes them). |
| Order-book simulator | Price-time priority, Hawkes-clustered market orders, depth-dependent limit arrivals and cancels, a mean-reverting fair value, and maker inventory and P&L. | Any specific venue's rules, fees, latency or participants. Parameters are illustrative, not calibrated. |
| Synthetic data | Regime-switching factor returns with jumps, generated from a seed. | Real market history. Use it to exercise code paths, not to learn about markets. |
| RL environments | The two simulators above, with causal observations, fills after the decision, and costs in the reward. | Financing, borrow and margin in the bar environments; any reaction of the order flow to the agent beyond the liquidity it consumes. |

## Avoid common biases

- **Look-ahead.** The engine enforces next-bar fills, but your inputs must be point-in-time too. A CSV built from today's adjusted prices or today's index members leaks the future.
- **Survivorship.** Include delisted symbols for the periods they traded. A universe of current listings overstates returns.
- **Overfitting.** Every sweep trial counts. The summary reports a **deflated Sharpe ratio** for the selected trial, which corrects for the number of trials, plus a probabilistic Sharpe ratio and a bootstrap confidence interval. Treat a high Sharpe with a low deflated probability as noise.
- **Costs.** Run the same idea under several cost and slippage assumptions. A result that disappears at realistic costs is not a result.
- **Revisions.** For fundamental or macro data, use the temporal research tools, which select the revision that was available at each decision time.
- **Data snooping.** Scanning many indicators, bins or thresholds will find something that looks significant on pure noise. Use the Benjamini–Hochberg flags in binned trade analysis, and count every variant you tried.
- **Regime filters.** A filter that keeps you out of the market lowers risk whether or not it has skill. Select thresholds on a plateau rather than a peak, validate the filter with an anchored walk-forward, compare it with random filters of the same exposure, and evaluate the holdout once. See [market regimes](regimes.md).
- **Reinforcement learning.** An agent can overfit one price path as easily as a parameter sweep can. Train and test on disjoint periods (or seed ranges), compare with rule baselines on identical episodes, and do not choose hyper-parameters on the test set. Test windows drawn from one period overlap, so their confidence intervals are optimistic. See [reinforcement learning](rl.md).

## Report a result

State the data source and period, the universe rule, the config (it is a complete, reproducible description of the run), the costs assumed, how many variants you tried, and the deflated Sharpe ratio. Publish negative results too.

## No investment advice

VietQuant has no connection to brokers or exchanges and does not trade. Nothing it produces is investment advice or a forecast. The software is provided "AS IS" under the [Apache License 2.0](../LICENSE).
