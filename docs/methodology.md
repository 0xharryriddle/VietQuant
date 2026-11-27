# Methodology and limitations

VietQuant helps you test ideas honestly. It cannot make a simulation tell you what would have happened in a real market. Read this page before you interpret any number.

## What the simulators model

| Component | Modeled | Not modeled |
|---|---|---|
| Bar backtest | Next-bar execution, market, limit, stop, stop-limit, trailing, bracket and OCO/OUO/OTO fills against OHLC with a selectable intrabar policy (see [orders](orders.md)), participation caps, commissions, sell taxes, fixed or square-root slippage, leverage and short limits. With market rules (`BacktestConfig.markets`, a `MarketRules` or a dated `Rulebook` per symbol): lot and tick conformance, the daily price band around the previous close (the wide band on a listing day and after a long suspension), no buys on a bar locked at the ceiling and no sells on one locked at the floor, T+n sellability per lot, session fill windows on intraday bars, the venue's fees and taxes, futures initial margin, each in the version in force on the bar's date. With corporate actions: dividends (net of tax), bonus shares and splits on the ex-date, new shares unsellable until their listing date. With a `Universe`: no orders in unlisted symbols, holdings closed at the delisting value. Opt-in account realism ([financing](financing.md)): margin-loan interest, cash interest, borrow fees and short locates, perpetual funding, T+n cash settlement with an optional advance fee, margin warnings / calls with forced `margin_call` liquidation, deposits and withdrawals with time-weighted returns, initial positions, VN30F daily variation, expiry at the final settlement price, position limits and contract rolls, rights issues (subscribe / sell / lapse), foreign-ownership room and stock-status timelines. | Queue position and fill probability at a locked limit (a bar is locked only if all four prices sit on the limit), intrabar path, auction prices and volumes (on daily bars ATO/ATC fill at the open and close), halts, broker-specific margin lists and ratios (the margin model takes yours), intraday margin calls, ex-rights price bands, tradable rights, the FOL of other investors' trades. |
| Order-book simulator | Price-time priority, Hawkes-clustered market orders, depth-dependent limit arrivals and cancels, a mean-reverting fair value, and maker inventory and P&L. | Any specific venue's rules, fees, latency or participants. Parameters are illustrative, not calibrated. |
| Synthetic data | Regime-switching factor returns with jumps, generated from a seed. | Real market history. Use it to exercise code paths, not to learn about markets. |
| RL environments | The two simulators above, with causal observations, fills after the decision, and costs in the reward. | Financing, borrow and margin in the bar environments; any reaction of the order flow to the agent beyond the liquidity it consumes. |

## Avoid common biases

VietQuant turns the common biases into checks the code enforces where it can. The [Trap Bench](trapbench.md) runs each one as a synthetic trap with an independent oracle, and grades VietQuant and other frameworks on it.

- **Look-ahead.** The engine enforces next-bar fills, but your inputs must be point-in-time too. Give `compute_features` a [`Universe`](data.md#point-in-time-universe-and-fundamentals) and a `FundamentalStore`: rows are restricted to the symbols listed (or index members) on each date, and fundamentals join on their announcement time (`available_at`), not the fiscal period end. `audit_lookahead` flags any value used before it was published.
- **Survivorship.** Include delisted symbols for the periods they traded and give the engine a `Universe`: orders in unlisted symbols are rejected and a holding is closed at its `delist_value` when the listing ends. A universe of current listings overstates returns.
- **Overfitting.** Every trial counts, not just the ones in one sweep. Open a [`Study`](studies.md) and record every backtest, sweep point, model and agent run in it: its report deflates the best Sharpe by the number of trials actually run (deflated Sharpe ratio) and estimates the probability of backtest overfitting (CSCV/PBO). Sweeps also report a per-sweep deflated Sharpe. Treat a high Sharpe with a low deflated probability as noise.
- **Holdout reuse.** Seal the final period with `Study.seal`; research sees only `research_view(data)`, and `open_lockbox` evaluates one frozen config on the sealed period once. A second opening raises `LockboxSpent`, or, if forced, marks the study contaminated in every later report.
- **AI agents.** An agent with a backtest tool searches faster than any person and reports the best result. Run agents through the [MCP server](mcp.md): every backtest it runs is a recorded trial, the trial budget is enforced, the lockbox stays invisible, and every result carries its config hash and data fingerprint.
- **Costs.** Run the same idea under several cost and slippage assumptions. A result that disappears at realistic costs is not a result.
- **Revisions.** For fundamental or macro data, use the temporal research tools or `FundamentalStore`, which select the revision that was available at each decision time.
- **Data snooping.** Scanning many indicators, bins or thresholds will find something that looks significant on pure noise. Use the Benjamini–Hochberg flags in binned trade analysis, and count every variant you tried.
- **Regime filters.** A filter that keeps you out of the market lowers risk whether or not it has skill. Select thresholds on a plateau rather than a peak, validate the filter with an anchored walk-forward, compare it with random filters of the same exposure, and evaluate the holdout once. See [market regimes](regimes.md).
- **Reinforcement learning.** An agent can overfit one price path as easily as a parameter sweep can. Train and test on disjoint periods (or seed ranges), compare with rule baselines on identical episodes, and do not choose hyper-parameters on the test set. Test windows drawn from one period overlap, so their confidence intervals are optimistic. See [reinforcement learning](rl.md).

## Report a result

State the data source and period, the universe rule (point-in-time or not), the config (it is a complete, reproducible description of the run), the costs assumed, how many variants you tried (the study's trial count), the deflated Sharpe ratio and PBO, and whether the lockbox was opened more than once. Publish negative results too.

## No investment advice

Nothing VietQuant produces is investment advice or a forecast. Backtests, simulators and paper trading are not evidence of tradable performance. Broker adapters can reach real accounts only in `live` mode with both `--live` and an acknowledgement in the node config (see [live trading](live.md)); they have not been exercised against real accounts. The software is provided "AS IS" under the [Apache License 2.0](../LICENSE).
