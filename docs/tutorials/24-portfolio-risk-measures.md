---
description: "Compare minimum variance, minimum CVaR and HERC out of sample, with sector caps and whole 100-share lots."
---

# Tutorial 24: Portfolio risk measures, hierarchical allocation and whole lots

Minimum variance is the textbook default, but variance treats a rare 5% drop and a hundred small wobbles alike. This tutorial builds three portfolios from synthetic VN30-like returns, with minimum variance, minimum CVaR and HERC (hierarchical equal risk contribution). It measures them on data none of them saw, adds a sector cap, and turns the weights into whole 100-share lots with exact money.

**Prerequisites:** [Tutorial 10](10-portfolio-optimization.md). About 20 minutes. The runtime is standard-library only. All data is synthetic and the prices are illustrative, not quotes. Run from the repository root:

```bash
python examples/portfolio/vn30_risk_measures.py
```

## 1. The data

`synth_returns` builds 750 daily returns for 14 VN30-style tickers in three sectors (six banks, four industrials and energy names, four consumer and tech names). Each return is a market factor times a stock beta, plus a sector factor, plus a heavy-tailed idiosyncratic shock, clamped to the ±7% HOSE band. Five names (HPG, GVR, MSN, PLX, TCB) also suffer a rare 4.5% drop (1.2% of days), a small-variance, ugly-tail profile. The last 120 days contain a few clustered crash days with the market shock tripled. The first 630 days train; the last 120 are the test, and they contain the crash.

## 2. Three allocations, scored out of sample

```python
cov = sample_covariance(train)
cuts = {
    "min_variance": minimum_variance(cov, Constraints(upper=0.2), NAMES),
    "min_cvar": mean_risk(train, "cvar", "min_risk", level=0.95,
                          constraints=Constraints(upper=0.2), names=NAMES),
    "herc": herc(train, measure="cvar", names=NAMES),
}
```

`mean_risk` takes the scenario matrix itself (rows are days, columns are assets): the Rockafellar-Uryasev linear programme works on the historical tail directly. `herc` clusters assets by correlation distance and splits weight down the dendrogram by cluster risk, here measured as CVaR; it is long-only and takes no bounds. Each is then scored in and out of sample on annualised volatility, 95% CVaR of the daily return and maximum drawdown:

```text
               n_held  max_w           in-sample                  out-of-sample       
                                    vol   cvar95     mdd        vol   cvar95     mdd
min_variance       14  0.175      0.171   0.0204   0.291      0.184   0.0240   0.152
min_cvar           14  0.200      0.174   0.0199   0.256      0.186   0.0240   0.199
herc               14  0.090      0.176   0.0215   0.280      0.190   0.0249   0.175
```

Read what the numbers say, and what they do not:
- In sample, each method wins its own metric: min-variance has the lowest vol (0.171), min-CVaR the lowest CVaR (0.0199). That is by construction.
- Out of sample the three are close. Min-variance has the lowest vol again (0.184) and min-CVaR ties it on CVaR (0.0240). HERC is the diversified one (largest weight 9% against 17.5% and 20%) and is slightly worse on both here; min-CVaR has the deepest drawdown (0.199 against 0.152).
- So with 630 training days and 14 assets, and one synthetic path, **no method clearly dominates**. A single split does not separate them. To compare allocators for real, run a rolling re-allocation backtest ([rebalancing guide](../rebalancing.md)) on many paths or on your own data.
- The tail estimate is only as good as its sample: 5% of 630 days is 31 observations.

## 3. Sector constraints

`Constraints` carries groups and bounds, which `mean_risk` honours: here banks at most 30% in total and no stock above 15%.

```python
caps = Constraints(
    upper=0.15, groups={"bank": SECTORS["bank"]}, group_bounds={"bank": (None, 0.30)}
)
capped = mean_risk(train, "cvar", "min_risk", level=0.95, constraints=caps, names=NAMES)
```

```text
min_cvar, upper=0.2 {'bank': 0.43, 'industry': 0.184, 'consumer_tech': 0.386} cvar 0.0199
min_cvar + bank cap {'bank': 0.3, 'industry': 0.249, 'consumer_tech': 0.451} cvar 0.0205
```

The cap is binding (0.30 exactly) and costs about 3% of the in-sample CVaR (0.0199 to 0.0205); that is the price of the constraint. Check the equivalent for any limit you adopt. The HERC allocator instead takes `clusters=` with your own sector labels in place of the data-driven cut ([estimators guide](../portfolio-estimators.md#hierarchical-allocation-hierarchicalpy)).

## 4. Whole lots with exact money

Weights are not orders. HOSE board lots are 100 shares since 2021-01-04 (see `vietquant markets vn.hose --history`), and a stock priced at 118,000 VND costs 11.8 million VND per lot. `discrete_allocation` rounds the weights to lots with `Decimal` arithmetic, so spent cash plus leftover equals your cash exactly:

```python
fees = lambda symbol, notional: notional * Decimal("0.0015")   # placeholder rate
res = discrete_allocation(weights, PRICES, "500000000", lots=100, method="exact", fees=fees)
assert res.spent + res.leftover == res.cash
```

```text
greedy gap 0.0273 leftover 361665 greedy: floor of each target then best-gap lots while affordable
exact gap 0.0273 leftover 361665 exact: branch-and-bound, proven optimal (2140 nodes)
shares: {'BID': 100, 'CTG': 400, 'FPT': 200, 'GAS': 800, 'GVR': 0, 'HPG': 300, 'MBB': 600, 'MSN': 700, 'MWG': 1300, 'PLX': 1600, 'TCB': 1900, 'VCB': 400, 'VNM': 1200, 'VPB': 1600}
target {'VCB': 0.072, 'BID': 0.013, 'CTG': 0.03, 'TCB': 0.09, 'MBB': 0.034, 'VPB': 0.062, 'HPG': 0.02, 'GVR': 0.001, 'GAS': 0.109, 'PLX': 0.118, 'VNM': 0.15, 'MWG': 0.15, 'FPT': 0.047, 'MSN': 0.104}
actual {'BID': 0.009, 'CTG': 0.028, 'FPT': 0.047, 'GAS': 0.114, 'GVR': 0.0, 'HPG': 0.016, 'MBB': 0.031, 'MSN': 0.104, 'MWG': 0.151, 'PLX': 0.122, 'TCB': 0.091, 'VCB': 0.074, 'VNM': 0.149, 'VPB': 0.062}
max abs weight error 0.005
```

With 500 million VND, greedy and the proven-optimal branch-and-bound agree. The largest weight is off by half a percentage point; the 361,665 VND left over is cash that could not buy another lot, fees included. GVR's 0.1% target buys nothing: one lot costs more than the target allows. A smaller account would show larger errors: one lot of each of the 14 names costs 72.5 million VND before fees. The 0.15% rate is a placeholder, not a broker's schedule: pass your own `fees`.

## 5. What is and is not modelled

Modelled: scenario-based CVaR minimisation solved as an exact linear programme (the certificate is in `Allocation.kkt`), group, cap and turnover constraints, HERC with sector clusters, whole-lot rounding with exact cash.

Not modelled: any estimation uncertainty in the weights (a bootstrap of the training window would show how unstable minimum-CVaR weights are), transaction costs in the optimisation, T+2 cash settlement of the buy, price limits at order time, and anything about the order of fills. The synthetic data has no sector structure beyond the one you put in. The `optimized_portfolio` strategy runs the same constraints inside a backtest ([portfolio guide](../portfolio.md#7-in-a-backtest)).

## Next

- [Portfolio guide](../portfolio.md): fifteen risk measures, risk budgeting, enhanced indexing, Black-Litterman.
- [Estimators and hierarchical allocation](../portfolio-estimators.md): shrinkage, NCO, Schur complementary portfolios.
- [Rebalancing](../rebalancing.md): schedules and the portfolio pipeline.
