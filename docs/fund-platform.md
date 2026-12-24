# Fund platform: pods, ladders, allocation and netting

`vietquant.fund.platform` simulates a multi-manager "pod shop". Firm capital is allocated across portfolio managers (pods); each pod is stopped by a drawdown ladder; the book is scaled to a firm volatility target; managers are paid a share of positive P&L; costs are passed through; positions are netted in a centre book; and pod factor exposure is monitored.

A pod is a plain return series, or a `BacktestResult` (`Pod(name, result, capital)` takes its returns and the weights held), or one leg of a `vietquant.backtest.compose.stack` (`pods_from_stack`). The platform is market-agnostic: feed it US equity, CME futures, G10 FX or crypto-perp return streams already in one account currency. Money here is `float`; the `Decimal` ledger is the [administrator](fund-accounting.md).

## A five-pod example

```python
import random

from vietquant.fund.platform import (
    AllocationRule, FactorPolicy, PlatformCosts, Pod, VolTarget, compare_stops,
)

rng = random.Random(7)
mkt = [0.01 * rng.gauss(0, 1) for _ in range(504)]
pods = [
    Pod(f"pm{i}", [0.0004 + 0.3 * mkt[t] * (i == 0) + 0.006 * rng.gauss(0, 1) for t in range(504)], 100.0)
    for i in range(5)
]
cmp = compare_stops(
    pods,
    allocation=AllocationRule("inverse_vol"),
    vol_target=VolTarget(0.06),
    costs=PlatformCosts(payout_rate=0.2, payout_period=252, pass_through_bps=100.0),
    factors={"mkt": mkt},
    factor_policy=FactorPolicy(limits={"mkt": 0.2}),
)
with_stops, without = cmp.table()["FIRM"]
for label, s in (("with stops", with_stops), ("without stops", without)):
    print(f"{label:14} vol {s.ann_vol:.2%}  Sharpe {s.sharpe:.2f}  max drawdown {s.max_drawdown:.2%}")
print("pods stopped out:", sorted(n for n, ev in cmp.with_stops.events.items() if any(e.kind == "terminate" for e in ev)))
```

```text
with stops     vol 6.31%  Sharpe 1.09  max drawdown -7.93%
without stops  vol 7.09%  Sharpe 1.71  max drawdown -9.38%
pods stopped out: ['pm0', 'pm2', 'pm3', 'pm4']
```

`compare_stops` runs `simulate_platform` with a ladder and with `ladder=None` on the same pods. Stops truncate the left tail, which flatters statistics measured after them, so read both columns. In this two-year draw (seed 7) a 6 % firm target levers a low-volatility book up several times, which is why most pods hit the ladder; the figures say something about the mechanics of the simulation and nothing about any firm.

## Pieces

| Piece | Object | Behaviour |
|---|---|---|
| Allocation | `AllocationRule(kind, window, min_obs, max_weight, perf_floor)` | `fixed` (proportional to capital), `equal`, `inverse_vol`, `risk_budget` (`Pod.risk_budget / vol`), `performance` (`floor + max(Sharpe, 0)`); weights use only data before `t`; an optional cap redistributes the excess |
| Ladder | `LadderRule(cut_loss=0.05, terminate_loss=0.075, cut_factor=0.5, ...)`, `ladder_path`, `Ladder` | cut capital by `cut_factor` after a loss of `cut_loss` of original capital, terminate at `terminate_loss`; options for original or current capital basis, all-time or rolling peak, deployed or nominal capital base, reinstatement after a gain, restart of a terminated seat |
| Volatility target | `VolTarget(target, window, min_obs, max_leverage, min_leverage, initial_leverage)` | `lev_t = clip(target / sigma_{t-1}, lo, hi)` with `sigma` the annualised unlevered firm volatility |
| Costs | `PlatformCosts(payout_rate, payout_period, payout_carry_losses, pass_through_bps, ladder_net_of_costs)` | manager payout `rate * max(0, block net P&L)` per pod and block, not clawed back; pass-through `bps / 1e4 / periods per year * capital` per period |
| Netting | `net_positions(pods, capitals, cost_bps)`, `PlatformResult.netting(pods, cost_bps)` | gross against net exposure and trades across pods |
| Factors | `FactorPolicy`, `factor_monitor` | trailing-window betas of each pod to supplied factors, limit breaches, optional charge-back and hedge |
| Statistics | `perf_stats`, `PlatformResult.stats()`, `gross_stats()` | annualised return, volatility, Sharpe, maximum drawdown relative to base capital, worst period, P&L |

```
pod P&L          pnl_i,t = cap_i,t * r_i,t;   cap_i,t = w_i,t * K_total * m_i,t * lev_t
ladder           m = 0.5 when peak_pnl - pnl >= 5% * K0 (K0 original capital); m = 0 at 7.5% K0
                 transitions use P&L through t and apply from t + 1
vol target       lev_t = clip(target / sigma_{t-1}, lo, hi)
netting          gross = sum_i sum_s |cap_i w_is|;   net = sum_s |sum_i cap_i w_is|
                 saved trades = gross trades - net trades;  saving = saved * cost_bps / 1e4
diversification  (N pods, vol sigma, mean correlation rho)
                 sigma_firm = sigma * sqrt((1 + (N-1) rho) / N);  Sharpe uplift = sqrt(N / (1 + (N-1) rho))
```

## The ladder

The 5 % and 7.5 % thresholds are press-reported (Wall Street Journal, 2024) conventions of one large multi-manager firm, not contractual terms; whether the second threshold is on original or reduced capital is a parameter. `ladder_path` shows the mechanics on one pod:

```python
from vietquant.fund.platform import LadderRule, ladder_path

pnl = [1.0, -2.0, -3.0, 0.5, -1.0, 1.5, -2.0, -2.0, 1.0, 1.0]   # dollars on 100 of capital
path = ladder_path(pnl, 100.0, LadderRule())
print("multiplier after each period:", path.multiplier)
print("capital after each period:   ", path.capital)
print("events:", [(e.index, e.kind) for e in path.events])
```

```text
multiplier after each period: (1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0)
capital after each period:    (100.0, 100.0, 100.0, 50.0, 50.0, 50.0, 50.0, 50.0, 0.0, 0.0, 0.0)
events: [(2, 'cut'), (7, 'terminate')]
```

## Netting

Pods that trade the same security in opposite directions cancel at the centre book. Positions are weights as a fraction of the pod's capital, held during each return period.

```python
from vietquant.fund.platform import net_positions

a = Pod("long_equity", [0.001] * 4, 100.0, positions=[{"ES": 1.0}, {"ES": 1.0}, {"ES": 1.0}, {"ES": 1.0}])
b = Pod("short_equity", [0.001] * 4, 100.0, positions=[{"ES": -1.0}, {"ES": -0.5}, {"ES": -1.0}, {"ES": -1.0}])
n = net_positions([a, b], {"long_equity": 100.0, "short_equity": 100.0}, cost_bps=2.0)
print("gross exposure", n.gross_exposure)
print("net exposure  ", n.net_exposure)
print("gross trades  ", n.gross_trades)
print("net trades    ", n.net_trades)
print(f"internalisation ratio {n.internalisation_ratio:.3f}, saving {n.total_saving:.4f} ({n.saving_bps:.2f} bps of capital)")
```

```text
gross exposure (200.0, 150.0, 200.0, 200.0)
net exposure   (0.0, 50.0, 0.0, 0.0)
gross trades   (200.0, 50.0, 50.0, 0.0)
net trades     (0.0, 50.0, 50.0, 0.0)
internalisation ratio 0.667, saving 0.0400 (2.00 bps of capital)
```

Netting trades are changes in dollar position `cap_t * w_t - cap_{t-1} * w_{t-1}`, so ladder cuts and leverage changes count as trading; drift between rebalances is not modelled.

## Diversification arithmetic

```python
from vietquant.fund.platform import equicorrelated_firm_vol, leverage_to_target, sharpe_uplift

for rho in (0.1, 0.3):
    vol = equicorrelated_firm_vol(100, 0.05, rho)
    print(f"N=100, sigma=5%, rho={rho}: firm vol {vol:.4%}, Sharpe uplift {sharpe_uplift(100, rho):.4f}, leverage to 8% {leverage_to_target(vol, 0.08):.4f}")
```

```text
N=100, sigma=5%, rho=0.1: firm vol 1.6508%, Sharpe uplift 3.0289, leverage to 8% 4.8463
N=100, sigma=5%, rho=0.3: firm vol 2.7704%, Sharpe uplift 1.8048, leverage to 8% 2.8877
```

Correlation rises in stress, so the second line is the one to plan around.

## In the fund spec

The runner builds one `Pod` per spec pod from the pod's backtest returns compounded onto the fund timeline, then calls `simulate_platform` with the spec's `platform` block (see the [spec reference](hedge-fund.md#platform)). `sim.platform` is the `PlatformResult`: `weights`, `multiplier`, `capital`, `leverage`, `pod_pnl`, `payout`, `pass_through`, `events` (ladder events, indexed by return period), and `firm_returns`, which the administrator treats as the fund's gross returns.

The platform measures P&L on its fixed initial capital and does not reinvest it. The administrator applies the resulting firm *return* to the investors' NAV, so the fund holds `NAV / platform capital` times the platform's books: a NAV above or below the platform capital (after subscriptions, redemptions, gains or losses) scales the books up or down, and the dollar P&L of `sim.platform` is not the fund's dollar P&L. Book weights in the risk report are fractions of NAV on that basis.

## Pitfalls

- Stops flatter: compare `compare_stops` columns, and remember a terminated pod's later returns are not in the statistics.
- Payouts are paid on winners even when the firm loses (netting risk); `payout_carry_losses=True` shows the effect of loss carry-forward.
- Factor betas are estimated on trailing windows (causal); a whole-sample OLS would be look-ahead.
- `max_drawdown` in `perf_stats` is the fall of cumulative P&L below its peak divided by the base capital (+50 then -30 on a base of 100 is -30 %), not relative to peak equity.
- `capital_base="deployed"` (default) measures ladder losses on the capital actually deployed; `"nominal"` compares dollar losses with `Pod.capital`.
- VN30F pods are intraday or daily; they need the same bar calendar as the other pods.

## Validation

Ladder transitions at 5 % and 7.5 % of K; the diversification formulas re-derived by hand and checked against equicorrelated simulation within four standard errors; netting saving against a hand-computed three-pod, two-security example; factor exposure against a hand-rolled one-factor OLS slope; causality perturbation tests on allocation, stops, leverage, payouts and factor monitoring (`tests/test_fund_platform.py`).

## References

- Wall Street Journal (2024), "The Giant Hedge Fund That Hates Risk and Still Wins" (ladder; press-reported, as restated by Business Insider, October 2024).
- Markowitz (1952), the equicorrelated diversification result.

See also: [hedge fund overview](hedge-fund.md), [tutorial 30](tutorials/30-global-hedge-fund.md), [rebalancing and composition](rebalancing.md).
