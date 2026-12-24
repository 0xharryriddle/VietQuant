---
description: "Build a simulated global multi-strategy hedge fund: pods, a platform with a drawdown ladder, fees and equalisation, a risk report and an HTML report."
---

# Tutorial 30: A global multi-strategy hedge fund

You build a simulated hedge fund from the bottom up and read its books: a global universe of CME futures and crypto perpetuals, four strategy pods, a multi-manager platform with a drawdown ladder, an administrator with fees, equalisation and a gate, a risk report, return-quality statistics (a smoothing-adjusted Sharpe ratio and a HAC alpha) and an HTML report.

**Everything below is a simulation.** The data come from a seeded generator, the strategies are textbook rules and the fund terms are parameters. The numbers say whether the machinery works as documented; they say nothing about any real market, strategy or fund, and nothing here is investment advice or a backtest of a tradable edge.

**Prerequisites:** [Tutorial 1](01-first-backtest.md) for the backtest engine and [Tutorial 24](24-portfolio-risk-measures.md) for portfolio risk vocabulary. Run from the repository root. About 15 minutes; the code blocks together run in a few seconds. The runtime is standard library only.

The code blocks form one session: each block uses names defined by the blocks before it, and each is followed by the output it printed. The spec of the fund is built by `examples/fund/tutorial_hedge_fund.py`; the test `tests/test_tutorial_hedge_fund.py` runs every block below and compares each printed number with the one shown here, so this page cannot drift from the code. Each section links to the guide that documents the module in full: [hedge fund overview](../hedge-fund.md), [global markets](../global-markets.md), [systematic strategies](../systematic-strategies.md), [fund platform](../fund-platform.md), [fund accounting](../fund-accounting.md), [fund risk](../fund-risk.md).


## 1. The universe

The runner's data source is `synthetic_global`: a seeded generator of daily bars, annualised carry, perpetual funding and short rates for a chosen list of symbols. Before a fund is built on it, look at what the catalogue knows about each product. The contract specifications live in `vietquant.fund.universe`; the `verified` column says whether the unit was confirmed by a CME Group search snippet (`search-snippet`) or is a standard published figure that was not individually confirmed (`False`). Treat the latter as placeholders until you have checked the `source_url`.

```python
import sys

sys.path.insert(0, "examples/fund")
import tutorial_hedge_fund as th
from vietquant.fund.universe import FUTURES

for root in ("ES", "NQ", "ZN", "ZB", "CL", "GC", "6E", "6J", "6B", "6A"):
    f = FUTURES[root]
    print(f"{root:3} {f.name:20} multiplier {f.multiplier:>9} tick value {float(f.tick_value):>7g} verified {f.verified}")
```

```text
ES  E-mini S&P 500       multiplier        50 tick value    12.5 verified search-snippet
NQ  E-mini Nasdaq-100    multiplier        20 tick value       5 verified search-snippet
ZN  10-Year T-Note       multiplier      1000 tick value  15.625 verified search-snippet
ZB  U.S. Treasury Bond   multiplier      1000 tick value   31.25 verified False
CL  WTI Crude Oil        multiplier      1000 tick value      10 verified search-snippet
GC  Gold                 multiplier       100 tick value      10 verified False
6E  Euro FX              multiplier    125000 tick value    6.25 verified search-snippet
6J  Japanese Yen         multiplier  12500000 tick value    6.25 verified False
6B  British Pound        multiplier     62500 tick value    6.25 verified False
6A  Australian Dollar    multiplier    100000 tick value       5 verified False
```

Now the data itself. `synthetic_global_universe(seed, start, periods, symbols)` generates `periods` calendar days from `start`; weekday-only products skip weekends, perpetuals trade every day. Returns follow a five-factor model (equity, rates, commodity, USD weakness, crypto) with a two-state stress regime, so ES and NQ are strongly correlated, ZN is not, and the volatility of the whole book doubles in stress. The model is made up and uncalibrated: it supplies something shaped like a global book, nothing more.

```python
from datetime import date

from vietquant.fund.data import synthetic_global_universe, target_correlation

u = synthetic_global_universe(th.SEED, date.fromisoformat(th.START), 60, ("ES", "NQ", "ZN", "6E", "BTCUSDT"))
print("symbols", u.data.symbols, "valuation days", len(u.timestamps), "of 60 calendar days")
print("target correlations  ES-NQ", target_correlation("ES", "NQ"), " ES-ZN", target_correlation("ES", "ZN"))
print("ES annualised carry, first 3 days", u.carry["ES"][:3])
print("BTCUSDT funding per day, first 3 days", u.funding["BTCUSDT"][:3])
```

```text
symbols ('6E', 'BTCUSDT', 'ES', 'NQ', 'ZN') valuation days 60 of 60 calendar days
target correlations  ES-NQ 0.792  ES-ZN -0.09000000000000001
ES annualised carry, first 3 days [-0.018574555937823065, -0.01906208219925278, -0.020309753460269347]
BTCUSDT funding per day, first 3 days [0.0003510521904646071, 0.00029331724031784914, 0.0005586988222460894]
```

Carry has a sign convention worth noting. Futures bars are back-adjusted continuous prices, so the carry `(S - F) / S` of a future is earned inside the price. FX spot carry and perpetual funding are cash flows outside the price; the runner wires them in for you. See [global markets](../global-markets.md).

## 2. Four pods

A pod is one strategy on one slice of the universe with its own capital. The spec below is built by `examples/fund/tutorial_hedge_fund.py` and is the same JSON the CLI reads: time-series momentum on equity, bond, energy, metal and FX futures; a rank-based carry pod on FX futures plus crude, ten-year notes and gold; multi-horizon trend following; and an inverse-volatility risk-parity pod on two crypto perpetuals. Each pod has 25 million of capital and trades through the ordinary bar engine with its own commissions. `parse_fund_spec` validates the whole spec (every error names the offending field) before anything runs.

```python
from vietquant.fund.runner import parse_fund_spec, run_fund

spec = th.fund_spec()
fs = parse_fund_spec(spec)
sim = run_fund(fs)
print(len(sim.dates), "valuation dates,", sim.dates[0], "to", sim.dates[-1])
print("symbols", sim.symbols)
for pod in sim.pods:
    s = pod.summary
    print(f"{pod.name:20} {pod.strategy:23} return {s['total_return']:+.1%}  Sharpe {s['sharpe']:+.2f}  max drawdown {s['max_drawdown']:.1%}")
```

```text
715 valuation dates, 2021-01-04 to 2023-09-29
symbols ('6A', '6B', '6E', '6J', 'BTCUSDT', 'CL', 'ES', 'ETHUSDT', 'GC', 'NQ', 'ZB', 'ZN')
tsmom_futures        tsmom                   return +6.8%  Sharpe -0.15  max drawdown -4.1%
carry_fx_futures     carry                   return +2.6%  Sharpe -0.10  max drawdown -24.1%
trend_following      trend_following         return +18.1%  Sharpe +0.42  max drawdown -8.8%
crypto_risk_parity   risk_parity_vol_target  return -13.2%  Sharpe -0.45  max drawdown -31.5%
```

These are standalone pod results before any platform logic. The pod Sharpe ratios use the annual 3 % risk-free rate in `analysis`; that hurdle does not credit cash interest to the account. They are a draw from a world that, by construction, contains no exploitable edge beyond what the generator's carry and factor structure happens to give each rule, so do not read any of them as a verdict on time-series momentum or carry. The seed (17) was chosen for this page because the fund makes money and therefore pays a performance fee, which is what sections 4 to 6 need to show. Seeds differ a lot: running this spec for seeds 1 and 2 gives the following.

```python
for seed in (1, 2):
    other = run_fund(th.fund_spec(seed=seed))
    net = other.analytics["net"]
    print(f"seed {seed}: net return {net['total_return']:+.1%}, Sharpe {net['sharpe']:+.2f}, max drawdown {net['max_drawdown']:.1%}")
```

```text
seed 1: net return -11.6%, Sharpe -1.30, max drawdown -17.3%
seed 2: net return -6.1%, Sharpe -1.17, max drawdown -12.2%
```

A real research process would count this selection as a trial. Pass a `study` (or the spec's `study` block) to `run_fund` and every pod backtest is recorded and deflated; see [studies](../studies.md).

## 3. The platform: allocation, a ladder and a volatility target

`simulate_platform` turns the pod return streams into a firm. Capital is allocated across pods by inverse trailing volatility (60 days, no pod above 40 %); the book is scaled to a 10 % volatility target (leverage capped at 3x); each pod sits on the multi-manager drawdown ladder, where a pod is cut to half capital after losing 5 % of its original capital and terminated at 7.5 %; and each pod manager is paid 15 % of positive P&L per 252-day block, with 100 bps a year of costs passed through. The ladder and payout numbers are press-reported conventions, not contractual terms. [Fund platform](../fund-platform.md) lists every parameter.

```python
p = sim.platform
print("allocation weights on the last day:", {n: round(p.weights[n][-1], 3) for n in p.names})
print("firm leverage: first", round(p.leverage[0], 2), "last", round(p.leverage[-1], 2))
for name, events in p.events.items():
    print(f"{name:20} ladder events:", [(sim.dates[1 + e.index].isoformat(), e.kind) for e in events] or "none")
firm = p.stats()["FIRM"]
print(f"firm with stops   : vol {firm.ann_vol:.2%}, Sharpe {firm.sharpe:.2f}, max drawdown {firm.max_drawdown:.2%}, P&L {firm.total_pnl:,.0f}")
```

```text
allocation weights on the last day: {'tsmom_futures': 0.4, 'carry_fx_futures': 0.219, 'trend_following': 0.239, 'crypto_risk_parity': 0.142}
firm leverage: first 1.0 last 3.0
tsmom_futures        ladder events: none
carry_fx_futures     ladder events: [('2021-06-14', 'cut'), ('2021-07-23', 'terminate')]
trend_following      ladder events: [('2021-09-23', 'cut')]
crypto_risk_parity   ladder events: [('2021-04-13', 'cut'), ('2021-05-26', 'terminate')]
firm with stops   : vol 7.81%, Sharpe 0.34, max drawdown -12.15%, P&L 7,442,902
```

Compare these events with the standalone pod returns of section 2. A pod can finish its two years well ahead and still be cut early: the ladder reacts to the loss from its peak P&L measured against its original capital, at the moment it happens, and a pod that is cut or terminated earns less (or nothing) afterwards. The firm leverage ran at the 3x cap at the end because the target volatility of 10 % is higher than what the allocated, partly stopped book delivers unlevered.

A ladder truncates the left tail of the pods it stops, which flatters the statistics measured after the stops. The honest comparison runs the same pods with `"ladder": null`.

```python
no_ladder = run_fund(th.fund_spec(ladder=None))
free = no_ladder.platform.stats()["FIRM"]
print(f"firm without stops: vol {free.ann_vol:.2%}, Sharpe {free.sharpe:.2f}, max drawdown {free.max_drawdown:.2%}, P&L {free.total_pnl:,.0f}")
```

```text
firm without stops: vol 9.97%, Sharpe 0.05, max drawdown -18.35%, P&L 1,413,279
```

Pod-manager payouts are the other thing a platform adds. They are paid on winners even when the firm as a whole loses, and they are not clawed back (set `payout_carry_losses` to change that).

```python
print(f"payouts paid to pod managers: {sum(sum(v) for v in p.payout.values()):,.0f}")
print(f"pass-through costs:            {sum(sum(v) for v in p.pass_through.values()):,.0f}")
print(f"firm gross P&L {sum(p.firm_gross_pnl):,.0f}, firm net P&L {sum(p.firm_net_pnl):,.0f}")
```

```text
payouts paid to pod managers: 1,863,390
pass-through costs:            5,129,330
firm gross P&L 14,435,621, firm net P&L 7,442,902
```

## 4. The administrator: fees, equalisation, gates

The firm's return stream is the fund's gross return. The administrator, a `Decimal` ledger, turns it into per-investor capital accounts under the fee terms: 2 % management fee on gross asset value (ACT/365, accrued daily), 20 % performance fee with a high-water mark, crystallised annually, plus two pass-through expense lines. The fund deals quarterly with 45 days' notice and a 15 % fund-level gate. Three investors subscribe at different dates, and one redeems 80 % of the holding.

```python
admin = sim.admin
print("method:", admin.method)
for kind, amount in admin.fees_by_kind().items():
    print(f"  {kind:26} {amount:>14,.2f}")
for t in admin.transactions:
    print(t.on, f"{t.investor:20} {t.kind:9} {t.status:8} requested {t.requested:>14,.2f}  cash {t.cash:>14,.2f}  {t.note}")
```

```text
method: series
  management                     833,582.62
  expenses                       146,205.48
  performance_accrual            131,017.80
  performance_redemption          35,560.32
2021-06-30 Alpha Pension        subscribe filled   requested  10,000,000.00  cash  10,000,000.00  
2021-09-30 Beta Endowment       subscribe filled   requested   5,000,000.00  cash   5,000,000.00  
2022-03-31 Gamma Family Office  subscribe filled   requested   7,500,000.00  cash   7,500,000.00  
2023-03-31 Beta Endowment       redeem    carried  requested   3,471,525.59  cash  -3,471,525.56  partially filled, remainder carried
2023-06-30 Beta Endowment       redeem    filled   requested     670,715.70  cash    -670,715.72  
```

The redemption of 80 % of Beta Endowment's holding exceeded the gate (15 % of NAV per dealing day), so it was filled in part, and the remainder was carried to the next dealing date. A redemption stated as a fraction of the holding is carried as a fraction too, so the unpaid part keeps earning (or losing) the fund's return until it is paid: the second payment is that remainder valued at the next dealing NAV. Now the investors' capital accounts. Each one pays the performance fee on their own gain, measured from their own entry price; that is what a series of shares (or equalisation) is for.

```python
for name in ("Alpha Pension", "Beta Endowment", "Gamma Family Office"):
    s = admin.statement(name)
    print(f"{name:20} in {s.subscriptions:>12,.0f} out {s.redemptions:>12,.0f} gross {s.gross_pnl:>12,.0f} "
          f"mgmt {s.management_fee:>9,.0f} perf {s.performance_fee:>9,.0f} closing {s.closing:>12,.0f}")
print("sum of closing capital:", f"{sum(admin.points[-1].capital.values()):,.2f}", " fund NAV:", f"{admin.points[-1].nav:,.2f}")
print("largest accounting-identity violation:", f"{max(admin.invariants().values()):.1e}")
```

```text
Alpha Pension        in   10,000,000 out            0 gross      722,415 mgmt   442,859 perf    39,275 closing   10,157,101
Beta Endowment       in    5,000,000 out    4,142,241 gross      412,371 mgmt   162,211 perf    44,469 closing    1,035,635
Gamma Family Office  in    7,500,000 out            0 gross      677,893 mgmt   228,512 perf    82,834 closing    7,831,336
sum of closing capital: 19,024,071.19  fund NAV: 19,024,071.19
largest accounting-identity violation: 1.3e-20
```

The invariants are exact identities, checked in `Decimal`: investor capital sums to NAV, gross P&L equals net P&L plus every fee, assets equal gross asset value, each investor's capital moves on every date by exactly what that date posts to the investor, and the per-investor fees add up to the fund's fee ledger. The performance fee in a statement is posted (booked at fee dates and on redemption, plus the change of the not-yet-paid accrued fee), never a balancing figure: `s.performance_fee_booked` and `s.performance_fee_accrual` split it, and `s.reconciliation_delta` would show any gap. A violation of more than rounding dust would mean a bug. Equalisation is the other way to reach the same fairness. The `equalisation_shares` method keeps one series of shares and adjusts share counts at each crystallisation; it should agree with the series method to within share-rounding dust.

```python
eq = run_fund(th.fund_spec(method="equalisation_shares"))
for name in ("Alpha Pension", "Beta Endowment", "Gamma Family Office"):
    a, b = admin.statement(name).closing, eq.admin.statement(name).closing
    print(f"{name:20} series {a:>14,.2f}  equalisation {b:>14,.2f}  difference {b - a:>8,.2f}")
```

```text
Alpha Pension        series  10,157,100.54  equalisation  10,157,100.54  difference    -0.00
Beta Endowment       series   1,035,634.51  equalisation   1,035,634.51  difference    -0.01
Gamma Family Office  series   7,831,336.13  equalisation   7,831,336.13  difference    -0.00
```

The two agree to within a cent on about nineteen million. They need not agree exactly, because rounding and the order of share issues differ, and the equalisation conventions (Crowe, Trinity) are not a single standard; the [fund accounting guide](../fund-accounting.md) lists them.

## 5. The risk report

The runner nets the pods' final positions into one book and reports its exposures, historical 99 % one-day value at risk and expected shortfall, stress losses, days to liquidate at 20 % of average daily volume, and the limits written in the spec. A limit has a warning band (90 % of the bound by default) before a breach. A stress number is the book's P&L under a hypothetical asset-class shock; its sign says how the book is positioned on the report date, not what will happen.

```python
r = sim.risk
e = r.exposures
print(f"book as of {r.as_of}: leverage {e.leverage:.2f}x, net {e.net_leverage:.2f}x NAV {e.nav:,.0f}")
print(f"{r.var.method} VaR {r.var.var:.2%}, ES {r.var.es:.2%} of NAV at {r.var.level:.0%}, {r.var.n_obs} observations")
for s in r.stress:
    print(f"stress {s.scenario:12} {s.pnl:+.2%}")
for x in r.limits.results:
    print(f"limit {x.name:18} value {x.value:.4f} bound {x.bound:.4f} utilisation {x.utilisation:.0%} {x.status}")
print("breaches:", len(r.limits.breaches), " warnings:", len(r.limits.warnings))
```

```text
book as of 2023-09-29: leverage 1.30x, net 0.53x NAV 19,024,071
historical VaR 1.18%, ES 2.01% of NAV at 99%, 250 observations
stress equity_crash +4.97%
stress rates_shock  -2.17%
stress usd_rally    -0.60%
limit gross leverage     value 1.2995 bound 12.0000 utilisation 11% ok
limit net leverage       value 0.5304 bound 4.0000 utilisation 13% ok
limit 99% one-day VaR    value 0.0118 bound 0.0800 utilisation 15% ok
limit fund drawdown      value 0.0344 bound 0.2000 utilisation 17% ok
breaches: 0  warnings: 0
```

## 6. Return quality: smoothing and HAC alpha

A track record built from monthly NAVs can flatter. Serial correlation, from illiquid marks or from fee accrual and gates, makes a plain annualised Sharpe ratio look better than it is. The Getmansky–Lo–Makarov model estimates how much of each month's return is smoothed into later months; the smoothing index `xi` is the sum of squared weights (1 means no smoothing), and the unsmoothed Sharpe is the observed one times the square root of `xi`. Lo's (2002) adjustment uses the autocorrelations directly. Both are computed on the fund's monthly net returns in excess of the 3 % risk-free rate set in the spec's `analysis` block.

```python
from vietquant.fund.performance import fit_glo, lo_sharpe

monthly = [m for row in sim.analytics["monthly"] for m in row["months"] if m is not None]
fit = fit_glo(monthly, order=2)
lo = lo_sharpe(monthly, 12, risk_free=0.03 / 12)
print(len(monthly), "monthly net returns")
print("smoothing weights", [round(t, 3) for t in fit.thetas], " smoothing index", round(fit.smoothing_index, 3))
print(f"naive Sharpe {lo.naive:.2f}, Lo-adjusted {lo.annualised:.2f} (eta {lo.eta:.2f}, standard error {lo.se:.2f})")
sm = sim.analytics["smoothing"]
print(f"report: observed {sm['observed_sharpe']:.2f}, smoothing-adjusted {sm['adjusted_sharpe']:.2f}")
```

```text
27 monthly net returns
smoothing weights [1.0, 0.0, 0.0]  smoothing index 1.0
naive Sharpe -0.31, Lo-adjusted -0.39 (eta 4.44, standard error 0.86)
report: observed -0.31, smoothing-adjusted -0.31
```

The fit puts all of the weight on lag 0, so the smoothing index is 1 and unsmoothing changes nothing. That is the expected outcome for a NAV marked daily to liquid futures, and the model cannot represent negative autocorrelation at all. Lo's adjustment is larger in size than the naive Sharpe ratio instead: an `eta` above the i.i.d. value of the square root of 12 (3.46) means the monthly returns are negatively autocorrelated. With 27 monthly points the standard error (0.86) is ten times the gap between the two, so neither is evidence of anything; the point of the exercise is to look before quoting a Sharpe ratio. Alpha needs the same care. The report regresses the fund's daily net returns on the benchmark (ES) with Newey–West (HAC) standard errors, so autocorrelation and heteroskedasticity do not overstate the t-statistic.

```python
h = sim.analytics["hac"]
print(f"alpha {h['alpha_annual']:+.2%} a year (t = {h['alpha_t']:.2f}, p = {h['alpha_p']:.3f}), "
      f"beta {h['beta']:+.3f} (t = {h['beta_t']:.2f}), R-squared {h['r_squared']:.3f}")
print(f"HAC lags {h['lags']}, observations {h['n_obs']}")
```

```text
alpha -6.78% a year (t = -1.61, p = 0.109), beta -0.200 (t = -9.40), R-squared 0.183
HAC lags 5, observations 587
```

The alpha of −6.78 % a year is not distinguishable from zero (p = 0.109), while the beta to ES is clearly negative in this draw: the fund's small positive total return (+1.2 % net) and its alpha are different claims, and an alpha must survive its standard error. With one synthetic seed the answer is mostly a statement about the generator.

## 7. The report

`FundReport` collects all of it: the run's warnings (`sim.warnings`, listed under the disclaimer before anything else), a letter to investors, the NAV path and monthly returns, fees, investors, dealing, pods, the risk report, return quality, research integrity, and the reproducibility checks. In this run the warnings include the 3 % cash rate that no pod earns: the pods book no interest on their cash (no `financing.cash_apr`), so every Sharpe ratio and alpha above is measured against a rate the fund never received. It renders to Markdown, to a self-contained HTML page with inline charts and no external requests, and to JSON.

```python
import tempfile
from pathlib import Path

report = sim.report()
markdown = report.to_markdown()
html = report.to_html()
print([line[3:] for line in markdown.splitlines() if line.startswith("## ")])
external = html.replace("http://www.w3.org/2000/svg", "")
print("HTML has no external references:", "http://" not in external and "https://" not in external and "<script src" not in external)
out = Path(tempfile.mkdtemp()) / "fund.html"
out.write_text(html, encoding="utf-8")
print("wrote an HTML report with", html.count("<svg"), "inline charts")
```

```text
['Letter to investors', 'NAV path', 'Monthly net returns', 'Fees', 'Investors', 'Dealing', 'Pods', 'Risk report', 'Return quality', 'Research integrity', 'Reproducibility and checks']
HTML has no external references: True
wrote an HTML report with 3 inline charts
```

The same run from the shell, with the same JSON spec, is `vietquant fund run SPEC --html report.html`; see the [hedge fund guide](../hedge-fund.md).


## What you have and what to do next

You built a fund in about a dozen statements: a universe, pods, a platform, terms, investors and limits, all in one JSON-shaped spec, and read every layer of the result. The same spec runs from the shell:

```console
$ vietquant fund run my_fund.json --html fund.html --json fund.json
```

and through the `fund_run` tool of the [MCP server](../mcp.md#fund-simulation), where each pod backtest is a counted trial.

Things worth trying next, each a one-line change to the spec:

- Switch `platform.allocation.kind` to `risk_budget` or `performance`, or set a `ladder` with `capital_base` `nominal` and `reinstate_gain`.
- Add `hurdle_kind` `hard` and `hurdle_rate` to the fee terms. The equalisation methods reject hurdles, so use `method` `series`.
- Add a `lockup` and an `investor_gate` to the fund and watch the dealing table.
- Use your own strategy through the [plugin](../plugins.md) registry as a pod.
- Attach a [study](../studies.md) so that the pods you tried are counted and the deflated verdict appears in the report.

Remember what a result like this is: a draw from a generator that has no edge to find. The honest use of the machinery is to check a real idea on data you are licensed to use, with every try counted.
