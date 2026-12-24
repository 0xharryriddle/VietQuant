---
description: "A map of the well-known trading strategies and their mathematics, from academic papers to industry practice: for each family the formulas, the sources, the evidence on costs, capacity and decay, and where it lives in VietQuant's layers."
---

# Strategy and mathematics atlas

This page maps thirteen families of strategies and methods to VietQuant. For each family it gives what it is and when it works or fails, the evidence on costs, capacity and decay, the core formulas, the canonical sources, and where the family lives in the [seven layers](layers.md): module, function or class, slot, command and documentation page. Each family ends with a snippet that was run against this repository.

Two companion pages go deeper on two threads of it: [Crypto HFT playbook](hft-playbook.md) (Jeff Yan's public threads, mapped to the tools) and [Curriculum](curriculum.md) (the staged path from mathematics to production HFT).

## How to read this page

- **Status.** *Built* means implemented, tested and documented in this repository. *Partial* means building blocks exist but a material part of the cited method is missing; the cell says which part. *Not built* means a search of `src/vietquant` found nothing. Every status was checked by reading the source on 2026-12-11, not copied from research notes. Components that other work adds to the repository later are not claimed here.
- **Evidence.** Every number comes from a source linked next to it, and says what that source measured. Published results are the authors' results on their data and period. They are not VietQuant results, and they say nothing about what a strategy earns today. Where a number comes from this repository's own simulation, the text says so.
- **Simulation, not execution.** Everything runnable here is a simulation on synthetic data. The snippets show that the API runs and what shape the result has. They are not evidence that a strategy works.
- **Formulas.** Formulas are written as plain text with Unicode symbols, in the same convention as [Market making and execution](market-making-and-execution.md), and every symbol is defined.
- **Code.** Every snippet below was run with `uv run --no-sync python`. The output shown is the output printed. Seeds are fixed, so a re-run prints the same numbers.

## Evidence at a glance

The costs, capacity and decay evidence that recurs across families. Each row names the source and the family section that discusses it.

| Question | Evidence | Source | Section |
|---|---|---|---|
| Does a published anomaly survive publication? | 97 predictors: returns 26% lower out of sample and 58% lower after publication | [McLean and Pontiff, summarised by CFA Institute](https://www.cfainstitute.org/en/research/cfa-digest/2016/06/does-academic-research-destroy-stock-return-predictability-digest-summary) | [6](#6-carry-value-factor-models-and-anomalies) |
| How many anomalies pass a multiple-testing bar? | 65 % of 452 anomalies fail `∣t∣ > 1.96` with NYSE breakpoints and value weights; 82 % fail `∣t∣ > 2.78` | [Hou, Xue and Zhang 2020](https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2019-2133..html) | [6](#6-carry-value-factor-models-and-anomalies) |
| Which anomalies survive trading costs at size? | Value and momentum benefit from cost-aware trading; short-term reversals "do not survive trading costs at reasonable size" | [Frazzini, Israel and Moskowitz](https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs-of-Asset-Pricing-Anomalies) | [3](#3-execution-and-impact), [5](#5-momentum-trend-and-reversal) |
| Does statistical arbitrage decay? | PCA strategy Sharpe 1.44 over 1997 to 2007 but 0.9 over 2003 to 2007, with 5 bps per trade assumed | [Avellaneda and Lee 2010](https://math.nyu.edu/faculty/avellane/AvellanedaLeeStatArb071108.pdf) | [4](#4-statistical-arbitrage-and-pairs) |
| Does trend following persist? | 67 markets from 1880: consistently profitable, best in low-correlation environments | [Hurst, Ooi and Pedersen 2017](https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing) | [5](#5-momentum-trend-and-reversal) |
| How bad is the momentum tail? | Worst months July and August 1932 (losers +232 %, winners +32 %); dynamic scaling roughly doubles alpha and Sharpe | [Daniel and Moskowitz 2016](https://www.kentdaniel.net/papers/published/jfe_16.pdf) | [5](#5-momentum-trend-and-reversal) |
| Do maker strategies earn the spread? | Fill probability and post-fill return are negatively correlated; the authors' contrarian maker strategy is "likely not scalable" | [Albers et al. 2025](https://arxiv.org/abs/2502.18625) | [1](#1-market-making-and-hft) |
| Is crypto carry large and does it last? | Carry "up to 60% p.a."; the arbitrage deviations "diminish over time" | [BIS WP 1087](https://www.bis.org/publications/working-paper-1087-crypto-carry), [He et al.](https://arxiv.org/abs/2212.06888) | [8](#8-crypto-perpetuals-funding-basis-and-cross-venue) |
| What does machine learning add? | Monthly out-of-sample `R^2` of 0.33 % to 0.40 % and a value-weighted decile spread Sharpe of 1.35 for neural networks | [Gu, Kelly and Xiu 2020](https://dachxiu.chicagobooth.edu/download/ML_BKP.pdf) | [9](#9-machine-learning-in-asset-pricing) |
| How long a backtest do you need? | With 5 years of data, no more than 45 independent configurations before an in-sample Sharpe of 1 is expected from noise | [Bailey et al. 2014](https://carmamaths.org/resources/jon/backtest.pdf) | [12](#12-validation-and-overfitting) |

## The layered composition

A strategy in VietQuant is a path through the layers. Data enters at the bottom of the stack and a Research Card leaves at the top. Each box below names the packages that do that job. The dotted arrows are the checks that sit beside the path rather than on it.

```mermaid
flowchart TB
  data["Data: data, markets, adapters, macro, lake"]
  sig["Features and signals: features, hft.alpha, stats.realized, pointprocess"]
  mod["Models: ml, regimes, optimal, derivatives, stats"]
  strat["Strategies: fund.strategies, backtest.strategy, ml.strategy, runtime.cross_venue"]
  pf["Portfolio, sizing and risk: portfolio, backtest.sizers, fund.sizing, risk, runtime.protections"]
  ex["Execution: backtest.algos, optimal.execution, runtime.executors"]
  rt["Engines and runtime: backtest, fast, hft, runtime, rl"]
  bot["Runs and bot: lab, live, bot"]
  cards["Cards and products: card, products, registry, mcp"]
  val["Validation: analytics, stats.overfitting, research.study, ml.cv"]
  data --> sig --> mod --> strat --> pf --> ex --> rt --> bot --> cards
  val -.-> strat
  val -.-> cards
```

The import rule is that a module may import its own layer and the layers below it. The boxes above do not match the layers one to one: `data` is layer 2, `features`, `ml`, `portfolio`, `optimal` and `risk` are layer 3 (models), `backtest`, `hft`, `runtime`, `fund` and `rl` are layer 4 (engines), `lab` is layer 5, `bot` and `card` are layer 6, and `analytics` and `stats` are layer 1 (foundation). [Architecture](architecture.md) has the full table, and `vietquant layers check` enforces it.

Each stage has slots, so a component you write can stand where a built-in one stands:

| Stage | Slots (see [Layers and slots](layers.md)) |
|---|---|
| Data | `data_sources`, `markets`, `universe_filters`, `providers` |
| Features and signals | `features`, `feature_processors`, `expr_operators` |
| Models | `ml_models`, `covariance_estimators`, `optimizers`, `risk_measures`, `samplers` |
| Strategies | `strategies` (bar engine), `runtime_strategies` (event runtime), `market_makers` (order-book simulator) |
| Sizing, costs and protection | `sizers`, `cost_models`, `slippage_models`, `protections` |
| Cards | `recipes`, `products`, `mcp_toolsets` |

Not everything is a slot yet. Order-book queue, latency and fill models of `vietquant.hft`, the framework's alpha, portfolio, risk and execution models, and the regime classifiers are chosen by name or by passing an object, but they have no registry. [Layers and slots](layers.md#limits) lists these limits.

## 1. Market making and HFT

**What it is.** A market maker rests a bid and an ask and earns the spread, a rebate or both. In exchange it carries two costs: inventory risk, and adverse selection, which is being filled just before the price moves against the quote. High-frequency market making adds a latency race for queue position.

**When it works and when it fails.**

- *Inventory control buys variance, not profit.* In the [Avellaneda and Stoikov](https://math.nyu.edu/inmemoriam/avellaneda//HighFrequencyTrading.pdf) simulation (1000 runs, `γ = 0.1`) the inventory strategy earned 65.0 (standard deviation 6.6) against 68.4 (12.7) for a symmetric quote at the same average spread, and the final inventory had standard deviation 2.9 against 8.4. The model assumes the agent has no view on the drift and sits at the front of the queue.
- *The front-of-queue assumption is the weak point.* [Albers, Cucuringu, Howison and Shestopaloff](https://arxiv.org/abs/2502.18625) ran a live experiment on the Binance Bitcoin perpetual: 232,897 minimum-sized maker orders over one week, sent without any signal. They document "a negative correlation between maker fill likelihood and post-fill returns", which "dictates that viable maker strategies often require a contrarian approach", and which renders "commonly-cited strategies highly unprofitable". Their contrarian strategy is "slightly profitable with min-sized orders and assuming low fees", but those profits "are likely not scalable".
- *Money is spread minus positioning cost.* [Menkveld](https://papers.tinbergen.nl/11076.pdf) describes one high-frequency market maker quoting on an entrant venue and offloading on the incumbent: gross profit per trade of €0.88, made of €1.55 on the spread net of fees and a €0.68 "positioning" loss. Positions held under five seconds earned €0.45 and longer ones lost €1.13.
- *Fees decide the net.* Hyperliquid's base perpetuals tier charges a 0.015 % maker and 0.045 % taker fee on 14-day volume, and a maker rebate (−0.001 %) starts only above 0.5 % of platform maker volume ([fee schedule](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees.md)). Binance's USDⓈ-M liquidity-provider tiers need weekly maker-volume shares of 0.10 % to 1.50 %, and at least 100 million USD of futures volume (or 20 million of spot) over 30 days ([announcement](https://www.binance.com/en/support/announcement/detail/1b1ce5a98e91435aac13d078fe1a94ed)). Fee schedules change by announcement; read the current page before you rely on a number.
- *Latency rents decay slowly and are expensive.* [Budish, Cramton and Shim](https://ericbudish.org/publication/the-high-frequency-trading-arms-race-frequent-batch-auctions-as-a-market-design-response) argue that under continuous trading "competition has not affected the size or frequency of the arbitrage opportunities, it has only raised the bar for how fast one has to be to capture them".
- *In this repository.* The cross-venue maker simulation in [Cross-venue market making](cross-venue.md) finds that a reference-blind maker lost before fees in 142 of 144 runs and the cross-venue maker made money before fees in all 144, and that at a 0.5 bps half spread the maker is "gross positive but net negative in 35 of 36 runs". Those are simulations on recorded tapes, not fills.
- *The kit is built, and has not been shown to beat the simpler maker.* On recorded tapes, tuned on one six-hour recording and tested with the setting frozen first on three others, the kit setting "did not beat v2", the current setting of the cross-venue page, and nothing has run live ([HFT market-making kit](hft-kit.md)). Its adverse-selection book, alpha term and quote models are mechanisms to A/B, not results.

**Core formulas.** Notation: `s` mid price, `q` signed inventory in units of the asset, `σ` mid volatility (price per square-root time), `T - t` time to the horizon, `γ` the risk aversion of a CARA investor, and `λ(δ) = A e^{-kδ}` the fill intensity at depth `δ` from the mid (`A` intensity at zero depth, `k` decay per price unit). Avellaneda and Stoikov's reservation price and total spread are

```text
r(s,q,t) = s - q γ σ^2(T - t),
δ^a + δ^b = γσ^2(T - t) + (2/γ)ln(1 + γ/k),
```

with the bid and ask placed symmetrically around `r`. Guéant, Lehalle and Fernandez-Tapia solve the same problem with a hard inventory bound; the stationary closed form implemented in VietQuant is

```text
c_1 = (1/(ξΔ))ln(1 + (ξΔ)/k),
c_2 = √((γ/(2AΔ k))(1 + (ξΔ)/k)^{k/(ξΔ) + 1}),
δ^b(q) = c_1 + (Δ/2)σ c_2 + σ c_2 q,
δ^a(q) = c_1 + (Δ/2)σ c_2 - σ c_2 q,
```

where `Δ` is the order size, `q = nΔ` with `|n| ≤ N`, and `ξ` is the risk aversion in the intensity exponent (it defaults to `γ`). By default the live cross-venue maker prices around a reference mid with a linear skew, as read from `runtime/cross_venue.py`; the market-making kit in the table below replaces the half spread and the skew with a quote model and adds an optional alpha term, and is off unless configured:

```text
fair_t = R_t e^{b_t}(1 - (s/(10^4))(q_t/q_{max})),
bid = ⌊fair (1 - h)⌋_{tick},
ask = ⌈fair (1 + h)⌉_{tick},
```

where `R_t` is the reference-venue mid, `b_t` an exponentially weighted log-basis between the traded and reference mids, `s` the skew in bps, `q_{max}` the position limit and `h` the half spread as a fraction. The adverse-selection reading of a fill is its markout:

```text
markout_h = 10^4 ((s (m_{t+h} - p))/p),
```

where `s = ±1` is the side, `p` the fill price and `m_{t+h}` the mid `h` later.

**Canonical sources.**

- Avellaneda and Stoikov, [High-frequency trading in a limit order book](https://math.nyu.edu/inmemoriam/avellaneda//HighFrequencyTrading.pdf), 2008.
- Guéant, Lehalle and Fernandez-Tapia, [Dealing with the inventory risk](https://arxiv.org/abs/1105.3115), 2013.
- Cartea, Jaimungal and Penalva, *Algorithmic and High-Frequency Trading*, Cambridge University Press, 2015: [front matter](https://assets.cambridge.org/97811070/91146/frontmatter/9781107091146_frontmatter.pdf) and [author page](https://sebastian.statistics.utoronto.ca/books/algo-and-hf-trading/).
- Guéant, *The Financial Mathematics of Market Liquidity*, CRC Press, 2016: [publisher page](https://www.taylorfrancis.com/books/mono/10.1201/b21350/financial-mathematics-market-liquidity-olivier-gueant).
- Menkveld, [High frequency trading and the new market makers](https://papers.tinbergen.nl/11076.pdf), 2013; Barzykin, Bergault and Guéant, [Algorithmic market making in dealer markets with hedging and market impact](https://arxiv.org/abs/2106.06974); Lehalle and Mounjid, [Limit order strategic placement with adverse selection risk and the role of latency](https://arxiv.org/abs/1610.00261).
- Glosten and Milgrom, [Bid, ask and transaction prices](https://business.columbia.edu/faculty/research/bid-ask-and-transaction-prices-specialist-market-heterogeneously-informed-traders) (abstract: a positive spread arises from adverse selection even with a risk-neutral specialist).
- Practitioner view: [Crypto HFT playbook](hft-playbook.md) and the threads it quotes.

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Avellaneda–Stoikov quotes | Built | engines · `rl.analytic`: `as_quotes`, `AvellanedaStoikov` | [RL](rl.md) |
| GLFT depths (exact and stationary), constant-drift Cartea–Jaimungal depths, inventory HJB | Built | models · `optimal`: `glft_exact_depths`, `glft_asymptotic`, `cjp_depths`, `solve_inventory_hjb`; `fit_intensity` fits `A,k` | [Market making and execution](market-making-and-execution.md) |
| Tick-level maker backtests with queue, latency and fee models | Built | engines · `hft`: `MarketMaker`, `TouchMaker`, `CrossVenueMaker` in `hft.strategies`; queue models in `hft.queue`; latency in `hft.latency`; `vietquant hft run` | [HFT backtesting](hft.md), [Tutorial 25](tutorials/25-tick-level-backtesting.md) |
| Live cross-venue maker (reference mid, basis, skew, volatility spread, staleness, breaker and markout guards) | Built | engines · `runtime.cross_venue.CrossVenueMaker`; slot `runtime_strategies` name `cross_venue_maker` | [Cross-venue](cross-venue.md), [Telegram bot](bot.md) |
| Fixed-point hot path, optionally native | Built | engines · `hft.hotpath`: `PyHotPath`, `NativeHotPath`, `glft_config` | [Native hot path](hot-path.md) |
| Calibrating latency, queue model and fees from a recording; sim-versus-real divergence | Built | engines · `hft.calibrate`, `hft.divergence`; `vietquant hft calibrate`, `vietquant hft divergence` | [Fees, funding, calibration](hft-calibration.md) |
| Fee schedules and fee studies | Built | engines · `hft.fees`: `hyperliquid_fees`, `binance_usdm_fees`; `vietquant hft fees` | [Market-making fees](market-making-fees.md) |
| Quote models in the `quote_models` slot (fixed, Avellaneda–Stoikov, GLFT), each with a fee floor, a measured adverse-selection premium and an alpha gate; the premium measured per side and per imbalance bucket; the fill intensity `A,k` fitted online from the maker's own exposure | Built | models · `optimal.quote_models` (slot `quote_models`), `optimal.adverse.AdverseSelectionBook`, `optimal.online_intensity.OnlineIntensity` | [HFT market-making kit](hft-kit.md) |
| An online alpha term added to the fair value: ridge regression with forgetting, labels held back until their horizon has elapsed | Built | models · `optimal.alpha_model`: `OnlineRidge`, `EmbargoedTarget`, `AlphaModel`; engines · `hft.kit.SignalFeed` | [HFT market-making kit](hft-kit.md) |
| Guards: cancel on a reference-venue lead, a flicker guard on book imbalance, a fence while an order is unreconciled | Built | models · `optimal.mm_guards`: `LeadGuard`, `FlickerGuard`, `PendingFence` | [HFT market-making kit](hft-kit.md) |
| One kit shared by the tick simulator's maker and the live maker, configured by the same dictionaries | Built | models · `optimal.mm_kit.MakerKit`, used by `hft.strategies.CrossVenueMaker` and `runtime.cross_venue.CrossVenueMaker` | [HFT market-making kit](hft-kit.md) |
| Hedge or externalisation leg outside an inventory band (Menkveld, Barzykin et al.) | Not built | the reference venue is read-only in the live maker | [Cross-venue limits](cross-venue.md) |
| Imbalance-conditioned limit-order placement (Lehalle–Mounjid) | Not built | none | none |
| Block-ordered exchange model (cancels and post-only first, as on Hyperliquid) | Not built | `hft.exchange` has `NoPartialFill` and `PartialFill` only | none |

**Compose.** Quote depths come from the models layer and a fair value from the signals layer; the engine turns them into orders. This snippet computes Avellaneda–Stoikov and GLFT quotes for a signed inventory. Both are closed forms with no data; in a strategy the inputs `A`, `k` and `σ` come from `fit_intensity` and a volatility estimate over recent fills and quotes.

```python
from vietquant.optimal import glft_asymptotic
from vietquant.rl.analytic import as_quotes

# Avellaneda-Stoikov: reservation price shifts against inventory, spread from gamma, sigma, k
q = as_quotes(100.0, 2.0, gamma=0.1, sigma=0.5, k=1.5, tau=1.0)
print(f"A&S  reservation {q.reservation:.3f}  bid {q.bid:.3f}  ask {q.ask:.3f}")

# Gueant-Lehalle-Fernandez-Tapia stationary form: depths in price units for a signed inventory
g = glft_asymptotic(a=2.986, k=0.04236, gamma=0.05, sigma=10.69)
print(f"GLFT half-spread {g.half_spread:.2f}  skew per unit {g.skew:.2f}")
for inventory in (-2, 0, 2):
    bid, ask = g.quotes(fair=60_000.0, inventory=inventory)
    print(f"  q={inventory:+d}  bid {bid:,.2f}  ask {ask:,.2f}")
```

```text
A&S  reservation 99.950  bid 99.292  ask 100.608
GLFT half-spread 20.47  skew per unit 9.76
  q=-2  bid 59,999.05  ask 60,040.00
  q=+0  bid 59,979.53  ask 60,020.47
  q=+2  bid 59,960.00  ask 60,000.95
```

At `q = +2` both quotes move down, so the maker is more likely to sell and less likely to buy. Combine with section 2 for the fair value and with section 13 to test a parameter change live.

## 2. Microstructure signals

**What it is.** Short-horizon predictors read from the order book and the trade tape: queue imbalance, the micro-price, order-flow imbalance (OFI), signed-trade imbalance, self-exciting trade intensity (Hawkes), and lead-lag between venues. They feed a maker's fair value or a taker's entry decision.

**When it works and when it fails.**

- *The micro-price beats the mid.* [Stoikov](https://jamesstuchbery.com.au/assets/pdfs/OBI.pdf) defines it as a martingale conditional on the book, "a better predictor of short term prices than the mid-price or the weighted mid-price". Its adjustment is "less than half a spread", and "as the spread widens, the slope of the micro-price as a function of imbalance lessens, i.e. imbalances are less informative".
- *Order flow moves price roughly linearly.* [Cont, Kukanov and Stoikov](https://arxiv.org/abs/1011.6402) find "a linear relation between order flow imbalance and price changes, with a slope inversely proportional to the market depth", on NYSE equity data rather than crypto.
- *A lead is not an edge after costs.* [Huth and Abergel](https://arxiv.org/abs/1111.7103) reach "60% of accuracy when forecasting the next midquote variation of the lagger using only the past information of the leader", yet "a naive strategy based on market orders cannot make any profit of this effect because of the bid/ask spread". [Alexander, Heck and Kaeck](https://arxiv.org/abs/2107.00298) find the Binance tether-margined perpetual "is clearly the main source of volatility", transmitting to other instruments.
- *Unconditional IC overstates what a maker harvests.* Albers et al. (section 1) show fills are adversely selected, so a signal's information coefficient measured on all samples is not the return of the fills a resting order gets.
- *In this repository.* On one recorded day of Hyperliquid BTC, `queue_imbalance` had out-of-sample information coefficients of 0.357, 0.468, 0.264 and 0.116 at 100 ms, 1 s, 5 s and 30 s, against 0.177, 0.443, 0.255 and 0.101 for `ref_lead`, and taking on `ref_lead` lost 3.10 bps per trade at 30 s against a 4.5 bps taker fee ([Cross-venue](cross-venue.md)). One day in one market state is not a general result.

**Core formulas.** Best-level order-flow imbalance, with `P^b_n,P^a_n` the best bid and ask after event `n` and `q^b_n,q^a_n` their sizes (Cont, Kukanov and Stoikov):

```text
e_n = 1[P^b_n ≥ P^b_{n-1}] q^b_n - 1[P^b_n ≤ P^b_{n-1}] q^b_{n-1}
-1[P^a_n ≤ P^a_{n-1}] q^a_n + 1[P^a_n ≥ P^a_{n-1}] q^a_{n-1},
Δ P = βΣ_n e_n + ε,
```

with `β ∝ 1/depth`. The micro-price (Stoikov) for imbalance `I_t = Q^b_t/(Q^b_t + Q^a_t)`, half spread `S_t = (P^a_t - P^b_t)/2` and mid `M_t`:

```text
P^{micro}_t = lim_{i → ∞}E[M_{τ_i}|F_t] = M_t + Σ_{k ≥ 1} g^k(I_t,S_t),
W_t = I_t P^a_t + (1 - I_t)P^b_t,
```

where `τ_i` are the times the mid changes, `g^1` solves a Markov chain with absorbing states, and `W` is the weighted mid. A univariate Hawkes intensity (Bacry, Mastromatteo and Muzy) and Kyle's price-impact regression:

```text
λ(t) = μ + Σ_{t_i<t} α e^{-β(t-t_i)},    n = α/β < 1,
Δ p_t = λ_K q_t + ε_t,
```

where `μ` is the baseline rate, `α` the jump per event, `β` the decay, `n` the branching ratio, `q_t` signed volume and `λ_K` the price impact per unit.

**Canonical sources.**

- Stoikov, [The micro-price](https://jamesstuchbery.com.au/assets/pdfs/OBI.pdf) (the author's preprint mirror), *Quantitative Finance* 18(12), 2018.
- Cont, Kukanov and Stoikov, [The price impact of order book events](https://arxiv.org/abs/1011.6402), 2014; Cont, Cucuringu and Zhang, [Cross-impact of order flow imbalance in equity markets](https://arxiv.org/abs/2112.13213).
- Cont, Stoikov and Talreja, [A stochastic model for order book dynamics](https://ideas.repec.org/a/inm/oropre/v58y2010i3p549-563.html); Huang, Lehalle and Rosenbaum, [the queue-reactive model](https://arxiv.org/abs/1312.0563).
- Bacry, Mastromatteo and Muzy, [Hawkes processes in finance](https://arxiv.org/abs/1502.04592).
- Huth and Abergel on lead-lag, [arXiv 1111.7103](https://arxiv.org/abs/1111.7103); Kyle's model, in [Penati and Pennacchi's course notes](http://home.cerge-ei.cz/petrz/fm/f400n30.pdf).
- Bouchaud, Bonart, Donier and Gould, [Trades, Quotes and Prices](https://www.cambridge.org/core/books/trades-quotes-and-prices/029A71078EE4C41C0D5D4574211AB1B5).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Seven causal order-book signals plus `ref_lead`, blocked-fold embargoed IC, causality audit | Built | engines · `hft.alpha`: `compute_signals`, `SignalEngine`, `evaluate`, `planted_events`; `vietquant hft study` writes a Research Card | [Crypto alpha](crypto-alpha.md) |
| Micro-price fit and queue-fill models | Built | models · `optimal`: `fit_microprice`, `weighted_mid`, `queue_fill_probability`, `QueueReactiveModel` | [Market making and execution](market-making-and-execution.md) |
| Markouts, capture and drift, adverse-selection reading | Built | engines · `hft.markout`: `markouts`, `adverse_selection`; bot `/markouts` | [Crypto alpha](crypto-alpha.md), [bot](bot.md) |
| Hawkes processes, fitted and filtered | Built | models · `pointprocess`: `ExpHawkes`, `fit_trade_sign_hawkes` | [High-frequency econometrics](high-frequency-econometrics.md) |
| Lead-lag between venues | Partial: the Hayashi–Yoshida covariance exists, but there is no scan over lags that estimates the lead time | foundation · `stats.realized`: `hayashi_yoshida`, `hayashi_yoshida_correlation`; bot `/lead` | [Cross-venue](cross-venue.md) |
| Bar-based liquidity measures (Roll, Corwin–Schultz, Kyle, Hasbrouck, Amihud, VPIN) | Built | models · `features.microstructure`: `roll_spread`, `kyle_lambda_bars`, `amihud_lambda`, `vpin` | [Model validation](model-validation.md) |
| Order-flow imbalance and Kyle's `λ` on book snapshots | Built | engines · `market.micro`: `order_flow_imbalance`, `kyle_lambda` | [Tutorial 6](tutorials/06-order-books-and-market-making.md) |
| Trade–quote VAR and information share (Hasbrouck) | Not built | `stats.varmodel` and `stats.cointegration` are the ingredients | none |
| Lagged cross-asset OFI | Not built | none | none |

**Compose.** `hft.alpha` samples signals on a time grid, scores them out of sample, and `hft.markout` measures what a resting order earned afterwards. The tape is a seeded synthetic one with a planted predictor, so the information coefficients show the method works, not that the signal is tradable. The taker fee turns every net result negative, which is the section's second point.

```python
from vietquant.hft.alpha import SignalConfig, compute_signals, evaluate, planted_events
from vietquant.hft.markout import (
    Execution, MidPath, adverse_selection, executions_from_trades, markouts,
)

asset, tape = planted_events(seed=7, duration_s=600, strength=0.4)

# 1. Does a book signal predict the next mid move? Embargoed, blocked-fold IC, Bonferroni over every cell
panel = compute_signals(tape, SignalConfig(signals=("ofi", "queue_imbalance", "microprice"), fit_s=180))
res = evaluate(panel, [100, 1000], taker_fee_bps=2.0)
for r in res.results:
    print(f"{r.signal:16s}{r.horizon_ms:>6} ms  IC {r.ic:+.3f}  t {r.t_stat:5.1f}  net {r.mean_net_bps:+.2f} bps after a 2 bps taker fee")

# 2. What is a passive fill worth afterwards? capture + drift = markout
path = MidPath(tape)
ours = [Execution(x.ts_ns, -x.side, x.price, x.qty, "maker") for x in executions_from_trades(tape)]
report = markouts(ours, path, [1000])
a = adverse_selection(report, 1000, liquidity="maker")
print(f"maker fills: capture {a.capture_bps:+.2f} bps, drift {a.drift_bps:+.2f} bps -> {a.reading}")
```

```text
ofi                100 ms  IC +0.099  t   8.4  net -2.88 bps after a 2 bps taker fee
queue_imbalance    100 ms  IC +0.208  t  20.6  net -2.78 bps after a 2 bps taker fee
microprice         100 ms  IC +0.201  t   9.4  net -2.78 bps after a 2 bps taker fee
ofi               1000 ms  IC +0.156  t   8.7  net -2.27 bps after a 2 bps taker fee
queue_imbalance   1000 ms  IC +0.338  t  11.1  net -1.80 bps after a 2 bps taker fee
microprice        1000 ms  IC +0.342  t  11.0  net -1.86 bps after a 2 bps taker fee
maker fills: capture +1.00 bps, drift -0.22 bps -> adverse
```

## 3. Execution and impact

**What it is.** Turning a decision into trades at the lowest cost: how fast to trade a parent order, how much price it moves, and whether to rest or cross. Execution is the link between a backtest's paper return and what is earned.

**When it works and when it fails.**

- *Impact versus risk sets the pace.* [Almgren and Chriss](https://www.smallake.kr/wp-content/uploads/2016/03/optliq.pdf) find "optimal execution trades have a 'half-life' ... independent of the actual specified time to liquidation". If the time to liquidate is short relative to the half-life the trade is "dominated by temporary market impact costs", and in the limit "we approach the straight line minimum-cost strategy". They use "a simple linear cost model".
- *Resilience changes the shape.* [Obizhaeva and Wang](http://web.mit.edu/wangj/www/pap/ObizhaevaWang13.pdf): the optimal strategy "does not depend on the static properties of supply/demand such as bid–ask spread and market depth, it depends on their dynamic properties such as resilience". It "consists of an initial large trade, followed by a sequence of small trades, and a final discrete trade".
- *Impact kernels and impact functions must agree.* [Gatheral](https://ideas.repec.org/a/taf/quantf/v10y2010i7p749-759.html) shows "the widely assumed exponential decay of market impact is compatible only with linear market impact", so Obizhaeva–Wang's kernel and a square-root impact function cannot both hold without dynamic arbitrage.
- *Square-root law.* [Bouchaud's 2024 note](https://bouchaud.substack.com/p/the-square-root-law-of-market-impact): "provided the participation rate is not too large, average price impact only depends on the total volume traded Q, and barely on execution schedule", and the exponent "remains stubbornly anchored around delta=1/2". [Tóth et al.](https://arxiv.org/abs/1105.1694) explain it by "anomalously small local liquidity". It is an average; individual metaorders vary.
- *Costs are smaller than the literature assumed, except for some anomalies.* [Frazzini, Israel and Moskowitz](https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs-of-Asset-Pricing-Anomalies) use nearly 1 trillion USD of live trades in 19 developed markets from 1998 to 2011 and find trading costs many times smaller and capacity more than an order of magnitude larger than previously claimed, but "short-term reversals ... do not survive trading costs at reasonable size".
- *Trade partially toward an aim.* [Gârleanu and Pedersen](https://research-api.cbs.dk/ws/portalfiles/portal/60191441/lasse_heje_pedersen_et_al_dynamic_trading_acceptedmanuscript.pdf): "aim in front of the target" and "trade partially towards the current aim"; slower-decaying predictors get more weight, and the strategy "mimics a trader who is continuously 'floating' limit orders close to the mid-quote".

**Core formulas.** Almgren–Chriss, linear impact: `X` shares to sell over `T` in `N` slices of length `τ`, `x_j` shares still held at `t_j`, temporary impact slope `η`, permanent impact slope `γ`, `η̃ = η - γτ/2`, volatility `σ` (price per share per square-root time), risk aversion `λ` (zero gives the straight line, or TWAP):

```text
x_j = X ((sinh κ(T - t_j))/(sinh κ T)),
cosh(κτ) = 1 + (λσ^2 τ^2)/(2η̃).
```

Obizhaeva–Wang, with resilience `ρ` (1/time), book depth `q` and spread `s`: trade a block `X/(ρ T + 2)` at `t = 0`, the same block at `T`, and a constant rate `ρ X/(ρ T + 2)` between, for a cost `X^2/(q(ρ T + 2)) + sX/2`. Square-root impact for a metaorder of size `Q` with daily volume `V`, volatility `σ` over the horizon and a constant `Y = O(1)`:

```text
I(Q) = Y σ√(Q/V).
```

With an edge `a` per share, net profit is `Q(a - k√Q)` with `k = Yσ/√V`. It peaks at `Q* = (2a/3k)^2`, where the impact cost is `2a/3` (derived here by setting the derivative to zero; `fund.sizing.capacity_estimate` implements it). Implementation shortfall for a buy against the decision price `P_d` is `10^4(P̄ - P_d)/P_d` bps, with `P̄` the average fill. Gârleanu–Pedersen's policy with a quadratic trading cost `(1/2)Δ x_tᵀ ΛΔ x_t` is

```text
x_t = x_{t-1} + M̂ (aim_t - x_{t-1}),
```

where `x_t` holds the position vector, `Λ` is the cost matrix, `M̂` a trading-rate matrix that depends on `Λ`, risk aversion and the discount rate, and the aim is a weighted average of the current and expected future Markowitz portfolios.

**Canonical sources.**

- Almgren and Chriss, [Optimal execution of portfolio transactions](https://www.smallake.kr/wp-content/uploads/2016/03/optliq.pdf), 2000; Gatheral's [macrotrader, microtrader and smart-order-router slides](https://jgatheral.github.io/assets/slides/JOIM2011.pdf).
- Obizhaeva and Wang, [Optimal trading strategy and supply/demand dynamics](http://web.mit.edu/wangj/www/pap/ObizhaevaWang13.pdf); Gatheral, [No-dynamic-arbitrage and market impact](https://ideas.repec.org/a/taf/quantf/v10y2010i7p749-759.html).
- Bouchaud, Gefen, Potters and Wyart, [Fluctuations and response in financial markets](https://arxiv.org/abs/cond-mat/0307332) (the propagator); Bouchaud, Farmer and Lillo, [How markets slowly digest changes in supply and demand](https://arxiv.org/abs/0809.0822); Bouchaud, [Price impact](https://arxiv.org/pdf/0903.2428).
- Perold's implementation shortfall as described in an [ITG note](https://www.cis.upenn.edu/~mkearns/finread/impshort.pdf); VWAP, TWAP and POV in a [CME transaction-cost note](https://www.cmegroup.com/content/dam/cmegroup/education/files/TCA-4.pdf).
- Gârleanu and Pedersen, [Dynamic trading with predictable returns and transaction costs](https://research-api.cbs.dk/ws/portalfiles/portal/60191441/lasse_heje_pedersen_et_al_dynamic_trading_acceptedmanuscript.pdf).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Almgren–Chriss schedule and efficient frontier; Obizhaeva–Wang; Gatheral–Schied–Slynko; Cartea–Jaimungal liquidation | Built | models · `optimal`: `almgren_chriss`, `ac_efficient_frontier`, `ow_optimal_schedule`, `gss_optimal_strategy`, `CarteaJaimungalLiquidation`; lot rounding `round_schedule_vn` | [Market making and execution](market-making-and-execution.md) |
| Square-root and propagator impact: fit and use | Built | models · `optimal`: `fit_square_root_impact`, `sqrt_impact`, `fit_propagator`; engine slippage `backtest.execution.SquareRootImpact`; `vietquant calibrate impact` | [Market making and execution](market-making-and-execution.md) |
| TWAP, VWAP, POV, iceberg and spread-gated algorithms with per-parent shortfall | Built | engines · `backtest.algos`: `Twap`, `Vwap`, `Pov`, `Iceberg`, `SpreadGated`, `ParentReport`; `backtest.nested.NestedStrategy`; live `runtime.executors.AlgoExecutor` (slot `runtime_strategies` name `algo_executor`) and `TwapExecutorWrapper` | [Executors](executors.md), [Orders](orders.md), [Live](live.md) |
| An execution algorithm that works a precomputed schedule (Almgren–Chriss, Obizhaeva–Wang, Gatheral–Schied–Slynko) as child orders | Built | engines · `backtest.algos.ScheduleAlgo` (algo type `schedule`, models `ac`, `ow`, `gss`) | [Market making and execution](market-making-and-execution.md) |
| Liquidity-adjusted VaR and square-root liquidation cost | Built | models · `risk.liquidity`: `sqrt_impact_cost`, `lvar_table` | [Market risk](market-risk.md) |
| Capacity from edge and impact | Built | engines · `fund.sizing.capacity_estimate` | [Fund risk](fund-risk.md) |
| Partial adjustment toward a signal-driven aim with quadratic cost (Gârleanu–Pedersen) | Built | models · `portfolio.dynamic`: `gp_policy`, `gp_aim_portfolio`, `GPTrader`, `gp_trade_rate`, `partial_adjust` | [Portfolio](portfolio.md), [Rebalancing](rebalancing.md) |
| Pre-trade cost from the square-root law, cost curve, largest size for a cost budget; post-trade implementation shortfall split into delay, timing, impact and opportunity cost, with arrival, VWAP and TWAP benchmarks and a per-algorithm or per-venue summary | Built | models · `optimal.tca`: `pre_trade_cost`, `cost_curve`, `max_size_for_cost`, `implementation_shortfall`, `benchmark_costs`, `summarize_costs` | [Market making and execution](market-making-and-execution.md) |
| Kissell's I-Star model with a participation-rate dissipation term | Not built | the pre-trade estimate is the square-root law | none |
| Almgren–Chriss for correlated baskets (diagonal impact) | Built | engines · `rl.liquidation`: `ac_multi_trajectory`, `ac_multi_cost_variance`, `ac_frontier`; `almgren_chriss` in `optimal` is one asset | [RL](rl.md) |

**Compose.** Estimate impact from fills, then size the schedule with it. This snippet generates metaorder impacts from a known law, recovers the law with `fit_square_root_impact`, and prints the Almgren–Chriss and Obizhaeva–Wang schedules for a 100,000-share parent. The numbers are inputs chosen for the example, not calibrated values.

```python
from vietquant.optimal import almgren_chriss, ow_optimal_schedule, sqrt_impact, fit_square_root_impact

# Almgren-Chriss: sell 100,000 shares over 5 days in 5 slices; risk_aversion 0 is a straight line (TWAP)
common = dict(shares=100_000, steps=5, horizon=5.0, sigma=0.95, eta=2.5e-6, gamma=2.5e-7)
for lam in (0.0, 1e-5):
    ac = almgren_chriss(**common, risk_aversion=lam)
    print(f"lambda={lam:g}  trades {[round(n) for n in ac.trades]}")

# Obizhaeva-Wang: block at t=0, constant rate, block at T; rho = book resilience (1/time)
ow = ow_optimal_schedule(100_000, 5.0, rho=1.0)
print("OW   ", [round(x) for x in (ow.initial_block, ow.rate, ow.final_block)])

# Square-root law: impact ~ Y * sigma * sqrt(Q / V); fit Y and the exponent from metaorders
sizes = [1e4, 4e4, 1.6e5, 6.4e5]
vols  = [1e6] * 4
sig   = [0.02] * 4
imp   = [sqrt_impact(q, v, s, y=0.8) for q, v, s in zip(sizes, vols, sig)]
fit = fit_square_root_impact(sizes, vols, sig, imp)
print(f"fit: Y = {fit.y:.2f}, delta = {fit.delta:.2f}  (inputs: Y 0.8, delta 0.5)")
```

```text
lambda=0  trades [20000, 20000, 20000, 20000, 20000]
lambda=1e-05  trades [82213, 14623, 2601, 465, 97]
OW    [14286, 14286, 14286]
fit: Y = 0.80, delta = 0.50  (inputs: Y 0.8, delta 0.5)
```

With risk aversion the schedule front-loads: 82 % of the parent trades in the first slice. The Obizhaeva–Wang schedule is block, rate per unit time, block; with `ρ T = 5` here the two blocks and the rate happen to coincide numerically at 14,286.

## 4. Statistical arbitrage and pairs

**What it is.** Market-neutral trades on the residual between related prices: a stock against its factor or sector exposure, or one stock against another. The residual is modelled as a mean-reverting (Ornstein–Uhlenbeck) process, and the trade enters when it is far from its mean and exits when it comes back.

**When it works and when it fails.**

- *It decays and it is crowded.* [Avellaneda and Lee](https://math.nyu.edu/faculty/avellane/AvellanedaLeeStatArb071108.pdf) report an average annual Sharpe ratio of 1.44 for their PCA-based strategies over 1997 to 2007, "with a much stronger performances prior to 2003: during 2003-2007, the average Sharpe ratio of PCA-based strategies was only 0.9". ETF-based strategies had 1.1 with "a similar degradation of performance after 2002". Adding volume information ("trading time") lifted the ETF strategies to 1.51 over 2003 to 2007. They study the August 2007 drawdown of quantitative funds.
- *The cost assumption is the paper's.* They assume "a slippage/transaction cost of 0.05% or 5 basis points per trade (a round-trip transaction cost of 10 basis points)". A shorter-lived edge or a wider spread changes the answer.
- *Distance pairs earn less out of sample.* [Gatev, Goetzmann and Rouwenhorst](https://depot.som.yale.edu/icf/papers/fileuploads/2573/original/08-03.pdf) report "average annualized excess returns of up to 11 percent for self-financing portfolios of pairs", and over the 1999 to 2002 hold-out the top twenty pairs averaged 10.4 % a year with a 3.8 % standard deviation. They note that entering at a two-standard-deviation spread "might not always cover transactions costs even when stock prices converge".
- *The model is the risk.* Cointegration found in sample can disappear, and both optimal-threshold results below assume the spread is exactly Ornstein–Uhlenbeck (the author's reading of their assumptions, not a measured failure rate).

**Core formulas.** Avellaneda–Lee regress each stock on factors `F_j` (PCA eigenportfolios or sector ETFs) and model the cumulative residual `X_i` as OU:

```text
(dS_i)/S_i = α_i dt + Σ_{j=1}^m β_{ij} F_j + dX̃_i,
dX_i = κ_i (m_i - X_i) dt + σ_i dW_i,
s_i = (X_i - m_i)/σ_{eq,i},    σ_{eq,i} = σ_i/(√(2κ_i)),
```

where `S_i` is the price, `β_{ij}` the loading on factor `j`, `κ_i` the speed of mean reversion (per year), `m_i` the equilibrium level, `σ_i` the volatility of `X_i` and `s_i` the s-score. The paper opens at 1.25 standard deviations from equilibrium; VietQuant's `SScoreRules` opens at `±1.25` and closes a short below `0.75` and a long above `-0.50` by default, and `ou_sscore` can screen on `κ`. Gatev et al. choose, for each stock, the partner minimising the squared distance between normalised cumulative-return indices over a 12-month formation period, and open at two formation-period standard deviations of the spread:

```text
SSD_{ij} = Σ_{t=1}^T (P̃_{i,t} - P̃_{j,t})^2,
P̃_{i,t} = Π_{u ≤ t} (1 + r_{i,u}).
```

Engle–Granger regresses `y_t = α + β x_t + u_t` and tests the residual for a unit root with MacKinnon critical values; Johansen tests the rank `r` of `Π` in `Δ Y_t = Π Y_{t-1} + Σ_i Γ_i Δ Y_{t-i} + ε_t` with

```text
Δû_t = γ û_{t-1} + Σ_k φ_k Δû_{t-k} + ε_t,
λ_{trace}(r) = -TΣ_{i=r+1}^n ln(1 - λ̂_i),
```

where `λ̂_i` are squared canonical correlations and `T` the sample size. Leung and Li choose entry and exit levels for an OU spread with discount rate `r` and costs using

```text
F(x) = ∫_0^∞ u^{r/μ - 1} e^{√((2μ)/σ^2)(x - θ)u - u^2/2} du,
G(x) = ∫_0^∞ u^{r/μ - 1} e^{√((2μ)/σ^2)(θ - x)u - u^2/2} du,
```

where `μ` is the reversion speed, `θ` the mean and `σ` the volatility; the optimal entry and exit solve smooth-pasting equations built from `F` and `G`. Bertram maximises the expected return or the Sharpe ratio of the cycle through first-passage times.

**Canonical sources.**

- Avellaneda and Lee, [Statistical arbitrage in the US equities market](https://math.nyu.edu/faculty/avellane/AvellanedaLeeStatArb071108.pdf), 2010.
- Gatev, Goetzmann and Rouwenhorst, [Pairs trading: performance of a relative-value arbitrage rule](https://depot.som.yale.edu/icf/papers/fileuploads/2573/original/08-03.pdf).
- Engle and Granger, [Co-integration and error correction](https://ideas.repec.org/a/ecm/emetrp/v55y1987i2p251-76.html), 1987; Johansen, [Estimation and hypothesis testing of cointegration vectors](https://ideas.repec.org/a/ecm/emetrp/v59y1991i6p1551-80.html), 1991.
- Bertram, [Analytic solutions for optimal statistical arbitrage trading](https://ideas.repec.org/a/eee/phsmap/v389y2010i11p2234-2243.html), 2010; Leung and Li, [Optimal mean reversion trading with transaction costs and stop-loss exit](https://arxiv.org/abs/1411.5062).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Engle–Granger and Johansen tests, VECM, Kalman dynamic hedge | Built | foundation · `stats.cointegration`: `engle_granger`, `johansen`, `johansen_vecm`; `stats.kalman`: `dynamic_hedge` | [Statistical arbitrage](statistical-arbitrage.md) |
| OU maximum likelihood, Bertram and Leung–Li bands, s-scores, positions from s-scores | Built | foundation · `stats.meanreversion`: `fit_ou_mle`, `bertram_optimal_return`, `leung_li_thresholds`, `ou_sscore`, `factor_residual_sscores`, `sscore_positions`, `SScoreRules` | [Statistical arbitrage](statistical-arbitrage.md) |
| PCA eigenportfolio residuals and OU signals | Built | models · `portfolio.statarb`: `pca_residuals`, `residual_signals` | [Statistical arbitrage](statistical-arbitrage.md) |
| Copula pair signals | Built | foundation · `stats.copulas`: `copula_pairs_signals` | [Statistical arbitrage](statistical-arbitrage.md) |
| Pairs and stat-arb environments for RL | Built | engines · `rl.pairs`, `rl.statarb`; `rl.deep_statarb` needs `[drl]` | [RL](rl.md) |
| Residual strategies in the `strategies` slot: PCA eigenportfolio residuals with s-score entries and exits, hedged and dollar neutral | Built | engines · `backtest.statarb.StatArbPCA` (`stat_arb_pca`) | [Statistical arbitrage](statistical-arbitrage.md), [Strategies](strategies.md) |
| Pair selection by distance (SSD) or Engle–Granger on every pair under a Benjamini–Hochberg guard, with sector groups and half-life filters; a formation and trading window strategy | Built | models · `portfolio.statarb.select_pairs`; engines · `backtest.statarb.PairsTrading` (`pairs_trading`) | [Statistical arbitrage](statistical-arbitrage.md), [Strategies](strategies.md) |
| A rolling cointegration monitor that stops a pair | Partial: a divergence stop (`stop_z`), a maximum holding time and re-selection every trading window, but no cointegration test inside the trading window | engines · `backtest.statarb.PairsTrading` | [Statistical arbitrage](statistical-arbitrage.md) |

**Compose.** Find a hedge ratio, fit the OU spread, turn it into thresholds with the costs you expect, and read the current s-score. The first two steps are whole-sample estimates, so inside a backtest they look ahead; refit on a window instead. The data are a seeded synthetic pair whose spread is OU by construction.

```python
import math, random
from vietquant.stats.cointegration import engle_granger
from vietquant.stats.meanreversion import fit_ou_mle, leung_li_thresholds, ou_sscore, SScoreRules, sscore_positions

rng = random.Random(11)
n, x, spread = 750, [100.0], [0.0]
for _ in range(n):
    x.append(x[-1] * math.exp(0.0003 + 0.01 * rng.gauss(0, 1)))
    spread.append(0.93 * spread[-1] + 0.6 * rng.gauss(0, 1))       # OU spread, phi = 0.93
y = [1.5 * a + 20 + s for a, s in zip(x, spread)]                    # y cointegrated with x, beta = 1.5

eg = engle_granger(y, x)
print(f"Engle-Granger: beta {eg.coefficients[0]:.2f}, ADF t {eg.statistic:.2f}, p {eg.pvalue:.4f}")

ou = fit_ou_mle(eg.residuals)                                        # whole-sample: look-ahead if used in a backtest
print(f"OU: kappa {ou.kappa:.3f}/step, half-life {ou.half_life:.1f} steps, stationary sd {ou.stationary_std:.2f}")

bands = leung_li_thresholds(ou.kappa, ou.theta, ou.sigma, rate=0.0005, cost=0.01)
print(f"Leung-Li: enter long below {bands.entry:.2f}, exit above {bands.exit:.2f}")

# Avellaneda-Lee s-score on the last 60 observations of the spread, then a position rule
s = ou_sscore(eg.residuals[-60:], trading_days=252)   # a level series; pass the cumulative residual for factor-neutral returns
print(f"s-score {s.score:+.2f}, tradable {s.tradable}")
print(sscore_positions([-1.6, -1.0, -0.3, 0.2, 1.4, 0.9, 0.6], SScoreRules()))
```

```text
Engle-Granger: beta 1.53, ADF t -5.54, p 0.0000
OU: kappa 0.083/step, half-life 8.3 steps, stationary sd 1.53
Leung-Li: enter long below -3.68, exit above 3.97
s-score -0.68, tradable True
[1, 1, 0, 0, -1, -1, 0]
```

The last line is the position after each s-score: long once the score is below −1.25, held until it rises above −0.50, short above 1.25, closed below 0.75. In Vietnam the short leg is in practice VN30F, a covered-warrant or ETF proxy rather than another stock ([Statistical arbitrage, Vietnam notes](statistical-arbitrage.md#vietnam-notes)).

## 5. Momentum, trend and reversal

**What it is.** Momentum buys what has gone up and sells what has gone down. *Time-series* momentum (trend following) looks at each instrument's own past return; *cross-sectional* momentum ranks instruments against each other. Reversal bets the opposite at short horizons, one week to one month.

**When it works and when it fails.**

- *Cross-sectional momentum.* [Jegadeesh and Titman](https://ideas.repec.org/a/bla/jfinan/v48y1993i1p65-91.html): strategies that buy past winners and sell past losers "generate significant positive returns over three- to twelve-month holding periods", not explained by systematic risk. Part of the first-year return dissipates in the following two years. The formation window skips the most recent month to avoid the short-term reversal ([Blitz, Huij and Martens](https://repub.eur.nl/pub/22252/ResidualMomentum-2011.pdf)).
- *Time-series momentum.* [Moskowitz, Ooi and Pedersen](https://pages.stern.nyu.edu/~lpederse/papers/TimeSeriesMomentum.pdf) find momentum in each of 58 liquid futures, with persistence for one to 12 months that "partially reverses over longer horizons", and a diversified portfolio with a Sharpe ratio above one, "with little correlation to passive benchmarks". The paper says little about costs and capacity.
- *A century of evidence.* [Hurst, Ooi and Pedersen](https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing): an equal-weighted mix of 1-, 3- and 12-month signals over 67 markets from 1880 "has been consistently profitable throughout the past 137 years", with an average Sharpe ratio by market of about 0.4, best "during low-correlation environments", and a headwind when cross-market correlation rose from late 2008 to mid-2014 ([paper](https://www.aqr.com/-/media/AQR/Documents/Insights/Journal-Article/AQR-JPM-Fall-2017.pdf)).
- *Momentum crashes.* [Daniel and Moskowitz](https://www.kentdaniel.net/papers/published/jfe_16.pdf): crashes "occur in panic states, following market declines and when market volatility is high". In July and August 1932 the loser decile returned 232 % and the winner decile 32 %; in bear markets the up-beta is −1.51 against a down-beta of −0.70, so momentum "behave[s] like written call options on the market". A dynamic strategy "approximately doubles the alpha and Sharpe ratio of a static momentum strategy".
- *Residual momentum.* Blitz et al. find risk-adjusted profits "about twice as large as those associated with total return momentum", more consistent and less concentrated; with a 6-month formation and 9-month holding period, the Sharpe ratio is 0.62 against 0.23.
- *Reversal does not survive costs at size.* [Lehmann](https://ideas.repec.org/a/oup/qjecon/v105y1990i1p1-28..html) finds one-week return reversals that persist after plausible costs, and [Lo and MacKinlay](https://ideas.repec.org/a/oup/rfinst/v3y1990i2p175-205.html) show that weekly portfolio returns are positively autocorrelated because of cross-autocorrelations, with large stocks leading small ones, which is evidence against overreaction as the only source of contrarian profits. But [Frazzini, Israel and Moskowitz](https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs-of-Asset-Pricing-Anomalies): "Short-term reversals, however, do not survive trading costs at reasonable size and do not benefit much from portfolio optimization", while value and momentum benefit most from trading-cost optimisation.

**Core formulas.** Cross-sectional score and weight with formation window `J` months, skip month `t - 1`, `N_±` names per leg:

```text
s_{i,t} = Π_{u=t-J}^{t-2} (1 + r_{i,u}) - 1,
w_{i,t} = (1[top decile] - 1[bottom decile])/N_±.
```

Time-series momentum scales each instrument to a volatility target `σ_{tgt}` with an exponentially weighted volatility whose centre of mass is `δ/(1 - δ) = 60` days, where 261 annualises daily variance and `r` is a daily excess return:

```text
σ_t^2 = 261Σ_{i=0}^∞ (1 - δ)δ^i (r_{t-1-i} - r̄_t)^2,
r^{TSMOM}_{t,t+1} = sign(r_{t-k,t}) (σ_{tgt}/σ_t) r_{t,t+1}.
```

Hurst et al. average the signs over horizons and scale the book to 10 % volatility:

```text
w_{i,t} = (1/3)Σ_{k ∈ {1,3,12}}sign(R^{(k)}_{i,t})(1/σ_{i,t}),
√(wᵀ Σ w) = 10 %,
```

where `R^{(k)}_{i,t}` is the trailing `k`-month excess return and `Σ` the covariance matrix. Daniel and Moskowitz scale the winner-minus-loser return by its conditional mean `μ_t` and variance `σ_t^2`, with `λ` chosen to hit a volatility target; Blitz et al. rank the 12-1 month sum of residuals `e_{i,u}` from a 36-month three-factor regression, standardised by their own standard deviation:

```text
w*_t = (1/(2λ)) (μ_t/σ_t^2),
RM_{i,t} = (Σ_{u=t-12}^{t-2} e_{i,u})/(sd(e_{i,u})_{u=t-12}^{t-2}).
```

Lo and MacKinlay's contrarian weight is `w_{i,t} = -(1/N) (r_{i,t-1} - r̄_{t-1})` with `r̄` the equal-weighted market return.

**Canonical sources.** [Jegadeesh and Titman 1993](https://ideas.repec.org/a/bla/jfinan/v48y1993i1p65-91.html); [Carhart 1997](https://ideas.repec.org/a/bla/jfinan/v52y1997i1p57-82.html) (the UMD factor; its finding for fund managers is that momentum explains the "hot hands" result); [Moskowitz, Ooi and Pedersen 2012](https://pages.stern.nyu.edu/~lpederse/papers/TimeSeriesMomentum.pdf); [Hurst, Ooi and Pedersen 2017](https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing); [Daniel and Moskowitz 2016](https://www.kentdaniel.net/papers/published/jfe_16.pdf); [Blitz, Huij and Martens 2011](https://repub.eur.nl/pub/22252/ResidualMomentum-2011.pdf); [Lehmann 1990](https://ideas.repec.org/a/oup/qjecon/v105y1990i1p1-28..html); [Lo and MacKinlay 1990](https://ideas.repec.org/a/oup/rfinst/v3y1990i2p175-205.html).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Cross-sectional momentum (12-1, rank-centred weights) | Built | engines · `backtest.strategy.CrossSectionalMomentum` (slot `strategies` name `xs_momentum`); `fund.strategies.CrossSectionalMomentumLS` (`xs_momentum_ls`); engines · `fund.signals`: `cross_sectional_momentum`, `rank_weights`, `trailing_return` | [Systematic strategies](systematic-strategies.md) |
| Time-series momentum and multi-horizon trend | Built | engines · `fund.strategies.TimeSeriesMomentum` (`tsmom`), `TrendFollowing` (`trend_following`); `fund.signals`: `tsmom_weights`, `trend_weights`, `ewma_volatility`, `backtest_weights` | [Systematic strategies](systematic-strategies.md) |
| UMD (momentum) factor and Carhart-style attribution inputs | Built | engines · `fund.factors`: `momentum_factor`, `fama_french_factors` | [Systematic strategies](systematic-strategies.md) |
| Volatility-managed exposure and regime gating, the building blocks of a crash guard | Built | `fund.signals.vol_managed`; models · `regimes.gating.RegimeGatedStrategy` | [Regimes](regimes.md) |
| Residual (idiosyncratic) momentum | Built | engines · `fund.momentum`: `residual_momentum_scores`, `residual_momentum_weights`; `fund.strategies.ResidualMomentumLS` (`residual_momentum_ls`) | [Systematic strategies](systematic-strategies.md) |
| Daniel–Moskowitz dynamic momentum (bear-market indicator and conditional volatility), out of sample; the in-sample GJR-GARCH variant is not implemented | Built | engines · `fund.momentum`: `dynamic_momentum_scale`, `dynamic_momentum_weights`, `DynamicMomentum` | [Systematic strategies](systematic-strategies.md) |
| Jegadeesh–Titman overlapping `K`-portfolio book | Not built | rebalancing is a single book | none |
| Cross-sectional short-term reversal as a strategy | Partial: only an expression recipe and a single-asset z-score strategy (`zscore_reversion`) | `backtest.strategy.ZScoreMeanReversion`; the expression `CSRank(-(`close / Ref(`close, 5) - 1))` | [Expressions](expressions.md), [Recipes](recipes.md) |

**Compose.** Three momentum books on the same synthetic panel, then a volatility-managed overlay. The panel has a small drift per name by construction, so cross-sectional momentum looks good; the numbers show how to read the result objects, not that momentum works.

```python
import math, random
from vietquant import analytics
from vietquant.fund.signals import (
    backtest_weights, cross_sectional_momentum, trend_weights, tsmom_weights, vol_managed, ewma_volatility,
)

rng = random.Random(3)
names = ["A", "B", "C", "D", "E", "F"]
drift = dict(zip(names, (0.0006, 0.0004, 0.0002, 0.0, -0.0003, -0.0005)))
T = 1500
returns = {n: [drift[n] + 0.01 * rng.gauss(0, 1) for _ in range(T)] for n in names}   # decimal daily returns

# time-series momentum: sign of the 12-month return, scaled to 40% vol per instrument (MOP 2012)
w_ts = tsmom_weights(returns, lookback=252, vol_target=0.4)
# trend following: average of 1, 3, 12-month signs, book scaled to 10% vol (HOP 2017)
w_tr = trend_weights(returns, lookbacks=(21, 63, 252), vol_target=0.10)
# cross-sectional momentum: 12-1 month, rank-centred weights, gross 2 (long 1, short 1)
w_xs = cross_sectional_momentum(returns, lookback=252, skip=21, gross=2.0)

for label, w in (("tsmom", w_ts), ("trend", w_tr), ("xs_mom", w_xs)):
    bt = backtest_weights(returns, w, cost_bps=5.0)
    r = [x for x in bt.returns if x is not None]
    print(f"{label:7s} Sharpe {analytics.sharpe_ratio(r, periods_per_year=252):5.2f}  mean turnover {sum(bt.turnover) / len(bt.turnover):.3f}/day")

# volatility management (Moreira-Muir): scale a return stream by c / sigma^2, with an expanding-window c
r0 = returns["A"]
vol = ewma_volatility(r0)
managed = vol_managed(r0, [v * v if v is not None else None for v in vol])
print(type(managed).__name__, [k for k in dir(managed) if not k.startswith("_")][:8])
```

```text
tsmom   Sharpe  0.27  mean turnover 0.141/day
trend   Sharpe  0.13  mean turnover 0.268/day
xs_mom  Sharpe  1.02  mean turnover 0.155/day
VolManaged ['c', 'calibration', 'exposure', 'returns']
```

The cost of 5 bps per unit of turnover is charged in `backtest_weights`; the turnover column is what the cost scales with. Run `vol_managed` with `calibration="expanding"` (the default) so the scale constant uses only past data; `"insample"` is flagged as look-ahead.

## 6. Carry, value, factor models and anomalies

**What it is.** Factors are long-short portfolios formed on a characteristic: *value* (cheap against expensive), *carry* (the return you earn if prices do not move), *quality*, *low risk*, *size*, and the market's own beta. A factor model explains a strategy's return as exposures to those portfolios, and the intercept is what is left. "Anomalies" are the characteristics that predict returns in the cross-section.

**When it works and when it fails.**

- *Value and momentum diversify each other.* [Asness, Moskowitz and Pedersen](https://pages.stern.nyu.edu/~lpederse/papers/ValMomEverywhere.pdf): value and momentum are "negatively correlated with each other, both within and across asset classes", with a correlation of about −0.60, and "in every market, the value/momentum combination outperforms either value or momentum by itself". Value is "significantly negatively related to liquidity risk globally".
- *Carry predicts across asset classes and has downturns.* [Koijen, Moskowitz, Pedersen and Vrugt](https://pages.stern.nyu.edu/~lpederse/papers/Carry.pdf): "carry predicts returns both in the cross section and time series", and "carry downturns" coincide "with global recessions and liquidity crises".
- *Low risk.* [Frazzini and Pedersen](https://pages.stern.nyu.edu/~lpederse/papers/BettingAgainstBeta.pdf): "when funding constraints tighten, the return of the BAB factor is low"; [Ang, Hodrick, Xing and Zhang](https://business.columbia.edu/faculty/research/cross-section-volatility-and-expected-returns): high idiosyncratic-volatility stocks have "abysmally low average returns".
- *Five factors beat three.* [Fama and French 2015](https://ideas.repec.org/a/eee/jfinec/v116y2015i1p1-22.html): adding profitability and investment makes the value factor "redundant for describing average returns in the sample we examine"; the model fails on small stocks that "invest a lot despite low profitability".
- *Most published anomalies shrink or fail.* [Hou, Xue and Zhang](https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2019-2133..html): with microcaps mitigated "65% of the 452 anomalies ... cannot clear the single test hurdle of the absolute t-value of 1.96", and 82 % fail the multiple-test hurdle of 2.78. [Jensen, Kelly and Pedersen](https://ideas.repec.org/a/bla/jfinan/v78y2023i5p2465-2518.html) reach a different verdict: most factors replicate, cluster into 13 themes, and work out of sample in 93 countries. [McLean and Pontiff](https://www.cfainstitute.org/en/research/cfa-digest/2016/06/does-academic-research-destroy-stock-return-predictability-digest-summary): returns are 26% lower out of sample and 58% lower after publication (relative to the in-sample return).
- *Turnover control converts gross into net.* [Novy-Marx and Velikov](https://ideas.repec.org/a/oup/rfinst/v29y2016i1p104-147..html): a buy/hold spread "is the most effective cost mitigation technique"; "most anomalies with less than 50% turnover per month generate significant net spreads when designed to mitigate transaction costs; few with higher turnover do", and size, value and profitability "have the greatest capacity to support new capital".
- *Seasonality.* [Heston and Sadka](https://w4.stern.nyu.edu/finance/docs/pdfs/Seminars/063f-sadka.pdf) document that stocks with high returns in a calendar month tend to have them every year in that month, up to 20 annual lags.

**Core formulas.** Carry, with spot `S_t`, futures price `F_t` and capital `X_t` (collateralised, `X_t = F_t`), annualised by `365/days`:

```text
C_t = (S_t - F_t)/X_t,
return = carry + E[price appreciation] + unexpected shock.
```

Asness et al. weight each score by its demeaned rank within an asset class and average value and momentum, with `rank(s_{i,t})` the rank of score `s_{i,t}` and `rank̄_t` its cross-sectional mean:

```text
w_{i,t} = c_t(rank(s_{i,t}) - rank̄_t),
c_t = 2/(Σ_j|rank(s_{j,t}) - rank̄_t|),
VME_t = (1/2)(VAL_t + MOM_t).
```

The factor regression and the Carhart momentum factor, with `SU`, `BU`, `SD`, `BD` the small and big up and down portfolios sorted on 12-2 month returns:

```text
r_{p,t} - r_{f,t} = α_p + β_p(MKT_t - r_{f,t}) + s_p SMB_t + h_p HML_t + m_p UMD_t + ε_t,
UMD = (1/2)(SU + BU) - (1/2)(SD + BD).
```

Betting against beta, with low- and high-beta portfolios `L` and `H` and betas `β^L,β^H`, uses a shrunk beta; and net return after costs with one-way cost `c` and one-way turnover `TO_t` (weights `w` against drifted weights `w^{drift}`):

```text
r^{BAB}_{t+1} = (r^L_{t+1} - r_f)/(β^L_t) - (r^H_{t+1} - r_f)/(β^H_t),
β̂_i = 0.6 β̂^{TS}_i + 0.4·1,
r^{net}_t = r^{gross}_t - c TO_t,
TO_t = (1/2)Σ_i|w_{i,t} - w^{drift}_{i,t-1}|.
```

Novy-Marx and Velikov's buy/hold spread enters at rank `≤ q_{in}` and exits only when the rank exceeds `q_{out} > q_{in}`.

**Canonical sources.** [Asness, Moskowitz and Pedersen](https://pages.stern.nyu.edu/~lpederse/papers/ValMomEverywhere.pdf); [Koijen et al.](https://pages.stern.nyu.edu/~lpederse/papers/Carry.pdf); [Fama and French 2015](https://ideas.repec.org/a/eee/jfinec/v116y2015i1p1-22.html); [Frazzini and Pedersen](https://pages.stern.nyu.edu/~lpederse/papers/BettingAgainstBeta.pdf); [Asness, Frazzini and Pedersen, Quality minus junk](https://ideas.repec.org/a/spr/reaccs/v24y2019i1d10.1007_s11142-018-9470-2.html); [Hou, Xue and Zhang](https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2019-2133..html); [Jensen, Kelly and Pedersen](https://ideas.repec.org/a/bla/jfinan/v78y2023i5p2465-2518.html); [McLean and Pontiff](https://www.cfainstitute.org/en/research/cfa-digest/2016/06/does-academic-research-destroy-stock-return-predictability-digest-summary); [Novy-Marx and Velikov](https://ideas.repec.org/a/oup/rfinst/v29y2016i1p104-147..html); [Frazzini, Israel and Moskowitz](https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs-of-Asset-Pricing-Anomalies); [Heston and Sadka](https://w4.stern.nyu.edu/finance/docs/pdfs/Seminars/063f-sadka.pdf).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Futures and FX carry, carry-ranked weights, carry strategy | Built | engines · `fund.signals`: `futures_carry`, `fx_carry`, `carry_weights`; `fund.strategies.CarryStrategy` (slot `strategies` name `carry`) | [Systematic strategies](systematic-strategies.md) |
| Value for non-equity assets (5-year reversal) | Built | `fund.signals`: `value_scores`, `value_weights` | [Systematic strategies](systematic-strategies.md) |
| Fama–French factors, UMD, quality minus junk, betting against beta, characteristic sorts | Built | engines · `fund.factors`: `fama_french_factors`, `momentum_factor`, `qmj_factor`, `bab_factor`, `characteristic_sort`, `CharacteristicsPanel` | [Systematic strategies](systematic-strategies.md), [Fund risk](fund-risk.md) |
| Factor reports (IC, quantile spreads, Newey–West) and factor-zoo selection | Built | models · `features.factors`: `factor_report`; `portfolio.factor_zoo`: `double_selection`; `vietquant methods factor-test` | [Features](features.md), [Research methods](research-methods.md) |
| Hysteresis (buy/hold spread) and a turnover cap | Partial: only on one strategy | `ml.strategy.MLSignalStrategy` parameters `buffer`, `max_turnover` | [Top-N picks after costs](topn-costs.md) |
| Value plus momentum and multi-factor composites as registered strategies | Built | engines · `fund.momentum`: `value_momentum_weights`, `multi_factor_blend`; `fund.strategies.ValueMomentumLS` (`value_momentum_ls`), `MultiFactorBlend` (`multi_factor_blend`) | [Systematic strategies](systematic-strategies.md) |
| Low volatility and idiosyncratic-volatility strategy | Partial: inputs only | `features.indicators`: `realized_volatility`, `rolling_beta`; `portfolio.optimize` method `min_variance` | [Portfolio](portfolio.md) |
| Cross-sectional seasonality (same calendar month, annual lags) | Partial: time-series version only | `features.seasonality`: `expanding_seasonal_mean`, `event_window_returns`, `vn_event_dates` | [Features](features.md) |
| Post-earnings-announcement drift | Not built | point-in-time earnings per share exists in `features.fundamental_ratios` | none |

**Compose.** Carry and value as cross-sectional ranks on a small synthetic cross-section. The inputs are made up; the point is the shapes: a carry per instrument, a value score per instrument, and rank-centred weights with gross 2.

```python
import random
from vietquant.fund.signals import carry_weights, futures_carry, value_scores, value_weights

# Carry = (S - F) / F annualised; rank across instruments, long high carry / short low carry
carry_by_name = {
    "CL": [futures_carry(80.0, 78.4, days=60)],      # backwardation: positive carry
    "GC": [futures_carry(2000.0, 2030.0, days=60)],  # contango: negative carry
    "ZN": [futures_carry(110.0, 109.5, days=90)],
}
print({k: round(v[0], 4) for k, v in carry_by_name.items()})
print(carry_weights(carry_by_name, mode="rank", gross=2.0)[0])

# Value as in Asness-Moskowitz-Pedersen for non-equities: log(mean price 4.5-5.5y ago / price today)
rng = random.Random(5)
T = 252 * 6
rets = {n: [mu + 0.01 * rng.gauss(0, 1) for _ in range(T)] for n, mu in (("X", -0.0006), ("Y", 0.0), ("Z", 0.0006))}
v = value_scores(rets, years=5.0)
print({k: round(x[-1], 3) for k, x in v.items()})
print(value_weights(rets, years=5.0, gross=2.0)[-1])
```

```text
{'CL': 0.1241, 'GC': -0.0899, 'ZN': 0.0185}
{'GC': -1.0, 'ZN': 0.0, 'CL': 1.0}
{'X': 0.963, 'Y': 0.119, 'Z': -0.341}
{'Z': -1.0, 'Y': 0.0, 'X': 1.0}
```

The carry is `(S - F)/F×365/days`: a 60-day backwardation of 2 % is a 12 % annual carry. Rank-centred weights go long the highest carry and short the lowest, with the middle name at zero. The instrument that fell the most over the previous five years has the highest value score, so it gets the long.

## 7. Volatility

**What it is.** Three jobs share this family. *Forecasting* volatility (GARCH, realised measures). *Harvesting the variance risk premium*, the gap between the variance options imply and the variance that is realised. *Managing exposure* with volatility: scale a position down when volatility is high, up when it is low.

**When it works and when it fails.**

- *The premium is measured by a synthetic swap.* [Carr and Wu](https://ideas.repec.org/a/oup/rfinst/v22y2009i3p1311-1341.html) show "the risk-neutral expected value of return variance, also known as the variance swap rate, is well approximated by the value of a particular portfolio of options", and quantify the variance risk premium on five stock indexes and 35 individual stocks as the difference between realised variance and that synthetic rate.
- *Volatility timing raises Sharpe ratios.* [Moreira and Muir](https://amoreira2.github.io/alan-moreira.github.io/VolPortfolios_published.pdf): "managed portfolios that take less risk when volatility is high produce large alphas, increase Sharpe ratios, and produce large utility gains" because "changes in volatility are not offset by proportional changes in expected returns". For the market they report an alpha of 4.9 % and an appraisal ratio of 0.33. The scaling constant that matches unconditional volatility is estimated on the whole sample, which is look-ahead.
- *It does not help every asset.* [Harvey et al.](https://people.duke.edu/~charvey/Research/Published_Papers/P135_The_impact_of.pdf) study more than 60 assets: Sharpe ratios are higher with volatility scaling for equities and credit; for bonds, currencies and commodities the effect on Sharpe is "negligible"; and volatility targeting "consistently reduces the likelihood of extreme returns".
- *Selling variance has an unbounded loss.* A short variance swap pays `-N_{var}(RV - K_{var})`, which is linear in realised variance and has no cap on the loss; size it by the loss you can bear, not by the average premium.

**Core formulas.** Realised variance from `n` intraday returns, GARCH(1,1) and the discretised variance-swap strike by static replication (with `T` years to expiry, strikes `K_i` and spacing `Δ K_i`, out-of-the-money option prices `Q(K_i)`, forward `F`, first strike below the forward `K_0` and rate `r`):

```text
RV = Σ_{i=1}^n r_i^2,
σ_t^2 = ω + α ε_{t-1}^2 + β σ_{t-1}^2,
K_{var} = (2/T)Σ_i ((Δ K_i)/K_i^2)e^{rT} Q(K_i) - (1/T)(F/K_0 - 1)^2.
```

Volatility management and volatility targeting, with `f_{t+1}` a buy-and-hold excess return, `σ̂_t^2` the previous month's realised variance, `c` a scale constant, `σ*` the target and `L_{max}` a leverage cap:

```text
f^σ_{t+1} = (c/(σ̂^2_t)) f_{t+1},
w_t = min{L_{max}, (σ*)/σ̂_t}.
```

Surface models used to price and calibrate (Heston variance with mean-reversion speed `κ`, long-run variance `θ`, vol of vol `ξ` and spot-vol correlation `ρ`; raw SVI total variance in log-moneyness `k = ln(K/F)`):

```text
dv_t = κ(θ - v_t) dt + ξ√v_t dW^v_t,    d⟨W^S,W^v⟩ = ρ dt,
w(k) = a + b{ρ(k - m) + √((k - m)^2 + s^2)}.
```

**Canonical sources.** [Carr and Wu, Variance risk premiums](https://ideas.repec.org/a/oup/rfinst/v22y2009i3p1311-1341.html); [Moreira and Muir, Volatility-managed portfolios](https://amoreira2.github.io/alan-moreira.github.io/VolPortfolios_published.pdf); [Harvey et al., The impact of volatility targeting](https://people.duke.edu/~charvey/Research/Published_Papers/P135_The_impact_of.pdf); Gatheral, *The Volatility Surface* ([contents](https://catdir.loc.gov/catdir/toc/ecip0611/2006009977.html)); Bergomi, *Stochastic Volatility Modeling* ([publisher page](https://www.routledge.com/Stochastic-Volatility-Modeling/Bergomi/p/book/9781482244069)).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| GARCH(1,1), realised measures, jump tests | Built | foundation · `stats.volatility`: `fit_garch`; `stats.realized`; `stats.jumps` | [Time series](time-series.md), [High-frequency econometrics](high-frequency-econometrics.md) |
| Black–Scholes, trees, Heston, SABR, SVI/SSVI, Dupire, rough Heston, Monte Carlo, Fourier pricing | Built | models · `derivatives`: `pricing`, `heston`, `sabr`, `smile`, `localvol`, `rough_heston`, `montecarlo`, `fourier` | [Volatility models](volatility-models.md), [Derivatives](derivatives.md) |
| Variance swap strike, payoff and mark to market; trailing variance risk premium | Built | engines · `fund.relative_value`: `variance_swap_fair_strike`, `variance_swap_payoff`, `variance_risk_premium`, `realised_variance` | [Systematic strategies](systematic-strategies.md) |
| Volatility-managed returns and volatility-target sizing | Built | `fund.signals.vol_managed`; engines · `backtest.sizers.VolatilityTarget` (slot `sizers` name `vol_target`); `fund.strategies.RiskParityVolTarget` | [Framework and sizers](framework.md) |
| A short-volatility or volatility-carry strategy | Not built | needs an options-chain data source; Vietnam has no listed index options | [Systematic strategies](systematic-strategies.md) |

**Compose.** Fit GARCH to a simulated series with GARCH dynamics, and compute a causal variance risk premium against a flat implied volatility. The implied volatility is a stand-in; a real run reads it from an options data source.

```python
import math, random
from vietquant.fund.relative_value import realised_variance, variance_risk_premium
from vietquant.stats.volatility import fit_garch

rng = random.Random(2)
prices, vol = [100.0], 0.01
for _ in range(1500):                         # GARCH(1,1) data-generating process
    vol = math.sqrt(2e-6 + 0.08 * (vol * rng.gauss(0, 1)) ** 2 + 0.90 * vol ** 2)
    prices.append(prices[-1] * math.exp(vol * rng.gauss(0, 1)))
rets = [math.log(b / a) for a, b in zip(prices, prices[1:])]

m = fit_garch(rets)
print(f"GARCH(1,1): omega {m.omega:.2e}, alpha {m.alpha:.3f}, beta {m.beta:.3f}, persistence {m.alpha + m.beta:.3f}")

# Variance risk premium = implied variance - realised variance (positive: variance sellers were paid)
implied = [0.17] * len(prices)                 # a flat 17% implied-vol quote, for illustration only
vrp = variance_risk_premium(implied, prices, 21, mode="trailing")   # causal: trailing realised variance
last = [x for x in vrp if x is not None][-1]
print(f"trailing 21-day realised variance {realised_variance(prices[-22:]):.4f}, last VRP {last:+.4f}")
```

```text
GARCH(1,1): omega 2.93e-06, alpha 0.056, beta 0.914, persistence 0.970
trailing 21-day realised variance 0.0186, last VRP +0.0103
```

The data-generating process has `α = 0.08` and `β = 0.90`; the fit recovers a persistence of 0.97 against a true 0.98. `mode="trailing"` uses realised variance up to the date, which an agent could know; `mode="realised"` uses the variance that follows, so it looks ahead and is for studying the premium, not trading it.

## 8. Crypto perpetuals: funding, basis and cross-venue

**What it is.** A perpetual future has no expiry. A periodic *funding* payment between longs and shorts pulls its price toward an index, so a holder pays or earns funding. Three families of trade follow: *funding or basis carry* (long spot against short perpetual, or the same on a dated future), *cross-venue* trades that use one venue's price to quote another, and the market making of section 1.

**When it works and when it fails.**

- *The arbitrage is real but shrinks and is not risk-free.* [He, Manela, Ross and von Wachter](https://arxiv.org/abs/2212.06888) derive no-arbitrage perpetual prices and report that "an implied arbitrage strategy yields high Sharpe ratios": 3.35 for Bitcoin "under high trading costs typical of retail investors", and up to 11.65 "for highly active market makers who pay no such fees". Deviations "diminish over time". The trade "is not risk-free even disregarding margin requirements and trading costs, simply because there is no predetermined expiration date": an arbitrageur must stay liquid longer than the market stays irrational.
- *Carry is large because arbitrage capital is scarce.* [Schmeling, Schrimpf and Todorov](https://www.bis.org/publications/working-paper-1087-crypto-carry) find the carry of crypto futures "can become very large (up to 60% p.a.) and varies strongly over time", averaging above 10 % a year, which they trace to "trend-chasing and attention by smaller investors seeking leveraged upside" and "the relative scarcity of 'arbitrage' capital". [Ackerer, Hugonnier and Jermann](https://arxiv.org/abs/2310.11771): "the futures price is given by the risk-neutral expectation of the spot sampled at a random time that reflects the intensity of the price anchoring".
- *Coins have momentum and attention effects.* [Liu and Tsyvinski](https://ideas.repec.org/p/nbr/nberwo/24877.html) find "a strong time-series momentum effect" and that "proxies for investor attention strongly forecast cryptocurrency returns"; [Liu, Tsyvinski and Wu](https://ideas.repec.org/a/bla/jfinan/v77y2022i2p1133-1177.html) find three factors (market, size, momentum) capture the cross-section of expected returns. The abstracts do not report costs, capacity or decay.
- *The reference price matters.* Hyperliquid's oracle is "the weighted median of Binance, OKX, Bybit, Kraken, Kucoin, Gate IO, MEXC, Bitfinex, and Hyperliquid spot mid prices", with weights 3, 2, 2, 1, 1, 1, 1, 1, 1, published every 3 seconds, and it is used for funding, margining and liquidation ([oracle](https://hyperliquid.gitbook.io/hyperliquid-docs/hypercore/oracle.md)). Perpetuals on assets with primary spot liquidity outside Hyperliquid, such as BTC, do not include Hyperliquid spot prices in the oracle.
- *Venue conventions differ.* Binance pays funding on mark price times contract size; Hyperliquid pays `position_size * oracle_price * funding_rate`, and "the spot oracle price is used to convert the position size to notional value, not the mark price" ([funding](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding.md)). Funding is "purely peer-to-peer and no fees are collected on the payments" on both.

**Core formulas.** Binance USDⓈ-M funding ([FAQ](https://www.binance.com/en/support/faq/introduction-to-binance-futures-funding-rates-360033525031)), with `P̄` the time-weighted average premium index over the window, `I` the 8-hour interest rate (0.01 % for most symbols) and `N` the funding interval in hours (default 8):

```text
F = (P̄ + clamp(I - P̄, -0.05%, +0.05%))/(8/N),
P̄ = (Σ_{k=1}^n k P_k)/(Σ_{k=1}^n k),
P = (max(0,ImpactBid - Index) - max(0,Index - ImpactAsk))/(Index),
```

and the funding amount is the nominal value times `F`. Hyperliquid uses the same 8-hour formula, samples the premium every 5 seconds, averages it over the hour and pays one eighth of the result each hour, capped at 0.5 % an hour. For a long position that holds a short perpetual against spot, one funding payment earns

```text
carry = N F_{8h}·k - C_{trade} - C_{slip},
b = (F/S - 1)(365/(days)),
```

where `N` is the notional, `F_{8h}` the 8-hour funding rate (positive means longs pay shorts), `k` the number of settlements held, `C_{trade}` the fees, `C_{slip}` the cost of crossing both spreads, and `b` the annualised basis of a dated future with price `F` over spot `S`. The price legs cancel to first order.

**Canonical sources.** [He, Manela, Ross and von Wachter, Fundamentals of perpetual futures](https://arxiv.org/abs/2212.06888); [Ackerer, Hugonnier and Jermann, Perpetual futures pricing](https://arxiv.org/abs/2310.11771); [Schmeling, Schrimpf and Todorov, Crypto carry](https://www.bis.org/publications/working-paper-1087-crypto-carry); [Liu and Tsyvinski](https://ideas.repec.org/p/nbr/nberwo/24877.html); [Liu, Tsyvinski and Wu](https://ideas.repec.org/a/bla/jfinan/v77y2022i2p1133-1177.html); the exchange documents for [Binance funding](https://www.binance.com/en/support/faq/introduction-to-binance-futures-funding-rates-360033525031), [Hyperliquid funding](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding.md) and [Hyperliquid oracle](https://hyperliquid.gitbook.io/hyperliquid-docs/hypercore/oracle.md).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Premium index, average premium, funding rate (Binance form; Hyperliquid with `interval_hours=1`, `rate_cap=0.005`) | Built | engines · `fund.relative_value`: `premium_index`, `average_premium_index`, `funding_rate` | [Systematic strategies](systematic-strategies.md) |
| Funding accounting in the ledger and in simulation | Built | engines · `runtime.accounting` (`settle_funding`), `fund.relative_value.funding_pnl`, `hft.fees.FundingSchedule` | [Fees, funding, calibration](hft-calibration.md) |
| Hyperliquid and Binance USDⓈ-M adapters: books, trades, funding history, orders | Built | engines · `adapters.hyperliquid`, `adapters.binance_usdm`; `vietquant providers`; `vietquant feed` | [Hyperliquid](hyperliquid.md), [Binance USDⓈ-M](binance-usdm.md), [Live crypto](live-crypto.md) |
| Basis trade P&L and annualised basis | Built | `fund.relative_value`: `basis_trade_pnl`, `annualised_basis` | [Systematic strategies](systematic-strategies.md) |
| Cross-venue market making (Hyperliquid quoted at Binance's price) | Built | engines · `runtime.cross_venue.CrossVenueMaker`; `hft.reference.RefFeed` | [Cross-venue](cross-venue.md) |
| Fee tiers and rebates | Built | `hft.fees`: `hyperliquid_fees`, `binance_usdm_fees`; `vietquant hft fees` | [Market-making fees](market-making-fees.md) |
| Funding booked at oracle price (Hyperliquid) and the HIP-3 premium formula | Not built | the ledger and `funding_pnl` use the mark price | none |
| A delta-neutral funding or basis carry strategy with margin buffer | Not built | none | none |
| Coin factor builder (market, size, momentum) | Partial: generic sorts only | `fund.factors.characteristic_sort`, `fund.signals` momentum | [Crypto alpha](crypto-alpha.md) |
| Multi-reference (oracle-weighted) fair value | Not built | one reference per run | none |

**Compose.** Compute a funding rate from the venue formulas and compare funding yield, basis and fees. All inputs are illustrative; a run reads premiums and rates from an adapter.

```python
from decimal import Decimal
from vietquant.fund.relative_value import annualised_basis, average_premium_index, funding_rate, premium_index
from vietquant.hft.fees import hyperliquid_fees

# Binance USD-M funding: F = (P + clamp(I - P, -0.05%, +0.05%)) / (8 / N), here N = 8 hours
prem = average_premium_index([premium_index(60_020, 60_090, 60_000) for _ in range(8)])
print(f"premium {prem:.5%}  8h funding {funding_rate(prem):.5%}")

# Hyperliquid: same 8-hour formula, paid hourly at 1/8 of it, cap 0.5%/hour
print(f"HL hourly funding {funding_rate(prem, interval_hours=1.0, rate_cap=0.005):.6%}")
print(f"annualised funding yield, 8h rate x 3 x 365: {funding_rate(prem) * 3 * 365:.1%}")

# Cash-and-carry on a dated future: basis annualised
print(f"annualised basis {annualised_basis(60_000, 61_500, days_to_expiry=45):.2%}")

# Fee tier decides the net: maker/taker for the base 14-day-volume tier
tier = hyperliquid_fees(Decimal(0))
print(tier)
```

```text
premium 0.03333%  8h funding 0.01000%
HL hourly funding 0.001250%
annualised funding yield, 8h rate x 3 x 365: 10.9%
annualised basis 20.28%
FeeTier(name='tier 0', min_volume=Decimal('0'), maker_bps=Decimal('1.500'), taker_bps=Decimal('4.500'), min_bnb=None)
```

A premium of 0.033 % is inside the band where the funding rate equals the interest rate, 0.01 % per 8 hours, which is 10.9 % a year if you could earn it every period. The fee tier matters more: at 1.5 bps maker and 4.5 bps taker, entering and leaving two legs costs several days of that funding.

## 9. Machine learning in asset pricing

**What it is.** Predicting returns from many characteristics with penalised regressions, trees and neural networks, then trading the forecasts. The discipline is as much in the validation (purged cross-validation, out-of-sample `R^2`, honest costs) as in the model.

**When it works and when it fails.**

- *Gains come from nonlinear interactions, on a small scale.* [Gu, Kelly and Xiu](https://dachxiu.chicagobooth.edu/download/ML_BKP.pdf): "large economic gains to investors using machine learning forecasts, in some cases doubling the performance of leading regression-based strategies", the best methods being trees and neural networks, which "trace their predictive gains to allowing nonlinear predictor interactions". Monthly stock-level `R^2` is "between 0.33% and 0.40%", a value-weighted long-short decile spread earns an annualised out-of-sample Sharpe ratio of 1.35, and the dominant signals are "variations on momentum, liquidity, and volatility". Those are forecasting results; this atlas has not verified a net-of-cost figure for them.
- *Standard features and a turnover-controlled portfolio.* Microsoft's [Qlib](https://github.com/microsoft/qlib) "supports diverse ML modeling paradigms, including supervised learning, market dynamics modeling, and RL". Its `Alpha158` feature set ([loader source](https://raw.githubusercontent.com/microsoft/qlib/main/qlib/contrib/data/loader.py)) and `TopkDropoutStrategy` ([source](https://raw.githubusercontent.com/microsoft/qlib/main/qlib/contrib/strategy/signal_strategy.py)) are the reference setup that VietQuant reproduces and measures against.
- *Anomaly fragility carries over.* Section 6's replication and decay evidence applies to ML signals built on the same characteristics.

**Core formulas.** Prediction and pooled out-of-sample `R^2` against the zero forecast, with `z_{i,t}` the characteristics of stock `i` at time `t`, `g*` the pricing function and `OOS` the set of test observations:

```text
r_{i,t+1} = g*(z_{i,t}) + ε_{i,t+1},
R^2_{oos} = 1 - (Σ_{(i,t) ∈ OOS} (r_{i,t+1} - r̂_{i,t+1})^2)/(Σ_{(i,t) ∈ OOS} r_{i,t+1}^2).
```

Two Alpha158 features, with `d` a window length, and the daily turnover bound of a top-`K` drop-`n` portfolio (hold `K` names equally, each day replace the `n` held names that rank worst by the best non-held names, so at most `2n` of `K` equal-weight slots trade; this bound is derived here):

```text
KMID = (close - open)/(open),
ROC_d = (close_{t-d})/(close_t),
turnover per day ≤ (2 n_{drop})/K.
```

**Canonical sources.** [Gu, Kelly and Xiu, Empirical asset pricing via machine learning](https://dachxiu.chicagobooth.edu/download/ML_BKP.pdf), 2020 (also on [IDEAS](https://ideas.repec.org/a/oup/rfinst/v33y2020i5p2223-2273..html)); [Qlib](https://github.com/microsoft/qlib) and its [strategy documentation](https://qlib.readthedocs.io/en/latest/component/strategy.html).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Model factories (ridge, lasso, forests, boosting, neural, ensembles) | Built; needs the `ml` extra | models · `ml.models.model_factory`; slot `ml_models` | [Experiments and ML](experiments.md), [Tutorial 11](tutorials/11-ml-pipeline.md) |
| Purged, combinatorial purged and walk-forward cross-validation; permutation importance | Built | models · `ml.cv`: `purged_kfold`, `combinatorial_purged`, `walk_forward_splits`, `cpcv_evaluate`; `ml.importance`: `mda`, `mdi` | [Model validation](model-validation.md) |
| Out-of-sample `R^2`, Diebold–Mariano, conformal intervals | Built | foundation · `stats.forecast`: `oos_r2`, `dm_test`; models · `ml.forecast`; `vietquant methods forecast-compare` | [Research methods](research-methods.md) |
| ML-driven strategy with threshold, rank and top-`K` drop modes, hysteresis and a turnover cap | Built | engines · `ml.strategy.MLSignalStrategy` (slot `strategies` name `ml_signal`); `ml.topn.topn_study` | [Top-N picks after costs](topn-costs.md) |
| Alpha158 and Alpha360 features, expression language, cross-sectional processors | Built | models · `features.alpha158`, `features.alpha360`, `features.expr`, `features.processors`; `vietquant factor` | [Alpha158](alpha158.md), [Expressions](expressions.md) |
| The 94-characteristic panel of Gu, Kelly and Xiu and a packaged expanding-window protocol runner | Not built | the pieces exist; the data build and the runner do not | none |

**Compose.** A purged cross-validation with a one-feature least-squares fit, scored by out-of-sample `R^2` and a Diebold–Mariano test against the zero forecast. The data have a weak planted signal (`β = 0.15` against noise of 0.9). The snippet uses only the standard library; the model factories need `pip install "vietquant[ml]"`.

```python
import random
from datetime import UTC, datetime, timedelta
from vietquant.ml.cv import purged_kfold
from vietquant.stats.forecast import dm_test, oos_r2
from vietquant.tables import Table

rng = random.Random(0)
n = 600
x = [rng.gauss(0, 1) for _ in range(n)]
y = [0.15 * a + 0.9 * rng.gauss(0, 1) for a in x]                  # a weak signal, as in return prediction
panel = Table({"ts": [datetime(2020, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(n)], "x": x, "y": y})

def ols_slope(idx):                                                  # one-feature least squares, no intercept
    return sum(x[i] * y[i] for i in idx) / sum(x[i] * x[i] for i in idx)

act, pred, loss_model, loss_zero = [], [], [], []
for s in purged_kfold(panel, n_splits=6, horizon=3, embargo=2):      # purge label overlap, embargo after the test block
    b = ols_slope(s.train)
    for i in s.test:
        act.append(y[i]); pred.append(b * x[i])
        loss_model.append((y[i] - b * x[i]) ** 2); loss_zero.append(y[i] ** 2)

print(f"R2_oos vs the zero forecast: {oos_r2(act, pred):+.4f}")
dm = dm_test([a - b for a, b in zip(loss_model, loss_zero)], horizon=3)   # negative statistic: the model has the smaller loss
print(f"Diebold-Mariano: {dm.statistic:+.2f}, p = {dm.pvalue:.4f}")
```

```text
R2_oos vs the zero forecast: +0.0273
Diebold-Mariano: -1.59, p = 0.1127
```

The model beats the zero forecast out of sample (`R^2_{oos} = 2.7 %` here is larger than the 0.3 % to 0.4 % monthly of Gu et al., because the synthetic signal is planted), but the Diebold–Mariano test does not reject equal accuracy at conventional levels with 600 observations. That is the kind of answer the validation tools are for.

## 10. Portfolio construction

**What it is.** Turning forecasts, or no forecasts at all, into weights: mean–variance, minimum variance, Black–Litterman, risk parity, hierarchical risk parity and their covariance estimators. The central problem is estimation error.

**When it works and when it fails.**

- *Optimisation error can beat the gain.* [DeMiguel, Garlappi and Uppal](https://heisetraining.at/pdf/DeMiguel-2009-Optimal-Versus-Naive-Diversification.pdf): "Of the 14 models we evaluate across seven empirical datasets, none is consistently better than the 1/N rule in terms of Sharpe ratio, certainty-equivalent return, or turnover, which indicates that, out of sample, the gain from optimal diversification is more than offset by estimation error."
- *Shrink the covariance.* [Ledoit and Wolf](http://www.ledoit.net/honey.pdf): "nobody should be using the sample covariance matrix for the purpose of portfolio optimization. It contains estimation error of the kind most likely to perturb a mean-variance optimizer."
- *Equilibrium views tame mean–variance.* [He and Litterman](https://people.duke.edu/~charvey/Teaching/IntesaBci_2001/GS_The_intuition_behind.pdf): the Black–Litterman optimum is "the market equilibrium portfolio plus a weighted sum of portfolios representing an investor's views", where plain mean–variance "can produce results that are extreme and not particularly intuitive".
- *Hierarchical risk parity needs no inversion.* [López de Prado](https://smallake.kr/wp-content/uploads/2020/04/SSRN-id2708678.pdf): HRP "can compute a portfolio on an ill-degenerated or even a singular covariance matrix, an impossible feat for quadratic optimizers"; its evidence is the author's own Monte Carlo, and the 1/N result above is the right control.
- *Risk parity sits between minimum variance and equal weight.* [Maillard, Roncalli and Teïletche](http://www.thierry-roncalli.com/download/erc.pdf): the volatility of the equal-risk-contribution portfolio "is located between those of minimum variance and equally-weighted portfolios", and "minimum-variance portfolios generally suffer from the drawback of portfolio concentration".
- *Breadth budgets the information ratio.* The fundamental law `IR = IC√(BR)`, with a transfer coefficient for constraints ([CFA Institute reading](https://www.cfainstitute.org/insights/professional-learning/refresher-readings/2026/analysis-active-portfolio-management)), says more independent bets can substitute for skill, but effective breadth is rarely the nominal number of positions.

**Core formulas.** Mean–variance with expected returns `μ`, covariance `Σ` and risk tolerance `θ`; the minimum-variance and unconstrained maximum-Sharpe solutions; Black–Litterman with equilibrium returns `Π = δΣ w_{mkt}`, pick matrix `P`, view returns `Q`, view uncertainty `Ω` and prior scale `τ`:

```text
min_w (1/2) wᵀ Σ w - θ μᵀ w s.t. 1ᵀ w = 1,
w_{min} = (Σ⁻¹1)/(1ᵀ Σ⁻¹1),
w_{SR} ∝ Σ⁻¹(μ - r_f1),
```

```text
μ_{BL} = Π + τΣ Pᵀ(PτΣ Pᵀ + Ω)⁻¹(Q - PΠ).
```

Equal risk contribution, with risk contribution `RC_i` and weights `w` solving `RC_i = RC_j` for all `i,j`; HRP's correlation distance and its recursive-bisection split between the left and right clusters `L,R` with cluster variances `V_L,V_R` under inverse-variance weights; Ledoit–Wolf shrinkage of the sample covariance `S` toward a structured target `F` with intensity `δ̂`:

```text
RC_i = w_i(((Σ w)_i)/(√(wᵀ Σ w))),
d_{ij} = √((1/2)(1 - ρ_{ij})),
α_L = 1 - V_L/(V_L + V_R),
Σ̂ = δ̂ F + (1 - δ̂)S.
```

**Canonical sources.** [Markowitz's Nobel lecture](https://www.nobelprize.org/uploads/2018/06/markowitz-lecture.pdf); [DeMiguel, Garlappi and Uppal](https://heisetraining.at/pdf/DeMiguel-2009-Optimal-Versus-Naive-Diversification.pdf); [He and Litterman](https://people.duke.edu/~charvey/Teaching/IntesaBci_2001/GS_The_intuition_behind.pdf); [Ledoit and Wolf, Honey, I shrunk the sample covariance matrix](http://www.ledoit.net/honey.pdf); [López de Prado, Building diversified portfolios that outperform out of sample (HRP)](https://smallake.kr/wp-content/uploads/2020/04/SSRN-id2708678.pdf); [Maillard, Roncalli and Teïletche](http://www.thierry-roncalli.com/download/erc.pdf); [skfolio's description of nested clusters optimisation](https://skfolio.org/generated/skfolio.optimization.NestedClustersOptimization.html).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Minimum variance, mean–variance, maximum Sharpe, 1/N, inverse volatility, risk parity, HRP and ten more optimisers behind one call | Built | models · `portfolio.optimize`, `portfolio.hierarchical_risk_parity`, `portfolio.risk_parity`, `portfolio.Constraints`; slot `optimizers` | [Portfolio](portfolio.md), [Tutorial 10](tutorials/10-portfolio-optimization.md) |
| Black–Litterman (with Idzorek confidences), entropy pooling | Built | `portfolio.optimize.black_litterman`; `portfolio.priors`: `black_litterman_idzorek`, `entropy_pooling` | [Portfolio estimators](portfolio-estimators.md) |
| Covariance estimators: sample, EWMA, Ledoit–Wolf (three targets), OAS, denoised, detoned, Gerber, graphical lasso, regime-adjusted | Built | `portfolio.estimate_covariance_ext`; slot `covariance_estimators` | [Portfolio estimators](portfolio-estimators.md) |
| HERC, nested clusters optimisation, Schur-complementary allocation | Built | `portfolio.hierarchical`: `herc`, `nco`, `schur_complementary` | [Portfolio estimators](portfolio-estimators.md), [Tutorial 24](tutorials/24-portfolio-risk-measures.md) |
| Risk-contribution and tail-risk budgeting (CVaR, CDaR, MAD) | Built | `portfolio.meanrisk`: `mean_risk`, `risk_budgeting`; slot `risk_measures` | [Portfolio](portfolio.md) |
| Re-optimising strategy on the bar engine | Built | engines · `portfolio.strategy.OptimizedPortfolio` (slot `strategies` name `optimized_portfolio`) | [Portfolio](portfolio.md) |
| Whole-lot allocation; drift-triggered rebalancing | Built | `portfolio.discrete`: `discrete_allocation`; `portfolio.schedule` | [Rebalancing](rebalancing.md) |
| Cost-aware learned portfolio (Jensen et al.) | Built | `portfolio.learned.learn_portfolio`; `vietquant methods learn-portfolio` | [Research methods](research-methods.md) |
| Fundamental law and transfer coefficient | Built | engines · `fund.sizing`: `fundamental_law_ir`, `required_breadth`, `transfer_coefficient` | [Fund risk](fund-risk.md) |
| An out-of-sample horse race of allocators with a significance verdict against 1/N | Not built | the pieces (`Study`, `spa_test`) exist | none |
| Critical Line Algorithm and robust or resampled mean–variance | Not built | none | none |

**Compose.** Estimate a covariance two ways and let three optimisers weigh four assets with a common factor. The same call handles every optimiser by name, so swapping one is a one-word change; plug in your own with `layers.plug` (see the end of this page).

```python
import random
from vietquant.portfolio import estimate_covariance_ext, optimize

rng = random.Random(4)
T, names = 500, ["EQ", "BOND", "CMDTY", "CRYPTO"]
vol = [0.010, 0.004, 0.008, 0.030]
common = [rng.gauss(0, 1) for _ in range(T)]
rets = [[vol[j] * (0.5 * common[t] + 0.85 * rng.gauss(0, 1)) for j in range(4)] for t in range(T)]

for method in ("sample", "ledoit_wolf"):
    cov = estimate_covariance_ext(rets, method=method)
    for opt in ("min_variance", "risk_parity", "hrp"):
        a = optimize(opt, cov, names=names)
        print(f"{method:12s}{opt:13s}", {k: round(v, 3) for k, v in zip(names, a.weights)})
```

```text
sample      min_variance  {'EQ': 0.07, 'BOND': 0.806, 'CMDTY': 0.124, 'CRYPTO': 0.0}
sample      risk_parity   {'EQ': 0.209, 'BOND': 0.478, 'CMDTY': 0.25, 'CRYPTO': 0.063}
sample      hrp           {'EQ': 0.13, 'BOND': 0.676, 'CMDTY': 0.181, 'CRYPTO': 0.013}
ledoit_wolf min_variance  {'EQ': 0.057, 'BOND': 0.82, 'CMDTY': 0.122, 'CRYPTO': 0.0}
ledoit_wolf risk_parity   {'EQ': 0.207, 'BOND': 0.479, 'CMDTY': 0.248, 'CRYPTO': 0.066}
ledoit_wolf hrp           {'EQ': 0.125, 'BOND': 0.673, 'CMDTY': 0.189, 'CRYPTO': 0.013}
```

Minimum variance concentrates in the lowest-volatility asset and holds none of the highest; risk parity spreads risk; HRP sits between. With 500 observations on 4 assets shrinkage changes the weights little, which is what the estimation-error argument predicts when `T ≫ N`.

## 11. Sizing and risk

**What it is.** How much to hold (sizing) and how bad it can get (risk). Sizing covers Kelly, volatility targeting and drawdown control. Risk covers value at risk, expected shortfall, extreme-value tails and their backtests.

**When it works and when it fails.**

- *Kelly maximises long-run growth and punishes over-betting.* [Kelly](https://archive.org/stream/bstj35-4-917/bstj35-4-917_djvu.txt): "The maximum exponential rate of growth of the gambler's capital is equal to the rate of transmission of information over the channel." [Thorp](https://gwern.net/doc/statistics/decision/2006-thorp.pdf) states that the log-optimal strategy eventually beats any essentially different one almost surely, and "The expected time for the current capital `X_n` to reach any fixed preassigned goal `C` is, asymptotically, least with a strategy which maximizes `E log X_n`". Growth is asymmetric: twice Kelly has zero growth in the continuous model, half Kelly keeps 75 % of the excess growth.
- *Drawdown control.* [Grossman and Zhou](https://econpapers.repec.org/RePEc:bla:mathfi:v:3:y:1993:i:3:p:241-276): hold risky exposure "in proportion to the 'surplus' `W_t - α M_t`" so wealth never falls more than `1 - α` from its running maximum. It differs from constant-proportion portfolio insurance in keeping a stochastic floor. The guarantee holds only with continuous rebalancing and no gaps.
- *Volatility targeting reduces extremes.* Section 7: Moreira–Muir and Harvey et al.
- *Expected shortfall is the regulatory tail measure.* [Basel MAR33](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/33/inforce/2023-01-01/published/2020-06-05): "a bank must use a 97.5th percentile, one-tailed confidence level" and calibrate to "a period of stress"; back-testing ([MAR32](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/32/inforce/2023-01-01/published/2020-03-27)) uses a 99th percentile VaR and counts exceptions over 250 trading days. [Acerbi and Tasche](https://arxiv.org/abs/cond-mat/0104295) show one definition of ES is "robust in the sense of yielding a coherent risk measure regardless of the underlying distributions".
- *Tails need a tail model.* [McNeil and Frey](https://faculty.washington.edu/ezivot/econ589/EVT_Mcneil_Frey_2000.pdf) combine GARCH with extreme value theory and show it "gives better 1-day estimates than methods which ignore the heavy tails of the innovations or the stochastic nature of the volatility". The threshold choice trades bias against variance.

**Core formulas.** Kelly for a bet with win probability `p` and net odds `b`, and for a continuous asset with excess mean `μ`, volatility `σ` and risk-free rate `r`; the growth rate at a fraction `c` of Kelly; and the VietQuant-implemented probability that wealth ever falls to a fraction `x` of its start at Kelly multiple `c` (with `r = 0`):

```text
G(f) = p ln(1 + bf) + (1 - p)ln(1 - f), f* = p - (1 - p)/b;
g(f) = r + fμ - (1/2) f^2 σ^2, f* = μ/σ^2;
```

```text
g(cf*) = r + (μ^2/σ^2)(c - c^2/2),
P(wealth falls to x) = x^{2/c - 1}.
```

Grossman–Zhou drawdown control, volatility targeting, and tail measures, with loss `L` and confidence `α`; the peaks-over-threshold formulas use threshold `u`, shape `ξ`, scale `β`, `n` observations and `N_u` exceedances:

```text
W_t ≥ α M_t, M_t = max_{s ≤ t} W_s, π_t = k (W_t - α M_t);
VaR_α(L) = inf{x:P(L ≤ x) ≥ α}, ES_α(L) = (1/(1 - α))∫_α^1 VaR_u(L) du,
```

```text
VaR_p = u + (β/ξ)[((n/N_u)(1 - p))^{-ξ} - 1],
ES_p = (VaR_p)/(1 - ξ) + (β - ξ u)/(1 - ξ)   (ξ < 1).
```

Here `π_t` is the risky holding, `k = μ/σ^2` for log utility, and the capped weight of volatility targeting is in section 7.

**Canonical sources.** [Kelly 1956](https://archive.org/stream/bstj35-4-917/bstj35-4-917_djvu.txt); [Thorp's chapter on the Kelly criterion](https://gwern.net/doc/statistics/decision/2006-thorp.pdf); [Grossman and Zhou 1993](https://econpapers.repec.org/RePEc:bla:mathfi:v:3:y:1993:i:3:p:241-276); [Acerbi and Tasche](https://arxiv.org/abs/cond-mat/0104295); Basel [MAR32](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/32/inforce/2023-01-01/published/2020-03-27) and [MAR33](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/33/inforce/2023-01-01/published/2020-06-05); [McNeil and Frey 2000](https://faculty.washington.edu/ezivot/econ589/EVT_Mcneil_Frey_2000.pdf).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Kelly (discrete, continuous, multi-asset), growth rate, drawdown-probability inverse, rolling causal Kelly | Built | engines · `fund.sizing`: `kelly_fraction`, `kelly_growth_rate`, `kelly_multi`, `kelly_fraction_series`, `kelly_drawdown_probability`; foundation · `analytics.kelly_criterion` | [Fund risk](fund-risk.md), [Analytics](analytics.md) |
| Engine sizers: fixed, percent, all-in, fixed risk, Kelly, volatility target | Built | engines · `backtest.sizers` (slot `sizers`) | [Framework and sizers](framework.md) |
| Kelly on a Sharpe ratio shrunk for the search that found it; Grossman–Zhou drawdown cushion as a sizer | Built | engines · `fund.sizing`: `kelly_fraction_from_evidence`, `kelly_fraction_from_returns`, `EvidenceKelly`, `DrawdownCushion`, `gz_cushion_scale` (slot `sizers`: `evidence_kelly`, `drawdown_cushion`); pure functions `gz_floor`, `gz_risky_allocation` | [Portfolio](portfolio.md), [Fund risk](fund-risk.md) |
| Historical and parametric VaR and CVaR, EVaR, CDaR, a factor risk model | Built | foundation · `analytics.value_at_risk`, `analytics.conditional_value_at_risk`; models · `portfolio.risk`, `portfolio.riskmeasures` | [Portfolio](portfolio.md), [Market risk](market-risk.md) |
| VaR backtests (Kupiec, Christoffersen, Basel traffic light, Acerbi–Székely), forecast scoring | Built | models · `risk.backtest`, `risk.scoring` | [Market risk](market-risk.md) |
| Extreme value theory: GPD, POT VaR and ES, Hill, GEV, conditional EVT | Built | foundation · `stats.evt`: `fit_pot`, `pot_var`, `pot_es`, `conditional_evt` | [Statistical arbitrage](statistical-arbitrage.md), [Market risk](market-risk.md) |
| Live protections: maximum drawdown, stop-loss guard, cooldown, kill switch, reconciliation | Built | engines · `runtime.protections`, `runtime.killswitch`, `runtime.risk`, `runtime.reconcile`; slot `protections` | [Operations](operations.md), [Live](live.md) |
| Basel FRTB capital aggregation and liquidity-horizon ES | Not built | out of scope of `risk` | [Market risk](market-risk.md) |
| A rolling, causal EVT forecast tested by the VaR backtests | Not built | `conditional_evt` paths are in-sample | none |

**Compose.** Size by Kelly, bound drawdown with a cushion, and compare empirical and extreme-value tails. Inputs are illustrative.

```python
import random
from vietquant.analytics import conditional_value_at_risk, value_at_risk
from vietquant.fund.sizing import fundamental_law_ir, gz_risky_allocation, kelly_fraction, kelly_growth_rate
from vietquant.stats.evt import fit_pot, pot_es, pot_var

# Kelly: f* = mu / sigma^2 for a continuous asset; practitioners take a fraction. Growth is asymmetric.
mu, sigma = 0.06, 0.15
f = kelly_fraction(mu, sigma)
for frac in (0.5, 1.0, 2.0):
    print(f"{frac:>3.1f} x Kelly = {f * frac:4.2f}x leverage, growth {kelly_growth_rate(f * frac, mu, sigma):+.4f}/yr")

# Grossman-Zhou drawdown control: risky exposure = k * (wealth - alpha * running max), here on wealth 100
print("GZ exposure at the high:", round(gz_risky_allocation(100.0, 100.0, 0.8, mu, sigma), 1),
      "| after a 10% drawdown:", round(gz_risky_allocation(90.0, 100.0, 0.8, mu, sigma), 1))

# Fundamental law: IR = IC * sqrt(breadth) * transfer coefficient
print("IR:", round(fundamental_law_ir(0.03, 400, transfer_coefficient=0.7), 3))

# Tail risk on heavy-tailed daily returns: historical VaR/CVaR against a peaks-over-threshold fit
rng = random.Random(1)
r = [rng.gauss(0, 0.01) * (1 + 4 * (rng.random() < 0.03)) for _ in range(5000)]
losses = [-x for x in r]
fit = fit_pot(losses, quantile=0.95)
print(f"historical VaR99 {value_at_risk(r, 0.99):.4f}  CVaR99 {conditional_value_at_risk(r, 0.99):.4f}")
print(f"POT          VaR99 {pot_var(fit, 0.99):.4f}  ES99   {pot_es(fit, 0.99):.4f}")
```

```text
0.5 x Kelly = 1.33x leverage, growth +0.0600/yr
1.0 x Kelly = 2.67x leverage, growth +0.0800/yr
2.0 x Kelly = 5.33x leverage, growth -0.0000/yr
GZ exposure at the high: 53.3 | after a 10% drawdown: 26.7
IR: 0.42
historical VaR99 0.0279  CVaR99 0.0525
POT          VaR99 0.0288  ES99   0.0642
```

At 2.67x leverage full Kelly grows 8 % a year; half Kelly grows 6 %, which is 75 % of it; twice Kelly grows nothing. After a 10 % drawdown the Grossman–Zhou exposure halves, from 53.3 to 26.7 on a wealth of 100. The extreme-value ES (6.4 %) and the empirical CVaR (5.3 %) differ: one extrapolates a fitted tail beyond the 95th percentile, the other averages the worst 50 of 5,000 observations.

## 12. Validation and overfitting

**What it is.** Everything that separates a result from a finding: how many things were tried, whether the best is better than the best of noise, whether the test data were really unseen, and how long a history is needed.

**When it works and when it fails.**

- *Selection bias is the default.* [Bailey and López de Prado](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf): as the number of independent trials grows so does the expected maximum Sharpe ratio, and "we will observe better candidates even if there is no investment skill". The deflated Sharpe ratio is a probabilistic Sharpe ratio whose rejection threshold reflects the multiplicity of trials. It is only as honest as the count of trials, and trials that are strongly correlated make the raw count overstate the effective number.
- *Track record length.* [Bailey and López de Prado, Sharpe ratio efficient frontier](https://www.davidhbailey.com/dhbpapers/sharpe-frontier.pdf): the probabilistic Sharpe ratio "allows us to establish the track record length needed for rejecting the hypothesis that a measured Sharpe ratio is below a certain threshold with a given confidence level", and models the trade-off with negative skewness and positive excess kurtosis.
- *Minimum backtest length.* [Bailey, Borwein, López de Prado and Zhu](https://carmamaths.org/resources/jon/backtest.pdf): with 5 years of data, no more than 45 independent configurations before an in-sample Sharpe of 1 is expected from noise; the independence assumption "leads to a quite conservative estimate".
- *Overfitting probability.* [Bailey et al., Probability of backtest overfitting](http://www.davidhbailey.com/dhbpapers/backtest-prob.pdf): CSCV estimates the probability that the in-sample best ranks below the median out of sample; it needs the full set of configurations tried.
- *The hurdle for a discovery is higher than 2.* [Harvey, Liu and Zhu](https://people.duke.edu/~charvey/Research/Published_Papers/P118_and_the_cross.pdf): "a new factor needs to clear a much higher hurdle, with a t-statistic greater than 3.0", after cataloguing 316 factors.
- *Data snooping tests.* [White](https://users.ssc.wisc.edu/~bhansen/718/White2000.pdf) tests whether "the best model encountered in a specification search has no predictive superiority over a given benchmark model"; [Hansen](https://web.archive.org/web/20100715040118id_/http:/www-siepr.stanford.edu/workp/swp05003.pdf) makes it "more powerful and less sensitive to poor and irrelevant alternatives"; [Romano and Wolf](https://www.econ.uzh.ch/dam/jcr:ffffffff-935a-b0d6-ffff-ffffa286d4d1/etca.pdf) can "identify strategies that beat the benchmark but which are not detected by the BRC". All assume stationarity and that the full model set is included.
- *Cross-validation for overlapping labels.* Purging and embargo, and combinatorial purged cross-validation that yields many out-of-sample paths ([the book's bonus material](https://gildan-bonus-content.s3.amazonaws.com/GIL2476_AdvancesFinancial/GIL2476_AdvancesFinancial_BonusPDF.pdf)); walk-forward as in Pardo's [chapter on walk-forward analysis](https://learning.oreilly.com/library/view/the-evaluation-and/9781118045053/pard_9781118045053_oeb_c11_r1.html), which is itself a search and must be counted.

**Core formulas.** Probabilistic Sharpe ratio and minimum track-record length with per-observation Sharpe ratio `SR̂`, `T` observations, skewness `γ̂_3`, kurtosis `γ̂_4` (not excess), benchmark `SR*` and the normal quantile `z_α`:

```text
PSR̂(SR*) = Φ(((SR̂ - SR*)√(T - 1))/(√(1 - γ̂_3 SR̂ + ((γ̂_4 - 1)/4)SR̂^2))),
MinTRL = 1 + [1 - γ̂_3 SR̂ + ((γ̂_4 - 1)/4)SR̂^2](z_α/(SR̂ - SR*))^2.
```

The deflated Sharpe ratio uses the expected maximum Sharpe of `N` unskilled trials, with `γ ≈ 0.5772` the Euler–Mascheroni constant, `Φ⁻¹` the inverse normal CDF and `V[·]` the variance of the trials' Sharpe estimates; minimum backtest length follows from it; the probability of backtest overfitting counts the combinations in which the in-sample winner (rank `ω̄_c` out of sample, `λ_c` its logit) falls below the median; the number of paths from combinatorial cross-validation with `N` groups and `k` test groups is `C(N - 1, k - 1)`:

```text
SR_0 = √(V[{SR̂_n}])[(1 - γ)Φ⁻¹(1 - 1/N) + γ Φ⁻¹(1 - 1/(Ne))],
DSR̂ = PSR̂(SR_0),
PBO = P[λ < 0], λ_c = ln(ω̄_c/(1 - ω̄_c)).
```

**Canonical sources.** [Bailey and López de Prado, The Sharpe ratio efficient frontier](https://www.davidhbailey.com/dhbpapers/sharpe-frontier.pdf) and [The deflated Sharpe ratio](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf); [Bailey, Borwein, López de Prado and Zhu, Pseudo-mathematics and financial charlatanism](https://carmamaths.org/resources/jon/backtest.pdf); [The probability of backtest overfitting](http://www.davidhbailey.com/dhbpapers/backtest-prob.pdf); [Harvey, Liu and Zhu](https://people.duke.edu/~charvey/Research/Published_Papers/P118_and_the_cross.pdf); [White 2000](https://users.ssc.wisc.edu/~bhansen/718/White2000.pdf); [Hansen 2005](https://web.archive.org/web/20100715040118id_/http:/www-siepr.stanford.edu/workp/swp05003.pdf); [Romano and Wolf 2005](https://www.econ.uzh.ch/dam/jcr:ffffffff-935a-b0d6-ffff-ffffa286d4d1/etca.pdf); [Lo, The statistics of Sharpe ratios](https://rpc.cfainstitute.org/research/financial-analysts-journal/2002/the-statistics-of-sharpe-ratios).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Probabilistic and deflated Sharpe, expected maximum Sharpe, minimum track-record and backtest length, haircut Sharpe | Built | foundation · `analytics`: `probabilistic_sharpe_ratio`, `deflated_sharpe_ratio`, `expected_max_sharpe`, `min_track_record_length`, `min_backtest_length`, `haircut_sharpe` | [Analytics](analytics.md), [Studies](studies.md) |
| Probability of backtest overfitting, reality check, SPA, step-down tests | Built | foundation · `stats.overfitting`: `cscv`, `reality_check`, `spa_test`, `stepm_test`, `snooping_tests` | [Studies](studies.md) |
| A trial ledger that counts every backtest, a sealed lockbox, a verdict | Built | models · `research.study.Study`; `vietquant study list|show|report|seal` | [Studies and the lockbox](studies.md), [Methodology](methodology.md) |
| Purged, combinatorial purged and walk-forward splits; one-shot holdout | Built | models · `ml.cv`, `research.splitter`, `research.validation`; `vietquant folds`, `vietquant walk-forward`, `vietquant optimize --wfo` | [Model validation](model-validation.md), [Parameter search and walk-forward](optimization.md) |
| Look-ahead and warm-up audit; seeded traps with oracles | Built | `vietquant audit`; `trapbench` | [Strategy audits](strategy-audit.md), [Trap Bench](trapbench.md) |
| Effective number of independent trials (clustering of trial returns) | Not built | the deflated Sharpe uses the raw trial count; for correlated trials the small spread of their Sharpe ratios offsets it, and the false-positive rate stays near the nominal 5% | none |
| Combinatorial purged cross-validation for rule-based engine strategies | Not built | `cpcv_evaluate` runs model fit-and-predict functions, not engine runs | none |
| Model Confidence Set | Not built | none | [Market risk](market-risk.md) |

**Compose.** Forty strategies with no skill. The best has an annualised Sharpe of about 1; the probabilistic Sharpe ratio alone calls it significant, and the deflated Sharpe ratio, which knows about the forty trials, does not.

```python
import math, random
from vietquant.analytics import deflated_sharpe_ratio, expected_max_sharpe, min_backtest_length, probabilistic_sharpe_ratio
from vietquant.stats.overfitting import cscv

# 40 strategies with NO skill: the best of them looks good, and the deflated Sharpe says so
rng = random.Random(8)
T, N = 756, 40
trials = {f"s{i}": [0.01 * rng.gauss(0, 1) for _ in range(T)] for i in range(N)}

def sr(r):                                   # per-period Sharpe
    m = sum(r) / len(r)
    v = sum((a - m) ** 2 for a in r) / (len(r) - 1)
    return m / math.sqrt(v)

srs = {k: sr(v) for k, v in trials.items()}
best = max(srs, key=srs.get)
mean_sr = sum(srs.values()) / N
sr_var = sum((s - mean_sr) ** 2 for s in srs.values()) / (N - 1)
print(f"best of {N}: annualised Sharpe {srs[best] * math.sqrt(252):.2f}")
print(f"PSR vs 0:  {probabilistic_sharpe_ratio(srs[best], 0.0, T, 0.0, 3.0):.3f}")
print(f"DSR over {N} trials: {deflated_sharpe_ratio(srs[best], T, 0.0, 3.0, N, sr_var):.3f}"
      f"   (expected max SR under H0: {expected_max_sharpe(N, sr_var) * math.sqrt(252):.2f} annualised)")
print(f"minimum backtest length for {N} trials to believe SR 1.0: {min_backtest_length(N, 1.0):.1f} years")
print(f"PBO (CSCV): {cscv(trials, n_splits=8).pbo:.2f}")
```

```text
best of 40: annualised Sharpe 1.01
PSR vs 0:  0.959
DSR over 40 trials: 0.440   (expected max SR under H0: 1.09 annualised)
minimum backtest length for 40 trials to believe SR 1.0: 4.8 years
PBO (CSCV): 0.76
```

The best Sharpe of 1.01 is below the 1.09 that forty unskilled trials are expected to produce at best, so the deflated Sharpe ratio is 0.44 rather than 0.96, and the probability of backtest overfitting is 0.76. In the repository this is what a `Study` does automatically: every backtest, sweep point and model is a recorded trial, and the report deflates by the true count.

## 13. Live experimentation: A/B tests, sequential tests and bandits

**What it is.** Causal comparison of two settings of a strategy in production: the same system with parameter A in some blocks and B in others, judged on realised outcomes. It exists because a simulation of a market maker cannot reproduce the market's reaction to the maker, and because the final measurement of a strategy is its profit.

**When it works and when it fails.**

- *Simulation first, live second.* Jeff Yan, in [his thread of 15 May 2023](https://threadreaderapp.com/thread/1658249121520832512.html): "the first order answer is 'if you can simulate it, do that.'" Simulation is fast and quiet, but "it's nontrivial to calibrate and maintain simulation parameters so that the sign of pnl changes reflect reality. Also, you can't simulate your market impact well." The live test "always" gives a real answer, "market impact" included, and "it's extremely easy to mess up the setup statistically and trick yourself".
- *Isolation and noise.* Same thread: "Make sure the control and test groups are as segregated as possible", time or universe slicing is better but "both introduce a ton of noise", and crypto assets are strongly correlated. In his [OKX latency thread](https://threadreaderapp.com/thread/1632477079962009600.html): "Especially in pnl space, statistical significance can take > 1 week for weaker effects." These are his practitioner opinions, not measurements.
- *Peeking breaks fixed-horizon tests.* [Johari, Pekelis and Walsh](https://arxiv.org/abs/1512.04922) say the usual p-values and confidence intervals "are wholly unreliable if users endogenously choose samples sizes by continuously monitoring their tests", and define always-valid p-values and intervals that stay valid at any stopping time. [Howard, Ramdas, McAuliffe and Sekhon](https://arxiv.org/abs/1810.08240) call a confidence sequence "a sequence of confidence intervals that is uniformly valid over an unbounded time horizon". The snippet below shows the size of the problem.
- *The metric matters.* [Proof Trading](https://prooftrading.com/docs/AlgoWorkerMetric.pdf), an algorithmic trading provider, writes: "The hard part is evaluating which ones actually help." Their paper notes that a mean "can be swung considerably by outliers and noise" while a median is "more robust, but may fail to capture performance differences in the tails", and that short-term markouts have a larger sample but "can be poor proxies for the parent-level performance we care about".
- *Variance reduction buys sample size.* [Deng, Xu, Kohavi and Walker](https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf) (CUPED) use a pre-experiment covariate and report a variance reduction of about 50 % in their Bing experiments, "equivalent to doubling our traffic or halving the duration". [Chapelle et al.](https://www.cs.cornell.edu/people/tj/publications/chapelle_etal_12a.pdf) study interleaving, which alternates the arms inside one unit; their evidence is from search engines, not trading.
- *Bandits allocate, they do not decide.* [Russo et al.](https://arxiv.org/abs/1707.02038) describe Thompson sampling as balancing "exploiting what is known to maximize immediate performance and investing to accumulate new information". When each arm's reward is noisy and the experiment moves the market, a bandit can chase noise; picking arms from many candidates is also a multiple-testing problem, so count them as trials ([section 12](#12-validation-and-overfitting)). [INFERENCE: this is a reading of the two sources together, not a finding of either.]

**Core formulas.** For `M` randomised adjacent block pairs, let `d_m = P_{A,m} - P_{B,m}` be the paired difference of the block outcomes `P` (profit, or markout-adjusted profit), `d̄` its mean and `s_d` its sample standard deviation.

```text
t = d̄/(s_d/√M),
M ≈ [((z_{1-α/2} + z_{1-β}) s_d)/δ]^2,
t_{Welch} = (P̄_A - P̄_B)/(√(s_A^2/n_A + s_B^2/n_B)).
```

Here `α` is the type-I error, `1 - β` the power, `δ` the smallest mean difference worth detecting, `z_q` the standard normal quantile, and `n_A,n_B` the block counts of the unpaired Welch contrast. Wald's sequential probability ratio test for `θ_0` against `θ_1` adds the log-likelihood ratio `S_n = Σ_{i ≤ n} ln((f_{θ_1}(x_i))/(f_{θ_0}(x_i)))` and stops at `S_n ≥ ln((1 - β)/α)` or `S_n ≤ ln(β/(1 - α))` (Wald's approximations; [lecture notes](https://kapilstats.github.io/teaching/statistical-inference-ii/Lecture_24.pdf)). The mixture version averages the likelihood ratio over a prior `π` on the effect and gives an always-valid p-value:

```text
Λ_n = ∫ Π_{i ≤ n} ((f_θ(x_i))/(f_{θ_0}(x_i))) π(dθ),
p_n = min{1, min_{m ≤ n}(1/Λ_m)},
P_{H_0}(sup_n Λ_n ≥ 1/α) ≤ α.
```

The last inequality is Ville's; `p_n` is the construction of Johari et al. The control-variate adjustment of CUPED is `Y^{cv} = Y - θ(X - X̄)` with `θ = cov(Y,X)/var(X)`, and its variance is `var(Y)(1 - ρ^2)` where `ρ = cor(Y,X)` (Deng et al.). For bandits, UCB1 plays `arg max_k r̄_k + c√(2 ln t/n_k)` (`r̄_k` the mean reward of arm `k`, `n_k` its pulls, `c` the reward scale), and Thompson sampling draws `θ̃_k` from each arm's posterior and plays `arg max_k θ̃_k`.

**Canonical sources.** [Yan, 15 May 2023](https://threadreaderapp.com/thread/1658249121520832512.html); [Johari, Pekelis and Walsh](https://arxiv.org/abs/1512.04922); [Howard, Ramdas, McAuliffe and Sekhon](https://arxiv.org/abs/1810.08240); [Proof Trading](https://prooftrading.com/docs/AlgoWorkerMetric.pdf); [CUPED](https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf); [Chapelle et al.](https://www.cs.cornell.edu/people/tj/publications/chapelle_etal_12a.pdf); [Russo et al.](https://arxiv.org/abs/1707.02038).

**In VietQuant.**

| Capability | Status | Where | Docs and commands |
|---|---|---|---|
| Randomised paired-block A/B test of one live parameter, with washout | Built | bot · `bot.sessions.ABTest`; Telegram `/ab` | [Telegram bot](bot.md) |
| Welch contrast of block outcomes | Built | `bot.monitor.welch` | [Telegram bot](bot.md) |
| Always-valid p-value and confidence sequence (mixture SPRT, Gaussian with known or unknown variance, and a distribution-free sign test) | Built | foundation · `stats.sequential`: `msprt_t`, `msprt_gaussian`, `msprt_sign` | [Telegram bot](bot.md) (the A/B section) |
| Power, sample size, minimum detectable effect, CUPED adjustment | Built | `stats.sequential`: `power_paired`, `sample_size_paired`, `mde_paired`, `cuped_adjust`, `cuped_predictable` | [Telegram bot](bot.md) (the A/B section) |
| Bandits: epsilon-greedy, UCB1, discounted and sliding-window UCB, Exp3, LinUCB, linear Thompson | Partial | engines · `rl.bandits`; slot `rl_agents`; `vietquant rl run`. No live wiring to the bot, no stand-alone Beta or Gaussian Thompson arm | [Reinforcement learning](rl.md) |
| Sim-versus-live divergence check | Built | `vietquant hft calibrate`, `vietquant hft divergence` | [HFT calibration](hft-calibration.md) |
| Interleaving of strategies inside a session; a meta-model over many A/B results | Not built | none | none |

**Compose.** The paired differences of 400 blocks with a true effect of `+0.4` bps and a standard deviation of 2 bps. The mixture test finds the effect at block 76, and its confidence sequence at block 400 is `[0.39, 0.80]`. The second half of the snippet checks the peeking problem: with no effect at all, testing `|t| > 1.96` after every block from the tenth on declares a winner in 42 % of 200-block runs, while the mixture test does so in 1.5 %.

```python
import random
from vietquant.stats.sequential import mde_paired, msprt_t, power_paired

rng = random.Random(11)
# paired block differences (treatment minus control), bps per block; true effect = +0.4 bps, sd 2 bps
d = [rng.gauss(0.4, 2.0) for _ in range(400)]

path = msprt_t(d, tau=0.2, alpha=0.05)
print("mSPRT rejected at block:", path.rejected_at)
print("last:", {k: round(v, 3) for k, v in path.last.items()})
print("fixed horizon, 100 pairs: power", round(power_paired(100, 0.4, 2.0), 2),
      " MDE", round(mde_paired(100, 2.0), 2), "bps")

# peeking: how often does a naive |t|>1.96 check at every block fire under a true zero effect?
def naive_fires(n=200):
    x = [rng.gauss(0, 1) for _ in range(n)]
    s = s2 = 0.0
    for i, v in enumerate(x, 1):
        s += v; s2 += v * v
        if i >= 10:
            m = s / i
            var = (s2 - i * m * m) / (i - 1)
            if abs(m) / (var / i) ** 0.5 > 1.96:
                return True
    return False
runs = 400
print("naive peeking false-positive rate:", sum(naive_fires() for _ in range(runs)) / runs)
print("mSPRT false-positive rate:", sum(msprt_t([rng.gauss(0, 1) for _ in range(200)], tau=0.2).rejected_at is not None for _ in range(runs)) / runs)
```

```text
mSPRT rejected at block: 76
last: {'n': 400, 'estimate': 0.504, 'p': 0.0, 'lower': 0.394, 'upper': 0.798}
fixed horizon, 100 pairs: power 0.51  MDE 0.56 bps
naive peeking false-positive rate: 0.42
mSPRT false-positive rate: 0.015
```

A fixed test with 100 pairs has only 51 % power for this effect, and the smallest effect it detects with 80 % power is 0.56 bps. That is the arithmetic behind Yan's "> 1 week for weaker effects". The snippet used 400 runs, so the false-positive rates carry a standard error of a few percentage points for the naive rule.

## Composing a strategy from the kit

The sections above each end with a snippet that calls one family. A real strategy composes several. VietQuant composes through [slots](layers.md): a named registry per extension point, filled by built-in components and by anything a plug-in registers with `layers.plug`. A slot entry is a callable, so a new covariance estimator or optimiser is one function.

The example below fills two slots with one-line components. `diag_variances` goes into `covariance_estimators` and `tilted_ivol` into `optimizers`. The portfolio strategy `optimized_portfolio` then picks both by name, and the ordinary engine, with costs and the usual fill model, runs it on a synthetic universe.

```python
from datetime import UTC, datetime
from decimal import Decimal

import vietquant as vq
from vietquant import layers
from vietquant.portfolio import Allocation
from vietquant.portfolio.strategy import OptimizedPortfolio


# Layer 3 (models), covariance slot: variances only -- a deliberately crude estimator
def diag_variances(returns, **options):
    n = len(returns[0])
    mean = [sum(r[j] for r in returns) / len(returns) for j in range(n)]
    var = [sum((r[j] - mean[j]) ** 2 for r in returns) / (len(returns) - 1) for j in range(n)]
    return [[var[i] if i == j else 0.0 for j in range(n)] for i in range(n)]


# Layer 3 (models), optimizer slot: inverse-volatility weights tilted by the trailing mean return
def tilted_ivol(cov, *, mu=None, constraints=None, names=None, returns=None, **options):
    inv = [1.0 / cov[i][i] ** 0.5 for i in range(len(cov))]
    tilt = [max(0.0, 1.0 + 20.0 * (mu[i] if mu else 0.0)) for i in range(len(cov))]
    raw = [a * b for a, b in zip(inv, tilt)]
    total = sum(raw)
    return Allocation(weights=tuple(x / total for x in raw), names=tuple(names or range(len(cov))), method="tilted_ivol")


layers.plug("covariance_estimators", "diag_variances", diag_variances)
layers.plug("optimizers", "tilted_ivol", tilted_ivol)

# Layer 2 (data) -> layer 4 (engine): synthetic bars, the backtest engine, an optimiser-driven strategy
instruments, bars = vq.synthetic_universe(["AAA", "BBB", "CCC", "DDD"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=600, seed=5)
data = vq.MarketData.from_bars(bars)
strategy = OptimizedPortfolio(optimizer="tilted_ivol", covariance="diag_variances", lookback=60, rebalance_every=20)
config = vq.BacktestConfig(initial_cash=Decimal("1000000"))
result = vq.run_backtest(data, instruments, strategy, config)
print(result.strategy_name, result.strategy_params["optimizer"], result.strategy_params["covariance"])
print("fills:", len(result.fills), " final equity:", result.equity[-1])

layers.unplug("optimizers", "tilted_ivol")
layers.unplug("covariance_estimators", "diag_variances")
```

```text
optimized_portfolio tilted_ivol diag_variances
fills: 102  final equity: 1121867.68
```

What composes this way and what does not, as [Layers](layers.md) states it: a slot covers the places that take a component by name, which includes `strategies`, `covariance_estimators`, `optimizers`, `risk_measures`, `features`, `ml_models`, `sizers`, `slippage_models`, `protections`, `quote_models`, `market_makers` and `rl_agents`. The queue, latency and fill models of `vietquant.hft`, the framework's alpha, portfolio, risk and execution models and the regime classifiers are selected by name but are not slots yet, so a chain such as "fair value from a signal, quotes from a model, orders through an algorithm, results judged by a `Study`" is built by wiring code, as the [HFT](hft.md) and [Framework](framework.md) pages show, and not by one declarative file. Run `vietquant layers show strategies` to list what the `strategies` slot holds in your install.

## What this atlas leaves out

- *Merger arbitrage, pre-announcement drifts and event strategies.* The research notes did not read a primary source for their evidence on costs and capacity, so there is no honest evidence column to write for them.
- *Options market making and volatility surface trading beyond the variance risk premium.* They are in [Volatility models](volatility-models.md), [Derivatives](derivatives.md) and [Exotic options](exotic-options.md), but the atlas does not cite an evidence base for their profitability.
- *Evidence for order-flow toxicity measures such as VPIN.* The research notes recorded only search snippets for it, so the atlas cites none. The `features.microstructure.vpin` function is listed in the table of [section 2](#2-microstructure-signals) without a claim about what it predicts.
- *Evidence from the trading firms themselves.* Proprietary results are not published. Where a practitioner's opinion is quoted, the page says whose it is.

## Limits of this page

- The cited results are the authors' results on their data and periods. They are not forecasts, and published anomalies decay after publication (see the table at the top).
- The statuses describe the repository as checked on the date of the last edit of this page, and some components were added in the days before. A status of *Not built* means a search found nothing, not that the idea is wrong.
- The snippets run on synthetic data with fixed seeds. They show how the pieces fit, not that anything earns money.
- Quantities from the Hyperliquid documents, such as fees, priority rules and funding caps, are what the documents said when read. Venues change them with upgrades; check the venue's current documents before you rely on them.
