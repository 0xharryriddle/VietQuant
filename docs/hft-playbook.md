---
description: "Jeff Yan's public crypto HFT principles in his own words, each with the VietQuant tools that implement it and the parts that are not built: fair price, alpha, making versus taking, latency, markouts, A/B tests, inventory, venues, manipulation, architecture and the Hyperliquid design."
---

# Crypto HFT playbook: Jeff Yan's principles, mapped to VietQuant

This page is a digest of what one practitioner has said in public about running a crypto high-frequency market maker, set next to the VietQuant tools that do the same job. It is quote-heavy on purpose: the claims are his, each quote links to the thread it comes from, and the page says which statements are opinion.

**Who he is.** Jeff Yan posts as [@chameleon_jeff](https://threadreaderapp.com/user/chameleon_jeff). In an [interview with PANews](https://panews.io/articles/1f6379af-33f3-4601-b711-48eeeffe5ec8) (published 18 August 2025, introduced as "Hyperliquid founder Jeff") he says he graduated from Harvard in 2017 in mathematics and computer science, chose Hudson River Trading, and from around 2022 did quantitative trading in crypto on both centralised and decentralised exchanges before building Hyperliquid. The threads below are from 2023, and the Hyperliquid material from 2024. His own summary of his horizon, from the same interview: "My mental model is that it is difficult to make confident forecasts on long time frames."

**How to read it.**

- **Quotes** are word for word from the linked thread, which was fetched while writing this page. Threads are read through [Thread Reader](https://threadreaderapp.com), which mirrors them.
- **Opinions are his.** He writes about his own firm's experience on particular venues and years ("this is just our experience", [30 March](https://threadreaderapp.com/thread/1641582947848589314.html)). None of it is a measurement you can reproduce, and exchange facts such as fee tiers, latency and listings date quickly.
- **Evidence in this repository** is labelled as such, with where it comes from. Where a claim of his is checked against data here, the page links the page that does it.
- **Status words** are the same as in the [atlas](atlas.md): *built* means implemented, tested and documented; *partial* and *not built* say what is missing. Checked by reading the code.
- This is a map of public material, not trading advice. Nothing here says that a strategy makes money.

The companion pages are the [atlas](atlas.md), with the formulas and the literature behind each family, and the [curriculum](curriculum.md), with the study path. The market-making tools named below are described, with their validation, in [The HFT market-making kit](hft-kit.md). That page is plain about the result: on recorded tapes the kit setting tuned on one recording "did not beat" the existing cross-venue setting when frozen and tested on three others, and nothing in it has run live. Read every *built* in this page as "implemented and tested", not as "shown to earn".

## 1. Fair price, not the local mid

**His point.** The quote you see is not the price. Of a Binance order book zoomed to 20 milliseconds ([28 February](https://threadreaderapp.com/thread/1630593056612446208.html)): "The spread is only so tight because of maker rebates. For the highest volume makers on binance spot, that's 2bps. So the spread is meaningless. All we know is that the fair price is within 2bps of the BBO". He tests the story: when Binance made BTCUSDT zero fee and "they had to remove the rebates", the result was "a normal spread, supporting our story". The fair price comes from the venue where discovery happens: "You'll likely want to listen to binance ws no matter what you're doing, so include that" ([9 April](https://threadreaderapp.com/thread/1645071419724926976.html)), and the other participants' information: "trade messages are more informative than book updates. Especially when book and trade messages align" ([26 March](https://threadreaderapp.com/thread/1640008280457248768.html)). He states no formula. The standard reading is a conditional expectation of the future mid given the reference book, the own book and recent flow.

**Opinion or evidence.** His account of why the spread is tight is a hypothesis he tests on one natural experiment. The 20 ms lead of the bid over the offer he explains with orders already in flight ("the order that updates the bid must be in flight before the offer moves"), also a hypothesis.

**In VietQuant.**

| Need | Tool |
|---|---|
| Reference-venue fair value: reference mid times an exponentially weighted basis, with an inventory skew | `runtime.cross_venue.CrossVenueMaker`, `hft.strategies.CrossVenueMaker`; [Cross-venue market making](cross-venue.md) |
| Causal short-horizon signals: queue imbalance, order-flow imbalance, microprice, trade imbalance, Hawkes intensity, reference lead | `hft.alpha.SignalEngine`; `vietquant hft study`; [HFT](hft.md) |
| A learned alpha term added to the fair value, trained online with an embargo on the label | `optimal.alpha_model` (`OnlineRidge`, `EmbargoedTarget`, `AlphaModel`), assembled in `optimal.mm_kit.MakerKit` and fed by `hft.kit.SignalFeed` |
| Does the reference venue lead? | bot `/lead`; the "Does Binance lead?" section of [Cross-venue market making](cross-venue.md) |

**Not built.** A fair value that uses the reference venue's sizes and imbalance rather than only its mid. A micro-price that is refreshed online (the fit in `hft.alpha` is made once, on the first seconds of data).

## 2. Where the alpha comes from

**His point.** "pnl is always the market paying you to correct an efficiency. What are you uniquely positioned to fix?" and "you should probably find an opportunity that is unattractive for the big boys. Something that doesn't scale with capital" ([21 March](https://threadreaderapp.com/thread/1637986806749872128.html)). His most concrete example is that the maker's own profit and loss predicted later price moves ([24 March](https://threadreaderapp.com/thread/1639081513630461952.html)): "The effect was weak to non-existent on high volume liquid majors, but relatively strong on the less liquid alts", with an "effect size tens of basis points per day with strong statistical significance and high capacity". His explanation: "Our pnl spikes when retail is aping in or panic dumping", and retail price impact reverts, so "you should short when HFT pnl is high". The lesson he draws: "A big lesson here is the power of private data. If you have a unique insight into markets through your interacting with them, use it." His rule for hypotheses: "Your hypotheses should be based on simple priors, or you will just overfit to noise."

**Opinion or evidence.** This is a single case from his firm's six months of snapshots; the thread gives no numbers beyond the quoted ones, no costs and no out-of-sample test. Treat it as an idea about where to look. The same caution applies to retail-flow classification: "One way to classify retail flow is negative average pnl at short mark outs, say one minute" ([17 February](https://threadreaderapp.com/thread/1626665933568905216.html)) is a definition, not a test.

**In VietQuant.**

| Need | Tool |
|---|---|
| Classify your own fills by side, liquidity role and size, with markouts at several horizons | `hft.markout.markouts` (`MarkoutReport`, groups `side`, `liquidity`, `size`), bot `/markouts` |
| Test a signal against forward returns, costs included | `vietquant hft study`; `hft.alpha.evaluate`; [HFT](hft.md) |
| Information-coefficient and multiple-testing discipline for a signal search | [Studies and the lockbox](studies.md), [Atlas, section 12](atlas.md#12-validation-and-overfitting) |

**Not built.** Own profit and loss as a signal (a recipe that regresses a sliding window of the maker's profit against forward returns). A counterparty-tier flow filter. Hyperliquid's trade feed carries both addresses of a trade, and the adapter does not pass them to strategies, so classifying flow by address is a new tool rather than new data.

## 3. Making versus taking

**His point.** From a [10 March thread](https://threadreaderapp.com/thread/1634021048961363969.html): "Just because you cross a wide spread when using a market order, doesn't mean you should place resting limit orders. If you do this, good chance you are burning money." The argument: with best bid 99, best offer 100 and your fair price 101, buying at 100 earns 1; a bid at 99 "might not get filled. If the price moves straight up, you miss your fill. Straight down, you get a fill but lose money" ("adverse selection"). "So, if you have a good price signal, you probably want to keep it simple and just cross the spread." Resting orders depend on queue position, "This latency race is winner (i.e. HFT)-take-all", and "By placing limit orders, you inform algos that you want to trade, and they will frontrun you". His exceptions: "If your fees are very skewed, e.g. 0 maker fee promotion when your taker fee is 0.1%" and "providing far-out liquidity for large wicks". His career-direction summary ([21 March](https://threadreaderapp.com/thread/1637986806749872128.html)): "Making: Infra quirks, live experimentation, game theory. Taking: More statistical study and modeling of market data", and "if you're looking at medium frequency or longer, just take liquidity to start".

**Opinion or evidence.** The thread is argument from first principles, not an estimate for any market. The toy below is not his model; it only shows the logic of his example.

```python
from vietquant.optimal.quote_models import QuoteState, make_quote_model

# Yan's Mar 10 example: best bid 99, best ask 100, you think fair is 101 (fees ignored).
# Crossing earns 101 - 100 = 1 for sure. A resting bid at 99 earns 2 if filled, but
# the fill probability is not independent of where the price goes.
take = 101 - 100
for p_fill_if_up in (1.0, 0.5, 0.25, 0.1):
    # price ends at 103 or 99 with equal probability (mean 101 = fair). A bid at 99 always fills
    # when the price falls to 99 but earns nothing then; it earns 4 only if it also fills on the way up.
    ev_rest = 0.5 * p_fill_if_up * (103 - 99)
    print(f"P(fill | price rises) = {p_fill_if_up:4.2f}: resting bid EV {ev_rest:+.2f}   crossing {take:+.2f}")

# A maker quotes depths around its fair value; a measured adverse-selection premium widens a side
model = make_quote_model({"name": "glft", "params": {"gamma": 0.05, "a": 0.05, "k_bps": 0.7}})
base = dict(fair=2000.0, sigma_bps=5.0, inventory=0.5, max_inventory=2.0, maker_fee_bps=-0.2, size=0.5)
for label, extra in (("no premium", {}), ("bid premium 1.5 bps", {"premium_bid_bps": 1.5})):
    d = model.depths(QuoteState(**base, **extra))
    print(f"{label:22s} bid depth {d.bid:.2f} bps   ask depth {d.ask:.2f} bps")
```

```text
P(fill | price rises) = 1.00: resting bid EV +2.00   crossing +1.00
P(fill | price rises) = 0.50: resting bid EV +1.00   crossing +1.00
P(fill | price rises) = 0.25: resting bid EV +0.50   crossing +1.00
P(fill | price rises) = 0.10: resting bid EV +0.20   crossing +1.00
no premium             bid depth 12.01 bps   ask depth -2.17 bps
bid premium 1.5 bps    bid depth 13.51 bps   ask depth -2.17 bps
```

The resting bid wins only if it fills as often when the price then rises as when it falls, which is the independence his adverse-selection point denies. The second half shows what a maker does about it: it adds the measured premium to the half spread of the side that is being picked off. A negative depth is a quote on the other side of the fair value, which a long inventory asks for.

**In VietQuant.**

| Need | Tool |
|---|---|
| Both styles, one fee model | Maker: `hft.strategies.TouchMaker`, `MarketMaker`, `CrossVenueMaker`. Taker: signal evaluation with a taker fee in `vietquant hft study` |
| His conclusion on this repository's data | "Taking liquidity on the signal still loses" for `ref_lead`: [Cross-venue market making](cross-venue.md); the fee against the spread: [Fees and market making](market-making-fees.md) |
| Quote models in a slot (fixed, Avellaneda–Stoikov, GLFT) with fee floor, adverse-selection premium and alpha gate | `optimal.quote_models`; slot `quote_models` |
| Measured adverse selection as a per-side spread premium | `optimal.adverse.AdverseSelectionBook` |
| Online fit of the fill intensity for GLFT | `optimal.online_intensity.OnlineIntensity` |

**Not built.** A joint model of the decision to rest versus cross for one order (the cross-or-rest choice is made by choosing a strategy). The multi-level queue-reactive model of fill probability.

## 4. Latency: measure, do not assume

**His point.** [22 April](https://threadreaderapp.com/thread/1649770610711580672.html): use the matching-engine timestamp, since the other time fields are "edge server times, which add more noise to your analysis"; "plot the difference between your clock and the matching engine clock at the time of receipt of each message"; when round trip latency spikes the cause is either "the exchange is overloaded" or "your strategy is having trouble keeping up with incoming data", so overlay the message rate your strategy processes. His own spike: messages "came in at >10x the rate during high volatility", so "get a lot more boxes and split up the symbols". On [OKX, 5 March](https://threadreaderapp.com/thread/1632477079962009600.html): "If you only remember one piece of alpha: do your own measurements!" The exchange's line was "very similar, both are in HK"; they measured "almost 1ms faster from AliCloud", and a live A/B showed "around +20% pnl on AliCloud with high significance". On [Coinbase, 12 March](https://threadreaderapp.com/thread/1634915329297244161.html), moving from REST to FIX was "almost order of magnitude faster than REST, and less noisy. Our volume more than doubled." He also likes latency as a research topic: "it's concrete, less noisy than pnl, and forces you to look at the data".

**Opinion or evidence.** Numbers (1 ms, +20 %, more than double) are his firm's results on those venues in 2023. The method is the portable part.

**In VietQuant.**

| Need | Tool |
|---|---|
| Feed and order latency from recorded or live data; fit a latency model for simulation | `vietquant hft calibrate`; `hft.calibrate` (`feed_latency`, `order_latency`, `fit_latency`, `LatencyStats`); `hft.latency` (`IntpOrderLatency`, `FeedLatency`, `CubicLatency`); [HFT calibration](hft-calibration.md) |
| Live feed delay, acknowledgement time, loop lag and message rate per venue | bot `/latency`; [Telegram bot](bot.md) |
| Compare simulated with live | `vietquant hft divergence`; `hft.divergence` |

The cross-venue page is candid about the first plot he asks for: the difference between a local receive stamp and the exchange stamp includes your machine's clock offset, so it is not a delay.

**Not built.** The live time series of the clock difference with the processed message rate overlaid. A clock-offset estimate that separates one-way delays. Cancel and post-only round trips tabulated apart from entry. A chooser for the fastest endpoint of a venue.

## 5. Markouts decide whether you have an edge

**His point.** On inventory and hedging, in his [30 June thread](https://threadreaderapp.com/thread/1674922352860094465.html): "Keep a small position limit, and bias towards flattening. Again, if you truly have short term alpha, your expected pnl will not suffer from this adjustment. Compute markouts to determine if you have edge." Retail flow, in his words ([17 February](https://threadreaderapp.com/thread/1626665933568905216.html)), is flow with "negative average pnl at short mark outs, say one minute", and HFT takers are "toxic flow". A markout is the signed change of the mid after a fill.

**In VietQuant.**

| Need | Tool |
|---|---|
| Markouts at several horizons for any fills, with an adverse-selection summary | `hft.markout` (`Execution`, `MidPath`, `markouts`, `adverse_selection`, `executions_from_trades`) |
| The same live, with t-statistics | bot `/markouts`: edge at the fill and the 1, 10 and 60 s markouts |
| A toxicity guard on the live maker | `cross_venue_maker` parameters `tox_*` |
| Markouts feeding the spread continuously, per side and per imbalance state | `optimal.adverse.AdverseSelectionBook` into the `quote_models` slot |

**Not built.** A markout curve by latency bucket, to detect a faster informed taker.

## 6. A/B tests and simulation

**His point.** The [15 May thread](https://threadreaderapp.com/thread/1658249121520832512.html) is the most structured. "Many in crypto HFT rely heavily on historical simulation, while A/B testing is an afterthought. In my experience there is real alpha in live testing well." Against simulation: "it's nontrivial to calibrate and maintain simulation parameters so that the sign of pnl changes reflect reality. Also, you can't simulate your market impact well." Against A/B testing: "It's extremely easy to mess up the setup statistically and trick yourself. However, when you do it right 'academically,' it can be extremely noisy." His conclusion is balanced: "the first order answer is 'if you can simulate it, do that.' However, everyone knows this, so strategies that simulate well will be more competitive." Practical rules: "Make sure the control and test groups are as segregated as possible", "Time slicing or universe slicing is better, but both introduce a ton of noise", and "have priors on the effect you are looking for and its magnitude". And "instead of a binary result, consider fitting a meta-model to a series of results. As usual, the signal to noise ratio is low and it's easy to overfit."

**In VietQuant.** See [section 13 of the atlas](atlas.md#13-live-experimentation-ab-tests-sequential-tests-and-bandits) for the formulas and sources.

| Need | Tool |
|---|---|
| Live randomised A/B of one parameter in paired blocks with a washout | bot `/ab`; `bot.sessions.ABTest`; [Telegram bot](bot.md) |
| Valid-at-any-time inference, power and minimum detectable effect, covariate adjustment | `stats.sequential` (`msprt_t`, `msprt_sign`, `power_paired`, `mde_paired`, `cuped_adjust`) |
| Check that a simulation agrees with live in sign | `vietquant hft divergence`; [HFT calibration](hft-calibration.md) |
| Bandits for allocating among a few validated settings | `rl.bandits`; no live wiring |

**Not built.** Interleaving of strategies within a session. A meta-model over a series of A/B results. The correlation correction between assets in one block.

## 7. Strict problems and loose problems

**His point.** [30 June](https://threadreaderapp.com/thread/1674922352860094465.html): "in HFT there are 'strict' problems that you must get right and 'loose' problems that you just want to 80/20 at the beginning. More problems than you think will fall into the second bucket. Problems will migrate to the first bucket, but slower than you think." The strict set at the start is "only model, strategy, and latency". The loose set: "1) inventory management 2) sizing 3) hedging". His inventory recipe: "Query your positions periodically. Listen to fill feed or order/cancel responses. When your position changed, don't bother figuring out by how much. Instead, fade your top of book orders and don't take until you re-query." And: "a low volume HFT strategy running with this system will get almost all the good volume compared to running with drop-copy and real time position reconciliation." For hedging: "just ignore it". These are advice for a team that is starting, not for a firm at scale: "these issues slowly migrate towards things you must get 'exactly right.'" On the portfolio-versus-single-symbol fork ([21 March](https://threadreaderapp.com/thread/1637986806749872128.html)): "Portfolio: A lot of the edge is dealing with risk and edge cases robustly".

**In VietQuant.**

| Need | Tool |
|---|---|
| Position limit, linear skew, a cap that counts working orders, wait after a rejection | `runtime.cross_venue.CrossVenueMaker` parameters `max_position`, `skew_bps`, `count_resting`, `retry_s` |
| Periodic reconciliation, risk limits, kill switch, protections | `runtime.reconcile`, `runtime.risk`, `runtime.killswitch`, `runtime.protections`; [Operations](operations.md) |
| No new quote on a side while an order on that side is unreconciled | `optimal.mm_guards.PendingFence` |
| The order of work: paper, then testnet, then tiny live | [Live crypto](live-crypto.md), [Cross-venue market making](cross-venue.md) |
| Inventory-aware optimal quotes | `optimal` (GLFT, Avellaneda–Stoikov); [Market making and execution](market-making-and-execution.md) |

**Not built.** His exact rule (fade the touch on any unconfirmed position change until the next query) is approximated by `PendingFence`, which blocks new quotes on the affected side instead. A hedge leg for a maker's inventory. A joint inventory cap across assets.

## 8. Choosing a venue

**His point.** [21 March](https://threadreaderapp.com/thread/1637986806749872128.html): "Which exchange? Pick one of the extremes here. Either Binance and just forget about everything else, in which case you are playing the alpha generation game. Or pick some long tail exchanges and figure out their infra quirks. Don't bother with mid tier exchanges to start." [30 March](https://threadreaderapp.com/thread/1641582947848589314.html), with the disclaimer "This is just our experience and not an endorsement": of Binance, "If your strategy works on Binance, it has a great chance of generalizing to other exchanges"; of Kraken, "exchange revenue is a better predictor of retail flow than raw volume"; of dishonest venues, "if you try doing HFT you quickly notice their matching engine is dishonest. Does not respect place in queue", and "Once you confirm it, stay a mile away". The remedy: "build your HFT infra in a way to quickly onboard new exchanges so that a few duds on the long tails are not crippling." Coinbase, in the [12 March thread](https://threadreaderapp.com/thread/1634915329297244161.html): "Coinbase gives the best fees to 1 or 2 biggest MMs. Requirement is ~10% of (two-sided!) volume, depending on the month." These are 2023 statements about 2023 venues; check a venue's current terms before using any of them.

**In VietQuant.**

| Need | Tool |
|---|---|
| Exchange adapters behind one interface | `adapters`: Binance USD-M, Hyperliquid, Kraken, Coinbase, a CCXT bridge; [Binance USD-M](binance-usdm.md), [Hyperliquid](hyperliquid.md) |
| Fee schedules, tiers and the fee-to-spread ratio | `hft.fees` (`hyperliquid_fees`, `binance_usdm_fees`, `fee_tier`, `tier_table`); `vietquant hft fees`; [Fees and market making](market-making-fees.md) |

**Not built.** A packaged test of whether a matching engine respects queue priority (the pieces, such as `hft.calibrate.fit_queue` on your own fills, exist). A retail-flow proxy from exchange revenue per notional. A registry of per-venue infrastructure quirks.

## 9. Defending against manipulation

**His point.** [26 March](https://threadreaderapp.com/thread/1640008280457248768.html): "One critical aspect of crypto HFT is protecting your strategy from 'market manipulation.'" His description of the attack is mechanical: "the spoofer reverse engineers the inputs that trigger trades", for example "One way to 'spoof' is to place big orders on one side in hopes to get your orders on the other side filled." His defence: "The 80/20 when starting off is to detect it and then turn trading off automatically", then "more continuous adjustments", with a warning that detection "can be quite noisy, and false positives and negatives are both extremely costly: Fail to shut down and you bleed money. Shut down incorrectly and you are probably missing a great time to trade." What he saw: "most spoofing is flagrant. They will flash massive orders repeatedly near the top of the book", and "trade messages are more informative than book updates". He prefaces it: "I'm not passing judgment on these actions. I'm not a securities lawyer." In a later [thread playing devil's advocate](https://threadreaderapp.com/thread/1640930753742770176.html) he says: "I do not endorse or encourage market manipulation, especially when it is illegal!" This page uses only the defence side. Spoofing is manipulation, and VietQuant has no tool to perform it.

**In VietQuant.**

| Need | Tool |
|---|---|
| A guard that sets the imbalance alpha to zero when the touch imbalance flips sign too often, or when book and trades disagree | `optimal.mm_guards.FlickerGuard` |
| Cancel the side a reference-venue move would run over | `optimal.mm_guards.LeadGuard` (parameter `cancel_on_lead_bps`) |
| Generic stops: price breaker, reference staleness, toxicity pause, kill switch | `breaker_bps`, `max_ref_age_s`, `tox_*`; `runtime.protections`, `runtime.killswitch` |

**Not built.** A validated spoof detector. In the kit's validation on recorded tapes the flicker guard tripped on 30 to 78 % of samples and did not help, and its thresholds are a first guess ([HFT market-making kit](hft-kit.md)).

## 10. System architecture

**His point.** On language ([9 April](https://threadreaderapp.com/thread/1645071419724926976.html)): "our strategy began as a single file python script. We now use an optimized rust system in production, but the journey to get there was crucial. If I had started with rust or C++ from day 1, there would've been no trading." "The fundamental reason is that network latency dominates compute latency. Doesn't matter what language you're using, make sure to measure latencies as early as possible." The shape: "Maintain a single state machine through callbacks. Build a system which takes feed messages as input and whose output is a sequence of order and cancel actions", with "the book building and strategy on the same single-threaded code path". On units ([30 April](https://threadreaderapp.com/thread/1652778366125129729.html)): "Multiplying the price of one symbol by the size of another is sure way to blow up your strategy", so use types where "Price(2000, USDT/BTC) * Size(2, BTC) = Notional(4000, USDT)", and include the exchange in the symbol "so that you can't directly compare BTC on Binance with BTC on Coinbase".

**In VietQuant.**

| Need | Tool |
|---|---|
| A single-threaded event runtime with callbacks, and a sans-IO core | `runtime.kernel`, `runtime.strategy`; `hft.alpha.SignalEngine`, `optimal.mm_kit.MakerKit` |
| The same maker logic in the simulator and live, with a parity test | `hft.strategies.CrossVenueMaker` and `runtime.cross_venue.CrossVenueMaker` share the kit; [Cross-venue market making](cross-venue.md) |
| A native hot path | `hft.hotpath` (`PyHotPath`, `NativeHotPath`), fixed-point; [Hot path](hot-path.md) |
| Exact decimals for prices and sizes | `core.domain`: `Decimal`; venue-prefixed instrument ids such as `HYPERLIQUID:BTC` |

**Not built.** A units system with distinct `Price`, `Size` and `Notional` types and dimension checks: prices and sizes are bare numbers, with venue-qualified ids as the only guard against mixing venues.

## 11. Information propagation and the cast of actors

**His point.** On volatility clustering ([16 March](https://threadreaderapp.com/thread/1636350311974715393.html)): "the fundamental reason for volatility autocorrelation is information propagation. One mental model for markets is a viscous fluid. Shocks to the system play out as damped oscillations in the price discovery process." "At the optimal frontier of sophisticated trading, the fastest are the dumbest. When prices are wrong you just need to get fills." And "MMs and quant traders actually serve to *increase* the viscosity of the 'fluid'", because "both makers and takers only have positive pnl if on average buys are lower than sells". This is a mental model, presented as one. On who trades ([17 February](https://threadreaderapp.com/thread/1626665933568905216.html)): retail, makers, "HFT takers, aka 'toxic flow'", and arbers; "The HFT maker/taker relationship is love/hate: directly competitive yet synergistic."

**In VietQuant.**

| Need | Tool |
|---|---|
| Volatility clustering as self-excitation | `pointprocess.hawkes`; `hft.alpha` signal `hawkes` |
| Regimes: hidden Markov, jump and gating models | `regimes`; the maker's `trend_pull_bps` and `breaker_bps` |
| GARCH-family volatility models | [Volatility models](volatility-models.md); [Atlas, section 7](atlas.md#7-volatility) |

**Not built.** A flow-class (actor) model. A volatility-conditional spread learned from data: the spread of the plain maker is a parameter (`vol_k` scales it with realised volatility, and the quote models take the volatility as an input).

## 12. New listings

**His point.** [3 April](https://threadreaderapp.com/thread/1642983383105146881.html): "The trick to new listings is to build a system around light manual intervention." "If you only run a fully automated system with models trained on historical data, you might have to sit out new listings. In this case, it can be helpful to think of new listings as a somewhat distinct regime." With few listings, "I'd view the process as a multi-armed bandit problem, strongly informed by your own priors." His view on what market makers charge new tokens is a commercial opinion: "figures I've seen for payment are orders of magnitude too high for the MM's risk". It is not evidence about listings in general.

**In VietQuant.**

| Need | Tool |
|---|---|
| A manual channel into a running session: change a parameter, pause, flatten | bot `/set`, `/params`, `/status`; [Telegram bot](bot.md) |
| Bandit algorithms | `rl.bandits` (UCB1, discounted and sliding-window UCB, Exp3, linear Thompson); `vietquant rl run` |

**Not built.** A bandit connected to the bot or the live runtime, and a separate listing-regime model.

## 13. Hyperliquid: a venue designed for makers

**His point and the venue's.** Hyperliquid's own post, [Latency and transaction ordering on Hyperliquid](https://hyperliquid.medium.com/latency-and-transaction-ordering-on-hyperliquid-cf28df3648eb), says it was "initially a tweet by Jeff", and states the design: "Cancels and post-only orders are prioritized above GTC and IOC orders. This ordering is enforced onchain by the L1 itself." It claims that "trades between HFT maker and HFT taker happen at a dramatically lower rate, at least 10x lower than other platforms as a fraction of total volume." These are Hyperliquid's claims about its own venue, not an independent measurement. The [current developer documentation](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/optimizing-latency.md) describes the same intent: "Hyperliquid's execution logic is designed to protect makers against toxic flow", the effect being that "cancels and ALO orders sent at time `t` will almost always execute before IOC and GTC orders sent at time `t`", with the prioritisation spanning several blocks. It tells users to send cancels "with the fast flag", describes read and write priority fees, and warns that end-to-end latency is not comparable with a centralised engine because "the order book is fully onchain". His [30 March thread](https://threadreaderapp.com/thread/1641582947848589314.html) ends by announcing the project as "scalable but fully decentralized".

**Why it matters for a maker.** If cancels are ordered before takers' orders, a maker that sees a reference-venue move can pull a stale quote before an informed taker arrives. That makes cancel-on-lead the key defence of a maker that prices off another venue, and is what `LeadGuard` implements.

**In VietQuant.**

| Need | Tool |
|---|---|
| Hyperliquid REST and WebSocket, order, cancel, cancel by client id, scheduled cancel | `adapters.hyperliquid`, `adapters.hyperliquid_wire`; [Hyperliquid](hyperliquid.md) |
| Hyperliquid fee schedule with volume tiers | `hft.fees.hyperliquid_fees`; [Fees and market making](market-making-fees.md) |
| Cancel the side a reference move would run over | `optimal.mm_guards.LeadGuard` |
| Funding, premium index and oracle mechanics | `fund.relative_value`; [Atlas, section 8](atlas.md#8-crypto-perpetuals-funding-basis-and-cross-venue) |

**Not built.** The `fast` flag on cancels, `modify` and `batchModify`, priority fees, and reading split client blocks: the wire adapter does not send them. A simulated exchange that orders cancels and post-only orders before other orders within a block (the simulator's matching has no block structure). Venue rules change with network upgrades; the documentation above is the source to check.

## Summary: principle, tool and gap

| Principle | Main tools | Largest gap |
|---|---|---|
| Fair price from the reference venue and flow | `CrossVenueMaker`, `SignalEngine`, `AlphaModel` | Reference sizes and imbalance |
| Own-data alpha | `hft.markout`, `hft study` | Own profit and loss as a signal |
| Making versus taking | `quote_models`, `AdverseSelectionBook` | Joint rest-or-cross decision |
| Latency measurement | `hft calibrate`, `/latency` | Live clock-delta series |
| Markouts | `hft.markout`, `/markouts` | Markouts by latency bucket |
| A/B versus simulation | `/ab`, `stats.sequential`, `hft divergence` | Interleaving, meta-model |
| Strict versus loose | limits, `PendingFence`, protections | Hedge leg, joint cap |
| Venue choice | adapters, `hft.fees` | Honesty test, quirks registry |
| Manipulation defence | `FlickerGuard`, `LeadGuard` | Validated thresholds |
| Architecture | runtime, hot path | Units system |
| Information propagation | `hawkes`, `regimes` | Actor model |
| New listings | `/set`, `rl.bandits` | Bandit wiring |
| Hyperliquid design | adapter, `LeadGuard` | `fast` cancels, block-ordered simulator |

## What this page does not do

- It does not verify his claims. The threads are 2023 practitioner accounts; the page checks quotes, not conclusions. Where this repository measures the same thing, the linked page says so.
- It does not rely on interviews or transcripts it could not read in full. A podcast episode summary and an automatic transcript were left out as sources.
- It does not describe Hyperliquid's current rules beyond what is quoted from its documents on the day they were read.
- The sources are Thread Reader mirrors of public posts, one interview, one Hyperliquid post and its developer documentation. A mirror is a copy of the post text; the page quotes the mirror, not the original post.
