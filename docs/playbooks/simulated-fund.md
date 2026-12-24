# Playbook: a simulated fund and its pitch

Show how a multi-strategy fund *would* behave: pods, platform limits, fees, investors, risk, an honest NAV letter. Everything runs on synthetic or public data with simulated money. You build a portfolio and a story for people who want to learn, hire you or license the method. You do **not** take anyone's money.

That last sentence is the compliance boundary. Read [the Vietnam notes](#compliance-notes-vietnam) before you show this to anyone.

## What you need

- VietQuant with the [fund layer](../hedge-fund.md) (`vietquant fund`); synthetic global data is built in.
- The signal feed for a forward, pre-registered record ([signal feed](../signal-feed.md)).
- A page to host the output: the fund report and the pitch are single HTML files.


## 1. Simulate the fund

`vietquant fund demo` runs the example fund (the one in `examples/fund/global_multistrat.json`) end to end: pods, platform risk limits, fee terms with high-water mark, investors subscribing and redeeming, administrator accounting. Write all three outputs:

```console
$ vietquant fund demo --markdown fund.md --html fund.html --json fund.json
wrote fund.json
wrote fund.html
wrote fund.md
$ head -n 12 fund.md
# Global multi-strategy fund (simulation)

> SIMULATION. Every number in this report comes from a simulation on synthetic (or user-supplied) data with simplified fills, costs and fund terms. Simulated results do not predict future results and are not investment advice, an offer or a solicitation.

**Warnings**

- tsmom_futures, carry_fx_futures, trend_following, crypto_risk_parity: book no collateral interest, but analysis.risk_free 0.03 is deducted in Sharpe and alpha, so their excess return is understated; the hypothetical interest in each pod's carry scope is not added to NAV (set pods[].financing.cash_apr to book it)

## Letter to investors

From launch on 2022-06-30 to 2024-09-27 the fund returned **−16.95%** net of all fees (−7.68% a year) with annualised volatility 5.09%, a Sharpe ratio of −2.13 and a maximum drawdown of −18.77%.
 Over the same dates the benchmark (ES) returned 3.25%; the fund's beta to it was −0.09.
```

Keep the warnings in anything you show: they say what the numbers leave out. This one qualifies the headline: the Sharpe ratio of −2.13 is in excess of a 3 % cash rate (`analysis.risk_free`) that no demo pod earns, because none books interest on its cash. Measured on the same run, the Sharpe ratio is −1.54 with `risk_free` 0, and −0.80 when every pod books 3 % on its cash (`"financing": {"cash_apr": "0.03"}`, net return −4.48 %). Quote the headline with that sentence, or set the cash rate and quote the new number.

This fund **lost money net of fees** on its synthetic data (−16.95 % in two and a quarter years), and dating its futures bars by CME trade date instead of by every day the futures traded moves that figure by 18 percentage points ([hedge fund guide](../hedge-fund.md#quick-start-cli)). Keep both in the pitch. A simulated fund that always wins is a sign of overfitting, and readers who work in finance know it. The report's sections (NAV path, monthly net returns, fees, investors, dealing, pods, risk report, return quality, research integrity, reproducibility checks) are what a diligence reader asks for; see [fund platform](../fund-platform.md), [fund risk](../fund-risk.md) and [fund accounting](../fund-accounting.md).

Change the fund by writing your own JSON spec and running `vietquant fund run spec.json --seed 11`. The seed makes a run reproducible; vary it to see how much of a result is luck.

## 2. One card per claim, one pitch per card

A fund is many claims. Give each pod's strategy a card (hypothesis written first, trials counted, look-ahead audit run) and turn the one you want to lead with into a pitch:

```console
$ vietquant audit lookahead lab.json --json > audit.json
$ vietquant product make card.json --as pitch --out pitch.html
wrote pitch.html
$ vietquant product make card.json --as pitch --out pitch.md
wrote pitch.md
```

The pitch opens with the claim, then the verdict and the **trials counted** on one line, the disclaimer in a bordered notice, the question as written before the run, the figures with context, the evidence, **what this does not show**, how to reproduce it and the hashes. Real opening of the Markdown version, for a card whose claim is negative:

```markdown
# SMA 10/40 crossover on three synthetic stocks

**The crossover returned 39.1% over 249 bars; the benchmark returned 47.9%.**

Verdict: Not supported · Trials counted: 1

> Historical statistics, not investment advice. Results come from historical or simulated data. Past statistics do not forecast future outcomes. This page is research material, not an offer.
```

A pitch that leads with a rejected hypothesis is unusual, and a careful reader trusts it more for that. When a card does not record how many variants were tried, the pitch says `Trials counted: not recorded` and that the figures are unadjusted for multiple testing; fix the card rather than the sentence.

`vietquant.card.adapters.card_from_fund_report` makes a card from a fund report, which gives the same page for the whole fund; attach the fund report's HTML (`fund.html`) next to the strategy pitch.

## 3. A forward record that cannot be edited

A simulation proves little about the future. A pre-registered forward record is better evidence. Publish the pods' target exposures **before** the prices exist, with the card of each pod as the rationale:

```console
$ vietquant feed init fund-sim.jsonl --name sim-fund --lang en --description "Target exposures of a simulated fund"
$ vietquant feed publish fund-sim.jsonl --id 2026w49-spx --instrument SPX --exposure 0.4 --horizon-days 5 \
    --rationale "Trend filter positive, volatility-scaled to the risk budget." --card card.json
$ vietquant feed verify fund-sim.jsonl
```

Post the head hash where you cannot rewrite it, and sign it if you can (`vietquant feed sign`). After a few months, `vietquant feed track fund-sim.jsonl --prices prices.csv --out track.json` gives a card of the realized record with the hit rate, mean return, t-statistic and drawdown, and the finding that says when there are too few signals. See [signal feed](../signal-feed.md) for what the chain proves and what it does not.

To go further, run the strategy in the event runtime on the card's own config. `vietquant product make card.json --as paper --out node.json` writes a config; with `--provider` it paper-trades a provider's public bars with simulated fills, with no broker and no orders:

```console
$ vietquant product make card.json --as paper --out node.json
wrote node.json
$ vietquant live run node.json
mode: backtest   events: 750
orders: 20 {'accepted': 1, 'filled': 18, 'rejected': 1}   fills: 18
cash: 42870.42284   equity: 139145.67284   fees: 925.04716
position SIM:AAA: 386
position SIM:CCC: 287
```

The paper config never sets `live`; see [live trading](../live.md) for what paper fills do and do not model.

## 4. What you can sell

- **Education and method.** A workshop or course that builds a simulated fund from scratch with the commands above.
- **Research reports for institutions** that want to see a method on their own data, with a written scope.
- **Licensing the framework or the code** you wrote around VietQuant to a firm that is itself licensed.
- **A job.** A pitch with a pre-registered forward record is a strong portfolio for roles at licensed firms.

No income is promised. Most simulated funds never lead to revenue, and a good-looking simulation does not predict returns.

## Compliance notes (Vietnam)

The longer reading, with sources, is in [the newsletter playbook](newsletter.md#compliance-in-vietnam). **This is not legal advice**; ask a Vietnamese securities lawyer before you publish a pitch.

- **Do not take money.** Accepting investors' money into a pooled vehicle, or managing a portfolio on behalf of an investor, is a licensed activity (Law on Securities 54/2019/QH14, Articles 4(35), 73 and 75 on portfolio management and fund management companies). A "simulated fund" with a subscription form is a fund. Say on every page: simulation, no deposits, no offer.
- **Do not solicit.** A pitch that invites readers to invest, or that quotes returns as a promise, risks being an offer or a misleading statement (Article 12). The pitch product states that the page is research material and not an offer; keep every surrounding message consistent with that.
- **Signals to the public are consulting when they are calls.** Publishing exposures to subscribers is investment consulting under Article 4(32) if it amounts to recommendations to buy, sell or hold; the SSC said in April 2026 that doing so without a licence violates Article 12(4) ([Government news portal](https://baochinhphu.vn/ubcknn-canh-bao-tu-van-chung-khoan-trai-phep-tren-mang-102260417181257955.htm)). Use the feed as a transparent record of a research process on instruments you describe in the abstract (a simulated fund with an index universe), not as a paid call service.
- **Cross-border.** If you show the fund to investors in other countries, their rules apply too.

## Honest limits

- A simulation is only as good as its fills, costs and data. The fund layer uses simplified models and says so in every report.
- Pods that look uncorrelated in a simulation correlate in a crisis.
- A pre-registered record with few signals is weak evidence; the track card's `small_sample` finding says so.
