# Playbook: a paid backtest and research service

A client has a hypothesis ("does X work on my universe?"). You return a **Research Card**, a page they can read in five minutes, and a command that reproduces it. What you sell is a result that is checked and says how hard it was tried, not a promise that the strategy will work. Many clients want to hear that it works; a service that can write "not supported" and show why is worth more over time.

## What you need

- VietQuant; the client's data or a public source you are licensed to use (see [data](../data.md) and [providers](../providers.md)).
- A written scope (below) before you run anything.
- Git, for a folder per engagement: `clients/acme/2026-12-momentum/`.

## 1. Intake: freeze the question before the data

Ask for, and write in `intake.md`:

| Item | Why |
|---|---|
| The hypothesis, in one sentence, and what would count as rejecting it | It becomes the card's `hypothesis`; moving it afterwards is data dredging |
| Universe, period, frequency, data source and its licence | Provenance; the card stores the data fingerprint |
| Costs: commission, tax, slippage, borrow | Results without costs mislead; use the market's rules from [markets](../markets.md) |
| The **trial budget**: how many variants you may try | Count recorded variants and report any gaps; a budget cannot recover unrecorded trials |
| What the client will do with it | Decides whether the work is research or advice, see [Compliance](#compliance-notes-vietnam) |

## 2. Run the study

Write the lab config once and keep it in the folder. Here is a real one (the config of Tutorial 12; replace the synthetic data with the client's CSV):

```json
{
  "title": "SMA crossover, bar engine",
  "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 250, "seed": 7, "start": "2025-01-01T00:00:00+00:00"}},
  "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 40}},
  "account": {"initial_cash": "100000"},
  "costs": {"commission_bps": "10", "sell_tax_bps": "10"}
}
```

```console
$ vietquant lab backtest lab.json > summary.json
$ vietquant audit lookahead lab.json --json > audit.json
```

Quality gates to run on every engagement; each one is a command that exists:

| Gate | Command | Where it lands on the card |
|---|---|---|
| Changed decisions after truncation | `vietquant audit lookahead lab.json` | `evidence.lookahead_audit`, checked/candidate counts and scope; no conclusion for other times |
| Trials counted, deflated Sharpe, PBO, lockbox | `vietquant study report NAME` (see [studies](../studies.md)) | `evidence.trials`, `deflated_sharpe`, `pbo`, `lockbox` |
| Lockbox: data you never touched | `vietquant study seal NAME --start YYYY-MM-DD` | `evidence.lockbox` |
| Probabilistic Sharpe and its interval | in the lab summary (`significance`) | metrics |
| Same result on a second machine | rerun the card's `command` and compare `result_sha256` | `evidence.reproducible` |

Seal before the first trial and search only on the research view. A late seal or reused holdout can block interpretation even with a high DSR. The example above is a standalone simulation, not a sealed study.

### Reviewing someone else's trace, locally

Keep the original read-only. Record the question, source and permission to use it, input digest, code/configuration, currency, multiplier, stable instrument IDs, exchange timezone and timestamp convention. Agree on the cash-flow, fee, rounding and mark conventions **before** looking for differences. Compare against the owner's existing check, not just another run of your engine.

1. Align the two exports by instrument, event ID and instant. Stop at missing or duplicate keys, ambiguous clocks, or a change of units. Do not fill a missing fee or a missing starting position with zero.
2. For cash equities, recompute cash as opening cash plus external flows plus sale proceeds minus buy notional, fees and tax. Reconcile quantities independently, then add marked holdings for NAV. In a period-end flow convention, `(ending NAV - external flow) / opening NAV - 1` is the period return. An equity curve alone cannot validate fills or sale eligibility.
3. For a Vietnamese sell, reconstruct lots from the opening **settled** quantity and subsequent buys. Use the venue and rule version on each buy date, the trading calendar, and the first permitted local time on the release date. Require separate evidence for transfers, stock distributions or other changes to locked lots. Without this record, report the missing input, not a violation or a pass.
4. Return the first discrepancy with the source rows, expected and observed values, units, effect on the decision, and a minimal local calculation the owner can repeat. Record unresolved assumptions, the owner's response and whether their existing checks already detected it. A seeded discrepancy tests the procedure, not adoption or external validation.

## 3. Write the card and the report

Turn the lab summary into a card ([Making a card by hand](../products.md#making-a-card-by-hand), or the card writers of your install) with the client's hypothesis as the `hypothesis` and the real trial count. Then make the deliverables:

```console
$ vietquant product make card.json --as pitch --out report.html
wrote report.html
$ vietquant product make card.json --as article --out report.md
wrote report.md
$ vietquant product make card.json --as paper --out node.json
wrote node.json
$ vietquant live run node.json
mode: backtest   events: 750
orders: 20 {'accepted': 1, 'filled': 18, 'rejected': 1}   fills: 18
cash: 42870.42284   equity: 139145.67284   fees: 925.04716
position SIM:AAA: 386
position SIM:CCC: 287
```

| File | For |
|---|---|
| `report.html` | The client's reader: claim, verdict, trials counted, figures, evidence, limits, hashes, disclaimer. Self-contained, works offline, light and dark |
| `report.md` | Their documents and wiki |
| `card.json` | The machine-readable record with both hashes. Check integrity, compare a separately kept digest and record any actual replay separately |
| `node.json` | The same strategy in the event runtime; a bridge to paper trading by the client, with simulated fills, never live orders |
| `lab.json`, `intake.md`, the data fingerprint | So they can rerun it |

Check what the pitch says on the first screen with the client before sending: the claim and verdict, the trials, the notice. If the verdict is *not supported*, the report leads with that. Do not soften it.

## 4. Handover checklist

- `result_sha256` of the card matches after a rerun on a clean machine.
- Every limit on the card is in plain words the client understood on the call.
- No sentence tells anyone what to trade (the products refuse such phrases, and you read the rest).
- The contract says who owns the code, the data licence, and that the report is research, not advice.
- Nothing from the client's data leaves their folder; fixtures in your tests stay synthetic.

## Compliance notes (Vietnam)

The full reading with sources is in [the newsletter playbook](newsletter.md#compliance-in-vietnam); **this is not legal advice and the line depends on facts**. For a service:

- **Selling "analysis results, analysis reports and recommendations on buying, selling or holding securities" to customers is securities investment consulting** (Law on Securities 54/2019/QH14, Article 4(32)), a licensed activity; doing it without an SSC licence is prohibited under Article 12(4). The SSC fined a company 225 million VND and banned it from securities activities for two years in April 2026 for publishing such reports ([Government news portal](https://baochinhphu.vn/ubcknn-canh-bao-tu-van-chung-khoan-trai-phep-tren-mang-102260417181257955.htm)).
- A **method service**, where you test the *client's own* hypothesis on the client's data and report statistics with limits and no recommendation about which securities to buy, is the safer shape. Write that into the scope: "the deliverable is a statistical evaluation of the stated hypothesis; it contains no recommendation to buy, sell or hold any security". Whether that is outside the definition depends on the facts and on how the client uses it; ask a Vietnamese securities lawyer to review your standard scope once.
- If your clients are licensed firms (securities companies, fund managers), you are a research vendor to a licensed entity; their compliance function will want your methods, which the card is built to give.
- If a client asks you to "just tell us what to buy", decline or refer them to a licensed adviser.
- Data licences are separate: check what your vendor or the exchange's terms let you pass to a client. This guide did not research them.

## Pricing ideas

No income is promised; a service business has idle weeks and unpaid scoping.

- **Fixed price per study**, scoped by the trial budget and the number of strategies. Price the *scoping call* separately so unclear requests do not eat your week.
- **Review of an existing backtest**: the client sends a result; you rerun it, audit for look-ahead, reconcile the recorded trials and mark unrecorded work unknown and return a card. Often faster than building one from scratch.
- **Retainer** for a monthly set of studies with a cap on trials.
- **Training**: a workshop where the client's analysts learn to produce cards themselves.
- State what is **not** included: recommendations, live trading, data cleaning beyond a stated amount.

## Honest limits

- A card with a low trial count can still be wrong; a high count with a deflated Sharpe near zero is the more common truth. Report what you find.
- A reproducible result is not a profitable one. Costs and fills in a backtest are models.
- The compliance lint and the number gate are tools; neither is an approval from anyone.
