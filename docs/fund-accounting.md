# Fund accounting: terms, fees, equalisation and the administrator

`vietquant.fund.terms`, `accounting`, `equalization` and `administrator` keep the books of a fund the way an administrator does: investor-level gates and lock-ups, management fee accrual, performance fee with hurdle and high-water mark (HWM), equalisation so that every investor pays the fee on their own gain, and a NAV calendar with per-investor capital accounts, a fee ledger and statements. Money is `Decimal` throughout; shares round to three decimals unless a parameter says otherwise. Everything is simulation arithmetic on whatever return stream you supply.

## Investor terms

`vietquant.fund.terms` holds the offering-document mechanics. These are practice-based, and document wording varies, so ambiguous choices are parameters.

```python
from decimal import Decimal as D

from vietquant.fund.terms import LockupTerms, apply_fund_gate, holdback, lockup_redemption

M = D(1_000_000)
gate = apply_fund_gate({"X": 50 * M, "Y": 100 * M, "Z": 100 * M}, 1000 * M, D("0.1"))
print("fund gate 10% of 1,000m NAV against 250m requested")
print("fill ratio", gate.fill_ratio, "| X filled", gate.filled["X"], "carried", gate.carried["X"])
lock = lockup_redemption(D(1_000_000), 3, LockupTerms(0, 12, D("0.03")))
print("soft lock-up 12 months, 3% fee, redeeming after 3 months: paid", lock.paid, "fee", lock.fee, "allowed", lock.allowed)
print("audit holdback of 5%:", holdback(D(1_000_000), D("0.05")))
```

```text
fund gate 10% of 1,000m NAV against 250m requested
fill ratio 0.40000000 | X filled 20000000.00000000 carried 30000000.00000000
soft lock-up 12 months, 3% fee, redeeming after 3 months: paid 970000.00000000 fee 30000.00000000 allowed True
audit holdback of 5%: (Decimal('950000.00000000'), Decimal('50000.00000000'))
```

```
cap       = gate * NAV                      fill ratio = cap / total demand (new + carried)
investor gate: min(requested, fraction * holding)
soft lock-up fee = soft_fee * base,   base = amount (+ equalisation credit if fee_base="after_credit")
pass-through:  perf_i = phi * max(gross_i - exp_i, 0), gross and expenses allocated pro rata to opening NAV
side pocket:   participation_i = holding_i / total holdings
```

Also available: `investor_gate`, `notice_ok`, `cutoff_date`, `earliest_dealing_date`, `dealing_dates` (Mon to Fri plus a holiday set you pass; crypto funds can use `last_calendar_day`), `designate_side_pocket`, `pass_through_economics`. `holdback` and `designate_side_pocket` are standalone calculators: the `FundAdministrator` and the fund spec have no holdbacks, side pockets or suspension.

Pitfalls: gated remainders compound (feed `carried` back at each dealing day with that day's NAV); rolling lock-ups are free only on anniversaries; pass-through makes the fund-level gross return differ from the investor's net return (both are returned); `pass_through_economics` has no hurdle or HWM.

## Fees

`FeeTerms` holds the share-class terms; rates are annual fractions:

| Field | Values |
|---|---|
| `management_rate`, `management_base` | e.g. `0.02`; `GAV` or `NAV` (the opening value) |
| `day_count` | `ACT/365`, `ACT/360`, `BUS/252` (Mon to Fri over 252, `holidays` apply), `monthly` (month-end dates only, months over 12) |
| `accrual_frequency` | `daily` or `monthly` |
| `performance_rate`, `high_water_mark` | e.g. `0.20`; with the HWM off, the reference is the period-start value |
| `hurdle_kind`, `hurdle_rate`, `hurdle_compounding`, `catch_up` | `none`, `hard`, `soft`, `catch_up`; simple or compound growth from the HWM date |
| `crystallisation`, `crystallise_on_redemption` | `monthly`, `quarterly`, `annual`; charge the fee on redeemed shares |

```
mgmt fee        = base * rate * year_fraction(start, end)        base = GAV or NAV (opening)
perf fee / share (g = value after management fee, H = HWM, L = hurdle level, phi = rate)
  none      phi * max(0, g - H)
  hard      phi * max(0, g - max(L, H))
  soft      phi * (g - H) if g > L else 0
  catch_up  min(c * (g - L), phi * (g - H)) if g > L else 0
hurdle level    L = H * (1 + h*t) (simple)  or  H * (1 + h)**t (compound), t from the HWM date
crystallise     fee = perf fee; nav = g - fee; HWM = nav if fee > 0 (always, without HWM)
pooled HWM      subscription S: HWM += S;  redemption R: HWM *= 1 - R/NAV
```

```python
from datetime import date

from vietquant.fund.accounting import FeeTerms, hurdle_level, management_fee, performance_fee

terms = FeeTerms(management_rate=D("0.02"), performance_rate=D("0.20"))
print("one day of 2% on 100m, ACT/365:", round(management_fee(D(100_000_000), terms, date(2024, 1, 1), date(2024, 1, 2)), 2))
for kind in ("none", "hard", "soft"):
    t = FeeTerms(performance_rate=D("0.20"), hurdle_kind=kind, hurdle_rate=D("0.08"))
    level = hurdle_level(D(100), t, date(2024, 1, 1), date(2025, 1, 1))
    print(f"{kind:5} hurdle level {level}, fee on a value of 112 over HWM 100: {performance_fee(D(112), D(100), t, level)}")
```

```text
one day of 2% on 100m, ACT/365: 5479.45
none  hurdle level 100, fee on a value of 112 over HWM 100: 2.40
hard  hurdle level 108.0219178082191780821917808, fee on a value of 112 over HWM 100: 0.795616438356164383561643840
soft  hurdle level 108.0219178082191780821917808, fee on a value of 112 over HWM 100: 2.40
```

## Equalisation

Without equalisation a fund that charges every investor the same NAV-based fee over- or under-charges investors who join between crystallisation dates. There are two ways to fix it:

- **Series of shares**: one series per subscription date at the issue price; each series carries its own HWM; at a fee date a series is exchanged into the lead series at post-fee NAVs if both paid a fee. This is `method="series"`.
- **Equalisation**: one series; a credit or contingent redemption adjusts each investor's shares (`equalisation_shares`) or a cash deposit (`equalisation_factor`).

```
Equalisation share adjustment (peak P, gross value per share G, f = phi*max(0, G-P), NAV = G - f)
subscribe at G        shares = amount / G   (NAV + equalisation credit)
premium (G > P)       EC cap = phi * (G - P) * shares
deficit (G < P)       contingent redemption = phi * (min(G_end, P) - subscription G) * shares
fee date              EC applied = min(EC, f * shares) -> extra shares at post-fee NAV
                      CR -> shares redeemed at post-fee NAV
Trinity convention    EC cut by phi * shares * max(0, sub G - G); recaptured on recovery up to the cap
after a fee date      a tranche that keeps EC restates sub G = NAV + EC / (phi * shares), on its
                      share count after the EC shares: no fee while it recovers its own entry price
Crowe convention      EC never cut; the unapplied part is retained until the next HWM
redemption            premium: shares*NAV + EC * (redeemed/held); deficit: shares*NAV - CR
```

There is no single standard. The Crowe and Trinity conventions differ on whether the credit shrinks on declines, so pass `convention=` explicitly. The oracles in the tests are the worked examples of both documents.

## The administrator

`FundAdministrator(terms, method, convention=..., initial_price=..., dealing=..., fund_gate=..., investor_gate_fraction=..., lockup=..., notice_days=..., pass_through=..., crystallise_at_end=...)` runs a NAV calendar from gross returns and dated orders. `dealing` is `"daily"`, `"monthly"` or a collection of dates (the fund spec's `"quarterly"` is expanded to dates by the runner).

```python
from vietquant.fund.accounting import round_money
from vietquant.fund.administrator import FundAdministrator, Order

terms = FeeTerms(management_rate=D("0.02"), performance_rate=D("0.2"), crystallisation="annual")
dates = [date(2024, m, 28) for m in range(1, 13)]
rets = [0, 0.04, -0.02, 0.05, 0.01, -0.03, 0.06, 0.02, -0.01, 0.04, 0.03, 0.02]
orders = [
    Order("A", dates[0], "subscribe", amount=D(1_000_000)),
    Order("B", dates[3], "subscribe", amount=D(500_000)),
    Order("A", dates[8], "redeem", fraction=D("0.25")),
]
for method in ("series", "equalisation_shares"):
    run = FundAdministrator(terms, method, dealing="monthly", crystallise_at_end=True).run(dates, rets, orders)
    last = run.points[-1]
    print(method, round_money(last.nav), {k: round_money(v) for k, v in last.capital.items()})
    print("  fees:", {k: str(round_money(v)) for k, v in run.fees_by_kind().items()})
    print("  invariants below 1e-12:", max(run.invariants().values()) < D("1e-12"))
```

```text
series 1424877.47 {'A': Decimal('872554.60'), 'B': Decimal('552322.87')}
  fees: {'management': '25356.26', 'performance_accrual': '0.00', 'performance_redemption': '5376.18', 'performance_crystallised': '43719.33'}
  invariants below 1e-12: True
equalisation_shares 1424877.35 {'A': Decimal('872554.60'), 'B': Decimal('552322.76')}
  fees: {'management': '25356.26', 'performance_accrual': '-0.00', 'performance_redemption': '5376.18', 'performance_crystallised': '43719.44'}
  invariants below 1e-12: True
```

The two methods agree to within share-rounding dust: both charge each investor the fee on their own entry level, and differ only in the bookkeeping.

The run returns a `FundRun`: `points` (a `NavPoint` per valuation date with gross and net P&L, fees, flows, NAV, per-investor capital and per-investor postings), `transactions` (each order with its status: `filled`, `carried` or `refused`, cash, shares and a note), `fee_ledger`, `fees_by_kind()`, `statement(investor, start, end)` (an `InvestorStatement` capital account), `reconciliation_breaks(tolerance)` and `invariants()`.

### Investor statements come from postings

Every `NavPoint` posts, per investor, what happened on that date: gross P&L, management fee, expenses, retained lock-up income, subscriptions, redemptions paid, lock-up fees, the performance fee **booked** at a fee date (`perf_crystallised_by_investor`) and on redeemed shares (`perf_redemption_by_investor`), and the **hypothetical** accrued performance fee after the date's dealing (`fee_accrued_by_investor`). The booked fee of a fee date is the money the investor's tranches pay the manager (`SettlementLine.manager_fee`): the tranche fee, less an equalisation credit converted into shares, plus a contingent redemption or depreciation-deposit charge, plus the value of any share rounding. The accrued fee is what the holding would pay if crystallised now; it is not paid, and a later loss reverses it.

`statement(investor, start, end)` adds the postings of the window `(start, end]` to the opening capital:

```
performance_fee = performance_fee_booked + performance_fee_accrual   (accrual = change of the hypothetical accrued fee)
net_pnl         = gross_pnl + income - management_fee - expenses - performance_fee - redemption_fee
reconciliation_delta = closing - (opening + subscriptions - redemptions + net_pnl)
```

`opening` and `closing` are the capital valued tranche by tranche at `start` and `end`, so the delta is an independent check: a gross P&L allocated to the wrong investor, a fee moved between investors, or a corrupted opening or closing balance appears as a delta of that size and is never absorbed by the performance fee. `reconciliation_breaks(tolerance)` lists every date and investor whose valued capital misses the previous capital plus that date's postings; a corrupted stored balance breaks its own date and the next one (if any), so a window statement cannot hide it.

Read `performance_fee_booked` for fees the manager has received and `performance_fee_accrual` (with `accrued_performance_fee`, the level at `end`) for fees that are still hypothetical. A `NavPoint` built without the three per-investor fee fields (they default to empty, as in records made before they existed) reports its whole performance fee as `reconciliation_delta`, never as a booked fee.

A custom `EqualizationMethod` must fill `SettlementLine.manager_fee` and `Valuation.fee_accrued_by_investor`; without them its fees show up in `fee_postings` and `statements`.

### Invariants

`invariants()` returns the maximum absolute violation of five identities, in `Decimal`; they should be rounding dust (about 1e-20 on these sizes):

| Identity | Meaning |
|---|---|
| `capital_vs_nav` | investor capital sums to NAV |
| `pnl_identity` | gross P&L = net P&L + management fee + expenses + performance fee |
| `assets_vs_gav` | assets reconcile to gross asset value |
| `statements` | for every date and investor, valued capital = previous capital + that date's postings - change of the accrued fee (the largest `reconciliation_breaks` delta) |
| `fee_postings` | per-investor booked fees sum to the fees paid on each date, and per-investor accrued fees to the fund's accrued fee |

A violation larger than dust means a bug, not a rounding choice. The checks find wrong allocations and corrupted balances; they do not prove a fee formula right. That is what the oracles in [Validation](#validation) are for.

## Pitfalls

- An order is filled only up to whole shares: `shares * price` is accepted and the rest is not booked.
- The equalisation share and factor methods reject hurdles and "no HWM" (the published examples have neither). Use `method="series"` for those. `crystallise_on_redemption=False` is supported by `series` only.
- `day_count="monthly"` accepts month-end dates only (`ValueError` otherwise); `accrual_frequency="monthly"` needs at most one valuation date per calendar month. For daily valuation use daily accrual with `ACT/365`, `ACT/360` or `BUS/252`.
- Lock-ups run from the investor's most recent subscription (a top-up re-locks the holding); month-end to month-end counts whole months. Requests refused by a hard lock-up do not use fund-gate capacity. A soft lock-up fee is waived when nobody remains to receive it.
- The hurdle clock is cumulative from the date the HWM was last set; some funds restart it each year.
- Share rounding is per source: Crowe's 18.518 and Trinity's 0.018, 0.057, 0.034 truncate; the series roll-up 853.890 rounds half up. Each class has a `rounding` parameter. The value of the rounding is booked to the manager on the line of the investor whose shares were rounded (it can be negative), so an investor's booked fee differs from the partnership fee by at most one share quantum (0.001 share at the post-fee NAV) per conversion.
- A gate carries the unfilled part to the next dealing date. Between those dates the investor's holding still earns and pays fees. An `amount` order is carried as the unpaid currency amount; a `fraction` order as the same fraction of the remaining holding, so the carried part moves with the fund. Requests that together reach the holding (`fraction=1`, an amount above the holding, or an amount plus a fraction that add up to it) are one full redemption: under the fund gate it ends with nothing invested once the gate lets it through; under `investor_gate_fraction` each date pays that fraction of the *current* holding, so it shrinks geometrically and stays carried. A subscription by an investor whose fraction order is carried does not enlarge what is carried: the new money stays invested. `FundRun.carried` values what is still waiting after the last date in currency.

## Markets

The administrator is currency- and market-agnostic. Pass gross portfolio returns of a US equity, CME futures, G10 FX or crypto book (gross of fund-level fees, net of trading costs) or a gross index level. Use `BUS/252`, `ACT/360` or `ACT/365` as the fund document says; a crypto fund with 24/7 valuation uses `ACT/365` and daily accrual. For a Vietnam fund, take valuation dates from the HOSE calendar and dealing dates from `dealing_dates` with the HOSE holidays.

## Validation

| Oracle | Source | Expected |
|---|---|---|
| Daily management fee, 100m at 2 %, ACT/365 | arithmetic | 5,479.45 |
| One-year management plus performance fee | arithmetic | fee 3.6, NAV 114.4 |
| HWM path | arithmetic | 116, 104.4, 119.248 |
| Equalisation table 2 | Crowe Horwath (2017) | fees 2000/2000/0/2000, EC +1000/+4000/-2000, shares 9.259, 18.518 |
| Deficit and premium tables, series roll-up | Trinity Fund Administration, *Equalisation* v1.0 | 923.466 and 853.890 |

Cross-checks in `tests/test_fund_accounting.py`, `test_fund_equalization.py`, `test_fund_administrator.py`: a 12-month HWM path against an independent `Fraction` recomputation (all three performance methods, GAV and NAV bases, monthly and quarterly crystallisation); the total performance fee against the partnership benchmark `phi * sum(max(0, GAV_end / GAV_entry - 1) * amount)`; the five invariants on seeded multi-investor years; and causality (later returns and orders do not change earlier NAVs).

Statement checks (the reviewer's probe J and its extensions):

| Case | Expected |
|---|---|
| 10,000 of gross P&L posted to the wrong investor on one date | `statements` = 10,000, that investor's `reconciliation_delta` = -10,000, performance fee unchanged |
| Opening capital of a window corrupted by 10,000 | `reconciliation_delta` = -10,000, fee and net P&L unchanged; breaks on that date and the next one |
| Closing capital corrupted by 10,000 | `reconciliation_delta` = +10,000, fee unchanged |
| 10,000 of booked fee moved between two investors | `fee_postings` still dust, `statements` = 10,000 for both |
| Quarterly HWM path with a loss before the fee date | accrual of 31,000 is hypothetical and reverses; booked fee only at crystallisation (`Fraction` oracle) |
| Entrants at, below and above the HWM (all methods and conventions) | each investor's booked fee is `phi` times its own gain to within one share quantum |
| Entrant above the HWM, a year below its entry, then recovery (reviewer case A4c) | that investor books nothing in year one (up to one share quantum of equalisation rounding) and `phi` times its gain over its own entry in year two |
| Partial exits by fraction and by amount | the fee is booked on the redeemed shares only, the rest at the fee date, within one share quantum |

Run `uv run --locked --no-sync pytest -q tests/test_fund_accounting.py tests/test_fund_equalization.py tests/test_fund_administrator.py tests/test_fund_terms.py` to repeat them.

## References

- Crowe Horwath First Trust Fund Services (2017), *Equalisation Accounting*.
- Trinity Fund Administration Ltd, *Equalisation*, version 1.0.
- McDonnell, T. (2003), *Performance Fee Equalisation*, AIMA Journal (concept background).

See also: [hedge fund overview](hedge-fund.md), [fund platform](fund-platform.md), [tutorial 30](tutorials/30-global-hedge-fund.md).
