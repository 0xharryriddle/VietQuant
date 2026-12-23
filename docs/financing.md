# Financing, margin and settlement

The bar engine can book the cash flows that make a leveraged or Vietnamese account differ from a frictionless one: interest on the margin loan, borrow fees, perpetual funding, T+n cash settlement with an optional advance, margin calls with forced liquidation, deposits and withdrawals, futures variation margin and expiry, rights issues, foreign-ownership room and stock-status regimes. Everything is opt-in: with none of the options below a run is bit-identical to the plain engine. All money is exact `Decimal`.

Rates, fees and thresholds are **user inputs, not claims about a broker**. Where the source of a Vietnamese rule is not public in primary form it is marked as not verified and stays configurable.

The Python blocks on this page share one setup (the first block) and run top to bottom.

```python
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import ZeroCost
from vietquant.backtest.financing import CashSettlement, Financing, FundingSchedule, RateSeries
from vietquant.backtest.margin import MarginPolicy
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.markets import get_market


def day_ns(day):
    return to_ns(datetime.combine(day, time(0), tzinfo=UTC))


def bars(symbol, closes, start=date(2026, 1, 5), step_days=1):
    """Daily bars; each open is the previous close, so a market order fills at the last close."""
    out, previous = [], D(closes[0])
    for i, close in enumerate(map(D, closes)):
        ts = day_ns(start + timedelta(days=i * step_days))
        out.append(Bar(symbol, ts, previous, max(previous, close), min(previous, close), close, D(10**9)))
        previous = close
    return out


class Plan(Strategy):
    """Run ``{bar index: callable(ctx)}`` once each."""

    name = "plan"

    def __init__(self, plan):
        super().__init__()
        self.plan, self.i = plan, -1

    def on_start(self, ctx):
        self.i = -1

    def on_bar(self, ctx):
        self.i += 1
        if self.i in self.plan:
            self.plan[self.i](ctx)


def run(data, plan, instruments, **config):
    config.setdefault("initial_cash", D(100_000))
    return run_backtest(MarketData.from_bars(data), instruments, Plan(plan), BacktestConfig(**config))


AAA = {"AAA": Instrument("AAA", tick_size=D("0.000001"))}
```

## Interest, borrow and funding

`BacktestConfig.financing` takes a `Financing`:

| Field | Meaning |
|---|---|
| `margin_apr` | Annual rate charged on negative cash (the margin loan). |
| `cash_apr` | Annual rate paid on positive cash. |
| `day_count` | 365 (default) or 360. |
| `borrow`, `default_borrow` | Annual fee on the market value of each short position, per symbol or for the rest. |
| `locate` | Shares available to borrow per symbol; a sale that leaves a larger short is rejected (`no borrow available ...`). Symbols not listed are unconstrained. |
| `funding` | `{symbol: FundingSchedule}` for perpetual contracts. |

A rate is a number or a `RateSeries({date: rate})`, a step function: the value of the latest point on or before the day (the first point's predecessor uses `default`).

Interest accrues **per calendar day**, weekends and holidays included, and is booked when the date rolls, before that day's orders: for a gap of `k` calendar days it is `amount * rate(previous date) * k / day_count` on the balance at the end of the previous bar. Cash interest is `cash * cash_apr * k / day_count`; a borrow fee is `|market value| * borrow_rate * k / day_count` with the previous marks. Interest compounds because each charge lands in cash. Every flow is a record in `result.ledger` (kinds `margin_interest`, `cash_interest`, `borrow_fee`, `funding`, `advance_fee`, `liquidation_fee`, `variation`, `deposit`, `withdrawal`) and part of `Portfolio.financing`.

```python
weekly = bars("AAA", [100] * 4, step_days=7)
result = run(
    weekly,
    {0: lambda ctx: ctx.order("AAA", D(1500))},  # 150,000 notional on 100,000: debt 50,000
    AAA,
    max_leverage=D(2),
    financing=Financing(margin_apr=RateSeries(D("0.12"))),
)
first = D(50_000) * D("0.12") * 7 / 365
assert result.ledger[0].amount == -first          # D * apr * days / 365, exactly
assert result.cash[2] == D(-50_000) - first
```

**Funding** (`FundingSchedule(rate, rates, interval_hours=8)`): every `interval_hours` counted from 00:00 UTC, a position carried into the bar pays `-quantity * mark * multiplier * rate` (longs pay a positive rate, shorts receive it; a negative rate reverses the flow). `rates` overrides the rate at exact timestamps (ns). The quantity is the position at the start of the bar (a fill made inside the bar is not charged for settlements before it) and the mark is the bar's close when the settlement coincides with the bar close, else the previous mark.

```python
stamps = [day_ns(date(2026, 1, 5)) + k * 8 * 3_600_000_000_000 for k in range(5)]
perp = [Bar("AAA", t, D(100), D(100), D(100), D(100), D(10**9)) for t in stamps]
result = run(
    perp,
    {0: lambda ctx: ctx.order("AAA", D(10))},
    AAA,
    financing=Financing(funding={"AAA": FundingSchedule(rate=D("0.0001"))}),
)
assert [e.amount for e in result.ledger if e.kind == "funding"] == [D(-1000) * D("0.0001")] * 3
```

Limits: no inverse-contract PnL, no rebate on short proceeds, no cross-currency financing. Borrow availability is a static schedule, not a live locate.

## T+n cash settlement

With `financing={"cash_settlement": true}` in JSON or `BacktestConfig(cash_settlement=CashSettlement(...))`, the proceeds of a sale of a cash product are **unsettled** until `calendar.add_trading_days(trade date, days)` when `days` is set, else until the venue's settlement date for the trade date (`vietquant.markets.vn_history.share_release`): the rules' `settlement_days` (2 for HOSE), except that sales of 2022-08-25 and 2022-08-26 on HOSE settle T+2 under the VSD cut-over although the T+3 version was in force. A buy must be funded by settled cash (`cash - unsettled`, plus the borrowing allowance `(max_leverage / margin.initial - 1) * equity` if leverage is allowed, with equity excluding dividends not paid yet); otherwise it is rejected with `insufficient settled cash (T+2 sale proceeds are not yet available)`. The default is **off**: sale proceeds are usable at once, as before. [Brokers differ: many let proceeds buy immediately; this is a conservative opt-in; the broker behaviour is not verified against the source.] `result.unsettled` is the unsettled amount at each bar.

`advance_fee_apr` turns on a cash advance: when a buy lacks settled cash the engine draws unsettled proceeds, earliest due first. Advancing `d` of a lot that settles in `k` calendar days costs `d * f` with `f = advance_fee_apr * k / day_count`, and yields `d * (1 - f)` of usable cash, so a buy needing `N` draws `d = N / (1 - f)` and pays the fee `d * f` (booked as `advance_fee`). A buy larger than the unsettled proceeds can fund net of fee is rejected (`... even with a cash advance`).

```python
hose = get_market("vn.hose")
days = list(hose.calendar.trading_days(date(2026, 3, 2), date(2026, 3, 13)))
flat = lambda s: [Bar(s, day_ns(d), D(20_000), D(20_000), D(20_000), D(20_000), D(10**9)) for d in days]
instruments = {s: Instrument(s, currency="VND", tick_size=D(10), lot_size=D(100)) for s in ("AAA", "BBB")}

def rotate(ctx):                       # sell AAA, buy BBB with the proceeds
    ctx.order("AAA", D(-1000))
    ctx.order("BBB", D(900))

plan = {0: lambda ctx: ctx.order("AAA", D(1000)), 3: rotate}
common = dict(initial_cash=D(20_000_000), base_currency="VND", cost=ZeroCost(),
              markets={"AAA": hose, "BBB": hose})

refused = run(flat("AAA") + flat("BBB"), plan, instruments, cash_settlement=CashSettlement(), **common)
assert refused.orders[2].reason.startswith("insufficient settled cash")

advance = run(flat("AAA") + flat("BBB"), plan, instruments,
              cash_settlement=CashSettlement(advance_fee_apr=D("0.12")), **common)
f = D("0.12") * 4 / 365                 # the Mar 6 sale settles Tue Mar 10: 4 calendar days
fee = D(900) * 20_000 / (1 - f) * f
assert advance.ledger[0].amount == -fee
```

Limits: sale proceeds, [dividend payment dates](#dividend-payment-dates) and rights payments are modelled, nothing else; proceeds settle at the start of the settlement date (no time of day for cash); the advance is automatic, not a strategy decision.

## Dividend payment dates

A cash dividend is earned on its ex-date by the holding at the previous close, per share, so times the contract multiplier for each unit held, net of `dividend_tax` (a short owes it gross). Give it a `payment_date` (`CorporateAction(..., payment_date=...)`, or the CSV / JSON field `payment_date`, on or after the ex-date) and the amount is a **receivable** from the ex-date to that date: equity includes it (`Portfolio.dividends_receivable`), so the ex-date price drop changes no wealth, but it is not cash. It earns no cash interest, it is not settled cash under `cash_settlement`, and the leverage limit and the borrowing allowance leave it out, so no buy is funded by it before it is paid. On the payment date it becomes cash. With `reinvest_dividends`, a long position still held then buys `amount / (mark * multiplier)` units at the symbol's last close known at the start of that date (rescaled by that date's ex-dates), without fee or order; nothing after it is used.

Without `payment_date` the engine keeps its original assumption: the dividend is credited as cash on the ex-date, and `reinvest_dividends` buys at the ex-date reference price. The issuer announces the payment date and it may be well after the ex-date, so this overstates the cash available meanwhile. With `cash_settlement` on, each such dividend adds a warning that says so. A payment date after the last bar leaves the receivable in the final equity.

## Margin model and margin calls

`BacktestConfig(margin=MarginPolicy(...))` (JSON key `margin`):

| Field | Default | Meaning |
|---|---|---|
| `initial` | 1 | Initial margin fraction of notional for equities and other products without a rule margin. A fill that enlarges a position is rejected (`leverage limit exceeded`) if `sum(initial_i * V_i) > max_leverage * equity`. |
| `maintenance` | 0.3 | Maintenance fraction for the same symbols. |
| `futures_maintenance_ratio` | 1 | Symbols whose rules carry `margin` (VN30F) use `rules.margin` as initial and `rules.margin * ratio` as maintenance. With 1 the call is at 100% collateral usage (VSDC `margin_status`; the boundary semantics are not verified against the source). |
| `warn` | 0.1 | Warning when `equity <= (1 + warn) * MR`. |
| `buffer` | 0.1 | Liquidation restores `equity >= (1 + buffer) * MR`. |
| `order` | `largest_loss` | `largest_loss`, `largest_position` or `pro_rata`. |
| `liquidation_fee_rate` | 0 | Extra fee on the forced notional (`liquidation_fee` entry). |

With `V_i = |quantity_i| * mark_i * multiplier_i`, `MR = sum(maintenance_i * V_i)`: the account is in **call** when `equity <= MR` and in **warning** when `equity <= (1 + warn) * MR`. For a long position of `q` shares financed by a loan `L` the call fires at the first mark where `(q p - L) / (q p) <= m`, that is `p* = L / (q (1 - m))`.

At every bar close (after marking) the engine checks the account. In warning it calls the strategy's optional `on_margin_warning(ctx)`. In call it plans the liquidation, calls the optional `on_margin_call(ctx, requests)` (return the list of `MarginRequest(symbol, side, quantity)` to send, or `None` to accept the plan; an empty list sends nothing and is recorded as `unmet`) and submits market orders tagged `margin_call` that run **before** every other order of the next bar. They are ordinary reduce-only orders: VN price bands, floor/ceiling locks, T+2 sellability and lots all apply. A forced sale therefore sells the shares that are settled at once and waits for the rest, and the check repeats every bar (quantities already being closed are not requested twice). Quantities round up to the lot size, never above the position. For one long position and a liquidation fee rate `f` the plan sells `ceil(((1 + buffer) * m * p * q - E) / (p * ((1 + buffer) * m - f)))` shares, because the fee is paid out of the same equity; with `f = 0` this is `ceil(q - E / ((1 + buffer) * m * p))`. When the fee is at least what closing a share frees, part of a position cannot end the call and the plan closes all of it. With `buffer = 0` the plan goes past the requirement, by one more lot when the exact quantity is a whole number of lots, because equity equal to it is still a call. `result.margin_events` records `warning`, `call`, `liquidation` and `unmet`.

**Ruin.** Without `margin`, equity at or below zero cancels open orders and stops the run (unchanged). With `margin`, the engine instead liquidates every position, makes no further strategy decisions, and halts only once the book is flat with equity still not positive.

```python
class Levered(Strategy):
    name = "levered"

    def __init__(self):
        super().__init__()
        self.n = 0

    def on_start(self, ctx):
        self.n = 0

    def on_bar(self, ctx):
        self.n += 1
        if self.n == 1:
            ctx.order("AAA", D(2000))   # 200,000 on 100,000 of equity: loan L = 100,000

policy = MarginPolicy(initial=D("0.5"), maintenance=D("0.3"), warn=D("0.1"), buffer=D("0.1"))
decline = bars("AAA", [100, 100, 80, 75, 74, 72, 70, 70, 70])
result = run_backtest(MarketData.from_bars(decline), AAA, Levered(),
                      BacktestConfig(initial_cash=D(100_000), margin=policy))
p_star = D(100_000) / (D(2000) * D("0.7"))      # 71.43
call = next(e for e in result.margin_events if e.kind == "call")
assert result.timestamps.index(call.ts_ns) == 6  # the first close at or below p*: 70
forced = [o for o in result.orders if o.order.tag == "margin_call"]
assert forced[0].filled_quantity == 269           # ceil(2000 - 40000 / (1.1 * 0.3 * 70))
```

Limits: broker margin lists, per-symbol ratios and force-sell thresholds are data you supply (the defaults are not verified against the source); the check uses closing marks (no intrabar excursions); fills happen at the next bar, so a gap can leave equity below the target; no cross-margin netting of hedged positions.

## Deposits, withdrawals and initial positions

`cash_flows={date: amount}` deposits (positive) or withdraws cash at the end of the first bar dated on or after the date, after that bar's P&L. `result.flows` has the net flow per bar, and `result.returns()` gives **time-weighted** returns through `vietquant.analytics.twr_returns`: `r_i = (v_i - f_i) / v_{i-1} - 1`, so a flow is never performance. The lab summary, dashboard payload and sweeps use the time-weighted curve when flows exist. `initial_positions={symbol: (quantity, cost)}` starts the run holding shares at their cost (settled, marked at cost until the first bar); cash is `initial_cash` as given. Each seed is recorded in `result.position_events` (kind `seed`, at the first bar, at its cost), so its sale closes a trade opened at that cost in the trades table and the summary's trading statistics.

```python
data = bars("AAA", [100, 100, 110, 121, 121])
plan = {0: lambda ctx: ctx.order("AAA", D(500))}
base = run(data, plan, AAA)
deposit = run(data, plan, AAA, cash_flows={date(2026, 1, 8): D(50_000)})
assert deposit.equity[3] - base.equity[3] == D(50_000)
assert abs(deposit.returns()[2] - base.returns()[2]) < 1e-15   # the deposit bar earns what it earned
```

Limits: no automatic `init_cash="auto"`; a withdrawal larger than cash simply makes cash negative (and the margin loan starts accruing).

## Futures lifecycle

`BacktestConfig(futures=FuturesConfig(...))` (JSON key `futures`) applies to the symbols whose rules carry `margin` (or `FuturesConfig.symbols`). The ledger changes from "pay the notional" to the exchange's way: a fill moves no notional cash, realized P&L goes to cash, equity is `cash + unrealized`.

* **Daily variation.** At the last bar of each date the position is marked to the settlement price (the close, or `settle_prices[symbol][date]`): the variation `quantity * (settle - average) * multiplier` is credited to cash (record `variation`) and the average price resets to the settlement price. Equity does not change; the variations of a position held to expiry sum to `(final settlement - entry) * quantity * multiplier`.
* **Expiry.** On the contract's last trading day (`expiries[symbol]`, else parsed from a `VN30F` code with `vn30f_expiry`; `auto_expiry=False` disables parsing) the day's settlement is the final settlement price: `final_prices[symbol]`, else the VSDC computation on `index_ticks` for that day (`markets.vn30f.final_settlement_price`), else the last close. Working orders are cancelled, the position closes by a synthetic fill at that price with the tag `expiry`, and later orders are rejected (`contract expired on <date>`). The expiry close pays no commission or per-contract fee. When the venue fee schedule is in use (no `cost` / JSON `costs`), a `vn.vn30f` contract pays the derivative income tax on it, 0.1% of the notional times the initial margin / 2 (0.85 bps at 17%): one contract closed at 1,800 pays 1,800 x 100,000 x 0.000085 = 15,300 VND, as the fill's `fee`. Other venues charge nothing at expiry. Under `oms="hedging"` each leg closes by its own fill (the long leg first), so 3 long and 1 short contracts pay the tax on all 4 (45,900 + 15,300 VND).
* **Contracts left open.** A contract still held at the end of the run whose bars ended earlier (no expiry known, or one after its last bar) was never settled; the run warns (`<symbol>: futures position <q> was never settled: its last bar is from <date>, ...`) and marks it at its last close. Give `expiries` and `final_prices` for such contracts.
* **Position limit.** `investor_type` (`individual`, `institution`, `professional`) applies `markets.vn30f.check_position_limit` to each futures symbol's net position (the limit is a strict bound).
* **Rolls.** `roll=(RollSpec(day, from_symbol, to_symbol), ...)`, or `roll_specs(continuous_series(...))` from `vietquant.data.continuous`. On the last bar before `day` the engine sends a market order closing the old contract and one opening the same signed quantity in the new one, both tagged `roll` and filled at the next bar like any order (the close runs first).

```python
from vietquant.backtest.futures_lifecycle import FuturesConfig

fut = get_market("vn.vn30f")
fdays = list(fut.calendar.trading_days(date(2026, 3, 9), date(2026, 3, 20)))
closes = [1800, 1805, 1810, 1795, 1800, 1820, 1815, 1825, 1830, 1830]
contract = "VN30F2603"                                   # last trading day: Thu 2026-03-19
series = bars(contract, closes, start=fdays[0])
series = [Bar(contract, day_ns(d), b.open, b.high, b.low, b.close, b.volume) for d, b in zip(fdays, series)]
result = run(
    series,
    {0: lambda ctx: ctx.order(contract, D(10))},
    {contract: Instrument(contract, currency="VND", tick_size=D("0.1"), multiplier=D(100_000))},
    initial_cash=D(10**12), base_currency="VND", cost=ZeroCost(), markets={contract: fut},
    futures=FuturesConfig(final_prices={contract: D("1828.0")}),
)
total = sum(e.amount for e in result.ledger if e.kind == "variation")
assert total == (D("1828.0") - D(1800)) * 10 * 100_000
assert result.fills[-1].price == D("1828.0") and result.final_positions == ()
```

Limits: the expiry close pays only the VN30F income tax (no exchange or clearing fee); positions are not netted across contract months for the limit; the roll quantity is the position when the roll is sent; no delivery or physical settlement; intraday variation margin calls are not modelled (see the margin model for the daily check).

## Rights issues

A `rights` corporate action (`value` new shares per held share, `price` subscription price) no longer raises. On the ex-date the price reference drops to the theoretical ex-rights price `TERP = (P + value * price) / (1 + value)` (as in `adjust_bars`), and a long holder is entitled to `floor(quantity * value)` new shares (shorts and fractions get nothing). The policy, from the action's `policy` or `BacktestConfig.rights_policy` (default `subscribe`):

* `subscribe`: on `payment_date` (default the ex-date) the engine pays `price` per new share, adds the shares at that cost, and locks them until `listing_date`. Without leverage, cash only covers whole affordable shares and the rest lapses (a warning says so).
* `sell`: on `payment_date` the entitlement is sold at its theoretical value `shares * max(mark - price, 0)`.
* `lapse`: nothing happens; the holder bears the price drop.

Between the ex-date and a later `payment_date` the entitlement is on the books at that theoretical value, so equity is continuous. `record_date` is informational: the holding at the close before the ex-date decides. At the ex-date with the price at TERP, equity is unchanged under `subscribe` and `sell`. The total-return identity against `adjust_bars`: after the ex-date the P&L of the subscribed position equals `value at ex * (adjusted close_end / adjusted close_ex - 1)`, that is `N (1 + v) (P_end - TERP)`.

```python
from vietquant.data.corporate import ActionType, CorporateAction

ex = date(2026, 1, 8)
action = CorporateAction("XYZ", ex, ActionType.RIGHTS, D("0.25"), D(80), policy="subscribe")
raw = [Bar("XYZ", day_ns(date(2026, 1, 5) + timedelta(days=i)), D(c), D(c) + 1, D(c) - 1, D(c), D(1000))
       for i, c in enumerate([100, 100, 100, 96, 99, 102])]            # TERP = 96
result = run(raw, {0: lambda ctx: ctx.order("XYZ", D(1000))},
             {"XYZ": Instrument("XYZ", tick_size=D("1e-18"))},
             initial_cash=D(1_000_000), corporate_actions=(action,))
assert result.final_positions[0].quantity == 1250
assert result.equity[3] == result.equity[2]                        # flat at the ex-date
assert result.equity[-1] - result.equity[3] == 1250 * (102 - 96)
```

Limits: ex-rights price bands differ from ordinary bands by rule and are not modelled (the normal band applies to the TERP reference); rights are not tradable securities (no RXXX board), `sell` uses the theoretical value; stock-dividend tax, the 90-day listing delay and transfer taxes are not applied (set `listing_date` yourself); shorts neither receive nor owe rights.

## Foreign room and stock status

`BacktestConfig(foreign=ForeignAccount({symbol: room}))` (JSON `foreign.rooms`) makes the account a foreign investor. Each symbol has a `vietquant.data.fol.RoomLedger` with the KRX rules: the room is taken when a buy order is first accepted by a bar, returned when the order ends unfilled (cancel, expiry, rejection), and released when a sale settles, on the sale's settlement date (the same date as its proceeds under [T+n cash settlement](#tn-cash-settlement) without `days`). A buy is rejected exactly when its quantity exceeds the room (`foreign room 400 is below the quantity 500`). Quantities must be whole shares. The room is the starting room only; it does not follow other investors' trades (use the data in `vietquant.data.fol` for the market-wide series).

`BacktestConfig(statuses=StatusTimeline(...))` (JSON `statuses`) applies the stock-status timeline of `vietquant.markets.vn_status` per date: a `SUSPENDED` symbol does not trade (orders wait; a bar printed on a suspended day never becomes a reference price), and a `RESTRICTED` or `CONTROL_RESTRICTED` HOSE symbol trades under the periodic-auction rules (`order_types` LO / ATO / ATC, no odd lots; on intraday bars limit orders match in the call-auction phases). Orders are validated against the rules in force on the day they are created. Normal, warning and control statuses leave the rules unchanged.

```python
from vietquant.backtest.account import ForeignAccount
from vietquant.markets.vn_status import Status, StatusSpell, StatusTimeline

one = Instrument("AAA", currency="VND", tick_size=D(10), lot_size=D(100))

def three(ctx):
    for qty in (600, 500, 400):        # room 1000: ok, 500 > 400 left is rejected, then 400 fits
        ctx.order("AAA", D(qty))

result = run(flat("AAA"), {0: three}, {"AAA": one}, initial_cash=D(500_000_000),
             base_currency="VND", cost=ZeroCost(), markets={"AAA": hose},
             foreign=ForeignAccount({"AAA": 1000}))
assert [o.status.value for o in result.orders] == ["filled", "rejected", "filled"]

pause = StatusTimeline([StatusSpell("AAA", days[2], days[4], Status.SUSPENDED)])
result = run(flat("AAA"), {1: lambda ctx: ctx.order("AAA", D(100))}, {"AAA": one},
             initial_cash=D(500_000_000), base_currency="VND", cost=ZeroCost(),
             markets={"AAA": hose}, statuses=pause)
assert result.fills[0].ts_ns == day_ns(days[4])                    # first day it trades again
```

Limits: no FOL cap table (limits come from the starting room you give); negotiated trades do not move the room; restricted-stock auctions are modelled by order-type rules and call phases, not by a periodic uncross of the whole book.

## Runtime ledger parity

`vietquant.runtime.accounting.Accounting` applies the same rules to a live or replayed account: `accrue_financing(financing, last_day, today, ts)`, `settle_funding(instrument, rate, ts)`, `advance_cash(instrument, need, apr, now_ns)` (same fee equation; booked to `financing_net` / `advance_fees`), `margin_status(policy)` and `liquidation_requests(policy)`. Unsettled proceeds are held by the shared `SettlementLedger`. The tests replay the bar engine's own fills through `Accounting` and compare cash, unsettled cash, margin state and forced quantities. The runtime does not call these automatically: a node or strategy decides when to accrue and when to act on a margin status.

```python
from vietquant.runtime.accounting import Accounting

ledger = Accounting(D(1_000_000), "VND", lambda instrument: hose)
ledger.cash = D(-100_000)                                          # a margin loan
ledger.accrue_financing(Financing(margin_apr=RateSeries(D("0.12"))), date(2026, 3, 2), date(2026, 3, 9), 0)
assert ledger.cash == D(-100_000) - D(100_000) * D("0.12") * 7 / 365
```

## Result fields

`BacktestResult.flows`, `unsettled`, `ledger` and `margin_events` are empty unless the matching option is on; `to_dict()` adds the keys `flows`, `unsettled`, `ledger` and `margin_events` only when they are not empty. The portfolio invariant becomes `equity == initial_equity + realized + unrealized - fees + dividends + rights_income + financing + flows` (see `vietquant.backtest.portfolio`).
