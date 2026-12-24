---
description: "Emulate protective stops and brackets on HOSE under T+2 and price bands: gap-through fills, intrabar policies and the lab exits block."
---

# Tutorial 21: Protective stops and brackets on HOSE

HOSE has no exchange-resident stop order, shares you buy cannot be sold until T+2, and every price must sit inside a ±7% daily band. A stop that ignores these facts reports exits that no broker could give you. This tutorial builds a bracket (entry, stop, target) in the bar engine and reads what the engine does with it under those rules. Then it wraps a whole lab strategy in an `exits` block.

**Prerequisites:** [Tutorial 1](01-first-backtest.md) and [Tutorial 9](09-vietnamese-market.md). About 20 minutes. All data is synthetic. Run every command from the repository root; the files live in `examples/orders/`.

## 1. A bracket on a ruled symbol

`examples/orders/hose_bracket.py` builds a few hand-written HOSE daily bars (prices in VND, lot 100) and a strategy that buys 1,000 shares once, with a 5% stop and a 6% target:

```python
class Protected(vq.Strategy):
    name = "protected"

    def on_bar(self, ctx):
        ...
        price = ctx.price("AAA")
        self.ids = ctx.bracket(
            "AAA", D(1000), stop=price * D("0.95"), target=price * D("1.06"), **self.kwargs
        )
```

`ctx.bracket` places a market entry and two reduce-only exits that are held until the entry fills. The symbol follows the `vn.hose` rulebook through `BacktestConfig(markets={"AAA": get_rulebook("vn.hose")})`. That switches on lot size, the tick ladder, the band, T+2 settlement and the venue's order types.

## 2. Stop touched one day after the entry

Bars (open, high, low, close), the entry fills at the open of the second bar `T`:

| day | open | high | low | close | what happens |
|---|---:|---:|---:|---:|---|
| Mon 03-03 | 25,000 | 25,000 | 25,000 | 25,000 | strategy decides, bracket is created |
| Tue 03-04 (T) | 25,000 | 25,200 | 24,800 | 25,100 | entry fills at 25,000 |
| Wed 03-05 (T+1) | 25,000 | 25,100 | 23,700 | 24,000 | low touches the 23,750 stop |
| Thu 03-06 (T+2) | 24,000 | 24,100 | 23,800 | 23,900 | shares sellable |

```bash
python examples/orders/hose_bracket.py
```

```text
A. stop touched on the first day after the entry (T+1)
  Tue 03-04  buy   1000 @ 25000
  Thu 03-06  sell  1000 @ 24000
  warning: 2 exit/conditional order(s) waited for settlement before they could sell
 life of the stop (order 2)
  submitted
  emulated  held client-side: vn.hose has no native stop order
  held      waiting for parent 1 to fill
  released  parent 1 filled 1000: sized to 1000
  triggered trigger 23750: level touched, 23750
  released  released as market
  filled
…
```

(The script prints the output of all sections; the rest is below.) Read the life of the stop:
- **emulated:** HOSE does not list `STOP` in its order types, so the engine keeps the stop on its own side. That is what a broker's conditional order does for you. Switch it off with `BacktestConfig(emulate_conditional=False)` and the stop of this bracket is rejected with `order type 'STOP' is not supported by vn.hose` (checked on this script).
- **triggered on T+1, filled on T+2:** the low of Wednesday crossed 23,750, but the shares bought on Tuesday are not sellable until Thursday afternoon. The sell stays pending (it is not rejected) and fills as a market order at Thursday's open, 24,000: 250 VND below the stop. Daily bars only carry the date, so the whole of Thursday counts as sellable; on intraday bars the sell would wait for the afternoon session, which opens at 13:00. The warning counts the exits that met unsettled shares.
- The target (order 3) is cancelled because its sibling filled: the exits are an OUO group.

## 3. A gap through the stop

```text
B. gap through the stop
  Tue 03-04  buy   1000 @ 25000
  Fri 03-07  sell  1000 @ 23600
  warning: 1 exit/conditional order(s) waited for settlement before they could sell
```

Friday opens at 23,600, already below the 23,750 stop. The gap rule fills a triggered market-type exit at the open when the open is beyond the trigger, so you get 23,600 and not 23,750. A stop is not a price guarantee. On HOSE the daily floor (here 23,350, 7% below the 25,100 close) is the worst gap a single day can produce, and a floor-locked bar fills no sells at all: the order waits.

## 4. A bar that touches both exits

Bar data cannot tell whether the high or the low came first. `execution.intrabar` (here `BacktestConfig(intrabar=...)`) decides, for linked exits only. Friday's bar here is `open 25,100, high 26,600, low 23,700`: it reaches both the 26,500 target and the 23,750 stop.

```text
C. one bar touches both exits
 intrabar=pessimistic
  Tue 03-04  buy   1000 @ 25000
  Fri 03-07  sell  1000 @ 23750
 intrabar=ohlc
  Tue 03-04  buy   1000 @ 25000
  Fri 03-07  sell  1000 @ 26500
 intrabar=olhc
  Tue 03-04  buy   1000 @ 25000
  Fri 03-07  sell  1000 @ 23750
 intrabar=nearest
  Tue 03-04  buy   1000 @ 25000
  Fri 03-07  sell  1000 @ 23750
```

(The script also prints a settlement warning after each line pair; omitted here.)

| policy | rule | result here |
|---|---|---|
| `pessimistic` (default) | the stop acts first unless the open already crossed the target | 23,750 |
| `ohlc` | walk open, high, low, close | target 26,500 |
| `olhc` | walk open, low, high, close | stop 23,750 |
| `nearest` | visit the extreme nearer to the open first (low is 1,400 away, high 1,500) | stop 23,750 |

A 750 VND difference per share from one assumption. Treat `pessimistic` as the honest default, and give the engine finer bars (`execution.detail`, [orders guide](../orders.md#intrabar-detail)) when you can.

## 5. The `exits` block on a whole strategy

You do not need a custom strategy to protect one. `exits` wraps any lab strategy. Look at `examples/orders/hose_exits.json`:

```json
{
  "title": "SMA crossover with protective exits on synthetic HOSE stocks",
  "data": {"csv": "../lab/vn_hose_bars.csv"},
  "market": "vn.hose",
  "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 30}},
  "account": {"initial_cash": "1000000000"},
  "execution": {"intrabar": "pessimistic", "emulate_conditional": true},
  "exits": {"stop_loss_pct": "0.05", "take_profit_pct": "0.06", "time_stop_bars": 40}
}
```

`examples/orders/hose_baseline.json` is the same config without `exits`. Both use the bundled synthetic HOSE bars from [Tutorial 9](09-vietnamese-market.md). Run both:

```bash
vietquant lab backtest examples/orders/hose_baseline.json > baseline.json
vietquant lab backtest examples/orders/hose_exits.json > exits.json
```

Selected numbers from the two summaries:

| run | total return | Sharpe | max drawdown | trades | win rate | fees (VND) |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.1668 | 1.291 | -0.0655 | 7 | 0.43 | 10,015,853 |
| `exits` (5% stop, 6% target, 40-bar time stop) | 0.0222 | 0.380 | -0.0639 | 12 | 0.50 | 15,208,006 |

On this series the exits cut winners short and add trades (and fees) without reducing drawdown much. That is a finding about this synthetic path, not about stops in general; the point is that it is now a measured number. Now read the `warnings` of `exits.json`:

```bash
python -c "import json; print(*json.load(open('exits.json'))['warnings'], sep='\n')"
```

```text
Simulated results on caller-supplied or synthetic data; not evidence of tradable performance, venue rules or execution quality.
1 order(s) rejected: price 17000 is outside the daily band [14300, 16400]
1 order(s) rejected: price 21800 is outside the daily band [18850, 21650]
1 order(s) rejected: price 26350 is outside the daily band [22700, 26100]
1 order(s) rejected: short selling not allowed on vn.hose
1 order(s) rejected: trigger price 16150 is outside the daily band [16450, 18850]
1 order(s) rejected: trigger price 7190 is outside the daily band [7290, 8370]
10 exit/conditional order(s) waited for settlement before they could sell
No dated universe supplied. Check membership and delistings for survivorship bias.
No slippage model. Fill prices do not include a slippage adjustment.
```

The first line and the last two are general: the results are simulated, there is no dated universe and there is no slippage model. The others are about the exits:

- **`price ... outside the daily band`:** a take-profit limit is checked against the band of the first day it can trade. In the first rejection the target (17,000) is above the ceiling (16,400) of the first day it could trade, because the stock fell after the entry. The order is rejected and the position keeps only its other exits.
- **`trigger price 16150 is outside the daily band [16450, 18850]`:** the stock gapped down so far that the stop is below the day's floor. The stop is rejected and **the position has no protection**. Real brokers behave the same way: a stop below the floor can never trigger. Check these lines on every run.
- **short selling not allowed:** the strategy's own signal sold 20,000 shares that an exit had already sold. The signal and the exits both try to close the position, and the second sell would go short, which HOSE forbids. `exits` wraps the strategy; it does not tell the strategy that the position is gone.
- **waited for settlement:** ten exits met shares that were not yet sellable.

`exits` also accepts `trailing_pct`, `trailing_activation_pct` and `breakeven_after_pct`; see the [orders guide](../orders.md#lab-json). Changing `execution.intrabar` to `ohlc`, `olhc` or `nearest` leaves this daily run identical (same return 0.0222, same 12 trades): no bar here touches both exits, so the policy never has to choose. It matters in §4.

## 6. What is and is not modelled

Modelled: emulated stops released as native orders, T+2 sell waits, the ±7% band on trigger and limit prices, floor and ceiling locks, the gap rule, the four intrabar policies, OUO exit groups, and `stop_latency_bars` (delay between trigger and release; 0 here).

Not modelled: real broker latency or rejects between trigger and release, partial fills of an exit against bar volume beyond `max_participation`, and the order of events inside a daily bar (an assumption, see §4). The runtime's tick path does not model `stop_latency_bars` or T+n waits. Details: [orders guide](../orders.md#limits-not-modelled).

## Next

- [Orders guide](../orders.md): every order type, trailing stops, fill policies, slippage, execution algorithms.
- [Tutorial 22](22-parameter-search-and-walk-forward.md): search the stop and target percentages without fooling yourself.
