---
description: "Replay a synthetic tape through the tick-level engine and see how the queue model and latency change a market maker's fills."
---

# Tutorial 25: Tick-level backtesting of a market maker

A bar backtest cannot tell you whether your limit order would have filled; it has no queue. The tick backtester `vietquant.hft` replays a level-2 event tape with two clocks (when the exchange processed an event, when you saw it), a model of your place in the queue and an order latency. This tutorial generates a synthetic tape, runs the reference market maker, and shows how much the fill count and PnL depend on two assumptions you cannot observe from a tape: where you stand in the queue and how late your orders are.

**Prerequisites:** [Tutorial 6](06-order-books-and-market-making.md). About 15 minutes. All data is synthetic. The tape is a seeded Hawkes-flow simulation, not Vietnamese market data. Work in `examples/hft/`:

```bash
cd examples/hft
```

## 1. Make and check a tape

Quote a stock around 25,000 VND on HOSE's 50 VND tick, with 100-share lots (one tick is 20 bps of price). Two minutes of events:

```bash
vietquant hft synth tape.csv --seed 7 --duration-s 120 --tick-size 50 --lot-size 100 --initial-price 25000
vietquant hft validate tape.csv
```

```text
wrote 17840 events to tape.csv
events: 17840
exch_out_of_order: 0
local_out_of_order: 0
negative_latency: 0
min_latency_ns: 1000000
mean_latency_ns: 1000000.0
max_latency_ns: 1000000
first_exch_index: None
first_local_index: None
first_negative_index: None
ok: True
```

Every event carries two timestamps. `validate` counts clock problems (an event received before it happened, an exchange clock that goes backwards) because a backtest on a tape with them is wrong in ways that are hard to see. Here the feed latency is a flat 1 ms. Sizes are in shares (a level of 700 is seven lots).

## 2. A config and a run

`mm_prob_1ms.json` describes the whole experiment:

```json
{
  "data": {"source": "csv", "path": "tape.csv"},
  "asset": {"symbol": "HPG", "tick_size": "50", "lot_size": "100"},
  "latency": {"model": "constant", "entry_ns": 1000000, "response_ns": 1000000},
  "queue": {"model": "prob", "fn": "power", "n": 2},
  "exchange": "partial",
  "fees": {"maker_bps": "15", "taker_bps": "15", "sell_tax_bps": "10"},
  "record_interval_ns": 1000000000,
  "strategy": {"name": "market_maker", "half_spread_ticks": 1, "qty_lots": 1,
               "max_position": 5, "interval_ns": 100000000}
}
```

- `latency`: your order reaches the exchange 1 ms after you send it, and the answer takes 1 ms to come back.
- `queue`: `prob` with `power(2)` is hftbacktest's probabilistic queue model: when a level shrinks without a trade explaining it, the shrinkage is split between the orders ahead of you and behind you.
- `exchange: partial` allows partial fills.
- `fees` are placeholders, not a broker's schedule (not verified against the source) (15 bps commission on both sides, 10 bps sales tax on sells).
- The strategy is the built-in `MarketMaker`: every 100 ms it quotes one lot on both sides at the mid minus and plus one tick, shifted against inventory, up to 5 lots.

```bash
vietquant hft run mm_prob_1ms.json
```

```text
events_processed: 35680
start_ts: 1704205800010000000
end_ts: 1704205920010000000
final_equity: -1453867.5
pnl: -1453867.5
fees: 2928867.5
final_position_lots: 0
num_fills: 590
maker_fills: 590
taker_fills: 0
traded_lots: 590
traded_value: 1464065000
max_abs_position_lots: 5
...
orders_by_status: {'filled': 590, 'canceled': 593, 'expired': 24, 'new': 1}
fill_ratio: 0.48841059602649006
qty_fill_ratio: 0.48841059602649006
cancel_rejects: 1
cancel_races_lost: 1
resting_orders: 1184
resting_filled: 590
queue_fill_ratio: 0.4983108108108108
mean_queue_ahead_lots: 10.180743243243244
median_wait_to_fill_ns: 55719143.5
mean_wait_to_fill_ns: 131053209.59322034
mean_entry_latency_ns: 1000000.0
mean_response_latency_ns: 1000000.0
funding_pnl: 0
funding_settlements: 0
negative_latency_events: 0
```

(The `...` stands for Sharpe, Sortino, drawdown, the sample count and the order counts; the Sharpe is annualised for continuous trading by default, so ignore it here. See the [HFT guide](../hft.md#statistics).) What to read:
- 590 fills out of 1,208 orders, 1.46 billion VND traded, all as maker. About half of the resting orders filled, after waiting a median of 56 ms, with about 10 lots ahead on average.
- `pnl` is **negative**: -1.45 million VND, after 2.93 million of fees. Before fees the strategy made 1.475 million. A one-tick half-spread is 20 bps; the placeholder fees cost 15 bps per fill, and the strategy pays tax on every sell. Here the spread does not cover the costs. That is a result of this tape and these placeholder fees, not a statement about the market, but it shows why the fee line matters.
- `cancel_races_lost: 1`: a cancel arrived after the order had already filled and was rejected. More latency makes this more common.

## 3. Queue model and latency: who gets filled

A tape tells you what traded at each price but not whether *you* were first in line. So the queue model is an assumption, and the right way to deal with an assumption is to bound it. `compare_queues.py` runs the same strategy under an optimistic queue (`front`: nobody ahead of you), the probabilistic one, the risk-averse one (only trades move you forward) and a pessimistic `strict` one (you fill only when the price trades strictly through you), each at 1, 20 and 100 ms latency each way:

```bash
python compare_queues.py
```

```text
queue                  latency  fills   gross pnl       fees     net pnl  cancels lost
front (optimistic)         1ms    887   3,030,000  4,400,175  -1,370,175             0
front (optimistic)        20ms    815   2,665,000  4,042,942  -1,377,942           115
front (optimistic)       100ms    610   2,615,000  3,032,278    -417,278           471
prob power(2)              1ms    590   1,475,000  2,928,868  -1,453,868             1
prob power(2)             20ms    538   1,125,000  2,669,952  -1,544,952            82
prob power(2)            100ms    407   1,305,000  2,024,022    -719,022           330
risk averse                1ms    590   1,500,000  2,928,850  -1,428,850             1
risk averse               20ms    536   1,140,000  2,659,890  -1,519,890            83
risk averse              100ms    405   1,290,000  2,014,025    -724,025           332
strict (pessimistic)       1ms    528   1,075,000  2,620,828  -1,545,828             2
strict (pessimistic)      20ms    480     800,000  2,381,540  -1,581,540            81
strict (pessimistic)     100ms    374   1,095,000  1,858,898    -763,898           323
```

Findings:
- **The queue assumption moves the fill count a lot.** At 1 ms the optimistic model gives 887 fills and the strict one 528: a 68% spread between the two bounds. The honest range of "how often do I get filled" on this tape is wide.
- **The probabilistic and risk-averse models land on the same answer here** (590 fills at 1 ms, 538 and 536 at 20 ms), because on this synthetic tape most queue movement comes from trades, which both models treat identically. On a real tape with many cancellations they would differ.
- **Latency costs fills and creates lost cancel races.** From 1 ms to 100 ms, `prob` goes from 590 to 407 fills and from 1 lost cancel race to 330: with 100 ms between your cancel and the exchange, many quotes you tried to pull had already traded. A stale quote that fills is adverse selection; this tape shows it in the counters, not in a clean PnL.
- **Net PnL falls less at 100 ms, but only because the strategy trades less and pays fewer fees.** Gross PnL does not move monotonically with latency (1.475M, 1.125M, 1.305M for `prob`). Do not read 100 ms as better: with one synthetic path and a few hundred fills, differences of a few hundred thousand VND are noise.
- In every cell net PnL is negative: no queue or latency assumption rescues a one-tick quote against these fees.

## 4. What is and is not modelled

Modelled: two clocks, order entry and response latency, queue position models validated against hftbacktest (see the [HFT guide](../hft.md#cross-check-against-hftbacktest)), partial fills, maker and taker fees and sales tax, variable tick ladders (`"asset": {"market": "vn.hose"}`).

Not modelled: market impact (your orders never change the replayed book), HOSE's auction sessions (ATO, ATC), daily price limits and T+2, which are the bar engine's job ([Tutorial 21](21-stops-and-brackets.md)); public market-by-order data for HOSE is not available (not verified against the source), so the L3 queue is for other venues. The tape here is simulated flow: a Hawkes generator reproduces clustering, not the behaviour of real Vietnamese participants. Calibrate queue and latency against your own fills before trusting an absolute number.

## Next

- [HFT guide](../hft.md): L3 data, latency tables, the accelerated screening path, the performance table.
- [Tutorial 6](06-order-books-and-market-making.md): order books and market making at the event level.
