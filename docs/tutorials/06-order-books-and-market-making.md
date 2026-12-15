---
description: "Simulate a limit order book with Hawkes order flow, run a market maker against it and watch a live book."
---

# Tutorial 6: Order books and market making

You simulate a limit order book with Hawkes-driven order flow and an Avellaneda–Stoikov market maker, read the microstructure summary, explore the run in the dashboard and the live viewer, score baseline quoting policies, and drive the simulator and a bare `OrderBook` from Python.

**Prerequisites:** `pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"`. `jq` is used to read JSON on the command line. About 25 minutes. Everything is synthetic: the order-flow processes generate plausible microstructure and are not calibrated to any venue.

## 1. Write a book config

Create `book.json`. Every key is optional; this one sets the flow, a 60-second session and the maker:

```json
{
  "title": "Synthetic perpetual · Avellaneda–Stoikov maker",
  "instrument": {"symbol": "SIM-PERP", "asset_class": "perpetual", "tick_size": "0.01"},
  "flow": {"market_rate": 10.0, "hawkes_excitation": 6.0},
  "duration_s": 60,
  "seed": 42,
  "snapshot_interval_ms": 100,
  "depth": 20,
  "agent": {"type": "avellaneda_stoikov", "gamma": 0.1, "order_size": 5, "max_inventory": 50}
}
```

What drives the simulation:

- Market orders arrive as a self-exciting Hawkes process. `market_rate` is the base rate per second and `hawkes_excitation` is how strongly each order raises the chance of the next one.
- Limit orders arrive as Poisson processes whose rate decays with distance from the touch. Cancellations follow the same pattern.
- A hidden fair value follows an Ornstein–Uhlenbeck process and biases the direction of the flow.
- `snapshot_interval_ms` and `depth` control how often the book is sampled and how many levels per side are kept.
- With the same `seed`, the run is identical every time.

The complete key list and defaults are in the [configuration reference](../configuration.md#order-book-config).

## 2. Run it and read the summary

```bash
vietquant lab book book.json --html book.html | jq -r '.metrics[] | "\(.key): \(.value)"'
```

```console
trades: 2212.0
volume: 6071.0
vwap: 100.09421017954246
mean_spread: 0.018266666666666917
mean_spread_bps: 1.8249116361707949
mean_depth_imbalance: 0.020799608416119796
realized_volatility: 0.002367788107558102
trade_sign_autocorrelation_lag1: 0.46870870195126013
kyle_lambda: 0.00030684350647804364
kyle_r2: 0.12365223094825807
agent_pnl: 5.075
agent_fills: 185
agent_inventory: 1.0
```

The command prints the summary as JSON and writes a self-contained dashboard. Add `--payload payload.json` to also keep the dashboard payload. How to read the numbers:

| Metric | Meaning |
|---|---|
| `mean_spread`, `mean_spread_bps` | Average quoted spread in price units and in basis points of mid. The tick is 0.01, so 0.018 is under two ticks. |
| `mean_depth_imbalance` | Average of (bid depth − ask depth) / total, over the top 5 levels. Near 0 is balanced. |
| `trade_sign_autocorrelation_lag1` | How often a buy follows a buy. A clearly positive value is the footprint of the Hawkes flow. |
| `kyle_lambda`, `kyle_r2` | Price change per unit of signed order flow, and how much of the mid-price variation that regression explains. |
| `agent_pnl`, `agent_fills`, `agent_inventory` | The maker's mark-to-mid PnL, the number of fills and the final signed position. |

## 3. Explore the dashboard

Open `book.html` in a browser. The page is self-contained and replays the session: the summary tiles from step 2, playback controls with a time slider, and a 3D depth surface of the book over time with the mid price drawn on top. It also includes cumulative depth, a liquidity heatmap, spread and imbalance series, a volume profile, and the maker's quotes, inventory and P&L. The panels below come from `examples/lab/orderbook.json`, so their numbers differ from yours.

| 3-D order book | Maker P&L decomposition |
|---|---|
| ![3-D order book](../assets/gallery/book-3d.webp) | ![Maker P&L decomposition](../assets/gallery/book-maker-pnl.webp) |

![Liquidity heatmap](../assets/gallery/book-liquidity-heatmap.webp)

## 4. Understand the maker

`avellaneda_stoikov` quotes around a reservation price that moves against its inventory. With mid price $m$, inventory $q$ and time $\tau$ left in the current horizon:

$$r = m - q\,\gamma\,\sigma^2\,\tau, \qquad \delta = \gamma\,\sigma^2\,\tau + \frac{2}{\gamma}\ln\!\left(1 + \frac{\gamma}{k}\right)$$

The bid is $r - \delta/2$ and the ask is $r + \delta/2$. A long position lowers $r$, so the maker quotes more aggressively to sell and less to buy.

| Parameter | Default | Effect |
|---|---|---|
| `gamma` | 0.1 | Risk aversion. Higher means a stronger skew of the quotes against inventory. |
| `horizon_s` | 60 | Length of the horizon $\tau$ counts down from. It restarts when it reaches zero. |
| `order_size` | 5 | Size of each quote. |
| `max_inventory` | 50 | Hard limit. The side that would extend inventory past it is withdrawn. |
| `refresh_s` | 0.5 | How often quotes are updated. |
| `sigma`, `k` | tick scale | Volatility in price units per √second, and the order-arrival decay. |

The simulator quotes passively into the same book as the synthetic flow, so fills depend on queue priority.

## 5. Compare settings from Python

`vq.book_spec` validates a config and `vq.run_book` simulates it. Save this as `book_sim.py` next to `book.json`:

```python
import json

import vietquant as vq

cfg = json.load(open("book.json"))
spec = vq.book_spec(cfg)          # validates; raises vq.LabConfigError on bad input
sim = vq.run_book(spec)           # MarketSimulation

print(len(sim.snapshots), "snapshots,", len(sim.trades), "trades")
print(sim.event_counts)
last = sim.snapshots[-1]
print("last book:", last.best_bid, "/", last.best_ask)

def maker_line(report):
    peak = max(abs(q) for q in report.inventory)
    return (f"pnl={report.pnl[-1]}  fills={len(report.fills)}  "
            f"final inventory={report.inventory[-1]}  peak |inventory|={peak}")

print("gamma=0.1:", maker_line(sim.agent_report))

for gamma in (0.01, 1.0):
    variant = vq.book_spec({**cfg, "agent": {**cfg["agent"], "gamma": gamma}})
    print(f"gamma={gamma}:", maker_line(vq.run_book(variant).agent_report))

vq.write_dashboard(vq.book_payload(spec, sim), "book_py.html")
```

```console
$ python book_sim.py
600 snapshots, 2212 trades
{'limit': 2812, 'market': 1236, 'cancel': 1620, 'reseed': 1}
last book: 100.16 / 100.17
gamma=0.1: pnl=5.075  fills=185  final inventory=1  peak |inventory|=19
gamma=0.01: pnl=6.000  fills=190  final inventory=-14  peak |inventory|=35
gamma=1.0: pnl=1.435  fills=164  final inventory=13  peak |inventory|=13
```

`sim.snapshots` holds the sampled book, `sim.trades` every execution and `sim.agent_report` the maker's inventory, cash, PnL and quotes at each snapshot. The results are consistent with the parameter description: the lower `gamma` is, the larger the inventory swings, and at `gamma=1.0` the peak inventory is the smallest. The run is a single seed of 60 simulated seconds, so do not read the PnL ordering as a ranking of settings. To compare them, vary `seed` and average. These are simulations of generated flow, not evidence of what a maker would earn on a real venue.

`vq.stream_frames(spec)` yields the same data frame by frame, which is what `vietquant lab live` serves.

## 6. Watch it live

`vietquant lab live` runs the same simulator and streams it to a browser page as it is produced:

```bash
vietquant lab live book.json --speed 4 --open
```

It starts the app server and prints `VietQuant live order book: http://127.0.0.1:8765/live  (Ctrl+C to stop)`. `--speed` is a replay speed multiplier, `--port` changes the port and `--open` opens the page in your browser. Without a config it streams the demo book. Press Ctrl+C to stop the server. Use the dashboard from step 3 for a saved, shareable run, and the live viewer to watch a config evolve.

## 7. Score baseline policies

`vietquant lab mm-eval` runs the market-making environment under three fixed policies, so you know what a learned policy has to beat:

```bash
vietquant lab mm-eval --episodes 5 --seed 1 --episode-s 30 | jq .
```

```console
{
  "inventory_skew": {
    "mean_abs_inventory": 7.283333333333333,
    "mean_fills_per_step": 1.5033333333333334,
    "mean_final_pnl": 2.418,
    "mean_reward": 0.61744,
    "std_reward": 0.6703271249173797
  },
  "tight_symmetric": {
    "mean_abs_inventory": 15.116666666666667,
    "mean_fills_per_step": 1.6366666666666667,
    "mean_final_pnl": 3.0420000000000003,
    "mean_reward": -4.96992,
    "std_reward": 3.2732443516486827
  },
  "wide_symmetric": {
    "mean_abs_inventory": 12.7,
    "mean_fills_per_step": 0.37666666666666665,
    "mean_final_pnl": 1.108,
    "mean_reward": -5.19488,
    "std_reward": 3.925032014340774
  }
}
```

The policies are:

- `tight_symmetric` quotes one tick either side of mid.
- `wide_symmetric` quotes at a wide offset on both sides.
- `inventory_skew` quotes tight on the side that reduces inventory and wide on the side that adds to it.

The reward is the change in mark-to-mid PnL minus a penalty on squared inventory. Here the tight quoter has the highest final PnL but the largest average inventory, which the penalty punishes, so `inventory_skew` has the best mean reward. With five short episodes these numbers are noisy; raise `--episodes` before comparing. The Gymnasium-style environment behind this command is `vietquant.rl.market_making.MarketMakingEnv`, which the [Python API](../python-api.md#order-books-and-microstructure) lists as requiring the `[rl]` extra.

## 8. Use an order book directly

`vq.OrderBook` is a price-time-priority limit order book. It supports limit, market, IOC, FOK and post-only orders, validates tick and lot sizes and returns snapshots. This example builds a small book, takes liquidity, and triggers two rejections:

```python
from decimal import Decimal

import vietquant as vq

inst = vq.Instrument("SIM", vq.AssetClass.EQUITY, tick_size=Decimal("0.01"))
book = vq.OrderBook(inst)

def limit(oid, side, qty, price, tif=vq.TimeInForce.GTC):
    return vq.Order(oid, "SIM", side, Decimal(qty), vq.OrderType.LIMIT, Decimal(price), tif)

for oid, side, qty, price in [(1, vq.Side.BUY, "100", "99.98"), (2, vq.Side.BUY, "50", "99.99"),
                              (3, vq.Side.SELL, "80", "100.01"), (4, vq.Side.SELL, "120", "100.02")]:
    book.submit(limit(oid, side, qty, price))

print("bid/ask/mid/spread:", book.best_bid(), book.best_ask(), book.mid(), book.spread())

market_buy = vq.Order(5, "SIM", vq.Side.BUY, Decimal("100"), vq.OrderType.MARKET)
result = book.submit(market_buy)
for t in result.trades:
    print("trade", t.quantity, "@", t.price, "maker", t.maker_order_id)
print([(u.order_id, u.status.value) for u in result.updates])

snap = book.snapshot(ts_ns=0, levels=5)
print("bids", [(l.price, l.quantity) for l in snap.bids])
print("asks", [(l.price, l.quantity) for l in snap.asks])

post = book.submit(limit(6, vq.Side.BUY, "10", "100.02"), post_only=True)
print([(u.order_id, u.status.value, u.reason) for u in post.updates])
fok = book.submit(limit(7, vq.Side.BUY, "500", "100.05", vq.TimeInForce.FOK))
print([(u.order_id, u.status.value, u.reason) for u in fok.updates])
```

```console
bid/ask/mid/spread: 99.99 100.01 100.00 0.02
trade 80 @ 100.01 maker 3
trade 20 @ 100.02 maker 4
[(5, 'accepted'), (3, 'filled'), (4, 'partially_filled'), (5, 'filled')]
bids [(Decimal('99.99'), Decimal('50')), (Decimal('99.98'), Decimal('100'))]
asks [(Decimal('100.02'), Decimal('100'))]
[(6, 'rejected', 'post-only order would cross')]
[(7, 'accepted', ''), (7, 'cancelled', 'fill-or-kill not fully fillable')]
```

Reading it: the market buy of 100 takes the 80 resting at 100.01 and then 20 of the 120 at 100.02, so the book's best ask is now 100.02 with 100 left. Trades print at the maker's price. The post-only bid at 100.02 would have matched the best ask, so it is rejected instead of crossing. The FOK order for 500 cannot be filled completely, so it is cancelled without trading. `cancel(order_id, ts_ns)` and `modify(order_id, new_quantity, ts_ns)` work on resting orders; reducing a quantity keeps queue priority and increasing it sends the order to the back of its level.

## 9. Add your own maker

A custom maker is a plugin in the `vietquant.market_makers` group. It exposes `name`, `refresh_s` and `quote(now_s, inventory, mid) -> Quote`. The example package [`examples/plugin_package`](../../examples/plugin_package) ships an `inventory_skew` maker, built the way [Write a strategy](03-write-a-strategy.md) packages a strategy. After installing it, select it in the config with its parameters under `params`:

```json
"agent": {"type": "inventory_skew", "params": {"half_spread_ticks": 2, "skew_ticks": 0.1}}
```

On the same 60-second session, `vietquant lab book` reported `agent_pnl: 3.955`, `agent_fills: 130` and `agent_inventory: 7.0` for it. Built-in makers take their parameters inline, as in step 1; plugin makers nest them under `params`. See [Plugins](../plugins.md).

## Next steps

- Build and test trading rules on bar data: [Your first backtest](01-first-backtest.md) and [Write a strategy](03-write-a-strategy.md).
- Reference: [Configuration](../configuration.md#order-book-config), [Python API](../python-api.md#order-books-and-microstructure), [CLI](../cli.md), [Plugins](../plugins.md).
