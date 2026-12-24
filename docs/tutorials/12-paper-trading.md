---
description: "Move a bar strategy to the event runtime, check parity, record and replay a paper session, and test risk limits and the kill switch."
---

# Tutorial 12: From backtest to paper trading

You run a bar strategy through the event runtime and check that it reproduces the bar engine, write a tick-based event strategy and backtest it on synthetic ticks, paper-trade a market maker on a real public Binance feed for a minute, record that session and replay it deterministically, trip the risk limits and the kill switch on purpose, and see what changes before a strategy could trade for real.

**Prerequisites:** `pip install "vietquant[live] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` (the `live` extra provides the WebSocket client; see [Getting started](../getting-started.md)), plus `jq` for reading JSON. Section 3 needs internet access; the rest runs offline. About 30 minutes. Sections 1, 2 and 4 use synthetic data. Section 3 uses a real, keyless market-data feed, and the outputs shown there are **a sample from 2026-11-20 (about 03:45 UTC)**: prices, fills and counts will differ in your run. The guide to the runtime is [Live trading](../live.md).

Simulation and paper trading are not live trading. Nothing in this tutorial sends an order to an exchange or broker.

```bash
mkdir vq-live && cd vq-live
```

## 1. Same strategy, two engines

`vietquant lab backtest` runs the bar engine. `vietquant live run` runs the event runtime. A bar strategy wrapped by the runtime (`bar:sma_crossover`) should trade identically. Save the bar-engine config as `lab.json`:

```json
{
  "title": "SMA crossover, bar engine",
  "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 250, "seed": 7, "start": "2025-01-01T00:00:00+00:00"}},
  "strategy": {"name": "sma_crossover", "params": {"fast": 10, "slow": 40}},
  "account": {"initial_cash": "100000"},
  "costs": {"commission_bps": "10", "sell_tax_bps": "10"}
}
```

and the same experiment as a node config, `node.json`. It names the strategy `bar:sma_crossover`, replays the same synthetic bars, charges the same fees and records every fill to JSONL:

```json
{
  "mode": "backtest",
  "account": {"currency": "USD", "initial_cash": "100000"},
  "replay": {
    "synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 250, "seed": 7, "start": "2025-01-01T00:00:00+00:00", "interval": "1d"}
  },
  "venue": {"type": "sim", "commission_bps": "10", "sell_tax_bps": "10"},
  "strategies": [{"name": "bar:sma_crossover", "params": {"fast": 10, "slow": 40}}],
  "record": {"dir": "runs/parity", "kinds": ["fill"]}
}
```

Run both:

```bash
vietquant lab backtest lab.json --payload payload.json > lab_summary.json
jq -c '{fills, orders, fees: .trading.fees, total_return: .performance.total_return}' lab_summary.json
vietquant live run node.json
```

```console
{"fills":18,"orders":20,"fees":925.0471600000001,"total_return":0.3914567284000001}
mode: backtest   events: 750
orders: 20 {'accepted': 1, 'filled': 18, 'rejected': 1}   fills: 18
cash: 42870.42284   equity: 139145.67284   fees: 925.04716
position SIM:AAA: 386
position SIM:CCC: 287
```

The counts and fees agree, and $100\,000 \times (1 + 0.3914567284) = 139\,145.67284$ is the runtime's equity. The one rejected order is a leverage-limit rejection that both engines apply; the one accepted order was still open when the data ended.

Matching totals could hide offsetting differences, so compare the fills one by one. The bar engine's payload lists fills with float fields; the runtime wrote exact decimals as JSONL. Normalise both to `[time_ms, symbol, side, quantity, price, fee]` and diff:

```bash
N='map(if type=="number" then .*1 else . end)'
jq -c ".fills[] | [.t, .symbol, .side, .qty, .price, .fee] | $N" payload.json | sort > lab_fills.txt
cat runs/parity/*/run-*/fill__*.jsonl | jq -c "[(.ts_init / 1000000 | floor), (.instrument | split(\":\")[1]), .side, (.quantity | tonumber), (.price | tonumber), (.fee | tonumber)] | $N" | sort > node_fills.txt
wc -l lab_fills.txt node_fills.txt
diff lab_fills.txt node_fills.txt && echo identical
head -3 node_fills.txt
```

```console
  18 lab_fills.txt
  18 node_fills.txt
  36 total
identical
[1739145600000,"AAA","buy",399,79.15,31.58085]
[1739145600000,"BBB","buy",280,114.05,31.934]
[1739145600000,"CCC","buy",290,107.37,31.1373]
```

Eighteen fills, identical to the cent and the millisecond. That is the promise of the runtime and its limit: it holds for bar strategies on the simulated venue with fixed-bps slippage and the engine's costs. The [live guide](../live.md#one-code-path-and-where-it-stops) lists exactly where the two engines differ (rules-based fill windows, ruin handling, a few call-order details). Costs here come from the node's `venue.commission_bps` and `sell_tax_bps` because synthetic replays derive their own simple market rules; with a real market profile (`"market": "vn.hose"`) the fees come from that profile.

## 2. An event strategy on synthetic ticks

Bar strategies see closed bars. An event strategy sees every quote, trade and order update, can keep timers, and works the same on a recorded file and on a live feed. You write one against `vietquant.runtime.strategy.Strategy`.

First, data. `make_ticks.py` writes 20 minutes of synthetic quotes (one every 100 ms) and trades for `SIM:XYZ` with the recorder's own JSONL sink. The price follows a slowly drifting random walk, and the quote sizes lean toward the side the price is about to move: a planted, learnable order-book imbalance. The signal is made up, so the results below say nothing about real markets.

```python
"""Write 20 minutes of synthetic quotes and trades for SIM:XYZ (planted, learnable imbalance)."""
import math
import random
from datetime import UTC, datetime
from decimal import Decimal

from vietquant.core.domain import to_ns
from vietquant.runtime.events import QuoteTick, TradeTick
from vietquant.runtime.recorder import JsonlSink

rng = random.Random(7)
t0 = to_ns(datetime(2026, 1, 5, 9, 0, tzinfo=UTC))
step = 100_000_000  # one quote every 100 ms
mid, drift = 100.0, 0.0
sink = JsonlSink("data/ticks")
for i in range(12_000):
    ts = t0 + i * step
    drift = 0.97 * drift + rng.gauss(0, 0.004)  # slow latent drift, in price units per step
    mid += drift + rng.gauss(0, 0.01)
    imbalance = min(0.95, max(0.05, 0.5 + 0.4 * math.tanh(drift / 0.01) + rng.gauss(0, 0.05)))
    bid = Decimal(f"{mid - 0.01:.2f}")
    sink.write(
        QuoteTick(
            ts_event=ts,
            ts_init=ts,
            instrument="SIM:XYZ",
            bid=bid,
            bid_size=Decimal(f"{100 * imbalance:.0f}"),
            ask=bid + Decimal("0.02"),
            ask_size=Decimal(f"{100 * (1 - imbalance):.0f}"),
        )
    )
    if i % 5 == 0:
        sink.write(
            TradeTick(
                ts_event=ts,
                ts_init=ts,
                instrument="SIM:XYZ",
                price=bid + Decimal("0.01"),
                size=Decimal(rng.randint(1, 20)),
                trade_id=str(i),
            )
        )
sink.close()
print(f"wrote {sink.written} events")
```

```bash
python make_ticks.py
find data -type f
head -c 600 data/ticks/2026-01-05/run-*/quote__SIM_XYZ.jsonl
```

```console
wrote 14400 events
data/ticks/2026-01-05/run-103910-b090/trade__SIM_XYZ.jsonl
data/ticks/2026-01-05/run-103910-b090/quote__SIM_XYZ.jsonl
{"kind":"quote","ts_event":1767603600000000000,"ts_init":1767603600000000000,"instrument":"SIM:XYZ","bid":"99.99","bid_size":"45","ask":"100.01","ask_size":"55"}
{"kind":"quote","ts_event":1767603600100000000,"ts_init":1767603600100000000,"instrument":"SIM:XYZ","bid":"100.00","bid_size":"45","ask":"100.02","ask_size":"55"}
{"kind":"quote","ts_event":1767603600200000000,"ts_init":1767603600200000000,"instrument":"SIM:XYZ","bid":"100.00","bid_size":"55","ask":"100.02","ask_size":"45"}
{"kind":"quote","ts_event":1767603600300000000,"ts_init":1767603600300000000,"instrument":"SIM:XYZ","bid":"100.0
```

This is the recorder's file layout: one file per UTC day, run, event kind and instrument, one JSON object per line, decimals as strings. The run folder (`run-<HHMMSS>-<id>`, here `run-103910-b090`; yours will differ) belongs to one process, so a restarted recorder never appends to a file an earlier process left unfinished. Readers such as `replay.files` and `read_jsonl` take the top directory and merge every run by time.

Now the strategy, `imbalance.py`. It buys when the bid side holds at least `enter` of the top-of-book size, and sells everything when the share falls to `1 - enter` or lower. It only acts when none of its orders is still working:

```python
from decimal import Decimal

from vietquant.runtime.strategy import Strategy, to_decimal


class ImbalanceTaker(Strategy):
    """Buy when the bid side dominates the top of the book, sell when it fades."""

    name = "imbalance_taker"

    def __init__(self, strategy_id=None, instruments=(), *, instrument, size="1", enter="0.7"):
        super().__init__(strategy_id, (instrument, *instruments))
        self.instrument = instrument
        self.size = to_decimal(size, "size")
        self.enter = to_decimal(enter, "enter")

    def on_quote(self, event):
        total = event.bid_size + event.ask_size
        if total == 0 or self.cache.orders(self.instrument, open_only=True):
            return  # nothing to read, or an order is still working
        imbalance = event.bid_size / total
        held = self.portfolio.quantity(self.instrument)
        if held == 0 and imbalance >= self.enter:
            self.submit(self.instrument, "buy", self.size)
        elif held > 0 and imbalance <= 1 - self.enter:
            self.submit(self.instrument, "sell", held)

    def on_fill(self, event):
        self.log("filled", side=event.side.value, price=event.price, quantity=event.quantity)
```

Three things to notice. The strategy only overrides the hooks it needs (`on_quote`, `on_fill`), and the runtime wires nothing else. `self.cache` holds the latest state the bus has delivered, including its own working orders; `self.portfolio` is the ledger. And `submit` returns at once: the order goes through the risk engine and on to the venue, and the fill arrives later as an `on_fill` call.

The node config, `ticks.json`, replays the recorded ticks on the simulated venue with 50 ms of latency. Market rules come from `crypto.spot` (10 bps fees, no shorting), and the risk section caps the order size:

```json
{
  "mode": "backtest",
  "market": "crypto.spot",
  "account": {"currency": "USD", "initial_cash": "100000"},
  "replay": {"files": ["data/ticks"]},
  "venue": {"type": "sim", "latency_ns": 50000000, "queue": "back"},
  "strategies": [
    {"name": "imbalance_taker", "params": {"instrument": "SIM:XYZ", "size": "50", "enter": "0.7"}}
  ],
  "risk": {"max_order_notional": "10000", "max_position": "100"}
}
```

A custom strategy has to be registered in the process before the node builds it, so run it from a small script, `run_ticks.py`:

```python
import json
import sys
from pathlib import Path

from imbalance import ImbalanceTaker

from vietquant.runtime.node import TradingNode
from vietquant.runtime.strategy import register_strategy

register_strategy("imbalance_taker", ImbalanceTaker)
config = json.loads(Path(sys.argv[1]).read_text())
result = TradingNode(config, base_dir=Path(".")).run()
print(json.dumps(result.summary(), indent=2))
for log in [r for r in result.logs if r.level != "info"][:3]:
    print(log.level, log.message)
```

```bash
python run_ticks.py ticks.json
```

```console
{
  "mode": "backtest",
  "events": 14400,
  "orders": 334,
  "order_states": {
    "filled": 334
  },
  "fills": 854,
  "fees": "1878.94042",
  "cash": "101572.75958",
  "equity": "101572.75958",
  "positions": {},
  "warnings": 0,
  "errors": 0,
  "killed": false,
  "kill_reason": "",
  "feed_lag": {
    "SIM:XYZ": {
      "count": 14400,
      "negative": 0,
      "min_ns": 0,
      "median_ns": 0,
      "p99_ns": 0
    }
  }
}
```

334 orders produced 854 fills: a market order against quotes takes only the displayed top size (`respect_top_size`), so a 50-unit order is often filled across several quotes. Fees ate $1,878.94 of the gross gain; the net result is +$1,572.76 on the planted signal. `feed_lag` measures, per instrument, how late each event arrived (`ts_init - ts_event`); the synthetic recording stamps both times alike, so every lag is 0. A backtest is deterministic, so a second run gives byte-identical output:

```bash
python run_ticks.py ticks.json | md5sum
python run_ticks.py ticks.json | md5sum
```

```console
2c0c5a83e6820ebdbb074a83fd4dc9ed  -
2c0c5a83e6820ebdbb074a83fd4dc9ed  -
```

The same recorded ticks can come from a Parquet [data lake](../lake.md) instead of JSONL (needs `vietquant[data]`). `lake_replay.py` copies the JSONL recording into a lake with `ParquetEventSink`, then feeds `lake.events(...)` to the node:

```python
import json
from pathlib import Path

from imbalance import ImbalanceTaker

from vietquant.lake import Lake, ParquetEventSink
from vietquant.runtime.node import TradingNode
from vietquant.runtime.replay import read_jsonl
from vietquant.runtime.strategy import register_strategy

with ParquetEventSink("lake_ticks") as sink:  # JSONL recording -> Parquet lake
    for event in read_jsonl("data/ticks"):
        sink.write(event)

register_strategy("imbalance_taker", ImbalanceTaker)
config = json.loads(Path("ticks.json").read_text())
del config["replay"]  # the events come from the lake instead
events = Lake("lake_ticks").events(["SIM:XYZ"], kinds=["quote", "trade"])
result = TradingNode(config, events=events).run()
print(result.summary()["fills"], result.summary()["equity"])
```

```bash
python lake_replay.py
```

```console
854 101572.75958
```

Same fills, same equity. A live session can record straight into a lake with `"record": {"lake": "lake"}` in place of `"dir"`; see the [live guide](../live.md#replay-and-recording).

## 3. Paper trading on a real feed

Paper trading runs the same node with real market data, a wall clock and the simulated venue. Orders stay inside your process. The feed here is Binance's public spot WebSocket: no account, no key.

First look at the raw events. `feed tail` prints events from a provider as JSON lines (this sample was taken on 2026-11-20 at 03:44 UTC):

```bash
vietquant feed tail binance --symbols BTCUSDT --channels trades,quotes --limit 5
```

```console
{"kind":"quote","ts_event":1795146285296338000,"ts_init":1795146285296338000,"instrument":"BINANCE:BTCUSDT","bid":"62070.00000000","bid_size":"1.50305000","ask":"62070.01000000","ask_size":"0.95303000"}
{"kind":"quote","ts_event":1795146285298223000,"ts_init":1795146285298223000,"instrument":"BINANCE:BTCUSDT","bid":"62070.00000000","bid_size":"1.43401000","ask":"62070.01000000","ask_size":"0.95303000"}
{"kind":"quote","ts_event":1795146285298265000,"ts_init":1795146285298265000,"instrument":"BINANCE:BTCUSDT","bid":"62070.00000000","bid_size":"0.99121000","ask":"62070.01000000","ask_size":"0.95303000"}
{"kind":"quote","ts_event":1795146285313381000,"ts_init":1795146285313381000,"instrument":"BINANCE:BTCUSDT","bid":"62070.00000000","bid_size":"0.99121000","ask":"62070.01000000","ask_size":"0.95312000"}
{"kind":"quote","ts_event":1795146285313446000,"ts_init":1795146285313446000,"instrument":"BINANCE:BTCUSDT","bid":"62070.00000000","bid_size":"0.99121000","ask":"62070.01000000","ask_size":"0.95321000"}
```

These are the same `QuoteTick` and `TradeTick` events as in section 2, with `ts_init` set to the receive time. BTC trades with a one-cent spread on this feed, a fraction of a basis point. If `api.binance.com` is blocked where you are, add `--option base_url=https://data-api.binance.vision` here and `"options": {"base_url": "https://data-api.binance.vision"}` to the feed in the config below; see [providers](../providers.md#crypto).

Now the node config, `paper.json`. It runs the built-in `market_maker`, which posts a bid and an ask one basis point either side of the mid every two seconds and skews them against its inventory. The venue is `paper` with 50 ms of order latency. Risk limits cap every order at $200 of notional, the position at 0.01 BTC, orders at five per second and the day's loss at $50. Everything the feed delivers is recorded:

```json
{
  "mode": "paper",
  "market": "crypto.spot",
  "account": {"currency": "USD", "initial_cash": "10000"},
  "feeds": [{"provider": "binance", "symbols": ["BTCUSDT"], "channels": ["trades", "quotes"]}],
  "venue": {"type": "paper", "latency_ns": 50000000, "queue": "back"},
  "strategies": [
    {
      "name": "market_maker",
      "params": {
        "instrument": "BINANCE:BTCUSDT",
        "half_spread_bps": "1",
        "quote_size": "0.002",
        "max_position": "0.01",
        "skew_bps_per_unit": "500",
        "refresh_s": 2
      }
    }
  ],
  "risk": {"max_order_notional": "200", "max_position": "0.01", "max_orders_per_second": 5, "daily_loss_limit": "50"},
  "record": {"dir": "runs/binance", "gzip": true}
}
```

`crypto.spot` quotes USD, so the account is in `USD` and USDT is treated as USD. The ledger is single-currency, and a node refuses instruments quoted in a currency other than the account's. Run it for 60 seconds:

```bash
vietquant live run paper.json --duration 60
```

```console
mode: paper   events: 13515
orders: 50 {'canceled': 37, 'filled': 5, 'rejected': 8}   fills: 5
cash: 9875.02050448   equity: 9999.2696244800000   fees: 0.62165552
position BINANCE:BTCUSDT: 0.00200
log: 8 warnings, 0 errors
  warning: order VQ6affc22d-00000020 rejected: short selling is not allowed on crypto.spot: sell 0.00200 exceeds position 0.00200 less open sells 0.00200
  warning: order VQ6affc22d-00000024 rejected: short selling is not allowed on crypto.spot: sell 0.00200 exceeds position 0.00200 less open sells 0.00200
  warning: order VQ6affc22d-00000028 rejected: short selling is not allowed on crypto.spot: sell 0.00200 exceeds position 0.00200 less open sells 0.00200
  warning: order VQ6affc22d-00000032 rejected: short selling is not allowed on crypto.spot: sell 0.00200 exceeds position 0.00200 less open sells 0.00200
  warning: order VQ6affc22d-00000036 rejected: short selling is not allowed on crypto.spot: sell 0.00200 exceeds position 0.00200 less open sells 0.00200
  … 3 more (use --json for counts, record logs for all)
```

Reading the summary (a sample from 2026-11-20; yours will differ):

- 13,515 market events arrived in 60 seconds; the maker sent 50 orders, roughly one pair per refresh. Thirty-seven were cancelled (its own refreshes, plus whatever was still working at shutdown) and five filled. The session ended long 0.002 BTC.
- The fills are *simulated*: a resting order fills when the feed shows a trade through its price, a trade at its price after the queue ahead of it, or a crossing quote. The summary's equity is cash plus the position marked at the last trade; `fees` are 10 bps of each fill's notional.
- The eight warnings are the risk engine, not feed problems. The maker cancels its quotes and re-quotes in one step, but a cancel takes the venue's 50 ms like any order. While it holds 0.002 BTC, its *new* ask would sell inventory that an earlier, not-yet-cancelled ask has already claimed, and the engine refuses the second sale because `crypto.spot` forbids shorting. The strategy simply misses an ask for that cycle. This is the kind of behaviour a paper session exists to show before real money is involved.
- The session ends with its position open. Stopping does not flatten.

Press `Ctrl-C` instead of passing `--duration` to stop a session by hand; the node cancels open orders, stops the strategies, and prints the same summary.

### Replay the recording

The session recorded every trade and quote it processed:

```bash
find runs -type f | xargs ls -l
```

```console
-rw-r--r-- 1 sense wheel 108611 Nov 20 10:45 runs/binance/2026-11-20/quote__BINANCE_BTCUSDT.jsonl.gz
-rw-r--r-- 1 sense wheel  25672 Nov 20 10:45 runs/binance/2026-11-20/trade__BINANCE_BTCUSDT.jsonl.gz
```

(The `10:45` timestamps are local time on the machine that ran this. This listing was captured before recordings got a per-run folder: with the current recorder the same files sit one level deeper, in `runs/binance/2026-11-20/run-<HHMMSS>-<id>/`. Everything below reads the directory, so it works with either layout.) Turn the paper config into a replay config: drop the feeds and the recorder, switch to a backtest on the simulated venue with the same 50 ms latency, and point `replay.files` at the recording directory. `jq` does it in one line:

```bash
jq 'del(.feeds, .record) | .mode="backtest" | .venue={"type":"sim","latency_ns":50000000,"queue":"back"} | .replay={"files":["runs/binance"]}' paper.json > replay.json
vietquant live replay replay.json
```

```console
mode: backtest   events: 13515
orders: 45 {'accepted': 1, 'canceled': 32, 'filled': 5, 'rejected': 7}   fills: 5
cash: 9875.05555826   equity: 9999.3046782600000   fees: 0.62162174
position BINANCE:BTCUSDT: 0.00200
log: 7 warnings, 0 errors
  warning: order VQ-00000021 rejected: short selling is not allowed on crypto.spot: sell 0.00200 exceeds position 0.00200 less open sells 0.00200
  warning: order VQ-00000025 rejected: short selling is not allowed on crypto.spot: sell 0.00200 exceeds position 0.00200 less open sells 0.00200
  warning: order VQ-00000029 rejected: short selling is not allowed on crypto.spot: sell 0.00200 exceeds position 0.00200 less open sells 0.00200
  warning: order VQ-00000033 rejected: short selling is not allowed on crypto.spot: sell 0.00200 exceeds position 0.00200 less open sells 0.00200
  warning: order VQ-00000037 rejected: short selling is not allowed on crypto.spot: sell 0.00200 exceeds position 0.00200 less open sells 0.00200
  … 2 more (use --json for counts, record logs for all)
```

All 13,515 events came back. The replay is not a copy of the live session: it has 45 orders instead of 50, and its cash differs by about four cents. The maker's two-second timer and the venue's 50 ms latency are scheduled on the wall clock live and on the recording's clock in the replay, so orders go out at slightly different moments against the same quotes. What a replay guarantees is determinism: the same files and the same config give the same result, every time.

```bash
vietquant live replay replay.json --json > a.json
vietquant live replay replay.json --json > b.json
cmp a.json b.json && echo identical
cat a.json
```

```console
identical
{"cash": "9875.05555826", "equity": "9999.3046782600000", "errors": 0, "events": 13515, "feed_lag": {…}, "fees": "0.62162174", "fills": 5, "kill_reason": "", "killed": false, "mode": "backtest", "order_states": {"accepted": 1, "canceled": 32, "filled": 5, "rejected": 7}, "orders": 45, "positions": {"BINANCE:BTCUSDT": "0.00200"}, "warnings": 7}
```

(This sample predates the `feed_lag` statistics, so they are left out here; section 2 shows what they hold.)

You can now change the strategy parameters (`half_spread_bps`, `refresh_s`, `queue: "front"`) and re-run the same recorded minute as often as you like, in a fraction of a second, to compare variants on identical market data. One minute is a demonstration, not a study: collect hours or days (`vietquant feed record` records without running a strategy) before drawing conclusions, and treat any result from a simulated venue as optimistic.

## 4. Risk limits and the kill switch

Back to the synthetic ticks of section 2, where you can break things safely and quickly. Every order passes the risk engine before the venue sees it. First a cap the strategy's 50-unit orders (about $5,000) cannot meet, plus a circuit breaker that arms the kill switch after five consecutive rejections:

```bash
jq '.risk={"max_order_notional":"3000","max_consecutive_rejects":5}' ticks.json > ticks_cap.json
python run_ticks.py ticks_cap.json
```

```console
{
  "mode": "backtest",
  "events": 14400,
  "orders": 4541,
  "order_states": {
    "rejected": 4541
  },
  "fills": 0,
  "fees": "0",
  "cash": "100000",
  "equity": "100000",
  "positions": {},
  "warnings": 4541,
  "errors": 1,
  "killed": true,
  "kill_reason": "5 consecutive risk rejections",
  "feed_lag": {
    "SIM:XYZ": {
      "count": 14400,
      "negative": 0,
      "min_ns": 0,
      "median_ns": 0,
      "p99_ns": 0
    }
  }
}
warning order VQ-00000001 rejected: order notional 5000.00 exceeds max_order_notional 3000
warning order VQ-00000002 rejected: order notional 4999.00 exceeds max_order_notional 3000
warning order VQ-00000003 rejected: order notional 4999.00 exceeds max_order_notional 3000
```

The strategy never checks why an order failed, so it retries on every quote. Each rejection is an `OrderEvent` with a reason plus a warning log; the fifth in a row arms the kill switch, and every later order is refused with `kill switch active` (the single error is the kill itself).

Now a loss limit. Setting `enter` to 0.5 makes the strategy trade on noise and churn fees, so it loses money, and `daily_loss_limit` shuts it down:

```bash
jq '.risk={"max_order_notional":"10000","daily_loss_limit":"500"} | .strategies[0].params.enter="0.5"' ticks.json > ticks_loss.json
python run_ticks.py ticks_loss.json
```

```console
{
  "mode": "backtest",
  "events": 14400,
  "orders": 5058,
  "order_states": {
    "canceled": 1,
    "filled": 272,
    "rejected": 4785
  },
  "fills": 537,
  "fees": "1486.47960",
  "cash": "93890.96040",
  "equity": "99074.67040",
  "positions": {
    "SIM:XYZ": "49"
  },
  "warnings": 4787,
  "errors": 1,
  "killed": true,
  "kill_reason": "daily loss limit 500 breached (pnl -503.43960)",
  "feed_lag": {
    "SIM:XYZ": {
      "count": 14400,
      "negative": 0,
      "min_ns": 0,
      "median_ns": 0,
      "p99_ns": 0
    }
  }
}
error KILL SWITCH: daily loss limit 500 breached (pnl -503.43960)
warning order VQ-00000273 is working at the venue while the kill switch is armed: cancelling it
warning cancel ignored: order is not open at the venue
```

The limit compares equity with equity at the start of the day and was breached at -$503.44. The kill switch blocked everything after that and cancelled the one working order (`"canceled": 1`), a buy of 50 units of which 49 had filled. The two warnings after the error are about that order: a report that it was still working reached the node after the switch armed, so the node sent a second cancel, and the venue ignored it because the order was already closed. Read the end of the output carefully: **the position of 49 units stayed open**, and its mark-to-market loss kept growing, so equity finished at $99,074.67, more than $900 below the start. The kill switch stops trading; it does not close positions. `vietquant live run` exits with status 3 when the kill switch is armed, so a supervisor can notice. A feed failure, a handler that raises (`run.on_strategy_error`) and a dead broker stream arm it too. The full rule list is in the [live guide](../live.md#risk-engine-and-kill-switch).

## 5. What changes for live trading

Paper to live is a config change in four places: the venue becomes a real broker, the strategy starts from the broker's actual cash and positions, credentials appear in the environment, and a two-part guard unlocks real orders. Write `live.json`, a TWAP execution against OANDA's practice account that the node treats as live:

```json
{
  "mode": "live",
  "market": "fx.spot",
  "account": {"currency": "USD"},
  "feeds": [{"provider": "oanda", "symbols": ["EUR_USD"], "channels": ["quotes"]}],
  "venue": {"type": "broker", "provider": "oanda-practice"},
  "strategies": [
    {"name": "twap_executor", "params": {"instrument": "OANDA:EUR_USD", "side": "buy", "quantity": "1000", "duration_s": 300, "slices": 5}}
  ],
  "risk": {"max_order_notional": "2000", "max_position": "1000"}
}
```

- `venue.type: "broker"` forwards orders to a broker adapter from [providers](../providers.md) instead of the simulator. Fills, positions and cash then come from the broker's reports, through the same order manager and ledger you used above. With `account.sync_from_broker` (the default) the ledger starts from the broker's cash and positions.
- Credentials are read from environment variables only (`OANDA_PRACTICE_TOKEN` and `OANDA_PRACTICE_ACCOUNT_ID` for this one), never from the config, and are not written to events, logs or recordings.
- `mode: "live"` needs the config to say `"i_understand_this_sends_real_orders": true` **and** the command line to say `--live`. Either alone is refused before anything connects:

```bash
jq '.i_understand_this_sends_real_orders = true' live.json > live_ack.json
vietquant live run live.json
vietquant live run live_ack.json
```

```console
vietquant: error: mode 'live' sends real orders: set "i_understand_this_sends_real_orders": true in the config
vietquant: error: mode 'live' also needs the --live flag (allow_live=True)
```

The acknowledgement is also rejected in any other mode, so a config cannot carry it by accident:

```bash
vietquant live run live_ack.json --mode paper
```

```console
vietquant: error: config sets "i_understand_this_sends_real_orders" but mode is 'paper'; set mode to 'live' or remove the flag
```

Running the unacknowledged config in `paper` mode shows the credential check. There are no OANDA variables in this shell, so the node stops while starting the broker, before it connects to anything:

```bash
vietquant live run live.json --mode paper --duration 5
```

```console
vietquant: error: set the environment variable OANDA_PRACTICE_ACCOUNT_ID
```

This is as far as this tutorial goes. It does not send a real order, and neither were any broker adapters exercised against a real or practice account while writing it: the [provider table](../providers.md#catalogue) records what was verified. Before you trust a strategy with money, keep these in mind:

- A paper fill is the output of a model of the book (queue position, latency, top-of-book size). It does not model your market impact or hidden liquidity, and a real venue can fill you differently, later or not at all.
- Fees and sessions come from generic [market profiles](../markets.md), not your broker's schedule.
- Start with the practice or paper environment of a broker adapter (`oanda-practice`, `alpaca-paper`, `binance-testnet`), keep the `risk` limits tight, and run for days, not minutes.
- The kill switch cancels orders and blocks new ones, but by default it does not flatten a position. `killswitch.flatten` makes it close positions with reduce-only orders, and it is safe only on a broker that enforces reduce-only ([crypto perpetuals live](../live-crypto.md#kill-switch)). Decide in advance who closes positions, and how quickly.

## Where next

- The [live guide](../live.md) documents every config key, the event schema, the venue models and what is not modelled.
- [Providers](../providers.md) lists the feeds and brokers, what is free and what was verified.
- [Data lake](../lake.md) stores recordings as Parquet and queries them with SQL.
- [Markets](../markets.md) covers the venue rules (lots, ticks, price bands, T+n) that the risk engine enforces.
