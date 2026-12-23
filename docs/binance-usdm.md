---
description: "Binance USDⓈ-M futures in VietQuant: public market data (trades, quotes, depth with gap detection, funding), REST history and rules, and a futures broker that runs on the demo testnet by default and refuses mainnet without two explicit opt-ins."
---

# Binance USDⓈ-M futures

Two classes in `vietquant.adapters.binance_usdm` connect VietQuant to Binance's USDⓈ-M (USDT-margined, linear) perpetual futures:

| Provider name | Class | What it is |
|---|---|---|
| `binance-usdm` | `BinanceUsdmData` | Keyless market data: `trades`, `quotes`, `book`, `funding` streams, plus REST `bars`, `funding_history`, `rules`. |
| `binance-usdm-testnet` | `BinanceUsdmBroker` | Signed REST orders and a user data stream. `network="testnet"` is the default. |

The venue is `BINANCE_USDM` and instruments are `BINANCE_USDM:BTCUSDT`. The market profile is `crypto.perp` (see [Markets](markets.md)). The events are the normal [runtime events](live.md): `TradeTick`, `QuoteTick`, `BookSnapshot` / `BookDelta`, `FundingEvent`, `OrderEvent`, `FillEvent`, `PositionEvent`, `AccountEvent` and `LogEvent`.

The code is split in two so either part can be lifted out ([Layers](layers.md)):

- `binance_usdm_wire.py` is **sans-IO**: the order-book state machine, every decoder, the order and signature builders. It does no network, no asyncio and no clock reads; time is a parameter. It is what the tests replay from fixtures.
- `binance_usdm.py` is the **I/O shell**: HTTP, WebSockets, the `listenKey` keepalive, the clock offset and the diagnostics around the core.

!!! note "Provider registration"
    The two names above are registered by the integrator in `vietquant.adapters.__init__` (`_BUILTIN`). Until then, build the classes directly as shown below.

## Sources

Every URL, field, limit and rule below comes from a page read on 2026-12-08, or from a public response captured that day (the capture is said to be one where it matters).

- [General info](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/general-info): base URLs including the testnet, signing, `recvWindow`, HTTP 503 variants, rate limits.
- [Important WebSocket Change Notice](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Important-WebSocket-Change-Notice) and [Connect](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Connect): the routed `/public`, `/market`, `/private` endpoints, 24 h connections, 1024 streams, 10 incoming messages per second.
- [How to manage a local order book correctly](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/How-to-manage-a-local-order-book-correctly).
- [User Data Streams](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/user-data-streams) and [Public Endpoints Info](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/common-definition) (enums, filters), [Error codes](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/error-code).
- The endpoint and stream pages of the API catalog, <https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/>: `rest-api/market-data` (depth, klines, `exchangeInfo`, `fundingRate`, `fundingInfo`, `premiumIndex`, `aggTrades`), `rest-api/trade` (new order, cancel, cancel all, open orders, position information V3), `rest-api/account` (account V3, position mode), `rest-api/user-data-streams` (`listenKey`), `ws-streams/public` (depth, `bookTicker`), `ws-streams/market` (`aggTrade`, `markPrice`) and the `ws-streams` schemas (`ORDER_TRADE_UPDATE`, `ACCOUNT_UPDATE`).

## Market data

```python
from vietquant.adapters.binance_usdm import BinanceUsdmData

data = BinanceUsdmData()          # mainnet public endpoints, no key
async for event in data.stream(["BTCUSDT", "ETHUSDT"], ["trades", "quotes", "book", "funding"]):
    ...
```

| Channel | Stream | Endpoint | Event |
|---|---|---|---|
| `trades` | `<symbol>@aggTrade` | `/market` | `TradeTick` (`trade_id` = aggregate id `a`, `aggressor` from `m`) |
| `quotes` | `<symbol>@bookTicker` | `/public` | `QuoteTick` (`ts_event` = exchange transaction time `T`) |
| `book` | `<symbol>@depth@100ms` | `/public` | `BookSnapshot`, then `BookDelta` (`sequence` = the diff's `u`) |
| `funding` | `<symbol>@markPrice@1s` | `/market` | `FundingEvent` |

The client opens one combined stream per endpoint (`wss://fstream.binance.com/public/stream?streams=...`, `.../market/stream?...`) and merges them. Binance's notice says connections without a routed path only receive `/public` data, and the legacy URLs were to be decommissioned on 2026-04-23, so both sockets use the routed paths. Pass `ws_url=` to point somewhere else; `depth_interval_ms` is 100 (default), 250 (the documented default speed, no suffix in the stream name) or 500.

**Trades are `aggTrade`.** The futures market streams have no raw `trade` stream. `aggTrade` aggregates fills with the same price and the same taking side within 100 ms, so one `TradeTick` can stand for several fills (`f` to `l`); the insurance fund and ADL trades are not in it. `size` is the aggregated quantity `q`; the `aggressor` is `SELL` when the buyer is the maker (`m` true).

### The order book

The state machine, `UsdmBookSync`, is the futures procedure from Binance's page, which differs from spot:

1. Buffer the diffs; fetch `GET /fapi/v1/depth?limit=1000`.
2. Drop a diff with `u < lastUpdateId`.
3. The first kept diff must straddle the snapshot: `U <= lastUpdateId <= u`. One extension, implied by rule 4: a first diff with `pu == lastUpdateId` follows the snapshot with nothing missing, so it is accepted.
4. Every later diff must have `pu` equal to the previous diff's `u`. Spot checks `U == previous u + 1`; futures has no such rule, `pu` replaces it.
5. Quantities are absolute; `0` removes the level, and removing an unknown level is normal.

Any violation, and a book that is crossed after a diff, is a **gap**: the state is discarded, a `LogEvent` (with the reason, `U`, `pu` and the last id) is emitted, a fresh snapshot is fetched and a new `BookSnapshot` follows. A reconnect (`_ws.RECONNECTED`) does the same. A book that cannot connect after five snapshots raises `AdapterError`. Nothing is papered over.

```python
import json
from decimal import Decimal
from pathlib import Path
from vietquant.adapters import binance_usdm_wire as w

fx = Path("tests/fixtures/binance_usdm")
depth = json.loads((fx / "captured_depth.json").read_text(), parse_float=Decimal)["BTCUSDT"]
sync = w.UsdmBookSync("BINANCE_USDM:BTCUSDT")
snap = sync.load_snapshot(depth["snapshot"], ts_init=0)
print("snapshot id", snap.sequence, "levels", len(snap.bids), len(snap.asks))
dropped = deltas = 0
for diff in depth["diffs"]:
    events, status = sync.feed(diff, ts_init=0)
    assert status == "ok", sync.reason
    dropped += diff["u"] < snap.sequence
    deltas += len(events)
print("diffs", len(depth["diffs"]), "dropped (older than the snapshot)", dropped,
      "deltas", deltas, "gaps", sync.gaps)
print("best bid/ask", sync.book.best_bid(), sync.book.best_ask())

# one diff goes missing: the state machine says so and refuses to guess
sync.load_snapshot(depth["snapshot"], 0)
d = [x for x in depth["diffs"] if x["u"] >= snap.sequence]
print([sync.feed(x, 0)[1] for x in d[:3]], sync.feed(d[4], 0)[1], "->", sync.reason)
```

```text
snapshot id 12376670533610 levels 204 216
diffs 42 dropped (older than the snapshot) 2 deltas 1145 gaps 0
best bid/ask (Decimal('47029.90'), Decimal('2.490')) (Decimal('47030.00'), Decimal('3.101'))
['ok', 'ok', 'ok'] gap -> pu 12376670558684 != previous u 12376670552441 (U=12376670558759 u=12376670563918)
```

The fixture is real data: 42 consecutive BTCUSDT diffs captured on 2026-12-08, with the snapshot and the diffs trimmed to ±0.05 % of the mid price (ids and every other field are untouched).

### Funding

`markPrice@1s` gives, every second, the mark price `p`, the index price `i`, the funding rate `r` and the next funding time `T`. The `FundingEvent` carries them as `mark_price`, `index_price`, `rate` (for one interval, a fraction) and `next_funding_ns`; `ts_event` is the event time `E`. `open_interest` is `None`: the stream does not send it.

`interval_ns` comes from `GET /fapi/v1/fundingInfo` (`fundingIntervalHours`), fetched once when the stream starts. That endpoint lists the symbols whose cap, floor or interval was adjusted; BTCUSDT and ETHUSDT are listed with 8 hours (2026-12-08) and some symbols with 4. A symbol that is not listed gets `DEFAULT_FUNDING_INTERVAL_NS`, 8 hours; the pages read do not state a default, so check `data.funding_intervals()` for symbols you depend on.

### REST

```python
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from vietquant.adapters.binance_usdm import BinanceUsdmData

data = BinanceUsdmData()
rules = data.rules("BTCUSDT")
print(rules.id, rules.ticks.tick(Decimal(47000)), rules.lot_size, rules.max_order_quantity)
info = data.symbol_info("BTCUSDT")
print(info["min_notional"], "min notional;", info["status"], info["contract_type"])
print(data.funding_intervals()["BTCUSDT"] // 3_600_000_000_000, "h funding interval")
end = datetime.now(UTC).replace(second=0, microsecond=0)
bars = data.bars("BTCUSDT", "1m", end - timedelta(hours=2), end)
print("bars", len(bars["ts"]), bars["ts"][0].isoformat(), "->", bars["ts"][-1].isoformat())
funding = data.funding_history("ETHUSDT", end - timedelta(days=7), end)
print("funding", len(funding), "settled", all(e.settled for e in funding),
      "every", funding[-1].interval_ns // 3_600_000_000_000, "h")
```

```text
crypto.perp.btcusdt 0.10 0.001 1000
50 min notional; TRADING PERPETUAL
8 h funding interval
bars 121 2026-12-08T02:19:00+00:00 -> 2026-12-08T04:19:00+00:00
funding 21 settled True every 8 h
```

- `bars(symbol, interval, start, end)` returns closed bars with `start <= close <= end`, stamped at the bar close, in pages of 1000 klines. The futures klines enum starts at `1m` (a request for `1s` returns HTTP 400, checked 2026-12-08), so `1s` is refused here.
- `funding_history(symbol, start, end)` returns `FundingEvent`s with `settled=True`, `rate` the rate paid, `mark_price` the mark price of the settlement and `next_funding_ns` 0 (the endpoint does not send it). Special funding rates (dividends) are in the list too. Pages of 1000 rows, which uses the 100 per 5 minutes per IP limit that applies above 200 rows.
- `book_ticker(symbol)` returns the best bid and ask with sizes as a `QuoteTick` (`GET /fapi/v1/ticker/bookTicker`, weight 2 for one symbol), `ts_event` the venue's transaction time. `premium_index(symbol)` returns a `FundingEvent` with the mark and index prices, `rate` the latest funding rate of the running interval (`settled=False`) and `next_funding_ns` the next settlement (`GET /fapi/v1/premiumIndex`, weight 1 for one symbol). These are one-request snapshots for a status line; the [Telegram bot](bot.md)'s `/price` uses both. Run on 2026-12-09:

```python
from vietquant.adapters.binance_usdm import BinanceUsdmData

data = BinanceUsdmData()
quote = data.book_ticker("BTCUSDT")
print(quote.instrument, quote.bid, quote.bid_size, "/", quote.ask, quote.ask_size)
funding = data.premium_index("BTCUSDT")
print("mark", funding.mark_price, "index", funding.index_price, "rate", funding.rate,
      "next settlement in", (funding.next_funding_ns - funding.ts_event) // 60_000_000_000, "min")
```

```text
BINANCE_USDM:BTCUSDT 48200.00 5.055 / 48200.10 2.061
mark 48200.00000000 index 48226.01043478 rate 0.00004755 next settlement in 392 min
```

- `rules(symbol)` builds the `crypto.perp` rules with the tick from `PRICE_FILTER` and the step from `LOT_SIZE`; `max_order_quantity` is the `LOT_SIZE` maximum and the `MIN_NOTIONAL` value is in the notes. `symbol_info` returns every filter value as an exact `Decimal`. The fees are the Regular tier of USDT-margined perpetuals (taker 5 bps, maker 2 bps, as in `vietquant.hft.fees`), not read from the account; a resting order that is filled pays the maker rate in the simulated and paper venues.

## Broker

```python
from decimal import Decimal
from vietquant.adapters.base import OrderRequest
from vietquant.adapters.binance_usdm import BinanceUsdmBroker
from vietquant.core.domain import Side

broker = BinanceUsdmBroker()            # network="testnet": https://demo-fapi.binance.com
await broker.connect()
await broker.submit(OrderRequest(
    client_order_id="vq-0001", instrument="BINANCE_USDM:BTCUSDT", side=Side.BUY,
    quantity=Decimal("0.010"), order_type="limit", price=Decimal("47000.0"),
    time_in_force="post_only"))
async for event in broker.events():     # OrderEvent, FillEvent, PositionEvent, AccountEvent, LogEvent
    ...
```

Credentials come from `credential()`, never from arguments. Testnet: `BINANCE_USDM_TESTNET_API_KEY` and `BINANCE_USDM_TESTNET_API_SECRET` (demo keys, see Binance's [Futures Demo Trading page](https://demo.binance.com/en/futures/BTCUSDT)); mainnet: `BINANCE_USDM_API_KEY` and `BINANCE_USDM_API_SECRET`. A missing variable raises `MissingCredentials` naming it. Secrets are never in events, logs or exception messages (the `listenKey`, which sits in the stream URL, is replaced by `<listenKey>` in errors).

### The mainnet gate

`network="mainnet"` raises `AdapterError` at construction unless the environment has `VIETQUANT_ALLOW_MAINNET=1` **and** the broker got a positive `max_order_notional`:

```python
import os
from vietquant.adapters.base import AdapterError
from vietquant.adapters.binance_usdm import BinanceUsdmBroker

os.environ.pop("VIETQUANT_ALLOW_MAINNET", None)
for kwargs in ({}, {"network": "mainnet", "max_order_notional": 100}):
    try:
        b = BinanceUsdmBroker(**kwargs)
        print("ok:", b.network, b._base, b._ws_base)
    except AdapterError as exc:
        print("refused:", exc)
os.environ["VIETQUANT_ALLOW_MAINNET"] = "1"
try:
    BinanceUsdmBroker(network="mainnet")
except AdapterError as exc:
    print("refused:", exc)
```

```text
ok: testnet https://demo-fapi.binance.com wss://demo-fstream.binance.com
refused: mainnet trading is off: set VIETQUANT_ALLOW_MAINNET=1 to allow it (real money), and pass a positive max_order_notional
refused: mainnet trading needs a positive max_order_notional
```

`max_order_notional` also works on the testnet. The broker checks the notional **before it signs anything**, at the worst price the order can execute at: a buy limit at its price, a sell limit at `max(limit, mark)` (a marketable sell fills at the book, not at its low limit), a market order at the public `premiumIndex` mark price plus 3 % (the `PERCENT_PRICE` bound of BTCUSDT and ETHUSDT, captured 2026-12-08). An order above the cap becomes a `REJECTED` `OrderEvent` with reason `max_order_notional: ...` and is never sent. If no usable mark price is available (a timeout of `premiumIndex` included) the order is not sent and a plain `AdapterError` that says so is raised: a refusal, not an unknown outcome. The same holds when the dead man's countdown of a symbol traded for the first time cannot be armed.

**The hosts must agree with the network.** `base_url` and `ws_url` are checked at construction, fail closed: with `network="testnet"` only `demo-fapi.binance.com`, `demo-fstream.binance.com`, `testnet.binancefuture.com` and `stream.binancefuture.com` are accepted (the hosts named by the pages read), and the URLs must be `https` / `wss`. A mainnet host (`fapi.binance.com`, `fstream.binance.com`) or any unknown host raises unless `network="mainnet"`, which needs `VIETQUANT_ALLOW_MAINNET=1` and a positive cap as above. A `testnet` label can therefore not send signed requests to a real-money host. Only a testnet broker declares `paper_trading`; a mainnet broker's `info` says `False`.

### Orders

| `OrderRequest` | Binance parameter |
|---|---|
| `order_type="limit"` + `time_in_force` `gtc` / `ioc` / `fok` | `type=LIMIT`, `timeInForce=GTC` / `IOC` / `FOK` |
| `time_in_force="post_only"`, or a `gtc` limit tagged post-only (`base.is_post_only`: tag `post_only` = `1`/`true`/`yes`/`on`; the OMS sets it for every post-only order) | `timeInForce=GTX` (good till crossing) |
| `order_type="market"` | `type=MARKET` |
| reduce-only order (`base.is_reduce_only`: tag `reduce_only` = `1`/`true`/`yes`/`on`, any case) | `reduceOnly=true` (One-way Mode only) |
| `client_order_id` | `newClientOrderId`, `^[.A-Z:/a-z0-9_-]{1,36}$` |

`day` orders do not exist on Binance and raise `ValueError` (a node refuses a `day` limit before it reaches the broker, from `ProviderInfo.time_in_force`), as does anything else the venue would not accept (non-positive quantity, a limit order without a price). `newOrderRespType=ACK` is used; acceptance, fills and cancels come from the user data stream. Signing follows the page: HMAC SHA256 over the query string, `recvWindow` (5000 by default) and `timestamp` before `signature`, which is last. The timestamp is corrected by the offset to `GET /fapi/v1/time` measured at `connect`. Parameter values are checked to need no percent-encoding, so the signed text is the text on the wire.

```python
from decimal import Decimal
from vietquant.adapters import binance_usdm_wire as w
from vietquant.adapters.base import OrderRequest
from vietquant.core.domain import Side

order = OrderRequest(client_order_id="vq-0001", instrument="BINANCE_USDM:BTCUSDT", side=Side.SELL,
                     quantity=Decimal("0.010"), order_type="limit", price=Decimal("47100.0"),
                     time_in_force="post_only", tags={"reduce_only": "1"})
print(w.order_params(order))
docs = {"symbol": "BTCUSDT", "side": "BUY", "type": "LIMIT", "quantity": "1", "price": "9000", "timeInForce": "GTC"}
print(w.signed_query("2b5eb11e18796d12d88f13dc27dbbd02c2cc51ff7059765ed9821957d82bb4d9", docs,
                     timestamp_ms=1591702613943))
```

```text
{'symbol': 'BTCUSDT', 'side': 'SELL', 'quantity': '0.010', 'newClientOrderId': 'vq-0001', 'newOrderRespType': 'ACK', 'type': 'LIMIT', 'price': '47100.0', 'timeInForce': 'GTX', 'reduceOnly': 'true'}
symbol=BTCUSDT&side=BUY&type=LIMIT&quantity=1&price=9000&timeInForce=GTC&recvWindow=5000&timestamp=1591702613943&signature=3c661234138461fcc7a7d8746c6558c9842d4e10870d2ecbedf7777cad694af9
```

The second line is the signature printed on Binance's General info page for the same parameters (the key is the page's own example key).

### Errors and rejections

- A venue refusal (HTTP 400 with a code such as `-2019` insufficient margin, or a filter failure) becomes an `OrderEvent` `REJECTED` with reason `"<code>: <message>"`. `-5022` (a post-only order that would have taken liquidity) and `-5021` (an FOK order that could not fill) are the order's own outcome: they carry `reason_code` `would_take` and `no_match`, and the node's reject rate does not count them (see [the broker contract](live-crypto.md#the-broker-contract-the-node-uses)).
- Request problems raise `AdapterError` with a hint: `-1021` clock, `-1022` signature, `-2014` / `-2015` key, `-1003` / `-1015` / HTTP 418 / 429 rate limits.
- **A timeout, a connection reset, any HTTP 5xx (for example 503 "Unknown error", `-1006` / `-1007`) or a success reply that is not valid JSON means the execution status is unknown.** `submit` raises `UnknownOutcome` and keeps the order known (so `cancel` works). The node then asks `order_status(order)` (`GET /fapi/v1/order` by `origClientOrderId`; `-2013` means the venue has no such order) after 0.5, 1, 2 and 4 seconds without resending the order. A sequence of `-2013` replies cannot rule out a late acknowledgement or execution: the order remains unresolved. Check both orders and fills before retrying.
- `connect` refuses an account in **Hedge Mode** (`GET /fapi/v1/positionSide/dual`): `reduceOnly` cannot be sent there and positions are per side.

### Cancel, open orders, positions, account

| Call | Endpoint |
|---|---|
| `cancel(client_order_id)` | `DELETE /fapi/v1/order` with `origClientOrderId`; the symbol is remembered from `submit` or `restore_orders`, or found in `openOrders` |
| `restore_orders(orders)` | no request: the node passes the orders its journal still holds as working when it starts; their symbols join missed-fill recovery and the dead man's switch, and their journaled order ids name recovered trades |
| `cancel_all(instrument=None)` | `DELETE /fapi/v1/allOpenOrders` per symbol (it requires one); without an instrument the symbols come from `openOrders`. Every symbol is attempted; failures are raised once at the end, naming each symbol |
| `open_orders(instrument=None)` | `GET /fapi/v1/openOrders`, as `OrderEvent` snapshots |
| `positions()` | `GET /fapi/v3/positionRisk`, signed `PositionEvent`s (positive long, negative short), flat rows skipped |
| `account()` | `GET /fapi/v3/account`: `cash` = `totalWalletBalance`, `equity` = `totalMarginBalance`, `buying_power` = `availableBalance`, `margin_used` = `totalInitialMargin` |
| `order_status(order)` | `GET /fapi/v1/order` by `origClientOrderId`; `None` for `-2013` |
| `dead_man(seconds, instruments=())` | `POST /fapi/v1/countdownCancelAll` (weight 10) per traded symbol and per listed instrument, as a heartbeat (`run.dead_man_s`, default 60 s on testnet and live, a beat every `seconds / 3`; at least 10 s); a symbol traded for the first time is armed before its first order is sent, and `None` stops every countdown |
| `reconcile_open_orders(ids)` | compares your tracked client ids with `open_orders()` and returns readable differences (counted as `reconcile_mismatches`) |

### User data stream

`connect` starts a user data stream: `POST /fapi/v1/listenKey`, then a WebSocket to `<ws>/private/ws/<listenKey>`. A keepalive `PUT` runs every 30 minutes (the key lives 60 minutes). If the key is lost (`-1125`, a failed ping twice, or a `listenKeyExpired` event) the broker takes a new key, reconnects and emits a `LogEvent`; after any reconnect events in the gap are lost, which the `LogEvent` (data `state` = `reconnected`) says. The broker fetches the missed fills itself: `GET /fapi/v1/userTrades` per traded symbol from the last trade id it saw (when it saw none: from just after the first `positions()` snapshot after `connect`, which the node seeds its ledger from, so a trade that snapshot already holds is not reported again; from the connect time when no snapshot was taken), mapped to client order ids through the order ids of the stream (or `GET /fapi/v1/order` by `orderId`) and emitted as fills; the OMS drops a trade it already booked. A node answers the marker with a reconcile pass for orders and positions. If the stream fails 5 times in a row the broker emits an error `LogEvent` and `events()` raises `AdapterError`, which arms the kill switch of a node. The WebSocket URL carries the `listenKey` in its path, so error text and events name the stream (`binance-usdm-testnet user data stream`) and never the URL.

| Event | Result |
|---|---|
| `ORDER_TRADE_UPDATE` | `OrderEvent` (`NEW` → `ACCEPTED`, partial, filled, canceled, expired with the documented `er` reason; an expiry the order asked for carries `reason_code` `would_take` for a `GTX` limit with `er` 0, `no_match` for an `IOC` or `FOK` limit with `er` 0 or 2, and `self_trade` for `EXPIRED_IN_MATCH` or `er` 1 or 3). A `TRADE` also gives a `FillEvent` with `price` `L`, `quantity` `l`, `trade_id` `t`, `liquidity` `maker` when `m` is true, and `fee` = the commission `n` as the venue reports it (a rebate stays negative). |
| `ACCOUNT_UPDATE` | `AccountEvent` per balance (`cash` and `equity` are the wallet balance `wb`, `buying_power` is the cross wallet balance `cw`; the stream has no margin equity, read `account()`), `PositionEvent` per position (`realized_pnl` = `cr`), and an info `LogEvent` for a `FUNDING_FEE`. |
| `MARGIN_CALL`, `listenKeyExpired` | warning / error `LogEvent` |

A commission in an asset that cannot be converted (BNB, when fee burn is on) gives fee `0` and a warning `LogEvent` with the asset and amount; no price is invented. Liquidation and ADL orders (`c` starting `autoclose-` or `adl_autoclose`) are decoded too; they are not your client ids.

## Diagnostics

Both modules are instrumented with [`vietquant.diagnostics`](diagnostics.md) (off unless `VIETQUANT_DIAG=1` or `diag.enable()`):

| Component | Metric |
|---|---|
| `binance_usdm_wire` | `decode`, `decode_user`, `book_feed` timings; `book_gaps` counter |
| `binance_usdm` | `messages`, `reconnects`, `book_resyncs`, `orders_submitted`, `rejects`, `cap_rejects`, `reconcile_mismatches` counters; `feed_lag_ns` gauge; `snapshot_fetch`, `submit_ack` (submit → HTTP ack), `rest` timings; handled errors in `user_stream`, `keepalive`, `decode_user` |

A 20 second live run of all four channels on BTCUSDT and ETHUSDT, 2026-12-08, with `diag.report()`:

```text
{'trade': 784, 'book': 2, 'quote': 20040, 'book_delta': 42193, 'funding': 40} log events: []
layer    calls  errors  time    share 
engines  21254  0       2.65 s  100.0%

layer    component                             operation       calls  errors  total      mean       p50<=      p99<=      max      
engines  vietquant.adapters.binance_usdm       rest            7      0       2.02 s     288.60 ms  268.44 ms  836.60 ms  836.60 ms
engines  vietquant.adapters.binance_usdm_wire  book_feed       381    0       278.94 ms  732.1 us   1.05 ms    3.88 ms    3.88 ms  
engines  vietquant.adapters.binance_usdm       snapshot_fetch  2      0       263.99 ms  132.00 ms  132.49 ms  132.49 ms  132.49 ms
engines  vietquant.adapters.binance_usdm_wire  decode          20864  0       89.24 ms   4.3 us     4.1 us     32.8 us    56.6 us  

engines  vietquant.adapters.binance_usdm  book_resyncs  2    
engines  vietquant.adapters.binance_usdm  messages      21245

engines  vietquant.adapters.binance_usdm  feed_lag_ns  4.1306e+07  3.9711e+07  2.90401e+08  20864  
```

Decoding costs about 4 µs per message, a diff about 0.7 ms, and the REST snapshot (1000 levels) about 130 ms; `feed_lag_ns` is the local receive time minus the exchange timestamp, so it includes any clock offset between this machine and Binance.

## Portability and self-tests

`vietquant layers deps vietquant.adapters.binance_usdm_wire` lists what the core needs: `adapters._crypto`, `adapters.base`, `adapters.binance` (the shared `sign` helper and, for the shell, `parse_error`; it brings `adapters._http` with it), `core.domain`, `diagnostics` and `runtime.events`, all standard library. The WebSocket library (`live` extra) is imported only when a stream starts.

Both classes have `selftest()`, a `staticmethod` that runs offline and returns a list of problems (empty is healthy): the documented signature example, the book rules (drop, straddle, `pu` gap, crossed book), decoding of every stream and user-data message, order building, and for the broker the mainnet gate.

```python
from vietquant.adapters.binance_usdm import BinanceUsdmBroker, BinanceUsdmData

print("selftest:", BinanceUsdmData.selftest(), BinanceUsdmBroker.selftest())
```

```text
selftest: [] []
```

## Verification

Run on 2026-12-08 against the public mainnet endpoints, keyless; no signed request was sent to mainnet.

- **Streams.** A 99 s recording (03:58:54Z to 04:00:34Z) of `/public` (`depth@100ms`, `bookTicker`) and `/market` (`aggTrade`, `markPrice@1s`) for BTCUSDT and ETHUSDT: 89,977 public and 3,629 market messages, all decoded (88,032 `QuoteTick`, 3,431 `TradeTick`, 198 `FundingEvent`).
- **Book sync.** Seeded with a 1000-level REST snapshot taken after the stream started: 974 BTCUSDT diffs and 971 ETHUSDT diffs, **0 breaks of the `pu` chain, 0 gaps** and no resync; 16 and 18 buffered diffs were older than the snapshot and were dropped by rule 2. After every applied diff the local best bid and offer, with sizes, equalled the last `bookTicker` at or below that diff's `u`: 958 of 958 for BTCUSDT and 953 of 953 for ETHUSDT. (A second snapshot at the end could not be compared level by level: its id falls inside a diff, and a 1000-level snapshot does not contain levels that were deeper than level 1000 when it was taken.)
- **Live shell.** The `BinanceUsdmData` stream ran for 25 s and for 20 s with all four channels and produced no `LogEvent`; the bars, funding history (8 h spacing), `fundingInfo`, `exchangeInfo` rules and a first `BookSnapshot` per symbol worked as shown above.
- **Testnet host.** `demo-fapi.binance.com` answers `time`, `premiumIndex` and `depth`; `demo-fstream.binance.com` serves `/public` and `/market` routed streams and the unrouted path. A connection to `/private/ws/<invalid key>` is accepted and stays silent; no key was involved.
- **Not run.** No testnet keys were in the environment, so order placement, cancels, `openOrders`, `positionRisk`, `account`, the `listenKey` calls and the private stream were **not run**. They are tested against fakes that follow the documented shapes; the user-data fixtures are synthetic. Treat the first demo run as the real test.

## Limits

- One-way position mode only; no stop, trailing or conditional orders (Binance moved them to algo orders), no batch orders, no order modification.
- The testnet hosts differ between Binance's pages: the general info page names `demo-fapi.binance.com` and `demo-fstream.binance.com` (the defaults), the catalog page lists `testnet.binancefuture.com` and `stream.binancefuture.com`, which also answered on 2026-12-08. Pass `base_url=` and `ws_url=` to choose.
- The private stream URL, `<ws>/private/ws/<listenKey>`, follows the User Data Streams page; the change notice also describes `?listenKey=...&events=...`. Which one a given host needs was not checked with a key.
- `exchangeInfo` has no symbol parameter: each `rules` / `symbol_info` call downloads every contract (weight 1). Cache the result if you call it for many symbols.
- The local book holds the snapshot's levels plus every level a diff touches. Levels deeper than the snapshot that never change are unknown, so use the book near the touch, not at its far edge.
- Fees in the rules are the `crypto.perp` profile defaults; the broker reports the real commission on each fill.
- Binance is blocked from some countries (HTTP 451). Simulation and testnet results are not live execution.
