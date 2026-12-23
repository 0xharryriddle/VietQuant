---
description: "Hyperliquid perpetuals in VietQuant: public market data (trades, quotes, books, funding), REST history and rules, and a broker that signs orders in pure Python, runs on the testnet by default and refuses mainnet without two explicit opt-ins."
---

# Hyperliquid perpetuals

Two classes in `vietquant.adapters.hyperliquid` connect VietQuant to Hyperliquid's perpetual futures:

| Provider name | Class | What it is |
|---|---|---|
| `hyperliquid` | `HyperliquidData` | Keyless market data: `trades`, `quotes`, `book` and `funding` streams, plus REST `bars`, `funding_history`, `rules`, `book` and `funding`. |
| `hyperliquid-testnet` | `HyperliquidBroker` | Signed orders, cancels and a user stream. `network="testnet"` is the default. |

The venue is `HYPERLIQUID` and instruments are `HYPERLIQUID:BTC`. The market profile is `crypto.perp` (see [Markets](markets.md)). The events are the normal [runtime events](live.md): `TradeTick`, `QuoteTick`, `BookSnapshot` / `BookDelta`, `FundingEvent`, `OrderEvent`, `FillEvent`, `PositionEvent`, `AccountEvent` and `LogEvent`.

The code is split in three so any part can be lifted out ([Layers](layers.md)):

| Module | Role | Imports |
|---|---|---|
| `hyperliquid_wire.py` | **Sans-IO core**: every decoder, the book and fill state machines, the request and action builders, the msgpack encoder and L1 signing. No network, no asyncio, no clock reads; time is a parameter. | standard library, `vietquant.runtime.events`, `vietquant.diagnostics`, `eth_sign`, `_crypto` |
| `eth_sign.py` | **Pure Python Keccak-256, secp256k1 ECDSA (RFC 6979) and EIP-712.** Imports nothing from VietQuant. | standard library |
| `hyperliquid.py` | **I/O shell**: HTTP, websockets, heartbeats, the rate-limit budget, the user stream and the diagnostics around the core. | the two above, `adapters._http`, `adapters._ws` |

`vietquant layers deps vietquant.adapters.hyperliquid_wire` lists six modules and no third-party package. Only `stream` and the broker's user stream need the `live` extra (`websockets`). `HyperliquidData.selftest()` and `HyperliquidBroker.selftest()` run offline and return the problems found (an empty list is healthy).

!!! note "Provider registration"
    The two names above are registered by the integrator in `vietquant.adapters.__init__` (`_BUILTIN`). Until then, build the classes directly as shown below.

## Sources

Every URL, field, limit and rule below comes from a page read on 2026-12-08, or from a public response captured that day (said where it matters).

- [API](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api) and its pages: [Info endpoint](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint) and [Perpetuals](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint/perpetuals) (`meta`, `metaAndAssetCtxs`, `l2Book`, `candleSnapshot`, `fundingHistory`, `clearinghouseState`, `frontendOpenOrders`, `orderStatus`), [Exchange endpoint](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/exchange-endpoint) (`order`, `cancel`, `cancelByCloid`, `scheduleCancel`, `expiresAfter`), [Websocket](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket), [Subscriptions](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket/subscriptions), [Post requests](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket/post-requests), [Timeouts and heartbeats](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket/timeouts-and-heartbeats), [Asset IDs](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/asset-ids), [Tick and lot size](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/tick-and-lot-size), [Nonces and API wallets](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/nonces-and-api-wallets), [Signing](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/signing), [Rate limits and user limits](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/rate-limits-and-user-limits), [Error responses](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/error-responses), [Optimizing latency](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/optimizing-latency), [Notation](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/notation).
- [Funding](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding) (paid every hour, one eighth of the 8-hour rate), [Fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees) (perps tier 0: taker 0.045%, maker 0.015%) and the [testnet faucet](https://hyperliquid.gitbook.io/hyperliquid-docs/onboarding/testnet-faucet).
- The official Python SDK, [hyperliquid-dex/hyperliquid-python-sdk](https://github.com/hyperliquid-dex/hyperliquid-python-sdk) (version 0.24.1, `master` of 2026-12-04): `hyperliquid/utils/signing.py` (`action_hash`, `construct_phantom_agent`, `l1_payload`, `sign_l1_action`, `float_to_wire`, `order_request_to_order_wire`, `order_wires_to_order_action`), `hyperliquid/exchange.py` (`bulk_orders`, `bulk_cancel`, `bulk_cancel_by_cloid`, `schedule_cancel`, `_post_action`, `_slippage_price`) and `tests/signing_test.py`.

Three behaviours the documentation does not state were **observed on the public API on 2026-12-08**: the first `trades` message after a subscription replays up to 30 recent trades whatever their age (months for an idle coin); `userFills` rows and `frontendOpenOrders` rows carry the client order id `cloid`; a subscription to an unknown coin makes the server drop the connection without a close frame.

## Market data

```python
from vietquant.adapters.hyperliquid import HyperliquidData

data = HyperliquidData()          # mainnet public endpoints, no key
async for event in data.stream(["BTC", "ETH"], ["trades", "quotes", "book", "funding"]):
    ...
```

| Channel | Subscription | Event |
|---|---|---|
| `trades` | `trades` | `TradeTick` (`aggressor` is the taker side, `trade_id` is `"<time>:<tid>"`) |
| `quotes` | `bbo` | `QuoteTick` (`ts_event` is the block time; an empty side is `None` with size 0) |
| `book` | `l2Book` (default) or `l2` | `BookSnapshot`, and with `l2` then `BookDelta` |
| `funding` | `activeAssetCtx` | `FundingEvent` |

Symbols are coin names: `"BTC"`, `"kPEPE"`, or `"HYPERLIQUID:BTC"`. Only the first perp dex is supported; builder-deployed `dex:COIN` perps and spot pairs raise. Coins are checked against `meta` before anything is subscribed, because a subscription to an unknown coin makes the server drop the connection.

**Books.** `l2Book` pushes a whole book (at most 20 levels a side) each time, so there is no delta state to corrupt; `BookSnapshot.sequence` is a per-coin counter that survives reconnects. It is documented as pushed on blocks at least 0.5 s apart, but on 2026-12-08 a quiet minute gave one push per coin every 3 to 12 seconds. For block-rate data use `HyperliquidData(book_source="l2")`: the first message is a snapshot, every later one a diff that the core applies exactly as documented (remove the levels at the indexes in `r`, then add or replace the levels in `l` by price), emitted as one `BookDelta` per changed level. The 2026-12-08 capture is the check: rebuilt `l2` books equal the `l2Book` pushes of the same block time, level for level, at every comparison point (`test_captured_l2_diffs_rebuild_the_l2book_snapshots_exactly`).

A book that is crossed or unordered, an `l2` diff that does not fit the previous book, and a diff that removes a level that is not there all emit a warning `LogEvent`, count `book_resync` and make the shell reconnect for a fresh snapshot; a book whose time goes backwards is dropped (`book_out_of_order`). Five resyncs within a minute stop the stream with `AdapterError` instead of reconnecting in a loop (the exchange allows 30 new connections a minute).

**Trades.** The first `trades` message after a subscription is a history snapshot. On the first connection its trades are decoded and dropped; after a reconnect the ones not seen before are emitted, which fills the gap, and duplicates by `tid` never come out (`snapshot_trades_skipped`, `trade_duplicates`).

**Funding.** `activeAssetCtx` carries `funding` (the current **hourly** rate as a fraction), `markPx`, `oraclePx` (the index price) and `openInterest`, and no timestamp. `FundingEvent.ts_event` therefore equals `ts_init`, `interval_ns` is one hour, and `next_funding_ns` is the next top of the UTC hour (funding is paid on the hour). An event is emitted only when funding, mark, oracle or open interest changed. In a 60 s run it fired 66 times for two coins.

**Reconnects.** The shell uses `_ws.stream_messages` (a connection that delivers nothing is retried with a growing, jittered delay); after every reconnect it resets the core, emits a warning `LogEvent` and the subscription acknowledgements bring fresh snapshots. It sends `{"method": "ping"}` every 25 s (the server closes a connection that has been quiet for 60 s) on top of the websocket library's own pings.

## REST

All calls go through a sliding one-minute weight budget (default 1000, the documented limit is 1200 per IP): `l2Book`, `allMids`, `clearinghouseState` and `orderStatus` weigh 2, other info requests 20, plus the documented extra weight per 20 returned rows (`fundingHistory`) or 60 (`candleSnapshot`). A wait is counted as `rate_limit_waits`; HTTP 429 raises with an explanation.

```python
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from vietquant.core.domain import Side

data = HyperliquidData()
rules = data.rules("BTC")
print(rules.id, rules.lot_size, [(str(b), str(t)) for b, t in rules.ticks.steps])
print(rules.check_order(Side.BUY, Decimal("0.001"), Decimal("47041.5"), None))
```

```text
crypto.perp.btc 0.00001 [('0', '0.1'), ('1E+4', '1')]
price 47041.5 is not on the tick grid (1)
```

`rules` turns the documented price rule into a tick ladder: a price has at most 5 significant figures and at most `6 - szDecimals` decimals, and integer prices are always valid, so the tick depends on the price (BTC, `szDecimals` 5: 0.1 below 10,000 and 1 from there; ETH, `szDecimals` 4: 0.01, 0.1 from 1,000, 1 from 10,000). The lot is `10 ** -szDecimals`. The fee is tier 0: taker 4.5 bps, and maker 1.5 bps for a resting order that is filled (`FeeSchedule.maker_bps`) and the margin is 1 over the asset's maximum leverage; margin tiers are not modelled. `wire.price_error` and `wire.size_error` apply the same rule to one order and say why it fails.

```python
now = datetime.now(UTC)
bars = data.bars("BTC", "1m", now - timedelta(minutes=5), now)
for i in range(len(bars)):
    print(bars["symbol"][i], bars["ts"][i].isoformat(), bars["open"][i], bars["high"][i],
          bars["low"][i], bars["close"][i], bars["volume"][i])
```

```text
BTC 2026-12-08T04:21:00+00:00 47069.0 47149.0 47068.0 47120.0 8.87854
BTC 2026-12-08T04:22:00+00:00 47121.0 47141.0 47108.0 47108.0 9.16315
BTC 2026-12-08T04:23:00+00:00 47109.0 47109.0 47080.0 47100.0 4.4378
BTC 2026-12-08T04:24:00+00:00 47100.0 47109.0 47079.0 47103.0 3.53098
BTC 2026-12-08T04:25:00+00:00 47099.0 47100.0 47066.0 47081.0 4.96595
```

`bars` is the `DataProvider` table (`symbol, ts, open, high, low, close, volume`), `ts` being the **close** of the bar in UTC (`T + 1 ms` of the venue's candle) and volume in base units. The forming candle is never returned. The intervals are the documented `1m 3m 5m 15m 30m 1h 2h 4h 8h 12h 1d 3d 1w 1M`. `candleSnapshot` returns at most the latest 5000 candles of the window, and older candles of a fine interval are gone: 1m candles from 30 to 40 days ago come back as `[]` (captured). So `bars` raises `AdapterError` when the answer is empty or exactly 5000 candles that start after the requested start; `allow_partial=True` accepts the shorter or empty result. On 2026-12-08 a 30-day 1m request failed with "keeps only the latest 5000 1m candles; the earliest returned opens 2026-12-04 17:05Z", while 1h candles for 100 days (2400 rows) and 1d candles for 30 days (30 rows) were complete.

```python
for event in data.funding_history("ETH", now - timedelta(hours=3), now):
    print(event.instrument, event.ts_event, event.rate, event.settled, event.interval_ns)
```

```text
HYPERLIQUID:ETH 1796695200063000000 0.0000125 True 3600000000000
HYPERLIQUID:ETH 1796698800044000000 0.0000125 True 3600000000000
HYPERLIQUID:ETH 1796702400046000000 0.0000053232 True 3600000000000
```

`funding_history` returns the paid hourly rates as `FundingEvent(settled=True)`, oldest first, and pages through the 500-row responses by starting each page one millisecond after the last row (30 days of BTC gave 720 rows in two requests). `book(symbol)` returns the current `l2Book` as a `BookSnapshot`, `funding(symbols)` the current rate, mark, oracle and open interest of every perp or of the ones asked for.

## Broker

```python
import asyncio
from decimal import Decimal
from vietquant.adapters.base import OrderRequest
from vietquant.adapters.hyperliquid import HyperliquidBroker
from vietquant.core.domain import Side

async def main():
    broker = HyperliquidBroker()                       # testnet
    await broker.connect()
    await broker.submit(OrderRequest(
        client_order_id="strategy-1/0001", instrument="HYPERLIQUID:BTC", side=Side.BUY,
        quantity=Decimal("0.001"), order_type="limit", price=Decimal("40000"),
        time_in_force="post_only"))
    async for event in broker.events():                # OrderEvent, FillEvent, LogEvent
        print(event)
```

**Credentials** come from `credential()`: `HYPERLIQUID_TESTNET_PRIVATE_KEY` (the signing key) and optionally `HYPERLIQUID_TESTNET_ACCOUNT_ADDRESS` (the account the key trades for; the signer's own address when absent, or `vault_address` when one is given). Use an API wallet key: it signs but cannot withdraw. The documentation warns that account queries and user subscriptions must use the account address, never the API wallet's, so the broker reads state for the account address. The mainnet pair is `HYPERLIQUID_MAINNET_PRIVATE_KEY` and `HYPERLIQUID_MAINNET_ACCOUNT_ADDRESS`. The key is never logged, printed, stored in an event or put in an exception message, and the broker's `repr` shows only the network and the account.

**Networks.** `network="testnet"` (`api.hyperliquid-testnet.xyz`) is the default. The hosts must agree with the network: on testnet `base_url` and `ws_url` must point at `api.hyperliquid-testnet.xyz`, on mainnet at any other host (for example a local TLS test server), and both must be `https` / `wss`; anything else raises `ValueError` at construction. Only a testnet broker declares `paper_trading`; a mainnet broker's `info` says `False`. `network="mainnet"` raises `AdapterError` at construction unless the environment has `VIETQUANT_ALLOW_MAINNET=1` **and** the broker got a positive `max_order_notional`. The cap applies on every network it is given to and is checked before an order is signed. An order is valued at the worst price it can execute at: a buy at its limit (a market buy at the slipped price), and a sell or any reduce-only order at the larger of its price and the current mid from `allMids`, because a sell priced below the market still fills at the bids. If the cap is set and no market price is known the order is refused, never waved through. An order above the cap becomes a `REJECTED` event and nothing is signed. Tests never use mainnet.

**Orders.**

- `order_type="limit"` with `time_in_force` `gtc`, `ioc` or `post_only` (Hyperliquid's `Alo`, cancelled instead of matching). A `gtc` limit tagged post-only (`vietquant.adapters.base.is_post_only`: `tags["post_only"]`, which the OMS sets for every post-only order) is sent as `Alo` too. `day` and `fok` do not exist on the venue and are rejected; a node refuses such a limit before it reaches the broker (`ProviderInfo.time_in_force`).
- `order_type="market"` is sent as an `Ioc` limit `slippage` (default 5%) beyond the mid price from `allMids`, rounded to the price rule, as the SDK's `market_open` does.
- Reduce-only is read through `vietquant.adapters.base.is_reduce_only(order)` (`tags["reduce_only"]` of `1`, `true`, `yes` or `on`, any case; the OMS sets it for every reduce-only order).
- `client_order_id` maps to the 128-bit `cloid`: an id that already is `0x` plus 32 hex digits is used as it is; any other id is hashed (the first 16 bytes of its SHA-256), the same id always giving the same `cloid`, and the broker keeps the reverse map while it runs.
- Prices and sizes must already satisfy the tick and lot rule. They are **refused, never rounded**: a refused order is a `REJECTED` `OrderEvent` with the reason, before anything is signed. The exchange's own per-order errors (`"Order must have minimum value of $10."`, `"Post only order would have immediately matched..."`) also become `REJECTED` events with the exchange's text. The post-only one, and `"Order could not immediately match against any resting orders."` for an `ioc` limit, are the order's own outcome: they carry `reason_code` `would_take` and `no_match`, as the stream's `badAloPxRejected` and `selfTradeCanceled` statuses carry `would_take` and `self_trade`, and the node's reject rate does not count them (see [the broker contract](live-crypto.md#the-broker-contract-the-node-uses)). Signature, network and rate-limit errors raise `AdapterError`; an `err` answer for a signature the exchange cannot attribute to a user says so ("the signer is not a registered user or API wallet of this network").
- `vault_address` trades for a vault or sub-account (the master or agent key signs and the address is part of the signed hash); `expires_after_ms` makes the exchange reject an order that reaches it later than that many milliseconds after signing. Nonces are strictly increasing milliseconds (`NonceSource`), as the nonce page advises.

**Events.** `submit` returns when the exchange answers; acceptance, fills and cancels arrive from the `orderUpdates` and `userFills` subscriptions as `OrderEvent` (state from the documented status strings: `open` accepted or partially filled, `filled`, every `...Canceled` and `...Rejected` status, `triggered`) and `FillEvent` (`fee` is the exchange's, a rebate negative; `liquidity` is `taker` when the fill `crossed`). A fill is matched to its order by `cloid` (the streams carry it), else by the `oid` from the order response; a fill that arrives before the response is parked for up to 3 s and released when the `oid` is bound, and an unclaimed one is released under its `oid` with a warning. The first `userFills` message of a subscription is a history snapshot: skipped on the first connection, replayed after a reconnect for the fills not seen.

**A submit whose answer is lost** (timeout, connection reset, HTTP 5xx, or a success reply that is not valid JSON) raises `UnknownOutcome` and leaves the order tracked: the order may be on the book. The node then asks `order_status(order)`, which reads `orderStatus` by `cloid`, and only a definite refusal (`status: err`, an error entry for the order, HTTP 4xx) is a rejection. A market order whose mid price cannot be read (timeout, no mid for the coin) is never signed: it raises a plain `AdapterError` that says the order was not sent, so the node records a refusal and does not hold the instrument. **If the user stream stops** (a non-network error; network drops reconnect for ever) `events()` raises, which arms the kill switch of a node. **Mid prices:** every sell, reduce-only and market order needs a mid for its notional check or its price; `allMids` is read once and reused for `mid_ttl_s` seconds (default 1). **Id maps:** `cloid` and `oid` of an order are forgotten after the order finished and 2,000 newer orders finished, so a late fill still resolves.

**After a restart** the node hands the orders its order journal still holds as working or unresolved to `restore_orders` before it connects: their fills and updates reach their client ids (through the `cloid` derived from the client id, or the journaled `oid`) and `cancel` addresses them.

**After a reconnect** the broker emits a warning, lets the snapshot replay the missed fills, and asks `orderStatus` for every order it still tracks; an order whose status changed meanwhile is emitted (`reconcile_mismatch`), and one the exchange does not know is reported in a warning.

**Other calls.** `cancel(client_order_id)` signs `cancelByCloid`; `cancel_all(instrument=None)` lists `frontendOpenOrders` and cancels by `oid` in batches of 100 (an order of an earlier run is found this way). Every batch is sent whatever the others returned; "never placed, already canceled, or filled" counts as success, and any other failure is collected and raised once at the end with how many cancels failed; `schedule_cancel(at_ms)` sets the exchange's `scheduleCancel` (at least 5 s ahead; the 10-a-day limit counts deadlines that passed and cancelled, not the moves of the deadline) and `None` clears it, and `dead_man(seconds)` is the heartbeat form the node calls (`run.dead_man_s`, default 60 s on testnet and live, re-armed every `seconds / 3`; at least 10 s; `None` clears it); `open_orders()`, `positions()` and `account()` read `frontendOpenOrders` and `clearinghouseState` for reconciliation. `account()` is USDC: `equity` is `accountValue`, `cash` the wallet balance (equity less unrealised PnL), `buying_power` the `withdrawable` and `margin_used` the `totalMarginUsed`. A position's `quantity` is the signed `szi`; `realized_pnl` is 0 because the state has none.

## Signing

Orders use the documented "L1 action" scheme: msgpack the action, append the nonce (8 bytes, big endian), a vault flag and address, and the optional `expiresAfter`; hash with Keccak-256; sign the EIP-712 message `Agent(string source, bytes32 connectionId)` of the domain `Exchange` (version 1, chain id 1337, zero verifying contract), where `source` is `"a"` on mainnet and `"b"` on testnet. The core has a minimal msgpack encoder for the types the actions use (`msgpack` itself is not needed) and signs through `eth_sign`.

```python
from decimal import Decimal
from vietquant.adapters import eth_sign, hyperliquid_wire as w

key = "0x0123456789012345678901234567890123456789012345678901234567890123"  # the SDK's test key
print(eth_sign.keccak256(b"abc").hex())
print(eth_sign.address_of(key))
action = w.order_action([w.order_wire(1, True, Decimal("100"), Decimal("100"), tif="Gtc")])
print(action)
sig = w.sign_l1_action(key, action, 0, mainnet=True)
print(sig)
print(w.recover_l1_signer(action, 0, sig, mainnet=True))
```

```text
4e03657aea45a94fc7d47ba826c8d667c0d1e6e33a64a036ec44f58fa12d6c45
0x14791697260E4c9A71f18484C9f997B308e59325
{'type': 'order', 'orders': [{'a': 1, 'b': True, 'p': '100', 's': '100', 'r': False, 't': {'limit': {'tif': 'Gtc'}}}], 'grouping': 'na'}
{'r': '0xd65369825a9df5d80099e513cce430311d7d26ddf477f5b3a33d2806b100d78e', 's': '0x2b54116ff64054968aa237c20ca9ff68000f977c93289157748a3162b6ea940e', 'v': 28}
0x14791697260E4c9A71f18484C9f997B308e59325
```

The signature is the one asserted by the SDK's own `tests/signing_test.py` (`test_l1_action_signing_order_matches`, mainnet), reproduced here byte for byte.

**How it was verified.** `tests/fixtures/hyperliquid/generate_signing_vectors.py` runs in a throwaway environment (`uv run --no-project --with hyperliquid-python-sdk==0.24.1 --with pycryptodome==3.24.1`) and freezes, with the versions (SDK 0.24.1, eth-account 0.13.7, eth-keys 0.8.0, eth-utils 5.3.1, msgpack 1.2.4, pycryptodome 3.24.1), into `signing_vectors.json`:

- 15 Keccak-256 digests around the 136-byte block boundary (pycryptodome and eth-utils agree);
- 30 ECDSA signatures, addresses included, for random keys and for edge keys and hashes (hash zero, `n - 1`, `n`, `n + 1`, all ones);
- 3 EIP-712 digests and signatures (the EIP's own `Mail` example, a nested/array/bytes example and a Hyperliquid user-signed action);
- msgpack bytes of 7 structures, and `float_to_wire` for 15 prices;
- 14 L1 actions (limit orders of every time in force, cloid, reduce-only, a spot asset id, a two-order batch with vault and `expiresAfter`, cancel by `oid`, cancel by `cloid`, `scheduleCancel` with and without a time), each with the msgpack bytes, the action hash and the mainnet and testnet signatures of two keys.

The tests rebuild every action with VietQuant's builders and compare them to the SDK's: same keys in the same order, same msgpack bytes, same hash, same `r`, `s`, `v`, and a recovered signer equal to the key's address. The generator reproduced the committed file exactly when it was run again.

**Limits of the signer.** It is Python big-integer code, **not constant time**, and a signature takes about 2.7 ms (measured). Use an API wallet key that cannot withdraw, keep it for testnet and small accounts, and move signing out of process for anything larger. `eth_sign` is validated against eth-account and pycryptodome only on the vectors above; it is not an audited library.

## Diagnostics

With `VIETQUANT_DIAG=1` (or `diagnostics.enable()`), the components are `vietquant.adapters.hyperliquid` (shell) and `vietquant.adapters.hyperliquid_wire` (core):

| Component | Kind | Names |
|---|---|---|
| wire | timing | `decode` (every message; exceptions counted as errors), `sign` |
| wire | counter | `book_resync`, `book_out_of_order`, `trade_duplicates`, `snapshot_trades_skipped`, `fill_duplicates` |
| wire | gauge, error | `feed_lag_ns` (local receive time minus exchange time), error `book_sync` |
| shell | timing | `info_request` (HTTP), `submit` (signed request to exchange answer, the submit-to-ack latency), `cancel`, `reconcile` |
| shell | counter | `messages`, `reconnects`, `rate_limit_waits`, `orders_submitted`, `rejects`, `reconcile_mismatch` |
| shell | gauge, error | `open_orders`; errors `decode`, `reconcile` |

A live report of a 60 s run for BTC and ETH (all four channels), captured 2026-12-08:

```text
components (top 20 by total time)
layer    component                            operation     calls  errors  total      self       mean       p50<=      p99<=      max
engines  vietquant.adapters.hyperliquid       info_request  2      0       696.40 ms  696.40 ms  348.20 ms  383.76 ms  383.76 ms  383.76 ms
engines  vietquant.adapters.hyperliquid_wire  decode        1384   0       39.32 ms   39.32 ms   28.4 us    16.4 us    349.8 us   349.8 us

counters
engines  vietquant.adapters.hyperliquid       messages                 1384
engines  vietquant.adapters.hyperliquid_wire  snapshot_trades_skipped  60

gauges
engines  vietquant.adapters.hyperliquid_wire  feed_lag_ns  3.32678e+08  2.21239e+08  8.61979e+08  1248
```

(Two streams ran together, `l2Book` and `l2`, which is why `messages` is the sum of both; the local feed lag measured on this machine was 0.22 to 0.86 s.)

## What was verified live, and what was not

Verified on 2026-12-08 against the public mainnet API, without keys:

- REST `meta`, `metaAndAssetCtxs`, `l2Book`, `candleSnapshot` (1m, 1h, 1d), `fundingHistory` (two pages for 30 days), and `frontendOpenOrders`, `clearinghouseState`, `orderStatus`, `userFills` of a public market-maker address (stored with its address replaced);
- a 60 s websocket capture for BTC and ETH of `l2Book`, `l2`, `trades`, `bbo` and `activeAssetCtx` (1,422 messages), replayed through the core with no error and no resync; and a 60 s run of `HyperliquidData.stream` with all four channels and `book_source="l2Book"` next to a second stream with `book_source="l2"`: 12 `BookSnapshot`, 916 `QuoteTick`, 186 `TradeTick` and 66 `FundingEvent` in the first, 2 `BookSnapshot` and 4,957 `BookDelta` in the second, no decode error;
- a 45 s capture of the `orderUpdates` and `userFills` streams of a public account (111 and 12 messages), to see the real shapes.

**Not run:** any signed request. No order, cancel or other signed request was sent to the testnet (no testnet keys were available) or to mainnet, so `submit`, `cancel`, the exchange's answer shapes (taken from the documentation) and the user stream's behaviour for your own account are tested against fakes and the SDK's vectors only.

Fixtures in `tests/fixtures/hyperliquid/` (captured 2026-12-08 unless said): `ws_market_btc_2026-12-08.jsonl`, `ws_user_2026-12-08.jsonl`, `info_2026-12-08.json` (public, trimmed, addresses replaced by placeholders), `signing_vectors.json` (generated by the reference implementations) and `generate_signing_vectors.py`.

## Limits

- First-dex perpetuals only: no builder-deployed (HIP-3) perps, no spot, no TP/SL or trigger orders, no TWAP, no `modify`.
- `clearinghouseState` is the standard perp account. Under a unified account or portfolio margin the documentation says the spot balances hold the trading balance, and `account()` does not read them.
- Cancels do not use the `fast` flag: the SDK's `bulk_cancel` does not send it and its place in the signed hash was not verified.
- The book channel `l2Book` is slow in quiet markets; `l2` is block rate but its first message is a snapshot of 20 levels, so deeper levels are not seen. Neither carries the number of orders per level.
- `activeAssetCtx` has no exchange timestamp, so `FundingEvent.ts_event` is the local receive time, and `next_funding_ns` is derived from the clock.
- The fee in `rules` is the base tier; your tier, staking discount and referral differ. Margin tiers and the 1000-open-order limit are not modelled.
- A user stream message for an order from another process is reported under its `cloid` (or `oid`), because the broker cannot know the client id.
- A reconnect re-reads orders one request at a time inside the stream loop; with many tracked orders the stream pauses for that long.
