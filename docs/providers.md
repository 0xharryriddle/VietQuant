# Data and broker providers

`vietquant.adapters` connects the [event runtime](live.md) and the [data lake](lake.md) to real data feeds and brokers. Every adapter emits the same normalised events (`vietquant.runtime.events`: trades, quotes, books, bars, venue status, orders, fills) and returns history as a `Table` with bar-close timestamps, so strategies and storage never see a vendor format.

```python
from vietquant.adapters import get_provider, list_providers, provider_info

list_providers()
provider_info("binance").free_tier
data = get_provider("binance")
bars = data.bars("BTCUSDT", "1d", "2026-01-01", "2026-06-30")
```

Adapters import their optional dependencies only when used: streaming needs `vietquant[live]` (websockets, msgpack), `ccxt` and `yfinance` need `vietquant[providers]`.

## Catalogue

`verified` records exactly what was exercised against the real service and when; an empty entry means the adapter is tested offline against payloads that mirror the documented wire format only.

| Provider | Markets | History | Stream | Trading | Key | Verified live |
|---|---|---|---|---|---|---|
| `binance` | crypto spot | yes | trades, quotes, book, bars | – | no | 2026-11-20: klines, exchange info, 80 s WebSocket with book sync |
| `binance-testnet` | crypto spot | – | order and fill events | testnet | yes | signing and endpoints only; no orders placed; refuses any host but the testnet's |
| `binance-usdm` | crypto perpetuals (Binance USD-M) | yes | trades, quotes, book, funding, bars | – | no | 2026-12-08: klines, funding history, exchange info, 99 s WebSocket with book sync (0 gaps) |
| `binance-usdm-testnet` | crypto perpetuals (Binance USD-M) | – | order, fill, position and account events | testnet (mainnet behind `VIETQUANT_ALLOW_MAINNET=1` and an order cap) | yes | testnet public endpoints only; no orders placed |
| `hyperliquid` | crypto perpetuals (Hyperliquid) | yes | trades, quotes, book, funding | – | no | 2026-12-08: meta, candles, funding history, 60 s WebSocket (`l2Book` and `l2`) |
| `hyperliquid-testnet` | crypto perpetuals (Hyperliquid) | – | order, fill, position and account events | testnet (mainnet behind `VIETQUANT_ALLOW_MAINNET=1` and an order cap) | yes | signatures equal the official SDK's; no orders placed |
| `coinbase` | crypto spot | yes | trades, quotes, book, bars | – | no | 2026-11-20: candles, products, 80 s WebSocket |
| `kraken` | crypto spot | yes (latest 720 candles) | trades, quotes, book, bars | – | no | 2026-11-20: OHLC, 80 s WebSocket v2, book checksums |
| `ccxt` | crypto spot (any CCXT exchange) | yes | polled | – | no | 2026-11-20: binance, kraken, coinbase public endpoints |
| `yfinance` | US equities, FX, crypto | yes | – | – | no | 2026-11-20: AAPL 1d, EURUSD=X 1h |
| `stooq` | US equities, FX | daily | – | – | yes | keyless access is now blocked (see below) |
| `alpaca` | US equities | yes | trades, quotes, bars (IEX) | – | yes | – |
| `alpaca-paper` | US equities | – | order and fill events | paper | yes | – |
| `finnhub` | US equities, FX, crypto | Premium only | trades | – | yes | – |
| `oanda` | FX | yes | prices | – | yes | – |
| `oanda-practice` | FX | – | transactions | practice | yes | – |
| `fred` | macro series | `series()` | – | – | yes | – |
| `ssi` | HOSE, HNX, UPCoM, VN30F | yes | trades, quotes, book, bars, status | – | yes | – |
| `ssi-trading` | HOSE, HNX, UPCoM, VN30F | – | order and position events | live | yes | – |
| `dnse` | HOSE, HNX, UPCoM, VN30F | yes | trades, quotes, book, bars, status | – | yes | – |
| `dnse-trading` | HOSE, HNX, UPCoM, VN30F | – | order and position events | live (paper only with `sandbox=True`) | yes | – |
| `ssi-vn` | HOSE, HNX, UPCoM | reference and flow tables (no bars) | – | – | yes | – |
| `dnse-vn` | HOSE, HNX, UPCoM, VN30F | reference and flow tables (no bars) | – | – | yes | – |
| `vnstock` | HOSE, HNX, UPCoM, VN30F | yes | – | – | via vnstock | – |

`provider_info(name)` carries the free-tier limits, terms and documentation URLs, the environment variables and the extras for each entry.

## Credentials

Credentials are read from environment variables at call time and never written to events, logs or files. A missing variable raises `MissingCredentials` naming it.

| Provider | Variables |
|---|---|
| Alpaca | `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY` |
| Binance testnet | `BINANCE_TESTNET_API_KEY`, `BINANCE_TESTNET_API_SECRET` |
| Binance USD-M | testnet `BINANCE_USDM_TESTNET_API_KEY`, `BINANCE_USDM_TESTNET_API_SECRET`; mainnet `BINANCE_USDM_API_KEY`, `BINANCE_USDM_API_SECRET` |
| Hyperliquid | testnet `HYPERLIQUID_TESTNET_PRIVATE_KEY` (an API wallet key), optional `HYPERLIQUID_TESTNET_ACCOUNT_ADDRESS`; mainnet `HYPERLIQUID_MAINNET_PRIVATE_KEY`, `HYPERLIQUID_MAINNET_ACCOUNT_ADDRESS` |
| Finnhub | `FINNHUB_API_KEY` |
| OANDA | `OANDA_PRACTICE_TOKEN`, `OANDA_PRACTICE_ACCOUNT_ID` |
| FRED | `FRED_API_KEY` |
| Stooq | `STOOQ_API_KEY` |
| SSI FastConnect | `SSI_API_KEY`, `SSI_API_SECRET`; trading adds `SSI_PRIVATE_KEY` (base64 RSA key), `SSI_ACCOUNT`, `SSI_OTP`, optional `SSI_DEVICE_ID` |
| DNSE LightSpeed | `DNSE_API_KEY`, `DNSE_API_SECRET`; trading adds `DNSE_ACCOUNT_NO`, `DNSE_TRADING_TOKEN`, `DNSE_LOAN_PACKAGE_ID` |

Broker adapters for Alpaca and OANDA refuse any endpoint that is not the paper or practice environment, and the Binance spot testnet broker any host but the testnet's. The Binance USD-M and Hyperliquid brokers refuse hosts that disagree with their `network`; a mainnet broker of either declares `paper_trading=False`. SSI and DNSE trading adapters reach real brokerage accounts; the trading node only routes orders to them in `live` mode with an explicit acknowledgement (see [live trading](live.md)). The one exception is a DNSE broker created with `sandbox=True` (venue option `"sandbox": true`): it talks to the DNSE sandbox hosts and is the only DNSE broker that declares paper trading, so `paper` and `testnet` nodes accept it and refuse the default production hosts. `vietquant providers` shows the class declaration: `paper` for the testnet, paper and practice brokers, `yes` for `dnse-trading` and `ssi-trading`.

## Vietnam

- **SSI FastConnect** and **DNSE LightSpeed** are free APIs for account holders of each broker. Both need registration; neither offers a keyless endpoint (both answered `401` without credentials on 2026-11-20). The adapters follow the official developer documentation and SDKs, are tested against payloads that mirror their documented formats, and have **not** been run against the real services.
- **Units.** Feeds quote stock prices partly in thousands of VND. The adapters normalise to VND (points for VN30F and indices), matching the [market profiles](markets.md); SSI's scale factors are inferred from the documentation and can be overridden (`trade_price_scale`, `quote_price_scale`).
- **Instruments.** `HOSE:HPG`, `HNX:SHS`, `UPCOM:BSR`, `HNXDS:VN30F2612`. Bare symbols are rejected.
- **Venue status.** DNSE `security_definition` and SSI market messages become `StatusEvent`s with reference, floor and ceiling prices, which the risk engine uses for band checks. With the `status` channel the DNSE stream also follows the `session` channel of each product group and reads the current session (`GET /market/trading-session`) at start and after each reconnect (beside the messages, 3 s timeout; without a reply an instrument last reported in an auction is reported as trading, and a break, a close and a halt stay): auctions are `auction`, the lunch break `pre_open`, the end of trading `closed`. A restricted share (admin status RES or CR) trades only in auctions, so it stays `auction` while normal shares trade continuously. A halt (`HALT`, or sanction SUS, TFR or DTL) is never replaced by a session or an indicative price. SSI session flags map ATO and ATC to `auction`, LO to `trading`, HALT to `halted`, C to `closed` and BREAK to `pre_open`; a flag of the same day stays in force when that day's market data arrives. An unknown session event or flag changes nothing and is logged once, and so is a message that cannot be read: it is skipped, and the stream goes on. A session or flag of an earlier day says nothing about today.
- **Order types.** LO, ATO, ATC, MTL, MOK, MAK and PLO are mapped per venue; unsupported combinations are rejected before sending. Only day orders exist. A generic market order is MTL on HOSE, HNX and VN30F at both brokers. Every type but LO is sent with price 0 (PLO too); both brokers document this. DNSE conditional orders (STOP, OCO) and SSI conditional orders (FCO) placed elsewhere are logged once each and never become orders of the node.
- **Order identity.** DNSE orders carry no client id: the broker matches reports by the venue order id that the placement reply names. A report that arrives before that reply waits until the submits in flight have their answers (reports behind it wait too). After a restart the node hands the orders its journal still holds as working, with their venue ids, to the broker, so their later fills are booked and `cancel` reaches them. DNSE reports cumulative fills, so the broker reads each such order's update history once (`GET /accounts/{no}/executions/{orderId}`, right after the positions at start) and reports one fill per update at the time DNSE recorded it: what filled while the node was down is not booked again on top of the positions the ledger starts from (see [live trading](live.md#order-journal-and-restart)). An order whose placement reply was lost cannot be matched: check it at the broker. SSI fills are identified by `orderId:notifyId`; a fill without `notifyId` gets no trade id and is quarantined instead of booked.
- **vnstock** is an optional bridge to a package you install yourself. Its licence permits personal, learning and research use only and is not an open-source licence, so it is not a dependency of VietQuant and its data must not be redistributed.

### Vietnam reference and flow data

`SsiVnData` (`vietquant.adapters.ssi`) and `DnseVnData` (`vietquant.adapters.dnse`) implement the `VnReference` and `VnFlows` protocols of `vietquant.adapters.vn_reference` / `vn_flows`. They are written from the official SSI FastConnect Data v3 pages and the DNSE OpenAPI spec (`spec/dnse-openapi-2026-09-15.yaml`) only; vnstock is neither used nor copied. Each method returns a `Table` with an `available_at` column and a citation (`vietquant.data.provenance.cite`). Credentials are read at call time as for the market-data adapters; the tests use synthetic payloads shaped like the documented responses (`tests/fixtures/vndata/README.md` names the page of each) and make no network call. Nothing was run against the real services.

| Method | SSI endpoint | DNSE endpoint |
|---|---|---|
| `listing(exchange, kind)` | `data/securitiesByBoard?board=` (kind inferred from `cwUnderlyingSymbol`/`iNav`, which is not verified against the source; no future or bond list) | `market/instruments` (`securityGroupId`; `HNXDS` for futures) |
| `index_members(index, on)` | `data/securitiesByBoard?index=` | `market/instruments?indexName=` |
| `industries()` | ICB code and name from `securitiesByBoard` | not documented |
| `corporate_events(start, end)` | `data/corporateActions`, five-day windows | not read: DNSE added `GET Market Corporate Actions` on 2026-10-15, after the spec this adapter follows |
| `price_limits(on, symbols)` | `data/masterdata` | `price/{symbol}/secdef` (today only) |
| `status(symbols)` | not documented (WebSocket market flag only) | `price/{symbol}/secdef` (halted: HALT or sanction SUS, TFR, DTL) |
| `trading_days(start, end)` | days with a VNINDEX row in `securitiesSummary` (not verified against the source) | `market/working-dates` (the window it lists) |
| `foreign_flow(symbol, start, end)` | `securitiesSummary` | `price/{symbol}/foreign-trading`, last row per day |
| `foreign_room(symbol, start, end)` | `securitiesSummary` | `price/{symbol}/foreign-trading` (total: `foreignerBuyPossibleQuantity`, remaining: `foreignerOrderLimitQuantity`, as the DNSE guide describes them; the spec says the opposite) |
| `proprietary_flow(index, start, end)` | `indexSummary` (market level) | not documented |
| `block_trades(symbol, start, end)` | daily `totalDeal` from `securitiesSummary` | trades of boards T1/T3/T4/T6 |
| `volume_profile(symbol, on, board)` | not documented | aggregated from `price/{symbol}/trades` |

A method a provider does not document raises `NotAvailable`, never an empty table. Index membership, listings and sector codes are current-state only: `index_members(on=...)` for another day raises, and history comes from `ReferenceStore` snapshots you take over time (see [Data](data.md#provenance-and-point-in-time-reference-snapshots)). Neither provider documents index weights, so `weight` is empty. Rows that break an invariant (`ceiling >= reference >= floor`, `net = buy - sell`, volume profile adding up, SSI's own index net equal to buy minus sell) raise `AdapterError`; they are never repaired. `vn_reference.check_index_members` also checks that weights, when you supply them, sum to 1.

```python
from datetime import date
from vietquant.adapters.ssi import SsiVnData       # needs SSI_API_KEY and SSI_API_SECRET
from vietquant.lake.reference import ReferenceStore

ssi = SsiVnData()
members = ssi.index_members("VN30")                # current members, available_at = fetch time
ReferenceStore("lake").write("index_members", members, key="VN30")
flow = ssi.foreign_flow("HOSE:HPG", date(2026, 10, 1), date(2026, 10, 9))
```

Limits / not modelled: units that the pages do not state are not verified against the source and configurable (`SsiVnData(value_scale=...)`; SSI summary values are taken as VND, REST prices as thousands of VND, DNSE foreign amounts as VND); DNSE paging of trades sends the token back as `nextPageToken`, which the spec lists only on the response; `proprietary_flow` and `index_foreign_flow` make one request per weekday; DNSE `foreign_flow` makes one request per weekday and uses the cumulative fields of the day's last row; neither provider documents when daily figures become final, so `publication_lag` defaults to zero.

## Global markets

- **Stooq** used to serve free daily CSVs without a key. Since 2026 it requires an API key obtained manually and fronts the site with a browser check; the adapter detects that page and raises an error instead of bypassing it.
- **Alpaca's** free plan streams IEX data only (a fraction of US volume), 30 symbols on one connection.
- **Finnhub** candles are a Premium endpoint; free keys stream trades only.
- **OANDA** candle volume is a tick count, not traded units. The practice broker supports netting accounts only.
- **FRED** rows carry `realtime_start`, the first day inside the requested real-time window on which the value was current. With the default window (today) every row carries today's date and the latest revised values, so pass `realtime_start` and `realtime_end` to get the values known on past days.
- **yfinance** is an unofficial client for Yahoo data, intended for personal use under Yahoo's terms; prices are unadjusted.

## Crypto

- Binance order books follow the documented snapshot-plus-diff procedure; Kraken books are validated with the exchange checksum; Coinbase `level2_50` carries no sequence numbers, so the adapter resynchronises when the local book crosses and after every reconnect. Every resync emits a `LogEvent`.
- `adapter.rules(symbol)` builds market rules from the exchange's tick and lot sizes. `vietquant.adapters.rules.provider_rules(instruments)` does it for a list of instrument ids, one keyless adapter per venue (`HYPERLIQUID`, `BINANCE_USDM`, `BINANCE`, `COINBASE`, `KRAKEN`, see `RULE_SOURCES`); pass `adapters={venue: adapter}` to use a testnet adapter or a fake. A node config names a market profile with placeholder ticks and fees, so a paper or live node that should trade on the venue's own rules gets them from here (`TradingNode(config, rules=provider_rules(...))`). Run on 2026-12-09:

```python
from vietquant.adapters.rules import provider_rules

rules = provider_rules(["HYPERLIQUID:BTC", "BINANCE_USDM:BTCUSDT"])
for instrument, r in rules.items():
    print(instrument, r.lot_size, r.fees.maker_bps, r.fees.commission_bps)
```

```text
HYPERLIQUID:BTC 0.00001 1.5 4.5
BINANCE_USDM:BTCUSDT 0.001 2 5
```
- `api.binance.com` is blocked in some countries; pass `base_url="https://data-api.binance.vision"` for market data there.
- The Binance testnet broker uses the WebSocket API for its user data stream, because the spot `listenKey` endpoints were retired.

## Writing an adapter

Implement the `DataProvider` or `Broker` protocol from `vietquant.adapters.base`, describe it with a `ProviderInfo` class attribute and register it with `register_provider(name, cls)`. Keep optional imports inside methods, read credentials with `credential(name)`, and fill `verified` only with what you exercised.
