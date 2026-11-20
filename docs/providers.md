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
| `binance-testnet` | crypto spot | – | order and fill events | testnet | yes | signing and endpoints only; no orders placed |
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
| `dnse-trading` | HOSE, HNX, UPCoM, VN30F | – | order and position events | live (sandbox exists) | yes | – |
| `vnstock` | HOSE, HNX, UPCoM, VN30F | yes | – | – | via vnstock | – |

`provider_info(name)` carries the free-tier limits, terms and documentation URLs, the environment variables and the extras for each entry.

## Credentials

Credentials are read from environment variables at call time and never written to events, logs or files. A missing variable raises `MissingCredentials` naming it.

| Provider | Variables |
|---|---|
| Alpaca | `ALPACA_API_KEY_ID`, `ALPACA_API_SECRET_KEY` |
| Binance testnet | `BINANCE_TESTNET_API_KEY`, `BINANCE_TESTNET_API_SECRET` |
| Finnhub | `FINNHUB_API_KEY` |
| OANDA | `OANDA_PRACTICE_TOKEN`, `OANDA_PRACTICE_ACCOUNT_ID` |
| FRED | `FRED_API_KEY` |
| Stooq | `STOOQ_API_KEY` |
| SSI FastConnect | `SSI_API_KEY`, `SSI_API_SECRET`; trading adds `SSI_PRIVATE_KEY` (base64 RSA key), `SSI_ACCOUNT`, `SSI_OTP`, optional `SSI_DEVICE_ID` |
| DNSE LightSpeed | `DNSE_API_KEY`, `DNSE_API_SECRET`; trading adds `DNSE_ACCOUNT_NO`, `DNSE_TRADING_TOKEN`, `DNSE_LOAN_PACKAGE_ID` |

Broker adapters for Alpaca and OANDA refuse any endpoint that is not the paper or practice environment. SSI and DNSE trading adapters reach real brokerage accounts; the trading node only routes orders to them in `live` mode with an explicit acknowledgement (see [live trading](live.md)).

## Vietnam

- **SSI FastConnect** and **DNSE LightSpeed** are free APIs for account holders of each broker. Both need registration; neither offers a keyless endpoint (both answered `401` without credentials on 2026-11-20). The adapters follow the official developer documentation and SDKs, are tested against payloads that mirror their documented formats, and have **not** been run against the real services.
- **Units.** Feeds quote stock prices partly in thousands of VND. The adapters normalise to VND (points for VN30F and indices), matching the [market profiles](markets.md); SSI's scale factors are inferred from the documentation and can be overridden (`trade_price_scale`, `quote_price_scale`).
- **Instruments.** `HOSE:HPG`, `HNX:SHS`, `UPCOM:BSR`, `HNXDS:VN30F2612`. Bare symbols are rejected.
- **Venue status.** DNSE `security_definition` and SSI market messages become `StatusEvent`s with reference, floor and ceiling prices, which the risk engine uses for band checks.
- **Order types.** LO, ATO, ATC, MTL, MOK, MAK and PLO are mapped per venue; unsupported combinations are rejected before sending. Only day orders exist.
- **vnstock** is an optional bridge to a package you install yourself. Its licence permits personal, learning and research use only and is not an open-source licence, so it is not a dependency of VietQuant and its data must not be redistributed.

## Global markets

- **Stooq** used to serve free daily CSVs without a key. Since 2026 it requires an API key obtained manually and fronts the site with a browser check; the adapter detects that page and raises an error instead of bypassing it.
- **Alpaca's** free plan streams IEX data only (a fraction of US volume), 30 symbols on one connection.
- **Finnhub** candles are a Premium endpoint; free keys stream trades only.
- **OANDA** candle volume is a tick count, not traded units. The practice broker supports netting accounts only.
- **FRED** returns observations with `realtime_start`; use it to avoid look-ahead from revised macro data.
- **yfinance** is an unofficial client for Yahoo data, intended for personal use under Yahoo's terms; prices are unadjusted.

## Crypto

- Binance order books follow the documented snapshot-plus-diff procedure; Kraken books are validated with the exchange checksum; Coinbase `level2_50` carries no sequence numbers, so the adapter resynchronises when the local book crosses and after every reconnect. Every resync emits a `LogEvent`.
- `adapter.rules(symbol)` builds market rules from the exchange's tick and lot sizes.
- `api.binance.com` is blocked in some countries; pass `base_url="https://data-api.binance.vision"` for market data there.
- The Binance testnet broker uses the WebSocket API for its user data stream, because the spot `listenKey` endpoints were retired.

## Writing an adapter

Implement the `DataProvider` or `Broker` protocol from `vietquant.adapters.base`, describe it with a `ProviderInfo` class attribute and register it with `register_provider(name, cls)`. Keep optional imports inside methods, read credentials with `credential(name)`, and fill `verified` only with what you exercised.
