# Lab configuration reference

`vietquant lab backtest`, `vietquant lab book`, `vietquant lab live`, `vietquant app` and the Python functions `run_backtest_config` / `book_spec` all accept the same JSON configs. Parsing is strict: unknown keys, wrong types and out-of-range values raise `LabConfigError` with the path of the offending field (for example `slippage.model: unknown slippage model 'x'`).

Decimal quantities such as cash, prices, bps and lot sizes are given as **strings** (`"0.01"`) so they stay exact. Integers and floats are plain JSON numbers.

Working examples: [`examples/lab/`](../examples/lab).

## Backtest config

```json
{
  "title": "Momentum on synthetic equities",
  "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 756, "seed": 7}},
  "strategy": {"name": "xs_momentum", "params": {"lookback": 126, "top": 1}},
  "account": {"initial_cash": "1000000"},
  "costs": {"commission_bps": "3", "sell_tax_bps": "10"},
  "slippage": {"model": "sqrt_impact", "coefficient": "0.1"},
  "execution": {"max_participation": "0.05"},
  "benchmark": "AAA",
  "analysis": {"periods_per_year": 252, "rolling_window": 63},
  "sweep": {"x": {"param": "lookback", "values": [63, 126, 252]}, "metric": "sharpe"}
}
```

Only `data` and `strategy` are required.

### `data`: exactly one source

| Form | Fields |
|---|---|
| `{"synthetic": {...}}` | `symbols` (1–64 unique strings), `periods` (30–10 000), `seed` (0–2³²−1); optional `start` (ISO-8601 with offset, default `2019-01-01T00:00:00Z`), `annual_drift` (±2), `annual_vol` (±3), `n_sectors` (1–16), `jump_intensity` (±50). Daily bars from a seeded regime-switching factor model. |
| `{"csv": "path.csv"}` | A CSV with header `symbol,timestamp,open,high,low,close,volume`. Timestamps are ISO-8601 with an offset and mark the bar close. Relative paths resolve against the config file's directory. |
| `{"parquet": "bars.parquet"}` | A Parquet file with the same columns (`ts` or `timestamp`). Paths resolve like `csv`. Needs `[data]`. |
| `{"sql": {"query": "SELECT …", "database": "market.duckdb"}}` | One DuckDB `SELECT` returning the bar columns. The `database` file is optional and opened read-only; without it, the query can read files with `read_parquet(…)`/`read_csv(…)`. Paths inside the SQL text are relative to the working directory. Needs `[data]`. |
| `{"source": {"name": "...", "params": {...}}}` | A [data-source plugin](plugins.md). |

The optional `instruments` field, keyed by symbol, applies to every form except `synthetic`. Each entry may set `asset_class` (`equity`, `etf`, `future`, `perpetual`, `crypto_spot`, `fx`, `index`; default `equity`), `currency` (default `USD`), `tick_size` (default `"0.01"`), `lot_size` (default `"1"`) and `multiplier` (default `"1"`).

### `strategy`

`{"name": "...", "params": {...}}`. `params` are the strategy's constructor arguments. List what is installed with `vietquant lab strategies`.

| Name | Behavior | Parameters (defaults) |
|---|---|---|
| `buy_and_hold` | Invest once, by `weights` or equally. | `weights` (null), `gross` (0.95) |
| `sma_crossover` | Long while the fast SMA is above the slow SMA. | `fast` (20), `slow` (50), `symbols` (all), `gross` (0.95) |
| `xs_momentum` | Long the top (and optionally short the bottom) by past return, skipping the latest `skip` bars. | `lookback` (126), `skip` (21), `top` (3), `bottom` (0), `rebalance_every` (21), `gross` (0.95) |
| `zscore_reversion` | Fade z-score extremes. | `window` (20), `entry` (2.0), `exit` (0.5), `symbols` (all), `gross` (0.95), `long_only` (false) |
| `inverse_volatility` | Weights ∝ 1 / realized volatility. | `window` (60), `rebalance_every` (21), `gross` (0.95) |
| `optimized_portfolio` | Rebalance to an optimized portfolio over a trailing window ([portfolio guide](portfolio.md)). | `optimizer` (`min_variance`; or `mean_variance`, `max_sharpe`, `risk_parity`, `hrp`, `inverse_volatility`, `equal_weight`), `covariance` (`ledoit_wolf`; or `sample`, `ewma`, `ledoit_wolf_identity`), `lookback` (126), `rebalance_every` (21), `gross` (0.95), `max_weight`, `long_only` (true), `max_gross`, `risk_aversion` (1.0), `ewma_lambda` (0.94), `turnover_penalty` (0), `symbols` |
| `ml_signal` | Trade precomputed out-of-sample model predictions ([experiments and ML](experiments.md)). | `predictions_file` (CSV `symbol,ts,prediction`), `mode` (`threshold`: long/short/flat by prediction beyond `threshold`; `rank`: long `top`, short `bottom`), `threshold` (0), `top` (1), `bottom` (0), `gross` (0.95), `long_only` (true), `symbols` |

### `account`, `costs`, `slippage`, `execution`

| Key | Fields |
|---|---|
| `account` | `initial_cash` (`"1000000"`), `currency` (`"USD"`), `max_leverage` (`"1"`), `allow_short` (false) |
| `costs` | Built-in schedule: any of `commission_bps`, `per_unit`, `min_commission`, `sell_tax_bps`. Plugin: `{"model": "...", "params": {...}}`. Omitted means no fees. |
| `slippage` | `{"model": "none"}`, `{"model": "fixed_bps", "bps": "2"}`, `{"model": "sqrt_impact", "coefficient": "0.1"}`, or a plugin `{"model": "...", "params": {...}}`. |
| `execution` | `max_participation`: maximum fraction of each bar's volume that can be filled. `rounding`: `round` (default; floor quantities to board lots, snap limit prices passively to the tick ladder) or `reject` (leave everything to the venue check). |
| `benchmark` | A data symbol, or `null`. Adds beta, alpha, tracking error and information ratio. |

### `analysis` and `sweep`

- `analysis.periods_per_year` (252), `analysis.rolling_window` (63), and `analysis.factor` = `{"type": "momentum", "lookback": 126, "skip": 21, "horizon": 21}`, which adds an information-coefficient and quantile-return panel.
- `sweep.x` and the optional `sweep.y` take the form `{"param": "<strategy param>", "values": [...]}` with 1–40 values each and at most 400 trials. `sweep.metric` is one of `sharpe`, `sortino`, `cagr`, `calmar`, `total_return`. The dashboard shows the heatmap, and the summary reports the selected trial with a deflated Sharpe ratio that accounts for the number of trials.

### `regime`

Gates or scales the strategy by the market regime of one symbol, using only closed bars. It cannot be combined with `sweep`.

| Field | Meaning |
|---|---|
| `symbol` | Symbol whose regime is classified (default: `benchmark`, else the first data symbol). |
| `mode` | `filter` (default) trades only in the `allow` regimes; `size` scales targets by `sizes`. |
| `allow` | For `filter`: a non-empty list of `trend_quiet`, `trend_volatile`, `range_quiet`, `range_volatile`. |
| `sizes` | For `size`: a factor in [0, 1] for each of the four regimes. |
| `spec` | `RegimeSpec` fields (defaults): `volatility` (`realized_vol`; or `atr_pct`, `garch`), `vol_window` (20), `direction` (`efficiency_ratio`; or `adx`, `variance_ratio`, `hurst`, `regression_r2`), `dir_window` (20), `percentile_window` (252), `vol_quantile` (0.7), `dir_quantile` (0.55), `hysteresis` (0.05), `min_duration` (5), `shift` (1, minimum 1), `full_sample` (false; true ranks against the whole sample and is flagged as look-ahead). |

The summary gains a `regime` section with time shares, the unfiltered strategy's performance per regime, and exposure. Example: [`examples/lab/backtest_regime.json`](../examples/lab/backtest_regime.json). The standalone regime study has its own config, shown in [`examples/lab/regime_study.json`](../examples/lab/regime_study.json) and described in the [regimes guide](regimes.md).

### Markets

`"market": "vn.hose"` enforces a [market profile](markets.md) on every symbol; `instruments.<SYM>.market` overrides it per symbol. Named markets resolve to an effective-dated rulebook, so each bar is checked against the rules in force on its date (see [rule history](markets.md#rule-history)). Ruled instruments take currency, lot, tick and multiplier from the venue, and the account currency defaults to the market's currency. Without a market, the engine behaves exactly as before.

- **Venue checks** run the first time an order meets a bar it could trade in: lot size, tick grid, short selling and the daily price band (reference = previous trading close). A violation rejects the order with the venue's reason.
- **Limit-locked bars** (open = high = low = close at the ceiling or floor) cannot fill buys at the ceiling or sells at the floor.
- **Settlement**: with `sell_unsettled = false` (Vietnamese stocks), shares bought on day D can be sold from trading day D + `settlement_days`. Sale proceeds are usable immediately.
- **Sessions**: daily bars (≥ 20 h apart) are dated by their close in the venue timezone, so stamp them inside the trading date. Intraday market and limit orders fill only in bars of a continuous phase.
- **Fees**: when `costs` is omitted, the venue fee schedule applies, including the sell tax.
- **Auction orders**: strategies call `ctx.order(..., type="ATO")` (also `MOO`, `at_open`) to fill at the first opening-auction or continuous bar of the day, and `type="ATC"` (`MOC`, `at_close`) to fill at the bar that ends the closing session.

### `corporate_actions`

Exactly one of `path` (CSV `symbol,ex_date,type,value[,price]`, resolved against the config file) or `actions` (a list of `{"symbol", "ex_date", "type", "value", "price"?}`), plus optional `dividend_tax` (for example `"0.05"`, the Vietnamese personal rate) and `reinvest_dividends` (false).

| `type` | `value` | Engine effect on the ex-date |
|---|---|---|
| `dividend` (`cash`) | cash per share | Credits holders net of tax; shorts pay it gross. |
| `bonus` | new shares per held share (`0.1` = 10:1) | Adds shares at zero cost; fractions paid in cash. |
| `split` | new shares per old share (`2` = 2-for-1, `0.5` reverse) | Scales shares, marks and the band reference. |
| `rights` | new shares per held share, with subscription `price` | Only for `vietquant.data.corporate.adjust_bars`; the engine rejects it. |

Actions apply at the first bar dated on or after the ex-date; share-changing actions cancel resting limit orders. A raw price series plus its actions gives the same equity as the adjusted series for splits, bonuses and reinvested dividends. Bonus shares arrive on the ex-date; an optional `listing_date` (JSON key, or CSV column `listing_date`; only for `bonus` and `split`, on or after the ex-date) locks the new shares against selling until then, as in Vietnam where they list weeks later.

### Execution timing

An order created while handling bar *t* fills at the earliest on the next bar of its symbol. Market orders fill at the open plus slippage. Limit orders fill when the bar trades through the limit price. Reducing orders run before increasing ones, and leverage and short-selling rules are checked on every fill. The engine has no margin call or liquidation model: when equity reaches zero, the run stops.

## Order-book config

```json
{
  "title": "Synthetic perpetual",
  "instrument": {"symbol": "SIM-PERP", "asset_class": "perpetual", "tick_size": "0.01"},
  "flow": {"market_rate": 10.0, "hawkes_excitation": 6.0},
  "duration_s": 180,
  "seed": 42,
  "snapshot_interval_ms": 100,
  "depth": 25,
  "agent": {"type": "avellaneda_stoikov", "gamma": 0.1}
}
```

Every field is optional.

| Key | Meaning (default) |
|---|---|
| `instrument` | As above (`SIM-PERP`, tick `0.01`). |
| `flow` | Order-flow parameters: `initial_price` (`"100.00"`), `levels` (10), `limit_rate` (5.0), `limit_decay` (0.8), `market_rate` (10.0), `hawkes_excitation` (6.0), `hawkes_decay` (12.0), `cancel_rate` (0.4), `mean_order_size` (5.0), `fair_value_vol` (1.5), `fair_value_reversion` (0.02), `fair_value_bias` (0.6). |
| `duration_s` | Simulated seconds: 1–3600 (120). The local tool caps this at 600. |
| `seed` | RNG seed (42). |
| `snapshot_interval_ms` | Book sampling interval: 10–60 000 (100). |
| `depth` | Levels per side in snapshots: 1–200 (20). |
| `agent` | Optional market maker. The built-in `avellaneda_stoikov` accepts `gamma` (0.1), `horizon_s` (60), `order_size` (5), `max_inventory` (50), `refresh_s` (0.5), and `sigma` and `k` (both default to the tick scale). A plugin maker takes `{"type": "...", "params": {...}}`. |

Market orders arrive as a self-exciting Hawkes process. Limit orders arrive as Poisson processes whose rate decays with distance from the touch, and cancellations follow the same model. The fair value is an Ornstein–Uhlenbeck process that biases order direction. These processes generate synthetic microstructure; they are not calibrated to any venue.
