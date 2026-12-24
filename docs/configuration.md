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

Daily bars stamped another way than at the venue's close declare it with the optional `session` (`close`, `end`, `start`, `utc_date`) and `market` (a market id or `{symbol: id}`) fields, plus `close` (`"HH:MM"`) and `off_calendar` (`raise`, `keep`, `drop`); the bars are then checked and restamped at each venue's daily close. `tz` (`csv` and `parquet` only) localizes naive timestamps such as a date column. None of these applies to `synthetic`; see [daily bars and their trading date](data.md#daily-bars-and-their-trading-date).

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
| `optimized_portfolio` | Rebalance to an optimized portfolio over a trailing window ([portfolio guide](portfolio.md)). | `optimizer` (`min_variance`; or `mean_variance`, `max_sharpe`, `risk_parity`, `hrp`, `inverse_volatility`, `equal_weight`, and the scenario optimisers `mean_risk`, `risk_budget`, `min_cvar`, `min_mad`, `min_semi_mad`, `min_cdar`, `min_worst`, `min_evar`, `min_mdd`, `min_gmd`), `covariance` (`ledoit_wolf`; or `sample`, `ewma`, `ledoit_wolf_identity`, `ledoit_wolf_single_factor`, `oas`, `semicovariance`, `denoised`, `detoned`, `gerber`, `graphical_lasso`, `regime_adjusted`; [estimators](portfolio-estimators.md)), `lookback` (126), `rebalance_every` (21), `gross` (0.95), `max_weight`, `long_only` (true), `max_gross`, `risk_aversion` (1.0), `ewma_lambda` (0.94), `turnover_penalty` (0), `symbols`; for scenario optimisers `risk_measure` (`cvar` for `mean_risk`; any of `mad`, `semi_mad`, `flpm`, `cvar`, `cdar`, `mdd`, `add`, `worst`, `variance`, `std`, `slpm`, `semi_variance`, `ulcer`, `gmd`, `evar`), `confidence` (0.95), `scenario_window` (`lookback`), `objective` (`min_risk`; or `max_return`, `utility`, `ratio`); constraints `max_assets`, `min_weight`, `max_turnover`, `l2` (0), `groups` (`{name: [symbols]}`), `group_bounds` (`{name: [low, high]}`); `discrete` (false: whole lots) with `discrete_method` (`greedy`; or `lp`, `exact`) |
| `ml_signal` | Trade precomputed out-of-sample model predictions ([experiments and ML](experiments.md)). | `predictions_file` (CSV `symbol,ts,prediction`), `mode` (`threshold`: long/short/flat by prediction beyond `threshold`; `rank`: long `top`, short `bottom`; `topk_drop`: Qlib's top-k dropout), `threshold` (0), `top` (1), `bottom` (0), `gross` (0.95), `long_only` (true), `symbols`; `rank` also takes `buffer` (off: keep a held name until its rank is worse than `top + buffer`) and `max_turnover` (off: the largest fraction of the book bought or sold per rebalance, every weight moving the same share of its way to the target) ([top-N after costs](topn-costs.md)); `topk_drop` uses `n_drop` (1), `hold_bars` (1; at least the settlement days), `only_tradable` (true), `method_buy` (`top` or `random`), `method_sell` (`bottom` or `random`), `rebalance_every` (1), `seed` (0); `prediction` (`return`, or `probability` for classifier output sized by the bet-size curve rounded to `size_step`, 0.1); `signal_source` (`table`, or `online` from Python with an `OnlineManager`) |
| `pipeline` | A bt-style algo stack: schedule, select, weigh, limits, rebalance ([rebalancing](rebalancing.md)). | `schedule` (`{"every": 21}`, a calendar rule such as `{"every": "M"}`, `on`, `weekdays`, `day_of_month`, `time`, `drift`), `select` (`{"top": N, "by": "momentum"\|"reversal"\|"low_volatility"\|"high_volatility"}`; all symbols when omitted), `weigh` (`equal`; `inverse_volatility`, any optimizer above, `herc`, `nco`, `schur`, or a dict with `method`, `lookback`, `covariance`, `mu`, `options`), `limits` (`gross`, `target_vol`, `cap`, `delta`, …), `gross` (0.95), `lookback` (60), `calendar` (`weekdays`; a market id or `always`), `symbols` |
| `executor_controller` | Start a Hummingbot-style executor on each symbol every `every` bars while none of its own runs ([executors](executors.md)). | `executor` (`{"type": "position"\|"dca"\|"grid", "side": "buy", ...}` with `barriers` for stop loss, take profit, time limit and trailing), `every` (1), `symbols` (all), `rules` |
| `framework` | LEAN-style alpha, portfolio construction, risk and execution models ([framework](framework.md)). | `alpha` (a name such as `momentum`, `ema_cross`, `mean_reversion`, or `{"name": ..., **params}`), `portfolio` (`equal`, `insight_weighted`, `mean_variance`, `black_litterman`), `risk` (one or a list of `max_drawdown`, `trailing_stop`, `sector_cap`), `execution` (`immediate`, `vwap`, `pov`, `spread_gated`), `symbols`, `alpha_every` (1), `rebalance_every` (1), `flat_tolerance` (0), `min_change` (0), `algo_options` |
| `nested` | Run an outer daily strategy and work its orders on the intraday bars of each day ([framework](framework.md)). | `outer` (`{"name", "params"}`), `algo` (`twap`, `vwap`, `pov`, `spread_gated`, or `{"name": ..., **params}`), `timeframe` (`1d`), `calendar`, `tz` (`UTC`; `Asia/Ho_Chi_Minh` for Vietnam), `carry` (false), `max_child_qty`, `min_quantity` (0), `band`, `rules` |
| `macro_filter` | Run an inner strategy only while a macro condition holds; needs the [`macro`](#macro) block. | `inner` (`{"name", "params"}`), `condition` (`{"name": "<macro name>", "op": "<"\|"<="\|">"\|">="\|"rising"\|"falling", "value": x, "lookback_periods": n}`; `value` for the comparisons, `lookback_periods` (1, in bars) for `rising` / `falling`), `when_off` (`flat`: close the inner positions; `hold`: keep them and freeze the inner strategy's changes). A missing value counts as off. |

### `account`, `costs`, `slippage`, `execution`

| Key | Fields |
|---|---|
| `account` | `initial_cash` (`"1000000"`), `currency` (`"USD"`), `max_leverage` (`"1"`), `allow_short` (false), `oms` (`netting`, or `hedging` for separate long and short legs; see [orders](orders.md)) |
| `costs` | Built-in schedule: any of `commission_bps`, `per_unit`, `min_commission`, `sell_tax_bps`. Plugin: `{"model": "...", "params": {...}}`. Omitted means no fees. |
| `slippage` | `{"model": "none"}`, `{"model": "fixed_bps", "bps": "2"}`, `{"model": "sqrt_impact", "coefficient": "0.1"}`, `fixed_spread`, `volume_share`, `almgren_chriss`, `transient` (parameters in [orders](orders.md)), or a plugin `{"model": "...", "params": {...}}`. |
| `execution` | `max_participation`: maximum fraction of each bar's volume that can be filled. `rounding`: `round` (default; floor quantities to board lots, snap limit prices passively to the tick ladder) or `reject` (leave everything to the venue check). `intrabar` (`pessimistic`, `ohlc`, `olhc`, `nearest`), `emulate_conditional`, `stop_latency_bars`, `trail_update` (`completed`, `intrabar`): conditional-order semantics. `fill_zero_volume` (default `false`: a bar with volume 0 fills nothing, once the symbol has shown volume; symbols without any volume data keep filling; both are warned about, see [orders](orders.md)), `fill`, `type_participation`, `slip_types`, `auction_bps`, `detail`: limit-fill policies and intrabar detail bars. `plo`, `negotiated`, `odd_lot`: the HNX post-close, put-through and odd-lot boards (`true` or an object). `reject_prob`, `reject_seed`: seeded venue rejections. All described in [orders](orders.md). |
| `exits` | Reduce-only exits wrapped around any strategy: `stop_loss_pct`, `take_profit_pct`, `trailing_pct`, `trailing_activation_pct`, `time_stop_bars`, `breakeven_after_pct` (see [orders](orders.md#lab-json)). |
| `benchmark` | A data symbol, or `null`. Adds beta, alpha, tracking error and information ratio. |

### `analysis` and `sweep`

- `analysis.periods_per_year` (inferred from the bar timestamps when absent, by the rule in [methodology](methodology.md#annualization): 12 for monthly bars, 52 for weekly, 252 for daily bars of a 5-day market, 365 for real daily bars of a market that trades every day, and the mean bars of a session day times those sessions for intraday bars; data from the `synthetic` generator has calendar-day bars with a 252-bar year by construction and gets 252; `significance.periods_per_year_inferred` says whether the value was inferred), `analysis.rolling_window` (63), `analysis.risk_free` and `analysis.report_currency` (both read macro series, see [`macro`](#macro)), and `analysis.factor` = `{"type": "momentum", "lookback": 126, "skip": 21, "horizon": 21}`, which adds an information-coefficient and quantile-return panel.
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

### `macro`

Opens a point-in-time macro store ([macro data](macro.md)) for `Context.macro(name)` and the `macro_filter` strategy. A strategy sees the value public at the bar's close; a revision published later never reaches back. Unknown names raise `KeyError` listing the names; without the block `Context.macro` raises `RuntimeError`.

| Field | Meaning |
|---|---|
| `store` | Path of an existing store file (relative to the config file). Create it with `vietquant macro fetch`. |
| `series` | 1–64 items `{"name": "vn_cpi_yoy", "series": "vn_gso:...", "transform": "level", "strict": false}`; `transform` is `level`, `yoy`, `pop` or `diff`; `strict` defaults to the block's. |
| `strict` | `false` (default). `true` ignores `estimated` rows (a publication lag assumed by the store); such series stay empty until a provider-stated or captured row exists. |

The summary gains `macro_coverage` (per name: lookups, missing, estimated, `estimated_share`) and a warning when any lookup used an `estimated` row. Counts cover the run reported (the regime run, with `regime`; the main run, otherwise); sweep trials are not counted.

`analysis.risk_free` is a number (an annual rate as a fraction, default `0`) or `{"series": "fred:DTB3", "store": "macro.sqlite", "unit": "percent_pa"}` (`unit`: `percent_pa`, the default, or `fraction_pa`). With a series, Sharpe and Sortino use a time-varying rate: for each return period, the value public at that period's start, divided by `periods_per_year` (the convention of the constant rate). Periods with no public value use 0 and add a warning; the summary gains `risk_free`. The same convention applies to alpha (Jensen's alpha: strategy and benchmark both in excess of the rate), sweep ranking, the sweep winner's DSR, regime Sharpe, rolling Sharpe, PSR, its Sharpe interval and study records. Total returns, equity and drawdowns remain unadjusted. A run whose idle cash earned interest (`financing.cash_apr`) while `analysis.risk_free` is 0 gets a warning: that interest counts as excess return until the cash rate is set as the risk-free rate. Inspect `significance.return_basis` and `periods_per_year` before comparing runs.

`analysis.report_currency` = `{"currency": "USD", "series": "fred:DEXVNUS", "quote": "VND per USD", "store": "macro.sqlite"}` adds the equity curve and returns in that currency to `summary["report_currency"]` and the payload: equity divided by the rate public at each bar (multiplied when `currency` is the quote's first currency). The block also has `total_return_base`, `total_return`, `fx_contribution` (`total_return - total_return_base`), `fx_effect` (`(1 + total_return) / (1 + total_return_base) - 1`, which is the FX move over the window) and headline statistics. It is **presentation only**: fills, fees, cash and every other number stay in the account currency, which must be the quote's other currency.

### Markets

`"market": "vn.hose"` enforces a [market profile](markets.md) on every symbol; `instruments.<SYM>.market` overrides it per symbol. Named markets resolve to an effective-dated rulebook, so each bar is checked against the rules in force on its date (see [rule history](markets.md#rule-history)). Ruled instruments take currency, lot, tick and multiplier from the venue, and the account currency defaults to the market's currency. Without a market, the engine behaves exactly as before.

Either form also takes an object, `"market": {"id": "vn.vn30f", "rules": "current"}`, where `"rules"` picks the [rule policy](markets.md#rule-history): `"dated"` (the default, the recorded history: dates before it and periods marked not simulable stop the run with the reason), `"strict"` (only versions documented in full) or `"current"` (today's profile on every date, an explicit choice that is never certified).

- **Venue checks** run the first time an order meets a bar it could trade in: lot size, tick grid, short selling and the daily price band (reference = previous trading close). A violation rejects the order with the venue's reason.
- **Limit-locked bars** (open = high = low = close at the ceiling or floor) cannot fill buys at the ceiling or sells at the floor.
- **Settlement**: with `sell_unsettled = false` (Vietnamese stocks), shares bought on day D can be sold from trading day D + `settlement_days`. Sale proceeds are usable immediately unless `financing.cash_settlement` is on, which holds them back until the same date (see [Financing, margin and settlement](financing.md#tn-cash-settlement)).
- **Sessions**: daily bars (≥ 20 h apart) are dated by their close in the venue timezone, so stamp them inside the trading date. Intraday market and limit orders fill only in bars of a continuous phase.
- **Fees**: when `costs` is omitted, the venue fee schedule applies, including the sell tax.
- **Auction orders**: strategies call `ctx.order(..., type="ATO")` (also `MOO`, `at_open`) to fill at the first opening-auction or continuous bar of the trading day, and `type="ATC"` (`MOC`, `at_close`) to fill at the bar that ends the closing session. On CME and spot FX the trading day is the trade date, which opens with the 17:00 evening before and closes at 16:00 Chicago or 17:00 New York (see [markets](markets.md#crypto-fx-and-futures)).

### `corporate_actions`

Exactly one of `path` (CSV `symbol,ex_date,type,value[,price][,listing_date][,policy][,record_date][,payment_date]`, resolved against the config file) or `actions` (a list of `{"symbol", "ex_date", "type", "value", "price"?, "listing_date"?, "policy"?, "record_date"?, "payment_date"?}`), plus optional `dividend_tax` (for example `"0.05"`, the Vietnamese personal rate), `reinvest_dividends` (false) and `rights_policy` (`"subscribe"`).

| `type` | `value` | Engine effect on the ex-date |
|---|---|---|
| `dividend` (`cash`) | cash per share | Credits holders net of tax, per share of each unit (times the contract multiplier); a receivable until `payment_date` if one is given; shorts pay it gross. |
| `bonus` | new shares per held share (`0.1` = 10:1) | Adds shares at zero cost; fractions paid in cash. |
| `split` | new shares per old share (`2` = 2-for-1, `0.5` reverse) | Scales shares, marks and the band reference. |
| `rights` | new shares per held share, with subscription `price` | The price drops to the theoretical ex-rights price. By policy (`subscribe`, `sell`, `lapse`) the holder pays `price` for `floor(shares * value)` new shares on the payment date, sells the rights at their theoretical value, or lets them lapse. |

Actions apply at the first bar dated on or after the ex-date; share-changing actions cancel resting limit orders. A raw price series plus its actions gives the same equity as the adjusted series for splits, bonuses and reinvested dividends. Bonus shares arrive on the ex-date; an optional `listing_date` (JSON key, or CSV column `listing_date`; for `bonus`, `split` and `rights`, on or after the ex-date) locks the new shares against selling until then, as in Vietnam where they list weeks later. A cash dividend takes an optional `payment_date`: it is a receivable, not cash, from the ex-date to that date ([Dividend payment dates](financing.md#dividend-payment-dates)); without it the cash is credited on the ex-date. Rights issues take the optional columns `policy`, `payment_date` and `record_date`; see [Rights issues](financing.md#rights-issues).

The price factor of an ex-date uses the symbol's last close before it. When a session has no bar between that close and the ex-date (a session of the venue calendar, or for a symbol without a market a date on which any symbol has a bar), the reference is stale and the run warns, once per symbol (`AAA cash_dividend 2026-03-04: the reference close is from 2026-03-02, not from the previous session 2026-03-03 ...`). `vietquant.data.corporate.adjust_bars(..., calendar=)` warns the same way.

### `universe`

A point-in-time listing history, so the run holds what was listed then and pays out what was delisted (no survivorship bias). The rows have the schema of the [listings and memberships CSV files](data.md#point-in-time-universe-and-fundamentals):

| Key | Form |
|---|---|
| `listings` or `listings_file` (exactly one) | a list of `{"symbol", "market", "start", "end"?, "delist_value"?, "reason"?, "successor"?, "ratio"?}` with string values, or a listings CSV resolved against the config file |
| `memberships` or `memberships_file` (optional) | a list of `{"index", "symbol", "start", "end"?}`, or a memberships CSV |

```json
{
  "universe": {
    "listings": [
      {"symbol": "AAA", "market": "vn.hose", "start": "2015-01-05"},
      {"symbol": "BBB", "market": "vn.hose", "start": "2015-01-05", "end": "2024-02-01", "delist_value": "0", "reason": "bankrupt"},
      {"symbol": "OLD", "market": "vn.hose", "start": "2015-01-05", "end": "2024-03-01", "successor": "NEW"},
      {"symbol": "NEW", "market": "vn.hose", "start": "2024-03-01"}
    ],
    "memberships": [{"index": "VN30", "symbol": "AAA", "start": "2015-01-05"}]
  }
}
```

Every data symbol needs a listing; bars dated outside a symbol's listings are kept and named in one warning per symbol. Orders for a symbol not listed that day are rejected; at a listing's `end` the position is paid its `delist_value` (else the last close) or becomes the `successor`'s, and the benchmark follows the same events (see [Data](data.md#point-in-time-universe-and-fundamentals)). Strategies read the listing and index state through `ctx.is_listed`, `ctx.listed` and `ctx.members`. Unknown keys and fields are refused. For untrusted callers the two `*_file` keys must be workspace files, and the optimizer's result cache keys on their content.

### Execution timing

An order created while handling bar *t* fills at the earliest on the next bar of its symbol. Market orders fill at the open plus slippage. Limit orders fill when the bar trades through the limit price. Reducing orders run before increasing ones, and leverage and short-selling rules are checked on every fill. Without a `margin` block the engine has no margin call or liquidation model and when equity reaches zero the run stops; with one, see [`margin`](#margin-call-model).

### Account realism (`financing`, `margin`, `cash_flows`, `initial_positions`, `futures`, `foreign`, `statuses`)

All of these are opt-in; without them a run is bit-identical to the plain engine. Every key, formula and limit is documented, with runnable examples, in [Financing, margin and settlement](financing.md). Summary:

| Key | Fields (defaults) | Effect |
|---|---|---|
| `financing` | `margin_apr` (0), `cash_apr` (0), `day_count` (365; 360 allowed), `borrow` (`{symbol: rate}`), `default_borrow` (0), `locate` (`{symbol: shares}`), `funding` (`{symbol: {rate, interval_hours: 8, rates: {ts_ns: rate}}}`), `cash_settlement` (`true` or `{days, advance_fee_apr, day_count}`) | Interest on negative cash, interest on positive cash, short borrow fee, short availability, perpetual funding, T+n cash settlement with an optional cash advance. A rate may be a decimal string or a step series `{"YYYY-MM-DD": rate}`. |
| `margin` | `initial` (1), `maintenance` (0.3), `futures_maintenance_ratio` (1), `warn` (0.1), `buffer` (0.1), `order` (`largest_loss`; or `largest_position`, `pro_rata`), `liquidation_fee_rate` (0) | Initial-margin admission, margin warning / call, forced `margin_call` liquidation orders. |
| `cash_flows` | `{"YYYY-MM-DD": amount}` | Deposits (positive) and withdrawals; returns become time-weighted. |
| `initial_positions` | `{symbol: {"quantity", "cost"}}` | Start from held positions at their cost. |
| `futures` | `symbols`, `settle_prices`, `expiries`, `final_prices`, `investor_type`, `roll` (`[{day, from, to}]`), `auto_expiry` (true) | Daily variation settlement, expiry close at the final settlement price, position limit, contract rolls. |
| `foreign` | `rooms` (`{symbol: shares}`) | Foreign-investor account: buys need FOL room. |
| `statuses` | exactly one of `path` (CSV `symbol,start,end,status`) or `spells` (`[{symbol, start, end?, status}]`) | Suspended stocks do not trade; restricted stocks follow the periodic-auction order types. |
| `corporate_actions.rights_policy` | `subscribe` (default), `sell`, `lapse` | What holders do with a rights entitlement unless the action says otherwise. |

### Margin call model

`margin` replaces the "ruin stops the run" rule: when equity is exhausted the engine sends forced liquidation orders for every position and the run continues, with no new strategy decisions, until the book is flat (then it halts if equity is still not positive). See [Financing, margin and settlement](financing.md#margin-model-and-margin-calls).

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
