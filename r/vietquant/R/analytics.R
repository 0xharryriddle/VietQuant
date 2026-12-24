# Event study, Monte Carlo, HFT backtests, look-ahead audits and VN futures helpers
# (docs/analytics.md, docs/hft.md, docs/strategy-audit.md, docs/derivatives.md).

#' Event study
#'
#' Average abnormal return (AR) and cumulative abnormal return (CAR) around
#' events (`vietquant.research.event_study.event_study`). Offset 0 is the first
#' bar at or after the event time; stamp an after-close announcement with the
#' next session. Events that cannot be measured are returned in `skipped`, never
#' dropped silently; when none can be measured the error names the first five
#' reasons. Prices and benchmark may come in any row order: each series is sorted
#' by time first.
#'
#' @param events Data frame with `symbol` and `ts` (`POSIXct`), and optionally
#'   a numeric column to split events by (`by_quantile`).
#' @param prices A bars data frame covering the event symbols.
#' @param benchmark Optional bars data frame of one series (columns `ts`,
#'   `close`), needed for `"market_adjusted"` and `"market_model"`.
#' @param window Offsets `c(start, end)` to measure.
#' @param model `"market_adjusted"`, `"mean_adjusted"` or `"market_model"`.
#' @param estimation Offsets `c(start, end)` of the estimation window (must end
#'   before `window[1]`).
#' @param by_quantile Name of an `events` column to split into `quantiles`
#'   groups next to the group `all`.
#' @param quantiles Number of groups.
#' @param n_boot Bootstrap resamples of whole events for the interval.
#' @param alpha One minus the interval level.
#' @param seed Integer seed.
#' @return A list with `table` (`group`, `offset`, `avg_ar`, `ar_t_stat`,
#'   `car`, `se`, `t_stat`, `p_value`, `ci_low`, `ci_high`, `n`), `events`
#'   (`symbol`, `ts`, `group`, `car` per event used) and `skipped` (`symbol`,
#'   `ts`, `reason`).
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars(c("A", "B", "C", "D"), 300, 1)
#' bench <- bars[bars$symbol == "A", ]
#' ev <- data.frame(symbol = c("B", "C", "D"), ts = bench$ts[c(150, 160, 170)])
#' vq_event_study(ev, bars, bench, window = c(-3, 10), n_boot = 100, seed = 1)$table
#' }
#' @export
vq_event_study <- function(events, prices, benchmark = NULL, window = c(-5, 20),
                           model = "market_adjusted", estimation = c(-130, -31),
                           by_quantile = NULL, quantiles = 3, n_boot = 500, alpha = 0.05,
                           seed = 0) {
  require_feature("vietquant.research.event_study", "event_study", "vq_event_study()")
  check_bars(prices)
  if (!is.data.frame(events) || !all(c("symbol", "ts") %in% names(events))) {
    stop("`events` must be a data.frame with `symbol` and `ts`", call. = FALSE)
  }
  if (!is.null(benchmark) && !all(c("ts", "close") %in% names(benchmark))) {
    stop("`benchmark` must be a data.frame with `ts` and `close`", call. = FALSE)
  }
  if (length(window) != 2L || length(estimation) != 2L) {
    stop("`window` and `estimation` must be c(start, end)", call. = FALSE)
  }
  options <- compact(list(
    window = as.list(as.integer(window)), model = model,
    estimation = as.list(as.integer(estimation)), by_quantile = by_quantile,
    quantiles = as.integer(quantiles), n_boot = as.integer(n_boot), alpha = alpha,
    seed = as.integer(seed)
  ))
  res <- py_r(vq_try(bridge$event_study(
    df_to_json(events), df_to_json(prices[, c("symbol", "ts", "close")]),
    if (is.null(benchmark)) NULL else df_to_json(benchmark[, c("ts", "close")]),
    vq_to_json(options)
  )))
  sk <- res$skipped
  skipped <- data.frame(
    symbol = vapply(sk, function(r) as.character(r[[1]]), character(1)),
    ts = as.POSIXct(vapply(sk, function(r) as.character(r[[2]]), character(1)),
                    format = "%Y-%m-%dT%H:%M:%S", tz = "UTC"),
    reason = vapply(sk, function(r) as.character(r[[3]]), character(1)),
    stringsAsFactors = FALSE
  )
  list(table = cols_df(res$table), events = cols_df(res$events), skipped = as_df(skipped))
}

#' Monte Carlo path risk
#'
#' Resamples a return series into `sims` paths (`vietquant.analytics.montecarlo`)
#' and reports the probability of hitting a bust or goal level and the
#' distribution of final return, CAGR, Sharpe and maximum drawdown. Seeded.
#'
#' @param returns Numeric per-period returns without missing values.
#' @param sims Number of simulated paths.
#' @param bust Cumulative return (negative) that counts as ruin; `NULL`
#'   disables it.
#' @param goal Cumulative return (positive) that counts as success; `NULL`
#'   disables it.
#' @param method `"iid"` (independent draws) or `"block"` (circular blocks that
#'   keep serial dependence).
#' @param seed Integer seed.
#' @param block Block length for `"block"` (default about `sqrt(n)`).
#' @param horizon Periods per path (default `length(returns)`).
#' @param compound Compound returns (`FALSE` adds them).
#' @param periods_per_year Periods per year for CAGR and Sharpe.
#' @return A named list: `bust_probability`, `goal_probability`,
#'   `bust_first_probability`, `goal_first_probability` and the summaries
#'   `final_return`, `cagr`, `sharpe`, `max_drawdown` (each with `mean`, `std`,
#'   `p05`, `p25`, `p50`, `p75`, `p95`).
#' @examples
#' \dontrun{
#' set.seed(1)
#' vq_montecarlo(rnorm(250, 0.0005, 0.01), sims = 500, seed = 1)$bust_probability
#' }
#' @export
vq_montecarlo <- function(returns, sims = 1000, bust = -0.2, goal = 0.5, method = "iid",
                          seed = 0, block = NULL, horizon = NULL, compound = TRUE,
                          periods_per_year = 252) {
  require_feature("vietquant.analytics", "montecarlo", "vq_montecarlo()")
  returns <- num_vector(returns, "returns")
  if (!length(returns) || anyNA(returns)) {
    stop("`returns` must be a non-empty numeric vector without missing values", call. = FALSE)
  }
  options <- c(
    list(sims = as.integer(sims), bust = bust, goal = goal, method = method,
         seed = as.integer(seed), compound = isTRUE(compound),
         periods_per_year = as.integer(periods_per_year)),
    compact(list(block = if (is.null(block)) NULL else as.integer(block),
                 horizon = if (is.null(horizon)) NULL else as.integer(horizon)))
  )
  py_r(vq_try(bridge$montecarlo(vec_json(returns), vq_to_json(options))))
}

#' High-frequency tick and order-book backtest
#'
#' Runs `vietquant.hft.config.run_config`, the same config as
#' `vietquant hft run`: a tick/L2/L3 backtest with queue-position, latency and
#' exchange fill models (docs/hft.md). The config is an R named list with the
#' keys `data`, `asset`, `latency`, `queue`, `exchange`, `fees`, `initial_cash`,
#' `record_interval_ns` and `strategy`; write decimals as strings.
#'
#' @param config Named list; see the docs for the sections.
#' @return A list with `stats` (named list of run statistics), `equity` (data
#'   frame `ts`, `ts_ns`, `position`, `equity`) and `fills` (`ts`, `ts_ns`,
#'   `order_id`, `side`, `price_ticks`, `qty_lots`, `maker`, `fee`). `ts` is
#'   `POSIXct` and can differ from the nanosecond stamp by up to 0.25
#'   microseconds; `ts_ns` is the exact stamp in nanoseconds since 1970 as text.
#'   The nanosecond values in `stats` (`start_ts`, `end_ts`) are doubles, exact to
#'   within 128 ns.
#' @examples
#' \dontrun{
#' res <- vq_hft_run(list(
#'   data = list(source = "synthetic", seed = 7, duration_s = 20),
#'   asset = list(tick_size = "0.01", lot_size = "1"),
#'   latency = list(model = "constant", entry_ns = 1000000, response_ns = 1000000),
#'   queue = "risk_averse",
#'   strategy = list(name = "market_maker", half_spread_ticks = 2)
#' ))
#' res$stats
#' }
#' @export
vq_hft_run <- function(config) {
  require_feature("vietquant.hft.config", "run_config", "vq_hft_run()")
  if (!is.list(config)) {
    stop("`config` must be a named list", call. = FALSE)
  }
  res <- py_r(vq_try(bridge$hft_run(vq_to_json(config))))
  equity <- cols_df(res$equity)
  fills <- cols_df(res$fills)
  equity <- as_df(data.frame(ts = as_posix_ns(equity$ts_ns), ts_ns = equity$ts_ns,
                             position = equity$position, equity = equity$equity))
  fills <- as_df(data.frame(ts = as_posix_ns(fills$ts_ns), fills))
  list(stats = res$stats, equity = equity, fills = fills)
}

#' Look-ahead audit of a strategy config
#'
#' Backtests the config, then re-runs it on data truncated at sampled decision
#' times and compares the decisions (`vietquant.research.lookahead`). Causal
#' code behaves identically; a difference means the decision used data after its
#' own time. Leakage that does not change when later data is removed (for
#' example an offline model trained on the future) is not detected.
#'
#' @param config A lab backtest config (named list).
#' @param base_dir Directory for relative paths in `config`.
#' @param data Optional bars data frame, as for [vq_backtest()].
#' @param n_signals Number of order times to sample.
#' @param n_quiet Number of times without orders to sample (`NULL` for the
#'   default).
#' @param min_signals Fewer order times than this give `"inconclusive"`.
#' @param seed Integer seed of the sampling.
#' @param tolerance Numeric tolerance when comparing recorded values.
#' @return An object of class `vq_lookahead_audit`: a list with `status`
#'   (`"pass"`, `"biased"` or `"inconclusive"`), `message`, the counts
#'   `n_decision_times`, `n_order_times`, `n_sampled`, `n_runs`,
#'   `biased_entry_signals`, `biased_exit_signals`, `biased_quiet`,
#'   `biased_fields` (data frame `field`, `first_time`, `count`) and
#'   `differences` (list of the first differing decisions).
#' @examples
#' \dontrun{
#' vq_audit_lookahead(list(
#'   data = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 120, seed = 3)),
#'   strategy = list(name = "sma_crossover", params = list(fast = 5, slow = 20))
#' ), n_signals = 5)$status
#' }
#' @export
vq_audit_lookahead <- function(config, base_dir = NULL, data = NULL, n_signals = 20,
                               n_quiet = NULL, min_signals = 5, seed = 0, tolerance = 1e-9) {
  require_feature("vietquant.research.lookahead", "audit_lookahead", "vq_audit_lookahead()")
  if (!is.list(config)) {
    stop("`config` must be a named list", call. = FALSE)
  }
  if (!is.null(data)) {
    prepared <- attach_bars(config, data)
    config <- prepared$config
    on.exit(unlink(prepared$path), add = TRUE)
  }
  options <- compact(list(
    n_signals = as.integer(n_signals), n_quiet = if (is.null(n_quiet)) NULL else as.integer(n_quiet),
    min_signals = as.integer(min_signals), seed = as.integer(seed), tolerance = tolerance
  ))
  res <- py_r(vq_try(bridge$audit_lookahead(
    vq_to_json(config), if (is.null(base_dir)) NULL else normalizePath(base_dir),
    vq_to_json(options)
  )))
  bf <- res$biased_fields
  res$biased_fields <- as_df(data.frame(
    field = vapply(bf, function(b) as.character(b$field), character(1)),
    first_time = vapply(bf, function(b) as.character(b$first_time), character(1)),
    count = vapply(bf, function(b) as.numeric(b$count), numeric(1)),
    stringsAsFactors = FALSE
  ))
  structure(res, class = "vq_lookahead_audit")
}

#' @export
print.vq_lookahead_audit <- function(x, ...) {
  cat("<vq_lookahead_audit> ", toupper(x$status), ": ", x$message, "\n", sep = "")
  cat(sprintf("  sampled %d of %d decision times, %d backtests; biased entries %d, exits %d, quiet %d\n",
              x$n_sampled, x$n_decision_times, x$n_runs, x$biased_entry_signals,
              x$biased_exit_signals, x$biased_quiet))
  invisible(x)
}

#' Continuous futures series with a roll log
#'
#' Stitches contract series into one continuous series
#' (`vietquant.data.continuous.continuous_series`): the front contract is used
#' until a roll rule fires, then the next one; earlier segments can be
#' back-adjusted so the series has no roll jump. The gap is measured on the
#' last session of the old contract, so both contracts need a bar there.
#'
#' @param contracts Data frame with `symbol`, `day` (`Date`), `open`, `high`,
#'   `low`, `close`, and optionally `volume`, `open_interest` and `expiry`
#'   (`Date`, one per contract). Without `expiry` the symbols must be VN30F
#'   codes (such as `"VN30F2612"`) whose expiry is derived. `day` and `expiry`
#'   may also be ISO text or `POSIXct`; a `POSIXct` gives the calendar day in its
#'   own time zone.
#' @param roll `"expiry"` (roll `days_before` sessions before expiry),
#'   `"volume"` or `"oi"` (roll when the next contract's volume or open
#'   interest exceeds the current one's).
#' @param days_before Sessions before expiry for `roll = "expiry"`.
#' @param adjust `"none"`, `"difference"` or `"ratio"`.
#' @return A list with `series` (`day`, `contract`, `open`, `high`, `low`,
#'   `close`, `volume`, `open_interest`, `close_raw`), `rolls` (`day`, `gap_day`,
#'   `from`, `to`, `reason`, `old_close`, `new_close`, `gap`), `roll` and
#'   `adjust`.
#' @examples
#' \dontrun{
#' days <- seq(as.Date("2026-01-05"), by = "day", length.out = 20)
#' days <- days[!format(days, "%u") %in% c("6", "7")]
#' mk <- function(sym, expiry, add) data.frame(symbol = sym, day = days, open = 100 + add,
#'   high = 101 + add, low = 99 + add, close = 100 + add, expiry = expiry)
#' cs <- vq_continuous_futures(rbind(mk("A", as.Date("2026-01-16"), 0),
#'                                   mk("B", as.Date("2026-02-20"), 2)))
#' cs$rolls
#' }
#' @export
vq_continuous_futures <- function(contracts, roll = "expiry", days_before = 1,
                                  adjust = "difference") {
  require_feature("vietquant.data.continuous", "continuous_series", "vq_continuous_futures()")
  if (!is.data.frame(contracts) ||
      !all(c("symbol", "day", "open", "high", "low", "close") %in% names(contracts))) {
    stop("`contracts` must have symbol, day, open, high, low and close", call. = FALSE)
  }
  contracts$day <- format(local_date(contracts$day), "%Y-%m-%d")
  if ("expiry" %in% names(contracts)) {
    contracts$expiry <- format(local_date(contracts$expiry), "%Y-%m-%d")
  }
  options <- list(roll = check_string(roll, "roll"), days_before = as.integer(days_before),
                  adjust = check_string(adjust, "adjust"))
  res <- py_r(vq_try(bridge$continuous_futures(
    df_to_json(contracts), vq_to_json(options)
  )))
  series <- cols_df(res$series)
  series$day <- as.Date(series$day)
  rolls <- cols_df(res$rolls)
  if (nrow(rolls)) {
    rolls$day <- as.Date(rolls$day)
    rolls$gap_day <- as.Date(rolls$gap_day)
  }
  list(series = series, rolls = rolls, roll = res$roll, adjust = res$adjust)
}

#' VN30F settlement prices
#'
#' Computes a VN30F settlement price following the VSDC rules implemented in
#' `vietquant.markets.vn30f`; unsourced details of the rules are marked
#' `[unverified]` there and are configurable.
#'
#' * `kind = "daily"`: the volume-weighted mean price of the day's trades,
#'   excluding opening-auction and negotiated trades.
#' * `kind = "final"`: the final settlement price from the VN30 index tape of
#'   the contract's last day: the trimmed mean of the continuous-session values
#'   plus the closing-call values.
#'
#' @param data For `"daily"`: data frame with `price`, `volume` (integer) and
#'   optionally logical `opening_auction` and `negotiated`. For `"final"`: data
#'   frame with `ts` (`POSIXct`) and `value` (index level).
#' @param kind `"daily"` or `"final"`.
#' @param ... Options of the Python function: `fallback` and `digits` for
#'   `"daily"`; `day` (`Date`), `trim`, `digits`, `window_start`,
#'   `continuous_end`, `window_end` (`"HH:MM:SS"` text) for `"final"`.
#' @return The settlement price as a number; the attribute `"exact"` holds the
#'   exact decimal string.
#' @examples
#' \dontrun{
#' trades <- data.frame(price = c(1250.1, 1250.5, 1251), volume = c(10L, 20L, 30L))
#' vq_vn30f_settlement(trades, "daily")
#' }
#' @export
vq_vn30f_settlement <- function(data, kind = "daily", ...) {
  require_feature("vietquant.markets.vn30f", "daily_settlement_price", "vq_vn30f_settlement()")
  kind <- match.arg(kind, c("daily", "final"))
  need <- if (kind == "daily") c("price", "volume") else c("ts", "value")
  if (!is.data.frame(data) || !all(need %in% names(data))) {
    stop("`data` must be a data.frame with ", paste(need, collapse = " and "), call. = FALSE)
  }
  opts <- list(...)
  if (inherits(opts$day, "Date")) {
    opts$day <- format(opts$day, "%Y-%m-%d")
  }
  txt <- py_r(vq_try(bridge$vn30f_settlement(
    kind, df_to_json(data), obj_json(compact(opts))
  )))
  structure(as.numeric(txt), exact = txt)
}
