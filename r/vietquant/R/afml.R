# Event sampling, information bars, labels, fractional differentiation and model
# validation (docs/labels-and-bars.md, docs/model-validation.md).

require_ml <- function(what) {
  require_py()
  if (!py_has("sklearn") || !py_has("numpy")) {
    stop(what, " needs numpy and scikit-learn in the Python environment ",
         "(install vietquant[ml])", call. = FALSE)
  }
  invisible(TRUE)
}

# One symbol's bars ordered by time.
symbol_bars <- function(df, symbol) {
  if (is.null(symbol)) {
    syms <- unique(df$symbol)
    if (length(syms) != 1L) {
      stop("`df` has several symbols; pass `symbol`", call. = FALSE)
    }
    symbol <- syms
  }
  check_symbol(df, symbol)
  d <- df[df$symbol == symbol, , drop = FALSE]
  list(data = d[order(d$ts), , drop = FALSE], symbol = symbol)
}

vec_or_scalar <- function(x) {
  x <- unname(x)
  if (length(x) > 1L) as.list(x) else x
}

#' Triple-barrier labels
#'
#' Labels events of one symbol by the first barrier touched: a take-profit at
#' `pt` times the target above the entry, a stop at `sl` times the target below,
#' and an optional vertical barrier (Lopez de Prado, *Advances in Financial
#' Machine Learning*, ch. 3). Scanning starts at the bar after the event; a
#' barrier already crossed by the open fills at the open; when both barriers lie
#' inside one bar the adverse one wins under `intrabar = "pessimistic"`. The
#' label carries `t1`, the time it is resolved, which purged cross-validation
#' needs.
#'
#' @param df A bars data frame.
#' @param symbol Symbol to label (optional when `df` has one symbol).
#' @param events Where to place events: integer bar positions (1-based, in time
#'   order of the symbol's bars) or `POSIXct` times; `NULL` uses every bar.
#'   See [vq_cusum_events()].
#' @param target Barrier width as a fraction of price: a number or one value
#'   per bar. `NULL` uses the exponentially weighted daily volatility with span
#'   `vol_span`.
#' @param pt,sl Profit-taking and stop multiples of the target; `NULL` disables
#'   a barrier.
#' @param vertical_bars Bars after which the label closes at the vertical
#'   barrier; `NULL` for none.
#' @param vol_span Span of the default target.
#' @param side Position side (`1` or `-1`, a number or one per bar) for
#'   meta-labelling; `NULL` for unsided labels.
#' @param intrabar `"pessimistic"`, `"ohlc"`, `"olhc"` or `"nearest"`.
#' @param entry `"close"` or `"next_open"`.
#' @param market Optional market id (such as `"vn.hose"`): barriers are
#'   snapped to the tick ladder, clipped to the daily price band and bars locked
#'   at the limits are skipped. Prices must be in VND.
#' @param use_ohlc Use open, high and low for first-touch (otherwise closes).
#' @param ... Further arguments of `vietquant.features.labels.triple_barrier`:
#'   `min_ret`, `vertical_sessions`, `min_hold_bars`, `min_hold_sessions`,
#'   `vertical_label`, `incomplete`.
#' @return A data frame with `ts`, `t1`, `label_end`, `entry_price`,
#'   `exit_price`, `ret`, `label`, `touch` (`"tp"`, `"sl"`, `"vertical"`,
#'   `"end"`), `bars_held`, `target`, `side`, `gap`, `both_touched`,
#'   `band_clipped` and `locked_bars`.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 400, 1)
#' ev <- vq_cusum_events(bars$close, 0.03, log = TRUE)
#' lab <- vq_triple_barrier(bars, "AAA", events = ev, vertical_bars = 10)
#' table(lab$label)
#' }
#' @export
vq_triple_barrier <- function(df, symbol = NULL, events = NULL, target = NULL, pt = 1, sl = 1,
                              vertical_bars = NULL, vol_span = 100, side = NULL,
                              intrabar = "pessimistic", entry = "close", market = NULL,
                              use_ohlc = TRUE, ...) {
  require_feature("vietquant.features.labels", "triple_barrier", "vq_triple_barrier()")
  check_bars(df)
  sb <- symbol_bars(df, symbol)
  if (!is.null(events)) {
    events <- if (inherits(events, c("POSIXt", "Date"))) {
      as.list(iso_instant(events))
    } else {
      as.list(as.integer(events) - 1L)
    }
  }
  rest <- compact(list(
    events = events, target = if (is.null(target)) NULL else vec_or_scalar(target),
    vol_span = as.integer(vol_span),
    vertical_bars = if (is.null(vertical_bars)) NULL else as.integer(vertical_bars),
    side = if (is.null(side)) NULL else vec_or_scalar(side),
    intrabar = intrabar, entry = entry, market = market, use_ohlc = isTRUE(use_ohlc), ...
  ))
  options <- c(list(pt = pt, sl = sl), rest)
  res <- py_r(vq_try(
    bridge$triple_barrier(df_to_json(sb$data), sb$symbol, vq_to_json(options))
  ))
  cols_df(res)
}

#' CUSUM event filter
#'
#' The symmetric CUSUM filter of Lopez de Prado (AFML snippet 2.4): an event
#' fires when the cumulative sum of changes since the last event exceeds
#' `threshold` in either direction. Bar 1 is never an event.
#'
#' @param values Numeric series, for example closes (with `log = TRUE`) or
#'   returns; no missing values.
#' @param threshold A number, or one value per bar (adaptive).
#' @param log Use log differences of `values`.
#' @return Integer positions (1-based) of the event bars, usable as `events`
#'   in [vq_triple_barrier()].
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 300, 1)
#' vq_cusum_events(bars$close, 0.03, log = TRUE)
#' }
#' @export
vq_cusum_events <- function(values, threshold, log = FALSE) {
  require_feature("vietquant.features.events", "cusum_events", "vq_cusum_events()")
  values <- num_vector(values, "values")
  if (anyNA(values)) {
    stop("`values` must not contain missing values", call. = FALSE)
  }
  num_vector(threshold, "threshold")
  idx <- py_r(vq_try(bridge$cusum_events(
    vec_json(values), value_json(threshold), isTRUE(log)
  )))
  as.integer(unlist(idx)) + 1L
}

#' Information-driven bars
#'
#' Builds bars from trades with the consolidators of
#' `vietquant.data.consolidate`: time, tick, volume and dollar bars, imbalance
#' and run bars (AFML ch. 2), Renko and range bars. Volume, dollar and count
#' bars close on the trade that reaches the threshold and never split a trade,
#' so total volume is conserved. Without a `side` column the tick rule signs
#' trades.
#'
#' @param trades A data frame with `ts` (`POSIXct`), `price` and `volume`, and
#'   optionally `side` (`1`/`-1`) and `auction` (logical).
#' @param kind One of `"time"`, `"tick"`, `"volume"`, `"dollar"`,
#'   `"tick_imbalance"`, `"volume_imbalance"`, `"dollar_imbalance"`,
#'   `"tick_run"`, `"volume_run"`, `"dollar_run"`, `"renko"`, `"range"`.
#' @param threshold Bar size: a time rule such as `"5min"` for time bars, a
#'   count, volume or dollar amount, a Renko brick or a range. For imbalance
#'   and run bars it is the first bar's expected threshold.
#' @param symbol Symbol written to the `symbol` column.
#' @param ... Consolidator options such as `expected_ticks`, `span`,
#'   `min_ticks`, `multiplier`, `flush`.
#' @return A data frame with `symbol`, `ts` (bar close), `open`, `high`, `low`,
#'   `close`, `volume`, `n_ticks`, `buy_volume`, `sell_volume`,
#'   `dollar_volume`, `t_start`, `t_end` and `threshold`.
#' @examples
#' \dontrun{
#' set.seed(1)
#' n <- 500
#' trades <- data.frame(
#'   ts = as.POSIXct("2026-01-05 09:00:00", tz = "UTC") + cumsum(rexp(n, 1)),
#'   price = 100 + cumsum(rnorm(n, 0, 0.05)), volume = sample(1:20, n, TRUE)
#' )
#' vq_information_bars(trades, "volume", 200, symbol = "X")
#' }
#' @export
vq_information_bars <- function(trades, kind = "volume", threshold = NULL, symbol = NULL, ...) {
  require_feature("vietquant.data.consolidate", "information_bars", "vq_information_bars()")
  if (!is.data.frame(trades)) {
    stop("`trades` must be a data.frame with ts, price and volume", call. = FALSE)
  }
  check_string(kind, "kind")
  res <- py_r(vq_try(bridge$information_bars(
    df_to_json(trades), kind, value_json(threshold),
    symbol, obj_json(compact(list(...)))
  )))
  cols_df(res)
}

#' Fractional differentiation
#'
#' Differences a series by a fractional order `d` (AFML ch. 5) so that it
#' becomes stationary while keeping memory. `d = 1` is the first difference.
#'
#' @param x Numeric series without missing values (typically log prices).
#' @param d Order of differentiation, at least 0.
#' @param thres Weight cut-off: for `method = "ffd"` the width of the fixed
#'   window is where weights fall below it (default 1e-5); for `"expanding"` it
#'   is the weight-loss cut-off (default 0.01).
#' @param method `"ffd"` (fixed-width window) or `"expanding"`.
#' @return A numeric vector aligned to `x`; `NA` where no full window exists.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 400, 1)
#' vq_frac_diff(log(bars$close), 0.4, thres = 1e-3)
#' }
#' @export
vq_frac_diff <- function(x, d, thres = NULL, method = "ffd") {
  require_feature("vietquant.features.fracdiff", "frac_diff_ffd", "vq_frac_diff()")
  x <- num_vector(x, "x")
  check_number(d, "d", 0)
  if (!is.null(thres)) {
    check_number(thres, "thres", 0)
  }
  out <- py_r(vq_try(bridge$frac_diff(
    vec_json(x), as.numeric(d), thres, check_string(method, "method")
  )))
  out <- as.numeric(unlist(out))
  out[is.nan(out)] <- NA_real_
  out
}

#' Combinatorial purged cross-validation
#'
#' Cuts the timeline into `n_groups` blocks and tests every choice of
#' `n_test_groups` of them (`ml.cv.cpcv_evaluate`). Training rows whose label
#' window touches a test block are purged and rows right after it embargoed.
#' The out-of-sample predictions stitch into `C(n_groups - 1, n_test_groups -
#' 1)` complete backtest paths, a distribution of out-of-sample scores instead
#' of one number. Needs numpy and scikit-learn (`vietquant[ml]`).
#'
#' @param panel Data frame with `ts` (`POSIXct`), the feature columns and the
#'   label column; one row per timestamp.
#' @param features Character vector of feature columns.
#' @param label Label column name.
#' @param n_groups,n_test_groups Number of blocks and blocks tested per split.
#' @param horizon Bars a label looks ahead (needed unless `label_end` is
#'   given).
#' @param embargo Timestamps embargoed after each test block.
#' @param label_end Optional column with the time each label resolves.
#' @param model Model name of `vietquant.ml.models.model_factory`
#'   (`"linear"`, ...).
#' @param model_params Named list of model parameters.
#' @param metric Path score: `"ic"` (correlation of prediction and label),
#'   `"sign_accuracy"` or `"neg_mse"`.
#' @return A list with `metrics` (one score per path), `paths` (data frame
#'   `path` (numbered from 0), `metric`, `n_rows`), `mean`, `std`, `n_splits`,
#'   `n_groups` and `n_test_groups`.
#' @examples
#' \dontrun{
#' set.seed(1)
#' n <- 200
#' x <- rnorm(n)
#' panel <- data.frame(ts = as.POSIXct("2020-01-01", tz = "UTC") + 86400 * seq_len(n),
#'                     x = x, y = 0.5 * x + rnorm(n, 0, 0.1))
#' vq_cpcv(panel, "x", "y", n_groups = 6, n_test_groups = 2, horizon = 3, embargo = 2)$mean
#' }
#' @export
vq_cpcv <- function(panel, features, label, n_groups = 6, n_test_groups = 2, horizon = NULL,
                    embargo = 0, label_end = NULL, model = "linear", model_params = list(),
                    metric = "ic") {
  require_feature("vietquant.ml.cv", "cpcv_evaluate", "vq_cpcv()")
  require_ml("vq_cpcv()")
  panel_check(panel, features, label)
  options <- compact(list(
    n_groups = as.integer(n_groups), n_test_groups = as.integer(n_test_groups),
    horizon = if (is.null(horizon)) NULL else as.integer(horizon),
    embargo = as.integer(embargo), label_end = label_end, model = model,
    model_params = if (length(model_params)) model_params else NULL, metric = metric
  ))
  res <- py_r(vq_try(bridge$cpcv(
    df_to_json(panel), as.list(datetime_columns(panel)), as.list(features), label,
    vq_to_json(options)
  )))
  s <- res$summary
  list(
    metrics = as.numeric(unlist(res$paths$metric$values)), paths = cols_df(res$paths),
    mean = s$mean, std = s$std, n_splits = s$n_splits, n_groups = s$n_groups,
    n_test_groups = s$n_test_groups
  )
}

panel_check <- function(panel, features, label) {
  if (!is.data.frame(panel) || !inherits(panel$ts, c("POSIXt", "Date"))) {
    stop("`panel` must be a data.frame with a time column `ts`", call. = FALSE)
  }
  missing <- setdiff(c(features, label), names(panel))
  if (length(missing)) {
    stop("`panel` has no column(s): ", paste(missing, collapse = ", "), call. = FALSE)
  }
  invisible(panel)
}

#' Out-of-sample feature importance (MDA)
#'
#' Mean decrease accuracy (`ml.importance.mda`): a model is fitted on each
#' purged training fold, and every feature is permuted in turn on the test
#' fold. Importance is the baseline score minus the permuted score, averaged
#' over repeats and then folds. Noise features score about 0 and can be
#' slightly negative. Strongly correlated features understate each other
#' (substitution effect). Needs numpy and scikit-learn (`vietquant[ml]`).
#'
#' @inheritParams vq_cpcv
#' @param n_splits Number of purged k-folds.
#' @param n_repeat Permutations per feature and fold.
#' @param scoring `"neg_mse"`, `"ic"`, `"accuracy"` or `"log_loss"`
#'   (higher is better).
#' @param seed Integer seed of the permutations.
#' @return A data frame with `feature`, `importance` and `std_err` (across
#'   folds).
#' @examples
#' \dontrun{
#' set.seed(1)
#' n <- 200
#' x1 <- rnorm(n)
#' panel <- data.frame(ts = as.POSIXct("2020-01-01", tz = "UTC") + 86400 * seq_len(n),
#'                     x1 = x1, noise = rnorm(n), y = 0.5 * x1 + rnorm(n, 0, 0.1))
#' vq_feature_importance(panel, c("x1", "noise"), "y", horizon = 3, embargo = 2, seed = 1)
#' }
#' @export
vq_feature_importance <- function(panel, features, label, n_splits = 5, horizon = NULL,
                                  embargo = 0, n_repeat = 5, scoring = "neg_mse", seed = 0,
                                  model = "linear", model_params = list()) {
  require_feature("vietquant.ml.importance", "mda", "vq_feature_importance()")
  require_ml("vq_feature_importance()")
  panel_check(panel, features, label)
  options <- compact(list(
    n_splits = as.integer(n_splits),
    horizon = if (is.null(horizon)) NULL else as.integer(horizon),
    embargo = as.integer(embargo), n_repeat = as.integer(n_repeat), scoring = scoring,
    seed = as.integer(seed), model = model,
    model_params = if (length(model_params)) model_params else NULL
  ))
  res <- py_r(vq_try(bridge$feature_importance(
    df_to_json(panel), as.list(datetime_columns(panel)), as.list(features), label,
    vq_to_json(options)
  )))
  cols_df(res)
}
