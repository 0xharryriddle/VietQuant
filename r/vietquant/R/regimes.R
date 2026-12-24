# Market-regime research wrappers: ACF, rule-based and HMM regimes, persistence,
# per-regime performance, trade-level analysis and the random-filter benchmark.

# A vector as a JSON array (NA, NaN and Inf become null, doubles keep 17 significant digits).
vec_json <- function(x) {
  as.character(jsonlite::toJSON(x, na = "null", digits = I(17)))
}

regime_palette <- c(
  trend_quiet = "#2e7d32", trend_volatile = "#ef6c00",
  range_quiet = "#1565c0", range_volatile = "#c62828"
)

state_colours <- function(labels) {
  labels <- sort(unique(stats::na.omit(labels)))
  known <- regime_palette[labels]
  extra <- grDevices::hcl.colors(max(length(labels), 2L), "Dark 3")
  out <- ifelse(is.na(known), extra[seq_along(labels)], known)
  stats::setNames(unname(out), labels)
}

check_symbol <- function(df, symbol) {
  check_bars(df)
  if (!is.character(symbol) || length(symbol) != 1L || is.na(symbol)) {
    stop("`symbol` must be a single string", call. = FALSE)
  }
  if (!symbol %in% df$symbol) {
    stop(sprintf("symbol '%s' is not in `df`", symbol), call. = FALSE)
  }
  invisible(symbol)
}

check_number <- function(x, name, min = -Inf) {
  if (!is.numeric(x) || length(x) != 1L || is.na(x) || x < min) {
    stop(sprintf("`%s` must be a single number >= %s", name, format(min)), call. = FALSE)
  }
  invisible(x)
}

num_vector <- function(x, name) {
  if (!is.numeric(x)) {
    stop(sprintf("`%s` must be a numeric vector", name), call. = FALSE)
  }
  as.numeric(x)
}

label_vector <- function(x, name) {
  if (is.factor(x)) {
    x <- as.character(x)
  }
  if (!is.character(x)) {
    stop(sprintf("`%s` must be a character vector of regime labels", name), call. = FALSE)
  }
  x
}

# Simple close-to-close returns of one symbol (first symbol when `symbol` is NULL).
close_returns <- function(df, symbol = NULL) {
  check_bars(df)
  if (is.null(symbol)) {
    symbol <- df$symbol[1L]
  }
  check_symbol(df, symbol)
  d <- df[df$symbol == symbol, , drop = FALSE]
  d <- d[order(d$ts), , drop = FALSE]
  cl <- as.numeric(d$close)
  c(NA_real_, cl[-1L] / cl[-length(cl)] - 1)
}

# A POSIXct, POSIXlt, Date or text time as ISO-8601 text for Python (NULL stays NULL). ISO text
# with a "T" or a zone goes as is (the bridge reads it, UTC without an offset); other text is
# read by as.POSIXct() as UTC, so "2020/01/01", "2020-1-1" and "2020-01-01 09:00" work.
iso_instant <- function(x) {
  if (is.null(x)) {
    return(NULL)
  }
  if (inherits(x, c("POSIXt", "Date"))) {
    return(iso_utc(x))
  }
  x <- as.character(x)
  plain <- !is.na(x) & !grepl("T|Z$|[+-][0-9]{2}:?[0-9]{2}$", x)
  x[plain] <- vapply(x[plain], function(s) {
    t <- as.POSIXct(s, tz = "UTC", optional = TRUE)
    if (is.na(t)) {
      stop("cannot read '", s, "' as a date or time", call. = FALSE)
    }
    iso_utc(t)
  }, character(1))
  x
}

#' Autocorrelation of returns (or absolute returns) with Ljung-Box tests
#'
#' Returns usually have no linear memory, while absolute returns (a volatility
#' proxy) do: the contrast that motivates volatility regimes. The result has
#' one row per lag with Bartlett bands around zero and the cumulative
#' Ljung-Box statistic up to that lag.
#'
#' @param df_or_returns A bars data frame (the close-to-close returns of
#'   `symbol` are used) or a numeric vector of returns; missing values are
#'   dropped.
#' @param nlags Number of lags (at least 1).
#' @param absolute Use `abs(returns)` instead of returns.
#' @param symbol Symbol to use when a bars data frame is given; defaults to
#'   the first one.
#' @param alpha Two-sided level of the Bartlett bands.
#' @return A data frame of class `vq_acf` with `lag`, `acf`, `lower`, `upper`,
#'   `q_stat` and `p_value` (Ljung-Box up to that lag). `ggplot2::autoplot()`
#'   draws the bars with the bands.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 500, 1)
#' vq_acf(bars, 20)
#' vq_acf(bars, 20, absolute = TRUE)
#' }
#' @export
vq_acf <- function(df_or_returns, nlags = 40, absolute = FALSE, symbol = NULL, alpha = 0.05) {
  require_feature("vietquant.stats", "acf_table", "vq_acf()")
  check_number(nlags, "nlags", 1)
  x <- if (is.data.frame(df_or_returns)) {
    close_returns(df_or_returns, symbol)
  } else {
    num_vector(df_or_returns, "df_or_returns")
  }
  x <- x[is.finite(x)]
  if (isTRUE(absolute)) {
    x <- abs(x)
  }
  tab <- vq_try(bridge$acf_table(vec_json(x), as.integer(nlags), as.numeric(alpha)))
  out <- table_to_df(tab)
  class(out) <- c("vq_acf", class(out))
  attr(out, "absolute") <- isTRUE(absolute)
  out
}

#' @rdname vq_acf
#' @param object A `vq_acf`.
#' @param ... Unused.
#' @exportS3Method ggplot2::autoplot
autoplot.vq_acf <- function(object, ...) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("autoplot() needs the 'ggplot2' package", call. = FALSE)
  }
  d <- as.data.frame(unclass(object))
  title <- if (isTRUE(attr(object, "absolute"))) "ACF of absolute returns" else "ACF of returns"
  ggplot2::ggplot(d, ggplot2::aes(x = .data$lag, y = .data$acf)) +
    ggplot2::geom_col(fill = "#4393c3", width = 0.6) +
    ggplot2::geom_line(ggplot2::aes(y = .data$upper), colour = "#d6604d", linetype = "dashed") +
    ggplot2::geom_line(ggplot2::aes(y = .data$lower), colour = "#d6604d", linetype = "dashed") +
    ggplot2::geom_hline(yintercept = 0) +
    ggplot2::labs(x = "Lag", y = "Autocorrelation", title = title)
}

#' Rule-based regimes: directionality x volatility
#'
#' Labels every bar of one symbol as `trend_quiet`, `trend_volatile`,
#' `range_quiet` or `range_volatile` from percentile ranks of a volatility
#' indicator and a directionality indicator, with hysteresis and a minimum
#' spell length. The label at bar `t` is **causal** (known at the close of
#' `t`); trade on it with a lag of `spec$shift` bars. `full_sample = TRUE`
#' uses whole-sample percentiles and is a look-ahead variant for teaching
#' only.
#'
#' @param df A bars data frame.
#' @param symbol Symbol to classify.
#' @param spec Named list of `RegimeSpec` fields: `volatility`
#'   (`"realized_vol"`, `"atr_pct"`, `"garch"`), `vol_window`, `direction`
#'   (`"efficiency_ratio"`, `"adx"`, `"variance_ratio"`, `"hurst"`,
#'   `"regression_r2"`), `dir_window`, `percentile_window`, `vol_quantile`,
#'   `dir_quantile`, `hysteresis`, `min_duration`, `shift`, `full_sample`.
#'   Omitted fields use the Python defaults.
#' @return An object of class `vq_regimes`: a list with `table` (`ts`, `close`,
#'   `ret`, `vol`, `direction`, `vol_pct`, `dir_pct`, `high_vol`, `trending`,
#'   `regime`; `regime` is `NA` during warm-up), `n_switches`, `symbol`,
#'   `spec` and `look_ahead`. Methods: `print`, `plot` (price shaded by
#'   regime) and `ggplot2::autoplot`.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 600, 1)
#' r <- vq_regimes(bars, "AAA", list(vol_quantile = 0.6))
#' r
#' plot(r)
#' }
#' @export
vq_regimes <- function(df, symbol, spec = list()) {
  require_feature("vietquant.regimes", "classify_regimes", "vq_regimes()")
  check_symbol(df, symbol)
  if (!is.list(spec)) {
    stop("`spec` must be a named list", call. = FALSE)
  }
  res <- vq_try(bridge$regimes(df_to_bars(df), symbol, vq_to_json(spec)))
  new_vq_regimes(
    table = table_to_df(res$table), symbol = symbol, spec = spec,
    n_switches = py_r(res$n_switches),
    look_ahead = py_r(res$look_ahead), py = res
  )
}

new_vq_regimes <- function(table, symbol, spec, n_switches, look_ahead, py) {
  structure(
    list(table = table, symbol = symbol, spec = spec, n_switches = n_switches,
         look_ahead = look_ahead),
    class = "vq_regimes", py = py
  )
}

#' @export
print.vq_regimes <- function(x, ...) {
  lab <- x$table$regime
  cat("<vq_regimes> ", x$symbol, if (x$look_ahead) " [look-ahead: full-sample percentiles]" else "",
      "\n", sep = "")
  cat(sprintf("  %d bars, %d classified, %d switches\n", nrow(x$table), sum(!is.na(lab)),
              x$n_switches))
  share <- table(lab) / max(sum(!is.na(lab)), 1L)
  for (nm in names(share)) {
    cat(sprintf("  %-15s %s\n", nm, fmt_pct(as.numeric(share[[nm]]))))
  }
  invisible(x)
}

# Contiguous spells of a label vector as start/end indices.
label_runs <- function(lab) {
  lab <- as.character(lab)
  n <- length(lab)
  if (!n) {
    return(data.frame(start = integer(), end = integer(), label = character()))
  }
  brk <- c(TRUE, lab[-1L] != lab[-n] | is.na(lab[-1L]) != is.na(lab[-n]))
  brk[is.na(brk)] <- TRUE
  start <- which(brk)
  end <- c(start[-1L] - 1L, n)
  runs <- data.frame(start = start, end = end, label = lab[start], stringsAsFactors = FALSE)
  runs[!is.na(runs$label), , drop = FALSE]
}

#' Plot regimes
#'
#' `plot()` draws the price with each regime's spells shaded; `autoplot()`
#' (needs ggplot2) does the same as a `ggplot`.
#'
#' @param x,object A `vq_regimes` or `vq_hmm_regimes`.
#' @param ... Passed to the base [graphics::plot()] of the price.
#' @return `plot()` returns `x` invisibly; `autoplot()` a `ggplot`.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 600, 1)
#' plot(vq_regimes(bars, "AAA"))
#' plot(vq_hmm_regimes(bars, "AAA"))
#' }
#' @name plot.vq_regimes
#' @export
plot.vq_regimes <- function(x, ...) {
  tab <- x$table
  plot_shaded(tab$ts, tab$close, tab$regime, main = paste(x$symbol, "regimes"), ...)
  invisible(x)
}

plot_shaded <- function(ts, y, labels, main = "", ...) {
  graphics::plot(ts, y, type = "n", xlab = "", ylab = "Close", main = main, ...)
  runs <- label_runs(labels)
  cols <- state_colours(labels)
  usr <- graphics::par("usr")
  for (i in seq_len(nrow(runs))) {
    lo <- ts[max(runs$start[i] - 1L, 1L)]
    hi <- ts[runs$end[i]]
    graphics::rect(lo, usr[3L], hi, usr[4L], col = grDevices::adjustcolor(cols[[runs$label[i]]], 0.25),
                   border = NA)
  }
  graphics::lines(ts, y)
  if (length(cols)) {
    graphics::legend("topleft", names(cols), fill = grDevices::adjustcolor(cols, 0.4), bty = "n",
                     cex = 0.8)
  }
}

autoplot_shaded <- function(ts, y, labels, title) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("autoplot() needs the 'ggplot2' package", call. = FALSE)
  }
  runs <- label_runs(labels)
  d <- data.frame(ts = ts, y = y)
  p <- ggplot2::ggplot()
  if (nrow(runs)) {
    rects <- data.frame(
      xmin = ts[pmax(runs$start - 1L, 1L)], xmax = ts[runs$end], regime = runs$label
    )
    cols <- state_colours(labels)
    p <- p +
      ggplot2::geom_rect(
        data = rects,
        ggplot2::aes(xmin = .data$xmin, xmax = .data$xmax, ymin = -Inf, ymax = Inf,
                     fill = .data$regime),
        alpha = 0.25
      ) +
      ggplot2::scale_fill_manual(values = cols)
  }
  p + ggplot2::geom_line(data = d, ggplot2::aes(x = .data$ts, y = .data$y)) +
    ggplot2::labs(x = NULL, y = "Close", fill = NULL, title = title)
}

#' @rdname plot.vq_regimes
#' @exportS3Method ggplot2::autoplot
autoplot.vq_regimes <- function(object, ...) {
  tab <- object$table
  autoplot_shaded(tab$ts, tab$close, tab$regime, paste(object$symbol, "regimes"))
}

#' Hidden Markov regimes
#'
#' Fits a Gaussian HMM to features of one symbol and returns per-bar state
#' probabilities. With `probabilities = "filtered"` (the default) the state at
#' `t` uses data up to `t` only; `"smoothed"` uses the whole sample and is a
#' **look-ahead** variant. Give `train_end` to fit the model on bars up to
#' that time and only filter afterwards (out-of-sample).
#'
#' @param df A bars data frame.
#' @param symbol Symbol to model.
#' @param n_states Number of hidden states (at least 2).
#' @param features Any of `"ret"`, `"abs_ret"`, `"vol"` (20-bar volatility); the
#'   first one orders the states.
#' @param train_end `POSIXct`/`Date`/text time (as for `start` in
#'   [vq_synthetic_bars()], UTC when it has no offset); fit on bars up to it. `NULL`
#'   fits on all bars.
#' @param probabilities `"filtered"` or `"smoothed"`.
#' @param seed Integer seed of the fit.
#' @return An object of class `vq_hmm_regimes`: a list with `table` (`ts`,
#'   `state` (numbered from 0), `p_state_0`, ...), `model` (`means`, `variances`, `transmat`,
#'   `loglik`), `features`, `probabilities`, `train_end`, `n_train`,
#'   `n_states` and `look_ahead`. Methods: `print`, `plot`, `autoplot`.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 600, 1)
#' h <- vq_hmm_regimes(bars, "AAA", n_states = 2, train_end = "2020-06-30")
#' h$model$transmat
#' }
#' @export
vq_hmm_regimes <- function(df, symbol, n_states = 2, features = c("ret", "vol"),
                           train_end = NULL, probabilities = "filtered", seed = 0) {
  require_feature("vietquant.regimes", "hmm_regimes", "vq_hmm_regimes()")
  check_symbol(df, symbol)
  check_number(n_states, "n_states", 2)
  if (!is.character(features) || !length(features)) {
    stop("`features` must be a character vector", call. = FALSE)
  }
  probabilities <- match.arg(probabilities, c("filtered", "smoothed"))
  te <- iso_instant(train_end)
  res <- vq_try(bridge$hmm(
    df_to_bars(df), symbol, as.integer(n_states), as.list(features), te, probabilities,
    as.integer(seed)
  ))
  model <- py_r(bridge$hmm_model(res))
  model <- lapply(model, function(m) if (is.list(m)) do.call(rbind, m) else m)
  tab <- table_to_df(res$table)
  tab$state <- as.character(tab$state)
  bars <- df[df$symbol == symbol, , drop = FALSE]
  structure(
    list(
      table = tab, symbol = symbol, model = model, features = features,
      probabilities = probabilities,
      train_end = if (is.null(train_end)) NULL else te,
      n_train = py_r(res$n_train),
      n_states = as.integer(n_states),
      look_ahead = py_r(res$look_ahead),
      close = bars$close[match(tab$ts, bars$ts)]
    ),
    class = "vq_hmm_regimes", py = res
  )
}

#' @export
print.vq_hmm_regimes <- function(x, ...) {
  cat("<vq_hmm_regimes> ", x$symbol, ": ", x$n_states, " states, features ",
      paste(x$features, collapse = "+"), "\n", sep = "")
  cat(sprintf("  %s probabilities%s; fitted on %d bars%s\n", x$probabilities,
              if (x$look_ahead) " (look-ahead)" else "", x$n_train,
              if (is.null(x$train_end)) " (in-sample)" else paste0(" up to ", x$train_end)))
  print(round(x$model$transmat, 3))
  invisible(x)
}

#' @rdname plot.vq_regimes
#' @export
plot.vq_hmm_regimes <- function(x, ...) {
  tab <- x$table
  plot_shaded(tab$ts, x$close, tab$state, main = paste(x$symbol, "HMM states"), ...)
  invisible(x)
}

#' @rdname plot.vq_regimes
#' @exportS3Method ggplot2::autoplot
autoplot.vq_hmm_regimes <- function(object, ...) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("autoplot() needs the 'ggplot2' package", call. = FALSE)
  }
  tab <- object$table
  pcols <- grep("^p_state_", names(tab), value = TRUE)
  long <- data.frame(
    ts = rep(tab$ts, length(pcols)),
    state = rep(sub("^p_state_", "", pcols), each = nrow(tab)),
    p = unlist(lapply(pcols, function(p) tab[[p]]), use.names = FALSE)
  )
  ggplot2::ggplot(long, ggplot2::aes(x = .data$ts, y = .data$p, fill = .data$state)) +
    ggplot2::geom_area() +
    ggplot2::labs(x = NULL, y = "Probability", fill = "State",
                  title = paste(object$symbol, object$probabilities, "state probabilities"))
}

#' Persistence of a regime label sequence
#'
#' Transition probabilities (self-transitions included, so rows sum to 1) and
#' spell-length statistics. `NA` labels (warm-up) break spells and are not
#' counted as transitions; spells still open at the end are included.
#'
#' @param labels Character vector of regime labels, e.g.
#'   `vq_regimes(...)$table$regime`.
#' @return A list of class `vq_regime_persistence` with data frames
#'   `transition` (`from`, `to`, `prob`, `count`) and `durations` (`regime`,
#'   `spells`, `mean`, `median`, `max`), and `n_switches`.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 600, 1)
#' vq_regime_persistence(vq_regimes(bars, "AAA")$table$regime)
#' }
#' @export
vq_regime_persistence <- function(labels) {
  require_feature("vietquant.regimes", "regime_persistence", "vq_regime_persistence()")
  labels <- label_vector(labels, "labels")
  res <- vq_try(bridge$persistence(vec_json(labels)))
  structure(
    list(
      transition = table_to_df(res$transition),
      durations = table_to_df(res$durations),
      n_switches = py_r(res$n_switches)
    ),
    class = "vq_regime_persistence"
  )
}

#' @export
print.vq_regime_persistence <- function(x, ...) {
  cat("<vq_regime_persistence> ", x$n_switches, " switches\n", sep = "")
  print(x$durations)
  print(x$transition)
  invisible(x)
}

#' Performance split by regime
#'
#' Statistics of `returns` grouped by the regime label on the **same** bar.
#' When `returns` are strategy returns, pass labels already lagged to the
#' decision time (the label known at the previous close).
#'
#' @param returns Numeric vector (`NA` skipped).
#' @param labels Character vector of regime labels, same length.
#' @param periods_per_year Annualisation factor.
#' @return A data frame with one row per regime: bars, mean/annualised return,
#'   volatility, Sharpe, hit rate and drawdown (see the Python
#'   `regime_performance`).
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 600, 1)
#' r <- vq_regimes(bars, "AAA")
#' vq_regime_performance(r$table$ret, c(NA, head(r$table$regime, -1)))
#' }
#' @export
vq_regime_performance <- function(returns, labels, periods_per_year = 252) {
  require_feature("vietquant.regimes", "regime_performance", "vq_regime_performance()")
  returns <- num_vector(returns, "returns")
  labels <- label_vector(labels, "labels")
  if (length(returns) != length(labels)) {
    stop("`returns` and `labels` must have the same length", call. = FALSE)
  }
  check_number(periods_per_year, "periods_per_year", 1)
  table_to_df(vq_try(bridge$performance(
    vec_json(returns), vec_json(labels), as.integer(periods_per_year)
  )))
}

#' Trade-level analysis of a backtest
#'
#' One row per closed round trip with the R-multiple (PnL over initial risk),
#' maximum adverse/favourable excursion (also in R) and indicator values at
#' entry. Indicators use only data up to the bar before entry.
#'
#' @param bt A `vq_backtest` from [vq_backtest()] held in the current session.
#' @param risk Per-unit price risk: `"atr:N"`, `"vol:N"` or `"pct:x"`.
#' @param indicators Named list or character vector mapping a column name to a
#'   feature spec, e.g. `list(er = "efficiency_ratio:20")`; the column is
#'   called `<name>_entry`. `"percentile:<window>:<spec>"` gives a causal
#'   rolling percentile rank.
#' @return A data frame (`trade_id` (numbered from 0), `symbol`, `entry_ts`, `exit_ts`, `side`,
#'   `return`, `pnl`, `holding_bars`, `r_multiple`, `mae`, `mfe`, `mae_r`,
#'   `mfe_r`, ... plus the indicator columns).
#' @examples
#' \dontrun{
#' bt <- vq_backtest(list(
#'   data = list(synthetic = list(symbols = "AAA", periods = 400, seed = 2)),
#'   strategy = list(name = "sma_crossover", params = list(fast = 5, slow = 20))
#' ))
#' vq_trade_analysis(bt, "atr:14", list(er = "efficiency_ratio:20"))
#' }
#' @export
vq_trade_analysis <- function(bt, risk = "atr:14", indicators = list()) {
  require_feature("vietquant.research.trades", "trade_analysis", "vq_trade_analysis()")
  if (!inherits(bt, "vq_backtest")) {
    stop("`bt` must be a vq_backtest", call. = FALSE)
  }
  if (!is.character(risk) || length(risk) != 1L) {
    stop("`risk` must be a single string such as \"atr:14\"", call. = FALSE)
  }
  ind <- as.list(indicators)
  if (length(ind) && (is.null(names(ind)) || any(!nzchar(names(ind))))) {
    stop("`indicators` must be named", call. = FALSE)
  }
  if (!length(ind)) {
    ind <- structure(list(), names = character())
  }
  json <- as.character(jsonlite::toJSON(ind, auto_unbox = TRUE))
  table_to_df(vq_try(bridge$trades(py_handle(bt), risk, json)))
}

#' Mean of a variable per bin of another, with bootstrap intervals
#'
#' Splits `x` into quantile bins and reports the mean of `y` per bin with a
#' percentile bootstrap confidence interval, a bootstrap p-value and a
#' Benjamini-Hochberg flag across bins, so scanning many bins does not
#' manufacture discoveries.
#'
#' @param table A data frame, e.g. from [vq_trade_analysis()].
#' @param x,y Column names: the binned variable and the outcome.
#' @param bins Number of quantile bins; tied edges can give fewer.
#' @param seed Integer seed of the bootstrap.
#' @return A data frame with `bin` (numbered from 0, lowest `x` first), `lo`,
#'   `hi`, `n`, `mean`, `ci_low`, `ci_high`, `p_value`, `significant_bh`.
#' @examples
#' \dontrun{
#' bt <- vq_backtest(list(
#'   data = list(synthetic = list(symbols = "AAA", periods = 400, seed = 2)),
#'   strategy = list(name = "sma_crossover", params = list(fast = 5, slow = 20))
#' ))
#' tr <- vq_trade_analysis(bt, indicators = list(er = "efficiency_ratio:20"))
#' vq_binned(tr, "er_entry", "r_multiple", bins = 3)
#' }
#' @export
vq_binned <- function(table, x, y, bins = 5, seed = 0) {
  require_feature("vietquant.research.trades", "binned_analysis", "vq_binned()")
  if (!is.data.frame(table)) {
    stop("`table` must be a data.frame", call. = FALSE)
  }
  check_number(bins, "bins", 1)
  for (col in c(x, y)) {
    if (!is.character(col) || length(col) != 1L || !col %in% names(table)) {
      stop(sprintf("column '%s' not found in `table`", paste(col, collapse = ",")), call. = FALSE)
    }
  }
  tab <- df_to_table(table[, unique(c(x, y)), drop = FALSE], "binned")
  table_to_df(vq_try(bridge$binned(tab, x, y, as.integer(bins), as.integer(seed))))
}

#' Benchmark a filter against equally exposed random filters
#'
#' Draws `n` random masks that are in the market exactly as many bars as the
#' real mask and compares the Sharpe ratio of `returns` under each. A filter
#' that cannot beat random timing with the same exposure has no evidence of
#' skill.
#'
#' @param returns Numeric vector of the **unfiltered** per-bar returns of what
#'   the mask gates (`NA` skipped); each mask, real or random, is applied to them.
#' @param mask Logical vector, the **position** held during each bar (already
#'   lagged); `NA` counts as out of the market.
#' @param n Number of random masks.
#' @param preserve `"spells"` shuffles the real in/out spell lengths so
#'   persistence matches; `"exposure"` is a plain permutation.
#' @param seed Integer seed.
#' @param periods_per_year Annualisation factor.
#' @return A list of class `vq_random_filter` with `real_sharpe`,
#'   `percentile` (0-100), `p_value` (one-sided), `real_exposure` and `random`
#'   (data frame `i` (numbered from 0), `sharpe`, `exposure`).
#' @examples
#' \dontrun{
#' r <- vq_regimes(vq_synthetic_bars("AAA", 600, 1), "AAA")
#' vq_random_filter_benchmark(r$table$ret, !is.na(r$table$regime), n = 200)
#' }
#' @export
vq_random_filter_benchmark <- function(returns, mask, n = 1000, preserve = "spells", seed = 0,
                                       periods_per_year = 252) {
  require_feature("vietquant.research.validation", "random_filter_benchmark",
                  "vq_random_filter_benchmark()")
  returns <- num_vector(returns, "returns")
  if (!is.logical(mask)) {
    stop("`mask` must be a logical vector", call. = FALSE)
  }
  if (length(returns) != length(mask)) {
    stop("`returns` and `mask` must have the same length", call. = FALSE)
  }
  check_number(n, "n", 1)
  check_number(periods_per_year, "periods_per_year", 1)
  preserve <- match.arg(preserve, c("spells", "exposure"))
  mask[is.na(mask)] <- FALSE
  res <- vq_try(bridge$random_filter(
    vec_json(returns), vec_json(mask), as.integer(n), preserve, as.integer(seed),
    as.integer(periods_per_year)
  ))
  s <- py_r(res$summary)
  structure(c(s, list(random = table_to_df(res$random), preserve = preserve)),
            class = "vq_random_filter")
}

#' @export
print.vq_random_filter <- function(x, ...) {
  cat("<vq_random_filter> ", nrow(x$random), " random masks (", x$preserve, ")\n", sep = "")
  cat(sprintf("  real Sharpe %s | exposure %s | percentile %s | p = %s\n",
              fmt_num(x$real_sharpe), fmt_pct(x$real_exposure), fmt_num(x$percentile, 1),
              fmt_num(x$p_value, 4)))
  invisible(x)
}

#' Run a regime study from one config
#'
#' Runs the full market-regime workflow described by a config (data,
#' regime/HMM specification, persistence, per-regime performance, trade
#' analysis, filter validation, ...) exactly as `vietquant regime study` does.
#' The config is a named list with the same keys as the JSON config file; see
#' [vq_to_json()] for how R values map to JSON.
#'
#' @param config Named list.
#' @param base_dir Directory against which relative paths in the config are
#'   resolved. `NULL` uses the working directory.
#' @return An object of class `vq_regime_study`: a list with `summary` (nested
#'   list), `tables` (named list of data frames) and `payload` (dashboard
#'   payload as nested lists). Pass it to [vq_dashboard()] for the HTML
#'   report.
#' @section Errors:
#' Invalid configs raise a condition of class `vq_config_error`.
#' @examples
#' \dontrun{
#' st <- vq_regime_study(list(
#'   data = list(synthetic = list(symbols = "AAA", periods = 600, seed = 1)),
#'   symbol = "AAA"
#' ))
#' names(st$tables)
#' vq_dashboard(st, "regimes.html")
#' }
#' @export
vq_regime_study <- function(config, base_dir = NULL) {
  require_feature("vietquant.regimes.study", "run_regime_study", "vq_regime_study()")
  if (!is.list(config)) {
    stop("`config` must be a named list", call. = FALSE)
  }
  study <- vq_try(bridge$regime_study(
    vq_to_json(config), if (is.null(base_dir)) NULL else normalizePath(base_dir)
  ))
  tabs <- py_r(bridge$study_tables(study))
  structure(
    list(
      summary = py_r(study$summary),
      tables = lapply(tabs, table_to_df),
      payload = py_r(study$payload)
    ),
    class = "vq_regime_study", py = study
  )
}

#' @export
print.vq_regime_study <- function(x, ...) {
  cat("<vq_regime_study> ", length(x$tables), " tables: ", paste(names(x$tables), collapse = ", "),
      "\n", sep = "")
  invisible(x)
}
