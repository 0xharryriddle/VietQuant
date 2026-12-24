# Research methods from the literature (docs/research-methods.md): statistical jump
# models, adaptive conformal inference, forecast tests, the double-selection factor test,
# cost-aware learned portfolios and rough volatility.

num_json <- function(x, name) {
  vec_json(num_vector(x, name))
}

check_count <- function(x, name, min = 1) {
  check_number(x, name, min)
  as.integer(x)
}

#' Statistical jump-model regimes
#'
#' Fits the statistical jump model of Aydinhan, Kolm, Mulvey and Shu (2024) to
#' exponentially weighted return and downside-risk features of one symbol and
#' labels every bar with a state. State 0 is the calmest (lowest training
#' volatility). With `online = TRUE` (the default) each bar is labelled from
#' data up to that bar; `online = FALSE` back-tracks the optimal path over the
#' whole sample and is a **look-ahead** variant.
#'
#' @param df A bars data frame (`symbol`, `ts`, `open`, `high`, `low`,
#'   `close`, `volume`).
#' @param symbol Symbol to label.
#' @param n_states Number of states (2 to 4).
#' @param jump_penalty Penalty per state switch: 0 is k-means on the
#'   features; larger values give fewer, longer regimes.
#' @param continuous Fit the continuous jump model (state probabilities on a
#'   simplex grid).
#' @param train_end `POSIXct`/`Date`/text time (as for `start` in
#'   [vq_synthetic_bars()], UTC when it has no offset); fit the centroids on bars up
#'   to it. `NULL` fits on all bars (in-sample).
#' @param online `TRUE` for causal labels, `FALSE` for the back-tracked path.
#' @param seed Integer seed of the k-means++ initialisations.
#' @return An object of class `vq_jump_regimes`: a list with `table` (`ts`,
#'   `ret`, `state`, `p_state_0`, ...), `states` (per state: training count,
#'   share, mean and volatility of returns, mean spell length), `transition`
#'   (in-sample label frequencies), `features`, `n_train`, `train_end` and
#'   `look_ahead`. Methods: `print`, `plot`, `autoplot`.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 1500, 1)
#' j <- vq_jump_regimes(bars, "AAA", jump_penalty = 50, train_end = "2021-06-30")
#' j$states
#' }
#' @export
vq_jump_regimes <- function(df, symbol, n_states = 2, jump_penalty = 50, continuous = FALSE,
                            train_end = NULL, online = TRUE, seed = 0) {
  require_feature("vietquant.regimes", "jump_regimes", "vq_jump_regimes()")
  check_symbol(df, symbol)
  n_states <- check_count(n_states, "n_states", 2)
  check_number(jump_penalty, "jump_penalty", 0)
  te <- iso_instant(train_end)
  res <- py_r(vq_try(bridge$jump(
    df_to_bars(df), symbol, n_states, as.numeric(jump_penalty), isTRUE(continuous), te,
    isTRUE(online), as.integer(seed)
  )))
  tab <- columns_to_df(res$table)
  tab$state <- as.character(tab$state)
  transition <- do.call(rbind, lapply(res$transition, function(r) as.numeric(unlist(r))))
  dimnames(transition) <- list(paste0("state_", seq_len(n_states) - 1L),
                               paste0("state_", seq_len(n_states) - 1L))
  bars <- df[df$symbol == symbol, , drop = FALSE]
  structure(
    list(
      table = tab, states = columns_to_df(res$states), transition = transition,
      symbol = symbol, features = unlist(res$features), n_train = res$n_train,
      n_states = n_states, train_end = te, look_ahead = isTRUE(res$look_ahead),
      jump_penalty = as.numeric(jump_penalty),
      close = bars$close[match(tab$ts, bars$ts)]
    ),
    class = "vq_jump_regimes"
  )
}

#' @export
print.vq_jump_regimes <- function(x, ...) {
  cat("<vq_jump_regimes> ", x$symbol, ": ", x$n_states, " states, penalty ",
      format(x$jump_penalty), "\n", sep = "")
  cat(sprintf("  %s labels; fitted on %d bars%s\n",
              if (x$look_ahead) "back-tracked (look-ahead)" else "online",
              as.integer(x$n_train),
              if (is.null(x$train_end)) " (in-sample)" else paste0(" up to ", x$train_end)))
  print(as.data.frame(x$states), row.names = FALSE)
  invisible(x)
}

#' @rdname plot.vq_regimes
#' @export
plot.vq_jump_regimes <- function(x, ...) {
  tab <- x$table
  plot_shaded(tab$ts, x$close, tab$state, main = paste(x$symbol, "jump-model states"), ...)
  invisible(x)
}

#' @rdname plot.vq_regimes
#' @exportS3Method ggplot2::autoplot
autoplot.vq_jump_regimes <- function(object, ...) {
  tab <- object$table
  autoplot_shaded(tab$ts, object$close, tab$state, paste(object$symbol, "jump-model states"))
}

#' Adaptive conformal Value-at-Risk and prediction intervals
#'
#' Adaptive conformal inference (Gibbs and Candes 2021) adjusts the
#' miscoverage level after every observation so that the long-run miss rate
#' tracks the target even when the distribution drifts.
#' `vq_conformal_var()` gives a one-sided Value-at-Risk of the next return
#' (a positive loss) with Kupiec's proportion-of-failures test;
#' `vq_conformal_intervals()` gives two-sided intervals around a forecast.
#'
#' @param returns Numeric vector of returns in time order.
#' @param level VaR confidence level.
#' @param gamma Step size of the level update; 0 is rolling split conformal.
#' @param window Number of most recent scores to calibrate on (`NULL`: all).
#' @param warmup Scores needed before the first VaR or interval.
#' @return `vq_conformal_var()`: a data frame (`t`, `loss`, `var`, `alpha_t`,
#'   `exceed`) with attributes `exceed_rate`, `expected`, `n_scored`,
#'   `kupiec_lr` and `kupiec_pvalue`. `vq_conformal_intervals()`: a data frame
#'   (`t`, `prediction`, `actual`, `lower`, `upper`, `alpha_t`, `covered`)
#'   with attributes `coverage`, `target`, `n_scored` and `mean_width`. `t`
#'   counts from 0: the row with `t = k` is observation `k + 1` of the input.
#' @examples
#' \dontrun{
#' set.seed(1)
#' v <- vq_conformal_var(rnorm(1000, 0, 0.01), level = 0.95, gamma = 0.01)
#' attr(v, "exceed_rate")
#' }
#' @export
vq_conformal_var <- function(returns, level = 0.99, gamma = 0.005, window = 250, warmup = 250) {
  require_feature("vietquant.stats", "adaptive_conformal_var", "vq_conformal_var()")
  res <- py_r(vq_try(bridge$conformal_var(
    num_json(returns, "returns"), as.numeric(level), as.numeric(gamma),
    if (is.null(window)) NULL else check_count(window, "window"), check_count(warmup, "warmup")
  )))
  out <- columns_to_df(res$table)
  for (key in c("exceed_rate", "expected", "n_scored", "kupiec_lr", "kupiec_pvalue")) {
    attr(out, key) <- res[[key]]
  }
  out
}

#' @rdname vq_conformal_var
#' @param predictions Numeric vector: `predictions[t]` forecasts `actuals[t]`.
#' @param actuals Numeric vector of realised values.
#' @param alpha Target miscoverage (intervals aim at `1 - alpha` coverage).
#' @param delay Steps between a forecast and its outcome (an `h`-step
#'   forecast enters the calibration set `h` steps later).
#' @export
vq_conformal_intervals <- function(predictions, actuals, alpha = 0.1, gamma = 0.005,
                                   window = NULL, warmup = 30, delay = 1) {
  require_feature("vietquant.stats", "adaptive_conformal_intervals", "vq_conformal_intervals()")
  res <- py_r(vq_try(bridge$conformal_intervals(
    num_json(predictions, "predictions"), num_json(actuals, "actuals"), as.numeric(alpha),
    as.numeric(gamma), if (is.null(window)) NULL else check_count(window, "window"),
    check_count(warmup, "warmup"), check_count(delay, "delay")
  )))
  out <- columns_to_df(res$table)
  for (key in c("coverage", "target", "n_scored", "mean_width")) {
    attr(out, key) <- res[[key]]
  }
  out
}

#' Compare two forecasts: out-of-sample R-squared and Diebold-Mariano
#'
#' Out-of-sample `R^2` is measured against a forecast of zero, as in Gu,
#' Kelly and Xiu (2020); the Diebold-Mariano test uses the
#' Harvey-Leybourne-Newbold correction and a Student-t reference.
#'
#' @param actual Numeric vector of realised values.
#' @param a,b Numeric vectors: the two forecasts.
#' @param horizon Forecast horizon (sets the autocovariance lags of the test).
#' @param loss `"squared"` or `"absolute"`.
#' @return A list with `oos_r2_a`, `oos_r2_b`, `statistic`, `pvalue`,
#'   `mean_diff` (mean loss of `a` minus `b`: negative favours `a`) and `n`.
#' @examples
#' \dontrun{
#' set.seed(1)
#' s <- rnorm(300); y <- s + rnorm(300)
#' vq_forecast_compare(y, s, rnorm(300))
#' }
#' @export
vq_forecast_compare <- function(actual, a, b, horizon = 1, loss = c("squared", "absolute")) {
  require_feature("vietquant.stats", "diebold_mariano", "vq_forecast_compare()")
  loss <- match.arg(loss)
  py_r(vq_try(bridge$forecast_compare(
    num_json(actual, "actual"), num_json(a, "a"), num_json(b, "b"),
    check_count(horizon, "horizon"), loss
  )))
}

#' Test new factors against a factor zoo (double-selection LASSO)
#'
#' Feng, Giglio and Xiu (2020): is a candidate factor's risk price non-zero
#' once a large set of control factors is accounted for? Controls are the
#' union of two LASSO selections; standard errors follow the paper's
#' asymptotic theory (Newey-West) or a moving-block bootstrap.
#'
#' @param test_assets Data frame (or numeric matrix) of test-asset returns,
#'   one column per asset, one row per period.
#' @param candidates Data frame of candidate factor returns (same periods).
#' @param controls Data frame of control factor returns (same periods).
#' @param ... Options of `vietquant.portfolio.double_selection`:
#'   `inference` (`"asymptotic"`, `"bootstrap"`, `"none"`), `lags`,
#'   `penalty_returns`, `penalty_factor`, `penalty_series`, `folds`, `n_boot`,
#'   `block`, `level`, `seed`.
#' @return A data frame with one row per candidate: `risk_price`,
#'   `naive_risk_price`, `se`, `t_stat`, `pvalue`, `ci_low`, `ci_high`,
#'   `n_selected`, `selected`, penalties; attributes `inference` and `lags`.
#' @examples
#' \dontrun{
#' set.seed(3)
#' n <- 240
#' controls <- as.data.frame(matrix(rnorm(n * 6, 0, 0.02), n, 6,
#'                                  dimnames = list(NULL, paste0("c", 1:6))))
#' new <- 0.5 * controls$c1 + rnorm(n, 0, 0.02)
#' assets <- as.data.frame(sapply(1:10, function(i) {
#'   0.8 * controls$c1 + 0.3 * new * (i %% 2) + rnorm(n, 0, 0.02)
#' }))
#' vq_double_selection(assets, data.frame(new = new), controls, inference = "asymptotic")
#' }
#' @export
vq_double_selection <- function(test_assets, candidates, controls, ...) {
  require_feature("vietquant.portfolio", "double_selection", "vq_double_selection()")
  res <- py_r(vq_try(bridge$double_selection(
    returns_json(test_assets), returns_json(candidates), returns_json(controls),
    named_json(list(...), "...")
  )))
  out <- columns_to_df(res$table)
  attr(out, "inference") <- res$inference
  attr(out, "lags") <- res$lags
  out
}

#' Learn a cost-aware portfolio from signals
#'
#' Jensen, Kelly, Malamud and Pedersen (2026): portfolio weights as a function
#' of cross-sectionally ranked signals (optionally with random Fourier
#' features) chosen to maximise utility after quadratic trading costs, with
#' partial adjustment towards the aim portfolio.
#'
#' @param panel Long data frame with `symbol`, `ts` (`POSIXct`), the signal
#'   columns and the label (the return from `ts` to the next period).
#' @param signals Character vector of signal columns.
#' @param label Label column.
#' @param train_end `POSIXct`/`Date`/text time (as for `start` in
#'   [vq_synthetic_bars()], UTC when it has no offset) ending the training window.
#' @param ... Options of `vietquant.portfolio.learn_portfolio`, e.g. `cost`,
#'   `risk_aversion`, `speeds`, `ridges`, `random_features`, `feature_scale`,
#'   `cost_scale`, `seed`, `annualize`, `importance`.
#' @return A list with `beta`, `speed`, `ridge`, `summary` (train/test and the
#'   cost-blind benchmark), `performance`, `weights`, `importance` and `notes`.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars(LETTERS[1:8], 400, 3)
#' panel <- vq_features(bars, c("momentum:20:1", "rsi:14"), horizons = 1)
#' fit <- vq_learn_portfolio(panel, c("momentum_20_1", "rsi_14"), "fwd_ret_1", "2019-09-01",
#'                           cost = 0.02)
#' fit$summary$test
#' }
#' @export
vq_learn_portfolio <- function(panel, signals, label = "fwd_ret_1", train_end, ...) {
  require_feature("vietquant.portfolio", "learn_portfolio", "vq_learn_portfolio()")
  if (!is.data.frame(panel)) {
    stop("`panel` must be a data.frame", call. = FALSE)
  }
  if (!is.character(signals) || !length(signals)) {
    stop("`signals` must be a character vector", call. = FALSE)
  }
  if (missing(train_end)) {
    stop("`train_end` is required", call. = FALSE)
  }
  res <- py_r(vq_try(bridge$learn_portfolio(
    df_to_table(panel), as.list(signals), check_string(label, "label"),
    iso_instant(train_end), named_json(list(...), "...")
  )))
  list(
    beta = unlist(res$beta), speed = res$speed, ridge = res$ridge, summary = res$summary,
    performance = columns_to_df(res$performance), weights = columns_to_df(res$weights),
    importance = if (is.null(res$importance)) NULL else columns_to_df(res$importance),
    notes = unlist(res$notes)
  )
}

#' Rough volatility: simulate rough Bergomi paths and estimate roughness
#'
#' `vq_rough_bergomi()` simulates the rough Bergomi model (Bayer, Friz and
#' Gatheral 2016) with the hybrid scheme. `vq_roughness()` estimates the
#' Hurst exponent `H` of a log-volatility series from the scaling of its
#' absolute moments (Gatheral, Jaisson and Rosenbaum 2018); realised
#' volatility usually gives `H` near 0.1.
#'
#' @param n_steps,n_paths Grid steps and number of paths.
#' @param hurst Hurst exponent in (0, 0.5).
#' @param eta Volatility of volatility.
#' @param rho Spot-volatility correlation.
#' @param xi0 Flat forward variance.
#' @param dt Step in years.
#' @param s0 Initial price.
#' @param seed Integer seed.
#' @return `vq_rough_bergomi()`: a data frame with `path` (numbered from 0),
#'   `step` (0 is the start, `s0`), `t` (`step * dt`), `price` and `variance`.
#'   `vq_roughness()`: a list with `hurst` and
#'   `moments` (per `q` the scaling slope and its R-squared).
#' @examples
#' \dontrun{
#' p <- vq_rough_bergomi(2000, 1, hurst = 0.1, seed = 1)
#' vq_roughness(log(p$variance) / 2)$hurst
#' }
#' @export
vq_rough_bergomi <- function(n_steps, n_paths = 1, hurst = 0.1, eta = 1.9, rho = -0.9,
                             xi0 = 0.04, dt = 1 / 252, s0 = 100, seed = 0) {
  require_feature("vietquant.synth", "rough_bergomi_paths", "vq_rough_bergomi()")
  res <- py_r(vq_try(bridge$rough_bergomi(
    check_count(n_steps, "n_steps"), check_count(n_paths, "n_paths"), as.integer(seed),
    as.numeric(dt), as.numeric(hurst), as.numeric(eta), as.numeric(rho), as.numeric(xi0),
    as.numeric(s0)
  )))
  columns_to_df(res)
}

#' @rdname vq_rough_bergomi
#' @param log_vol Numeric vector of log-volatility in time order.
#' @param max_lag Largest lag (in observations) of the moment scaling.
#' @export
vq_roughness <- function(log_vol, max_lag = 30) {
  require_feature("vietquant.synth", "roughness_exponent", "vq_roughness()")
  max_lag <- check_count(max_lag, "max_lag", 2)
  res <- py_r(vq_try(bridge$roughness(
    num_json(log_vol, "log_vol"), as.list(seq_len(max_lag))
  )))
  list(hurst = res$hurst, moments = columns_to_df(res$table))
}
