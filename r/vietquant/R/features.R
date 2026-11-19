#' Compute a leakage-safe feature panel
#'
#' Builds a long panel of technical features and forward-return labels from
#' bars. Features at time `t` use only data up to `t`; the label `fwd_ret_h` is
#' the return from `t` to `t + h` bars and is missing near the end of each
#' series.
#'
#' @param df A bars data frame.
#' @param specs Character vector of feature specs: `"sma:20"`, `"rsi:14"`,
#'   `"momentum:126:21"`, `"macd"`, `"bollinger:20"`, `"atr:14"`,
#'   `"realized_volatility:21"`, ...
#' @param horizons Integer forward-return horizons in bars.
#' @param dropna Drop rows with a missing feature or label (for model
#'   training, not for scoring the latest bar).
#' @return A data frame with `symbol`, `ts`, one column per feature and
#'   `fwd_ret_<h>` per horizon; `NA` where undefined.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars(c("A", "B", "C", "D", "E"), 300, 1)
#' feats <- vq_features(bars, c("momentum:60:5", "rsi:14"))
#' }
#' @export
vq_features <- function(df, specs, horizons = c(1, 5, 21), dropna = FALSE) {
  require_py()
  check_bars(df)
  mod <- py_mod("features")
  tab <- vq_try(mod$compute_features(
    df_to_bars(df), as.list(as.character(specs)),
    horizons = as.list(as.integer(horizons)), dropna = isTRUE(dropna)
  ))
  table_to_df(tab)
}

#' Evaluate a factor
#'
#' Information coefficients (rank correlation of the factor with forward
#' returns, per date), quantile returns and quantile turnover.
#'
#' @param features Data frame from [vq_features()].
#' @param factor Name of the factor column.
#' @param horizons Horizons to evaluate; each needs its `fwd_ret_<h>` column.
#' @param quantiles Number of quantile buckets (at least 2).
#' @return An object of class `vq_factor_report`, a list with data frames
#'   `ic` (`ts`, `horizon`, `ic`), `ic_summary` (`horizon`, `mean_ic`, `std_ic`,
#'   `ic_ir`, `t_stat`, `hit_rate`, `n_dates`), `quantile_returns`,
#'   `turnover`, and the named list `summary`.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars(LETTERS[1:6], 300, 1)
#' feats <- vq_features(bars, "momentum:60:5", horizons = c(1, 5))
#' vq_factor_report(feats, "momentum_60_5", horizons = c(1, 5))
#' }
#' @export
vq_factor_report <- function(features, factor, horizons = c(1, 5, 21), quantiles = 5) {
  require_py()
  if (!is.data.frame(features)) {
    stop("`features` must be a data.frame from vq_features()", call. = FALSE)
  }
  tab <- df_to_table(features, "features")
  rep <- vq_try(py_mod("features")$factor_report(
    tab, factor, horizons = as.list(as.integer(horizons)), quantiles = as.integer(quantiles)
  ))
  structure(
    list(
      factor = factor,
      ic = table_to_df(rep$ic),
      ic_summary = table_to_df(rep$ic_summary),
      quantile_returns = table_to_df(rep$quantile_returns),
      turnover = table_to_df(rep$turnover),
      summary = reticulate::py_to_r(rep$summary)
    ),
    class = "vq_factor_report"
  )
}

#' @export
print.vq_factor_report <- function(x, ...) {
  cat("<vq_factor_report> ", x$factor, "\n", sep = "")
  print(as.data.frame(x$ic_summary), row.names = FALSE)
  invisible(x)
}
