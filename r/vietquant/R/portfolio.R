# Portfolio construction and risk (vietquant.portfolio): covariance estimators,
# optimisers and risk contributions on a returns data frame.

# Numeric, non-time columns of a returns data frame (or the columns of a matrix) as JSON.
returns_json <- function(returns) {
  if (is.matrix(returns) && is.numeric(returns)) {
    names <- colnames(returns) %||% paste0("x", seq_len(ncol(returns)))
    returns <- stats::setNames(as.data.frame(returns, stringsAsFactors = FALSE), names)
  }
  if (!is.data.frame(returns)) {
    stop("`returns` must be a data.frame (or numeric matrix) of per-period returns, ",
         "one column per asset", call. = FALSE)
  }
  keep <- vapply(returns, function(col) is.numeric(col) && !inherits(col, "difftime"), logical(1))
  if (!any(keep)) {
    stop("`returns` has no numeric columns", call. = FALSE)
  }
  df_to_json(returns[keep])
}

# A per-asset vector as a JSON object (named) or array (unnamed); NULL as null.
vector_json <- function(x, what) {
  if (is.null(x)) {
    return("null")
  }
  if (!is.numeric(x) || !length(x)) {
    stop("`", what, "` must be a numeric vector with one value per asset", call. = FALSE)
  }
  x <- if (is.null(names(x))) as.list(unname(x)) else as.list(x)
  as.character(jsonlite::toJSON(x, auto_unbox = TRUE, null = "null", na = "null",
                                digits = I(17)))
}

named_json <- function(x, what) {
  if (!is.list(x) || (length(x) && (is.null(names(x)) || any(!nzchar(names(x)))))) {
    stop("`", what, "` must be a named list", call. = FALSE)
  }
  # per-asset values the bridge matches by name: a named one stays an object at any length
  by_name <- names(x) %in% c("lower", "upper", "current", "budgets") &
    vapply(x, function(v) is.atomic(v) && !is.null(names(v)), logical(1))
  x[by_name] <- lapply(x[by_name], as.list)
  vq_to_json(x)
}

constraint_keys <- c("long_only", "lower", "upper", "budget", "cash", "max_gross", "current",
                     "turnover_penalty")

#' Estimate a covariance matrix
#'
#' Covariance of per-period returns with the estimators of
#' `vietquant.portfolio`: the sample covariance, RiskMetrics EWMA and
#' Ledoit-Wolf shrinkage. Missing or non-finite returns are an error, never
#' silently dropped.
#'
#' @param returns A data frame with one numeric column per asset and one row
#'   per period (non-numeric columns such as `ts` are ignored), or a numeric
#'   matrix. Obtain returns from prices first; they are not computed here.
#' @param method One of `"sample"`, `"ewma"`, `"ledoit_wolf"` (constant
#'   correlation target) and `"ledoit_wolf_identity"`.
#' @param ... Estimator options: `ddof` for `"sample"`; `lam` (decay, default
#'   0.94) and `demean` for `"ewma"`.
#' @return A numeric matrix with the asset names as row and column names.
#' @examples
#' \dontrun{
#' set.seed(1)
#' rets <- data.frame(A = rnorm(250, 0, 0.01), B = rnorm(250, 0, 0.02), C = rnorm(250, 0, 0.015))
#' vq_covariance(rets, "ledoit_wolf")
#' }
#' @export
vq_covariance <- function(returns, method = "sample", ...) {
  require_feature("vietquant.portfolio", "estimate_covariance", "vq_covariance()")
  options <- named_json(list(...), "...")
  res <- py_r(vq_try(
    bridge$covariance(returns_json(returns), check_string(method, "method"), options)
  ))
  cov_matrix(res$cov, unlist(res$names))
}

cov_matrix <- function(rows, names) {
  m <- do.call(rbind, lapply(rows, function(r) as.numeric(unlist(r))))
  dimnames(m) <- list(names, names)
  m
}

#' Optimise portfolio weights
#'
#' Estimates a covariance matrix from `returns` and runs a named optimiser of
#' `vietquant.portfolio.optimize`. Weights are per-period-return based and
#' contain no look-ahead protection by themselves: estimate on data that ends
#' before the period you trade.
#'
#' @param returns A data frame with one numeric column per asset (see
#'   [vq_covariance()]), or a numeric matrix.
#' @param method `"equal_weight"`, `"inverse_volatility"`, `"min_variance"`,
#'   `"mean_variance"`, `"max_sharpe"`, `"risk_parity"` or `"hrp"`.
#' @param mu Expected returns, a numeric vector with one value per asset
#'   (named by asset, or in column order). Required by `"mean_variance"` and
#'   `"max_sharpe"` and unused by the others. There is no default, so no
#'   historical mean is substituted silently.
#' @param covariance Covariance estimator, as `method` of [vq_covariance()].
#' @param cov_options Named list of estimator options (`lam`, `ddof`, ...).
#' @param constraints Named list of weight constraints: `long_only` (default
#'   `TRUE`), `lower`, `upper`, `budget` (default 1), `cash`, `max_gross`,
#'   `current` and `turnover_penalty`. A named vector for `lower`, `upper` or
#'   `current` is matched to the assets by name (an unknown or missing name is an
#'   error); an unnamed one is in column order.
#' @param ... Optimiser options: `risk_aversion` or `target_return`
#'   (`"mean_variance"`), `risk_free` (`"max_sharpe"`), `budgets`
#'   (`"risk_parity"`, named by asset or in column order), `linkage` (`"hrp"`),
#'   `tol`.
#' @return A data frame with `asset` and `weight` and the attribute
#'   `"allocation"`, a list with `method`, `budget`, `cash`, `objective`,
#'   `converged`, `kkt`, `iterations` and `info`.
#' @examples
#' \dontrun{
#' set.seed(1)
#' rets <- data.frame(A = rnorm(250, 0, 0.01), B = rnorm(250, 0, 0.02), C = rnorm(250, 0, 0.015))
#' vq_optimize(rets, "risk_parity")
#' }
#' @export
vq_optimize <- function(returns, method = "risk_parity", mu = NULL, covariance = "sample",
                        cov_options = list(), constraints = list(), ...) {
  require_feature("vietquant.portfolio", "optimize", "vq_optimize()")
  if (length(constraints) && !all(names(constraints) %in% constraint_keys)) {
    stop("unknown constraint(s): ",
         paste(setdiff(names(constraints), constraint_keys), collapse = ", "),
         "; choose from ", paste(constraint_keys, collapse = ", "), call. = FALSE)
  }
  res <- py_r(vq_try(bridge$optimize(
    returns_json(returns), check_string(method, "method"), vector_json(mu, "mu"),
    check_string(covariance, "covariance"), named_json(cov_options, "cov_options"),
    named_json(constraints, "constraints"), named_json(list(...), "...")
  )))
  out <- as_df(data.frame(asset = as.character(unlist(res$names)),
                          weight = as.numeric(unlist(res$weights)), stringsAsFactors = FALSE))
  attr(out, "allocation") <- res[c("method", "budget", "cash", "objective", "converged", "kkt",
                                   "iterations", "info")]
  out
}

#' Risk contributions of a portfolio
#'
#' Splits the portfolio volatility `sqrt(w' S w)` into per-asset components
#' using a covariance matrix estimated from `returns`.
#'
#' @param returns A data frame with one numeric column per asset, or a numeric
#'   matrix (see [vq_covariance()]).
#' @param weights Numeric portfolio weights, named by asset or in column
#'   order. They are used as given, so they may be long-short and need not sum
#'   to one.
#' @param covariance,cov_options Covariance estimator and its options, as in
#'   [vq_optimize()].
#' @return A data frame with `asset`, `weight`, `marginal` (d volatility / d
#'   weight), `component` (weight times marginal; the components sum to the
#'   volatility) and `contribution` (component over volatility; sums to 1).
#'   The attribute `"volatility"` holds the per-period portfolio volatility.
#' @examples
#' \dontrun{
#' set.seed(1)
#' rets <- data.frame(A = rnorm(250, 0, 0.01), B = rnorm(250, 0, 0.02), C = rnorm(250, 0, 0.015))
#' vq_risk_contributions(rets, c(0.5, 0.3, 0.2))
#' }
#' @export
vq_risk_contributions <- function(returns, weights, covariance = "sample",
                                  cov_options = list()) {
  require_feature("vietquant.portfolio", "risk_contributions", "vq_risk_contributions()")
  if (missing(weights)) {
    stop("`weights` is required", call. = FALSE)
  }
  res <- py_r(vq_try(bridge$risk_contributions(
    returns_json(returns), vector_json(weights, "weights"),
    check_string(covariance, "covariance"), named_json(cov_options, "cov_options")
  )))
  out <- columns_to_df(res$table)
  attr(out, "volatility") <- res$volatility
  out
}
