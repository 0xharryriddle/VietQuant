# Mean-risk, hierarchical allocation and whole-lot allocation (docs/portfolio.md,
# docs/portfolio-estimators.md).

allocation_df <- function(res) {
  out <- as_df(data.frame(asset = as.character(unlist(res$names)),
                          weight = as.numeric(unlist(res$weights)), stringsAsFactors = FALSE))
  attr(out, "allocation") <- res[c("method", "budget", "cash", "objective", "converged", "kkt",
                                   "iterations", "info", "notes")]
  out
}

# A covariance matrix as an array of rows for the Python call.
cov_rows <- function(cov) {
  if (is.null(cov)) {
    return(NULL)
  }
  if (!is.matrix(cov) || !is.numeric(cov) || nrow(cov) != ncol(cov)) {
    stop("`cov` must be a square numeric matrix", call. = FALSE)
  }
  lapply(seq_len(nrow(cov)), function(i) unname(as.numeric(cov[i, ])))
}

#' Mean-risk portfolio optimisation
#'
#' Optimises weights over return scenarios with a convex risk measure
#' (`vietquant.portfolio.mean_risk`): minimum risk, maximum return, utility or
#' maximum ratio under CVaR, variance, MAD, worst case and related measures.
#' Each row of `returns` is one scenario. There is no look-ahead protection:
#' estimate on data that ends before the period you trade.
#'
#' @param returns Data frame with one numeric column per asset (a `ts` column
#'   is ignored) or a numeric matrix.
#' @param measure Risk measure, `"cvar"` by default.
#' @param objective `"min_risk"`, `"max_return"`, `"utility"` or `"max_ratio"`.
#' @param mu Expected returns per asset (named, or in column order). `NULL`
#'   uses the scenario means where the Python function does.
#' @param constraints Named list of weight constraints: `long_only`, `lower`,
#'   `upper`, `budget`, `max_gross`, `current`, `turnover_penalty`, `groups`,
#'   `group_bounds`, `net_bounds`, `max_assets`, ... (see the `Constraints`
#'   class in docs/portfolio-estimators.md). A named vector for `lower`, `upper`
#'   or `current` is matched to the assets by name (an unknown or missing name
#'   is an error); an unnamed one is in column order.
#' @param ... Options of `mean_risk`: `level`, `target`, `risk_free`,
#'   `risk_aversion`, `risk_limit`, `min_return`, `tol`, `backend`.
#' @return A data frame with `asset` and `weight` and the attribute
#'   `"allocation"` (`method`, `budget`, `cash`, `objective`, `converged`,
#'   `kkt`, `iterations`, `info`, `notes`).
#' @examples
#' \dontrun{
#' set.seed(1)
#' rets <- data.frame(A = rnorm(250, 0, 0.01), B = rnorm(250, 0, 0.02), C = rnorm(250, 0, 0.015))
#' vq_mean_risk(rets, "cvar", "min_risk", level = 0.95)
#' }
#' @export
vq_mean_risk <- function(returns, measure = "cvar", objective = "min_risk", mu = NULL,
                         constraints = list(), ...) {
  require_feature("vietquant.portfolio", "mean_risk", "vq_mean_risk()")
  res <- py_r(vq_try(bridge$mean_risk(
    returns_json(returns), check_string(measure, "measure"), check_string(objective, "objective"),
    vector_json(mu, "mu"), named_json(constraints, "constraints"), obj_json(list(...))
  )))
  allocation_df(res)
}

hier_call <- function(method, returns, mu, cov, options) {
  options$cov <- cov_rows(cov)
  res <- py_r(vq_try(bridge$hierarchical(
    method, returns_json(returns), vector_json(mu, "mu"), obj_json(compact(options))
  )))
  allocation_df(res)
}

#' Hierarchical equal risk contribution (HERC)
#'
#' Allocates by recursive bisection of a correlation tree
#' (`vietquant.portfolio.hierarchical.herc`): clusters get equal risk
#' contribution under `measure`, then assets split within each cluster.
#'
#' @param returns Data frame with one numeric column per asset, or a matrix.
#' @param cov Optional covariance matrix to use instead of the sample one.
#' @param measure `"variance"`, `"cvar"` or `"mad"`.
#' @param linkage_method Linkage of the tree, `"ward"` by default.
#' @param distance `"pearson"` and the other distances of the Python function.
#' @param n_clusters Number of clusters, or `"gap"` to pick by the gap
#'   statistic.
#' @param clusters Optional fixed clusters: a character vector with one label
#'   per asset, in column order or named by asset.
#' @param ... Further options (`max_clusters`, `alpha`).
#' @return A data frame with `asset` and `weight` and the attribute
#'   `"allocation"`.
#' @examples
#' \dontrun{
#' set.seed(2)
#' m <- rnorm(300, 0, 0.01)
#' rets <- data.frame(A = m + rnorm(300, 0, 0.005), B = m + rnorm(300, 0, 0.005),
#'                    C = rnorm(300, 0, 0.01), D = rnorm(300, 0, 0.01))
#' vq_herc(rets, n_clusters = 2)
#' }
#' @export
vq_herc <- function(returns, cov = NULL, measure = "variance", linkage_method = "ward",
                    distance = "pearson", n_clusters = "gap", clusters = NULL, ...) {
  require_feature("vietquant.portfolio.hierarchical", "herc", "vq_herc()")
  hier_call("herc", returns, NULL, cov, c(list(
    measure = measure, linkage_method = linkage_method, distance = distance,
    n_clusters = n_clusters, clusters = if (is.null(clusters)) NULL else as.list(clusters)
  ), list(...)))
}

#' Nested clustered optimisation (NCO)
#'
#' Optimises weights inside each cluster and then across clusters
#' (`vietquant.portfolio.hierarchical.nco`), which makes the covariance
#' problem better conditioned than optimising all assets at once.
#'
#' @inheritParams vq_herc
#' @param mu Expected returns, needed when `inner` or `outer` use returns.
#' @param inner,outer Optimiser inside and across clusters (`"min_variance"`,
#'   ...).
#' @return A data frame with `asset` and `weight` and the attribute
#'   `"allocation"`.
#' @examples
#' \dontrun{
#' set.seed(2)
#' m <- rnorm(300, 0, 0.01)
#' rets <- data.frame(A = m + rnorm(300, 0, 0.005), B = m + rnorm(300, 0, 0.005),
#'                    C = rnorm(300, 0, 0.01), D = rnorm(300, 0, 0.01))
#' vq_nco(rets, n_clusters = 2)
#' }
#' @export
vq_nco <- function(returns, cov = NULL, mu = NULL, inner = "min_variance", outer = "min_variance",
                   linkage_method = "ward", distance = "pearson", n_clusters = "gap",
                   clusters = NULL, ...) {
  require_feature("vietquant.portfolio.hierarchical", "nco", "vq_nco()")
  hier_call("nco", returns, mu, cov, c(list(
    inner = inner, outer = outer, linkage_method = linkage_method, distance = distance,
    n_clusters = n_clusters, clusters = if (is.null(clusters)) NULL else as.list(clusters)
  ), list(...)))
}

#' Whole-lot allocation
#'
#' Turns target weights into whole lots with exact cash accounting
#' (`vietquant.portfolio.discrete_allocation`): the money invested follows
#' `weight * cash` as closely as lot sizes allow without exceeding `cash`;
#' `spent + leftover == cash` holds exactly. Long-only; weights sum to at most 1.
#'
#' @param weights Named numeric target weights.
#' @param prices Named numeric prices per share, covering every weighted asset.
#' @param cash Cash to invest, a number or an exact decimal string.
#' @param lots Lot size in shares: one number for every asset, or a vector named
#'   by asset (matched by name, whatever its length; every weighted asset needs
#'   one, other names are not used). HOSE: 100.
#' @param method `"greedy"`, `"lp"` or `"exact"` (branch and bound).
#' @param fees A proportional rate (fraction of notional) paid on top of the
#'   notional, or `NULL`.
#' @param node_limit Node limit of `method = "exact"`.
#' @return A data frame with `symbol`, `lots`, `shares`, `notional`, `fees` and
#'   `target`, and the attribute `"summary"` (`method`, `cash`, `spent`,
#'   `leftover`, `gap`, `tracking_gap`, `optimal`, `notes`).
#' @examples
#' \dontrun{
#' vq_discrete_allocation(c(HPG = 0.5, VCB = 0.5), c(HPG = 27000, VCB = 90000),
#'                        cash = "100000000", lots = 100)
#' }
#' @export
vq_discrete_allocation <- function(weights, prices, cash, lots = 100, method = "greedy",
                                   fees = NULL, node_limit = NULL) {
  require_feature("vietquant.portfolio", "discrete_allocation", "vq_discrete_allocation()")
  named_numeric <- function(x, what) {
    if (!is.numeric(x) || is.null(names(x)) || anyNA(x)) {
      stop("`", what, "` must be a named numeric vector without missing values", call. = FALSE)
    }
  }
  named_numeric(weights, "weights")
  named_numeric(prices, "prices")
  if (!(is.numeric(cash) || is.character(cash)) || length(cash) != 1L) {
    stop("`cash` must be a number or a decimal string", call. = FALSE)
  }
  options <- compact(list(fees = fees, node_limit = if (is.null(node_limit)) NULL else as.integer(node_limit)))
  res <- py_r(vq_try(bridge$discrete_allocation(
    value_json(as.list(weights)), value_json(as.list(prices)), as.character(cash),
    value_json(if (length(lots) > 1L || !is.null(names(lots))) as.list(lots) else lots),
    check_string(method, "method"),
    obj_json(options)
  )))
  out <- cols_df(res$table)
  s <- res$summary
  s$notes <- as.character(unlist(s$notes))
  attr(out, "summary") <- s
  out
}
