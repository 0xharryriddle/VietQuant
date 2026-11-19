#' List the built-in strategies
#'
#' @return A data frame with `name`, `description` and the list column
#'   `params` holding each strategy's default parameters.
#' @examples
#' \dontrun{
#' vq_strategies()$name
#' }
#' @export
vq_strategies <- function() {
  require_py()
  cat <- reticulate::py_to_r(py_mod("lab")$strategy_catalog())
  out <- data.frame(
    name = names(cat),
    description = vapply(cat, function(s) s$description %||% NA_character_, character(1)),
    stringsAsFactors = FALSE, row.names = NULL
  )
  out$params <- unname(lapply(cat, function(s) s$params))
  as_df(out)
}

`%||%` <- function(a, b) if (is.null(a)) b else a

#' List registered plugins
#'
#' Strategies, data sources, cost and slippage models and market makers, both
#' built in and discovered from installed packages.
#'
#' @return A data frame with `kind`, `name`, `source`, `target` and `status`.
#' @examples
#' \dontrun{
#' vq_plugins()
#' }
#' @export
vq_plugins <- function() {
  require_py()
  records_to_df(py_mod("plugins")$describe_plugins())
}

#' Evaluate market-making baselines
#'
#' Scores reference quoting policies on the market-making environment; a
#' learned policy is only interesting if it beats the inventory-aware
#' heuristic on the same seeds.
#'
#' @param episodes Number of episodes (1 to 100).
#' @param seed Integer seed.
#' @param episode_s Episode length in simulated seconds.
#' @return A data frame with one row per policy and columns `policy`,
#'   `mean_reward`, `std_reward`, `mean_final_pnl`, `mean_abs_inventory` and
#'   `mean_fills_per_step`.
#' @examples
#' \dontrun{
#' vq_mm_eval(episodes = 3, seed = 1)
#' }
#' @export
vq_mm_eval <- function(episodes = 5, seed = 0, episode_s = 60) {
  require_py()
  res <- vq_try(vq$evaluate_market_making(
    episodes = as.integer(episodes), seed = as.integer(seed), episode_s = as.numeric(episode_s)
  ))
  res <- reticulate::py_to_r(res)
  rows <- lapply(names(res), function(p) as.data.frame(c(list(policy = p), res[[p]]),
                                                       stringsAsFactors = FALSE))
  as_df(do.call(rbind, rows))
}
