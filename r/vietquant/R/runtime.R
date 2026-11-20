# Event-runtime backtests (vietquant.runtime.TradingNode).

#' Run a trading-node config as a backtest
#'
#' Runs a node config (the JSON accepted by `vietquant live run`) through the
#' event runtime in `backtest` mode: replayed or synthetic events, the
#' simulated venue, the order manager, risk checks and accounting. The run is
#' deterministic and offline. The mode is always forced to `"backtest"`; paper
#' and live sessions are not started from R. A simulation is not evidence of
#' tradable performance.
#'
#' The config is a named list with the keys of the JSON file (`account`,
#' `replay`, `venue`, `strategies`, `risk`, `markets`, ...); see
#' [vq_to_json()] for how R values map to JSON. `strategies` is an array, so a
#' single strategy is `strategies = list(list(name = ..., params = ...))`.
#' Write decimals as strings to keep them exact.
#'
#' @param config Named list.
#' @param base_dir Directory against which relative paths in the config are
#'   resolved. `NULL` uses the working directory.
#' @return An object of class `vq_node_run`, a list with
#'   * `summary`: the run summary (`mode`, `events`, `orders`, `order_states`,
#'     `fills`, `fees`, `cash`, `equity`, `positions`, `warnings`, `errors`,
#'     `killed`, `kill_reason`; money values are strings, so they stay exact);
#'   * `fills`: data frame with `ts` (POSIXct UTC), `client_order_id`,
#'     `instrument`, `side`, `price`, `quantity`, `fee` and `liquidity`;
#'   * `equity`: data frame with `ts` and `equity`, one row per processed
#'     instant. Money columns are `double`.
#'
#'   Methods: `print`.
#' @section Errors:
#' Invalid configs raise a condition of class `vq_error`.
#' @examples
#' \dontrun{
#' cfg <- list(
#'   mode = "backtest",
#'   account = list(currency = "USD", initial_cash = "100000"),
#'   replay = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 120, seed = 7,
#'                                  start = "2025-01-01T00:00:00+00:00", interval = "1d",
#'                                  venue = "SIM")),
#'   venue = list(type = "sim", commission_bps = "10"),
#'   strategies = list(list(name = "bar:sma_crossover", params = list(fast = 10, slow = 40)))
#' )
#' node <- vq_node_run(cfg)
#' node
#' }
#' @export
vq_node_run <- function(config, base_dir = NULL) {
  require_feature("vietquant.runtime.node", "TradingNode", "vq_node_run()")
  if (!is.list(config)) {
    stop("`config` must be a named list", call. = FALSE)
  }
  res <- vq_try(bridge$node_run(
    vq_to_json(config), if (is.null(base_dir)) NULL else normalizePath(base_dir)
  ))
  structure(
    list(
      summary = reticulate::py_to_r(res$summary),
      fills = columns_to_df(reticulate::py_to_r(res$fills)),
      equity = columns_to_df(reticulate::py_to_r(res$equity))
    ),
    class = "vq_node_run"
  )
}

#' @export
print.vq_node_run <- function(x, ...) {
  s <- x$summary
  cat("<vq_node_run> ", s$mode, ": ", s$events, " events, ", s$orders, " orders, ", s$fills,
      " fills\n", sep = "")
  cat("equity ", s$equity, "  cash ", s$cash, "  fees ", s$fees, "\n", sep = "")
  if (isTRUE(s$killed)) {
    cat("kill switch: ", s$kill_reason, "\n", sep = "")
  }
  invisible(x)
}
