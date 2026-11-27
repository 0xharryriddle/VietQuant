#' Run a backtest
#'
#' Runs one event-driven backtest described by a config, exactly as
#' `vietquant lab backtest` does. The config is a named list with the same keys
#' as the JSON config files (`data`, `strategy`, `account`, `costs`,
#' `slippage`, `execution`, `exits`, `benchmark`, `analysis`, `sweep`, `title`); see
#' [vq_to_json()] for how R values map to JSON. Orders fill no earlier than
#' the bar after the signal.
#'
#' To backtest bars you already have in R, pass them as `data`: they are
#' written to a temporary CSV and the config's `data` becomes `list(csv = path)`.
#' Then `config$data` may only hold `instruments`.
#'
#' @param config Named list. Strategy names are listed by [vq_strategies()].
#' @param base_dir Directory against which relative `csv`/`parquet` paths in the
#'   config are resolved. `NULL` uses the working directory.
#' @param data Optional bars data frame (columns `symbol`, `ts`, `open`, `high`,
#'   `low`, `close`, `volume`; `ts` is `POSIXct`, the bar close).
#' @return An object of class `vq_backtest`, a list with
#'   * `summary`: nested list of performance, significance and trading statistics;
#'   * `equity`, `weights`, `orders`, `fills`, `trades`, `positions`: data frames
#'     (equity has `ts`, `equity`, `cash`, `benchmark`, `gross_exposure`,
#'     `net_exposure`, `returns`, `drawdown`; money columns are `double`);
#'   * `payload`: the dashboard payload as nested lists.
#'
#'   Methods: `print`, `summary`, `as.data.frame` (equity), `plot` and
#'   `ggplot2::autoplot`.
#' @section Errors:
#' Invalid configs raise a condition of class `vq_config_error`.
#' @examples
#' \dontrun{
#' bt <- vq_backtest(list(
#'   data = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 252, seed = 7)),
#'   strategy = list(name = "sma_crossover", params = list(fast = 10, slow = 40))
#' ))
#' bt
#' plot(bt)
#' }
#' @export
vq_backtest <- function(config, base_dir = NULL, data = NULL) {
  require_py()
  if (!is.list(config)) {
    stop("`config` must be a named list", call. = FALSE)
  }
  if (!is.null(data)) {
    prepared <- attach_bars(config, data)
    config <- prepared$config
    on.exit(unlink(prepared$path), add = TRUE)
  }
  json <- vq_to_json(config)
  res <- vq_try(bridge$run_backtest(json, if (is.null(base_dir)) NULL else normalizePath(base_dir)))
  run <- py_item(res, "run")
  tabs <- py_item(res, "tables")
  keys <- c("equity", "weights", "orders", "fills", "trades", "positions")
  tables <- stats::setNames(lapply(keys, function(k) table_to_df(py_item(tabs, k))), keys)
  out <- c(
    list(summary = reticulate::py_to_r(run$summary)),
    tables,
    list(payload = reticulate::py_to_r(run$payload))
  )
  structure(out, class = "vq_backtest", py = run)
}

# Point `config$data` at a temporary CSV holding the bars `data`. Returns the new config and
# the file's path; the caller deletes the file when done.
attach_bars <- function(config, data) {
  check_bars(data)
  forms <- c("synthetic", "csv", "parquet", "sql", "source")
  if (any(names(config$data) %in% forms)) {
    stop("pass either `data` or a data source in `config$data`, not both", call. = FALSE)
  }
  path <- tempfile("vq_bars_", fileext = ".csv")
  vq_write_bars(data, path)
  config$data <- c(list(csv = path), config$data)
  list(config = config, path = path)
}

py_item <- function(x, key) reticulate::py_get_item(x, key)
