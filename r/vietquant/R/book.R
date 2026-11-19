#' Simulate a limit order book
#'
#' Runs the Hawkes order-flow simulator over an L3 price-time-priority book,
#' optionally with an Avellaneda-Stoikov market maker (`config$agent`), the same
#' as `vietquant lab book`. Every key of the JSON config is accepted
#' (`instrument`, `flow`, `duration_s`, `seed`, `snapshot_interval_ms`,
#' `depth`, `agent`, `title`); unspecified values use calibrated defaults.
#'
#' @param config Named list or `NULL` for the defaults.
#' @param seed Random seed; overrides `config$seed` when not `NULL`.
#' @param duration Simulated seconds; overrides `config$duration_s` when not
#'   `NULL`.
#' @return An object of class `vq_book`, a list with
#'   * `frames`: one row per snapshot (`t`, best `bid`/`ask`, `mid`,
#'     `microprice`, `spread`, `imbalance`, `ofi`, `last_price`, `volume`);
#'   * `trades`: `t`, `price`, `qty`, `side` (the aggressor);
#'   * `agent`: market-maker trace (`t`, `inventory`, `pnl`, `bid`, `ask`) or `NULL`;
#'   * `metrics`: named list of microstructure statistics;
#'   * `payload`: the dashboard payload.
#' @examples
#' \dontrun{
#' book <- vq_book(seed = 3, duration = 10)
#' book
#' plot(book)
#' }
#' @export
vq_book <- function(config = NULL, seed = NULL, duration = NULL) {
  require_py()
  if (!is.null(config) && !is.list(config)) {
    stop("`config` must be a named list or NULL", call. = FALSE)
  }
  json <- if (length(config)) vq_to_json(config) else "{}"
  res <- vq_try(bridge$run_book(
    json,
    if (is.null(seed)) NULL else as.integer(seed),
    if (is.null(duration)) NULL else as.numeric(duration)
  ))
  tabs <- py_item(res, "tables")
  payload <- py_item(res, "payload")
  has_agent <- "agent" %in% names(reticulate::py_to_r(tabs))
  metrics <- reticulate::py_to_r(py_item(payload, "metrics"))
  vals <- lapply(metrics, function(m) m$value)
  names(vals) <- vapply(metrics, function(m) m$key, character(1))
  structure(
    list(
      frames = table_to_df(py_item(tabs, "frames")),
      trades = table_to_df(py_item(tabs, "trades")),
      agent = if (has_agent) table_to_df(py_item(tabs, "agent")) else NULL,
      metrics = vals,
      payload = reticulate::py_to_r(payload)
    ),
    class = "vq_book", py = payload
  )
}

#' @export
print.vq_book <- function(x, ...) {
  f <- x$frames
  cat("<vq_book> ", x$payload$subtitle, "\n", sep = "")
  cat(sprintf("  %d snapshots | %d trades | mid %s to %s\n", nrow(f), nrow(x$trades),
              fmt_num(f$mid[1L], 4), fmt_num(f$mid[nrow(f)], 4)))
  m <- x$metrics
  show <- intersect(c("mean_spread", "kyle_lambda"), names(m))
  if (length(show)) {
    cat("  ", paste(sprintf("%s = %s", show, vapply(m[show], function(v) fmt_num(v, 4),
                                                     character(1))), collapse = " | "), "\n", sep = "")
  }
  if (!is.null(x$agent)) {
    cat(sprintf("  market maker: final pnl %s, inventory %s\n",
                fmt_num(utils::tail(x$agent$pnl, 1L)), fmt_num(utils::tail(x$agent$inventory, 1L))))
  }
  invisible(x)
}

#' Plot a simulated order book
#'
#' Mid price with best bid/ask and trades.
#'
#' @param x A `vq_book`.
#' @param ... Passed to [graphics::plot()].
#' @return `x`, invisibly.
#' @export
plot.vq_book <- function(x, ...) {
  f <- x$frames
  rng <- range(c(f$bid, f$ask), na.rm = TRUE)
  graphics::plot(f$t, f$mid, type = "l", ylim = rng, xlab = "", ylab = "Price",
                 main = x$payload$title, ...)
  graphics::lines(f$t, f$bid, col = "#2166ac", lty = 3)
  graphics::lines(f$t, f$ask, col = "#d6604d", lty = 3)
  invisible(x)
}
