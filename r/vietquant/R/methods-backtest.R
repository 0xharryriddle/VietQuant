flat_stats <- function(x) {
  x <- x[!vapply(x, is.null, logical(1))]
  x <- x[vapply(x, function(v) is.numeric(v) && length(v) == 1L, logical(1))]
  data.frame(metric = names(x), value = unlist(x, use.names = FALSE), stringsAsFactors = FALSE)
}

fmt_pct <- function(x) if (is.null(x) || is.na(x)) "NA" else sprintf("%.2f%%", 100 * x)
fmt_num <- function(x, d = 2) if (is.null(x) || is.na(x)) "NA" else formatC(x, format = "f", digits = d)

#' @export
print.vq_backtest <- function(x, ...) {
  s <- x$summary
  p <- s$performance
  strat <- s$strategy$name
  cat("<vq_backtest> ", strat, "\n", sep = "")
  eq <- x$equity
  cat(sprintf("  %d bars, %s to %s\n", nrow(eq), format(min(eq$ts), "%Y-%m-%d"),
              format(max(eq$ts), "%Y-%m-%d")))
  cat(sprintf("  total return %s | CAGR %s | Sharpe %s | max drawdown %s\n",
              fmt_pct(p$total_return), fmt_pct(p$cagr), fmt_num(p$sharpe), fmt_pct(p$max_drawdown)))
  cat(sprintf("  %d fills | %d round trips | final equity %s\n", nrow(x$fills), nrow(x$trades),
              fmt_num(utils::tail(eq$equity, 1L))))
  for (w in s$warnings) {
    cat("  note: ", w, "\n", sep = "")
  }
  invisible(x)
}

#' Summarise a backtest
#'
#' @param object A `vq_backtest`.
#' @param ... Unused.
#' @return An object of class `summary.vq_backtest`: data frames `performance`,
#'   `significance` and `trading` with columns `metric` and `value`, holding
#'   the scalar statistics of the run.
#' @export
summary.vq_backtest <- function(object, ...) {
  s <- object$summary
  sig <- s$significance
  sig$sharpe_ci <- NULL
  structure(list(
    performance = flat_stats(s$performance),
    significance = flat_stats(sig),
    trading = flat_stats(s$trading)
  ), class = "summary.vq_backtest")
}

#' @export
print.summary.vq_backtest <- function(x, ...) {
  cat("Performance\n")
  print(x$performance, row.names = FALSE)
  cat("\nTrading\n")
  print(x$trading, row.names = FALSE)
  cat("\nSignificance\n")
  print(x$significance, row.names = FALSE)
  invisible(x)
}

#' The equity curve of a backtest as a data frame
#'
#' @param x A `vq_backtest`.
#' @param row.names,optional Ignored.
#' @param ... Unused.
#' @return The `equity` data frame.
#' @export
as.data.frame.vq_backtest <- function(x, row.names = NULL, optional = FALSE, ...) {
  as.data.frame(x$equity)
}

#' Plot a backtest
#'
#' `plot()` draws the equity curve and drawdown with base graphics.
#' `autoplot()` (needs ggplot2) returns a `ggplot` for one of four views.
#'
#' @param x,object A `vq_backtest`.
#' @param type For `autoplot()`: `"equity"` (with the benchmark when present),
#'   `"drawdown"`, `"weights"` (stacked portfolio weights) or `"returns"`
#'   (histogram of bar returns).
#' @param ... Passed to the base [graphics::plot()] of the equity panel.
#' @return `plot()` returns `x` invisibly; `autoplot()` a `ggplot` object.
#' @examples
#' \dontrun{
#' bt <- vq_backtest(list(
#'   data = list(synthetic = list(symbols = "AAA", periods = 120, seed = 1)),
#'   strategy = list(name = "buy_and_hold")
#' ))
#' plot(bt)
#' ggplot2::autoplot(bt, "drawdown")
#' }
#' @export
plot.vq_backtest <- function(x, ...) {
  eq <- x$equity
  op <- graphics::par(mfrow = c(2, 1), mar = c(2, 4, 2, 1), oma = c(0, 0, 0, 0))
  on.exit(graphics::par(op))
  ylim <- range(c(eq$equity, eq$benchmark), na.rm = TRUE)
  graphics::plot(eq$ts, eq$equity, type = "l", ylab = "Equity", xlab = "", ylim = ylim,
                 main = x$summary$strategy$name, ...)
  if (!all(is.na(eq$benchmark))) {
    graphics::lines(eq$ts, eq$benchmark, col = "grey50", lty = 2)
    graphics::legend("topleft", c("strategy", "benchmark"), lty = c(1, 2),
                     col = c("black", "grey50"), bty = "n", cex = 0.8)
  }
  graphics::plot(eq$ts, eq$drawdown, type = "n", ylab = "Drawdown", xlab = "")
  graphics::polygon(c(eq$ts, rev(eq$ts)), c(eq$drawdown, rep(0, length(eq$ts))),
                    col = "#d6604d", border = NA)
  invisible(x)
}

#' @rdname plot.vq_backtest
#' @exportS3Method ggplot2::autoplot
autoplot.vq_backtest <- function(object, type = c("equity", "drawdown", "weights", "returns"), ...) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("autoplot() needs the 'ggplot2' package", call. = FALSE)
  }
  type <- match.arg(type)
  gg <- ggplot2::ggplot
  switch(type,
    equity = {
      eq <- object$equity
      p <- gg(eq, ggplot2::aes(x = .data$ts, y = .data$equity)) +
        ggplot2::geom_line(colour = "#2166ac")
      if (!all(is.na(eq$benchmark))) {
        p <- p + ggplot2::geom_line(ggplot2::aes(y = .data$benchmark), colour = "grey50",
                                    linetype = "dashed")
      }
      p + ggplot2::labs(x = NULL, y = "Equity", title = object$summary$strategy$name)
    },
    drawdown = gg(object$equity, ggplot2::aes(x = .data$ts, y = .data$drawdown)) +
      ggplot2::geom_area(fill = "#d6604d") +
      ggplot2::labs(x = NULL, y = "Drawdown", title = object$summary$strategy$name),
    weights = gg(object$weights, ggplot2::aes(x = .data$ts, y = .data$weight, fill = .data$symbol)) +
      ggplot2::geom_area() +
      ggplot2::labs(x = NULL, y = "Weight", fill = NULL, title = object$summary$strategy$name),
    returns = gg(object$equity[!is.na(object$equity$returns), ], ggplot2::aes(x = .data$returns)) +
      ggplot2::geom_histogram(bins = 40, fill = "#4393c3", colour = "white") +
      ggplot2::labs(x = "Bar return", y = "Count", title = object$summary$strategy$name)
  )
}

utils::globalVariables(".data")
