#' Audit the quality of bars
#'
#' Checks every symbol for duplicate timestamps, unsorted rows, non-positive
#' prices, inconsistent OHLC, negative or zero volume, missing bars (gaps),
#' outlier returns and stale prices, and scores the data set from 0 to 100.
#'
#' @param df A bars data frame (`symbol`, `ts`, `open`, `high`, `low`, `close`,
#'   `volume`).
#' @param frequency Expected bar frequency such as `"1d"` or `"5min"`; by
#'   default the most common timestamp step of each symbol.
#' @return An object of class `vq_quality`, a list with
#'   * `summary`: named list (`rows`, `symbols`, `start`, `end`, `frequency`,
#'     `issues`, `severities`, `missing_bars`, `score`, `ok`);
#'   * `symbols`: one row per symbol with counts and `coverage`;
#'   * `issues`: one row per finding (`symbol`, `ts`, `kind`, `severity`, `detail`);
#'   * `coverage`: expected versus present bars per symbol and month;
#'   * `ok`: `FALSE` when any issue has severity `error`.
#'
#'   Use [vq_dashboard()] for the interactive report.
#' @examples
#' \dontrun{
#' q <- vq_inspect(vq_synthetic_bars(c("AAA", "BBB"), 120, 1))
#' q
#' plot(q)
#' }
#' @export
vq_inspect <- function(df, frequency = NULL) {
  require_feature("vietquant.data.inspect", "inspect_bars", "vq_inspect()")
  check_bars(df)
  data <- df_to_bars(df)
  report <- vq_try(bridge$inspect(data, frequency))
  structure(
    list(
      summary = reticulate::py_to_r(report$summary),
      symbols = table_to_df(report$symbols),
      issues = table_to_df(report$issues),
      coverage = table_to_df(report$coverage),
      ok = isTRUE(reticulate::py_to_r(report$ok))
    ),
    class = "vq_quality", py = list(report = report, data = data)
  )
}

#' @export
print.vq_quality <- function(x, ...) {
  s <- x$summary
  cat(sprintf("<vq_quality> %d rows, %d symbols, %s to %s (%s)\n", as.integer(s$rows),
              length(s$symbols), substr(s$start, 1, 10), substr(s$end, 1, 10), s$frequency))
  cat(sprintf("  score %s/100 | %s | missing bars %d\n", fmt_num(s$score, 1),
              if (x$ok) "ok" else "ERRORS", as.integer(s$missing_bars)))
  n <- unlist(s$issues)
  n <- n[n > 0]
  if (length(n)) {
    cat("  issues: ", paste(sprintf("%s=%d", names(n), as.integer(n)), collapse = ", "), "\n", sep = "")
  } else {
    cat("  no issues\n")
  }
  invisible(x)
}

#' Plot data coverage
#'
#' Share of expected bars that are present, per symbol and month.
#'
#' @param x A `vq_quality`.
#' @param ... Passed to [graphics::barplot()].
#' @return `x`, invisibly.
#' @export
plot.vq_quality <- function(x, ...) {
  cv <- x$coverage
  ratio <- ifelse(cv$expected > 0, cv$present / cv$expected, NA_real_)
  m <- tapply(ratio, list(cv$symbol, cv$period), mean)
  op <- graphics::par(mar = c(5, 4, 3, 1))
  on.exit(graphics::par(op))
  graphics::barplot(m, beside = TRUE, ylim = c(0, 1), las = 2, ylab = "Coverage",
                    main = "Bars present / expected", legend.text = rownames(m),
                    args.legend = list(x = "bottomleft", bty = "n", cex = 0.7), ...)
  invisible(x)
}
