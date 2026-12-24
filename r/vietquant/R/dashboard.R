# The Python object(s) behind `x` (a vq_quality holds a list of two). Objects saved and
# reloaded keep only null pointers.
py_handle <- function(x) {
  h <- attr(x, "py", exact = TRUE)
  parts <- if (inherits(h, "python.builtin.object")) list(h) else h
  if (is.null(h) || any(vapply(parts, reticulate::py_is_null_xptr, logical(1)))) {
    stop("this object no longer holds its Python result (was it saved and reloaded?); ",
         "run it again", call. = FALSE)
  }
  h
}

dashboard_payload <- function(x, title = NULL) {
  if (is.data.frame(x)) {
    x <- vq_inspect(x)
  }
  if (inherits(x, c("vq_backtest", "vq_regime_study", "vq_rl_experiment"))) {
    reticulate::py_get_attr(py_handle(x), "payload")
  } else if (inherits(x, "vq_book")) {
    py_handle(x)
  } else if (inherits(x, "vq_quality")) {
    h <- py_handle(x)
    vq_try(bridge$dataset_dashboard(h$report, h$data, title %||% "Data quality"))
  } else {
    stop("`x` must be a vq_backtest, vq_regime_study, vq_rl_experiment, vq_book, vq_quality or a ",
         "bars data frame", call. = FALSE)
  }
}

#' Write a self-contained HTML dashboard
#'
#' Renders the interactive VietQuant dashboard (charts, tables, WebGL order
#' book) into one HTML file that works offline. In RStudio it opens in the
#' Viewer pane, elsewhere in the browser.
#'
#' @param x A `vq_backtest`, a `vq_regime_study`, a `vq_rl_experiment`, a
#'   `vq_book`, a `vq_quality`, or a bars data frame (inspected first).
#' @param file Output path. `NULL` writes a temporary file.
#' @param open Open the file after writing. Defaults to `interactive()`.
#' @param title Title for dataset dashboards.
#' @return The file path, invisibly.
#' @examples
#' \dontrun{
#' bt <- vq_backtest(list(
#'   data = list(synthetic = list(symbols = "AAA", periods = 120, seed = 1)),
#'   strategy = list(name = "buy_and_hold")
#' ))
#' vq_dashboard(bt, "backtest.html")
#' }
#' @export
vq_dashboard <- function(x, file = NULL, open = interactive(), title = NULL) {
  require_py()
  payload <- dashboard_payload(x, title)
  if (is.null(file)) {
    file <- tempfile("vietquant_", fileext = ".html")
  }
  file <- path.expand(file)
  vq_try(vq$write_dashboard(payload, file))
  if (isTRUE(open)) {
    viewer <- getOption("viewer")
    if (is.function(viewer) && startsWith(normalizePath(file), normalizePath(tempdir()))) {
      viewer(file)
    } else {
      utils::browseURL(paste0("file://", normalizePath(file)))
    }
  }
  invisible(file)
}

#' Render a static tearsheet
#'
#' A standalone, printable one-page HTML report (KPIs, equity, drawdown,
#' monthly returns, annual bars, worst drawdowns) drawn as inline SVG with no
#' JavaScript, suitable for reports and PDF export.
#'
#' @param x A `vq_backtest`.
#' @param file Output path (`.html`). `NULL` returns the HTML text instead.
#' @return The file path invisibly when `file` is given, else the HTML as a
#'   string.
#' @examples
#' \dontrun{
#' bt <- vq_backtest(list(
#'   data = list(synthetic = list(symbols = "AAA", periods = 250, seed = 1)),
#'   strategy = list(name = "sma_crossover", params = list(fast = 10, slow = 40))
#' ))
#' vq_tearsheet(bt, "tearsheet.html")
#' }
#' @export
vq_tearsheet <- function(x, file = NULL) {
  require_feature("vietquant.viz.svg", "tearsheet", "vq_tearsheet()")
  if (!inherits(x, "vq_backtest")) {
    stop("`x` must be a vq_backtest", call. = FALSE)
  }
  html <- py_r(vq_try(py_mod("viz.svg")$tearsheet(py_handle(x))))
  if (is.null(file)) {
    return(html)
  }
  writeLines(html, path.expand(file), useBytes = TRUE)
  invisible(file)
}
