#' Synthetic bars
#'
#' Correlated factor-model price paths (market, sector and idiosyncratic
#' shocks with jumps), the same generator the Python lab uses. Prices sit on
#' a 0.01 tick grid and the first bar closes at `start`.
#'
#' @param symbols Character vector of unique symbols.
#' @param periods Number of daily bars per symbol (at least 30 in configs;
#'   here any positive integer).
#' @param seed Integer seed. The same seed gives the same bars.
#' @param start First bar close, `POSIXct`, `Date` or text: ISO-8601 or any date that
#'   `as.POSIXct()` reads, such as `"2020/01/01"` (UTC when the text has no offset).
#' @param annual_drift,annual_vol,jump_intensity,n_sectors Generator options;
#'   `NULL` keeps the default.
#' @return A data frame with columns `symbol`, `ts` (`POSIXct`, UTC), `open`,
#'   `high`, `low`, `close`, `volume`.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars(c("AAA", "BBB"), periods = 120, seed = 1)
#' head(bars)
#' }
#' @export
vq_synthetic_bars <- function(symbols, periods = 252, seed = 0,
                              start = as.POSIXct("2019-01-01", tz = "UTC"),
                              annual_drift = NULL, annual_vol = NULL,
                              jump_intensity = NULL, n_sectors = NULL) {
  require_py()
  opts <- list(annual_drift = annual_drift, annual_vol = annual_vol,
               jump_intensity = jump_intensity, n_sectors = n_sectors)
  opts <- opts[!vapply(opts, is.null, logical(1))]
  if ("n_sectors" %in% names(opts)) {
    opts$n_sectors <- as.integer(opts$n_sectors)
  }
  tab <- vq_try(bridge$synthetic_bars(
    as.list(as.character(symbols)), as.integer(periods), as.integer(seed), iso_instant(start),
    if (length(opts)) opts else reticulate::dict()
  ))
  table_to_df(tab)
}

#' Read and write bars
#'
#' `vq_read_bars()` loads CSV or Parquet bars (the format follows the file
#' suffix); `vq_write_bars()` writes a bars data frame. CSV is parsed and written
#' with exact decimals. Parquet needs the `data` extra of the Python package.
#'
#' @param path File path (`.csv` or `.parquet`).
#' @param df A bars data frame (`symbol`, `ts`, `open`, `high`, `low`, `close`
#'   and optional `volume`). Timestamps must be time-zone aware `POSIXct`
#'   (they are sent as UTC) or `Date`.
#' @return `vq_read_bars()` a bars data frame (`ts` is `POSIXct`, UTC);
#'   `vq_write_bars()` the path, invisibly.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 60, 1)
#' f <- tempfile(fileext = ".csv")
#' vq_write_bars(bars, f)
#' identical(nrow(vq_read_bars(f)), nrow(bars))
#' }
#' @export
vq_read_bars <- function(path) {
  require_feature("vietquant.data.io", "read_bars", "vq_read_bars()")
  mod <- py_mod("data.io")
  data <- vq_try(mod$read_bars(path.expand(path)))
  table_to_df(py_mod("data.frames")$bars_table(data))
}

#' @rdname vq_read_bars
#' @export
vq_write_bars <- function(df, path) {
  require_feature("vietquant.data.io", "write_bars", "vq_write_bars()")
  check_bars(df)
  vq_try(py_mod("data.io")$write_bars(df_to_bars(df), path.expand(path)))
  invisible(path)
}

#' Query bars or tables with DuckDB SQL
#'
#' Runs a single `SELECT` through DuckDB (needs the `data` extra). Without a
#' `database` the query runs against an in-memory database, which still reads
#' files directly: `SELECT * FROM read_parquet('bars.parquet')`.
#'
#' @param query One `SELECT` statement.
#' @param database Path to an existing DuckDB file, opened read-only, or `NULL`.
#' @param params Optional list of values bound to `?` placeholders.
#' @param bars If `TRUE` the result must have the bar columns and is returned
#'   as validated bars (symbol and time ordered); otherwise it is returned as is.
#' @return A data frame; timestamp columns are `POSIXct` (UTC).
#' @examples
#' \dontrun{
#' vq_sql("SELECT 1 AS x, 'a' AS s")
#' }
#' @export
vq_sql <- function(query, database = NULL, params = NULL, bars = FALSE) {
  mod <- "vietquant.data.io"
  require_feature(mod, if (bars) "read_bars_sql" else "query_table", "vq_sql()")
  io <- py_mod("data.io")
  db <- if (is.null(database)) NULL else path.expand(database)
  p <- if (is.null(params)) NULL else as.list(params)
  if (bars) {
    data <- vq_try(io$read_bars_sql(query, database = db, params = p))
    table_to_df(py_mod("data.frames")$bars_table(data))
  } else {
    table_to_df(vq_try(io$query_table(query, database = db, params = p)))
  }
}

#' Resample bars to a coarser frequency
#'
#' Aggregates bars per symbol: first open, highest high, lowest low, last
#' close and summed volume, stamped at the bucket close.
#'
#' @param df A bars data frame.
#' @param rule Frequency rule such as `"5min"`, `"1h"`, `"1d"`, `"1w"`; units
#'   are `s`, `min`, `h`, `d`, `w` and `mo`.
#' @return A bars data frame.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 120, 1)
#' vq_resample(bars, "1w")
#' }
#' @export
vq_resample <- function(df, rule) {
  require_feature("vietquant.data.io", "resample_bars", "vq_resample()")
  check_bars(df)
  out <- vq_try(py_mod("data.io")$resample_bars(df_to_bars(df), rule))
  table_to_df(py_mod("data.frames")$bars_table(out))
}
