# Conversions between R and Python values.
#
# Python -> R: tables are described column by column by the bridge (kind, values, NA
# positions) so that every column arrives homogeneous: numeric, character, logical or
# POSIXct (UTC). Python `None` becomes `NA`.
# R -> Python: data frames and configs go through JSON, which is the only conversion
# that distinguishes scalars from length-one arrays.

as_df <- function(x) {
  if (requireNamespace("tibble", quietly = TRUE)) tibble::as_tibble(x) else x
}

columns_to_df <- function(cols) {
  out <- lapply(cols, function(col) {
    kind <- col$kind
    values <- col$values
    out <- switch(kind,
      datetime = as.POSIXct(as.numeric(unlist(values)), origin = "1970-01-01", tz = "UTC"),
      numeric = as.numeric(unlist(values)),
      logical = as.logical(unlist(values)),
      as.character(unlist(values))
    )
    if (is.null(out)) {
      out <- switch(kind,
        datetime = .POSIXct(numeric(), tz = "UTC"),
        numeric = numeric(),
        logical = logical(),
        character()
      )
    }
    na <- as.integer(unlist(col$na))
    if (length(na)) {
      if (kind == "datetime") {
        out[na + 1L] <- as.POSIXct(NA)
      } else {
        out[na + 1L] <- NA
      }
    }
    out
  })
  as_df(structure(out, class = "data.frame", row.names = .set_row_names(length(out[[1L]]))))
}

# A Python `Table` (or any mapping of equally long columns) as a data frame.
table_to_df <- function(table) {
  cols <- reticulate::py_to_r(bridge$table_columns(table))
  if (!length(cols)) {
    return(as_df(data.frame()))
  }
  columns_to_df(cols)
}

# A list of flat Python dicts (as returned by e.g. `describe_plugins()`) as a data frame.
records_to_df <- function(rows) {
  cols <- reticulate::py_to_r(bridge$records(rows))
  if (!length(cols)) {
    return(as_df(data.frame()))
  }
  columns_to_df(cols)
}

# data frame -> JSON object of columns. Factors become character, POSIXct and Date
# become ISO-8601 UTC text, NA/NaN/Inf become null.
df_to_json <- function(df) {
  if (!is.data.frame(df)) {
    stop("`df` must be a data.frame", call. = FALSE)
  }
  cols <- lapply(as.list(df), function(col) {
    if (inherits(col, "POSIXt")) {
      format(as.POSIXct(col), "%Y-%m-%dT%H:%M:%OS6Z", tz = "UTC")
    } else if (inherits(col, "Date")) {
      format(col, "%Y-%m-%dT00:00:00.000000Z")
    } else if (is.factor(col)) {
      as.character(col)
    } else if (is.list(col)) {
      stop("list columns cannot be sent to Python", call. = FALSE)
    } else {
      col
    }
  })
  for (nm in names(cols)) {
    if (inherits(df[[nm]], c("POSIXt", "Date"))) {
      cols[[nm]][is.na(df[[nm]])] <- NA_character_
    }
  }
  as.character(jsonlite::toJSON(cols, dataframe = "columns", auto_unbox = FALSE,
                                na = "null", digits = NA))
}

datetime_columns <- function(df) {
  names(df)[vapply(df, function(x) inherits(x, c("POSIXt", "Date")), logical(1))]
}

# data frame -> Python `Table` (POSIXct/Date columns become UTC datetimes).
df_to_table <- function(df, name = "") {
  vq_try(bridge$table_from_json(df_to_json(df), as.list(datetime_columns(df)), name))
}

# bars data frame -> Python `MarketData`
df_to_bars <- function(df) {
  vq_try(bridge$bars_from_json(df_to_json(df)))
}

check_bars <- function(df) {
  if (!is.data.frame(df)) {
    stop("`df` must be a data.frame of bars (symbol, ts, open, high, low, close, volume)",
         call. = FALSE)
  }
  invisible(df)
}
