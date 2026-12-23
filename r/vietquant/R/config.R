# Config handling and error mapping.

# Names whose value is always a JSON array, even when it has one element.
array_keys <- c("symbols", "values")
# Names whose value is always a JSON object, so an empty list becomes {} rather than [].
object_keys <- c("params", "instruments", "instrument", "flow", "agent", "account", "costs",
                 "slippage", "execution", "exits", "analysis", "benchmark", "sweep")

unbox_config <- function(x, key = NULL) {
  if (is.null(x)) {
    return(NULL)
  }
  if (inherits(x, "POSIXt")) {
    x <- format(as.POSIXct(x), "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
  } else if (inherits(x, "Date")) {
    x <- format(x, "%Y-%m-%dT00:00:00Z")
  } else if (is.factor(x)) {
    x <- as.character(x)
  }
  if (is.list(x)) {
    out <- lapply(seq_along(x), function(i) unbox_config(x[[i]], names(x)[i]))
    names(out) <- names(x)
    if (!length(x) && !is.null(key) && !is.na(key) && key %in% object_keys) {
      out <- structure(list(), names = character())
    }
    return(out)
  }
  if (is.atomic(x) && !is.null(key) && !is.na(key) && nzchar(key) && key %in% array_keys) {
    return(as.list(x))
  }
  x
}

#' Convert an R config to JSON
#'
#' Configs are R named lists that become Python dicts. The conversion rules
#' decide what is an object, an array and a scalar:
#'
#' * a named list is an object, an unnamed list is an array;
#' * an atomic vector of length one is a **scalar**, a longer one is an array;
#' * wrap a length-one vector in `I()` or [list()] to force an array;
#' * the keys `symbols` and `values` are always arrays, so
#'   `symbols = "AAA"` works;
#' * an empty list is `[]`, except under the object-valued keys `params`,
#'   `instruments`, `flow`, `agent`, `account`, `costs`, `slippage`,
#'   `execution`, `exits`, `analysis`, `benchmark` and `sweep`, where it is `{}`;
#' * `NULL` and `NA` become `null`;
#' * strings stay strings, so decimals such as `"0.0015"` stay exact decimals;
#' * `POSIXct` and `Date` become ISO-8601 UTC text, factors become text.
#'
#' @param config A named list.
#' @return A JSON string.
#' @examples
#' cat(vq_to_json(list(data = list(synthetic = list(symbols = "AAA", periods = 60, seed = 1)),
#'                     strategy = list(name = "buy_and_hold"))))
#' @export
vq_to_json <- function(config) {
  if (!is.list(config)) {
    stop("`config` must be a list", call. = FALSE)
  }
  x <- unbox_config(config)
  as.character(jsonlite::toJSON(x, auto_unbox = TRUE, null = "null", na = "null", digits = NA))
}

vq_condition <- function(message, class) {
  structure(class = c(class, "vq_error", "error", "condition"),
            list(message = message, call = NULL))
}

# Run `expr`, mapping Python exceptions raised by vietquant to R conditions:
# LabConfigError -> vq_config_error, DataError -> vq_data_error, other vietquant errors
# -> vq_error; plain Python ValueErrors (bad arguments) and OSErrors (a file that cannot be
# read or written) also become vq_error. Anything else is re-raised unchanged.
vq_try <- function(expr) {
  tryCatch(expr, error = function(e) {
    from_vq <- any(grepl("^vietquant\\.", class(e))) ||
      inherits(e, "python.builtin.ValueError") || inherits(e, "python.builtin.OSError")
    if (!inherits(e, "python.builtin.BaseException") || !from_vq) {
      stop(e)
    }
    detail <- tryCatch(reticulate::py_last_error(), error = function(e2) NULL)
    msg <- if (!is.null(detail) && !is.null(detail$value)) detail$value else conditionMessage(e)
    msg <- sub("^vietquant\\.[A-Za-z_.]*Error: ", "", msg)
    cls <- if (inherits(e, "vietquant.core.spec.LabConfigError")) {
      "vq_config_error"
    } else if (inherits(e, "vietquant.data.frames.DataError")) {
      "vq_data_error"
    } else {
      "vq_error"
    }
    stop(vq_condition(msg, cls))
  })
}
