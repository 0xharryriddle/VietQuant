# Experiment registry (vietquant.experiments): a local SQLite store of runs.

#' List the runs of an experiment registry
#'
#' Reads a registry written by `vietquant.experiments` (the Python loggers,
#' `vietquant lab ... --track` and `vietquant exp`). The registry is only read.
#' Without `path` the registry is `$VIETQUANT_EXPERIMENTS` or
#' `~/.vietquant/experiments.db`; a missing default registry is an empty
#' result, an explicit `path` that does not exist is an error.
#'
#' @param path Path of the SQLite registry, or `NULL` for the default.
#' @param kind,status,name,tag,metrics Optional filters. `kind` is one of
#'   `"backtest"`, `"regime"`, `"rl"`, `"ml"`, `"custom"`; `status` is
#'   `"running"`, `"ok"` or `"failed"`; `name` is a case-insensitive substring;
#'   `tag` is a tag or a vector of tags that must all be present; `metrics` is
#'   a vector of expressions such as `"sharpe>1"`.
#' @param limit Maximum number of runs, newest first (`NULL` for all).
#' @return A data frame, newest run first, with `id`, `name`, `kind`,
#'   `created` (POSIXct UTC), `status`, `tags` (comma separated),
#'   `config_hash`, `code_version`, `data_fingerprint`, `duration_s`, `error`
#'   and one `metric.<name>` column per logged metric (`NA` where a run lacks
#'   it).
#' @examples
#' \dontrun{
#' # a registry with one run, written from Python (R only reads registries)
#' path <- tempfile(fileext = ".db")
#' reticulate::py_run_string(sprintf(paste(
#'   "import vietquant.experiments as e",
#'   "with e.track('backtest', {'fast': 10}, name='sma', store=e.ExperimentStore(%s)) as t:",
#'   "    t.log_metrics(sharpe=0.8)", sep = "\n"), jsonlite::toJSON(path, auto_unbox = TRUE)))
#' runs <- vq_experiments(path, kind = "backtest", metrics = "sharpe>0.5")
#' runs[, c("id", "name", "metric.sharpe")]
#' }
#' @export
vq_experiments <- function(path = NULL, kind = NULL, status = NULL, name = NULL, tag = NULL,
                           metrics = NULL, limit = NULL) {
  require_feature("vietquant.experiments", "search", "vq_experiments()")
  path <- check_registry(path)
  filters <- list(kind = kind, status = status, name = name, tag = tag, metrics = metrics)
  filters <- filters[!vapply(filters, is.null, logical(1))]
  filters <- lapply(filters, as.list)
  filters <- lapply(filters, function(f) if (length(f) == 1L) f[[1L]] else f)
  json <- if (length(filters)) vq_to_json(filters) else "{}"
  if (!is.null(limit) && !(is.numeric(limit) && length(limit) == 1L && limit >= 1)) {
    stop("`limit` must be a positive number", call. = FALSE)
  }
  columns_to_df(py_r(vq_try(
    bridge$experiments(path, json, if (is.null(limit)) NULL else as.integer(limit))
  )))
}

#' One experiment run
#'
#' @param id Run id or a unique prefix of it (see [vq_experiments()]).
#' @param path Path of the SQLite registry, or `NULL` for the default.
#' @return A named list with `id`, `name`, `kind`, `created` (POSIXct UTC),
#'   `config` (the config as nested lists), `config_hash`, `code_version`,
#'   `data_fingerprint`, `params`, `metrics`, `tags`, `artifacts`, `status`,
#'   `duration_s` and `error`. Unknown or ambiguous ids raise `vq_error`.
#' @examples
#' \dontrun{
#' path <- tempfile(fileext = ".db")
#' reticulate::py_run_string(sprintf(paste(
#'   "import vietquant.experiments as e",
#'   "with e.track('backtest', {'fast': 10}, name='sma', store=e.ExperimentStore(%s)) as t:",
#'   "    t.log_metrics(sharpe=0.8)", sep = "\n"), jsonlite::toJSON(path, auto_unbox = TRUE)))
#' run <- vq_experiment(vq_experiments(path, limit = 1)$id, path)
#' run$metrics$sharpe
#' }
#' @export
vq_experiment <- function(id, path = NULL) {
  require_feature("vietquant.experiments", "ExperimentStore", "vq_experiment()")
  run <- py_r(vq_try(
    bridge$experiment(check_registry(path), check_string(id, "id"))
  ))
  run$created <- as.POSIXct(sub("\\+00:00$", "", run$created), format = "%Y-%m-%dT%H:%M:%OS",
                            tz = "UTC")
  run
}

check_registry <- function(path) {
  if (is.null(path)) {
    return(NULL)
  }
  check_string(path, "path")
  path <- path.expand(path)
  if (!file.exists(path)) {
    stop("no experiment registry at ", path, call. = FALSE)
  }
  normalizePath(path)
}
