# Parameter search and walk-forward optimisation of lab configs (docs/optimization.md).
# `vq_optimize()` already names the portfolio optimiser of docs/portfolio.md, so the search
# wrappers are called `vq_search_optimize()` and `vq_walk_forward_optimize()`.

# Drop NULL entries (a NULL option means "use the Python default").
compact <- function(x) {
  x[!vapply(x, is.null, logical(1))]
}

# A named list as a JSON object; an empty one is `{}` (vq_to_json() would give `[]`).
obj_json <- function(x) {
  if (!length(x)) "{}" else vq_to_json(x)
}

# A number, string, vector or list as JSON: length one is a scalar, longer a vector is an array.
value_json <- function(x) {
  if (is.null(x)) {
    return("null")
  }
  as.character(jsonlite::toJSON(x, auto_unbox = is.list(x) || length(x) == 1L, na = "null",
                                digits = I(17)))
}

# A numeric vector as a data frame column that uses NA, not NaN, for missing values.
nan_to_na <- function(df) {
  for (nm in names(df)) {
    if (is.numeric(df[[nm]])) {
      df[[nm]][is.nan(df[[nm]])] <- NA_real_
    }
  }
  df
}

cols_df <- function(cols) {
  if (!length(cols)) {
    return(as_df(data.frame()))
  }
  nan_to_na(columns_to_df(cols))
}

as_posix_ns <- function(ns) {
  as.POSIXct(as.numeric(ns) / 1e9, origin = "1970-01-01", tz = "UTC")
}

# The `space` argument as JSON. Accepts the bare `{name: dimension}` form and the
# `list(params =, conditions =, pairs =, derived =)` form of docs/optimization.md.
space_json <- function(space) {
  if (!is.list(space) || !length(space) || is.null(names(space)) || any(!nzchar(names(space)))) {
    stop("`space` must be a named list of parameter dimensions", call. = FALSE)
  }
  if ("conditions" %in% names(space)) {
    space$conditions <- as.list(space$conditions)
  }
  if ("pairs" %in% names(space)) {
    space$pairs <- lapply(space$pairs, as.list)
  }
  vq_to_json(space)
}

search_options <- function(sampler, n_trials, objective, seed, workers, engine, timeout, cache,
                           min_trades) {
  check_number(n_trials, "n_trials", 1)
  check_number(workers, "workers", 1)
  check_number(seed, "seed")
  if (!is.null(timeout)) {
    check_number(timeout, "timeout", 0)
  }
  compact(list(
    sampler = sampler, n_trials = as.integer(n_trials), objective = objective,
    seed = as.integer(seed), workers = as.integer(workers), engine = engine, timeout = timeout,
    cache = cache, min_trades = if (is.null(min_trades)) NULL else as.integer(min_trades)
  ))
}

run_search <- function(config, space, options, walk_forward, base_dir, data, study, study_path) {
  require_feature("vietquant.research.optimize", "optimize", "the parameter search")
  if (!is.list(config)) {
    stop("`config` must be a named list", call. = FALSE)
  }
  if (!is.null(data)) {
    prepared <- attach_bars(config, data)
    config <- prepared$config
    on.exit(unlink(prepared$path), add = TRUE)
  }
  if (!is.null(study)) {
    check_string(study, "study")
  }
  if (!is.null(study_path) && is.null(study)) {
    stop("`study_path` needs a `study` name", call. = FALSE)
  }
  py_r(vq_try(bridge$search_optimize(
    vq_to_json(config), space_json(space), vq_to_json(options),
    if (is.null(base_dir)) NULL else normalizePath(base_dir), study,
    if (is.null(study_path)) NULL else path.expand(study_path),
    if (is.null(walk_forward)) NULL else vq_to_json(walk_forward)
  )))
}

#' Search strategy parameters
#'
#' Runs `vietquant.research.optimize.optimize` over a lab backtest config: the
#' sampler proposes parameter sets from `space`, every set is backtested and
#' the best by `objective` wins. A bare parameter name sets
#' `strategy.params.<name>`; a dotted name such as `"costs.commission_bps"`
#' sets that path of the config (so `execution` and `exits` keys can be
#' searched too). `data` cannot be a search dimension. This is not the
#' portfolio optimiser: for weights see [vq_optimize()].
#'
#' With a `study`, every trial is recorded so that the deflated Sharpe ratio
#' and the probability of backtest overfitting count all configurations tried.
#'
#' @param config A lab backtest config (named list, as for [vq_backtest()]).
#' @param space Named list of dimensions: `list(type = "int", low = , high = ,
#'   step = , log = )`, `list(type = "float", ...)`, or a vector of choices
#'   (wrap a single choice in `I()`). The form
#'   `list(params = <dimensions>, conditions = "fast < slow", pairs =
#'   list(list("fast", "<", "slow")), derived = list(exit = "fast * 2"))` adds
#'   constraints and tied parameters.
#' @param sampler `"grid"`, `"random"`, `"lhs"`, `"halving"`, `"hyperband"`,
#'   `"tpe"`, `"gp"`, `"genetic"` or `"cmaes"`, or a named list such as
#'   `list(name = "tpe", n_startup = 10)`.
#' @param n_trials Number of evaluations.
#' @param objective A metric of the backtest summary (`"sharpe"`, `"calmar"`,
#'   ...; `"-name"` flips direction) or a loss name; `NULL` uses the Python
#'   default.
#' @param seed Integer seed; every sampler is seeded.
#' @param workers Parallel workers (results equal the serial run).
#' @param engine `NULL`, `"thread"` or `"process"` for `workers > 1`.
#' @param timeout Seconds after which no new evaluation starts.
#' @param cache `TRUE` (memory) or a path (JSON lines file) to reuse results.
#' @param min_trades Minimum trades for a usable result.
#' @param study,study_path Name (and database path) of a study that records
#'   every trial; `NULL` records nothing.
#' @param base_dir Directory for relative paths in `config`.
#' @param data Optional bars data frame, as for [vq_backtest()].
#' @return An object of class `vq_search`: a list with `best_params`,
#'   `best_score`, `best_metrics`, `trials` (data frame: `trial` (numbered from 0), `budget`,
#'   `score`, `cached`, one column per parameter, `m_sharpe`, ...), `summary`
#'   (counts such as `n_trials`, `n_invalid`, `n_recorded`, `timed_out`) and,
#'   with a study, `study`.
#' @examples
#' \dontrun{
#' cfg <- list(
#'   data = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 300, seed = 5)),
#'   strategy = list(name = "sma_crossover", params = list(fast = 5, slow = 20)),
#'   exits = list(stop_loss_pct = "0.05")
#' )
#' space <- list(params = list(fast = list(type = "int", low = 3, high = 15),
#'                             slow = list(type = "int", low = 16, high = 60)),
#'               pairs = list(list("fast", "<", "slow")))
#' res <- vq_search_optimize(cfg, space, sampler = "tpe", n_trials = 20, seed = 1)
#' res$best_params
#' }
#' @export
vq_search_optimize <- function(config, space, sampler = "random", n_trials = 50,
                               objective = NULL, seed = 0, workers = 1, engine = NULL,
                               timeout = NULL, cache = NULL, min_trades = NULL, study = NULL,
                               study_path = NULL, base_dir = NULL, data = NULL) {
  options <- search_options(sampler, n_trials, objective, seed, workers, engine, timeout, cache,
                            min_trades)
  res <- run_search(config, space, options, NULL, base_dir, data, study, study_path)
  s <- res$summary
  structure(
    c(
      s[c("best_params", "best_score", "best_metrics")],
      list(trials = cols_df(res$trials), summary = s[setdiff(names(s), c(
        "best_params", "best_score", "best_metrics"
      ))], study = res$study)
    ),
    class = "vq_search"
  )
}

#' @export
print.vq_search <- function(x, ...) {
  s <- x$summary
  cat(sprintf("<vq_search> %s sampler, objective %s: %d trials (%d evaluated, %d cached, %d invalid)\n",
              s$sampler, s$objective, s$n_trials, s$n_evaluated, s$n_cached, s$n_invalid))
  cat(sprintf("  best score %s with %s\n", format(x$best_score, digits = 4),
              paste(names(x$best_params), unlist(x$best_params), sep = " = ", collapse = ", ")))
  invisible(x)
}

splitter_spec <- function(kind, train, test, step, purge, embargo, anchored, freq) {
  if (!(is.character(kind) && length(kind) == 1L && kind %in% c("rolling", "expanding", "calendar"))) {
    stop("`kind` must be \"rolling\", \"expanding\" or \"calendar\"", call. = FALSE)
  }
  check_number(train, "train", 1)
  check_number(test, "test", 1)
  common <- list(purge = as.integer(purge), embargo = as.integer(embargo))
  step <- if (is.null(step)) NULL else as.integer(step)
  switch(kind,
    rolling = compact(c(list(kind = kind, train = as.integer(train), test = as.integer(test),
                             step = step), common, list(anchored = isTRUE(anchored)))),
    expanding = compact(c(list(kind = kind, initial = as.integer(train), test = as.integer(test),
                               step = step), common)),
    calendar = compact(c(list(kind = kind, freq = freq, train_periods = as.integer(train),
                              test_periods = as.integer(test), step_periods = step), common,
                         list(anchored = isTRUE(anchored))))
  )
}

#' Walk-forward parameter optimisation
#'
#' Runs `vietquant.research.optimize.walk_forward_optimize`: for each fold the
#' search runs on the train window only, the winner is run over train and test
#' (warm indicators) and only the test-bar returns are kept and stitched into
#' one out-of-sample series. See [vq_search_optimize()] for `config`, `space`
#' and the search arguments.
#'
#' @inheritParams vq_search_optimize
#' @param train,test Window sizes in bars (periods of `freq` for
#'   `kind = "calendar"`). For `kind = "expanding"`, `train` is the initial
#'   window.
#' @param step Bars (or periods) between fold starts; `NULL` uses `test`.
#' @param kind `"rolling"`, `"expanding"` or `"calendar"`.
#' @param purge,embargo Bars trimmed from the train end and skipped before the
#'   test window.
#' @param anchored Keep the train start fixed (rolling and calendar).
#' @param freq `"week"`, `"month"`, `"quarter"` or `"year"`, for
#'   `kind = "calendar"`.
#' @param test_objective Return-based metric used on the test window.
#' @param rank_candidates Also run every distinct candidate on the test window
#'   to compute the selection percentile.
#' @param initial_equity Starting equity of the stitched curve.
#' @return An object of class `vq_walk_forward`: a list with `folds` (data
#'   frame per fold: window bounds, `train_score`, `test_score`, `percentile`
#'   and the chosen parameters), `oos` (data frame `ts`, `returns` of the
#'   stitched out-of-sample series), `oos_equity`, `oos_metrics`,
#'   `selection_percentile` (about 0.5 when selection carries no information),
#'   `stability` (per parameter), `summary` and, with a study, `study`.
#' @examples
#' \dontrun{
#' cfg <- list(
#'   data = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 300, seed = 5)),
#'   strategy = list(name = "sma_crossover", params = list(fast = 5, slow = 20))
#' )
#' space <- list(fast = list(type = "int", low = 3, high = 15),
#'               slow = list(type = "int", low = 16, high = 60))
#' wf <- vq_walk_forward_optimize(cfg, space, train = 160, test = 60,
#'                                sampler = "random", n_trials = 8, seed = 1)
#' wf$oos_metrics$sharpe
#' }
#' @export
vq_walk_forward_optimize <- function(config, space, train, test, step = NULL, kind = "rolling",
                                     purge = 0, embargo = 0, anchored = FALSE, freq = "year",
                                     sampler = "random", n_trials = 50, objective = NULL,
                                     test_objective = NULL, seed = 0, workers = 1,
                                     engine = NULL, timeout = NULL, cache = NULL,
                                     min_trades = NULL, rank_candidates = TRUE,
                                     initial_equity = 1, study = NULL, study_path = NULL,
                                     base_dir = NULL, data = NULL) {
  options <- c(
    search_options(sampler, n_trials, objective, seed, workers, engine, timeout, cache,
                   min_trades),
    compact(list(test_objective = test_objective, rank_candidates = isTRUE(rank_candidates),
                 initial_equity = as.numeric(initial_equity)))
  )
  spec <- splitter_spec(kind, train, test, step, purge, embargo, anchored, freq)
  res <- run_search(config, space, options, spec, base_dir, data, study, study_path)
  s <- res$summary
  oos <- cols_df(res$oos)
  oos <- data.frame(ts = as_posix_ns(oos$ts_ns), returns = oos$returns)
  structure(
    list(
      folds = cols_df(res$folds), oos = as_df(oos), oos_equity = as.numeric(unlist(res$oos_equity)),
      oos_metrics = s$oos_metrics, selection_percentile = s$selection_percentile,
      stability = s$stability,
      summary = s[c("n_trials", "n_recorded", "objective", "sampler")], study = res$study
    ),
    class = "vq_walk_forward"
  )
}

#' @export
print.vq_walk_forward <- function(x, ...) {
  cat(sprintf("<vq_walk_forward> %d folds, %d search trials, %s sampler\n", nrow(x$folds),
              x$summary$n_trials, x$summary$sampler))
  sh <- x$oos_metrics$sharpe
  cat(sprintf("  out-of-sample sharpe %s, selection percentile %s\n",
              if (is.null(sh)) "n/a" else format(sh, digits = 4),
              if (is.null(x$selection_percentile)) "n/a" else format(x$selection_percentile, digits = 3)))
  invisible(x)
}
