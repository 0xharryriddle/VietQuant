# Expressions, Alpha360, factor mining, indicators and candlestick patterns
# (docs/expressions.md, docs/features.md).

#' Evaluate factor expressions
#'
#' Compiles Qlib-style expressions of the safe DSL of `vietquant.features.expr`
#' (for example `"Mean($close, 5) / Mean($close, 20) - 1"`) and evaluates them
#' on bars. Expressions use only data up to each bar, and any negative `Ref`
#' (which reads the future) is rejected unless `label = TRUE`.
#'
#' @param expr A character vector of expressions; give names to name the
#'   output columns. One unnamed expression gives the column `value`.
#' @param data A bars data frame.
#' @param symbols Optional subset of symbols.
#' @param vwap `"typical"` to substitute `(high + low + close) / 3` for
#'   `$vwap`, or `NULL` (an expression that uses `$vwap` then errors).
#' @param label Compile as a label (negative `Ref` allowed); one expression
#'   only.
#' @param engine `"auto"`, `"python"` or `"numpy"`.
#' @return A data frame `symbol`, `ts` and one column per expression
#'   (`NaN` as `NA`). The attribute `"expressions"` is a data frame with each
#'   expression's `canonical` form, `hash`, `lookback` (`NA` when unbounded)
#'   and `lookahead` in bars.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars(c("A", "B", "C", "D", "E", "F"), 200, 7)
#' f <- vq_expr(c(mom = "Mean($close, 5) / Mean($close, 20) - 1",
#'                rank = "CSRank(Std($close, 10) / $close)"), bars)
#' attr(f, "expressions")
#' }
#' @export
vq_expr <- function(expr, data, symbols = NULL, vwap = "typical", label = FALSE,
                    engine = "auto") {
  require_feature("vietquant.features.expr", "compile_expr", "vq_expr()")
  check_bars(data)
  if (!is.character(expr) || !length(expr) || anyNA(expr)) {
    stop("`expr` must be a character vector of expressions", call. = FALSE)
  }
  if (is.null(names(expr))) {
    names(expr) <- if (length(expr) == 1L) "value" else paste0("expr", seq_along(expr))
  }
  if (anyDuplicated(names(expr)) || any(!nzchar(names(expr)))) {
    stop("expression names must be unique and non-empty", call. = FALSE)
  }
  options <- compact(list(vwap = vwap, label = isTRUE(label), engine = engine))
  res <- reticulate::py_to_r(vq_try(bridge$expr_eval(
    df_to_json(data), vq_to_json(as.list(expr)),
    if (is.null(symbols)) NULL else as.list(as.character(symbols)), vq_to_json(options)
  )))
  out <- cols_df(res$table)
  info <- res$info
  attr(out, "expressions") <- as_df(data.frame(
    name = vapply(info, function(i) i$name, character(1)),
    canonical = vapply(info, function(i) i$canonical, character(1)),
    hash = vapply(info, function(i) i$hash, character(1)),
    lookback = vapply(info, function(i) if (is.null(i$lookback)) NA_real_ else as.numeric(i$lookback),
                      numeric(1)),
    lookahead = vapply(info, function(i) as.numeric(i$lookahead), numeric(1)),
    stringsAsFactors = FALSE
  ))
  out
}

#' Alpha360 features
#'
#' The Qlib Alpha360 feature set (`vietquant.features.alpha360`): for each of
#' open, high, low, close, vwap and volume, the last `window` values divided by
#' the current close (volume by the current volume).
#'
#' @param data A bars data frame.
#' @param symbols Optional subset of symbols.
#' @param window Number of past bars per field (the default 60 gives 360
#'   columns).
#' @param vwap `"typical"` (`(high + low + close) / 3`).
#' @param label Add the Alpha360 label column.
#' @param engine `"auto"`, `"python"` or `"numpy"`.
#' @return A wide data frame with `symbol`, `ts` and the feature columns
#'   (`CLOSE59`, ..., `VOLUME0`); `NA` where the window is incomplete.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars(c("A", "B"), 120, 1)
#' dim(vq_alpha360(bars, window = 10))
#' }
#' @export
vq_alpha360 <- function(data, symbols = NULL, window = 60, vwap = "typical", label = FALSE,
                        engine = "auto") {
  require_feature("vietquant.features.alpha360", "alpha360", "vq_alpha360()")
  check_bars(data)
  check_number(window, "window", 1)
  res <- reticulate::py_to_r(vq_try(bridge$alpha360_table(
    df_to_json(data), if (is.null(symbols)) NULL else as.list(as.character(symbols)),
    as.integer(window), check_string(vwap, "vwap"), isTRUE(label), check_string(engine, "engine")
  )))
  cols_df(res)
}

#' Mine factor expressions
#'
#' Runs the budgeted mining loop of `vietquant.research.mining`: a seeded
#' proposer suggests expressions, each is scored cross-sectionally and recorded
#' as a trial of a study, so the deflated Sharpe ratio of the leaderboard
#' accounts for every candidate tried.
#'
#' @param data A bars data frame with several symbols.
#' @param rounds Number of proposal rounds.
#' @param proposer `"grammar_random"` or `"mutate"`.
#' @param seed Integer seed.
#' @param metric Scoring metric, `"rank_ic"` by default.
#' @param horizon Forward-return horizon in bars.
#' @param holdout Fraction of the history, a `POSIXct` time or a bar count kept
#'   out of the search for the final check; `NULL` for none.
#' @param min_names Minimum symbols per date.
#' @param top Leaderboard size.
#' @param depth Maximum expression depth (`"grammar_random"`).
#' @param batch Candidates per round.
#' @param vwap `"typical"` or `NULL`.
#' @param engine `"auto"`, `"python"` or `"numpy"`.
#' @param study,study_path Study name and database file recording the trials.
#'   By default a temporary file is used, so trials are not kept.
#' @return A list with `leaderboard` (data frame `rank`, `expr`, `hash`,
#'   `score`, `ic_mean`, `ic_ir`, `sharpe`, `dsr`, `significant`,
#'   `holdout_ic`, `trial_seq`) and `summary` (`n_recorded`, `n_invalid`,
#'   `n_duplicates`, `n_trials`, `verdict`, `notes`, `train_range`,
#'   `holdout_range`).
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars(LETTERS[1:8], 250, 3)
#' m <- vq_factor_mine(bars, rounds = 2, batch = 4, seed = 1)
#' m$leaderboard$expr
#' }
#' @export
vq_factor_mine <- function(data, rounds = 3, proposer = "grammar_random", seed = 0,
                           metric = "rank_ic", horizon = 1, holdout = NULL, min_names = 5,
                           top = 10, depth = 3, batch = 8, vwap = NULL, engine = "auto",
                           study = "r-factor-mine", study_path = NULL) {
  require_feature("vietquant.research.mining", "mine", "vq_factor_mine()")
  check_bars(data)
  check_string(study, "study")
  if (is.null(study_path)) {
    study_path <- tempfile("vq_study_", fileext = ".db")
    on.exit(unlink(study_path), add = TRUE)
  }
  if (inherits(holdout, c("POSIXt", "Date"))) {
    holdout <- iso_instant(holdout)
  }
  options <- compact(list(
    rounds = as.integer(rounds), proposer = proposer, seed = as.integer(seed), metric = metric,
    horizon = as.integer(horizon), holdout = holdout, min_names = as.integer(min_names),
    top = as.integer(top), depth = as.integer(depth), batch = as.integer(batch), vwap = vwap,
    engine = engine
  ))
  res <- reticulate::py_to_r(vq_try(bridge$factor_mine(
    df_to_json(data), vq_to_json(options), study, path.expand(study_path)
  )))
  s <- res$summary
  s$notes <- as.character(unlist(s$notes))
  list(leaderboard = cols_df(res$leaderboard), summary = s)
}

#' Technical indicator from the `features.ta` library
#'
#' Computes one named indicator of `vietquant.features.ta` (TA-Lib / pandas-ta
#' breadth: `"cci"`, `"williams_r"`, `"supertrend"`, `"ichimoku"`, `"kama"`,
#' `"mfi"`, ...). The value at a bar uses only bars up to it; warm-up bars are
#' `NA`.
#'
#' @param name Indicator name (an error lists the valid names).
#' @param df A bars data frame.
#' @param symbol Symbol to compute (optional when `df` has one symbol).
#' @param ... Indicator parameters, such as `window = 20`. The price series
#'   (`high`, `low`, `close`, `volume`) are taken from `df`.
#' @return A data frame with `ts`, `symbol` and the output column named after the
#'   indicator. Indicators with several outputs (for example `"aroon"` or
#'   `"supertrend"`) give `<name>_1`, `<name>_2`, ... in the order of the
#'   Python function's return tuple.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 120, 1)
#' tail(vq_ta("cci", bars, window = 20))
#' }
#' @export
vq_ta <- function(name, df, symbol = NULL, ...) {
  require_feature("vietquant.features.ta", "cci", "vq_ta()")
  check_bars(df)
  sb <- symbol_bars(df, symbol)
  res <- reticulate::py_to_r(vq_try(bridge$indicator(
    check_string(name, "name"), df_to_json(sb$data), NULL, obj_json(compact(list(...)))
  )))
  cols_df(res)
}

#' Candlestick patterns
#'
#' Detects the TA-Lib style candlestick patterns of `vietquant.features.patterns`
#' (doji, hammer, engulfing, morning star, three white soldiers, ...). Each
#' pattern is `100` (bullish), `-100` (bearish) or `0` per bar; a bar's value
#' uses only that bar and earlier ones.
#'
#' @param df A bars data frame; candles must be consistent
#'   (`low <= open, close <= high`).
#' @param symbol Symbol to scan (optional when `df` has one symbol).
#' @param names Pattern names, such as `"doji"`, `"engulfing"`, `"hammer"`;
#'   `NULL` scans every registered pattern (an unknown name errors and lists
#'   the valid ones).
#' @return A data frame with `ts`, `symbol` and one integer column per pattern.
#' @examples
#' \dontrun{
#' bars <- vq_synthetic_bars("AAA", 300, 1)
#' p <- vq_patterns(bars, names = c("doji", "engulfing"))
#' colSums(p[, -1] != 0)
#' }
#' @export
vq_patterns <- function(df, symbol = NULL, names = NULL) {
  require_feature("vietquant.features.patterns", "detect_all", "vq_patterns()")
  check_bars(df)
  sb <- symbol_bars(df, symbol)
  res <- reticulate::py_to_r(vq_try(bridge$patterns(
    df_to_json(sb$data), NULL, if (is.null(names)) NULL else as.list(as.character(names))
  )))
  cols_df(res)
}
