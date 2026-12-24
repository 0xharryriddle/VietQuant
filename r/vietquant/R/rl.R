# Reinforcement-learning wrappers: environment catalogue, the experiment runner
# (train an agent, test it out of sample against baselines) and rule-baseline comparison.

#' List the reinforcement-learning environments
#'
#' @return A data frame with one row per registered environment: `id`,
#'   `summary`, `observation_size`, `action_type` (`"discrete"` or `"box"`) and
#'   `n_actions` (number of discrete actions, or the dimension of a continuous
#'   action).
#' @examples
#' \dontrun{
#' vq_rl_envs()
#' }
#' @export
vq_rl_envs <- function() {
  require_feature("vietquant.rl", "make", "vq_rl_envs()")
  columns_to_df(py_r(vq_try(bridge$rl_envs())))
}

#' Train and test a reinforcement-learning agent from one config
#'
#' Runs `vietquant rl run`: builds the environment, trains the agent and
#' evaluates it out of sample against rule baselines on identical episode
#' seeds. The config is a named list with the same keys as the JSON config
#' file (`env`, `split`, `wrappers`, `agent`, `train`, `evaluate`); see
#' [vq_to_json()] for how R values map to JSON. Results are simulations and
#' not evidence of tradable performance.
#'
#' @param config Named list.
#' @param base_dir Directory against which relative paths in the config are
#'   resolved. `NULL` uses the working directory.
#' @return An object of class `vq_rl_experiment`: a list with `summary`
#'   (nested list, including `warnings`), `tables` (named list of data frames:
#'   `learning_curve`, `evaluation`, `comparison`, `test_rollout`,
#'   `action_distribution`), `payload` (dashboard payload as nested lists) and
#'   `agent` (the trained agent as a JSON-ready nested list). The `comparison`
#'   table counts `distinct_episodes`; its intervals and p-values are `NA` as
#'   described in [vq_rl_compare()], and `summary$warnings` says why. Methods:
#'   `print`, `plot`, `ggplot2::autoplot`; pass it to [vq_dashboard()] for the
#'   HTML report.
#' @section Errors:
#' Invalid configs raise a condition of class `vq_config_error`.
#' @examples
#' \dontrun{
#' ex <- vq_rl_experiment(list(
#'   env = list(id = "vietquant/Execution-v0", config = list(quantity = 20, horizon_s = 5)),
#'   agent = list(name = "reinforce"),
#'   train = list(episodes = 200, eval_every = 50, eval_episodes = 5),
#'   evaluate = list(episodes = 20)
#' ))
#' ex
#' plot(ex, "comparison")
#' vq_dashboard(ex, "rl.html")
#' }
#' @export
vq_rl_experiment <- function(config, base_dir = NULL) {
  require_feature("vietquant.rl.experiment", "run_rl_experiment", "vq_rl_experiment()")
  if (!is.list(config)) {
    stop("`config` must be a named list", call. = FALSE)
  }
  exp <- vq_try(bridge$rl_experiment(
    vq_to_json(config), if (is.null(base_dir)) NULL else normalizePath(base_dir)
  ))
  tabs <- py_r(bridge$rl_tables(exp))
  structure(
    list(
      summary = py_r(exp$summary),
      tables = lapply(tabs, table_to_df),
      payload = py_r(exp$payload),
      agent = jsonlite::fromJSON(py_r(bridge$rl_agent_json(exp)),
                                 simplifyVector = FALSE)
    ),
    class = "vq_rl_experiment", py = exp
  )
}

#' @export
print.vq_rl_experiment <- function(x, ...) {
  s <- x$summary
  cat("<vq_rl_experiment> ", s$env$id, "\n", sep = "")
  cat(sprintf("  agent %s, %s training episodes, seed %s\n", s$agent$name,
              s$agent$episodes_done, s$seed))
  cmp <- x$tables$comparison
  if (!is.null(cmp) && nrow(cmp)) {
    cat(sprintf("  test comparison (%s episodes; mean return [95%% CI], distinct episodes):\n",
                s$test$episodes))
    for (i in seq_len(nrow(cmp))) {
      cat(sprintf("    %-20s %s [%s, %s], %d distinct%s\n", cmp$policy[i],
                  fmt_num(cmp$mean_return[i], 4), fmt_num(cmp$ci_low[i], 4),
                  fmt_num(cmp$ci_high[i], 4), cmp$distinct_episodes[i],
                  if (isTRUE(cmp$agent_beats[i])) "  (agent beats it)" else ""))
    }
    rl_identical_note(cmp)
  }
  invisible(x)
}

# Says why policies whose episodes all replayed one path have no interval or p-value.
rl_identical_note <- function(cmp) {
  same <- cmp[["policy"]][cmp[["distinct_episodes"]] == 1]
  if (length(same)) {
    cat("  no interval for ", paste(same, collapse = ", "), ": every episode replayed the same ",
        "path (1 distinct episode), so there is no spread to resample, and no p-value between ",
        "two such policies\n", sep = "")
  }
}

rl_comparison_table <- function(x) {
  cmp <- x$tables$comparison
  if (is.null(cmp)) {
    stop("this experiment has no comparison table", call. = FALSE)
  }
  cmp
}

#' Plot a reinforcement-learning experiment
#'
#' `which = "learning_curve"` draws the smoothed training reward with the
#' validation return (and its interval) at each evaluation;
#' `which = "comparison"` draws the mean test return of the agent and the
#' baselines with their bootstrap intervals. `autoplot()` (needs ggplot2) draws
#' the same as a `ggplot`.
#'
#' @param x,object A `vq_rl_experiment`.
#' @param which `"learning_curve"` or `"comparison"`.
#' @param ... Passed to the base plot.
#' @return `plot()` returns `x` invisibly; `autoplot()` a `ggplot`.
#' @examples
#' \dontrun{
#' ex <- vq_rl_experiment(list(
#'   env = list(id = "vietquant/Execution-v0", config = list(quantity = 20, horizon_s = 5)),
#'   agent = list(name = "reinforce"),
#'   train = list(episodes = 40, eval_every = 20, eval_episodes = 3),
#'   evaluate = list(episodes = 6, n_boot = 100)
#' ))
#' plot(ex)
#' plot(ex, "comparison")
#' }
#' @name plot.vq_rl_experiment
#' @export
plot.vq_rl_experiment <- function(x, which = c("learning_curve", "comparison"), ...) {
  which <- match.arg(which)
  if (which == "learning_curve") {
    lc <- x$tables$learning_curve
    if (is.null(lc)) {
      stop("this experiment has no learning curve", call. = FALSE)
    }
    ok <- !is.na(lc$valid_return)
    yl <- range(c(lc$reward_smoothed, lc$valid_ci_low[ok], lc$valid_ci_high[ok]), na.rm = TRUE)
    graphics::plot(lc$episode, lc$reward_smoothed, type = "l", ylim = yl, xlab = "Episode",
                   ylab = "Return", main = paste(x$summary$env$id, "learning curve"), ...)
    if (any(ok)) {
      graphics::segments(lc$episode[ok], lc$valid_ci_low[ok], lc$episode[ok], lc$valid_ci_high[ok],
                         col = "#d6604d")
      graphics::points(lc$episode[ok], lc$valid_return[ok], pch = 19, col = "#d6604d")
    }
    graphics::legend("bottomright", c("training (smoothed)", "validation"),
                     lty = c(1, NA), pch = c(NA, 19), col = c("black", "#d6604d"), bty = "n",
                     cex = 0.8)
  } else {
    cmp <- rl_comparison_table(x)
    mids <- graphics::barplot(cmp$mean_return, names.arg = cmp$policy, ylab = "Mean test return",
                              ylim = range(c(0, cmp$mean_return, cmp$ci_low, cmp$ci_high),
                                           na.rm = TRUE),
                              col = ifelse(cmp$policy == "agent", "#2e7d32", "#9e9e9e"),
                              main = paste(x$summary$env$id, "test comparison"), ...)
    graphics::arrows(mids, cmp$ci_low, mids, cmp$ci_high, angle = 90, code = 3, length = 0.05)
  }
  invisible(x)
}

#' @rdname plot.vq_rl_experiment
#' @exportS3Method ggplot2::autoplot
autoplot.vq_rl_experiment <- function(object, which = c("learning_curve", "comparison"), ...) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("autoplot() needs the 'ggplot2' package", call. = FALSE)
  }
  which <- match.arg(which)
  if (which == "learning_curve") {
    lc <- object$tables$learning_curve
    if (is.null(lc)) {
      stop("this experiment has no learning curve", call. = FALSE)
    }
    lc <- as.data.frame(lc)
    p <- ggplot2::ggplot(lc, ggplot2::aes(x = .data$episode)) +
      ggplot2::geom_line(ggplot2::aes(y = .data$reward_smoothed))
    val <- lc[!is.na(lc$valid_return), , drop = FALSE]
    if (nrow(val)) {
      p <- p +
        ggplot2::geom_pointrange(
          data = val,
          ggplot2::aes(y = .data$valid_return, ymin = .data$valid_ci_low,
                       ymax = .data$valid_ci_high),
          colour = "#d6604d"
        )
    }
    p + ggplot2::labs(x = "Episode", y = "Return",
                      title = paste(object$summary$env$id, "learning curve"))
  } else {
    cmp <- as.data.frame(rl_comparison_table(object))
    cmp$policy <- factor(cmp$policy, levels = cmp$policy)
    ggplot2::ggplot(cmp, ggplot2::aes(x = .data$policy, y = .data$mean_return,
                                      fill = .data$policy == "agent")) +
      ggplot2::geom_col(show.legend = FALSE) +
      ggplot2::geom_errorbar(ggplot2::aes(ymin = .data$ci_low, ymax = .data$ci_high), width = 0.3) +
      ggplot2::scale_fill_manual(values = c(`TRUE` = "#2e7d32", `FALSE` = "#9e9e9e")) +
      ggplot2::labs(x = NULL, y = "Mean test return",
                    title = paste(object$summary$env$id, "test comparison"))
  }
}

#' Compare rule-based baselines in an RL environment
#'
#' Runs rule baselines (for example buy-and-hold, TWAP or Avellaneda-Stoikov)
#' on the same episode seeds and tests each against the first one with a paired
#' bootstrap. No agent is trained; use [vq_rl_experiment()] for that. Results
#' are simulations and not evidence of tradable performance.
#'
#' @param env_id Environment id, see [vq_rl_envs()].
#' @param config Named list of environment options (as for `rl.make`); an empty
#'   list uses the defaults (synthetic data).
#' @param policies Character vector of baseline names valid for the environment;
#'   the first is the reference of the paired tests. `NULL` uses the
#'   environment's default baselines.
#' @param episodes Number of episodes per policy (at least 2).
#' @param seed Integer seed of the first episode.
#' @return A data frame of class `vq_rl_comparison` with one row per policy:
#'   `policy`, `episodes`, `distinct_episodes` (the number of different paths
#'   among the episodes), `mean_return`, `std_return`, `ci_low`, `ci_high`,
#'   `mean_steps` and the paired difference to the first policy (`diff_mean`,
#'   `diff_ci_low`, `diff_ci_high`, `diff_pvalue`; `NA` on the reference row).
#'   A policy whose episodes all replayed one path (`distinct_episodes` 1, for
#'   example a fixed data window without `random_start`) has `NA` for `ci_low`
#'   and `ci_high`, and the difference of two such policies has no interval or
#'   p-value: one path seen many times is not a sample. `print` says so.
#' @examples
#' \dontrun{
#' vq_rl_compare("vietquant/Trading-v0", list(episode_length = 60),
#'               c("buy_and_hold", "flat", "random"), episodes = 10)
#' }
#' @export
vq_rl_compare <- function(env_id, config = list(), policies = NULL, episodes = 20, seed = 0) {
  require_feature("vietquant.rl.experiment", "available_baselines", "vq_rl_compare()")
  if (!is.character(env_id) || length(env_id) != 1L || is.na(env_id)) {
    stop("`env_id` must be a single string", call. = FALSE)
  }
  if (!is.list(config)) {
    stop("`config` must be a named list", call. = FALSE)
  }
  if (!is.null(policies) && (!is.character(policies) || !length(policies) || anyNA(policies))) {
    stop("`policies` must be NULL or a character vector of baseline names", call. = FALSE)
  }
  check_number(episodes, "episodes", 2)
  check_number(seed, "seed")
  out <- table_to_df(vq_try(bridge$rl_compare(
    env_id, vq_to_json(config), if (is.null(policies)) NULL else as.list(policies),
    as.integer(episodes), as.integer(seed)
  )))
  class(out) <- c("vq_rl_comparison", class(out))
  out
}

#' @export
print.vq_rl_comparison <- function(x, ...) {
  NextMethod()
  rl_identical_note(x)
  invisible(x)
}

#' List the reinforcement-learning agents
#'
#' @return A data frame with one row per known agent: `name`, `family`
#'   (`"core"`, `"extra"`, `"sb3"` or `"torch"`) and `installed` (`FALSE` when
#'   the optional package the agent needs is missing).
#' @examples
#' \dontrun{
#' vq_rl_agents()
#' }
#' @export
vq_rl_agents <- function() {
  require_feature("vietquant.rl.agents", "agent_names", "vq_rl_agents()")
  columns_to_df(py_r(vq_try(bridge$rl_agents())))
}

# Named list of Python columns as a list of data frames.
rl_columns_list <- function(cols) lapply(cols, columns_to_df)

rl_check_config <- function(config) {
  if (!is.list(config)) {
    stop("`config` must be a named list", call. = FALSE)
  }
}

#' Walk-forward evaluation of an RL agent
#'
#' Retrains the agent on rolling windows of bars and tests it on the following
#' out-of-sample window (`vietquant rl walk-forward`), next to rule baselines.
#' The config is a named list with the keys of the JSON config (`env`, `data`,
#' `symbols`, `agent`, `walk_forward`, optional `title`); see [vq_to_json()].
#' Results are simulations and not evidence of tradable performance.
#'
#' @param config Named list.
#' @param base_dir Directory against which relative paths in the config are
#'   resolved. `NULL` uses the working directory.
#' @return An object of class `vq_rl_walk_forward`: a list with `folds` (data
#'   frame, one row per fold and policy with the fold bounds and return, Sharpe,
#'   drawdown, turnover and cost metrics), `comparison` (one row per policy:
#'   mean fold return, stitched metrics and the paired difference to the first
#'   policy), and `stitched` (data frame: `ts` and the out-of-sample equity of
#'   each policy compounded over the folds, starting at 1). Methods: `print`,
#'   `plot`, `ggplot2::autoplot`.
#' @section Errors:
#' Invalid configs raise a condition of class `vq_config_error`.
#' @examples
#' \dontrun{
#' cfg <- list(
#'   env = list(id = "vietquant/Trading-v0",
#'              config = list(symbol = "SYN", features = list("returns:1"), episode_length = 60)),
#'   data = list(synthetic = list(symbols = list("SYN"), periods = 700, seed = 5)),
#'   symbols = list("SYN"),
#'   agent = list(name = "linear_q"),
#'   walk_forward = list(train_bars = 300, test_bars = 100, episodes = 20)
#' )
#' wf <- vq_rl_walk_forward(cfg)
#' wf
#' plot(wf)
#' }
#' @export
vq_rl_walk_forward <- function(config, base_dir = NULL) {
  require_feature("vietquant.rl.validation", "run_walk_forward", "vq_rl_walk_forward()")
  rl_check_config(config)
  res <- py_r(vq_try(bridge$rl_walk_forward(
    vq_to_json(config), if (is.null(base_dir)) NULL else normalizePath(base_dir)
  )))
  ts <- sub("(Z|[+-]00:?00)$", "", unlist(res$stitched_ts))
  stitched <- data.frame(
    ts = as.POSIXct(ts, format = "%Y-%m-%dT%H:%M:%S", tz = "UTC"),
    lapply(res$stitched, function(v) as.numeric(unlist(v))),
    check.names = FALSE
  )
  structure(
    list(
      folds = columns_to_df(res$folds),
      comparison = columns_to_df(res$comparison),
      stitched = as_df(stitched)
    ),
    class = "vq_rl_walk_forward"
  )
}

#' @export
print.vq_rl_walk_forward <- function(x, ...) {
  f <- x$folds
  cat("<vq_rl_walk_forward> ", length(unique(f$fold)), " folds, ",
      length(unique(f$policy)), " policies\n", sep = "")
  cmp <- x$comparison
  cat("  policy               mean fold return  stitched return  stitched Sharpe\n")
  for (i in seq_len(nrow(cmp))) {
    cat(sprintf("  %-20s %16s  %15s  %15s\n", cmp$policy[i], fmt_num(cmp$mean_fold_return[i], 4),
                fmt_num(cmp$stitched_return[i], 4), fmt_num(cmp$stitched_sharpe[i], 2)))
  }
  invisible(x)
}

#' Plot a walk-forward RL evaluation
#'
#' `which = "equity"` draws the stitched out-of-sample equity of each policy;
#' `which = "folds"` draws the mean return per fold of each policy.
#' `autoplot()` (needs ggplot2) draws the same as a `ggplot`.
#'
#' @param x,object A `vq_rl_walk_forward`.
#' @param which `"equity"` or `"folds"`.
#' @param ... Passed to the base plot.
#' @return `plot()` returns `x` invisibly; `autoplot()` a `ggplot`.
#' @name plot.vq_rl_walk_forward
#' @export
plot.vq_rl_walk_forward <- function(x, which = c("equity", "folds"), ...) {
  which <- match.arg(which)
  cols <- grDevices::hcl.colors(max(3L, length(unique(x$folds$policy))), "Dark 3")
  if (which == "equity") {
    s <- x$stitched
    pols <- setdiff(names(s), "ts")
    graphics::matplot(s$ts, as.matrix(s[pols]), type = "l", lty = 1, col = cols, xlab = "",
                      ylab = "Out-of-sample equity (start = 1)",
                      main = "Walk-forward stitched equity", ...)
    graphics::legend("topleft", pols, lty = 1, col = cols[seq_along(pols)], bty = "n", cex = 0.8)
  } else {
    f <- x$folds
    m <- tapply(f$episode_return, list(f$policy, f$fold), mean)
    graphics::barplot(m, beside = TRUE, col = cols[seq_len(nrow(m))], xlab = "Fold",
                      ylab = "Mean test return", main = "Walk-forward folds",
                      legend.text = rownames(m), args.legend = list(bty = "n", cex = 0.8), ...)
  }
  invisible(x)
}

#' @rdname plot.vq_rl_walk_forward
#' @exportS3Method ggplot2::autoplot
autoplot.vq_rl_walk_forward <- function(object, which = c("equity", "folds"), ...) {
  if (!requireNamespace("ggplot2", quietly = TRUE)) {
    stop("autoplot() needs the 'ggplot2' package", call. = FALSE)
  }
  which <- match.arg(which)
  if (which == "equity") {
    s <- object$stitched
    pols <- setdiff(names(s), "ts")
    long <- data.frame(
      ts = rep(s$ts, length(pols)),
      policy = rep(pols, each = nrow(s)),
      equity = unlist(s[pols], use.names = FALSE)
    )
    ggplot2::ggplot(long, ggplot2::aes(x = .data$ts, y = .data$equity, colour = .data$policy)) +
      ggplot2::geom_line() +
      ggplot2::labs(x = NULL, y = "Out-of-sample equity (start = 1)",
                    title = "Walk-forward stitched equity")
  } else {
    f <- as.data.frame(object$folds)
    f$fold <- factor(f$fold)
    ggplot2::ggplot(f, ggplot2::aes(x = .data$fold, y = .data$episode_return,
                                    fill = .data$policy)) +
      ggplot2::geom_col(position = "dodge") +
      ggplot2::labs(x = "Fold", y = "Mean test return", title = "Walk-forward folds")
  }
}

#' Tune an RL agent's hyperparameters
#'
#' Runs `vietquant rl tune`: grid, random, successive-halving or hyperband
#' search over an agent's parameters on one environment, with a
#' multiple-testing report on the winner. The config is a named list with the
#' keys of the JSON config (`env`, `agent`, `space`, `method`, `options`,
#' `seed`, `validation`, optional `title`). Results are simulations and not
#' evidence of tradable performance.
#'
#' @param config Named list.
#' @return An object of class `vq_rl_tune`: a list with `method`, `maximize`,
#'   `n_evaluations`, `n_configs`, `total_budget`, `trials` (data frame: `trial`,
#'   `config`, `bracket`, `rung`, `budget`, `score`, `seconds`, `params` as JSON
#'   text), `best` (list: `trial`, `config`, `budget`, `score`, `params`) and
#'   `selection` (list of selection-bias diagnostics such as `dsr`,
#'   `bootstrap_optimism`, `corrected_score` and `pvalue_bonferroni`).
#'   Methods: `print`.
#' @section Errors:
#' Invalid configs raise a condition of class `vq_config_error`.
#' @examples
#' \dontrun{
#' tn <- vq_rl_tune(list(
#'   env = list(id = "vietquant/Liquidation-v0"),
#'   agent = list(name = "ppo"),
#'   space = list(lr = list(loguniform = list(0.001, 0.1))),
#'   method = "random",
#'   options = list(n_trials = 4, budget = 20),
#'   validation = list(episodes = 10)
#' ))
#' tn
#' }
#' @export
vq_rl_tune <- function(config) {
  require_feature("vietquant.rl.tune", "run_tune", "vq_rl_tune()")
  rl_check_config(config)
  res <- py_r(vq_try(bridge$rl_tune(vq_to_json(config))))
  res$trials <- columns_to_df(res$trials)
  structure(res, class = "vq_rl_tune")
}

#' @export
print.vq_rl_tune <- function(x, ...) {
  cat(sprintf("<vq_rl_tune> %s, %d configs, %d evaluations (total budget %s)\n", x$method,
              x$n_configs, x$n_evaluations, x$total_budget))
  b <- x$best
  cat(sprintf("  best (trial %d, budget %s): score %s\n", b$trial, b$budget, fmt_num(b$score, 4)))
  cat("  params: ", as.character(vq_to_json(b$params)), "\n", sep = "")
  s <- x$selection
  if (!is.null(s$pvalue_bonferroni)) {
    cat(sprintf("  selection: %d configs, Bonferroni p = %s, optimism-corrected score %s\n",
                s$n_configs, fmt_num(s$pvalue_bonferroni, 3), fmt_num(s$corrected_score, 4)))
  }
  invisible(x)
}

#' Train multi-agent RL learners on the simulated market
#'
#' Runs `vietquant rl marl`: independent learners, fictitious self-play, a
#' league or centralised-critic training on the agent-based market. The config
#' is a named list with the keys of the JSON config (`market`, `agents`,
#' `method`, `seed`, `episodes`, `iterations`, `eval_episodes`, `options`).
#' Results are simulations and not evidence of tradable performance.
#'
#' @param config Named list.
#' @return An object of class `vq_rl_marl`: a list with `method`, `summary`
#'   (nested list) and `tables` (named list of data frames, such as `training`,
#'   `evaluation`, `market_quality` and `welfare`). Methods: `print`.
#' @section Errors:
#' Invalid configs raise a condition of class `vq_config_error`.
#' @examples
#' \dontrun{
#' mg <- vq_rl_marl(list(
#'   method = "independent",
#'   market = list(horizon_s = 20),
#'   agents = list(
#'     maker_a = list(role = "market_maker", agent = "q_learning"),
#'     trader = list(role = "trader", agent = "baseline:imbalance")
#'   ),
#'   iterations = 2, episodes = 5, eval_episodes = 2
#' ))
#' mg
#' }
#' @export
vq_rl_marl <- function(config) {
  require_feature("vietquant.rl.marl", "train_marl", "vq_rl_marl()")
  rl_check_config(config)
  res <- py_r(vq_try(bridge$rl_marl(vq_to_json(config))))
  res$tables <- rl_columns_list(res$tables)
  structure(res, class = "vq_rl_marl")
}

#' @export
print.vq_rl_marl <- function(x, ...) {
  cat("<vq_rl_marl> ", x$method, "\n", sep = "")
  ev <- x$tables$evaluation
  if (!is.null(ev) && nrow(ev)) {
    cat("  learned seats (mean return, learned minus policy):\n")
    for (i in seq_len(nrow(ev))) {
      cat(sprintf("    %-12s vs %-18s %s  (%s)\n", ev$seat[i], ev$policy[i],
                  fmt_num(ev$mean_return[i], 4), fmt_num(ev$learned_minus_policy[i], 4)))
    }
  }
  invisible(x)
}
