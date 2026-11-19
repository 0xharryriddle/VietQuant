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
  columns_to_df(reticulate::py_to_r(vq_try(bridge$rl_envs())))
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
#'   `agent` (the trained agent as a JSON-ready nested list). Methods:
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
  tabs <- reticulate::py_to_r(bridge$rl_tables(exp))
  structure(
    list(
      summary = reticulate::py_to_r(exp$summary),
      tables = lapply(tabs, table_to_df),
      payload = reticulate::py_to_r(exp$payload),
      agent = jsonlite::fromJSON(reticulate::py_to_r(bridge$rl_agent_json(exp)),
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
    cat(sprintf("  test comparison (%s episodes, mean return [95%% CI]):\n", s$test$episodes))
    for (i in seq_len(nrow(cmp))) {
      cat(sprintf("    %-20s %s [%s, %s]%s\n", cmp$policy[i], fmt_num(cmp$mean_return[i], 4),
                  fmt_num(cmp$ci_low[i], 4), fmt_num(cmp$ci_high[i], 4),
                  if (isTRUE(cmp$agent_beats[i])) "  (agent beats it)" else ""))
    }
  }
  invisible(x)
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
                              ylim = range(c(0, cmp$ci_low, cmp$ci_high), na.rm = TRUE),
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
#' @return A data frame with one row per policy: `policy`, `episodes`,
#'   `mean_return`, `std_return`, `ci_low`, `ci_high`, `mean_steps` and the
#'   paired difference to the first policy (`diff_mean`, `diff_ci_low`,
#'   `diff_ci_high`, `diff_pvalue`; `NA` on the reference row).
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
  table_to_df(vq_try(bridge$rl_compare(
    env_id, vq_to_json(config), if (is.null(policies)) NULL else as.list(policies),
    as.integer(episodes), as.integer(seed)
  )))
}
