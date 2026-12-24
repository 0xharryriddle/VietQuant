rl_config <- function(...) {
  utils::modifyList(list(
    env = list(id = "vietquant/Execution-v0", config = list(quantity = 20, horizon_s = 5)),
    agent = list(name = "reinforce"),
    train = list(episodes = 8, eval_every = 4, eval_episodes = 2),
    evaluate = list(episodes = 4, n_boot = 100)
  ), list(...))
}

test_that("vq_rl_envs lists the environments", {
  skip_without("vietquant.rl", "make")
  e <- vq_rl_envs()
  expect_s3_class(e, "data.frame")
  expect_named(e, c("id", "summary", "observation_size", "action_type", "n_actions"))
  expect_true(all(c("vietquant/Trading-v0", "vietquant/Portfolio-v0", "vietquant/Execution-v0",
                    "vietquant/MarketMaking-v0") %in% e$id))
  expect_true(all(e$observation_size > 0 & e$n_actions > 0))
  expect_true(all(e$action_type %in% c("discrete", "box")))
})

test_that("vq_rl_experiment trains, evaluates and renders", {
  skip_without("vietquant.rl.experiment", "run_rl_experiment")
  ex <- vq_rl_experiment(rl_config())
  expect_s3_class(ex, "vq_rl_experiment")
  expect_equal(ex$summary$env$id, "vietquant/Execution-v0")
  expect_equal(ex$summary$agent$name, "reinforce")
  expect_gt(length(ex$summary$warnings), 0L)
  expect_true(all(c("learning_curve", "comparison", "evaluation") %in% names(ex$tables)))
  expect_true(all(vapply(ex$tables, is.data.frame, logical(1))))
  cmp <- ex$tables$comparison
  expect_equal(cmp$policy[1], "agent")
  expect_true(all(c("mean_return", "ci_low", "ci_high") %in% names(cmp)))
  expect_equal(ex$payload$kind, "rl")
  expect_type(ex$agent, "list")
  expect_true(all(c("type", "params", "state") %in% names(ex$agent)))
  expect_output(print(ex), "agent reinforce")
  expect_output(print(ex), "test comparison")
  pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_invisible(plot(ex))
  expect_invisible(plot(ex, "comparison"))
  expect_error(plot(ex, "nope"))
  out <- vq_dashboard(ex, tempfile(fileext = ".html"), open = FALSE)
  expect_true(file.exists(out))
  expect_gt(file.size(out), 1000)
  expect_equal(vq_rl_experiment(rl_config())$tables, ex$tables)
  skip_if_not_installed("ggplot2")
  expect_s3_class(ggplot2::autoplot(ex), "ggplot")
  expect_s3_class(ggplot2::autoplot(ex, "comparison"), "ggplot")
})

test_that("vq_rl_experiment rejects bad configs", {
  skip_without("vietquant.rl.experiment", "run_rl_experiment")
  expect_error(vq_rl_experiment("x"), "named list")
  expect_error(vq_rl_experiment(rl_config(bogus_key = 1)), class = "vq_config_error")
  expect_error(vq_rl_experiment(rl_config(agent = list(name = "nope"))), class = "vq_config_error")
  expect_error(vq_rl_experiment(rl_config(evaluate = list(baselines = list("nope")))),
               class = "vq_config_error")
})

test_that("vq_rl_compare compares rule baselines on shared seeds", {
  skip_without("vietquant.rl.experiment", "available_baselines")
  cmp <- vq_rl_compare("vietquant/Trading-v0", list(episode_length = 30),
                       c("buy_and_hold", "flat", "random"), episodes = 4, seed = 1)
  expect_s3_class(cmp, "data.frame")
  expect_equal(cmp$policy, c("buy_and_hold", "flat", "random"))
  expect_true(is.na(cmp$diff_mean[1]))
  expect_false(anyNA(cmp$diff_mean[-1]))
  expect_equal(cmp, vq_rl_compare("vietquant/Trading-v0", list(episode_length = 30),
                                  c("buy_and_hold", "flat", "random"), episodes = 4, seed = 1))
  dflt <- vq_rl_compare("vietquant/Execution-v0", list(quantity = 20, horizon_s = 5), episodes = 3)
  expect_gte(nrow(dflt), 2L)
  expect_error(vq_rl_compare(1), "env_id")
  expect_error(vq_rl_compare("vietquant/Trading-v0", "x"), "named list")
  expect_error(vq_rl_compare("vietquant/Trading-v0", episodes = 1), "episodes")
  expect_error(vq_rl_compare("vietquant/Trading-v0", policies = 1), "policies")
  expect_error(vq_rl_compare("vietquant/Trading-v0", policies = "twap"), class = "vq_config_error")
  expect_error(vq_rl_compare("vietquant/Trading-v0", policies = c("flat", "flat")),
               class = "vq_config_error")
  expect_error(vq_rl_compare("vietquant/Trading-v0", list(bogus = 1), "flat"), class = "vq_error")
})

test_that("policies that replay one path get no interval, and print says why", {
  skip_without("vietquant.rl.experiment", "available_baselines")
  # without random_start every episode is the same data window: the rule baselines replay it
  cmp <- vq_rl_compare("vietquant/Trading-v0", list(episode_length = 30),
                       c("buy_and_hold", "flat", "random"), episodes = 4, seed = 1)
  expect_equal(cmp$distinct_episodes[1:2], c(1, 1))
  expect_gt(cmp$distinct_episodes[3], 1)
  expect_true(all(is.na(c(cmp$ci_low[1:2], cmp$ci_high[1:2], cmp$diff_pvalue[2]))))
  expect_false(anyNA(c(cmp$ci_low[3], cmp$diff_pvalue[3])))
  expect_output(print(cmp), "no interval for buy_and_hold, flat: every episode replayed")
  expect_output(print(cmp[, 1:7]), "no interval for buy_and_hold, flat")
  moving <- vq_rl_compare("vietquant/Trading-v0", list(episode_length = 30, random_start = TRUE),
                          c("buy_and_hold", "flat", "random"), episodes = 4, seed = 1)
  expect_equal(moving$distinct_episodes, c(4, 4, 4))
  expect_false(any(grepl("no interval", capture.output(print(moving)))))
})

test_that("an experiment whose test episodes replay one path prints and plots without intervals", {
  skip_without("vietquant.rl.experiment", "run_rl_experiment")
  # the synthetic data ends 2023-02-08, so the test period has 31 tradable steps: one window
  ex <- vq_rl_experiment(list(
    env = list(id = "vietquant/Trading-v0",
               config = list(episode_length = 31, random_start = TRUE)),
    split = list(train_end = "2023-01-07T00:00:00Z"),
    agent = list(name = "linear_q"),
    train = list(episodes = 10, eval_every = 5, eval_episodes = 3),
    evaluate = list(episodes = 6, n_boot = 100)
  ))
  cmp <- ex$tables$comparison
  one <- cmp$distinct_episodes == 1
  expect_equal(cmp$policy[!one], "random")  # every deterministic policy replays the window
  expect_true(all(is.na(c(cmp$ci_low[one], cmp$ci_high[one]))))
  out <- capture.output(print(ex))
  expect_match(out, "flat +0\\.0000 \\[NA, NA\\], 1 distinct", all = FALSE)
  expect_match(out, "no interval for agent, buy_and_hold, flat, sma_trend", all = FALSE)
  pdf(NULL)
  on.exit(grDevices::dev.off())
  plot(ex, "comparison")
  expect_gte(graphics::par("usr")[4], max(cmp$mean_return))  # the tallest bar fits
  skip_if_not_installed("ggplot2")
  expect_s3_class(ggplot2::autoplot(ex, "comparison"), "ggplot")
})

test_that("vq_rl_agents lists the agents", {
  skip_without("vietquant.rl.agents", "agent_names")
  a <- vq_rl_agents()
  expect_named(a, c("name", "family", "installed"))
  expect_true(all(c("random", "linear_q", "ppo", "fitted_q", "torch:dqn", "sb3:ppo") %in% a$name))
  expect_true(all(a$family %in% c("core", "extra", "sb3", "torch")))
  expect_type(a$installed, "logical")
  expect_true(all(a$installed[a$family %in% c("core", "extra")]))
})

wf_config <- function(...) {
  utils::modifyList(list(
    env = list(id = "vietquant/Trading-v0",
               config = list(symbol = "SYN", features = list("returns:1", "returns:5"),
                             episode_length = 40, random_start = TRUE)),
    data = list(synthetic = list(symbols = list("SYN"), periods = 600, seed = 5)),
    symbols = list("SYN"),
    agent = list(name = "linear_q", params = list(alpha = 0.05)),
    walk_forward = list(train_bars = 250, test_bars = 100, embargo = 2, episodes = 5, n_boot = 100)
  ), list(...))
}

test_that("vq_rl_walk_forward returns folds, comparison and stitched equity", {
  skip_without("vietquant.rl.validation", "run_walk_forward")
  wf <- vq_rl_walk_forward(wf_config())
  expect_s3_class(wf, "vq_rl_walk_forward")
  expect_true(all(c("fold", "policy", "episode_return") %in% names(wf$folds)))
  expect_true("linear_q" %in% wf$folds$policy)
  expect_true(all(c("policy", "mean_fold_return", "stitched_return") %in% names(wf$comparison)))
  expect_equal(wf$comparison$policy[1], "linear_q")
  expect_s3_class(wf$stitched$ts, "POSIXct")
  expect_true(all(c("linear_q", "buy_and_hold") %in% names(wf$stitched)))
  expect_equal(wf$stitched$linear_q[1], 1)
  expect_false(anyNA(wf$stitched))
  expect_output(print(wf), "vq_rl_walk_forward")
  pdf(NULL)
  on.exit(grDevices::dev.off())
  expect_invisible(plot(wf))
  expect_invisible(plot(wf, "folds"))
  expect_error(plot(wf, "nope"))
  expect_equal(vq_rl_walk_forward(wf_config())$comparison, wf$comparison)
  skip_if_not_installed("ggplot2")
  expect_s3_class(ggplot2::autoplot(wf), "ggplot")
  expect_s3_class(ggplot2::autoplot(wf, "folds"), "ggplot")
})

test_that("vq_rl_walk_forward rejects bad configs", {
  skip_without("vietquant.rl.validation", "run_walk_forward")
  expect_error(vq_rl_walk_forward("x"), "named list")
  expect_error(vq_rl_walk_forward(list(bogus = 1)), class = "vq_config_error")
  expect_error(vq_rl_walk_forward(wf_config(agent = list(name = "nope"))),
               class = "vq_config_error")
})

tune_config <- function(...) {
  utils::modifyList(list(
    env = list(id = "vietquant/Liquidation-v0"),
    agent = list(name = "ppo"),
    space = list(lr = list(loguniform = list(0.001, 0.1)), clip = list(choice = list(0.1, 0.2))),
    method = "random",
    options = list(n_trials = 3, budget = 10),
    seed = 0,
    validation = list(episodes = 6, n_boot = 100)
  ), list(...))
}

test_that("vq_rl_tune searches and reports selection bias", {
  skip_without("vietquant.rl.tune", "run_tune")
  tn <- vq_rl_tune(tune_config())
  expect_s3_class(tn, "vq_rl_tune")
  expect_equal(tn$method, "random")
  expect_s3_class(tn$trials, "data.frame")
  expect_true(all(c("trial", "config", "budget", "score", "params") %in% names(tn$trials)))
  expect_equal(nrow(tn$trials), tn$n_evaluations)
  expect_equal(tn$best$score, max(tn$trials$score))
  expect_true(all(c("lr", "clip") %in% names(tn$best$params)))
  expect_true(all(c("n_configs", "best_score") %in% names(tn$selection)))
  expect_output(print(tn), "vq_rl_tune")
  expect_equal(vq_rl_tune(tune_config())$trials$score, tn$trials$score)
  expect_error(vq_rl_tune("x"), "named list")
  expect_error(vq_rl_tune(list(bogus = 1)), class = "vq_config_error")
  expect_error(vq_rl_tune(tune_config(method = "nope")), class = "vq_config_error")
})

marl_config <- function(...) {
  utils::modifyList(list(
    method = "independent",
    market = list(horizon_s = 20),
    agents = list(
      maker_a = list(role = "market_maker", agent = "q_learning"),
      maker_b = list(role = "market_maker", agent = "q_learning"),
      trader = list(role = "trader", agent = "baseline:imbalance")
    ),
    iterations = 1, episodes = 3, eval_episodes = 2, seed = 1
  ), list(...))
}

test_that("vq_rl_marl trains learners and returns tables", {
  skip_without("vietquant.rl.marl", "train_marl")
  mg <- vq_rl_marl(marl_config())
  expect_s3_class(mg, "vq_rl_marl")
  expect_equal(mg$method, "independent")
  expect_equal(unlist(mg$summary$learners), c("maker_a", "maker_b"))
  expect_true(all(c("training", "evaluation", "market_quality") %in% names(mg$tables)))
  expect_true(all(vapply(mg$tables, is.data.frame, logical(1))))
  expect_true(all(c("seat", "mean_return") %in% names(mg$tables$evaluation)))
  expect_output(print(mg), "vq_rl_marl")
  expect_equal(vq_rl_marl(marl_config())$tables$training, mg$tables$training)
  expect_error(vq_rl_marl("x"), "named list")
  expect_error(vq_rl_marl(list(bogus = 1)), class = "vq_config_error")
  expect_error(vq_rl_marl(marl_config(agents = list(a = list(agent = "nope")))),
               class = "vq_config_error")
})
