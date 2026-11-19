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
