test_that("backtest runs end to end on synthetic data", {
  skip_without_python()
  bt <- vq_backtest(cfg_synth())
  expect_s3_class(bt, "vq_backtest")
  expect_equal(nrow(bt$equity), 80L)
  expect_named(bt$equity, c("ts", "equity", "cash", "benchmark", "gross_exposure",
                            "net_exposure", "returns", "drawdown"))
  expect_s3_class(bt$equity$ts, "POSIXct")
  expect_true(is.na(bt$equity$returns[1]))
  expect_true(all(bt$equity$drawdown <= 0))
  expect_true(all(c("ts", "symbol", "weight") %in% names(bt$weights)))
  expect_true(all(c("fee", "notional") %in% names(bt$fills)))
  expect_true(is.data.frame(bt$orders) && is.data.frame(bt$trades) && is.data.frame(bt$positions))
  expect_equal(bt$summary$strategy$name, "sma_crossover")
  expect_true(is.numeric(bt$summary$performance$sharpe))
  expect_equal(bt$payload$kind, "backtest")
  expect_identical(as.data.frame(bt), as.data.frame(bt$equity))
})

test_that("runs are deterministic for a seed", {
  skip_without_python()
  a <- vq_backtest(cfg_synth())
  b <- vq_backtest(cfg_synth())
  expect_equal(a$equity$equity, b$equity$equity)
})

test_that("single-symbol configs work with a length-one symbols vector", {
  skip_without_python()
  bt <- vq_backtest(cfg_synth(symbols = "AAA", strategy = "buy_and_hold", params = list()))
  expect_equal(unique(bt$weights$symbol), "AAA")
})

test_that("print, summary and plot methods work", {
  skip_without_python()
  bt <- vq_backtest(cfg_synth())
  expect_output(print(bt), "vq_backtest")
  expect_output(print(bt), "Sharpe")
  s <- summary(bt)
  expect_s3_class(s, "summary.vq_backtest")
  expect_true("sharpe" %in% s$performance$metric)
  expect_output(print(s), "Performance")
  pdf(NULL)
  on.exit(dev.off())
  expect_no_error(plot(bt))
})

test_that("autoplot returns ggplot objects for every type", {
  skip_without_python()
  skip_if_not_installed("ggplot2")
  bt <- vq_backtest(cfg_synth())
  for (type in c("equity", "drawdown", "weights", "returns")) {
    p <- ggplot2::autoplot(bt, type)
    expect_s3_class(p, "ggplot")
    expect_no_error(ggplot2::ggplot_build(p))
  }
  expect_error(ggplot2::autoplot(bt, "nope"))
})

test_that("a bars data frame can be backtested", {
  skip_without_python()
  bars <- vq_synthetic_bars(c("AAA", "BBB"), periods = 80, seed = 3)
  bt <- vq_backtest(list(strategy = list(name = "sma_crossover", params = list(fast = 5, slow = 20))),
                    data = bars)
  ref <- vq_backtest(cfg_synth())
  expect_equal(nrow(bt$equity), 80L)
  expect_equal(bt$equity$equity, ref$equity$equity, tolerance = 1e-6)
  expect_error(
    vq_backtest(cfg_synth(), data = bars),
    "not both"
  )
  expect_error(vq_backtest(list(strategy = list(name = "buy_and_hold")), data = 1), "data.frame")
})

test_that("drawdown dates in the summary are epoch milliseconds of equity bars", {
  skip_without_python()
  bt <- vq_backtest(cfg_synth(symbols = "AAA", periods = 100, seed = 7, strategy = "buy_and_hold",
                              params = list()))
  starts <- vapply(bt$summary$drawdowns, function(d) d$start, numeric(1))
  expect_gt(length(starts), 0L)
  # epoch ms of 2019 dates are about 1.55e12; a wrapped 32-bit integer is below 2^31
  expect_true(all((starts / 1000) %in% as.numeric(bt$equity$ts)))
})

test_that("venue multipliers reach the fills and round trips", {
  skip_without_python()
  bt <- vq_backtest(list(
    data = list(synthetic = list(symbols = "VN30F2501", periods = 120, seed = 4)),
    strategy = list(name = "sma_crossover", params = list(fast = 5, slow = 20)),
    market = list(id = "vn.vn30f", rules = "current"),
    account = list(initial_cash = "1000000000")
  ))
  expect_equal(nrow(bt$positions), 0L)  # flat at the end, so round trips explain the equity
  eq <- bt$equity$equity
  expect_equal(sum(bt$trades$pnl), eq[length(eq)] - eq[1])
  # VN30F: 100,000 VND per index point
  expect_equal(bt$fills$notional, bt$fills$price * bt$fills$quantity * 1e5)
})

test_that("a saved and reloaded result says it must be run again", {
  skip_without_python()
  q <- vq_inspect(vq_synthetic_bars("AAA", 30, 1))
  bt <- vq_backtest(cfg_synth(symbols = "AAA"))
  reloaded <- unserialize(serialize(list(q = q, bt = bt), NULL))
  expect_error(vq_dashboard(reloaded$q, tempfile(fileext = ".html"), open = FALSE),
               "no longer holds")
  expect_error(vq_tearsheet(reloaded$bt), "no longer holds")
})

test_that("config errors surface as vq_config_error", {
  skip_without_python()
  err <- expect_error(vq_backtest(list(data = 1, strategy = 2)), class = "vq_config_error")
  expect_match(conditionMessage(err), "data must be an object")
  expect_s3_class(err, "vq_error")
  expect_error(vq_backtest(cfg_synth(strategy = "nope", params = list())), class = "vq_config_error")
  expect_error(vq_backtest("x"), "named list")
})

test_that("book simulation returns frames, trades and metrics", {
  skip_without_python()
  book <- vq_book(seed = 3, duration = 4)
  expect_s3_class(book, "vq_book")
  expect_gt(nrow(book$frames), 10)
  expect_s3_class(book$frames$t, "POSIXct")
  expect_true(all(c("mid", "bid", "ask", "spread") %in% names(book$frames)))
  expect_true(all(book$trades$side %in% c("buy", "sell")))
  expect_true(is.numeric(book$metrics$mean_spread))
  expect_identical(vq_book(seed = 3, duration = 4)$trades$price, book$trades$price)
  expect_output(print(book), "vq_book")
  pdf(NULL)
  on.exit(dev.off())
  expect_no_error(plot(book))
})

test_that("book config errors are mapped", {
  skip_without_python()
  expect_error(vq_book(list(bogus = 1)), class = "vq_config_error")
})

test_that("market-making baselines evaluate", {
  skip_without_python()
  res <- vq_mm_eval(episodes = 1, seed = 0, episode_s = 5)
  expect_equal(nrow(res), 3L)
  expect_true(all(c("policy", "mean_reward") %in% names(res)))
})

test_that("strategies and plugins are listed", {
  skip_without_python()
  expect_true("sma_crossover" %in% vq_strategies()$name)
  expect_type(vq_strategies()$params, "list")
  plugins <- vq_plugins()
  expect_true(all(c("kind", "name", "status") %in% names(plugins)))
})
