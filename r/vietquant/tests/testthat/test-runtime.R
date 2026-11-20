node_config <- function(strategy = "bar:sma_crossover", periods = 120, ...) {
  list(
    mode = "backtest",
    account = list(currency = "USD", initial_cash = "100000"),
    replay = list(synthetic = list(symbols = c("AAA", "BBB"), periods = periods, seed = 7,
                                   start = "2025-01-01T00:00:00+00:00", interval = "1d",
                                   venue = "SIM")),
    venue = list(type = "sim", commission_bps = "10", sell_tax_bps = "10", slippage_bps = "2"),
    strategies = list(list(name = strategy, params = list(fast = 5, slow = 20, gross = 0.9))),
    ...
  )
}

test_that("vq_node_run returns a summary, fills and an equity curve", {
  skip_without("vietquant.runtime.node", "TradingNode")
  node <- vq_node_run(node_config())
  expect_s3_class(node, "vq_node_run")
  s <- node$summary
  expect_equal(s$mode, "backtest")
  expect_equal(s$events, 240L)
  expect_false(s$killed)
  expect_gt(s$fills, 0L)
  expect_equal(nrow(node$fills), s$fills)
  expect_s3_class(node$fills$ts, "POSIXct")
  expect_type(node$fills$price, "double")
  expect_true(all(node$fills$side %in% c("buy", "sell")))
  expect_true(all(node$fills$instrument %in% c("SIM:AAA", "SIM:BBB")))
  expect_equal(sum(node$fills$fee), as.numeric(s$fees), tolerance = 1e-9)
  expect_equal(nrow(node$equity), 120L)
  expect_equal(node$equity$equity[nrow(node$equity)], as.numeric(s$equity), tolerance = 1e-9)
  expect_true(!is.unsorted(node$equity$ts, strictly = TRUE))
  expect_output(print(node), "vq_node_run")
})

test_that("account identity holds: cash plus position value is equity", {
  skip_without("vietquant.runtime.node", "TradingNode")
  node <- vq_node_run(node_config())
  s <- node$summary
  signed <- ifelse(node$fills$side == "buy", 1, -1) * node$fills$quantity
  qty <- tapply(signed, node$fills$instrument, sum)
  expect_equal(as.numeric(qty[names(s$positions)]), as.numeric(unlist(s$positions)))
  cash <- 100000 + sum(-signed * node$fills$price) - sum(node$fills$fee)
  expect_equal(cash, as.numeric(s$cash), tolerance = 1e-6)
})

test_that("a node backtest is deterministic", {
  skip_without("vietquant.runtime.node", "TradingNode")
  a <- vq_node_run(node_config())
  b <- vq_node_run(node_config())
  expect_equal(a$fills, b$fills)
  expect_equal(a$equity, b$equity)
  expect_equal(a$summary, b$summary)
})

test_that("risk limits and an idle strategy are reflected in the result", {
  skip_without("vietquant.runtime.node", "TradingNode")
  tight <- vq_node_run(node_config(risk = list(max_order_notional = "1")))
  expect_equal(nrow(tight$fills), 0L)
  expect_equal(names(tight$fills),
               c("ts", "client_order_id", "instrument", "side", "price", "quantity", "fee",
                 "liquidity"))
  expect_s3_class(tight$fills$ts, "POSIXct")
  expect_equal(as.numeric(tight$summary$equity), 100000)
})

test_that("node configs cannot start paper or live sessions from R", {
  skip_without("vietquant.runtime.node", "TradingNode")
  implicit <- node_config(periods = 30)
  implicit$mode <- NULL
  expect_equal(vq_node_run(implicit)$summary$mode, "backtest")
  paper <- node_config(periods = 30)
  paper$mode <- "paper"
  expect_equal(vq_node_run(paper)$summary$mode, "backtest")
  live_flag <- node_config(periods = 30)
  live_flag$i_understand_this_sends_real_orders <- TRUE
  expect_error(vq_node_run(live_flag), "i_understand_this_sends_real_orders", class = "vq_error")
})

test_that("invalid node configs are mapped to vq_error", {
  skip_without("vietquant.runtime.node", "TradingNode")
  expect_error(vq_node_run(list(foo = 1)), "unknown keys", class = "vq_error")
  expect_error(vq_node_run(node_config(strategy = "bar:nope")), class = "vq_error")
  expect_error(vq_node_run("x"), "named list")
})
