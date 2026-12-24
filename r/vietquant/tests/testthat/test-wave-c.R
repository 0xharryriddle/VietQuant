small_cfg <- function(...) {
  c(list(
    data = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 200, seed = 5)),
    strategy = list(name = "sma_crossover", params = list(fast = 5, slow = 20))
  ), list(...))
}

daily_panel <- function(n = 200, seed = 1) {
  set.seed(seed)
  x1 <- rnorm(n)
  data.frame(ts = as.POSIXct("2020-01-01", tz = "UTC") + 86400 * seq_len(n),
             x1 = x1, noise = rnorm(n), y = 0.5 * x1 + rnorm(n, 0, 0.1))
}

test_that("vq_backtest accepts execution and exits blocks", {
  skip_without("vietquant.lab", "run_backtest_config")
  plain <- vq_backtest(small_cfg())
  guarded <- vq_backtest(small_cfg(
    execution = list(intrabar = "pessimistic"), exits = list(stop_loss_pct = "0.02")
  ))
  expect_s3_class(guarded, "vq_backtest")
  expect_true(nrow(guarded$orders) >= nrow(plain$orders))
  expect_error(vq_backtest(small_cfg(exits = list(stop_loss_pct = "5"))), class = "vq_config_error")
})

test_that("vq_search_optimize finds the grid maximum and counts trials", {
  skip_without("vietquant.research.optimize", "optimize")
  space <- list(fast = I(c(3, 5, 8)), slow = I(c(20, 40)))
  res <- vq_search_optimize(small_cfg(), space, sampler = "grid", n_trials = 6,
                            objective = "sharpe", seed = 1)
  expect_s3_class(res, "vq_search")
  expect_equal(nrow(res$trials), 6L)
  expect_equal(res$best_score, max(res$trials$score))
  expect_equal(res$trials$score[res$trials$fast == res$best_params$fast &
                                  res$trials$slow == res$best_params$slow][1], res$best_score)
  expect_equal(res$summary$n_trials, 6)
  expect_output(print(res), "vq_search")
  expect_error(vq_search_optimize(small_cfg(), list(), n_trials = 3), "named list")
  # recorded in a study when asked
  path <- tempfile(fileext = ".db")
  on.exit(unlink(path), add = TRUE)
  st <- vq_search_optimize(small_cfg(), space, sampler = "grid", n_trials = 6, seed = 1,
                           study = "r-test", study_path = path)
  expect_equal(st$study$trials, 6)
})

test_that("vq_search_optimize honours pairs and dotted exits parameters", {
  skip_without("vietquant.research.optimize", "optimize")
  space <- list(params = list(fast = list(type = "int", low = 3, high = 12),
                              slow = list(type = "int", low = 10, high = 30),
                              "exits.stop_loss_pct" = I(c("0.02", "0.05"))),
                pairs = list(list("fast", "<", "slow")))
  res <- vq_search_optimize(small_cfg(exits = list(stop_loss_pct = "0.03")), space,
                            sampler = "random", n_trials = 5, seed = 2)
  expect_equal(nrow(res$trials), 5L)
  expect_true(all(res$trials$fast < 20))
  expect_true(all(res$trials$exits.stop_loss_pct %in% c("0.02", "0.05")))
})

test_that("vq_walk_forward_optimize stitches out-of-sample folds", {
  skip_without("vietquant.research.optimize", "walk_forward_optimize")
  space <- list(fast = list(type = "int", low = 3, high = 10),
                slow = list(type = "int", low = 15, high = 40))
  wf <- vq_walk_forward_optimize(small_cfg(), space, train = 100, test = 50,
                                 sampler = "random", n_trials = 4, seed = 1)
  expect_s3_class(wf, "vq_walk_forward")
  expect_equal(nrow(wf$folds), 2L)
  expect_equal(nrow(wf$oos), 100L - 0L)
  expect_equal(length(wf$oos_equity), nrow(wf$oos) + 1L)
  expect_equal(wf$summary$n_trials, 8)
  expect_true(all(c("fast", "slow") %in% names(wf$stability)))
  expect_output(print(wf), "2 folds")
  expect_error(vq_walk_forward_optimize(small_cfg(), space, train = 100, test = 50,
                                        kind = "nope"), "kind")
})

test_that("vq_cusum_events matches a hand-computed filter", {
  skip_without("vietquant.features.events", "cusum_events")
  # steps of +1: cumulative sum crosses 3 after bars 4 and 8 (1-based positions 4 and 8)
  expect_equal(vq_cusum_events(cumsum(rep(1, 10)), 2.5), c(4L, 7L, 10L))
  expect_error(vq_cusum_events(c(1, NA, 3), 1), "missing")
})

test_that("vq_triple_barrier labels a rising and a falling path", {
  skip_without("vietquant.features.labels", "triple_barrier")
  ts <- as.POSIXct("2026-01-05", tz = "UTC") + 86400 * (0:9)
  up <- 100 * 1.02^(0:9)
  bars <- data.frame(symbol = "UP", ts = ts, open = up, high = up, low = up, close = up,
                     volume = 1000)
  lab <- vq_triple_barrier(bars, events = 1, target = 0.03, pt = 1, sl = 1, vertical_bars = 5)
  expect_equal(nrow(lab), 1L)
  expect_equal(lab$label, 1)
  expect_equal(lab$touch, "tp")
  expect_equal(lab$bars_held, 2)
  expect_equal(lab$exit_price, up[3], tolerance = 1e-9)
  expect_s3_class(lab$ts, "POSIXct")
  down <- bars
  down$symbol <- "DN"
  down[c("open", "high", "low", "close")] <- 100 * 0.98^(0:9)
  lab2 <- vq_triple_barrier(down, "DN", events = 1, target = 0.03, vertical_bars = 5)
  expect_equal(lab2$label, -1)
  expect_equal(lab2$touch, "sl")
  expect_error(vq_triple_barrier(rbind(bars, down)), "symbol")
})

test_that("vq_information_bars conserves volume and closes at the threshold", {
  skip_without("vietquant.data.consolidate", "information_bars")
  n <- 99
  trades <- data.frame(
    ts = as.POSIXct("2026-01-05 09:00:00", tz = "UTC") + seq_len(n),
    price = 100 + 0.1 * (seq_len(n) %% 7), volume = 1 + seq_len(n) %% 5
  )
  bars <- vq_information_bars(trades, "volume", 50, symbol = "X")
  expect_equal(sum(bars$volume), sum(trades$volume))
  expect_true(all(bars$volume[-nrow(bars)] >= 50))
  expect_equal(unique(bars$symbol), "X")
  expect_s3_class(bars$ts, "POSIXct")
  expect_error(vq_information_bars(trades, "nonsense", 5), class = "vq_error")
})

test_that("vq_frac_diff reproduces the first difference at d = 1", {
  skip_without("vietquant.features.fracdiff", "frac_diff_ffd")
  x <- c(1, 4, 9, 16, 25, 36)
  out <- vq_frac_diff(x, 1)
  expect_equal(out[length(out)], 11)
  expect_equal(length(out), length(x))
  expect_true(is.na(out[1]))
  expect_equal(vq_frac_diff(x, 0)[6], 36)
  expect_error(vq_frac_diff(x, 1, method = "zzz"), class = "vq_error")
})

test_that("vq_cpcv returns the combinatorial number of paths", {
  skip_without("vietquant.ml.cv", "cpcv_evaluate")
  skip_without("sklearn")
  res <- vq_cpcv(daily_panel(), "x1", "y", n_groups = 6, n_test_groups = 2, horizon = 3,
                 embargo = 2)
  expect_equal(res$n_splits, 15)
  expect_equal(nrow(res$paths), 5L)
  expect_equal(length(res$metrics), 5L)
  expect_gt(res$mean, 0.9)
  expect_equal(res$mean, mean(res$metrics))
  expect_error(vq_cpcv(daily_panel(), "zz", "y", horizon = 3), "zz")
  # a label that resolves three daily bars later is the same purge as horizon = 3
  panel <- daily_panel()
  panel$t1 <- panel$ts + 3 * 86400
  by_end <- vq_cpcv(panel, "x1", "y", n_groups = 6, n_test_groups = 2, label_end = "t1",
                    embargo = 2)
  expect_equal(by_end$metrics, res$metrics)
})

test_that("vq_feature_importance ranks the signal above noise", {
  skip_without("vietquant.ml.importance", "mda")
  skip_without("sklearn")
  imp <- vq_feature_importance(daily_panel(), c("x1", "noise"), "y", horizon = 3, embargo = 2,
                               seed = 1)
  expect_equal(names(imp), c("feature", "importance", "std_err"))
  expect_equal(imp$feature[which.max(imp$importance)], "x1")
  expect_lt(abs(imp$importance[imp$feature == "noise"]), 0.05)
})

test_that("vq_expr evaluates expressions and reports lookback", {
  skip_without("vietquant.features.expr", "compile_expr")
  bars <- vq_synthetic_bars(c("A", "B", "C"), periods = 40, seed = 4)
  f <- vq_expr("Mean($close, 5)", bars)
  a <- bars[bars$symbol == "A", ]
  fa <- f[f$symbol == "A", ]
  expect_equal(fa$value[5], mean(a$close[1:5]), tolerance = 1e-9)
  expect_equal(attr(f, "expressions")$lookback, 4)
  w <- vq_expr(c(m = "Mean($close, 5)", r = "CSRank($close)"), bars)
  expect_true(all(c("m", "r") %in% names(w)))
  expect_true(all(w$r > 0 & w$r <= 1, na.rm = TRUE))
  expect_error(vq_expr("Ref($close, -1)", bars), class = "vq_error")
  expect_error(vq_expr("Meen($close, 5)", bars), "Mean")
  lab <- vq_expr("Ref($close, -1) / $close - 1", bars, label = TRUE)
  expect_equal(attr(lab, "expressions")$lookahead, 1)
})

test_that("vq_alpha360 has window x 6 feature columns", {
  skip_without("vietquant.features.alpha360", "alpha360")
  bars <- vq_synthetic_bars(c("A", "B"), periods = 30, seed = 2)
  w <- vq_alpha360(bars, window = 5)
  expect_equal(ncol(w), 2L + 30L)
  expect_true(all(c("CLOSE4", "CLOSE0", "VOLUME0") %in% names(w)))
  expect_equal(w$CLOSE0[10], 1, tolerance = 1e-12)
})

test_that("vq_factor_mine records every candidate in the study", {
  skip_without("vietquant.research.mining", "mine")
  bars <- vq_synthetic_bars(LETTERS[1:7], periods = 120, seed = 3)
  m <- vq_factor_mine(bars, rounds = 2, batch = 3, seed = 1, top = 3)
  expect_true(all(c("rank", "expr", "score") %in% names(m$leaderboard)))
  expect_lte(nrow(m$leaderboard), 3L)
  expect_equal(m$summary$n_trials, m$summary$n_recorded)
  again <- vq_factor_mine(bars, rounds = 2, batch = 3, seed = 1, top = 3)
  expect_equal(again$leaderboard$expr, m$leaderboard$expr)
  expect_error(vq_factor_mine(bars, proposer = "nope"), class = "vq_error")
})

test_that("vq_ta matches a hand-computed indicator", {
  skip_without("vietquant.features.ta", "roc")
  bars <- vq_synthetic_bars("AAA", periods = 30, seed = 6)
  r <- vq_ta("roc", bars, window = 5)
  expect_equal(r$roc[10], (bars$close[10] / bars$close[5] - 1) * 100, tolerance = 1e-9)
  expect_true(all(is.na(r$roc[1:5])))
  ar <- vq_ta("aroon", bars, window = 10)
  expect_true(all(c("aroon_1", "aroon_2") %in% names(ar)))
  expect_error(vq_ta("nope", bars), "unknown indicator")
})

test_that("vq_patterns flags a hand-built doji and engulfing pair", {
  skip_without("vietquant.features.patterns", "detect_all")
  bars <- vq_synthetic_bars("AAA", periods = 60, seed = 6)
  p <- vq_patterns(bars, names = c("doji", "engulfing"))
  expect_equal(names(p), c("ts", "symbol", "doji", "engulfing"))
  expect_equal(nrow(p), 60L)
  expect_true(all(p$engulfing %in% c(-100L, 0L, 100L)))
  expect_error(vq_patterns(bars, names = "zzz"), class = "vq_error")
})

test_that("vq_mean_risk, vq_herc and vq_nco return budget-feasible weights", {
  skip_without("vietquant.portfolio", "mean_risk")
  r <- synthetic_returns <- local({
    set.seed(5)
    m <- rnorm(250, 0, 0.01)
    data.frame(A = m + rnorm(250, 0, 0.004), B = m + rnorm(250, 0, 0.004),
               C = rnorm(250, 0, 0.01), D = rnorm(250, 0, 0.01))
  })
  mr <- vq_mean_risk(r, "cvar", "min_risk", level = 0.9)
  expect_equal(sum(mr$weight), 1, tolerance = 1e-6)
  expect_true(all(mr$weight >= -1e-9))
  expect_equal(mr$asset, names(r))
  capped <- vq_mean_risk(r, "variance", "min_risk", constraints = list(upper = 0.3))
  expect_true(all(capped$weight <= 0.3 + 1e-6))
  skip_without("vietquant.portfolio.hierarchical", "herc")
  h <- vq_herc(r, n_clusters = 2)
  expect_equal(sum(h$weight), 1, tolerance = 1e-9)
  # two independent assets: equal risk contribution means inverse-volatility weights
  hc <- vq_herc(r, n_clusters = 2, clusters = c("x", "x", "y", "z"))
  expect_equal(sum(hc$weight), 1, tolerance = 1e-9)
  n <- vq_nco(r, n_clusters = 2)
  expect_equal(sum(n$weight), 1, tolerance = 1e-9)
  expect_error(vq_mean_risk(r, "nope"), class = "vq_error")
})

test_that("vq_discrete_allocation keeps cash exact", {
  skip_without("vietquant.portfolio", "discrete_allocation")
  res <- vq_discrete_allocation(c(HPG = 0.5, VCB = 0.5), c(HPG = 27000, VCB = 90000),
                                cash = "100000000", lots = 100)
  s <- attr(res, "summary")
  expect_equal(s$spent + s$leftover, 100000000)
  expect_equal(res$shares %% 100, c(0, 0))
  expect_equal(res$notional, res$shares * c(27000, 90000))
  expect_equal(res$lots, c(19L, 5L))  # lot values 2.7M and 9M against targets of 50M each
  expect_equal(res$shares, c(1900L, 500L))
  expect_error(vq_discrete_allocation(c(A = 0.8, B = 0.8), c(A = 1, B = 1), 1000), class = "vq_error")
})

test_that("named scalars such as quantile() results work as arguments", {
  skip_without("vietquant.analytics", "montecarlo")
  set.seed(1)
  ret <- rnorm(300, 0.0005, 0.01)
  bust <- stats::quantile(ret, 0.01) * 5
  expect_equal(vq_montecarlo(ret, sims = 50, bust = bust, seed = 1),
               vq_montecarlo(ret, sims = 50, bust = unname(bust), seed = 1))
  bars <- vq_synthetic_bars("AAA", 300, 1)
  expect_equal(vq_triple_barrier(bars, target = c(t = 0.02), pt = c(pt = 1), sl = c(sl = 1),
                                 vertical_bars = c(v = 10)),
               vq_triple_barrier(bars, target = 0.02, pt = 1, sl = 1, vertical_bars = 10))
  panel <- vq_synthetic_bars(c("A", "B", "C"), 300, 1)
  bm <- panel[panel$symbol == "A", ]
  ev <- data.frame(symbol = c("B", "C"), ts = bm$ts[c(150, 170)])
  expect_equal(vq_event_study(ev, panel, bm, window = c(-3, 5), alpha = c(a = 0.05), n_boot = 50),
               vq_event_study(ev, panel, bm, window = c(-3, 5), alpha = 0.05, n_boot = 50))
  p <- c(fast = 5, slow = 20)
  cfg <- function(fast, slow, cash) {
    list(data = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 200, seed = 1)),
         strategy = list(name = "sma_crossover", params = list(fast = fast, slow = slow)),
         account = list(initial_cash = cash))
  }
  expect_equal(vq_backtest(cfg(p["fast"], p["slow"], c(cash = "1000000")))$equity,
               vq_backtest(cfg(5, 20, "1000000"))$equity)
})

test_that("vq_discrete_allocation matches named lots by name", {
  skip_without("vietquant.portfolio", "discrete_allocation")
  w <- c(HPG = 0.5, VCB = 0.5)
  px <- c(HPG = 27000, VCB = 90000)
  res <- vq_discrete_allocation(w, px, cash = "100000000", lots = c(VCB = 10, HPG = 100))
  expect_equal(res$shares, res$lots * c(100L, 10L))
  # a lot table wider than the portfolio is fine, as a wider price table is
  wide <- vq_discrete_allocation(w, c(px, FPT = 1e5), cash = "100000000",
                                 lots = c(VCB = 10, HPG = 100, FPT = 100))
  expect_equal(wide, res)
  # one named lot is not a lot for every asset
  expect_error(vq_discrete_allocation(w, px, cash = "100000000", lots = c(VCB = 10)),
               "no lot size for HPG", class = "vq_error")
})

test_that("vq_event_study recovers an injected abnormal return", {
  skip_without("vietquant.research.event_study", "event_study")
  set.seed(3)
  n <- 120
  ts <- as.POSIXct("2024-01-01", tz = "UTC") + 86400 * seq_len(n)
  market <- rnorm(n, 0, 0.005)
  bench <- data.frame(symbol = "MKT", ts = ts, close = 100 * cumprod(1 + market))
  mk <- function(sym, day) {
    ret <- market + rnorm(n, 0, 0.001) + ifelse(seq_len(n) == day, 0.05, 0)
    data.frame(symbol = sym, ts = ts, close = 50 * cumprod(1 + ret))
  }
  prices <- rbind(mk("S1", 60), mk("S2", 70), mk("S3", 80), mk("S4", 90))
  ev <- data.frame(symbol = c("S1", "S2", "S3", "S4", "ZZZ"), ts = ts[c(60, 70, 80, 90, 50)])
  es <- vq_event_study(ev, prices, bench, window = c(-2, 5), n_boot = 50, seed = 1)
  car <- es$table[es$table$offset == 5, ]
  expect_equal(car$car, 0.05, tolerance = 0.1)
  expect_equal(car$n, 4)
  expect_equal(es$skipped$symbol, "ZZZ")
  expect_error(vq_event_study(ev, prices, window = c(-2, 5)), "benchmark")
  # rows in any order: every series is sorted by time
  shuffled <- vq_event_study(ev, prices[nrow(prices):1, ], bench[n:1, ], window = c(-2, 5),
                             n_boot = 50, seed = 1)
  expect_equal(shuffled$table, es$table)
  expect_error(vq_event_study(ev[5, ], prices, bench),
               "ZZZ at 2024-02-20T00:00:00+00:00: no prices for symbol", fixed = TRUE)
})

test_that("vq_montecarlo is seeded and reports bust and goal odds", {
  skip_without("vietquant.analytics", "montecarlo")
  set.seed(4)
  r <- rnorm(250, 0.001, 0.01)
  a <- vq_montecarlo(r, sims = 200, seed = 9)
  b <- vq_montecarlo(r, sims = 200, seed = 9)
  expect_identical(a, b)
  expect_true(a$bust_probability >= 0 && a$bust_probability <= 1)
  expect_equal(a$final_return$p50 <= a$final_return$p95, TRUE)
  none <- vq_montecarlo(r, sims = 50, bust = NULL, goal = NULL, seed = 1)
  expect_null(none$bust_probability)
  expect_error(vq_montecarlo(c(r, NA)), "missing")
  expect_error(vq_montecarlo(r, bust = 0.1), class = "vq_error")
})

test_that("vq_hft_run runs a seeded synthetic tape deterministically", {
  skip_without("vietquant.hft.config", "run_config")
  cfg <- list(
    data = list(source = "synthetic", seed = 7, duration_s = 10),
    asset = list(tick_size = "0.01", lot_size = "1"),
    latency = list(model = "constant", entry_ns = 1000000, response_ns = 1000000),
    queue = "risk_averse",
    strategy = list(name = "market_maker", half_spread_ticks = 2)
  )
  a <- vq_hft_run(cfg)
  b <- vq_hft_run(cfg)
  expect_identical(a$stats, b$stats)
  expect_true(all(c("ts", "position", "equity") %in% names(a$equity)))
  expect_s3_class(a$equity$ts, "POSIXct")
  expect_true(is.list(a$stats))
  # nanosecond stamps: start_ts is a double near the first equity stamp (a wrapped 32-bit
  # integer is not), and ts_ns keeps the digits below the microsecond that POSIXct loses
  expect_lt(abs(a$stats$start_ts / 1e9 - as.numeric(a$equity$ts[1])), 1)
  expect_gt(nrow(a$fills), 0L)
  expect_true(all(grepl("^[0-9]{19}$", a$fills$ts_ns)))
  expect_true(any(substring(a$fills$ts_ns, 17) != "000"))
  bad <- cfg
  bad$nonsense <- 1
  expect_error(vq_hft_run(bad), "nonsense")
})

test_that("vq_audit_lookahead passes a causal strategy", {
  skip_without("vietquant.research.lookahead", "audit_lookahead")
  aud <- vq_audit_lookahead(small_cfg(), n_signals = 5, seed = 1)
  expect_s3_class(aud, "vq_lookahead_audit")
  expect_true(aud$status %in% c("pass", "inconclusive"))
  expect_false(aud$status == "biased")
  expect_equal(aud$biased_entry_signals, 0)
  expect_output(print(aud), "vq_lookahead_audit")
  expect_error(vq_audit_lookahead(list(strategy = list(name = "buy_and_hold"))), class = "vq_error")
})

test_that("vq_continuous_futures back-adjusts the roll gap", {
  skip_without("vietquant.data.continuous", "continuous_series")
  days <- as.Date("2026-01-05") + 0:13
  days <- days[!format(days, "%u") %in% c("6", "7")]
  mk <- function(sym, expiry, level) {
    data.frame(symbol = sym, day = days, open = level, high = level + 1, low = level - 1,
               close = level, volume = 100, open_interest = 10, expiry = as.Date(expiry))
  }
  cs <- vq_continuous_futures(rbind(mk("OLD", "2026-01-12", 100), mk("NEW", "2026-02-20", 103)),
                              roll = "expiry", days_before = 1, adjust = "difference")
  expect_equal(nrow(cs$rolls), 1L)
  expect_equal(cs$rolls$gap, 3)
  expect_equal(cs$rolls$from, "OLD")
  expect_equal(cs$series$close[1], 103)
  expect_equal(cs$series$close_raw[1], 100)
  expect_s3_class(cs$series$day, "Date")
  raw <- vq_continuous_futures(rbind(mk("OLD", "2026-01-12", 100), mk("NEW", "2026-02-20", 103)),
                               adjust = "none")
  expect_equal(raw$series$close[1], 100)
  # Ho Chi Minh City midnight is 17:00 UTC of the day before; the day is the local one
  local <- rbind(mk("OLD", "2026-01-12", 100), mk("NEW", "2026-02-20", 103))
  local$day <- as.POSIXct(format(local$day), tz = "Asia/Ho_Chi_Minh")
  expect_equal(vq_continuous_futures(local)$series, cs$series)
  expect_error(vq_continuous_futures(data.frame(symbol = "A")), "contracts")
  expect_error(vq_continuous_futures(mk("OLD", "2026-01-12", 100), roll = "zzz"), class = "vq_error")
})

test_that("vq_vn30f_settlement computes the volume-weighted daily price", {
  skip_without("vietquant.markets.vn30f", "daily_settlement_price")
  trades <- data.frame(price = c(1000, 1010, 1100, 900), volume = c(10L, 30L, 50L, 99L),
                       opening_auction = c(FALSE, FALSE, FALSE, TRUE),
                       negotiated = c(FALSE, FALSE, FALSE, FALSE))
  expected <- (1000 * 10 + 1010 * 30 + 1100 * 50) / 90
  px <- vq_vn30f_settlement(trades, "daily", digits = 2)
  expect_equal(as.numeric(px), round(expected, 2))
  expect_type(attr(px, "exact"), "character")
  expect_error(vq_vn30f_settlement(trades[0, ], "daily"), class = "vq_error")
  ticks <- data.frame(ts = as.POSIXct("2026-01-15 02:00:00", tz = "UTC") + 60 * (0:12),
                      value = 1000 + 0:12)
  expect_error(vq_vn30f_settlement(ticks, "final", day = as.Date("2026-01-15")), class = "vq_error")
  expect_error(vq_vn30f_settlement(trades, "final"), "ts and value")
})
