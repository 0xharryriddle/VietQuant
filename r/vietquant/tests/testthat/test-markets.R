test_that("vq_markets lists every profile with typed columns", {
  skip_without("vietquant.markets", "get_market")
  m <- vq_markets()
  expect_true(all(c("vn.hose", "vn.hnx", "us.equity", "crypto.spot", "fx.spot") %in% m$id))
  expect_type(m$lot_size, "double")
  expect_type(m$band_pct, "double")
  expect_type(m$odd_lot_allowed, "logical")
  hose <- m[m$id == "vn.hose", ]
  expect_equal(hose$lot_size, 100)
  expect_equal(hose$band_pct, 0.07)
  expect_equal(hose$settlement_days, 2)
  expect_true(is.na(m$band_pct[m$id == "crypto.spot"]))
  expect_true(is.na(m$margin[m$id == "us.equity"]))
})

test_that("vq_market returns the exact description", {
  skip_without("vietquant.markets", "get_market")
  d <- vq_market("vn.hose")
  expect_equal(d$id, "vn.hose")
  expect_equal(d$lot_size, "100")
  expect_equal(d$band_pct, "0.07")
  expect_equal(d$timezone, "Asia/Ho_Chi_Minh")
  expect_equal(d$ticks[[2]], c("10000", "50"))
  expect_error(vq_market("nowhere"), "unknown market", class = "vq_error")
  expect_error(vq_market(1), "single string")
})

test_that("price limits are rounded inward to the tick grid", {
  skip_without("vietquant.markets", "get_market")
  # 25350 * 0.93 = 23575.5 -> 23600 (tick 50, up); 25350 * 1.07 = 27124.5 -> 27100 (down)
  expect_equal(vq_price_limits("vn.hose", 25350), c(floor = 23600, ceiling = 27100))
  expect_equal(vq_price_limits("vn.hose", "25350"), vq_price_limits("vn.hose", 25350))
  expect_equal(vq_price_limits("vn.hnx", 25350)[["ceiling"]], 27800)
  expect_error(vq_price_limits("crypto.spot", 100), "no daily price band", class = "vq_error")
  expect_error(vq_price_limits("vn.hose", -1), class = "vq_error")
  expect_error(vq_price_limits("vn.hose", c(1, 2)), "one price")
})

test_that("trading days follow the market calendar", {
  skip_without("vietquant.markets", "get_market")
  days <- vq_trading_days("vn.hose", "2025-01-20", "2025-02-07")
  expect_s3_class(days, "Date")
  expect_false(any(format(days, "%u") %in% c("6", "7")))
  # The Tet holiday closes the exchange from 2025-01-27 to 2025-01-31.
  expect_false(any(days >= as.Date("2025-01-27") & days <= as.Date("2025-01-31")))
  expect_true(as.Date("2025-01-24") %in% days && as.Date("2025-02-03") %in% days)
  expect_equal(vq_trading_days("vn.hose", as.Date("2025-03-01"), as.Date("2025-03-02")),
               as.Date(character()))
  expect_equal(length(vq_trading_days("crypto.spot", "2025-03-01", "2025-03-07")), 7L)
  expect_error(vq_trading_days("vn.hose", "2025-02-07", "2025-02-01"), class = "vq_error")
  expect_error(vq_trading_days("vn.hose", "soon", "2025-02-01"), "ISO date")
  # 2025-02-04 00:30 in Ho Chi Minh City is still 2025-02-03 in UTC; the local day counts
  end <- as.POSIXct("2025-02-04 00:30", tz = "Asia/Ho_Chi_Minh")
  expect_equal(vq_trading_days("vn.hose", "2025-02-03", end), as.Date(c("2025-02-03", "2025-02-04")))
})
