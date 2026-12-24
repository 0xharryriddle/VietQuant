test_that("synthetic bars have the documented shape", {
  skip_without_python()
  bars <- vq_synthetic_bars(c("AAA", "BBB"), periods = 40, seed = 1)
  expect_named(bars, c("symbol", "ts", "open", "high", "low", "close", "volume"))
  expect_equal(nrow(bars), 80L)
  expect_equal(attr(bars$ts, "tzone"), "UTC")
  expect_equal(bars, vq_synthetic_bars(c("AAA", "BBB"), periods = 40, seed = 1))
  expect_true(all(bars$high >= bars$low))
})

test_that("synthetic bars start at a text date read as UTC", {
  first <- function(start) vq_synthetic_bars("AAA", 2, 1, start = start)$ts[1]
  midnight <- as.POSIXct("2020-01-01", tz = "UTC")
  expect_equal(first("2020/01/01"), midnight)
  expect_equal(first("2020-1-1"), midnight)
  expect_equal(first("2020-01-01T09:00:00+07:00"), midnight + 2 * 3600)
  expect_equal(first(as.POSIXlt("2020-01-01 09:00", tz = "Asia/Ho_Chi_Minh")), midnight + 2 * 3600)
})

test_that("CSV bars round-trip", {
  skip_without("vietquant.data.io", "write_bars")
  bars <- vq_synthetic_bars(c("AAA", "BBB"), periods = 40, seed = 1)
  path <- tempfile(fileext = ".csv")
  on.exit(unlink(path))
  expect_equal(vq_write_bars(bars, path), path)
  back <- vq_read_bars(path)
  expect_equal(as.data.frame(back), as.data.frame(bars))
})

test_that("a file that cannot be read is a vq_error", {
  skip_without("vietquant.data.io", "read_bars")
  missing <- file.path(tempdir(), "no-such-bars.csv")
  expect_error(vq_read_bars(missing), "No such file", class = "vq_error")
})

test_that("Parquet bars round-trip", {
  skip_without("vietquant.data.io", "write_bars")
  skip_if_not(vietquant:::py_has("pyarrow"), "pyarrow missing in Python")
  bars <- vq_synthetic_bars("AAA", periods = 40, seed = 1)
  path <- tempfile(fileext = ".parquet")
  on.exit(unlink(path))
  vq_write_bars(bars, path)
  expect_equal(as.data.frame(vq_read_bars(path)), as.data.frame(bars))
})

test_that("bad bars give vq_data_error", {
  skip_without("vietquant.data.io", "write_bars")
  bars <- vq_synthetic_bars("AAA", periods = 40, seed = 1)
  bars$close[2] <- NA
  expect_error(vq_write_bars(bars, tempfile(fileext = ".csv")), class = "vq_data_error")
  expect_error(vq_write_bars(1, "x.csv"), "data.frame")
  expect_error(vq_read_bars(tempfile(fileext = ".csv")))
})

test_that("SQL returns typed columns", {
  skip_without("vietquant.data.io", "query_table")
  skip_if_not(vietquant:::py_has("duckdb"), "duckdb missing in Python")
  res <- vq_sql("SELECT 1 AS x, 'a' AS s, TIMESTAMPTZ '2020-01-01 00:00:00+00' AS t, NULL AS n")
  expect_equal(res$x, 1)
  expect_equal(res$s, "a")
  expect_equal(as.numeric(res$t), as.numeric(as.POSIXct("2020-01-01", tz = "UTC")))
  expect_true(is.na(res$n))
  expect_error(vq_sql("DROP TABLE x"), class = "vq_data_error")
})

test_that("SQL can read bars from Parquet", {
  skip_without("vietquant.data.io", "read_bars_sql")
  skip_if_not(vietquant:::py_has("duckdb") && vietquant:::py_has("pyarrow"), "data extra missing")
  bars <- vq_synthetic_bars("AAA", periods = 40, seed = 1)
  path <- tempfile(fileext = ".parquet")
  on.exit(unlink(path))
  vq_write_bars(bars, path)
  got <- vq_sql(sprintf("SELECT * FROM read_parquet('%s')", path), bars = TRUE)
  expect_equal(nrow(got), 40L)
  expect_equal(got$close, bars$close)
})

test_that("resample aggregates bars", {
  skip_without("vietquant.data.io", "resample_bars")
  bars <- vq_synthetic_bars("AAA", periods = 70, seed = 1)
  weekly <- vq_resample(bars, "1w")
  expect_lt(nrow(weekly), 15L)
  expect_equal(sum(weekly$volume), sum(bars$volume), tolerance = 1e-9)
  expect_true(all(weekly$high >= weekly$low))
  expect_error(vq_resample(bars, "bad"), class = "vq_error")
})

test_that("inspection reports clean and dirty data", {
  skip_without("vietquant.data.inspect", "inspect_bars")
  bars <- vq_synthetic_bars(c("AAA", "BBB"), periods = 60, seed = 1)
  q <- vq_inspect(bars)
  expect_s3_class(q, "vq_quality")
  expect_true(q$ok)
  expect_equal(q$summary$score, 100)
  expect_equal(nrow(q$symbols), 2L)
  expect_true(all(c("symbol", "period", "expected", "present") %in% names(q$coverage)))
  expect_output(print(q), "no issues")
  pdf(NULL)
  on.exit(dev.off())
  expect_no_error(plot(q))

  gap <- bars[-(10:14), ]
  dirty <- vq_inspect(gap)
  expect_gt(dirty$summary$missing_bars, 0)
  expect_true("gap" %in% dirty$issues$kind)
  expect_s3_class(dirty$issues$ts, "POSIXct")
  expect_output(print(dirty), "issues:")
})

test_that("dashboards are written for backtests, books and datasets", {
  skip_without_python()
  out <- tempfile(fileext = ".html")
  on.exit(unlink(out))
  bt <- vq_backtest(cfg_synth())
  expect_equal(vq_dashboard(bt, out, open = FALSE), out)
  expect_gt(file.size(out), 10000)
  expect_match(paste(readLines(out, n = 3), collapse = ""), "html", ignore.case = TRUE)
  expect_true(file.exists(vq_dashboard(vq_book(seed = 1, duration = 2), open = FALSE)))
  expect_error(vq_dashboard(1, open = FALSE), "must be a")
  skip_without("vietquant.data.inspect", "inspect_bars")
  bars <- vq_synthetic_bars("AAA", periods = 40, seed = 1)
  expect_true(file.exists(vq_dashboard(bars, open = FALSE)))
  expect_true(file.exists(vq_dashboard(vq_inspect(bars), open = FALSE)))
})

test_that("tearsheet renders a standalone page", {
  skip_without("vietquant.viz.svg", "tearsheet")
  bt <- vq_backtest(cfg_synth())
  page <- vq_tearsheet(bt)
  expect_match(page, "<svg")
  expect_false(grepl("<script", page, fixed = TRUE))
  out <- tempfile(fileext = ".html")
  on.exit(unlink(out))
  expect_equal(vq_tearsheet(bt, out), out)
  expect_gt(file.size(out), 5000)
  expect_error(vq_tearsheet(1), "vq_backtest")
})

test_that("Python availability helpers behave", {
  expect_type(vq_available(), "logical")
  skip_if(vq_available())
  expect_error(vq_backtest(list()), "vq_install")
  expect_false(vietquant:::py_has("vietquant"))
})
