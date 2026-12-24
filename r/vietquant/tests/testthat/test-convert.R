test_that("df_to_json encodes times, factors and NA", {
  df <- data.frame(
    ts = as.POSIXct(c("2020-01-01 00:00:00", NA), tz = "UTC"),
    x = c(1.5, NA), f = factor(c("a", "b")), s = c(NA, "z"), b = c(TRUE, NA)
  )
  out <- jsonlite::fromJSON(vietquant:::df_to_json(df), simplifyVector = FALSE)
  expect_equal(out$ts[[1]], "2020-01-01T00:00:00.000000Z")
  expect_null(out$ts[[2]])
  expect_null(out$x[[2]])
  expect_equal(unlist(out$f), c("a", "b"))
  expect_null(out$s[[1]])
  expect_null(out$b[[2]])
})

test_that("df_to_json rounds times to the microsecond", {
  t0 <- as.POSIXct("2025-01-01", tz = "UTC")
  out <- jsonlite::fromJSON(vietquant:::df_to_json(data.frame(ts = t0 + c(0.3, 1e-6, 0.9999996))))
  # format("%OS6") truncates: 0.3 s is stored just below 0.3 and printed as .299999
  expect_equal(out$ts, c("2025-01-01T00:00:00.300000Z", "2025-01-01T00:00:00.000001Z",
                         "2025-01-01T00:00:01.000000Z"))
})

test_that("POSIXlt and strptime times are converted to UTC, not re-read as UTC", {
  # 00:30 on 4 February in Ho Chi Minh City (UTC+7) is 17:30 UTC on 3 February
  want <- "2025-02-03T17:30:00.000000Z"
  times <- list(
    lt = as.POSIXlt("2025-02-04 00:30:00", tz = "Asia/Ho_Chi_Minh"),
    strptime = strptime("2025-02-04 00:30:00", "%Y-%m-%d %H:%M:%S", tz = "Asia/Ho_Chi_Minh"),
    ct = as.POSIXct("2025-02-04 00:30:00", tz = "Asia/Ho_Chi_Minh")
  )
  for (t in times) {
    expect_equal(vietquant:::iso_instant(t), want)
    expect_equal(jsonlite::fromJSON(vq_to_json(list(t = t)))$t, want)
    d <- data.frame(x = 1)
    d$ts <- t
    expect_equal(jsonlite::fromJSON(vietquant:::df_to_json(d))$ts, want)
  }
  expect_equal(vietquant:::iso_instant(as.Date("2025-02-04")), "2025-02-04T00:00:00.000000Z")
  old <- Sys.getenv("TZ", unset = NA)
  on.exit(if (is.na(old)) Sys.unsetenv("TZ") else Sys.setenv(TZ = old))
  Sys.setenv(TZ = "Asia/Ho_Chi_Minh")
  expect_equal(vietquant:::iso_instant(as.POSIXlt("2025-02-04 00:30:00")), want)  # session zone
})

test_that("text times: ISO text goes as is, other dates are read as UTC", {
  expect_equal(
    vietquant:::iso_instant(c("2020/01/01", "2020-1-1", "2021-6-30 09:00", "2020-01-01",
                              "2020-01-01T09:00:00+07:00", "2020-01-01T09:00:00Z")),
    c("2020-01-01T00:00:00.000000Z", "2020-01-01T00:00:00.000000Z", "2021-06-30T09:00:00.000000Z",
      "2020-01-01T00:00:00.000000Z", "2020-01-01T09:00:00+07:00", "2020-01-01T09:00:00Z")
  )
  expect_error(vietquant:::iso_instant("first of May"), "cannot read 'first of May'")
})

test_that("df_to_json rejects list columns and non data frames", {
  expect_error(vietquant:::df_to_json(data.frame(a = 1)[0, , drop = FALSE]), NA)
  df <- data.frame(a = 1:2)
  df$l <- list(1, 2)
  expect_error(vietquant:::df_to_json(df), "list columns")
  expect_error(vietquant:::df_to_json(1), "data.frame")
})

test_that("data frames round-trip through Python tables", {
  skip_without_python()
  df <- data.frame(
    ts = as.POSIXct(c("2020-01-01 00:00:00", "2020-06-30 12:30:15", NA), tz = "UTC"),
    x = c(1.25, NA, -3),
    n = c(1L, 2L, 3L),
    f = factor(c("a", "b", "a")),
    s = c("p", NA, "r"),
    b = c(TRUE, NA, FALSE),
    stringsAsFactors = FALSE
  )
  back <- vietquant:::table_to_df(vietquant:::df_to_table(df))
  expect_s3_class(back$ts, "POSIXct")
  expect_equal(attr(back$ts, "tzone"), "UTC")
  expect_equal(as.numeric(back$ts), as.numeric(df$ts))
  expect_equal(back$x, df$x)
  expect_equal(back$n, as.numeric(df$n))
  expect_type(back$f, "character")
  expect_equal(back$f, as.character(df$f))
  expect_equal(back$s, df$s)
  expect_equal(back$b, df$b)
})

test_that("time zones are normalised to UTC and sub-second parts survive", {
  skip_without_python()
  t <- as.POSIXct("2020-03-01 09:00:00.250", tz = "Asia/Ho_Chi_Minh")
  back <- vietquant:::table_to_df(vietquant:::df_to_table(data.frame(ts = t)))
  expect_equal(as.numeric(back$ts), as.numeric(t), tolerance = 1e-6)
  expect_equal(format(back$ts, "%H:%M", tz = "UTC"), "02:00")
})

test_that("Dates and empty tables convert", {
  skip_without_python()
  back <- vietquant:::table_to_df(vietquant:::df_to_table(data.frame(d = as.Date("2021-05-06"))))
  expect_equal(format(back$d, "%Y-%m-%d"), "2021-05-06")
  empty <- vietquant:::table_to_df(vietquant:::df_to_table(data.frame(x = numeric(), s = character())))
  expect_equal(nrow(empty), 0L)
  expect_named(empty, c("x", "s"))
})

test_that("all-missing columns become logical NA", {
  skip_without_python()
  back <- vietquant:::table_to_df(vietquant:::df_to_table(data.frame(x = c(NA_real_, NA))))
  expect_true(all(is.na(back$x)))
  expect_equal(nrow(back), 2L)
})

test_that("Python ints beyond R's integer range arrive as doubles", {
  skip_without_python()
  big <- reticulate::py_eval("{'a': [2**40, -2**40, 2**31 - 1, True]}", convert = FALSE)
  out <- vietquant:::py_r(big)
  expect_identical(out$a[[1]], 2^40)  # plain py_to_r gives 0
  expect_identical(out$a[[2]], -2^40)
  expect_identical(out$a[[3]], 2147483647L)
  expect_true(out$a[[4]])
})

test_that("every Python exception becomes a vq_error that keeps the class name", {
  skip_without_python()
  err <- tryCatch(vietquant:::vq_try(reticulate::py_eval("{}['a']")), error = function(e) e)
  expect_s3_class(err, "vq_error")
  expect_equal(class(err), c("vq_error", "error", "condition"))
  expect_equal(err$python_class, "KeyError")
  expect_equal(conditionMessage(err), "KeyError: 'a'")
  val <- tryCatch(vietquant:::vq_try(reticulate::py_eval("int('x')")), error = function(e) e)
  expect_equal(val$python_class, "ValueError")
  expect_equal(conditionMessage(val), "invalid literal for int() with base 10: 'x'")
})

test_that("results are tibbles when tibble is installed", {
  skip_without_python()
  skip_if_not_installed("tibble")
  expect_s3_class(vq_synthetic_bars("A", 30, 1), "tbl_df")
})
