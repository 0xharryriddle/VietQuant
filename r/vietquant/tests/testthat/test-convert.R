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

test_that("results are tibbles when tibble is installed", {
  skip_without_python()
  skip_if_not_installed("tibble")
  expect_s3_class(vq_synthetic_bars("A", 30, 1), "tbl_df")
})
