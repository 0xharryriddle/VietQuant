json <- function(x) jsonlite::fromJSON(vq_to_json(x), simplifyVector = FALSE)

test_that("scalars stay scalars and vectors become arrays", {
  x <- json(list(a = 1, b = "x", c = c(1, 2, 3), d = TRUE, e = c("p", "q")))
  expect_equal(x$a, 1)
  expect_equal(x$b, "x")
  expect_equal(x$c, list(1, 2, 3))
  expect_true(x$d)
  expect_equal(x$e, list("p", "q"))
})

test_that("symbols and values are always arrays", {
  x <- json(list(data = list(synthetic = list(symbols = "AAA")), sweep = list(x = list(values = 5))))
  expect_equal(x$data$synthetic$symbols, list("AAA"))
  expect_equal(x$sweep$x$values, list(5))
  expect_equal(json(list(symbols = c("A", "B")))$symbols, list("A", "B"))
})

test_that("I() and list() force arrays", {
  x <- json(list(a = I("only"), b = list("only"), c = I(2)))
  expect_equal(x$a, list("only"))
  expect_equal(x$b, list("only"))
  expect_equal(x$c, list(2))
})

test_that("named lists are objects, empty lists keep their shape", {
  x <- json(list(obj = list(k = 1), arr = list(1, 2), none = NULL, nan = NA, empty = list(),
                 obj0 = structure(list(), names = character())))
  expect_equal(x$obj, list(k = 1))
  expect_equal(x$arr, list(1, 2))
  expect_null(x$none)
  expect_null(x$nan)
  expect_equal(x$empty, list())
  expect_equal(x$obj0, structure(list(), names = character()))
})

test_that("decimal strings stay strings and whole numbers stay integers", {
  txt <- vq_to_json(list(fee = "0.0015", periods = 100000, n = 252, f = 0.1 + 0.2))
  expect_match(txt, '"fee":"0.0015"', fixed = TRUE)
  expect_match(txt, '"periods":100000', fixed = TRUE)
  expect_match(txt, '"n":252', fixed = TRUE)
  expect_match(txt, '"f":0.3', fixed = TRUE)
})

test_that("times, dates and factors become text", {
  x <- json(list(
    t = as.POSIXct("2020-01-02 03:04:05", tz = "UTC"),
    d = as.Date("2020-01-02"),
    f = factor("a")
  ))
  expect_equal(x$t, "2020-01-02T03:04:05Z")
  expect_equal(x$d, "2020-01-02T00:00:00Z")
  expect_equal(x$f, "a")
})

test_that("a non-list config is rejected", {
  expect_error(vq_to_json("x"), "must be a list")
})
