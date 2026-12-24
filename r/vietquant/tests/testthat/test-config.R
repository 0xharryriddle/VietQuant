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
  txt <- vq_to_json(list(fee = "0.0015", periods = 100000, n = 252, big = 1e15))
  expect_match(txt, '"fee":"0.0015"', fixed = TRUE)
  expect_match(txt, '"periods":100000', fixed = TRUE)
  expect_match(txt, '"n":252', fixed = TRUE)
  expect_match(txt, '"big":1000000000000000', fixed = TRUE)
})

test_that("doubles keep all their digits", {
  # 0.1 + 0.2 is the double 0.30000000000000004; 15 significant digits would send 0.3
  expect_identical(json(list(f = 0.1 + 0.2))$f, 0.1 + 0.2)
  expect_identical(json(list(f = 1 / 3))$f, 1 / 3)
  cols <- jsonlite::fromJSON(vietquant:::df_to_json(data.frame(x = c(1 / 3, 2 / 3))))
  expect_identical(cols$x, c(1 / 3, 2 / 3))
})

test_that("times, dates and factors become text", {
  x <- json(list(
    t = as.POSIXct("2020-01-02 03:04:05", tz = "UTC"),
    d = as.Date("2020-01-02"),
    f = factor("a")
  ))
  expect_equal(x$t, "2020-01-02T03:04:05.000000Z")
  expect_equal(x$d, "2020-01-02T00:00:00.000000Z")
  expect_equal(x$f, "a")
})

test_that("named vectors are objects, except under symbols and values", {
  x <- json(list(params = list(coefficients = c(value = 0.25, momentum = 0.75)),
                 data = list(synthetic = list(symbols = c(first = "AAA")))))
  expect_equal(x$params$coefficients, list(value = 0.25, momentum = 0.75))
  expect_equal(x$data$synthetic$symbols, list("AAA"))
})

test_that("a named scalar stays a scalar", {
  p <- c(fast = 5, slow = 20)
  x <- json(list(params = list(fast = p["fast"]), bust = stats::quantile(c(-1, 1), 0.5),
                 account = list(initial_cash = c(cash = "1000000"))))
  expect_identical(x$params$fast, 5L)
  expect_identical(x$bust, 0L)
  expect_identical(x$account$initial_cash, "1000000")
})

test_that("vq_install gives pip a file URL for a local checkout", {
  dir <- tempfile("checkout")
  dir.create(dir)
  on.exit(unlink(dir, recursive = TRUE))
  url <- paste0("file://", normalizePath(dir, winslash = "/"))
  expect_equal(vietquant:::install_requirement("data", dir), paste("vietquant[data] @", url))
  expect_equal(vietquant:::install_requirement(c("data", "rl"), "git+https://h/r.git@v1"),
               "vietquant[data,rl] @ git+https://h/r.git@v1")
  expect_equal(vietquant:::install_requirement(NULL, "git+https://h/r.git@v1"),
               "vietquant @ git+https://h/r.git@v1")
  spaced <- file.path(dir, "my checkout")
  dir.create(spaced)
  expect_equal(vietquant:::install_requirement(NULL, spaced),
               paste0("vietquant @ ", url, "/my%20checkout"))
})

test_that("a non-list config is rejected", {
  expect_error(vq_to_json("x"), "must be a list")
})
