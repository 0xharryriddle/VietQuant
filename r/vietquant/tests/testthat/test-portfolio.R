synthetic_returns <- function(n = 250, seed = 11) {
  set.seed(seed)
  common <- rnorm(n, 0, 0.008)
  data.frame(
    ts = as.POSIXct("2025-01-01", tz = "UTC") + 86400 * seq_len(n),
    A = common + rnorm(n, 0, 0.004),
    B = 0.5 * common + rnorm(n, 0, 0.02),
    C = rnorm(n, 0, 0.012),
    D = -0.3 * common + rnorm(n, 0, 0.006)
  )
}

test_that("sample covariance matches stats::cov and ignores the time column", {
  skip_without("vietquant.portfolio", "estimate_covariance")
  r <- synthetic_returns()
  cv <- vq_covariance(r)
  expect_equal(dimnames(cv), list(LETTERS[1:4], LETTERS[1:4]))
  expect_equal(unname(cv), unname(stats::cov(r[, -1])), tolerance = 1e-12)
  expect_equal(vq_covariance(as.matrix(r[, -1]), "sample"), cv)
  expect_equal(vq_covariance(r, "sample", ddof = 0), cv * 249 / 250, tolerance = 1e-12)
})

test_that("estimators are symmetric and differ as documented", {
  skip_without("vietquant.portfolio", "estimate_covariance")
  r <- synthetic_returns(n = 60)
  s <- vq_covariance(r, "sample")
  lw <- vq_covariance(r, "ledoit_wolf")
  ew <- vq_covariance(r, "ewma", lam = 0.9)
  for (m in list(lw, ew)) {
    expect_equal(m, t(m), tolerance = 1e-15)
    expect_true(all(eigen(m, symmetric = TRUE, only.values = TRUE)$values > 0))
  }
  # Shrinkage keeps the variances' scale and pulls correlations toward a common value.
  expect_lt(max(abs(cov2cor(lw)[upper.tri(s)] - mean(cov2cor(s)[upper.tri(s)]))),
            max(abs(cov2cor(s)[upper.tri(s)] - mean(cov2cor(s)[upper.tri(s)]))))
  expect_false(isTRUE(all.equal(ew, s)))
})

test_that("covariance rejects bad input instead of repairing it", {
  skip_without("vietquant.portfolio", "estimate_covariance")
  r <- synthetic_returns(n = 30)
  expect_error(vq_covariance(r, "nonsense"), "unknown covariance method", class = "vq_error")
  expect_error(vq_covariance(r, "ledoit_wolf", lam = 0.9), class = "vq_error")
  expect_error(vq_covariance(r, "sample", bogus = 1), "unexpected keyword", class = "vq_error")
  r$B[5] <- NA
  expect_error(vq_covariance(r), "missing or non-numeric", class = "vq_error")
  expect_error(vq_covariance(1:5), "data.frame")
  expect_error(vq_covariance(data.frame(ts = Sys.time())), "no numeric columns")
  expect_error(vq_covariance(r[, -1], "sample", 1), "named list")
})

test_that("optimisers return long-only weights that satisfy their definition", {
  skip_without("vietquant.portfolio", "optimize")
  r <- synthetic_returns()
  cv <- vq_covariance(r)
  for (method in c("equal_weight", "inverse_volatility", "min_variance", "risk_parity", "hrp")) {
    w <- vq_optimize(r, method)
    expect_equal(w$asset, LETTERS[1:4])
    expect_equal(sum(w$weight), 1, tolerance = 1e-9)
    expect_true(all(w$weight >= -1e-12), info = method)
    expect_equal(attr(w, "allocation")$method, method)
  }
  expect_equal(vq_optimize(r, "equal_weight")$weight, rep(0.25, 4))
  inv <- vq_optimize(r, "inverse_volatility")$weight
  expect_equal(inv, unname((1 / sqrt(diag(cv))) / sum(1 / sqrt(diag(cv)))), tolerance = 1e-12)

  # Minimum variance beats equal weights in-sample.
  var_of <- function(w) drop(t(w) %*% cv %*% w)
  mv <- vq_optimize(r, "min_variance")
  expect_lt(var_of(mv$weight), var_of(rep(0.25, 4)))
  expect_true(attr(mv, "allocation")$converged)

  # Risk parity equalises risk contributions.
  rp <- vq_optimize(r, "risk_parity")
  expect_equal(vq_risk_contributions(r, rp$weight)$contribution, rep(0.25, 4), tolerance = 1e-6)
  # ... and honours risk budgets.
  budget <- c(0.4, 0.3, 0.2, 0.1)
  rb <- vq_optimize(r, "risk_parity", budgets = budget)
  expect_equal(vq_risk_contributions(r, rb$weight)$contribution, budget, tolerance = 1e-6)
})

test_that("mean-based optimisers need mu and respect constraints", {
  skip_without("vietquant.portfolio", "optimize")
  r <- synthetic_returns()
  mu <- c(A = 0.0004, B = 0.0010, C = 0.0002, D = 0.0006)
  expect_error(vq_optimize(r, "max_sharpe"), "needs expected returns", class = "vq_error")
  ms <- vq_optimize(r, "max_sharpe", mu = mu)
  expect_equal(sum(ms$weight), 1, tolerance = 1e-8)
  expect_equal(vq_optimize(r, "max_sharpe", mu = unname(mu))$weight, ms$weight)
  expect_equal(vq_optimize(r, "max_sharpe", mu = rev(mu))$weight, ms$weight)

  capped <- vq_optimize(r, "mean_variance", mu = mu, risk_aversion = 0.5,
                        constraints = list(upper = 0.4))
  expect_true(all(capped$weight <= 0.4 + 1e-9))
  expect_equal(sum(capped$weight), 1, tolerance = 1e-8)

  ls <- vq_optimize(r, "min_variance", constraints = list(long_only = FALSE, lower = -0.5))
  expect_true(all(ls$weight >= -0.5 - 1e-9))

  expect_error(vq_optimize(r, "max_sharpe", mu = c(X = 1, Y = 2, Z = 3, W = 4)),
               "mu names", class = "vq_error")
  expect_error(vq_optimize(r, "max_sharpe", mu = c(0.1, 0.2)), class = "vq_error")
})

test_that("named per-asset constraints and budgets are matched by name", {
  skip_without("vietquant.portfolio", "optimize")
  r <- synthetic_returns()
  by_column <- vq_optimize(r, "min_variance", constraints = list(upper = c(1, 1, 1, 0.1)))
  expect_equal(by_column$weight[4], 0.1, tolerance = 1e-9)
  by_name <- vq_optimize(r, "min_variance",
                         constraints = list(upper = c(D = 0.1, C = 1, B = 1, A = 1)))
  expect_equal(by_name$weight, by_column$weight)
  # risk budgets: each asset's share of the volatility is its budget
  rp <- vq_optimize(r, "risk_parity", budgets = c(D = 0.1, C = 0.1, B = 0.1, A = 0.7))
  expect_equal(vq_risk_contributions(r, rp$weight)$contribution, c(0.7, 0.1, 0.1, 0.1),
               tolerance = 1e-6)
  sticky <- vq_optimize(r, "min_variance",
                        constraints = list(current = c(C = 1, A = 0, B = 0, D = 0),
                                           turnover_penalty = 1))
  expect_equal(sticky$weight,
               vq_optimize(r, "min_variance", constraints = list(current = c(0, 0, 1, 0),
                                                                 turnover_penalty = 1))$weight)
  expect_error(vq_optimize(r, "min_variance", constraints = list(upper = c(E = 0.1, C = 1, B = 1,
                                                                           A = 1))),
               "upper names must match the assets \\(unknown \\['E'\\], missing \\['D'\\]\\)",
               class = "vq_error")
  skip_without("vietquant.portfolio", "mean_risk")
  cvar_name <- vq_mean_risk(r, "cvar", "min_risk", constraints = list(upper = c(D = 0.1, C = 1,
                                                                                B = 1, A = 1)))
  cvar_col <- vq_mean_risk(r, "cvar", "min_risk", constraints = list(upper = c(1, 1, 1, 0.1)))
  expect_equal(cvar_name$weight, cvar_col$weight)
})

test_that("a named scalar option is a number, a named per-asset value is still matched by name", {
  skip_without("vietquant.portfolio", "optimize")
  r <- synthetic_returns()
  mu <- c(0.1, 0.1, 0.1, 0.2)
  expect_equal(vq_optimize(r, "mean_variance", mu = mu, risk_aversion = c(ra = 3))$weight,
               vq_optimize(r, "mean_variance", mu = mu, risk_aversion = 3)$weight)
  expect_equal(vq_covariance(r, "ewma", lam = c(l = 0.94)), vq_covariance(r, "ewma", lam = 0.94))
  expect_error(vq_optimize(r, "min_variance", constraints = list(upper = c(cap = 0.4))),
               "upper names must match the assets \\(unknown \\['cap'\\]", class = "vq_error")
})

test_that("optimiser arguments are validated", {
  skip_without("vietquant.portfolio", "optimize")
  r <- synthetic_returns(n = 40)
  expect_error(vq_optimize(r, "nonsense"), "unknown optimizer", class = "vq_error")
  expect_error(vq_optimize(r, "hrp", bogus = 1), "unexpected keyword", class = "vq_error")
  expect_error(vq_optimize(r, "hrp", constraints = list(bogus = 1)), "unknown constraint")
  expect_error(vq_optimize(r, "equal_weight", covariance = "nonsense"), class = "vq_error")
  expect_error(vq_optimize(r, "max_sharpe", mu = "a"), "numeric vector")
})

test_that("risk contributions are consistent with the volatility", {
  skip_without("vietquant.portfolio", "risk_contributions")
  r <- synthetic_returns()
  cv <- vq_covariance(r)
  w <- c(0.4, 0.3, 0.2, 0.1)
  rc <- vq_risk_contributions(r, w)
  vol <- sqrt(drop(t(w) %*% cv %*% w))
  expect_equal(attr(rc, "volatility"), vol, tolerance = 1e-12)
  expect_equal(rc$marginal, unname(drop(cv %*% w) / vol), tolerance = 1e-12)
  expect_equal(rc$component, w * rc$marginal, tolerance = 1e-12)
  expect_equal(sum(rc$component), vol, tolerance = 1e-12)
  expect_equal(sum(rc$contribution), 1, tolerance = 1e-12)
  expect_equal(vq_risk_contributions(r, c(D = 0.1, C = 0.2, B = 0.3, A = 0.4))$weight, w)
  expect_error(vq_risk_contributions(r), "required")
  expect_error(vq_risk_contributions(r, c(0.5, 0.5)), class = "vq_error")
  expect_error(vq_risk_contributions(r, rep(0, 4)), "zero risk", class = "vq_error")
})
