skip_without_python <- function() {
  testthat::skip_if_not(vietquant::vq_available(), "Python 'vietquant' is not available")
}

skip_without <- function(module, attr = NULL) {
  skip_without_python()
  testthat::skip_if_not(vietquant:::py_has(module, attr), paste("missing", module, attr))
}

cfg_synth <- function(symbols = c("AAA", "BBB"), periods = 80, seed = 3, strategy = "sma_crossover",
                      params = list(fast = 5, slow = 20)) {
  list(
    data = list(synthetic = list(symbols = symbols, periods = periods, seed = seed)),
    strategy = list(name = strategy, params = params)
  )
}
