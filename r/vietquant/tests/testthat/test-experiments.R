make_registry <- function() {
  path <- tempfile("vq_experiments_", fileext = ".db")
  reticulate::py_run_string(sprintf("
import vietquant.experiments as _e
_s = _e.ExperimentStore(%s)
with _e.track('custom', {'idea': 'a'}, name='first idea', tags=['demo'], store=_s) as _t:
    _t.log_params(cap=0.3)
    _t.log_metrics(score=1.25)
with _e.track('custom', {'idea': 'b'}, name='second idea', tags=['demo', 'extra'], store=_s) as _t:
    _t.log_metrics(score=0.5, turnover=2.0)
try:
    with _e.track('backtest', {'idea': 'c'}, name='broken', store=_s):
        raise RuntimeError('boom')
except RuntimeError:
    pass
", jsonlite::toJSON(path, auto_unbox = TRUE)))
  path
}

test_that("vq_experiments lists runs newest first with metric columns", {
  skip_without("vietquant.experiments", "ExperimentStore")
  path <- make_registry()
  runs <- vq_experiments(path)
  expect_equal(nrow(runs), 3L)
  expect_equal(runs$name, c("broken", "second idea", "first idea"))
  expect_s3_class(runs$created, "POSIXct")
  expect_equal(runs$status, c("failed", "ok", "ok"))
  expect_equal(runs$tags[2], "demo,extra")
  expect_match(runs$error[1], "RuntimeError: boom")
  expect_equal(runs$metric.score, c(NA, 0.5, 1.25))
  expect_equal(runs$metric.turnover, c(NA, 2, NA))
  expect_true(all(nchar(runs$config_hash) == 64L))
})

test_that("vq_experiments filters", {
  skip_without("vietquant.experiments", "ExperimentStore")
  path <- make_registry()
  expect_equal(vq_experiments(path, kind = "backtest")$name, "broken")
  expect_equal(vq_experiments(path, status = "ok")$name, c("second idea", "first idea"))
  expect_equal(vq_experiments(path, tag = "extra")$name, "second idea")
  expect_equal(vq_experiments(path, tag = c("demo", "extra"))$name, "second idea")
  expect_equal(vq_experiments(path, name = "FIRST")$name, "first idea")
  expect_equal(vq_experiments(path, metrics = "score>1")$name, "first idea")
  expect_equal(vq_experiments(path, metrics = c("score>0", "turnover>1"))$name, "second idea")
  expect_equal(nrow(vq_experiments(path, limit = 2)), 2L)
  none <- vq_experiments(path, kind = "rl")
  expect_equal(nrow(none), 0L)
  expect_true("id" %in% names(none))
  expect_error(vq_experiments(path, kind = "nonsense"), class = "vq_error")
  expect_error(vq_experiments(path, metrics = "score"), "sharpe>1", class = "vq_error")
  expect_error(vq_experiments(path, limit = 0), "positive")
})

test_that("vq_experiment returns one run by id or prefix", {
  skip_without("vietquant.experiments", "ExperimentStore")
  path <- make_registry()
  runs <- vq_experiments(path)
  first <- runs[runs$name == "first idea", ]
  run <- vq_experiment(first$id, path)
  expect_equal(run$id, first$id)
  expect_equal(run$config, list(idea = "a"))
  expect_equal(run$params, list(cap = 0.3))
  expect_equal(run$metrics, list(score = 1.25))
  expect_equal(run$tags, "demo")
  expect_equal(run$created, first$created)
  expect_equal(run$config_hash, first$config_hash)
  expect_equal(vq_experiment(substr(first$id, 1, 8), path)$id, first$id)
  expect_error(vq_experiment("ffffffffffff", path), "unknown run id", class = "vq_error")
  expect_error(vq_experiment(1, path), "single string")
})

test_that("registry paths are checked, not created", {
  skip_without("vietquant.experiments", "ExperimentStore")
  missing <- file.path(tempdir(), "no_such_registry.db")
  expect_error(vq_experiments(missing), "no experiment registry")
  expect_error(vq_experiment("abc", missing), "no experiment registry")
  expect_false(file.exists(missing))
})
