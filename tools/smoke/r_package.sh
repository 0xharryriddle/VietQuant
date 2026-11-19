#!/usr/bin/env bash
# Build, check and test the R package in r/vietquant.
# Needs Rscript and R CMD; RETICULATE_PYTHON should point at a Python with vietquant
# (without it the tests skip cleanly). Network-free.
set -eu

root="$(cd "$(dirname "$0")/../.." && pwd)"
pkg="$root/r/vietquant"

if ! command -v Rscript >/dev/null 2>&1; then
  echo "r_package: Rscript not found" >&2
  exit 1
fi

work="$(mktemp -d "${TMPDIR:-/tmp}/vq-r.XXXXXX")"
trap 'rm -rf "$work"' EXIT

build_flags=""
check_flags="--no-manual"
if ! Rscript -e 'quit(status = !(requireNamespace("rmarkdown", quietly = TRUE) && rmarkdown::pandoc_available()))' >/dev/null 2>&1; then
  echo "r_package: pandoc not available; skipping vignette build (vignette chunks are still knit below)"
  build_flags="--no-build-vignettes"
  check_flags="--no-manual --ignore-vignettes"
fi

echo "== R CMD build"
(cd "$work" && R CMD build $build_flags "$pkg")
tarball="$(ls "$work"/vietquant_*.tar.gz)"

echo "== R CMD check (--no-manual)"
export _R_CHECK_FORCE_SUGGESTS_=false
export NOT_CRAN=true
(cd "$work" && R CMD check $check_flags "$tarball") | tee "$work/check.log"

if grep -E "^Status: .*(ERROR|WARNING)" "$work/check.log" >/dev/null; then
  echo "r_package: R CMD check reported errors or warnings" >&2
  exit 1
fi
grep -E "^Status:" "$work/check.log"

echo "== install"
lib="$work/lib"
mkdir -p "$lib"
R CMD INSTALL --library="$lib" "$tarball" >/dev/null

echo "== knit vignette code (no pandoc needed)"
(cd "$work" && VQ_R_PKG="$pkg" R_LIBS="$lib" Rscript -e 'knitr::knit(file.path(Sys.getenv("VQ_R_PKG"), "vignettes", "getting-started.Rmd"), output = file.path(tempdir(), "vignette.md"), quiet = TRUE)' >/dev/null) \
  || { echo "r_package: vignette code failed" >&2; exit 1; }

echo "== testthat against the installed package"
VQ_R_PKG="$pkg" R_LIBS="$lib" Rscript -e 'library(testthat); library(vietquant); res <- as.data.frame(test_dir(file.path(Sys.getenv("VQ_R_PKG"), "tests", "testthat"), package = "vietquant", reporter = "summary", stop_on_failure = TRUE)); cat(sprintf("tests: %d expectations, %d failed, %d skipped\n", sum(res$nb), sum(res$failed), sum(res$skipped)))' 2>&1 || { echo "r_package: testthat failed" >&2; exit 1; }
echo "r_package: ok"
