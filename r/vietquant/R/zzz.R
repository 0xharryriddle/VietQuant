# Lazy bindings to the Python side. Nothing here touches Python at install or load time.
vq_env <- new.env(parent = emptyenv())
vq <- NULL
bridge <- NULL

.onLoad <- function(libname, pkgname) {
  vq <<- reticulate::import("vietquant", convert = FALSE, delay_load = TRUE)
  bridge <<- reticulate::import_from_path(
    "vq_bridge",
    path = system.file("python", package = pkgname),
    delay_load = TRUE,
    convert = FALSE
  )
  reg.finalizer(vq_env, finalize_python, onexit = TRUE)
}

# Shut the embedded Python down before R exits. Without it, native thread pools of
# pyarrow, polars and DuckDB can still be running while the process tears down, which
# intermittently crashed R at exit after all work had finished.
finalize_python <- function(env) {
  if (!reticulate::py_available(initialize = FALSE)) {
    return(invisible(NULL))
  }
  ns <- asNamespace("reticulate")
  finalized <- get0("is_python_finalized", envir = ns, mode = "function")
  finalize <- get0("py_finalize", envir = ns, mode = "function")
  if (!is.null(finalize) && !(is.function(finalized) && isTRUE(finalized()))) {
    try(finalize(), silent = TRUE)
  }
  invisible(NULL)
}

# Import a vietquant sub-module on demand (reticulate caches imports).
py_mod <- function(name) {
  reticulate::import(paste0("vietquant.", name), convert = FALSE)
}

# Does `module` import and (optionally) expose `attr`? Never errors.
py_has <- function(module, attr = NULL) {
  if (!vq_available()) {
    return(FALSE)
  }
  isTRUE(tryCatch(py_r(bridge$has(module, attr)), error = function(e) FALSE))
}

#' Is the Python `vietquant` package available?
#'
#' Checks, without raising an error, whether `reticulate` can find a Python
#' that has `vietquant` installed. Use [vq_install()] to set one up, or point
#' `reticulate` at an existing environment with `RETICULATE_PYTHON` or
#' [reticulate::use_virtualenv()] before the first call into the package.
#'
#' @return `TRUE` or `FALSE`.
#' @examples
#' vq_available()
#' @export
vq_available <- function() {
  isTRUE(tryCatch(reticulate::py_module_available("vietquant"), error = function(e) FALSE))
}

#' Install the Python `vietquant` package into a virtualenv
#'
#' Creates the virtualenv `envname` when it does not exist, installs
#' `vietquant` with the requested extras and activates it. Run it once, before
#' any other call in the session.
#'
#' @param envname Name or path of the virtualenv.
#' @param extras Extras to install. `"data"` (pandas, polars, pyarrow, duckdb)
#'   is needed for Parquet and SQL; `"rl"` adds the reinforcement-learning
#'   environment. Use `NULL` for the core only.
#' @param source Where pip gets the package: by default the matching GitHub
#'   release tag, or any pip URL. The path of a local checkout also works (it is
#'   passed to pip as a `file://` URL).
#' @param python Path to the Python (>= 3.11) used to create the virtualenv.
#' @param ... Passed on to [reticulate::virtualenv_create()].
#' @return The virtualenv name, invisibly.
#' @examples
#' \dontrun{
#' vq_install("r-vietquant", extras = c("data"))
#' }
#' @export
vq_install <- function(envname = "r-vietquant", extras = "data",
                       source = "git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0",
                       python = NULL, ...) {
  if (!reticulate::virtualenv_exists(envname)) {
    reticulate::virtualenv_create(envname, python = python, ...)
  }
  reticulate::virtualenv_install(envname, install_requirement(extras, source),
                                 ignore_installed = FALSE)
  reticulate::use_virtualenv(envname, required = TRUE)
  invisible(envname)
}

# The pip requirement `vietquant[extras] @ source`. pip rejects a bare path after "@", so a
# local directory becomes a file:// URL.
install_requirement <- function(extras, source) {
  local <- path.expand(source)
  if (dir.exists(local)) {
    local <- normalizePath(local, winslash = "/")
    source <- paste0("file://", if (startsWith(local, "/")) "" else "/", utils::URLencode(local))
  }
  name <- if (length(extras)) sprintf("vietquant[%s]", paste(extras, collapse = ",")) else "vietquant"
  paste(name, "@", source)
}

require_py <- function() {
  if (!vq_available()) {
    stop(
      "The Python package 'vietquant' was not found. ",
      "Run vq_install() or point reticulate at a Python that has it ",
      "(e.g. Sys.setenv(RETICULATE_PYTHON = \"/path/to/python\")).",
      call. = FALSE
    )
  }
  invisible(TRUE)
}

require_feature <- function(module, attr, what) {
  require_py()
  if (!py_has(module, attr)) {
    stop(
      what, " needs a newer Python 'vietquant' (missing ", module, ".", attr, "). ",
      "Update it with vq_install().",
      call. = FALSE
    )
  }
  invisible(TRUE)
}
