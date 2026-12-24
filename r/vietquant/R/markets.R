# Venue rules: profiles, price bands and trading calendars (vietquant.markets).

#' List the venue profiles
#'
#' One row per market profile (Vietnam, US equities, crypto, FX, futures and
#' any custom profile registered in the Python process). The profiles encode
#' tick ladders, lot sizes, daily price bands, settlement and fees; see
#' [vq_market()] for the full description of one profile.
#'
#' @return A data frame with `id`, `name`, `currency`, `timezone`, `min_tick`,
#'   `lot_size`, `odd_lot_allowed`, `band_pct` (fractional daily limit, `NA`
#'   without one), `settlement_days`, `allow_short`, `commission_bps`,
#'   `sell_tax_bps`, `multiplier`, `margin` (`NA` when not margined),
#'   `order_types` (comma separated), `suspended`, `suspended_from` and
#'   `halt_reason` (`NA` while the market trades; `vn.hnx` reads suspended from
#'   2026-12-24, when its shares moved to HOSE). Decimal quantities arrive as
#'   doubles.
#' @examples
#' \dontrun{
#' vq_markets()[, c("id", "lot_size", "band_pct", "settlement_days")]
#' }
#' @export
vq_markets <- function() {
  require_feature("vietquant.markets", "get_market", "vq_markets()")
  columns_to_df(py_r(vq_try(bridge$markets_table())))
}

#' Describe one venue profile
#'
#' @param id Profile id, one of `vq_markets()$id` (for example `"vn.hose"`).
#' @return A named list from the profile's `describe()`: `id`, `name`,
#'   `currency`, `timezone`, `sessions`, the tick ladder `ticks` (pairs of
#'   lower bound and tick), `lot_size`, `band_pct`, `settlement_days`, `fees`,
#'   `order_types`, `multiplier`, `margin`, `notes`, `suspended`,
#'   `suspended_from` and `halt_reason`. Decimal values are character strings,
#'   so they stay exact.
#' @examples
#' \dontrun{
#' vq_market("vn.hose")$lot_size
#' }
#' @export
vq_market <- function(id) {
  require_feature("vietquant.markets", "get_market", "vq_market()")
  py_r(vq_try(bridge$market_describe(check_string(id, "id"))))
}

#' Daily price limits of a market
#'
#' The floor and ceiling around a reference price, rounded inward to the
#' venue's tick grid as exchanges publish them.
#'
#' @param id Profile id. Markets without a daily price band raise `vq_error`.
#' @param reference Positive reference price, a number or a decimal string.
#' @return A named numeric vector `c(floor = , ceiling = )`.
#' @examples
#' \dontrun{
#' vq_price_limits("vn.hose", 25.35)
#' }
#' @export
vq_price_limits <- function(id, reference) {
  require_feature("vietquant.markets", "get_market", "vq_price_limits()")
  if (!(length(reference) == 1L && (is.character(reference) ||
        (is.numeric(reference) && is.finite(reference))))) {
    stop("`reference` must be one price (a number or a decimal string)", call. = FALSE)
  }
  out <- py_r(vq_try(
    bridge$price_limits(check_string(id, "id"), as.character(reference))
  ))
  c(floor = out$floor, ceiling = out$ceiling)
}

#' Trading days of a market
#'
#' Days in `[start, end]` on which the market's calendar is open (weekmask,
#' holidays and, where modelled, special rules).
#'
#' @param id Profile id.
#' @param start,end `Date` objects, ISO dates (`"2025-01-01"`) or `POSIXct` (the
#'   calendar day in the object's own time zone); both bounds are included.
#' @return A `Date` vector.
#' @examples
#' \dontrun{
#' vq_trading_days("vn.hose", "2025-01-27", "2025-02-07")
#' }
#' @export
vq_trading_days <- function(id, start, end) {
  require_feature("vietquant.markets", "get_market", "vq_trading_days()")
  days <- vq_try(bridge$trading_days(
    check_string(id, "id"), check_date(start, "start"), check_date(end, "end")
  ))
  days <- unlist(py_r(days))
  if (is.null(days)) as.Date(character()) else as.Date(days)
}

check_string <- function(x, what) {
  if (!(is.character(x) && length(x) == 1L && !is.na(x))) {
    stop("`", what, "` must be a single string", call. = FALSE)
  }
  x
}

check_date <- function(x, what) {
  d <- tryCatch(local_date(x), error = function(e) NA)
  if (length(d) != 1L || is.na(d)) {
    stop("`", what, "` must be a Date or an ISO date string", call. = FALSE)
  }
  format(d, "%Y-%m-%d")
}
