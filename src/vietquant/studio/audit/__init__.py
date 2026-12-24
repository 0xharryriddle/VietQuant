"""B2B strategy audit: a statistical review of a trade log or a return series.

A fund, a quant desk or a seller of retail strategies hands over executed or back-tested trades
(``symbol, entry_date, exit_date, side, quantity, entry_price, exit_price[, fees]``, prices in
VND) and/or a daily return series (``date, return[, benchmark]``, fractions).  :func:`audit`
returns a :class:`~vietquant.studio.facts.FactSheet` (kind ``"audit"``); :func:`audit_article`
writes a bilingual professional report from it, :func:`audit_charts` draws the evidence and
:func:`build_audit_report` packs a verified bundle.

What is measured
----------------
* Performance: total and annualised return, volatility, Sharpe, Sortino, maximum drawdown and
  its duration, Calmar, skewness and kurtosis.
* Trade statistics: count, hit rate, payoff ratio, profit factor, expectancy, holding sessions.
* Significance: probabilistic Sharpe ratio (PSR, against zero), deflated Sharpe ratio (DSR) for
  the declared ``n_trials``, stationary block-bootstrap Sharpe interval, minimum track record.
* Robustness: Sharpe by year, by market regime (two-state jump model on the index), cost
  sensitivity at 1x/2x/3x the fee schedule and the break-even cost multiple.
* Vietnam rule checks (needs ``dataset``): quantity multiple of the 100-share lot, price inside
  the day's floor-ceiling band and inside the day's low-high range, exit at least T+2 sessions
  after entry, fills on the hard side of a limit-locked price (buy at the ceiling, sell at the
  floor) flagged as possibly unfillable, short equity positions (not allowed on the cash market).

Return series used
------------------
1. ``returns`` given: used as is; the periods per year are inferred from the dates by
   :func:`vietquant.analytics.infer_periods_per_year` (monthly 12, weekly 52, daily 252, or 365
   when the dates include both Saturdays and Sundays, i.e. a 24/7 market; fewer than two
   dates fall back to 252).
2. Only ``trades`` plus ``dataset``: an equal-weight *daily* series.  Each open position gets
   weight ``1/N`` of the day; a day with no open position earns zero (cash).  Entry day return is
   ``close / entry_price - 1``, exit day ``exit_price / ref - 1``, other days ``close / ref - 1``
   (``ref`` is the exchange reference, already adjusted for ex-rights).  Fees are charged on the
   entry and exit days as a fraction of the position.
3. Only ``trades``: no daily series exists, so Sharpe-type statistics use per-trade net returns
   ordered by exit date, annualised by the observed trade frequency, and the equity curve
   compounds the trades sequentially.  The report says so.

Honest limits
-------------
* DSR needs the variance of Sharpe ratios across the trials, which a single log does not carry.
  Pass ``sr_variance`` (variance of the per-period Sharpe ratios of the tried variants) to use
  the real dispersion; without it the sampling variance of the reported Sharpe is used as an
  approximation and the report says so (fact ``dsr_basis``).  ``n_trials`` is the user's
  declaration: if it is understated, the DSR is overstated.
* Fees follow the venue schedule (commission per side, sale tax); a ``fees`` column in the
  trade log (VND, whole round trip) overrides it, scaled by the sensitivity multiple.  Minimum
  commissions, slippage and market impact are not modelled.
* The audit cannot verify that signals used only past information; the inputs are taken as given.
* The regime model is fitted on the whole index history of the dataset (labels are causal, the
  parameters are not).
"""

from __future__ import annotations

from vietquant.studio.audit.core import audit
from vietquant.studio.audit.engine import (
    BOOT_DRAWS,
    CHART_STEMS,
    CONFIDENCE,
    COST_MULTIPLES,
)
from vietquant.studio.audit.load import RETURN_COLUMNS, TRADE_COLUMNS, load_returns, load_trades
from vietquant.studio.audit.report import audit_charts, build_audit_report
from vietquant.studio.audit.text import audit_article

__all__ = [
    "BOOT_DRAWS",
    "CHART_STEMS",
    "CONFIDENCE",
    "COST_MULTIPLES",
    "RETURN_COLUMNS",
    "TRADE_COLUMNS",
    "audit",
    "audit_article",
    "audit_charts",
    "build_audit_report",
    "load_returns",
    "load_trades",
]
