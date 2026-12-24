"""One-config regime study: the whole "market regime detection" workflow as tables and a dashboard.

:func:`run_regime_study` takes a JSON-style config (see ``examples/lab/regime_study.json``) and
returns a :class:`RegimeStudy` with a JSON-safe ``summary``, a dict of :class:`Table` objects, a
``kind = "regime"`` dashboard ``payload`` and the ``data`` (``MarketData``) it ran on.

Config (unknown keys are rejected with the field name)::

    {"title": str, "data": {<same forms as lab backtests>}, "symbol": str, "seed": int,
     "periods_per_year": int,                        # omitted: inferred from the bar spacing
     "spec": {<RegimeSpec fields>},                  # shift >= 1 and full_sample false
     "acf": {"nlags": 40} | null,
     "indicators": ["realized_vol", "atr_pct", "garch", "efficiency_ratio", "adx",
                    "variance_ratio", "hurst", "regression_r2"],
     "hmm": {"n_states": 2, "features": ["ret", "vol"], "train_end": ISO} | null,
     "jump": {"n_states": 2, "jump_penalty": 50, "kinds": ["ret", "dd_log", "sortino"],
              "halflives": [5, 20, 60], "continuous": false, "train_end": ISO} | null,
     "strategies": {key: {"name": str, "params": {...}, "allow": [regime, ...],
                          "sizes": {regime: 0..1}, "adapt": {regime: params}, "allow_short": bool}},
     "trades": {"risk": "atr:14", "indicators": {name: feature spec}, "bins": 5,
                "heatmap": [x, y], "n_boot": 1000, "snooping": {..} | false} | null,
     "validation": {"indicator": feature spec, "percentile_window": 252, "qs": [...],
                    "first_is_end": ISO, "step": 252, "holdout_start": ISO | null,
                    "strategy": key, "random": {"n": 1000, "preserve": "spells"} | null,
                    "hysteresis": float, "min_duration": int} | null}

Strategy keys ``trend`` and ``reversion`` default ``allow`` to the trending / ranging regimes;
any other key must give ``allow``.  ``sizes`` defaults to 1 in allowed regimes and 0.25 elsewhere.
The ``market`` (buy-and-hold of the symbol) is always analysed next to the strategies and is
allowed in the two quiet regimes.

Causality
---------
Every section is causal unless it is explicitly labelled look-ahead: the ``lookahead`` section
(full-sample percentiles, same-bar regimes, HMM smoothed probabilities, the back-tracked
jump-model path), ``acf`` (a whole-sample descriptive statistic), and any HMM or jump model
fitted without ``train_end`` (parameters see all data).  The
validation holdout is evaluated once per process; a repeat with identical inputs and filter
returns the recorded result.
"""

from vietquant.regimes.study.common import RegimeStudy
from vietquant.regimes.study.config import DEMO_REGIME_STUDY
from vietquant.regimes.study.run import run_regime_study

__all__ = ["DEMO_REGIME_STUDY", "RegimeStudy", "run_regime_study"]
