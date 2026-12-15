"""Lab orchestration: JSON configs → simulations → analytics → dashboard payloads.

This is the only lab package that knows every subsystem.  Producers
(``vietquant.backtest``, ``vietquant.market.flow``) and consumers (``vietquant.analytics``,
``vietquant.viz``) stay independent of each other; the mapping between them lives here,
together with the strict config parsing shared by the CLI, the local JSON tool, the live
server and ``vietquant app``.  Names not built in resolve through :mod:`vietquant.plugins`.

* :mod:`~vietquant.lab.config`: the backtest config → engine settings, strategy and analysis.
* :mod:`~vietquant.lab.untrusted`: guards for configs from callers that do not own the machine.
* :mod:`~vietquant.lab.macro`: the ``macro`` block, risk-free series and report currency.
* :mod:`~vietquant.lab.regime`: the ``regime`` block and regime-gated runs.
* :mod:`~vietquant.lab.run`: run a config and its parameter sweep.
* :mod:`~vietquant.lab.summary`: summaries and the ``backtest`` dashboard payload.
* :mod:`~vietquant.lab.book`: order-book runs and streamed frames; the ``orderbook`` payload is
  built by :mod:`vietquant.market.payload`.
* :mod:`~vietquant.lab.dataset`: the ``dataset`` dashboard payload.
* :mod:`~vietquant.lab.demo`: the bundled demo dashboards.

The strict parsers the engines share live below the lab: :mod:`vietquant.core.spec` (primitives,
:class:`LabConfigError`), :mod:`vietquant.data.spec` (``data`` blocks),
:mod:`vietquant.backtest.spec` (engine components) and :mod:`vietquant.market.spec`
(order-book configs).
"""

from __future__ import annotations

from vietquant.core.payload import SIMULATION_WARNING
from vietquant.core.spec import LabConfigError
from vietquant.lab.book import (
    BookRun,
    evaluate_market_making,
    run_book,
    simulate_book,
    stream_frames,
)
from vietquant.lab.config import (
    backtest_config,
    strategy_catalog,
    strategy_spec,
    with_market_instruments,
)
from vietquant.lab.dataset import dataset_payload
from vietquant.lab.demo import DEMO_BACKTESTS, DEMO_BOOK, demo_dataset_payload, run_demo
from vietquant.lab.run import BacktestRun, run_backtest_config, run_sweep
from vietquant.lab.summary import (
    backtest_payload,
    momentum_factor_panel,
    summarize,
)
from vietquant.lab.untrusted import (
    SEARCH_BLOCKED_SEGMENTS,
    SEARCH_ROOTS,
    UNTRUSTED_FORBIDDEN_KEYS,
    UNTRUSTED_PATH_KEYS,
    check_search_name,
    contain_workspace_file,
    guard_untrusted_config,
    refuse_files,
)
from vietquant.market.payload import book_payload, frame_dict, trade_dict

__all__ = [
    "DEMO_BACKTESTS",
    "DEMO_BOOK",
    "SEARCH_BLOCKED_SEGMENTS",
    "SEARCH_ROOTS",
    "SIMULATION_WARNING",
    "UNTRUSTED_FORBIDDEN_KEYS",
    "UNTRUSTED_PATH_KEYS",
    "BacktestRun",
    "BookRun",
    "LabConfigError",
    "backtest_config",
    "backtest_payload",
    "book_payload",
    "check_search_name",
    "contain_workspace_file",
    "dataset_payload",
    "demo_dataset_payload",
    "evaluate_market_making",
    "frame_dict",
    "guard_untrusted_config",
    "momentum_factor_panel",
    "refuse_files",
    "run_backtest_config",
    "run_book",
    "run_demo",
    "run_sweep",
    "simulate_book",
    "strategy_catalog",
    "strategy_spec",
    "stream_frames",
    "summarize",
    "trade_dict",
    "with_market_instruments",
]
