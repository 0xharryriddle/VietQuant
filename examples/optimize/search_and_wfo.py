"""Tutorial 22: search and walk-forward optimisation with every trial counted in one Study.

Run from the repository root:  python examples/optimize/search_and_wfo.py
"""

import json
import tempfile
from pathlib import Path

from vietquant.research.optimize import optimize, walk_forward_optimize
from vietquant.research.search import Space
from vietquant.research.splitter import Splitter
from vietquant.research.study import Study

here = Path(__file__).parent
config = json.load(open(here / "config.json"))
space = Space.from_spec(json.load(open(here / "space.json")))
study = Study.open(
    "py-search",
    path=str(Path(tempfile.mkdtemp()) / "research.db"),
    hypothesis="sma crossover on synthetic data",
)

for sampler in ("random", "tpe"):
    result = optimize(
        config, space, sampler=sampler, n_trials=30, objective="sharpe", seed=1, study=study
    )
    print(sampler, result.best_params, round(result.best_score, 3), "recorded:", result.n_recorded)

splitter = Splitter.rolling(252, 126, purge=5, embargo=2)
wf = walk_forward_optimize(
    config, space, splitter, sampler="random", n_trials=10, seed=1, study=study
)
print(
    "selection percentile",
    round(wf.selection_percentile, 2),
    "oos sharpe",
    round(wf.oos_metrics["sharpe"], 2),
)
print(study.report().format())
