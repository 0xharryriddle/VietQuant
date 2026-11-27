"""Wall time per trial: ``vietquant.research.optimize`` (TPE) against Optuna's TPESampler.

    PYTHONPATH=src $EXT benchmarks/speed/bench_stops_optimize.py --date YYYY-MM-DD

One interpreter (the external environment, with Optuna, NumPy and the repository's ``src`` on
``PYTHONPATH``) runs both samplers on the same objective functions, so Python version and NumPy
are identical.  Both get the same search space, the same number of trials, ``n_startup=10`` random
trials, one trial at a time (no parallelism, no cache), and a fixed seed for timing.  The
objective's own time is measured inside the wrapper and subtracted to give the sampler overhead.

* ``analytic``: a cheap closed-form objective of 5 parameters (float, log-float, int, categorical),
  so the timing is almost all sampler and bookkeeping;
* ``backtest``: ``vietquant.fast.from_signals`` (SMA crossover + stops) on 1 x 5,000 bars, 4
  parameters: the objective costs milliseconds, as in a real search.

Quality is *not* a claim: the best objective value per seed is recorded for transparency only.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
import tomllib
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import stops_common as c  # noqa: E402
from bench_vietquant import RESULTS, machine_info  # noqa: E402

VQ_VERSION = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"][
    "version"
]
WARMUPS, RUNS = 1, 5
SEEDS = (0, 1, 2, 3, 4)
N_STARTUP = 10

SPACES = {
    "analytic": {
        "x0": {"type": "float", "low": -5.0, "high": 5.0},
        "x1": {"type": "float", "low": -5.0, "high": 5.0},
        "lr": {"type": "float", "low": 1e-3, "high": 1.0, "log": True},
        "n": {"type": "int", "low": 1, "high": 50},
        "mode": {"type": "categorical", "choices": ["a", "b", "c"]},
    },
    "backtest": {
        "fast": {"type": "int", "low": 5, "high": 40},
        "slow": {"type": "int", "low": 45, "high": 200},
        "sl": {"type": "float", "low": 0.01, "high": 0.08},
        "tp": {"type": "float", "low": 0.02, "high": 0.20},
    },
}
TRIALS = {"analytic": 200, "backtest": 100}


def analytic(p: dict[str, Any]) -> float:
    bonus = {"a": 0.0, "b": 0.5, "c": -0.5}[p["mode"]]
    return (
        -((p["x0"] - 1.0) ** 2)
        - (p["x1"] + 2.0) ** 2
        - (np.log10(p["lr"]) + 1.5) ** 2
        - 0.01 * (p["n"] - 17) ** 2
        + bonus
    )


def make_backtest() -> Any:
    from vietquant.fast import Panel, StopSpec, from_signals

    data = c.load()
    panel = Panel.from_arrays(data["open"], data["close"], high=data["high"], low=data["low"])
    close = data["close"]

    def backtest(p: dict[str, Any]) -> float:
        entries, exits = c.sma_cross(close[:, 0], int(p["fast"]), int(p["slow"]))
        result = from_signals(
            panel,
            entries[:, None],
            exits[:, None],
            size=0.5,
            stops=StopSpec(sl=float(p["sl"]), tp=float(p["tp"])),
            keep_weights=False,
        )
        sharpe = float(result.metrics()["sharpe"][0])
        return sharpe if np.isfinite(sharpe) else -10.0

    return backtest


class Timed:
    """Wraps an objective and accumulates the time spent in it."""

    def __init__(self, fn: Any) -> None:
        self.fn, self.seconds, self.calls = fn, 0.0, 0

    def __call__(self, params: dict[str, Any]) -> float:
        start = time.perf_counter()
        value = float(self.fn(params))
        self.seconds += time.perf_counter() - start
        self.calls += 1
        return value


def run_vietquant(name: str, fn: Any, n_trials: int, seed: int) -> tuple[float, float, float]:
    from vietquant.research.optimize import optimize

    timed = Timed(fn)
    start = time.perf_counter()
    result = optimize(
        timed,
        SPACES[name],
        sampler={"name": "tpe", "n_startup": N_STARTUP},
        n_trials=n_trials,
        seed=seed,
    )
    total = time.perf_counter() - start
    assert timed.calls == n_trials, (timed.calls, n_trials)
    return total, timed.seconds, result.best_score


def run_optuna(name: str, fn: Any, n_trials: int, seed: int) -> tuple[float, float, float]:
    import optuna

    space = SPACES[name]
    timed = Timed(fn)

    def objective(trial: Any) -> float:
        params = {}
        for key, dim in space.items():
            if dim["type"] == "float":
                params[key] = trial.suggest_float(
                    key, dim["low"], dim["high"], log=dim.get("log", False)
                )
            elif dim["type"] == "int":
                params[key] = trial.suggest_int(key, dim["low"], dim["high"])
            else:
                params[key] = trial.suggest_categorical(key, dim["choices"])
        return timed(params)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    start = time.perf_counter()
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=N_STARTUP),
    )
    study.optimize(objective, n_trials=n_trials)
    total = time.perf_counter() - start
    assert timed.calls == n_trials
    return total, timed.seconds, float(study.best_value)


def bench(name: str, fn: Any, runner: Any) -> dict[str, Any]:
    n_trials = TRIALS[name]
    for _ in range(WARMUPS):
        runner(name, fn, n_trials, 0)
    runs = [runner(name, fn, n_trials, 0) for _ in range(RUNS)]
    totals = [r[0] for r in runs]
    best = min(runs[:3], key=lambda r: r[0])
    return {
        "n_trials": n_trials,
        "total_runs_seconds": totals,
        "best_of_3_total_seconds": best[0],
        "median_of_5_total_seconds": statistics.median(totals),
        "per_trial_ms_best_of_3": 1000 * best[0] / n_trials,
        "objective_seconds_in_best_run": best[1],
        "sampler_overhead_per_trial_ms": 1000 * (best[0] - best[1]) / n_trials,
        "best_value_by_seed": {str(s): runner(name, fn, n_trials, s)[2] for s in SEEDS},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--date", default=datetime.now(UTC).strftime("%Y-%m-%d"))
    args = parser.parse_args()
    load_start = os.getloadavg()

    objectives = {"analytic": analytic, "backtest": make_backtest()}
    rows = []
    for name, fn in objectives.items():
        for label, runner in (
            ("VietQuant optimize (tpe)", run_vietquant),
            ("Optuna TPESampler", run_optuna),
        ):
            rows.append({"objective": name, "framework": label, **bench(name, fn, runner)})
            print(f"done {name} {label}", file=sys.stderr)
    report = {
        "date": args.date,
        "command": " ".join([os.path.basename(sys.executable), *sys.argv]),
        "machine": {**machine_info(), "load_average_end": os.getloadavg()},
        "python": platform.python_version(),
        "versions": {
            "vietquant": f"{VQ_VERSION} (source tree, PYTHONPATH=src)",
            "optuna": metadata.version("optuna"),
            "numpy": np.__version__,
        },
        "protocol": {
            "warmups": WARMUPS,
            "timed_runs": RUNS,
            "seed_for_timing": 0,
            "quality_seeds": list(SEEDS),
            "n_startup": N_STARTUP,
        },
        "rows": rows,
    }
    report["machine"]["load_average_start"] = list(load_start)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"stops-optimize-{args.date}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "| objective | framework | trials | best of 3 (s) | ms/trial | objective (s) | "
        "sampler overhead (ms/trial) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['objective']} | {r['framework']} | {r['n_trials']} | "
            f"{r['best_of_3_total_seconds']:.3f} | {r['per_trial_ms_best_of_3']:.2f} | "
            f"{r['objective_seconds_in_best_run']:.3f} | "
            f"{r['sampler_overhead_per_trial_ms']:.2f} |"
        )
    (RESULTS / f"stops-optimize-{args.date}.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))
    print(f"wrote {path}", file=sys.stderr)


if __name__ == "__main__":
    main()
