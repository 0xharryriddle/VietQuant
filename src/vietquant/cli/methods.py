"""``vietquant methods …``: the research methods on local CSV or Parquet files.

Every subcommand reads one or more tables (rows = periods), runs one method from
``docs/research-methods.md`` and prints a JSON summary; ``--out`` writes the per-row result
table as CSV.  Inputs are the caller's data: nothing here fetches market data.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from vietquant.cli.common import _file_error, _refuse_input_overwrite
from vietquant.distribution import extra_install_command

_INDEX_COLUMNS = ("ts", "timestamp", "date", "t")


def add_methods_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``methods`` and its subcommands on the top-level parser."""
    methods = commands.add_parser(
        "methods", help="conformal VaR, forecast tests, factor tests, learned portfolios, rough vol"
    )
    actions = methods.add_subparsers(dest="methods_command", required=True)

    var = actions.add_parser(
        "conformal-var", help="adaptive conformal Value-at-Risk with a Kupiec backtest"
    )
    var.add_argument("data_file", type=Path, help="CSV or Parquet with a return column")
    var.add_argument("--column", default="ret", help="return column (default: ret)")
    var.add_argument("--level", type=float, default=0.99)
    var.add_argument("--gamma", type=float, default=0.005)
    var.add_argument("--window", type=int, default=250, help="calibration window (0: expanding)")
    var.add_argument("--warmup", type=int, default=250)
    var.add_argument("--out", type=Path, help="write the per-period table as CSV")

    fc = actions.add_parser(
        "forecast-compare", help="out-of-sample R² of two forecasts and a Diebold–Mariano test"
    )
    fc.add_argument("data_file", type=Path)
    fc.add_argument("--actual", required=True, help="realised value column")
    fc.add_argument("--a", required=True, dest="forecast_a", help="first forecast column")
    fc.add_argument("--b", required=True, dest="forecast_b", help="second forecast column")
    fc.add_argument("--horizon", type=int, default=1)
    fc.add_argument("--loss", choices=("squared", "absolute"), default="squared")

    zoo = actions.add_parser(
        "factor-test", help="Feng–Giglio–Xiu double-selection test of candidate factors"
    )
    zoo.add_argument("assets", type=Path, help="test-asset returns, one column per asset")
    zoo.add_argument("--candidates", type=Path, required=True, help="candidate factor returns")
    zoo.add_argument("--controls", type=Path, required=True, help="control factor returns")
    zoo.add_argument(
        "--inference", choices=("asymptotic", "bootstrap", "none"), default="asymptotic"
    )
    zoo.add_argument("--lags", type=int, help="Newey–West lags (default ⌊4 (T/100)^{2/9}⌋)")
    zoo.add_argument("--n-boot", type=int, default=200)
    zoo.add_argument("--block", type=int, default=12)
    zoo.add_argument("--folds", type=int, default=5)
    zoo.add_argument("--seed", type=int, default=0)
    zoo.add_argument("--out", type=Path, help="write the per-factor table as CSV")

    lp = actions.add_parser(
        "learn-portfolio", help="cost-aware portfolio learned from signals (Jensen et al.)"
    )
    lp.add_argument("panel", type=Path, help="long panel: symbol, ts, signals and the label")
    lp.add_argument("--signals", required=True, help="comma-separated signal columns")
    lp.add_argument("--label", default="fwd_ret_1")
    lp.add_argument("--train-end", required=True, help="ISO timestamp ending the training window")
    lp.add_argument("--cost", type=float, default=0.02)
    lp.add_argument("--risk-aversion", type=float, default=10.0)
    lp.add_argument("--random-features", type=int, default=0)
    lp.add_argument("--cost-scale", help="column that scales the cost per asset and period")
    lp.add_argument("--seed", type=int, default=0)
    lp.add_argument("--annualize", type=int, default=252)
    lp.add_argument("--out", type=Path, help="write the per-period performance as CSV")

    rough = actions.add_parser("roughness", help="estimate the roughness exponent H")
    rough.add_argument("data_file", type=Path)
    rough.add_argument("--column", required=True, help="volatility column (positive values)")
    rough.add_argument("--log", action="store_true", help="the column already holds log-volatility")
    rough.add_argument("--max-lag", type=int, default=30)

    rb = actions.add_parser("rough-bergomi", help="simulate rough Bergomi price and variance paths")
    rb.add_argument("--steps", type=int, default=252)
    rb.add_argument("--paths", type=int, default=1)
    rb.add_argument("--hurst", type=float, default=0.1)
    rb.add_argument("--eta", type=float, default=1.9)
    rb.add_argument("--rho", type=float, default=-0.9)
    rb.add_argument("--xi0", type=float, default=0.04)
    rb.add_argument("--dt", type=float, default=1.0 / 252.0)
    rb.add_argument("--seed", type=int, default=0)
    rb.add_argument("--out", type=Path, help="write path, step, price, variance as CSV")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_methods(args: argparse.Namespace) -> int:
    """Dispatch a methods subcommand; invalid input exits 2 with a short message."""
    from vietquant.data.frames import DataError

    try:
        inputs = ["data_file", "assets", "candidates", "controls", "panel"]
        _refuse_input_overwrite(args, inputs, ["out"])
        return _HANDLERS[args.methods_command](args)
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] == "pyarrow":
            return _fail(f"Parquet input needs optional packages: {extra_install_command('data')}")
        raise
    except OSError as exc:
        return _fail(_file_error(exc))
    except DataError as exc:
        return _fail(str(exc))
    except (ValueError, TypeError) as exc:
        return _fail(str(exc) or "invalid input")


def _print(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, allow_nan=False, sort_keys=True, default=str))


def _number(value: object, where: str) -> float:
    try:
        out = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise ValueError(f"{where}: {value!r} is not a number") from None
    if not math.isfinite(out):
        raise ValueError(f"{where}: values must be finite")
    return out


def _column(path: Path, name: str) -> list[float]:
    from vietquant.data.io import read_table

    table = read_table(path)
    if name not in table:
        raise ValueError(f"{path.name} has no column {name!r}")
    return [_number(v, f"{path.name}:{name}") for v in table[name]]


def _matrix(path: Path) -> dict[str, list[float]]:
    """Numeric columns of a wide table; an index column (``ts``, ``date``, ...) is dropped."""
    from vietquant.data.io import read_table

    table = read_table(path)
    names = [c for c in table.columns if c not in _INDEX_COLUMNS]
    if not names:
        raise ValueError(f"{path.name} has no data columns")
    return {c: [_number(v, f"{path.name}:{c}") for v in table[c]] for c in names}


def _instant(text: str, where: str) -> datetime:
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"{where} must be an ISO-8601 timestamp with an offset") from None
    if stamp.utcoffset() is None:
        raise ValueError(f"{where} must carry a UTC offset")
    return stamp


def _conformal_var(args: argparse.Namespace) -> int:
    from vietquant.stats.conformal import adaptive_conformal_var

    result = adaptive_conformal_var(
        _column(args.data_file, args.column),
        level=args.level,
        gamma=args.gamma,
        window=None if args.window == 0 else args.window,
        warmup=args.warmup,
    )
    if args.out is not None:
        result.table.to_csv(args.out)
    _print(
        {
            "level": result.level,
            "expected": result.expected,
            "gamma": result.gamma,
            "n_scored": result.n_scored,
            "exceed_rate": result.exceed_rate,
            "kupiec_lr": result.kupiec_lr,
            "kupiec_pvalue": result.kupiec_pvalue,
        }
    )
    return 0


def _forecast_compare(args: argparse.Namespace) -> int:
    from vietquant.data.io import read_table
    from vietquant.stats.forecast import diebold_mariano, oos_r2

    table = read_table(args.data_file)
    cols = (args.actual, args.forecast_a, args.forecast_b)
    for c in cols:
        if c not in table:
            raise ValueError(f"{args.data_file.name} has no column {c!r}")
    rows = [r for r in table.rows() if all(r[c] is not None for c in cols)]
    if not rows:
        raise ValueError("no row has all three columns")
    y, a, b = ([_number(r[c], c) for r in rows] for c in cols)
    dm = diebold_mariano(y, a, b, horizon=args.horizon, loss=args.loss)
    _print(
        {
            "n": len(rows),
            "oos_r2_a": oos_r2(y, a),
            "oos_r2_b": oos_r2(y, b),
            "dm_statistic": dm.statistic,
            "dm_pvalue": dm.pvalue,
            "mean_loss_diff": dm.mean_diff,
            "horizon": dm.horizon,
            "loss": dm.loss,
        }
    )
    return 0


def _factor_test(args: argparse.Namespace) -> int:
    from vietquant.portfolio.factor_zoo import double_selection

    result = double_selection(
        _matrix(args.assets),
        _matrix(args.candidates),
        _matrix(args.controls),
        folds=args.folds,
        inference=args.inference,
        lags=args.lags,
        n_boot=args.n_boot,
        block=args.block,
        seed=args.seed,
    )
    if args.out is not None:
        result.table.to_csv(args.out)
    _print(result.to_dict())
    return 0


def _learn_portfolio(args: argparse.Namespace) -> int:
    from vietquant.data.io import read_table
    from vietquant.portfolio.learned import learn_portfolio
    from vietquant.tables import Table

    signals = [s.strip() for s in args.signals.split(",") if s.strip()]
    raw = read_table(args.panel)
    for c in ("symbol", "ts", args.label, *signals):
        if c not in raw:
            raise ValueError(f"{args.panel.name} has no column {c!r}")
    numeric = [*signals, *([args.cost_scale] if args.cost_scale else [])]
    cols: dict[str, list[Any]] = {
        "symbol": list(raw["symbol"]),
        "ts": [_instant(str(v), "ts") for v in raw["ts"]],
        args.label: [None if v is None else _number(v, args.label) for v in raw[args.label]],
    }
    for c in numeric:
        if c not in raw:
            raise ValueError(f"{args.panel.name} has no column {c!r}")
        cols[c] = [None if v is None else _number(v, c) for v in raw[c]]
    fit = learn_portfolio(
        Table(cols),
        signals,
        args.label,
        train_end=_instant(args.train_end, "--train-end"),
        risk_aversion=args.risk_aversion,
        cost=args.cost,
        annualize=args.annualize,
        random_features=args.random_features,
        cost_scale=args.cost_scale,
        seed=args.seed,
    )
    if args.out is not None:
        fit.performance.to_csv(args.out)
    _print({"beta": fit.beta, "summary": fit.summary, "notes": list(fit.notes)})
    return 0


def _roughness(args: argparse.Namespace) -> int:
    from vietquant.synth.rough import roughness_exponent

    values = _column(args.data_file, args.column)
    if not args.log:
        if min(values) <= 0:
            raise ValueError("volatility must be positive (or pass --log for log-volatility)")
        values = [math.log(v) for v in values]
    if args.max_lag < 2:
        raise ValueError("--max-lag must be at least 2")
    result = roughness_exponent(values, lags=tuple(range(1, args.max_lag + 1)))
    _print({"hurst": result.hurst, "lags": list(result.lags), "moments": list(result.table.rows())})
    return 0


def _rough_bergomi(args: argparse.Namespace) -> int:
    from vietquant.synth.rough import rough_bergomi_paths
    from vietquant.tables import Table

    prices, variances = rough_bergomi_paths(
        args.steps,
        args.paths,
        random.Random(args.seed),
        dt=args.dt,
        hurst=args.hurst,
        eta=args.eta,
        rho=args.rho,
        xi0=args.xi0,
    )
    cols: dict[str, list[Any]] = {"path": [], "step": [], "price": [], "variance": []}
    for p, (ps, vs) in enumerate(zip(prices, variances, strict=True)):
        for i, (s, v) in enumerate(zip(ps, vs, strict=True)):
            cols["path"].append(p)
            cols["step"].append(i)
            cols["price"].append(s)
            cols["variance"].append(v)
    table = Table(cols, name="rough_bergomi")
    if args.out is not None:
        table.to_csv(args.out)
    else:
        sys.stdout.write(table.to_csv() or "")
    return 0


_HANDLERS = {
    "conformal-var": _conformal_var,
    "forecast-compare": _forecast_compare,
    "factor-test": _factor_test,
    "learn-portfolio": _learn_portfolio,
    "roughness": _roughness,
    "rough-bergomi": _rough_bergomi,
}
