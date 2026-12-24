"""``vietquant factor …``: evaluate an expression and mine factors with trial accounting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vietquant.cli.common import _file_error, _refuse_input_overwrite
from vietquant.cli.topn import add_topn_parser, run_topn
from vietquant.distribution import extra_install_command


def add_factor_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``factor`` and its subcommands on the top-level parser."""
    factor = commands.add_parser(
        "factor", help="evaluate a Qlib-style expression or mine factors into a study"
    )
    actions = factor.add_subparsers(dest="factor_command", required=True)

    ev = actions.add_parser("eval", help="evaluate one expression on a bars file")
    ev.add_argument("expression", help='for example "Mean($close, 5) / Mean($close, 20) - 1"')
    ev.add_argument("--data", type=Path, required=True, help="CSV or Parquet file of bars")
    ev.add_argument("--symbols", help="comma-separated subset of symbols")
    ev.add_argument(
        "--label", action="store_true", help="allow negative Ref (a label, not a feature)"
    )
    ev.add_argument(
        "--vwap",
        choices=("typical", "none"),
        default="none",
        help="'typical' stands (high+low+close)/3 in for $vwap",
    )
    ev.add_argument("--engine", choices=("auto", "python", "numpy"), default="auto")
    ev.add_argument("--cache", nargs="?", const="", metavar="DIR", help="use the disk cache")
    ev.add_argument("--tail", type=int, help="print only the last N rows")
    ev.add_argument("--out", type=Path, help="write CSV here instead of printing")
    ev.add_argument("--quantiles", type=int, default=5, help="quantiles for --html (default 5)")
    ev.add_argument(
        "--horizons", default="1,5,21", help="forward-return horizons in bars for --html"
    )
    ev.add_argument("--html", type=Path, help="write a self-contained factor dashboard")

    mn = actions.add_parser("mine", help="propose, score and record candidate expressions")
    mn.add_argument("--data", type=Path, required=True, help="CSV or Parquet file of bars")
    mn.add_argument("--study", required=True, help="study that counts every candidate")
    mn.add_argument("--store", type=Path, help="experiment database (default: the shared one)")
    mn.add_argument("--proposer", choices=("grammar_random", "mutate"), default="grammar_random")
    mn.add_argument("--seed", type=int, default=0)
    mn.add_argument("--rounds", type=int, default=50)
    mn.add_argument("--batch", type=int, default=8, help="proposals per round")
    mn.add_argument("--depth", type=int, default=3, help="maximum expression depth")
    mn.add_argument("--metric", choices=("rank_ic", "ic_ir", "sharpe"), default="rank_ic")
    mn.add_argument("--horizon", type=int, default=1, help="forward return horizon in bars")
    mn.add_argument("--holdout", type=float, help="fraction of the last bars kept out of search")
    mn.add_argument("--min-names", type=int, default=5)
    mn.add_argument("--top", type=int, default=10)
    mn.add_argument("--engine", choices=("auto", "python", "numpy"), default="auto")
    mn.add_argument("--json", action="store_true", help="print the full result as JSON")
    mn.add_argument("--out", type=Path, help="write the leaderboard CSV here")
    mn.add_argument("--html", type=Path, help="write the best expression's factor dashboard")

    add_topn_parser(actions)


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_factor(args: argparse.Namespace) -> int:
    """Dispatch a factor subcommand; invalid input exits 2 with a short message."""
    from vietquant.data.frames import DataError
    from vietquant.features.expr import ExprError
    from vietquant.research.study import StudyError

    if args.factor_command == "topn":
        return run_topn(args)

    try:
        return _HANDLERS[args.factor_command](args)
    except ModuleNotFoundError as exc:
        name = (exc.name or "").split(".")[0]
        if name in {"pandas", "polars", "pyarrow", "duckdb"}:
            return _fail(f"this command needs optional packages: {extra_install_command('data')}")
        if name == "numpy":
            return _fail(f"--engine numpy needs numpy: {extra_install_command('fast')}")
        raise
    except OSError as exc:
        return _fail(_file_error(exc))
    except (DataError, ExprError, StudyError, ValueError) as exc:
        return _fail(str(exc))


def _eval(args: argparse.Namespace) -> int:
    from vietquant.data.io import read_bars
    from vietquant.features.cache import ExprCache
    from vietquant.features.expr import compile_expr, compile_label

    if args.tail is not None and args.tail < 1:
        raise ValueError(f"--tail must be at least 1, got {args.tail}")
    _refuse_input_overwrite(args, ["data"], ["out", "html"])
    expr = (compile_label if args.label else compile_expr)(args.expression)
    data = read_bars(args.data)
    if args.html is not None:
        _factor_html(args, data, expr)
    symbols = args.symbols.split(",") if args.symbols else None
    vwap = "typical" if args.vwap == "typical" else None
    if args.cache is not None:
        cache = ExprCache(args.cache or None)
        table = cache.evaluate(expr, data, symbols, vwap=vwap, engine=args.engine)
    else:
        table = expr.evaluate(data, symbols, vwap=vwap, engine=args.engine)
    if args.tail is not None:
        n = len(table)
        table = table.select(*table.columns) if args.tail >= n else _tail(table, args.tail)
    if args.out is None:
        sys.stdout.write(table.to_csv() or "")
    else:
        table.to_csv(args.out)
    return 0


def _factor_html(args: argparse.Namespace, data, expr) -> None:
    from vietquant.viz import write_dashboard

    if args.label or args.symbols:
        raise ValueError(
            "--html needs a feature expression over every symbol: drop --label/--symbols"
        )
    horizons = [int(h) for h in args.horizons.split(",")]
    write_dashboard(_factor_page(data, expr, args.expression, horizons, args.quantiles), args.html)


def _factor_page(data, expr, text: str, horizons: list[int], quantiles: int) -> dict:
    from vietquant.app.endpoints import factor_table
    from vietquant.features import factor_report
    from vietquant.viz import factor_payload

    table = factor_table(data, expr, text, horizons, None)
    report = factor_report(table, text, horizons=horizons, quantiles=quantiles, extended=True)
    return factor_payload(report, table=table, title=f"Factor {text}")


def _tail(table, n: int):
    from vietquant.tables import Table

    return Table({c: table[c][-n:] for c in table.columns}, name=table.name)


def _mine(args: argparse.Namespace) -> int:
    from vietquant.analytics import resolve_periods_per_year
    from vietquant.data.io import read_bars
    from vietquant.research.mining import GrammarRandom, Mutator, mine
    from vietquant.research.study import Study

    _refuse_input_overwrite(args, ["data", "store"], ["out", "html"])
    data = read_bars(args.data)
    clock = resolve_periods_per_year(data.timeline, synthetic=False)  # a bar file is real data
    study = Study.open(args.study, path=args.store)
    if args.proposer == "grammar_random":
        proposer = GrammarRandom(args.seed, depth=args.depth, batch=args.batch)
    else:
        proposer = Mutator(
            args.seed,
            batch=args.batch,
            generator=GrammarRandom(args.seed + 1, depth=min(args.depth, 2), batch=args.batch),
        )
    result = mine(
        study,
        data,
        proposer,
        rounds=args.rounds,
        metric=args.metric,
        horizon=args.horizon,
        holdout=args.holdout,
        min_names=args.min_names,
        top=args.top,
        engine=args.engine,
        periods_per_year=clock.periods_per_year,
    )
    if args.out is not None:
        result.leaderboard.to_csv(args.out)
    if args.html is not None:
        from vietquant.features.expr import compile_expr
        from vietquant.viz import write_dashboard

        rows = list(result.leaderboard.rows())
        if not rows:
            raise ValueError("no expression scored, so there is nothing to put in --html")
        best = str(rows[0]["expr"])
        quantiles = max(2, min(5, len(data.symbols)))
        page = _factor_page(data, compile_expr(best), best, [args.horizon], quantiles)
        write_dashboard(page, args.html)
    if args.json:
        print(json.dumps(result.to_dict(), allow_nan=False, sort_keys=True, default=str))
        return 0
    print(
        f"study {study.name}: {result.n_recorded} candidates recorded "
        f"({result.n_invalid} invalid, {result.n_duplicates} duplicate), "
        f"{result.n_trials} trials in total, {result.report.eligibility}, "
        f"DSR diagnostic {result.report.verdict}"
    )
    for row in result.leaderboard.rows():
        dsr = "n/a" if row["dsr"] is None else f"{row['dsr']:.3f}"
        score = "n/a" if row["score"] is None else f"{row['score']:.4f}"
        print(f"{row['rank']:>3}  {args.metric}={score}  dsr={dsr}  {row['expr']}")
    for note in result.notes:
        print(f"note: {note}")
    return 0


_HANDLERS = {"eval": _eval, "mine": _mine}
