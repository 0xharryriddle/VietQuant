"""``vietquant factor topn``: model top-N picks against an index, after costs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vietquant.cli.common import _file_error, _refuse_input_overwrite

_VARIANTS = "daily,topk_drop,buffer,max_turnover"


def add_topn_parser(actions: argparse._SubParsersAction) -> None:
    """Register ``topn`` on the ``factor`` subcommands."""
    topn = actions.add_parser(
        "topn",
        help="compare daily, top-k-dropout, buffered and turnover-capped top-N model picks "
        "with the index, after costs",
        description="Walk-forward Alpha158 predictions are made once, then every variant trades "
        "the same predictions through the event engine with the same costs. Needs the ml extra "
        "(numpy and the model's package). Results are simulations on the bars given.",
    )
    source = topn.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--bars",
        type=Path,
        help="CSV of daily bars: symbol, ts (or timestamp), open, high, low, close, volume; "
        "prices adjusted for splits and dividends",
    )
    source.add_argument(
        "--synthetic", action="store_true", help="seeded offline bars and an equal-weight index"
    )
    bench = topn.add_mutually_exclusive_group()
    bench.add_argument("--benchmark", type=Path, help="CSV of the index's bars (one symbol)")
    bench.add_argument(
        "--benchmark-symbol", help="a symbol of --bars that is the index (it is not traded)"
    )
    topn.add_argument("--top", type=int, default=20, help="names held (default 20)")
    topn.add_argument(
        "--variants",
        default=_VARIANTS,
        help=f"comma-separated, from {_VARIANTS} (default: all four)",
    )
    topn.add_argument("--n-drop", type=int, default=2, help="topk_drop swaps per bar (default 2)")
    topn.add_argument("--buffer", type=int, default=10, help="buffer rank band (default 10)")
    topn.add_argument(
        "--max-turnover",
        type=float,
        default=0.10,
        help="max_turnover cap, one-way fraction of the book per bar (default 0.10)",
    )
    topn.add_argument(
        "--model",
        default="lightgbm",
        help="model name (default lightgbm); random is a noise control",
    )
    topn.add_argument(
        "--label-norm",
        choices=("cs_rank", "none"),
        default="cs_rank",
        help="train on the cross-sectional rank of the label (default) or the raw return",
    )
    topn.add_argument("--commission-bps", type=float, default=5.0, help="per side (default 5)")
    topn.add_argument("--slippage-bps", type=float, default=5.0, help="per side (default 5)")
    topn.add_argument("--initial-cash", default="100000000", help="starting cash (default 1e8)")
    topn.add_argument("--gross", type=float, default=0.99, help="invested fraction (default 0.99)")
    topn.add_argument("--start", help="first out-of-sample day (YYYY-MM-DD); earlier bars train")
    topn.add_argument("--end", help="last day used (YYYY-MM-DD)")
    topn.add_argument("--test-size", type=int, default=63, help="bars per refit (default 63)")
    topn.add_argument("--embargo", type=int, default=5, help="embargo bars (default 5)")
    topn.add_argument(
        "--synthetic-symbols", type=int, default=30, help="symbols with --synthetic (default 30)"
    )
    topn.add_argument(
        "--synthetic-periods", type=int, default=900, help="bars with --synthetic (default 900)"
    )
    topn.add_argument(
        "--seed",
        type=int,
        default=0,
        help="seed of --synthetic bars and of --model random (default 0)",
    )
    topn.add_argument("--json", type=Path, metavar="OUT", help="write the full study as JSON")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_topn(args: argparse.Namespace) -> int:
    """Run the study; invalid input or a missing extra exits 2 with a short message."""
    from vietquant.data.frames import DataError

    try:
        return _topn(args)
    except ModuleNotFoundError as exc:
        name = (exc.name or "").split(".")[0]
        if name in {"numpy", "sklearn", "lightgbm", "xgboost", "catboost", "torch"}:
            return _fail(str(exc))
        raise
    except OSError as exc:
        return _fail(_file_error(exc))
    except (DataError, ValueError) as exc:
        return _fail(str(exc))


def _topn(args: argparse.Namespace) -> int:
    from vietquant.ml.topn import TopNCosts, synthetic_bars, topn_study

    _refuse_input_overwrite(args, ["bars", "benchmark"], ["json"])
    names = [n for n in args.variants.split(",") if n]
    costs = TopNCosts(args.commission_bps, args.slippage_bps)
    instruments = None
    if args.synthetic:
        if args.benchmark is not None or args.benchmark_symbol is not None:
            raise ValueError("--synthetic brings its own index; drop --benchmark")
        bars, benchmark, instruments = synthetic_bars(
            args.synthetic_symbols, args.synthetic_periods, args.seed
        )
    else:
        from vietquant.data.io import read_bars

        bars = read_bars(args.bars)
        if args.benchmark is not None:
            benchmark = read_bars(args.benchmark)
        elif args.benchmark_symbol is not None:
            benchmark = args.benchmark_symbol
        else:
            raise ValueError("give --benchmark CSV or --benchmark-symbol (or use --synthetic)")
    study = topn_study(
        bars,
        benchmark,
        top=args.top,
        model=args.model,
        variants=names,
        n_drop=args.n_drop,
        buffer=args.buffer,
        max_turnover=args.max_turnover,
        costs=costs,
        initial_cash=args.initial_cash,
        gross=args.gross,
        start=args.start,
        end=args.end,
        test_size=args.test_size,
        embargo=args.embargo,
        label_norm=args.label_norm,
        seed=args.seed,
        instruments=instruments,
    )
    print(study.render())
    if args.json is not None:
        args.json.write_text(json.dumps(study.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0
