"""``vietquant audit …``: check a strategy for look-ahead and for warm-up dependence.

``audit lookahead CONFIG`` backtests the lab config, then re-runs it on data truncated at sampled
decision times and compares the decisions (:func:`vietquant.research.lookahead.audit_lookahead`).
The report shows the checked and unchecked order and quiet times and whether the check was sampled
or exhaustive; a pass covers only the checked times.
``audit recursive CONFIG`` compares features computed from short windows with the full-history
value (:func:`vietquant.research.lookahead.audit_recursive`).  ``CONFIG`` is the JSON accepted by
``vietquant lab backtest`` (``data``, ``strategy``, ``account``, ``costs``, ...).

Exit codes: 0 pass, 1 biased, 3 inconclusive (too few orders or nothing checked; for
``recursive``, a feature that returned no value), 2 invalid input.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any

_EXIT = {"pass": 0, "biased": 1, "inconclusive": 3}
_WARMUP_PARAMS = ("warmup", "slow", "lookback", "window", "period", "span", "long")


def add_audit_parser(commands: argparse._SubParsersAction) -> None:
    """Register ``audit`` and its subcommands on the top-level parser."""
    audit = commands.add_parser(
        "audit", help="audit a strategy config for look-ahead bias and warm-up dependence"
    )
    actions = audit.add_subparsers(dest="audit_command", required=True)

    look = actions.add_parser(
        "lookahead", help="re-run a lab config on truncated data and compare decisions"
    )
    look.add_argument("config", type=Path, help="lab backtest JSON config")
    look.add_argument(
        "--n-signals",
        type=int,
        default=20,
        help="timestamps with orders to check; at least the number of them checks all",
    )
    look.add_argument(
        "--n-quiet",
        type=int,
        help="timestamps without orders to check (default N_SIGNALS // 4, at least 1); "
        "at least the number of them checks all",
    )
    look.add_argument("--min-signals", type=int, default=5, help="fewer order times: inconclusive")
    look.add_argument("--seed", type=int, default=0)
    look.add_argument("--tolerance", type=float, default=1e-9)
    look.add_argument("--json", action="store_true", help="print the report as JSON")

    rec = actions.add_parser(
        "recursive", help="compare features from short windows with the full-history value"
    )
    rec.add_argument("config", type=Path, help="lab backtest JSON config")
    rec.add_argument(
        "--warmup", type=int, help="declared warm-up bars (default: from the strategy)"
    )
    rec.add_argument(
        "--startups", default="50,100,200,500,1000", help="comma-separated window lengths"
    )
    rec.add_argument("--n-points", type=int, default=5, help="evaluation timestamps")
    rec.add_argument("--tolerance", type=float, default=1e-4, help="relative deviation allowed")
    rec.add_argument(
        "--indicator",
        action="append",
        default=[],
        metavar="NAME:PARAM",
        help="audit a built-in indicator on close (sma, ema, wma, rsi), e.g. ema:20; repeatable",
    )
    rec.add_argument(
        "--feature",
        metavar="MODULE:CALLABLE",
        help="audit a callable(MarketData) -> {name: last value} (imports your code)",
    )
    rec.add_argument("--json", action="store_true", help="print the report as JSON")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def run_audit(args: argparse.Namespace) -> int:
    """Dispatch an audit subcommand; invalid input exits 2 with a short message."""
    from vietquant.lab import LabConfigError

    try:
        return _HANDLERS[args.audit_command](args)
    except OSError as exc:
        from vietquant.cli.common import _file_error

        return _fail(_file_error(exc))
    except (LabConfigError, ValueError, TypeError, UnicodeError) as exc:
        return _fail(str(exc) or "invalid audit input")


def _load(path: Path) -> tuple[Any, ...]:
    from vietquant import lab
    from vietquant.backtest.strategy import build_strategy
    from vietquant.cli.lab import _read_config
    from vietquant.core.spec import resolve_file_params
    from vietquant.data.spec import load_data

    spec = _read_config(path)
    if not isinstance(spec, dict) or "data" not in spec or "strategy" not in spec:
        raise ValueError("config must be an object with 'data' and 'strategy'")
    base = path.parent
    loaded = load_data(spec["data"], base_dir=base)
    name, params = lab.strategy_spec(spec["strategy"])
    params = resolve_file_params(params, base)
    config = lab.backtest_config(spec, loaded.data.symbols, base_dir=base)
    instruments = loaded.instruments
    if config.markets:
        instruments = lab.with_market_instruments(instruments, config.markets)

    def factory(_data: Any) -> Any:
        return build_strategy(name, params)

    return loaded.data, instruments, config, factory, params


def _lookahead(args: argparse.Namespace) -> int:
    from vietquant.research.lookahead import audit_lookahead

    data, instruments, config, factory, _ = _load(args.config)
    report = audit_lookahead(
        factory,
        data,
        instruments,
        config,
        n_signals=args.n_signals,
        n_quiet=args.n_quiet,
        min_signals=args.min_signals,
        seed=args.seed,
        tolerance=args.tolerance,
    )
    print(json.dumps(report.to_dict(), allow_nan=False) if args.json else report)
    return _EXIT[report.status]


def _declared_warmup(params: dict[str, Any]) -> int | None:
    found = [
        v
        for k, v in params.items()
        if k in _WARMUP_PARAMS and isinstance(v, int) and not isinstance(v, bool) and v > 0
    ]
    return max(found) if found else None


def _recursive(args: argparse.Namespace) -> int:
    from vietquant.features import indicators
    from vietquant.research.lookahead import (
        audit_recursive,
        indicator_feature,
        strategy_feature,
    )

    data, instruments, config, factory, params = _load(args.config)
    try:
        startups = tuple(int(s) for s in args.startups.split(",") if s.strip())
    except ValueError:
        raise ValueError("--startups must be comma-separated integers") from None
    warmup = args.warmup if args.warmup is not None else _declared_warmup(params)
    if warmup is None:
        raise ValueError("give --warmup (the strategy declares no warm-up parameter)")
    features = []
    for spec in args.indicator:
        name, _, param = spec.partition(":")
        if name not in ("sma", "ema", "wma", "rsi") or not param.isdigit():
            raise ValueError(
                f"--indicator must be NAME:PARAM with NAME in sma, ema, wma, rsi: {spec!r}"
            )
        features.append((spec, indicator_feature(getattr(indicators, name), int(param))))
    if args.feature:
        module, _, attr = args.feature.partition(":")
        if not module or not attr:
            raise ValueError("--feature must be MODULE:CALLABLE")
        features.append((args.feature, getattr(importlib.import_module(module), attr)))
    if not features:
        features.append(("strategy", strategy_feature(factory, instruments, config)))
    status = "pass"
    outputs = []
    for label, feature in features:
        report = audit_recursive(
            feature,
            data,
            warmup=warmup,
            startups=startups,
            n_points=args.n_points,
            tolerance=args.tolerance,
        )
        if label == "strategy" and not report.fields:
            raise ValueError(
                "the strategy records no values with ctx.record; pass --indicator or --feature"
            )
        outputs.append((label, report))
    for worst in ("biased", "inconclusive"):
        if any(report.status == worst for _, report in outputs):
            status = worst
            break
    if args.json:
        print(json.dumps({label: r.to_dict() for label, r in outputs}, allow_nan=False))
    else:
        for label, report in outputs:
            print(f"[{label}]")
            print(report)
    return _EXIT[status]


_HANDLERS = {"lookahead": _lookahead, "recursive": _recursive}
