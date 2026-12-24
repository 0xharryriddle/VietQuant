"""``vietquant hft study``: do order-book signals predict the next mid-price moves on a tape?

Reads an hft event tape (recorder JSONL, lake or CSV, or a seeded synthetic one), samples the
signals of :mod:`vietquant.hft.alpha` on a time grid, judges them out of sample at several
horizons, prints one table and writes a Research Card whose rule was fixed before the run.
:func:`add_study_parser` and :func:`run_study` are wired into ``vietquant hft`` by
:mod:`vietquant.cli.hft`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
import struct
import sys
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vietquant.card import ResearchCard
    from vietquant.hft.alpha import SignalPanel, StudyResult
    from vietquant.hft.asset import HftAsset
    from vietquant.hft.events import Event
    from vietquant.hft.markout import MarkoutReport

DEFAULT_HORIZONS = "100ms,1s,5s,30s"
# the names of vietquant.hft.alpha.SIGNALS, repeated so that building the parser (every
# ``vietquant`` call does) does not import the hft engine; a test keeps the two equal
_SIGNAL_NAMES = (
    "ofi",
    "ofi_ml",
    "queue_imbalance",
    "depth_imbalance",
    "microprice",
    "trade_imbalance",
    "hawkes",
)
_REF_SIGNAL_NAMES = ("ref_lead",)  # vietquant.hft.alpha.REF_SIGNALS
_SYNTHETIC = ("planted", "null", "flow", "lead_lag")
_PAPERS: tuple[dict[str, str], ...] = (
    {
        "title": "Cont, Kukanov and Stoikov (2014), The Price Impact of Order Book Events, "
        "Journal of Financial Econometrics 12(1), 47-88",
        "url": "https://doi.org/10.1093/jjfinec/nbt003",
    },
    {
        "title": "Xu, Gould and Howison (2019), Multi-Level Order-Flow Imbalance in a Limit Order "
        "Book, arXiv:1907.06230",
        "url": "https://arxiv.org/abs/1907.06230",
    },
    {
        "title": "Stoikov (2018), The micro-price: a high-frequency estimator of future prices, "
        "Quantitative Finance 18(12), 1959-1966",
        "url": "https://doi.org/10.1080/14697688.2018.1489139",
    },
    {
        "title": "Bacry, Mastromatteo and Muzy (2015), Hawkes Processes in Finance, Market "
        "Microstructure and Liquidity 1, 1550005",
        "url": "https://doi.org/10.1142/S2382626615500057",
    },
)


def add_study_parser(actions: argparse._SubParsersAction) -> None:
    """Register ``study`` on the ``hft`` subcommand group."""
    study = actions.add_parser(
        "study",
        help="test whether order-book signals predict forward mid returns, write a Research Card",
        description=(
            "Sample order-flow imbalance, queue imbalance, micro-price, trade-sign and Hawkes "
            "signals on a time grid, compare each with the forward mid-price return at several "
            "horizons in blocked out-of-sample folds with an embargo, and write a Research Card "
            "with the rejection rule that was fixed before the run."
        ),
    )
    study.add_argument(
        "tape",
        nargs="?",
        type=Path,
        help="recorder JSONL file or directory, lake root (with --instrument), or hft CSV",
    )
    study.add_argument(
        "--format", choices=("auto", "jsonl", "lake", "csv"), default="auto", help="tape format"
    )
    study.add_argument("--instrument", help="VENUE:SYMBOL to keep (required for a lake)")
    study.add_argument("--tick-size", help="price tick of the instrument (required for a tape)")
    study.add_argument("--lot-size", default="1", help="size lot of the instrument (default 1)")
    add_multiplier_argument(study)
    study.add_argument(
        "--synthetic",
        choices=_SYNTHETIC,
        help="use a seeded synthetic tape instead of TAPE: planted (known predictor), null "
        "(same book, no predictor), flow (Hawkes order-flow simulator) or lead_lag (a traded "
        "tape and a reference that leads it by --lag-ms)",
    )
    study.add_argument("--seed", type=int, default=0, help="seed of a synthetic tape")
    study.add_argument("--duration-s", type=float, default=600.0, help="synthetic tape length")
    study.add_argument("--strength", type=float, default=0.4, help="planted predictor strength")
    study.add_argument(
        "--lag-ms", type=float, default=200.0, help="lead of the lead_lag reference (default 200)"
    )
    study.add_argument(
        "--ref",
        type=Path,
        metavar="PATH",
        help="reference recording (recorder JSONL file or directory) of another venue or "
        "instrument: adds the ref_lead signal (needs --ref-instrument and --ref-tick-size)",
    )
    study.add_argument("--ref-instrument", help="VENUE:SYMBOL of the reference")
    study.add_argument("--ref-tick-size", help="price tick of the reference")
    study.add_argument("--ref-lot-size", default="1", help="size lot of the reference (default 1)")
    study.add_argument(
        "--signal",
        action="append",
        metavar="NAME",
        help="signal(s), repeat or comma-separate: all (default) or "
        f"{', '.join(_SIGNAL_NAMES + _REF_SIGNAL_NAMES)} (ref_lead needs a reference)",
    )
    study.add_argument(
        "--horizons",
        default=DEFAULT_HORIZONS,
        help=f"forward-return horizons, e.g. 100ms,1s,5s,30s (default {DEFAULT_HORIZONS})",
    )
    study.add_argument("--sample-ms", type=int, default=100, help="time grid step (default 100)")
    study.add_argument("--window-ms", type=int, default=1000, help="OFI / trade window")
    study.add_argument("--levels", type=int, default=5, help="levels of ofi_ml and depth_imbalance")
    study.add_argument(
        "--fit-s",
        type=float,
        help="calibration time of the micro-price and Hawkes fits (default min(300, 30%% of tape))",
    )
    study.add_argument("--folds", type=int, default=6, help="contiguous out-of-sample folds")
    study.add_argument("--embargo-ms", type=int, help="gap between folds (default: the horizon)")
    study.add_argument("--alpha", type=float, default=0.05, help="family-wise error level")
    study.add_argument(
        "--trade-fraction", type=float, default=0.2, help="top |signal| share traded"
    )
    study.add_argument("--taker-fee-bps", type=float, help="taker fee in bps of notional")
    study.add_argument(
        "--venue",
        help="take the taker fee of this venue's base tier from vietquant.hft.fees "
        "(hyperliquid or binance-usdm); --taker-fee-bps overrides",
    )
    study.add_argument(
        "--legs", type=int, default=1, choices=(1, 2), help="1 = enter, 2 = enter+exit"
    )
    study.add_argument(
        "--fills",
        type=Path,
        help="recorder JSONL with FillEvents: also print their markouts (maker/taker, size)",
    )
    study.add_argument("--no-audit", action="store_true", help="skip the look-ahead audit")
    study.add_argument(
        "--card", type=Path, metavar="OUT", help="write a Research Card (.json/.md/.html)"
    )
    study.add_argument("--json", type=Path, metavar="OUT", help="write the full result as JSON")


# --------------------------------------------------------------------------------- inputs
def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def parse_horizons(text: str) -> list[int]:
    """``"100ms,1s,5s"`` (a bare number is milliseconds) to milliseconds."""
    out = []
    for part in (p.strip() for p in text.split(",")):
        if not part:
            continue
        try:
            if part.endswith("ms"):
                value = Decimal(part[:-2])
            elif part.endswith("s"):
                value = Decimal(part[:-1]) * 1000
            else:
                value = Decimal(part)
        except InvalidOperation:
            raise ValueError(f"horizon {part!r} is not a number of ms or s") from None
        if not value.is_finite() or value <= 0 or value != value.to_integral_value():
            raise ValueError(f"horizon {part!r} must be a positive whole number of milliseconds")
        out.append(int(value))
    if not out:
        raise ValueError("no horizons given")
    return out


def parse_signals(values: list[str] | None, *, with_ref: bool = False) -> tuple[str, ...]:
    """The signal names of ``--signal``; ``all`` adds ``ref_lead`` when there is a reference."""
    from vietquant.hft.alpha import REF_SIGNALS, SIGNALS

    names = [n.strip() for v in (values or ["all"]) for n in v.split(",") if n.strip()]
    if "all" in names:
        return SIGNALS + REF_SIGNALS if with_ref else SIGNALS
    known = SIGNALS + REF_SIGNALS
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(f"unknown signal {unknown[0]!r}; choose from {', '.join(known)}")
    if not with_ref and any(n in REF_SIGNALS for n in names):
        raise ValueError("ref_lead needs a reference: give --ref (or --synthetic lead_lag)")
    return tuple(dict.fromkeys(names))


def load_ref(args: argparse.Namespace) -> tuple[list[Event], str] | None:
    """``(reference events, source)`` of ``--ref``, or ``None`` without one."""
    if args.ref is None:
        return None
    from vietquant.hft.asset import HftAsset
    from vietquant.hft.reference import load_ref_jsonl

    if args.synthetic:
        raise ValueError("--ref reads a recording; a synthetic tape brings its own (lead_lag)")
    if not args.ref_instrument or not args.ref_tick_size:
        raise ValueError("--ref needs --ref-instrument and --ref-tick-size")
    if not args.ref.exists():
        raise ValueError(f"{args.ref} does not exist")
    try:
        tick, lot = Decimal(args.ref_tick_size), Decimal(args.ref_lot_size)
    except InvalidOperation:
        raise ValueError("--ref-tick-size and --ref-lot-size must be decimal numbers") from None
    if not (tick.is_finite() and lot.is_finite() and tick > 0 and lot > 0):
        raise ValueError("--ref-tick-size and --ref-lot-size must be positive")
    asset = HftAsset(symbol=args.ref_instrument.split(":")[-1], tick_size=tick, lot_size=lot)
    events = load_ref_jsonl(args.ref, asset, instrument=args.ref_instrument)
    if not events:
        raise ValueError(f"the reference {args.ref} has no quotes for {args.ref_instrument}")
    return events, f"jsonl:{args.ref.name}:{args.ref_instrument}"


def _asset(args: argparse.Namespace) -> HftAsset:
    from vietquant.hft.asset import HftAsset

    if not args.tick_size:
        raise ValueError("--tick-size is required to convert a tape to ticks")
    try:
        tick, lot = Decimal(args.tick_size), Decimal(args.lot_size)
    except InvalidOperation:
        raise ValueError("--tick-size and --lot-size must be decimal numbers") from None
    if not (tick.is_finite() and lot.is_finite() and tick > 0 and lot > 0):
        raise ValueError("--tick-size and --lot-size must be positive")
    symbol = (args.instrument or "TAPE").split(":")[-1]
    return HftAsset(symbol, tick, lot, multiplier=contract_multiplier(args))


def add_multiplier_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--multiplier",
        help="contract multiplier (default: the known market's, 100000 for a VN30 future, else 1)",
    )


def contract_multiplier(
    args: argparse.Namespace, instruments: Iterable[str | None] = ()
) -> Decimal:
    """``--multiplier``, else that of the market the instrument is known to belong to (a VN30
    future: ``vn.vn30f``), else 1.  Without ``--instrument`` the ``instruments`` of the recording
    say which."""
    if args.multiplier is not None:
        try:
            value = Decimal(args.multiplier)
        except InvalidOperation:
            raise ValueError("--multiplier must be a decimal number") from None
        if not (value.is_finite() and value > 0):
            raise ValueError("--multiplier must be positive")
        return value
    names = {args.instrument} if args.instrument else {n for n in instruments if n}
    found = {_known_multiplier(n) for n in names}
    if len(found) > 1:
        raise ValueError(
            f"{', '.join(sorted(names))} have different contract multipliers; "
            "pass --instrument or --multiplier"
        )
    return found.pop() if found else Decimal(1)


def _known_multiplier(instrument: str) -> Decimal:
    symbol = instrument.rsplit(":", 1)[-1].upper()
    # VN30 futures: symbol types and contracts (VN30F1M, VN30F2612), KRX codes (41I1G4000)
    if symbol.startswith("VN30F") or (symbol.startswith("41I1") and len(symbol) == 9):
        from vietquant.markets import get_market

        return get_market("vn.vn30f").multiplier
    return Decimal(1)


def _detect_format(path: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    if path.is_dir():
        has_jsonl = any(path.rglob("*.jsonl")) or any(path.rglob("*.jsonl.gz"))
        return "jsonl" if has_jsonl else "lake"
    return "jsonl" if path.name.endswith((".jsonl", ".jsonl.gz")) else "csv"


def load_tape(
    args: argparse.Namespace,
) -> tuple[HftAsset, list[Event], str, tuple[list[Event], str] | None]:
    """``(asset, events, source, reference)`` of the tape the arguments name; ``reference`` is
    ``(events, source)`` of ``--ref`` or of a ``lead_lag`` tape, else ``None``."""
    if args.synthetic:
        from vietquant.hft.alpha import planted_events
        from vietquant.hft.data import synthetic_events

        if args.synthetic == "lead_lag":
            from vietquant.hft.reference import synthetic_lead_lag

            asset, events, ref = synthetic_lead_lag(
                seed=args.seed, duration_s=args.duration_s, lag_ms=args.lag_ms
            )
            source = f"synthetic(lead_lag, seed={args.seed}, lag={args.lag_ms:g} ms)"
            return asset, events, source, (ref.events, f"{source} reference")
        if args.synthetic == "flow":
            asset, events = synthetic_events(seed=args.seed, duration_s=args.duration_s)
        else:
            strength = args.strength if args.synthetic == "planted" else 0.0
            asset, events = planted_events(
                seed=args.seed, duration_s=args.duration_s, strength=strength
            )
        return asset, events, f"synthetic({args.synthetic}, seed={args.seed})", None
    if args.tape is None:
        raise ValueError("give a TAPE path or --synthetic")
    if not args.tape.exists():
        raise ValueError(f"{args.tape} does not exist")
    asset = _asset(args)
    ref = load_ref(args)
    fmt = _detect_format(args.tape, args.format)
    if fmt == "csv":
        from vietquant.hft.data import load_csv

        return asset, load_csv(args.tape, asset), f"csv:{args.tape.name}", ref
    if fmt == "jsonl":
        from vietquant.hft.data import load_jsonl

        return (
            asset,
            load_jsonl(args.tape, asset, instrument=args.instrument),
            f"jsonl:{args.tape.name}",
            ref,
        )
    if not args.instrument:
        raise ValueError("--instrument VENUE:SYMBOL is required to read a lake")
    from vietquant.hft.data import load_lake
    from vietquant.lake import Lake

    events = load_lake(Lake(args.tape), args.instrument, asset)
    return asset, events, f"lake:{args.instrument}", ref


def _taker_fee(args: argparse.Namespace) -> tuple[float, str]:
    """``(bps, where it came from)``: the flag, else the base tier of ``--venue``, else zero."""
    if args.taker_fee_bps is not None:
        return float(args.taker_fee_bps), "--taker-fee-bps"
    if args.venue:
        from vietquant.hft import fees

        tier = fees.fee_tier(args.venue)
        return float(tier.taker_bps), f"vietquant.hft.fees {args.venue} tier {tier.name}"
    return 0.0, "none given (0 bps)"


def tape_fingerprint(events: list[Event]) -> str:
    """SHA-256 of the integer content of a tape."""
    pack = struct.Struct("<7q").pack
    digest = hashlib.sha256()
    for e in events:
        digest.update(pack(*e))
    return digest.hexdigest()


def _period(events: list[Event]) -> str:
    times = [e.local_ts for e in events if e.local_ts >= 0]
    lo, hi = min(times), max(times)
    if lo > 10**17:  # a real clock; synthetic tapes start at zero
        iso = [
            datetime.fromtimestamp(t / 1e9, UTC).strftime("%Y-%m-%dT%H:%M:%SZ") for t in (lo, hi)
        ]
        return f"{iso[0]} to {iso[1]}"
    return f"tape time 0 to {(hi - lo) / 1e9:g} s"


# ------------------------------------------------------------------------------------- run
def _command(args: argparse.Namespace) -> str:
    parts = ["vietquant", "hft", "study"]
    if args.synthetic:
        parts += ["--synthetic", args.synthetic, "--seed", str(args.seed)]
        parts += ["--duration-s", f"{args.duration_s:g}"]
        if args.synthetic == "planted":
            parts += ["--strength", f"{args.strength:g}"]
        if args.synthetic == "lead_lag":
            parts += ["--lag-ms", f"{args.lag_ms:g}"]
    elif args.tape is not None:
        parts.append(str(args.tape))
        for flag, value in (
            ("--format", args.format if args.format != "auto" else None),
            ("--instrument", args.instrument),
            ("--tick-size", args.tick_size),
            ("--lot-size", args.lot_size if args.lot_size != "1" else None),
            ("--ref", args.ref),
            ("--ref-instrument", args.ref_instrument if args.ref else None),
            ("--ref-tick-size", args.ref_tick_size if args.ref else None),
            (
                "--ref-lot-size",
                args.ref_lot_size if args.ref and args.ref_lot_size != "1" else None,
            ),
        ):
            if value:
                parts += [flag, str(value)]
    for flag, value in (
        ("--signal", ",".join(args.signal) if args.signal else None),
        ("--horizons", args.horizons if args.horizons != DEFAULT_HORIZONS else None),
        ("--sample-ms", args.sample_ms if args.sample_ms != 100 else None),
        ("--window-ms", args.window_ms if args.window_ms != 1000 else None),
        ("--levels", args.levels if args.levels != 5 else None),
        ("--fit-s", args.fit_s),
        ("--folds", args.folds if args.folds != 6 else None),
        ("--embargo-ms", args.embargo_ms),
        ("--alpha", args.alpha if args.alpha != 0.05 else None),
        ("--trade-fraction", args.trade_fraction if args.trade_fraction != 0.2 else None),
        ("--taker-fee-bps", args.taker_fee_bps),
        ("--venue", args.venue),
        ("--legs", args.legs if args.legs != 1 else None),
    ):
        if value is not None:
            parts += [flag, str(value)]
    return " ".join(shlex.quote(p) for p in parts)


def run_study(args: argparse.Namespace) -> int:
    """Run ``hft study``; invalid input exits 2 with a short message."""
    try:
        return _study(args)
    except OSError as exc:
        return _fail(f"unable to read or write a file: {exc.strerror or exc}")
    except (ValueError, ArithmeticError, KeyError, json.JSONDecodeError) as exc:
        return _fail(f"invalid hft study input: {exc}")


def _study(args: argparse.Namespace) -> int:
    from vietquant import diagnostics as diag
    from vietquant.distribution import needs_agents
    from vietquant.hft.alpha import (
        SignalConfig,
        audit_causality,
        compute_signals,
        evaluate,
    )
    from vietquant.hft.markout import MidPath, executions_from_trades, markouts

    # The Research Card is built only when something asks for it: --card, or --json (which
    # records its id).  Without vietquant-agents the plain study still runs.
    wants_card = args.card is not None or args.json is not None
    metering: AbstractContextManager[Any] = nullcontext()
    if wants_card:
        with needs_agents("--card and --json (they record a Research Card)"):
            from vietquant.card import Meter
        metering = Meter()

    probe = diag.probe(__name__, "study")
    horizons = parse_horizons(args.horizons)
    fee_bps, fee_source = _taker_fee(args)
    with metering as meter, probe:
        asset, events, source, ref = load_tape(args)
        signals = parse_signals(args.signal, with_ref=ref is not None)
        ref_events = None if ref is None else ref[0]
        if not events:
            raise ValueError("the tape has no events")
        local = [e.local_ts for e in events if e.local_ts >= 0]
        if not local:
            raise ValueError("the tape has no event on the local clock")
        duration = (max(local) - min(local)) / 1e9
        fit_s = args.fit_s if args.fit_s is not None else round(min(300.0, 0.3 * duration), 3)
        config = SignalConfig(
            signals=signals,
            sample_ms=args.sample_ms,
            window_ms=args.window_ms,
            levels=args.levels,
            fit_s=max(fit_s, 0.001),
        )
        panel = compute_signals(events, config, ref_events=ref_events)
        study = evaluate(
            panel,
            horizons,
            folds=args.folds,
            embargo_ms=args.embargo_ms,
            taker_fee_bps=fee_bps,
            legs=args.legs,
            trade_fraction=args.trade_fraction,
            alpha=args.alpha,
        )
        audit = None if args.no_audit else audit_causality(events, panel, ref_events=ref_events)
        path = MidPath(events)
        trade_marks = markouts(executions_from_trades(events), path, horizons)
        fill_marks = None
        if args.fills is not None:
            fill_marks = _fill_markouts(args, asset, path, horizons)
    card = None
    if wants_card:
        card = study_card(
            args,
            events=events,
            source=source,
            panel=panel,
            study=study,
            audit=audit,
            fee_bps=fee_bps,
            fee_source=fee_source,
            meter=meter,
            ref=ref,
        )
    _print_report(source, panel, study, audit, trade_marks, fill_marks, fee_bps, fee_source)
    if args.json is not None:
        payload = {
            "source": source,
            "fingerprint": tape_fingerprint(events),
            "reference": None
            if ref is None
            else {"source": ref[1], "fingerprint": tape_fingerprint(ref[0])},
            "config": {
                "signals": list(config.signals),
                "sample_ms": config.sample_ms,
                "window_ms": config.window_ms,
                "levels": config.levels,
                "fit_s": config.fit_s,
            },
            "samples": len(panel),
            "notes": panel.notes,
            "fit": panel.fit,
            "audit": audit,
            "study": study.to_dict(),
            "trade_markouts": trade_marks.to_dict(),
            "fill_markouts": fill_marks.to_dict() if fill_marks is not None else None,
            "card_id": None if card is None else card.id,
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(_clean(payload), indent=2, allow_nan=False) + "\n")
        print(f"wrote {args.json}")
    if card is not None and args.card is not None:
        card.write(args.card)
        print(f"wrote {args.card}")
    return 0


def _clean(value: Any) -> Any:
    """JSON-safe copy: non-finite floats become ``None``."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _fill_markouts(
    args: argparse.Namespace, asset: HftAsset, path: Any, horizons: list[int]
) -> MarkoutReport:
    from vietquant.hft.markout import executions_from_runtime, markouts
    from vietquant.runtime.events import FillEvent
    from vietquant.runtime.replay import read_jsonl

    events = list(read_jsonl(args.fills))
    names = (e.instrument for e in events if isinstance(e, FillEvent))
    asset = replace(asset, multiplier=contract_multiplier(args, names))
    fills = executions_from_runtime(events, asset, instrument=args.instrument)
    if not fills:
        raise ValueError(f"{args.fills} holds no FillEvent for this instrument")
    return markouts(fills, path, horizons)


# ---------------------------------------------------------------------------------- printing
def _num(value: float | None, spec: str = ".3f") -> str:
    return "-" if value is None or value != value else format(value, spec)


def _print_report(
    source: str,
    panel: SignalPanel,
    study: StudyResult,
    audit: list[str] | None,
    trade_marks: MarkoutReport,
    fill_marks: MarkoutReport | None,
    fee_bps: float,
    fee_source: str,
) -> None:
    print(
        f"tape {source}: {panel.n_events} events, {len(panel)} samples every "
        f"{panel.config.sample_ms} ms over {panel.duration_s:.1f} s"
    )
    for name, note in panel.notes.items():
        print(f"note {name}: {note}")
    embargo = "horizon" if study.embargo_ms is None else f"{study.embargo_ms} ms"
    print(
        f"folds {study.folds}, embargo {embargo}, taker fee {fee_bps:g} bps ({fee_source}), "
        f"legs {study.legs}, "
        f"trade top {study.trade_fraction:.0%} of |signal|"
    )
    header = (
        f"{'signal':<16}{'horizon':>9}{'n':>7}{'folds':>6}{'IC':>8}{'t':>8}{'p':>9}"
        f"{'hit':>7}{'hit_net':>8}{'net_bps':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in study.results:
        mark = "*" if r in study.passing else " "
        print(
            f"{r.signal:<16}{r.horizon_ms:>7}ms{r.n:>7}{len(r.fold_ics):>6}{_num(r.ic):>8}"
            f"{_num(r.t_stat, '.2f'):>8}{_num(r.p_value, '.4f'):>9}{_num(r.hit_gross, '.2f'):>7}"
            f"{_num(r.hit_net, '.2f'):>8}{_num(r.mean_net_bps, '.2f'):>8}{mark}"
        )
    print(f"* passes p < {study.alpha:g} / {study.n_tests} = {study.threshold:.4g}")
    for signal in dict.fromkeys(r.signal for r in study.results):
        curve = "  ".join(
            f"{h}ms:{_num(ic, '+.3f')}"
            for h, ic in sorted((r.horizon_ms, r.ic) for r in study.for_signal(signal))
        )
        print(f"decay {signal:<16}{curve}")
    if audit is not None:
        print("look-ahead audit: " + ("pass" if not audit else "FAIL: " + "; ".join(audit[:3])))
    print()
    _print_markouts("markout of tape trades (taker view)", trade_marks)
    if fill_marks is not None:
        _print_markouts("markout of recorded fills", fill_marks)
    print(f"verdict: {study.verdict}")


def _print_markouts(title: str, report: MarkoutReport) -> None:
    print(f"{title}: {report.n_executions} executions, {report.n_unmatched} unmatched")
    print("mean markout in bps of the execution price, by horizon")
    cols = "".join(f"{h}ms".rjust(10) for h in report.horizons_ms)
    print(f"  {'group':<18}{'n':>7}{cols}")
    for by in ("side", "liquidity", "size"):
        for g in report.groups(by):
            row = "".join(_num(g.markout[h], "+.2f").rjust(10) for h in report.horizons_ms)
            print(f"  {by + ':' + g.label:<18}{g.n_total:>7}{row}")
    for label, series in (
        ("capture (all)", report.overall.capture),
        ("drift (all)", report.overall.drift),
    ):
        row = "".join(_num(series[h], "+.2f").rjust(10) for h in report.horizons_ms)
        print(f"  {label:<18}{report.overall.n_total:>7}{row}")
    print()


# ------------------------------------------------------------------------------------- card
def _finite(value: Any) -> Any:
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _ic(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.3f}"


def rejection_rule(study: StudyResult, horizons: list[int], signals: tuple[str, ...]) -> str:
    """The rule of the card, stated before the run (it depends only on the settings)."""
    return (
        f"Reject unless, for at least one of {len(signals)} signals at one of {len(horizons)} "
        f"horizons, the mean Spearman information coefficient with the forward mid return over "
        f"{study.folds} contiguous out-of-sample folds (embargo between folds, folds shorter than "
        f"{study.min_fold_horizons} horizons or {study.min_fold_samples} samples dropped) is "
        f"positive and its one-sided fold t-test p-value is below {study.alpha:g} / "
        f"{study.n_tests} = {study.threshold:.4g} (Bonferroni over the {study.n_tests} tests). "
        f"Fewer than {study.min_folds} usable folds in every test is inconclusive. Hit rates "
        "and costs are reported but do not decide."
    )


def study_card(
    args: argparse.Namespace,
    *,
    events: list[Event],
    source: str,
    panel: SignalPanel,
    study: StudyResult,
    audit: list[str] | None,
    fee_bps: float,
    fee_source: str,
    meter: Any,
    ref: tuple[list[Event], str] | None = None,
) -> ResearchCard:
    """The Research Card of a finished study."""
    from vietquant.distribution import needs_agents
    from vietquant.experiments.registry import code_version

    with needs_agents("an hft study card"):
        from vietquant.card import Metric, ResearchCard
        from vietquant.mcp.tools import fingerprint_config

    signals = panel.config.signals
    horizons = sorted({r.horizon_ms for r in study.results})
    best = study.best
    passing = sorted(study.passing, key=lambda r: -(r.t_stat or 0.0))
    verdict = study.verdict
    duration = f"{panel.duration_s:.0f} s"
    if verdict == "supported":
        top = passing[0]
        claim = (
            f"On {source} ({duration}, {len(panel)} samples), {top.signal} had an out-of-sample "
            f"rank IC of {_ic(top.ic)} with the forward mid return at {top.horizon_ms} ms "
            f"(fold t = {top.t_stat:.1f}, p = {top.p_value:.2g}, below {study.threshold:.2g} "
            f"after correcting {study.n_tests} tests); {len(passing)} of {study.n_tests} "
            f"tests passed. Net of costs the top-signal trades averaged "
            f"{_num(top.mean_net_bps, '+.2f')} bps."
        )
    elif verdict == "not_supported":
        assert best is not None
        claim = (
            f"On {source} ({duration}, {len(panel)} samples), no signal passed: the best was "
            f"{best.signal} at {best.horizon_ms} ms with out-of-sample rank IC {_ic(best.ic)} "
            f"(fold t = {_num(best.t_stat, '.1f')}, p = {_num(best.p_value, '.2g')}, needed "
            f"below {study.threshold:.2g} after correcting {study.n_tests} tests)."
        )
    else:
        claim = (
            f"On {source} ({duration}, {len(panel)} samples), no test had {study.min_folds} "
            f"usable out-of-sample folds, so the {len(signals)} signals could not be judged; "
            "a longer tape or shorter horizons are needed."
        )
    headline = best if verdict != "supported" else passing[0]
    metrics = [
        Metric("n_tests", "Tests (signals x horizons)", study.n_tests, "int", 0, "", False),
        Metric("threshold", "Bonferroni p threshold", study.threshold, "number", 4, "", False),
        Metric(
            "samples", "Grid samples", len(panel), "int", 0, f"every {panel.config.sample_ms} ms"
        ),
        Metric("events", "Tape events", panel.n_events, "int", 0),
        Metric("taker_fee", "Taker fee", fee_bps, "bps", 2, fee_source),
    ]
    if headline is not None:
        ctx = f"{headline.signal} at {headline.horizon_ms} ms"
        metrics = [
            Metric("best_ic", "Rank IC, out of sample", headline.ic, "number", 3, ctx, True),
            Metric("best_t", "Fold t statistic", headline.t_stat, "number", 2, ctx, True),
            Metric("best_p", "One-sided p-value", headline.p_value, "number", 4, ctx, True),
            Metric(
                "best_net", "Mean net return per trade", headline.mean_net_bps, "bps", 2, ctx, True
            ),
            Metric("best_hit_net", "Hit rate net of costs", headline.hit_net, "pct", 1, ctx),
            *metrics,
        ]
    cells = [
        {
            "signal": r.signal,
            "horizon_ms": r.horizon_ms,
            "n": r.n,
            "folds": len(r.fold_ics),
            "ic": r.ic,
            "t": r.t_stat if r.t_stat is not None and math.isfinite(r.t_stat) else None,
            "p": r.p_value,
            "hit_gross": r.hit_gross,
            "hit_net": r.hit_net,
            "mean_net_bps": r.mean_net_bps,
        }
        for r in study.results
    ]
    limits = [
        "Predicting the mid price is not trading: a net return per trade uses the quoted spread "
        "and the stated taker fee, with no queue position, latency, market impact or funding.",
        "Forward-return windows overlap, so hit rates and sample counts overstate the number of "
        "independent observations; only the fold test is used for the verdict.",
        f"One tape of {duration}: a different period, instrument or venue can give a different "
        "answer, and a short tape leaves long horizons untested.",
        "Level-2 (market-by-price) events only; hidden liquidity and order queues are not seen.",
    ]
    if fee_bps == 0.0 and fee_source.startswith("none"):
        limits.append("No taker fee was given, so net returns count only half the spread.")
    for name, note in panel.notes.items():
        limits.append(f"{name} was not computed: {note}.")
    if ref is not None:
        limits.append(
            "ref_lead compares two venues' clocks as recorded: a reference that only looks "
            "early because its feed reached the recording machine sooner is not a lead "
            "a strategy elsewhere can use."
        )
    if source.startswith("synthetic"):
        limits.append("The tape is synthetic; nothing here is a statement about a real market.")
    if audit:
        limits.append("The look-ahead audit failed: " + "; ".join(audit[:2]))
    evidence: dict[str, Any] = {
        "trials": {"n": study.n_tests, "budget": study.n_tests},
        "deflated_sharpe": None,
        "pbo": None,
        "lookahead_audit": "not_run" if audit is None else ("pass" if not audit else "fail"),
        "lockbox": "not_used",
        "n_obs": len(panel),
        "findings": [],
        "rejection_rule": rejection_rule(study, horizons, signals),
        "multiple_testing": {"method": "bonferroni", "alpha": study.alpha, "tests": study.n_tests},
        "settings": {
            "sample_ms": panel.config.sample_ms,
            "window_ms": panel.config.window_ms,
            "levels": panel.config.levels,
            "fit_s": panel.config.fit_s,
            "folds": study.folds,
            "embargo_ms": study.embargo_ms,
            "legs": study.legs,
            "trade_fraction": study.trade_fraction,
            "taker_fee_bps": fee_bps,
        },
        "fits": panel.fit,
        "cells": cells,
    }
    config = {
        "signals": list(signals),
        "horizons_ms": horizons,
        "sample_ms": panel.config.sample_ms,
        "window_ms": panel.config.window_ms,
        "levels": panel.config.levels,
        "fit_s": panel.config.fit_s,
        "folds": study.folds,
        "embargo_ms": study.embargo_ms,
        "alpha": study.alpha,
        "taker_fee_bps": fee_bps,
        "legs": study.legs,
        "trade_fraction": study.trade_fraction,
    }
    if ref is not None:
        config["reference"] = ref[1]
    metrics = [
        Metric(m.key, m.label, _finite(m.value), m.unit, m.decimals, m.context, m.headline)
        for m in metrics
    ]
    card = ResearchCard(
        kind="study",
        title=f"Order-book signals on {source}",
        question=(
            f"Do {', '.join(signals)} predict the forward mid-price return on {source} at "
            f"{', '.join(f'{h} ms' for h in horizons)}, out of sample and after correcting "
            "for the number of tests?"
        ),
        claim=claim,
        verdict=verdict,
        lang="en",
        hypothesis=(
            "At least one of the signals has a positive out-of-sample rank correlation with "
            "the forward mid-price return at one of the horizons."
        ),
        metrics=tuple(metrics),
        evidence=evidence,
        limits=tuple(limits),
        provenance={
            "data": {
                "source": source,
                "fingerprint": tape_fingerprint(events),
                "period": _period(events),
                **(
                    {}
                    if ref is None
                    else {"reference": {"source": ref[1], "fingerprint": tape_fingerprint(ref[0])}}
                ),
            },
            "seed": args.seed if args.synthetic else None,
            "config_hash": fingerprint_config(config),
            "config": config,
            "code_version": code_version(),
            "command": _command(args),
        },
        cost=meter.cost(trials=study.n_tests),
        sources=_PAPERS,
        tags=("hft", "microstructure", "alpha"),
    )
    return card.sealed()
