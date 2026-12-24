"""``vietquant hft fees``: what do fees do to a touch-joining market maker on a tape?

Replays a recording (or a config like ``hft run``, or a seeded synthetic tape) once at zero fees
with :class:`~vietquant.hft.strategies.TouchMaker` and prices every fill under a set of fee
scenarios (:mod:`vietquant.hft.feestudy`).  :func:`add_fees_parser` and :func:`run_fees` are wired
into ``vietquant hft`` by :mod:`vietquant.cli.hft`.  A replay under a queue and latency model, not
a live result.
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vietquant.hft.asset import HftAsset
    from vietquant.hft.events import Event
    from vietquant.hft.feestudy import FeeStudy

_STRATEGY_FLAGS = ("qty_lots", "max_position", "interval_ms")
_CONFIG_KEYS = {"data", "asset", "latency", "queue", "exchange", "fees", "initial_cash", "strategy"}


def add_fees_parser(actions: argparse._SubParsersAction) -> None:
    """Register ``fees`` on the ``hft`` subcommand group."""
    fees = actions.add_parser(
        "fees",
        help="replay a touch-joining market maker at zero fees and price its fills under fee "
        "scenarios",
        description=(
            "Replay a post-only maker that joins the best bid and best ask once at zero fees, "
            "then price every fill under each fee scenario with its maker/taker flag. Prints "
            "gross, fees and net per scenario, the spread of the tape, the break-even maker fee "
            "and a verdict. A replay under a queue and latency model, not a live result."
        ),
    )
    fees.add_argument(
        "source",
        nargs="?",
        type=Path,
        help="recorder JSONL file or directory (or hft CSV), or a config JSON like `hft run`",
    )
    fees.add_argument(
        "--format", choices=("auto", "jsonl", "lake", "csv"), default="auto", help="tape format"
    )
    fees.add_argument("--instrument", help="VENUE:SYMBOL to keep (required for a lake)")
    fees.add_argument("--tick-size", help="price tick of the instrument (required for a tape)")
    fees.add_argument("--lot-size", default="1", help="size lot of the instrument (default 1)")
    fees.add_argument(
        "--synthetic",
        action="store_true",
        help="use a seeded synthetic tape (offline; for demos and tests) instead of SOURCE",
    )
    fees.add_argument("--seed", type=int, default=0, help="seed of the synthetic tape")
    fees.add_argument("--duration-s", type=float, default=300.0, help="synthetic tape length")
    fees.add_argument("--qty-lots", type=int, help="order size in lots (default 1)")
    fees.add_argument(
        "--max-position", type=int, help="position cap in lots; at the cap one side stops (5)"
    )
    fees.add_argument("--interval-ms", type=float, help="requote cadence in ms (default 100)")
    fees.add_argument(
        "--latency-ms",
        type=float,
        help="order entry latency in ms (default 10, or the config's latency)",
    )
    fees.add_argument(
        "--response-latency-ms",
        type=float,
        help="response latency in ms, exchange to strategy (default 0)",
    )
    fees.add_argument(
        "--feed-latency-ms",
        type=float,
        help="replace the recorded local clock by exchange time + this many ms (default: keep it)",
    )
    fees.add_argument(
        "--queue",
        help="queue model: risk_averse (default), front, strict or prob; or the config's",
    )
    fees.add_argument(
        "--exchange",
        choices=("no_partial", "partial", "partial_capped"),
        help="fill model (default no_partial, or the config's)",
    )
    fees.add_argument(
        "--scenario",
        action="append",
        metavar="NAME=MAKER[:TAKER]",
        help="fee scenario in bps of notional, negative = rebate (taker defaults to the maker "
        "rate); repeat; replaces the defaults binance_regular, zero, rebate and "
        "eve_half_round_trip; the first one is the reference of the break-even fee",
    )
    fees.add_argument("--json", type=Path, metavar="OUT", help="write the full result as JSON")


def _fail(message: str) -> int:
    print(f"vietquant: error: {message}", file=sys.stderr)
    return 2


def parse_scenarios(values: list[str] | None) -> dict[str, tuple[Decimal, Decimal]] | None:
    """``--scenario NAME=MAKER[:TAKER]`` flags as ``{name: (maker_bps, taker_bps)}``; ``None``
    (use the defaults) without flags."""
    if not values:
        return None
    out: dict[str, tuple[Decimal, Decimal]] = {}
    for text in values:
        name, sep, rates = text.partition("=")
        name = name.strip()
        if not sep or not name:
            raise ValueError(f"--scenario {text!r} must look like NAME=MAKER[:TAKER]")
        if name in out:
            raise ValueError(f"--scenario {name!r} is given twice")
        maker, _, taker = rates.partition(":")
        try:
            m = Decimal(maker.strip())
            t = Decimal(taker.strip()) if taker.strip() else m
        except InvalidOperation:
            raise ValueError(f"--scenario {text!r}: rates must be numbers of bps") from None
        if not (m.is_finite() and t.is_finite()):
            raise ValueError(f"--scenario {text!r}: rates must be finite")
        out[name] = (m, t)
    return out


def _ms_to_ns(value: float, name: str) -> int:
    if not value >= 0:
        raise ValueError(f"{name} must not be negative")
    return round(value * 1_000_000)


def _config(path: Path) -> dict[str, Any]:
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("config must be a JSON object")
    extra = set(cfg) - _CONFIG_KEYS
    if extra:
        raise ValueError(
            f"config keys {sorted(extra)} are not used by hft fees "
            f"(it takes {sorted(_CONFIG_KEYS)}; fees come from --scenario)"
        )
    return cfg


def _load(
    args: argparse.Namespace, cfg: dict[str, Any] | None
) -> tuple[HftAsset, list[Event], str]:
    """``(asset, tape, source label)`` of a config, a synthetic tape or a recording."""
    if cfg is not None:
        from vietquant.hft.config import build_asset, build_data

        asset, _ = build_asset(cfg.get("asset", {}))
        asset, events, _refs = build_data(cfg.get("data", {}), asset)
        return asset, events, f"config:{args.source.name}"
    from vietquant.cli.hft_study import load_tape

    ns = argparse.Namespace(
        synthetic="flow" if args.synthetic else None,
        seed=args.seed,
        duration_s=args.duration_s,
        tape=args.source,
        format=args.format,
        instrument=args.instrument,
        tick_size=args.tick_size,
        lot_size=args.lot_size,
        multiplier=None,
        ref=None,
    )
    asset, events, source, _ = load_tape(ns)
    return asset, events, source


def _setup(
    args: argparse.Namespace, cfg: dict[str, Any] | None, events: list[Event]
) -> dict[str, Any]:
    """Strategy, latency, queue, exchange and cash: a flag beats the config beats the default."""
    cfg = cfg or {}
    given = [f"--{f.replace('_', '-')}" for f in _STRATEGY_FLAGS if getattr(args, f) is not None]
    if "strategy" in cfg:
        if given:
            raise ValueError(f"{', '.join(given)} cannot be combined with the config's strategy")
        strategy = dict(cfg["strategy"])
    else:
        strategy = {
            "name": "touch_maker",
            "qty_lots": 1 if args.qty_lots is None else args.qty_lots,
            "max_position": 5 if args.max_position is None else args.max_position,
            "interval_ns": _ms_to_ns(
                100.0 if args.interval_ms is None else args.interval_ms, "--interval-ms"
            ),
        }
    base = cfg.get("latency")
    if base is not None and args.latency_ms is None and args.response_latency_ms is None:
        from vietquant.hft.config import build_latency

        latency = build_latency(base, events)
    else:
        from vietquant.hft.latency import ConstantLatency

        base = dict(base or {})
        if base.get("model", "constant") != "constant":
            raise ValueError("--latency-ms replaces a constant latency only; edit the config")
        entry = int(base.get("entry_ns", 10_000_000))
        resp = int(base.get("response_ns", 0))
        if args.latency_ms is not None:
            entry = _ms_to_ns(args.latency_ms, "--latency-ms")
        if args.response_latency_ms is not None:
            resp = _ms_to_ns(args.response_latency_ms, "--response-latency-ms")
        latency = ConstantLatency(entry, resp)
    return {
        "strategy": strategy,
        "latency": latency,
        "queue": args.queue or cfg.get("queue") or "risk_averse",
        "exchange": args.exchange or cfg.get("exchange"),
        "initial_cash": cfg.get("initial_cash", 0),
    }


def run_fees(args: argparse.Namespace) -> int:
    """Run ``vietquant hft fees``; invalid input raises ``ValueError`` (exit 2 in the caller)."""
    from vietquant.hft.events import with_feed_latency
    from vietquant.hft.feestudy import fee_study

    cfg = None
    if args.synthetic:
        if args.source is not None:
            raise ValueError("give SOURCE or --synthetic, not both")
    elif args.source is None:
        raise ValueError("give a recording path, a config JSON or --synthetic")
    elif args.source.is_file() and args.source.suffix == ".json":
        cfg = _config(args.source)
    asset, events, source = _load(args, cfg)
    if args.feed_latency_ms is not None:
        events = with_feed_latency(events, _ms_to_ns(args.feed_latency_ms, "--feed-latency-ms"))
    if not events:
        raise ValueError("the tape has no events")
    setup = _setup(args, cfg, events)
    scenarios = parse_scenarios(args.scenario)
    if cfg is not None and cfg.get("fees") is not None:
        print("note: the config's fees are ignored; --scenario sets the fees", file=sys.stderr)
    study = fee_study(
        events,
        asset,
        setup["strategy"],
        latency=setup["latency"],
        queue=setup["queue"],
        exchange=setup["exchange"],
        scenarios=scenarios,
        initial_cash=setup["initial_cash"],
    )
    lat = setup["latency"]
    meta = {
        "source": source,
        "tick_size": str(asset.tick_size),
        "lot_size": str(asset.lot_size),
        "strategy": setup["strategy"],
        "entry_latency_ns": getattr(lat, "entry_ns", None),
        "response_latency_ns": getattr(lat, "response_ns", None),
        "queue": setup["queue"],
        "exchange": setup["exchange"] or "no_partial",
        "feed_latency_ms": args.feed_latency_ms,
    }
    print_report(study, meta)
    if args.json is not None:
        args.json.write_text(
            json.dumps({"setup": meta, **study.to_dict()}, indent=2, default=str), encoding="utf-8"
        )
    return 0


# ---- output --------------------------------------------------------------------------------


def _money(x: Decimal) -> str:
    return f"{float(x):.4f}"


def table(study: FeeStudy) -> list[str]:
    """One narrow row per scenario: rates in bps, money in quote currency."""
    head = ("scenario", "maker", "taker", "gross", "fees", "net", "fee/spr")
    rows = [
        (
            s.name,
            f"{float(s.maker_bps):.2f}",
            f"{float(s.taker_bps):.2f}",
            _money(s.gross),
            _money(s.fees),
            _money(s.net),
            "-" if s.fee_to_spread is None else f"{s.fee_to_spread:.2f}x",
        )
        for s in study.scenarios.values()
    ]
    widths = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
    fmt = lambda r: "  ".join(  # noqa: E731
        c.ljust(widths[0]) if i == 0 else c.rjust(widths[i]) for i, c in enumerate(r)
    )
    return [fmt(head), *(fmt(r) for r in rows)]


def verdict(study: FeeStudy) -> str:
    """One line: does the gross edge cover the reference scenario's maker fee?"""
    ref = study.scenarios[study.reference]
    be = study.breakeven_maker_bps
    if be is None:
        return "verdict: no maker fills, so there is nothing to price."
    gross = float(study.gross)
    if gross <= 0:
        text = (
            f"gross P&L is {gross:+.4f} before any fee: even a zero maker fee loses; "
            f"break-even needs a rebate of {float(-be):.2f} bps"
        )
    else:
        side = "above" if ref.maker_bps > be else "within"
        text = (
            f"gross P&L {gross:+.4f} covers a maker fee of up to {float(be):.2f} bps; "
            f"{study.reference} pays {float(ref.maker_bps):.2f} bps, {side} it "
            f"(net {float(ref.net):+.4f})"
        )
    return f"verdict: {text}. Replay, not live."


def print_report(study: FeeStudy, meta: dict[str, Any]) -> None:
    sp = study.spread
    print(f"tape {meta['source']}: {sp.duration_s:.1f} s, {study.events} events, {study.symbol}")
    strat = meta["strategy"]
    lat = meta["entry_latency_ns"]
    print(
        f"strategy {strat.get('name', strat.get('callable'))}, queue {meta['queue']}, "
        f"exchange {meta['exchange']}, entry latency "
        f"{'?' if lat is None else f'{lat / 1e6:g} ms'}, native {'yes' if study.native else 'no'}"
    )
    print()
    for line in table(study):
        print(line)
    print(
        "(money in quote currency, rates in bps of notional, fee/spr = maker fee / median spread)"
    )
    print()
    print(
        f"fills {study.fills} (maker {study.maker_fills}, taker {study.taker_fills}), "
        f"volume {float(study.traded_value):.2f}, qty {study.traded_qty}"
    )
    print(
        f"final position {study.final_position} (mark {float(study.final_mark):.4f}), "
        f"max |position| {study.max_abs_position_lots} lots"
    )
    for label, v in (("time-weighted", sp.time_weighted), ("per update", sp.per_update)):
        print(
            f"spread {label}: median {v.price.median:.6g} = {v.ticks.median:g} ticks = "
            f"{v.bps.median:.3f} bps; mean {v.price.mean:.6g}; p90 {v.price.p90:.6g}; "
            f"one tick {v.one_tick_share:.1%}"
        )
    be = study.breakeven_maker_bps
    if be is None:
        print("break-even maker fee: n/a (no maker fills)")
    else:
        ref = study.scenarios[study.reference]
        print(
            f"break-even maker fee: {float(be):.3f} bps "
            f"(taker rate {float(ref.taker_bps):.2f} bps of {study.reference} on "
            f"{study.taker_fills} taker fills)"
        )
    print(verdict(study))
