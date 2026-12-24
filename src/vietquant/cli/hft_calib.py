"""``vietquant hft calibrate`` and ``vietquant hft divergence``.

Wire into :mod:`vietquant.cli.hft`::

    from vietquant.cli.hft_calib import HANDLERS, add_hft_calib_parsers
    add_hft_calib_parsers(actions)          # at the end of add_hft_parser
    _HANDLERS.update(HANDLERS)              # next to the other handlers

A recording is a recorder JSONL(.gz) file or directory (``vietquant feed record``), a hft CSV tape
(``--tick-size`` and ``--lot-size`` then needed) or, with ``--lake``, the root of a lake.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.cli.hft_study import add_multiplier_argument, contract_multiplier


def _add_source(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--instrument", help="VENUE:SYMBOL to use (default: every instrument in the file)"
    )
    p.add_argument("--tick-size", help="price grid (default: inferred from the data)")
    p.add_argument("--lot-size", help="size grid (default: inferred from the data)")
    add_multiplier_argument(p)
    p.add_argument("--lake", action="store_true", help="the path is the root of a VietQuant lake")


def add_hft_calib_parsers(actions: argparse._SubParsersAction) -> None:
    """Add ``calibrate`` and ``divergence`` to the ``hft`` sub-commands."""
    cal = actions.add_parser(
        "calibrate",
        help="calibrate latency, queue model and fees of the simulator from a recording",
        description=(
            "Feed latency per instrument, order latency from recorded orders, the queue model "
            "that best predicts recorded fills, effective fees; writes calibration.json."
        ),
    )
    cal.add_argument("tape", type=Path, help="recording (JSONL file/dir, hft CSV, or lake root)")
    _add_source(cal)
    cal.add_argument(
        "--venue", choices=("hyperliquid", "binance-usdm"), help="match fees to this fee table"
    )
    cal.add_argument("--horizon-ms", type=int, default=2000, help="probe order lifetime")
    cal.add_argument("--max-probes", type=int, default=200)
    cal.add_argument("--no-queue", action="store_true", help="skip the queue-model fit")
    cal.add_argument("--out", type=Path, help="directory for calibration.json (and latency.csv)")
    cal.add_argument("--json", action="store_true", help="print the calibration as JSON")

    div = actions.add_parser(
        "divergence",
        help="replay recorded real orders through the simulator and report the differences",
        description=(
            "Per-order and aggregate difference between what a paper/testnet/live run did and "
            "what the simulator does with the same order intents on the same tape."
        ),
    )
    div.add_argument(
        "--orders", type=Path, required=True, help="recording with OrderEvent/FillEvent"
    )
    div.add_argument("--tape", type=Path, required=True, help="market data of the same window")
    _add_source(div)
    div.add_argument(
        "--calibration", type=Path, help="calibration.json: latency, queue and fees to use"
    )
    div.add_argument(
        "--entry-ns", type=int, help="constant entry latency (overrides the recording)"
    )
    div.add_argument("--response-ns", type=int, help="constant response latency")
    div.add_argument(
        "--queue", help='queue model: a name or JSON, e.g. \'{"model":"prob","fn":"power","n":2}\''
    )
    div.add_argument("--tifs", type=Path, help="JSON {client_order_id: gtc|post_only|ioc|fok}")
    div.add_argument(
        "--funding-venue",
        choices=("hyperliquid", "binance-usdm"),
        help="charge funding from the tape's FundingEvents",
    )
    div.add_argument("--out", type=Path, help="write the JSON report here")
    div.add_argument("--json", action="store_true", help="print the JSON report")
    div.add_argument("--max-orders", type=int, default=20, help="orders listed in the text report")


def _events(path: Path, args: argparse.Namespace) -> list[Any]:
    if args.lake:
        from vietquant.lake import Lake

        return list(Lake(path).events(instruments=[args.instrument] if args.instrument else None))
    from vietquant.runtime.replay import read_jsonl

    return list(read_jsonl(path))


def _asset(args: argparse.Namespace, events: list[Any], orders: list[Any]) -> Any:
    """The grid of the tape ``events`` and the multiplier of what ``orders`` traded."""
    from vietquant.hft.asset import HftAsset
    from vietquant.hft.calibrate import infer_asset
    from vietquant.runtime.events import FillEvent, OrderEvent

    names: set[str | None] = set()
    if not args.instrument:
        names = {e.instrument for e in orders if type(e) in (OrderEvent, FillEvent)}
        names = names or {getattr(e, "instrument", None) for e in events}
    multiplier = contract_multiplier(args, names)
    if args.tick_size and args.lot_size:
        tick, lot = Decimal(args.tick_size), Decimal(args.lot_size)
    else:
        inferred = infer_asset(events, args.instrument)
        tick = Decimal(args.tick_size) if args.tick_size else inferred.tick_size
        lot = Decimal(args.lot_size) if args.lot_size else inferred.lot_size
    return HftAsset(args.instrument or "SIM", tick, lot, multiplier=multiplier)


def _calibrate(args: argparse.Namespace) -> int:
    from vietquant.hft import fees as hf
    from vietquant.hft.calibrate import calibrate

    if args.tape.suffix == ".csv":
        from vietquant.hft.asset import HftAsset
        from vietquant.hft.data import load_csv

        asset = HftAsset(
            "SIM",
            Decimal(args.tick_size or "0.01"),
            Decimal(args.lot_size or "1"),
            multiplier=contract_multiplier(args),
        )
        events: list[Any] = load_csv(args.tape, asset)
    else:
        events = _events(args.tape, args)
        asset = _asset(args, events, events)
    schedules = hf.SCHEDULES[hf._venue_key(args.venue)] if args.venue else None
    cal = calibrate(
        events,
        asset,
        instrument=args.instrument,
        fee_schedules=schedules,
        horizon_ns=args.horizon_ms * 1_000_000,
        queue=not args.no_queue,
        max_probes=args.max_probes,
    )
    if args.out:
        for path in cal.save(args.out):
            print(f"wrote {path}")
    print(cal.to_json() if args.json else cal.report(), end="" if not args.json else "\n")
    return 0


def _divergence(args: argparse.Namespace) -> int:
    from vietquant.hft.calibrate import load_calibration
    from vietquant.hft.data import events_from_runtime, funding_from_runtime
    from vietquant.hft.divergence import diverge, orders_from_events
    from vietquant.hft.latency import ConstantLatency

    order_events = _events(args.orders, args)
    tape_events = order_events if args.tape == args.orders else _events(args.tape, args)
    asset = _asset(args, tape_events, order_events)
    tifs = json.loads(args.tifs.read_text(encoding="utf-8")) if args.tifs else None
    real = orders_from_events(order_events, instrument=args.instrument, tifs=tifs)
    if not real:
        raise ValueError("no OrderEvent in the recording")
    tape = events_from_runtime(tape_events, asset, instrument=args.instrument)
    latency = queue = fees = None
    if args.calibration:
        loaded = load_calibration(args.calibration)
        latency, queue, fees = loaded["latency"], loaded["queue"], loaded["fees"]
    if args.entry_ns is not None or args.response_ns is not None:
        latency = ConstantLatency(args.entry_ns or 0, args.response_ns or 0)
    if args.queue:
        queue = json.loads(args.queue) if args.queue.lstrip().startswith("{") else args.queue
    funding = (
        funding_from_runtime(tape_events, args.funding_venue, instrument=args.instrument)
        if args.funding_venue
        else None
    )
    report = diverge(real, tape, asset, latency=latency, queue=queue, fees=fees, funding=funding)
    if args.out:
        args.out.write_text(report.to_json(), encoding="utf-8")
        print(f"wrote {args.out}")
    print(report.to_json() if args.json else report.to_text(max_orders=args.max_orders), end="")
    return 0


HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "calibrate": _calibrate,
    "divergence": _divergence,
}
