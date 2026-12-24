"""Build and run an HFT backtest from one JSON-style config (``vietquant hft run CONFIG``).

Top-level keys (all optional unless noted)::

    {
      "data":     {"source": "synthetic", "seed": 7, "duration_s": 60, "initial_price": "100.00",
                   "depth": 10, "snapshot_interval_ms": 10, "feed_latency_ns": 1000000,
                   "feed_jitter_ns": 0, "flow": {"limit_rate": 50.0}}
                | {"source": "csv", "path": "tape.csv"}
                | {"source": "jsonl", "path": "events/", "instrument": "SIM:XYZ",
                   "local_latency_ns": 2000000}             (csv too; optional, see below)
                | {"source": "lead_lag", "seed": 1, "duration_s": 600, "lag_ms": 200, ...},
      "refs":     {"binance": {"source": "jsonl", "path": "rec/bn/", "instrument":
                               "BINANCE_USDM:BTCUSDT", "tick_size": "0.1", "lot_size": "0.001",
                               "kinds": ["quote"], "prices_only": true,
                               "local_latency_ns": 2000000}},
      "asset":    {"symbol": "SIM", "tick_size": "0.01", "lot_size": "1", "multiplier": "1"}
                | {"market": "vn.hose", "symbol": "HPG"}              (full tick ladder)
                | {"market": "vn.hose", "reference_price": "25000"},  (freeze that band's tick)
      "latency":  {"model": "constant", "entry_ns": 1000000, "response_ns": 1000000}
                | {"model": "intp", "table": "latency.csv", "offset_ns": 0}
                | {"model": "feed", "mul_entry": 4, "mul_resp": 3, "window_ns": 1000000000}
                | {"model": "cubic", "min_entry_ns": 500000, "seed": 1},
      "queue":    "risk_averse" | "front" | "strict" | "l3"
                | {"model": "prob", "fn": "power", "n": 2},
      "exchange": "no_partial" | "partial" | "partial_capped",
      "fees":     {"maker_bps": "-1", "taker_bps": "3", "sell_tax_bps": "0", "per_lot": "0"}
                | {"venue": "hyperliquid", "volume": "5000000", "staking": "gold"}      (tier table)
                | {"venue": "binance-usdm", "volume": "50000000", "bnb_balance": "100"}
                | "market",
      "funding": {"venue": "hyperliquid", "source": "jsonl", "path": "rec/",
                  "instrument": "HYPERLIQUID:BTC"}
                | {"venue": "binance-usdm", "points": [[1700000000000000000, "0.0001", "35000"]]},
      "impact":   {"recovery_ns": 1000000000, "consume": true,
                   "shift_ticks_per_lot": 0.5, "decay_ns": 5000000000},   (default: off)
      "initial_cash": "0",
      "record_interval_ns": 1000000000,
      "strategy": {"name": "market_maker", "half_spread_ticks": 2}
                | {"name": "cross_maker", "ref": "binance", "half_spread_bps": 2}
                | {"callable": "mod:fn"}
    }

``fees`` with a ``venue`` picks the tier of :mod:`vietquant.hft.fees` for ``volume`` (14-day for
Hyperliquid, 30-day for Binance; other keys are that function's options).  ``funding`` builds a
:class:`~vietquant.hft.fees.FundingSchedule` the engine charges positions (``points`` rows are
``[ts_ns, rate, price?]``, ``jsonl`` reads ``FundingEvent`` s from a recording).

``asset.market`` takes lot, multiplier and tick ladder from a market profile (with
``reference_price`` only the tick of that price) and ``"fees": "market"`` takes commission and sell
tax from the same profile.

``local_latency_ns`` replaces a recording's local clock with ``exch_ts + local_latency_ns``
(:func:`vietquant.hft.events.with_feed_latency`), e.g. to ask how a strategy would do next to the
venue rather than where the recording was made.  ``refs`` are reference feeds the strategy reads
but does not trade (:mod:`vietquant.hft.reference`), cut where the traded tape's local clock
ends; ``"source": "lead_lag"`` is :func:`vietquant.hft.reference.synthetic_lead_lag` and
adds its reference feed as ``"ref"``.
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant.hft import data as hd
from vietquant.hft.asset import FeeModel, HftAsset
from vietquant.hft.engine import HftBacktest
from vietquant.hft.events import Event, with_feed_latency
from vietquant.hft.fees import FundingSchedule, fee_model
from vietquant.hft.latency import ConstantLatency, CubicLatency, FeedLatency, IntpOrderLatency
from vietquant.hft.reference import RefFeed, clip, load_ref_jsonl, synthetic_lead_lag
from vietquant.hft.stats import HftResult
from vietquant.hft.strategies import make_strategy

_TOP = {
    "data", "asset", "latency", "queue", "exchange", "fees", "initial_cash",
    "record_interval_ns", "strategy", "impact", "funding", "refs",
}  # fmt: skip
_LEAD_LAG = {
    "seed", "duration_s", "lag_ms", "price", "vol_bps_per_s", "step_ms", "ref_tick", "tick",
    "lot", "levels", "level_lots", "noise_rate", "noise_lots", "informed_bps", "informed_lots",
    "ref_feed_ms", "feed_ms",
}  # fmt: skip


def _only(cfg: dict[str, Any], allowed: set[str], where: str) -> None:
    extra = set(cfg) - allowed
    if extra:
        raise ValueError(f"{where}: unknown keys {sorted(extra)}")


def build_asset(cfg: dict[str, Any]) -> tuple[HftAsset, Any]:
    """``(asset, MarketRules or None)`` from the ``asset`` section."""
    cfg = dict(cfg)
    if "market" in cfg:
        from vietquant.markets import get_market

        _only(cfg, {"market", "reference_price", "symbol"}, "asset")
        rules = get_market(str(cfg["market"]))
        ref = cfg.get("reference_price")
        return HftAsset.from_rules(
            rules, None if ref is None else Decimal(str(ref)), str(cfg.get("symbol", "SIM"))
        ), rules
    _only(cfg, {"symbol", "tick_size", "lot_size", "multiplier"}, "asset")
    symbol = str(cfg.pop("symbol", "SIM"))
    return replace(HftAsset(symbol), **{k: Decimal(str(v)) for k, v in cfg.items()}), None


def build_events(cfg: dict[str, Any], asset: HftAsset) -> tuple[HftAsset, list[Event]]:
    """``(asset, tape)`` from the ``data`` section (a ``lead_lag`` reference feed is dropped)."""
    asset, events, _ = build_data(cfg, asset)
    return asset, events


def build_data(
    cfg: dict[str, Any], asset: HftAsset
) -> tuple[HftAsset, list[Event], dict[str, RefFeed]]:
    """``(asset, tape, reference feeds the source brings)`` from the ``data`` section."""
    cfg = dict(cfg)
    source = str(cfg.pop("source", "synthetic"))
    if source == "synthetic":
        from vietquant.market.flow import FlowParams

        flow = cfg.pop("flow", None)
        initial = Decimal(str(cfg.pop("initial_price", "100.00")))
        params = FlowParams(initial_price=initial, **dict(flow or {}))
        _only(
            cfg,
            {
                "seed",
                "duration_s",
                "depth",
                "snapshot_interval_ms",
                "feed_latency_ns",
                "feed_jitter_ns",
            },
            "data",
        )
        asset, events = hd.synthetic_events(asset=asset, params=params, **cfg)
        return asset, events, {}
    if source == "lead_lag":
        _only(cfg, _LEAD_LAG, "data")
        asset, events, ref = synthetic_lead_lag(**cfg)
        return asset, events, {"ref": ref}
    latency = cfg.pop("local_latency_ns", None)
    if source == "csv":
        _only(cfg, {"path"}, "data")
        events = hd.load_csv(Path(cfg["path"]), asset)
    elif source == "jsonl":
        _only(cfg, {"path", "instrument"}, "data")
        events = hd.load_jsonl(Path(cfg["path"]), asset, instrument=cfg.get("instrument"))
    else:
        raise ValueError(f"unknown data source {source!r}; use synthetic, lead_lag, csv or jsonl")
    if latency is not None:
        events = with_feed_latency(events, int(latency))
    return asset, events, {}


def build_refs(cfg: dict[str, Any] | None) -> dict[str, RefFeed]:
    """The ``refs`` section: ``{name: RefFeed}`` (unclipped)."""
    out: dict[str, RefFeed] = {}
    for name, spec in (cfg or {}).items():
        spec = dict(spec)
        where = f"refs.{name}"
        _only(
            spec,
            {"source", "path", "instrument", "tick_size", "lot_size", "symbol", "kinds",
             "prices_only", "local_latency_ns"},
            where,
        )  # fmt: skip
        if spec.get("source", "jsonl") != "jsonl":
            raise ValueError(f"{where}: source must be jsonl")
        for key in ("path", "instrument", "tick_size"):
            if key not in spec:
                raise ValueError(f"{where}: {key} is required")
        asset = HftAsset(
            symbol=str(spec.get("symbol", spec["instrument"])),
            tick_size=Decimal(str(spec["tick_size"])),
            lot_size=Decimal(str(spec.get("lot_size", "1"))),
        )
        events = load_ref_jsonl(
            Path(spec["path"]),
            asset,
            instrument=str(spec["instrument"]),
            kinds=tuple(spec.get("kinds", ("quote",))),
            prices_only=bool(spec.get("prices_only", True)),
        )
        if spec.get("local_latency_ns") is not None:
            events = with_feed_latency(events, int(spec["local_latency_ns"]))
        out[str(name)] = RefFeed(asset, events)
    return out


def build_latency(cfg: dict[str, Any] | None, events: list[Event]) -> Any:
    if cfg is None:
        return ConstantLatency(0, 0)
    cfg = dict(cfg)
    model = str(cfg.pop("model", "constant"))
    if model == "constant":
        return ConstantLatency(int(cfg.get("entry_ns", 0)), int(cfg.get("response_ns", 0)))
    if model == "intp":
        return IntpOrderLatency.from_csv(
            cfg["table"], latency_offset_ns=int(cfg.get("offset_ns", 0))
        )
    if model == "feed":
        return FeedLatency.from_events(
            events,
            mul_entry=float(cfg.get("mul_entry", 1.0)),
            offset_entry_ns=int(cfg.get("offset_entry_ns", 0)),
            mul_resp=float(cfg.get("mul_resp", 1.0)),
            offset_resp_ns=int(cfg.get("offset_resp_ns", 0)),
            window_ns=int(cfg.get("window_ns", 1_000_000_000)),
        )
    if model == "cubic":
        return CubicLatency(
            int(cfg["min_entry_ns"]),
            min_response_ns=cfg.get("min_response_ns"),
            jitter=float(cfg.get("jitter", 0.5)),
            jitter_clip=float(cfg.get("jitter_clip", 0.1)),
            jitter_unit=float(cfg.get("jitter_unit", 10.0)),
            seed=int(cfg.get("seed", 0)),
        )
    raise ValueError(f"unknown latency model {model!r}")


def build_fees(cfg: Any, rules: Any) -> FeeModel:
    if cfg is None:
        return FeeModel()
    if cfg == "market":
        if rules is None:
            raise ValueError('fees "market" needs asset.market')
        return FeeModel.from_rules(rules)
    spec = dict(cfg)
    if "venue" in spec:
        venue = str(spec.pop("venue"))
        volume = spec.pop("volume", 0)
        return fee_model(venue, volume, **spec)
    return FeeModel(**{k: Decimal(str(v)) for k, v in spec.items()})


def build_funding(cfg: dict[str, Any] | None) -> FundingSchedule | None:
    """The ``funding`` section as a schedule (``None`` when absent)."""
    if cfg is None:
        return None
    cfg = dict(cfg)
    venue = cfg.pop("venue", None)
    if venue is None:
        raise ValueError("funding needs a venue (hyperliquid or binance-usdm)")
    if "points" in cfg:
        _only(cfg, {"points"}, "funding")
        return FundingSchedule.from_points(cfg["points"], venue)
    source = cfg.pop("source", None)
    if source == "jsonl":
        from vietquant.runtime.replay import read_jsonl

        _only(cfg, {"path", "instrument"}, "funding")
        return hd.funding_from_runtime(
            read_jsonl(Path(cfg["path"])), venue, instrument=cfg.get("instrument")
        )
    raise ValueError('funding needs "points" or "source": "jsonl"')


def build_backtest(cfg: dict[str, Any]) -> tuple[HftBacktest, HftAsset]:
    """The :class:`HftBacktest` of a config (not run yet) and its asset."""
    if not isinstance(cfg, dict):
        raise ValueError("config must be a JSON object")
    _only(cfg, _TOP, "config")
    asset, rules = build_asset(cfg.get("asset", {}))
    asset, events, refs = build_data(cfg.get("data", {}), asset)
    if not events:
        raise ValueError("the tape has no events")
    named = build_refs(cfg.get("refs"))
    clash = set(named) & set(refs)
    if clash:
        raise ValueError(f"refs {sorted(clash)} clash with the data source's reference feed")
    refs.update(named)
    if refs:  # a reference event after the traded tape ends cannot matter
        hi = max(e.local_ts for e in events)
        refs = {k: RefFeed(f.asset, clip(f.events, 0, hi)) for k, f in refs.items()}
    bt = HftBacktest(
        events,
        asset,
        latency=build_latency(cfg.get("latency"), events),
        queue=cfg.get("queue"),
        exchange=cfg.get("exchange"),
        fees=build_fees(cfg.get("fees"), rules),
        initial_cash=Decimal(str(cfg.get("initial_cash", 0))),
        record_interval_ns=cfg.get("record_interval_ns", 1_000_000_000),
        impact=cfg.get("impact"),
        funding=build_funding(cfg.get("funding")),
        refs=refs or None,
    )
    return bt, asset


def run_config(cfg: dict[str, Any]) -> HftResult:
    """Run one config and return the :class:`~vietquant.hft.stats.HftResult`."""
    bt, _ = build_backtest(cfg)
    make_strategy(cfg.get("strategy", {"name": "market_maker"}))(bt)
    return bt.finish()
