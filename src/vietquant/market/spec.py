"""Order-book simulation config: instrument, flow parameters and the optional market maker."""

from __future__ import annotations

import math
from dataclasses import dataclass

from vietquant import plugins
from vietquant.core.domain import Instrument
from vietquant.core.spec import (
    LabConfigError,
    _call_plugin,
    _decimal,
    _enabled,
    _instrument,
    _int,
    _number,
    _object,
    _params,
    _plugin,
    _text,
)
from vietquant.market.flow import (
    AvellanedaStoikovMaker,
    FlowParams,
    MarketMaker,
)

_MAX_BOOK_DURATION_S = 3_600


_BOOK_KEYS = {
    "title",
    "instrument",
    "flow",
    "duration_s",
    "seed",
    "snapshot_interval_ms",
    "depth",
    "agent",
}


@dataclass(frozen=True, slots=True)
class BookSpec:
    title: str
    instrument: Instrument
    params: FlowParams
    duration_s: float
    seed: int
    snapshot_interval_ms: int
    depth: int
    agent: MarketMaker | None


def book_spec(spec: object, *, max_duration_s: float = _MAX_BOOK_DURATION_S) -> BookSpec:
    """Validate an order-book simulation config; unspecified values use calibrated defaults."""
    spec = _object(spec or {}, "config", required=set(), optional=_BOOK_KEYS)
    instrument = _instrument(spec.get("instrument", {"symbol": "SIM-PERP"}))
    flow = spec.get("flow", {})
    if not isinstance(flow, dict):
        raise LabConfigError("flow must be an object")
    flow = dict(flow)
    if "initial_price" in flow:
        flow["initial_price"] = _decimal(flow["initial_price"], "flow.initial_price")
    try:
        params = FlowParams(**flow)
    except (TypeError, ValueError) as exc:
        raise LabConfigError(f"invalid flow params: {exc}") from None
    return BookSpec(
        title=_text(spec.get("title"), "title", f"{instrument.symbol} order book"),
        instrument=instrument,
        params=params,
        duration_s=_number(spec.get("duration_s", 120), "duration_s", 1, max_duration_s),
        seed=_int(spec.get("seed", 42), "seed", 0, 2**32 - 1),
        snapshot_interval_ms=_int(
            spec.get("snapshot_interval_ms", 100), "snapshot_interval_ms", 10, 60_000
        ),
        depth=_int(spec.get("depth", 20), "depth", 1, 200),
        agent=None
        if spec.get("agent") is None
        else _market_maker(spec["agent"], instrument, params),
    )


def _market_maker(spec: object, instrument: Instrument, params: FlowParams) -> MarketMaker:
    """Avellaneda–Stoikov (``sigma``/``k`` default to the tick scale) or a plugin maker.

    Plugin makers take ``{"type": name, "params": {...}}`` and are built by
    ``factory(params, instrument=..., flow=...)``.
    """
    if not isinstance(spec, dict) or "type" not in spec:
        raise LabConfigError("agent must be an object with a type")
    kind = _text(spec["type"], "agent.type")
    _enabled(plugins.market_makers, kind, "agent.type")
    if kind not in plugins.market_makers.reserved:
        spec = _object(spec, "agent", required={"type"}, optional={"params"})
        factory = _plugin(plugins.market_makers, kind, "agent.type")
        agent = _call_plugin(
            "market maker",
            kind,
            factory,
            _params(spec, "agent"),
            instrument=instrument,
            flow=params,
        )
        refresh = getattr(agent, "refresh_s", None)
        if (
            not callable(getattr(agent, "quote", None))
            or not isinstance(getattr(agent, "name", None), str)
            or isinstance(refresh, bool)
            or not isinstance(refresh, int | float)
            or not 0 < refresh < math.inf
        ):
            raise LabConfigError(
                f"market maker {kind!r} must provide name, a positive refresh_s and quote()"
            )
        return agent
    optional = {*_AGENT_DEFAULTS, "sigma", "k"}
    values_spec = dict(_object(spec, "agent", required={"type"}, optional=optional))
    values_spec.pop("type")
    tick = float(instrument.tick_size)
    values = {**_AGENT_DEFAULTS, "sigma": params.fair_value_vol * tick, "k": 1.0 / tick}
    for key, value in values_spec.items():
        values[key] = _number(value, f"agent.{key}", 0.0, 1e9)
    try:
        return AvellanedaStoikovMaker(
            gamma=values["gamma"],
            k=values["k"],
            sigma=values["sigma"],
            horizon_s=values["horizon_s"],
            order_size=values["order_size"],
            max_inventory=values["max_inventory"],
            refresh_s=values["refresh_s"],
        )
    except (TypeError, ValueError) as exc:
        raise LabConfigError(f"invalid agent params: {exc}") from None


# Risk aversion, horizon, size and refresh cadence of the default maker.  ``k`` (arrival
# decay per price unit) and ``sigma`` (price units per sqrt-second) default to the
# instrument tick scale in :func:`_market_maker`.
_AGENT_DEFAULTS: dict[str, float] = {
    "gamma": 0.1,
    "horizon_s": 60.0,
    "order_size": 5.0,
    "max_inventory": 50.0,
    "refresh_s": 0.5,
}
