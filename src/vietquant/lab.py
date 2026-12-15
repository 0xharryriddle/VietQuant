"""Lab orchestration: JSON configs → simulations → analytics → dashboard payloads.

This is the only lab module that knows every subsystem.  Producers
(``vietquant.backtest``, ``vietquant.market.flow``) and consumers (``vietquant.analytics``,
``vietquant.viz``) stay independent of each other; the mapping between them lives here,
together with the strict config parsing shared by the CLI, the local JSON tool, the live
server and ``vietquant app``.  Names not built in resolve through :mod:`vietquant.plugins`.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from vietquant import analytics as va
from vietquant import diagnostics as diag
from vietquant import plugins
from vietquant.backtest.account import ForeignAccount
from vietquant.backtest.boards import (
    OMS_MODES,
    BlockFill,
    Boards,
    NegotiatedBoard,
    OddLotBoard,
    PloBoard,
)
from vietquant.backtest.detail import IntrabarData
from vietquant.backtest.engine import BacktestConfig, BacktestResult, run_backtest
from vietquant.backtest.execution import (
    BpsCommission,
    CompositeCost,
    CostModel,
    FixedBpsSlippage,
    NoSlippage,
    PerUnitCommission,
    SellTax,
    SlippageModel,
    SquareRootImpact,
    TouchFill,
    ZeroCost,
    build_fill,
    build_slippage,
)
from vietquant.backtest.exits import ExitRules, ExitStrategy
from vietquant.backtest.financing import CashSettlement, Financing, FundingSchedule, RateSeries
from vietquant.backtest.futures_lifecycle import FuturesConfig, RollSpec
from vietquant.backtest.margin import MarginPolicy
from vietquant.backtest.orders import INTRABAR_POLICIES, TRAIL_UPDATES
from vietquant.backtest.strategy import Strategy, build_strategy
from vietquant.core.domain import AssetClass, Fill, Instrument, OrderType, from_ns, to_ms, to_ns
from vietquant.data.bars import MarketData, load_bars_csv, synthetic_universe
from vietquant.data.corporate import (
    RIGHTS_POLICIES,
    CorporateAction,
    load_actions_csv,
    parse_action,
)
from vietquant.market import micro
from vietquant.market.book import BookSnapshot, Trade
from vietquant.market.flow import (
    AvellanedaStoikovMaker,
    FlowParams,
    MarketMaker,
    MarketSimulation,
    iter_market,
)
from vietquant.markets import get_rulebook
from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import Rulebook, all_rules
from vietquant.markets.vn_status import StatusSpell, StatusTimeline, load_status_csv, parse_status
from vietquant.research.diagnostics import diagnose
from vietquant.tables import Table
from vietquant.viz import insights

SIMULATION_WARNING = (
    "Simulated results on caller-supplied or synthetic data; not evidence of tradable "
    "performance, venue rules or execution quality."
)
_MAX_SWEEP_TRIALS = 400
_MAX_BOOK_DURATION_S = 3_600
_EXTRA_SLIPPAGE = frozenset({"fixed_spread", "volume_share", "almgren_chriss", "transient"})

# Run stages that no other module times; the engine times the run itself.
_LOAD_DATA = diag.probe(__name__, "load_data")
_SUMMARIZE = diag.probe(__name__, "summarize")
_PAYLOAD = diag.probe(__name__, "payload")


class LabConfigError(ValueError):
    """A lab configuration is malformed or outside supported bounds."""


# --------------------------------------------------------------------------- config parsing


def _object(value: object, name: str, *, required: set[str], optional: set[str]) -> dict:
    if not isinstance(value, dict):
        raise LabConfigError(f"{name} must be an object")
    keys = set(value)
    if not required <= keys:
        raise LabConfigError(f"{name} is missing {sorted(required - keys)}")
    if keys - required - optional:
        raise LabConfigError(f"{name} has unknown keys {sorted(keys - required - optional)}")
    return value


def _decimal(value: object, name: str, *, minimum: Decimal | None = Decimal(0)) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise LabConfigError(f"{name} must be a decimal string or integer")
    try:
        result = Decimal(value)
    except InvalidOperation:
        raise LabConfigError(f"{name} must be a decimal string or integer") from None
    if not result.is_finite() or (minimum is not None and result < minimum):
        raise LabConfigError(f"{name} must be finite and at least {minimum}")
    return result


def _int(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise LabConfigError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _number(value: object, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise LabConfigError(f"{name} must be a number")
    result = float(value)
    if not math.isfinite(result) or not low <= result <= high:
        raise LabConfigError(f"{name} must be in [{low}, {high}]")
    return result


def _timestamp(value: object, name: str) -> datetime:
    if not isinstance(value, str):
        raise LabConfigError(f"{name} must be an ISO-8601 string")
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise LabConfigError(f"{name} must be an ISO-8601 string") from None
    if moment.tzinfo is None:
        raise LabConfigError(f"{name} must include a UTC offset")
    return moment.astimezone(UTC)


def _text(value: object, name: str, default: str = "") -> str:
    if value is None:
        return default
    if not isinstance(value, str) or len(value) > 200:
        raise LabConfigError(f"{name} must be a string of at most 200 characters")
    return value


@dataclass(frozen=True, slots=True)
class LoadedData:
    instruments: dict[str, Instrument]
    data: MarketData
    source: str


def load_data(spec: object, *, base_dir: Path | None = None) -> LoadedData:
    """Build market data from one ``synthetic``, ``csv``, ``parquet``, ``sql`` or ``source`` form.

    ``{"source": {"name": "my_feed", "params": {...}}}`` calls the registered data-source
    factory with ``params``; it must return :class:`MarketData`.  ``{"parquet": "bars.parquet"}``
    reads a Parquet file and ``{"sql": {"query": "SELECT ...", "database": "x.duckdb"}}`` runs
    one DuckDB SELECT that returns the bar columns (``database`` optional, opened read-only);
    relative paths resolve against ``base_dir``.
    """
    forms = ("synthetic", "csv", "parquet", "sql", "source")
    spec = _object(spec, "data", required=set(), optional={*forms, "instruments"})
    if sum(key in spec for key in forms) != 1:
        raise LabConfigError("data needs exactly one of synthetic, csv, parquet, sql or source")
    if "synthetic" in spec:
        synth = _object(
            spec["synthetic"],
            "data.synthetic",
            required={"symbols", "periods", "seed"},
            optional={"start", "annual_drift", "annual_vol", "n_sectors", "jump_intensity"},
        )
        symbols = synth["symbols"]
        if (
            not isinstance(symbols, list)
            or not 1 <= len(symbols) <= 64
            or len(set(symbols)) != len(symbols)
            or not all(isinstance(item, str) and item for item in symbols)
        ):
            raise LabConfigError("data.synthetic.symbols must be 1-64 unique strings")
        options: dict[str, Any] = {}
        for key, high in (("annual_drift", 2.0), ("annual_vol", 3.0), ("jump_intensity", 50.0)):
            if key in synth:
                options[key] = _number(synth[key], f"data.synthetic.{key}", -high, high)
        if "n_sectors" in synth:
            options["n_sectors"] = _int(synth["n_sectors"], "data.synthetic.n_sectors", 1, 16)
        start = _timestamp(synth.get("start", "2019-01-01T00:00:00Z"), "data.synthetic.start")
        instruments, bars = synthetic_universe(
            symbols,
            start=start,
            periods=_int(synth["periods"], "data.synthetic.periods", 30, 10_000),
            seed=_int(synth["seed"], "data.synthetic.seed", 0, 2**32 - 1),
            **options,
        )
        return LoadedData(instruments, MarketData.from_bars(bars), "synthetic")
    if "source" in spec:
        source = _object(spec["source"], "data.source", required={"name"}, optional={"params"})
        name = _text(source["name"], "data.source.name")
        factory = _plugin(plugins.data_sources, name, "data.source.name")
        data = _call_plugin("data source", name, factory, _params(source, "data.source"))
        if not isinstance(data, MarketData):
            raise LabConfigError(f"data source {name!r} must return MarketData")
        label = f"source:{name}"
    elif "csv" in spec:
        path = Path(_text(spec["csv"], "data.csv"))
        if base_dir is not None and not path.is_absolute():
            path = base_dir / path
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            bars = load_bars_csv(stream)
        data = MarketData.from_bars(bars)
        label = f"csv:{path.name}"
    else:
        data, label = _load_columnar(spec, base_dir)
    declared = spec.get("instruments", {})
    if not isinstance(declared, dict):
        raise LabConfigError("data.instruments must be an object keyed by symbol")
    instruments = {symbol: _instrument(declared.get(symbol, {}), symbol) for symbol in data.symbols}
    return LoadedData(instruments, data, label)


def _load_columnar(spec: Mapping[str, Any], base_dir: Path | None) -> tuple[MarketData, str]:
    """The ``parquet`` and ``sql`` data forms; both need the ``vietquant[data]`` extra."""
    from vietquant.data.frames import DataError
    from vietquant.data.io import read_bars, read_bars_sql

    def resolve(value: object, field: str) -> Path:
        path = Path(_text(value, field))
        return base_dir / path if base_dir is not None and not path.is_absolute() else path

    form = "parquet" if "parquet" in spec else "sql"
    try:
        if form == "parquet":
            path = resolve(spec["parquet"], "data.parquet")
            return read_bars(path, format="parquet"), f"parquet:{path.name}"
        sql = _object(spec["sql"], "data.sql", required={"query"}, optional={"database"})
        database = resolve(sql["database"], "data.sql.database") if "database" in sql else None
        query = _text(sql["query"], "data.sql.query")
        label = f"sql:{database.name}" if database is not None else "sql"
        return read_bars_sql(query, database=database), label
    except ModuleNotFoundError as exc:
        raise LabConfigError(str(exc)) from None
    except DataError as exc:
        raise LabConfigError(f"data.{form}: {exc}") from None


def _plugin(registry: plugins.Registry[Any], name: str, field: str) -> Any:
    """Resolve a plugin, surfacing registry errors as config errors on ``field``."""
    try:
        return registry.get(name)
    except plugins.PluginError as exc:
        raise LabConfigError(f"{field}: {exc}") from None


def _enabled(registry: plugins.Registry[Any], name: str, field: str) -> None:
    """Refuse a built-in that is switched off; the config parser implements those itself."""
    try:
        registry.require_enabled(name)
    except plugins.PluginError as exc:
        raise LabConfigError(f"{field}: {exc}") from None


def _params(spec: Mapping[str, Any], name: str) -> dict[str, Any]:
    params = spec.get("params", {})
    if not isinstance(params, dict):
        raise LabConfigError(f"{name}.params must be an object")
    return params


def _call_plugin(kind: str, name: str, factory: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke a plugin factory; its own validation errors become config errors."""
    try:
        return factory(*args, **kwargs)
    except (TypeError, ValueError) as exc:
        raise LabConfigError(f"invalid {kind} {name!r}: {exc}") from None


def _instrument(spec: object, symbol: str | None = None) -> Instrument:
    spec = _object(
        spec,
        "instrument",
        required=set() if symbol else {"symbol"},
        optional={"symbol", "asset_class", "currency", "tick_size", "lot_size", "multiplier"},
    )
    try:
        asset_class = AssetClass(spec.get("asset_class", "equity"))
    except ValueError:
        raise LabConfigError("instrument.asset_class is not supported") from None
    return Instrument(
        symbol=_text(spec.get("symbol", symbol), "instrument.symbol"),
        asset_class=asset_class,
        currency=_text(spec.get("currency"), "instrument.currency", "USD"),
        tick_size=_decimal(spec.get("tick_size", "0.01"), "instrument.tick_size"),
        lot_size=_decimal(spec.get("lot_size", "1"), "instrument.lot_size"),
        multiplier=_decimal(spec.get("multiplier", "1"), "instrument.multiplier"),
    )


def _cost_model(spec: object) -> CostModel:
    """Built-in fee schedule, or ``{"model": name, "params": {...}}`` for a plugin."""
    if isinstance(spec, dict) and "model" in spec:
        spec = _object(spec, "costs", required={"model"}, optional={"params"})
        name = _text(spec["model"], "costs.model")
        factory = _plugin(plugins.cost_models, name, "costs.model")
        model = _call_plugin("cost model", name, factory, _params(spec, "costs"))
        if not callable(getattr(model, "fee", None)):
            raise LabConfigError(f"cost model {name!r} must provide fee()")
        return model
    spec = _object(
        spec or {},
        "costs",
        required=set(),
        optional={"commission_bps", "min_commission", "per_unit", "sell_tax_bps"},
    )
    models = []
    minimum = _decimal(spec.get("min_commission", "0"), "costs.min_commission")
    if "commission_bps" in spec:
        models.append(
            BpsCommission(_decimal(spec["commission_bps"], "costs.commission_bps"), minimum)
        )
    if "per_unit" in spec:
        models.append(PerUnitCommission(_decimal(spec["per_unit"], "costs.per_unit"), minimum))
    if "sell_tax_bps" in spec:
        models.append(SellTax(_decimal(spec["sell_tax_bps"], "costs.sell_tax_bps")))
    if not models:
        return ZeroCost()
    return models[0] if len(models) == 1 else CompositeCost(*models)


def _slippage_model(spec: object) -> SlippageModel:
    if spec is None:
        return NoSlippage()
    if isinstance(spec, dict) and spec.get("model") in _EXTRA_SLIPPAGE:
        name = spec["model"]
        _enabled(plugins.slippage_models, name, "slippage.model")
        try:
            return build_slippage(name, {k: v for k, v in spec.items() if k != "model"})
        except ValueError as exc:
            raise LabConfigError(f"slippage.{name}: {exc}") from None
    spec = _object(spec, "slippage", required={"model"}, optional={"bps", "coefficient", "params"})
    name = _text(spec["model"], "slippage.model")
    _enabled(plugins.slippage_models, name, "slippage.model")
    if name not in plugins.slippage_models.reserved:
        if set(spec) - {"model", "params"}:
            raise LabConfigError("plugin slippage models take only model and params")
        factory = _plugin(plugins.slippage_models, name, "slippage.model")
        model = _call_plugin("slippage model", name, factory, _params(spec, "slippage"))
        if not callable(getattr(model, "adjust", None)):
            raise LabConfigError(f"slippage model {name!r} must provide adjust()")
        return model
    if "params" in spec:
        raise LabConfigError("built-in slippage models take bps or coefficient, not params")
    if name == "none":
        return NoSlippage()
    if name == "fixed_bps":
        return FixedBpsSlippage(_decimal(spec.get("bps", "0"), "slippage.bps"))
    return SquareRootImpact(_decimal(spec.get("coefficient", "0.1"), "slippage.coefficient"))


def _market(market_id: object, name: str) -> Rulebook:
    if not isinstance(market_id, str):
        raise LabConfigError(f"{name} must be a market id such as 'vn.hose'")
    try:
        return get_rulebook(market_id)
    except ValueError as exc:
        raise LabConfigError(f"{name}: {exc}") from None


def _market_rules(spec: Mapping[str, Any], symbols: Sequence[str]) -> dict[str, Rulebook]:
    """``market`` applies to every symbol; ``instruments[symbol].market`` overrides it."""
    default = spec.get("market")
    rules = {} if default is None else dict.fromkeys(symbols, _market(default, "market"))
    declared = spec.get("instruments")
    if declared is None:
        return rules
    if not isinstance(declared, dict):
        raise LabConfigError("instruments must be an object keyed by symbol")
    unknown = sorted(set(declared) - set(symbols))
    if unknown:
        raise LabConfigError(f"instruments names symbols not in the data: {unknown}")
    for symbol, entry in declared.items():
        entry = _object(entry, f"instruments.{symbol}", required=set(), optional={"market"})
        if "market" in entry:
            rules[symbol] = _market(entry["market"], f"instruments.{symbol}.market")
    return rules


def _corporate_actions(
    spec: object, base_dir: Path | None
) -> tuple[tuple[CorporateAction, ...], Decimal, bool, str]:
    spec = _object(
        spec,
        "corporate_actions",
        required=set(),
        optional={"path", "actions", "dividend_tax", "reinvest_dividends", "rights_policy"},
    )
    if ("path" in spec) == ("actions" in spec):
        raise LabConfigError("corporate_actions needs exactly one of path or actions")
    try:
        if "path" in spec:
            path = Path(_text(spec["path"], "corporate_actions.path"))
            if base_dir is not None and not path.is_absolute():
                path = base_dir / path
            actions = load_actions_csv(path)
        else:
            records = spec["actions"]
            if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
                raise LabConfigError("corporate_actions.actions must be a list of objects")
            actions = [
                parse_action(r, where=f"corporate_actions.actions[{i}]")
                for i, r in enumerate(records)
            ]
    except OSError as exc:
        raise LabConfigError(f"corporate_actions.path: {exc.strerror or exc}") from None
    except ValueError as exc:
        if isinstance(exc, LabConfigError):
            raise
        raise LabConfigError(f"corporate_actions: {exc}") from None
    tax = _decimal(spec.get("dividend_tax", "0"), "corporate_actions.dividend_tax")
    if tax >= 1:
        raise LabConfigError("corporate_actions.dividend_tax must be below 1")
    reinvest = spec.get("reinvest_dividends", False)
    if not isinstance(reinvest, bool):
        raise LabConfigError("corporate_actions.reinvest_dividends must be a boolean")
    rights_policy = _text(spec.get("rights_policy"), "corporate_actions.rights_policy", "subscribe")
    if rights_policy not in RIGHTS_POLICIES:
        raise LabConfigError(
            f"corporate_actions.rights_policy must be one of {list(RIGHTS_POLICIES)}"
        )
    return tuple(actions), tax, reinvest, rights_policy


def _date(value: object, name: str) -> date:
    if not isinstance(value, str):
        raise LabConfigError(f"{name} must be an ISO date string (YYYY-MM-DD)")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise LabConfigError(f"{name} must be an ISO date string (YYYY-MM-DD)") from None


def _flag(value: object, name: str, default: bool = False) -> bool:
    if value is None:
        return default
    if not isinstance(value, bool):
        raise LabConfigError(f"{name} must be a boolean")
    return value


def _rate(value: object, name: str, *, minimum: Decimal | None = Decimal(0)) -> RateSeries:
    """A constant rate (decimal string) or a step series ``{"YYYY-MM-DD": rate}``."""
    if isinstance(value, dict):
        return RateSeries(
            {
                _date(k, f"{name} key"): _decimal(v, f"{name}[{k}]", minimum=minimum)
                for k, v in value.items()
            }
        )
    return RateSeries(_decimal(value, name, minimum=minimum))


def _symbols_in(names: Sequence[str], symbols: Sequence[str], where: str) -> None:
    unknown = sorted(set(names) - set(symbols))
    if unknown:
        raise LabConfigError(f"{where} names symbols not in the data: {unknown}")


def _financing(
    spec: object, symbols: Sequence[str]
) -> tuple[Financing | None, CashSettlement | None]:
    """The ``financing`` block: rates, borrow, locate, funding and ``cash_settlement``."""
    if spec is None:
        return None, None
    spec = _object(
        spec,
        "financing",
        required=set(),
        optional={
            "margin_apr",
            "cash_apr",
            "day_count",
            "borrow",
            "default_borrow",
            "locate",
            "funding",
            "cash_settlement",
        },
    )
    settlement = None
    raw = spec.get("cash_settlement")
    if raw is True or isinstance(raw, dict):
        block = _object(
            {} if raw is True else raw,
            "financing.cash_settlement",
            required=set(),
            optional={"days", "advance_fee_apr", "day_count"},
        )
        try:
            settlement = CashSettlement(
                days=None
                if block.get("days") is None
                else _int(block["days"], "financing.cash_settlement.days", 0, 30),
                advance_fee_apr=None
                if block.get("advance_fee_apr") is None
                else _decimal(
                    block["advance_fee_apr"], "financing.cash_settlement.advance_fee_apr"
                ),
                day_count=_int(
                    block.get("day_count", 365), "financing.cash_settlement.day_count", 360, 365
                ),
            )
        except ValueError as exc:
            if isinstance(exc, LabConfigError):
                raise
            raise LabConfigError(f"financing.cash_settlement: {exc}") from None
    elif raw not in (None, False):
        raise LabConfigError("financing.cash_settlement must be true, false or an object")
    others = {k: v for k, v in spec.items() if k != "cash_settlement"}
    if not others:
        return None, settlement
    borrow = spec.get("borrow", {})
    locate = spec.get("locate", {})
    funding = spec.get("funding", {})
    for key, value in (("borrow", borrow), ("locate", locate), ("funding", funding)):
        if not isinstance(value, dict):
            raise LabConfigError(f"financing.{key} must be an object keyed by symbol")
        _symbols_in(list(value), symbols, f"financing.{key}")
    schedules = {}
    for symbol, entry in funding.items():
        entry = _object(
            entry,
            f"financing.funding.{symbol}",
            required=set(),
            optional={"rate", "rates", "interval_hours"},
        )
        rates = entry.get("rates", {})
        if not isinstance(rates, dict):
            raise LabConfigError(f"financing.funding.{symbol}.rates must be an object")
        try:
            schedules[symbol] = FundingSchedule(
                {
                    int(k): _decimal(v, f"financing.funding.{symbol}.rates[{k}]", minimum=None)
                    for k, v in rates.items()
                },
                _decimal(entry.get("rate", "0"), f"financing.funding.{symbol}.rate", minimum=None),
                _int(
                    entry.get("interval_hours", 8),
                    f"financing.funding.{symbol}.interval_hours",
                    1,
                    24,
                ),
            )
        except ValueError as exc:
            if isinstance(exc, LabConfigError):
                raise
            raise LabConfigError(f"financing.funding.{symbol}: {exc}") from None
    try:
        financing = Financing(
            margin_apr=_rate(spec.get("margin_apr", "0"), "financing.margin_apr"),
            cash_apr=_rate(spec.get("cash_apr", "0"), "financing.cash_apr"),
            day_count=_int(spec.get("day_count", 365), "financing.day_count", 360, 365),
            borrow={s: _rate(v, f"financing.borrow.{s}") for s, v in borrow.items()},
            default_borrow=_rate(spec.get("default_borrow", "0"), "financing.default_borrow"),
            locate={s: _rate(v, f"financing.locate.{s}") for s, v in locate.items()},
            funding=schedules,
        )
    except ValueError as exc:
        if isinstance(exc, LabConfigError):
            raise
        raise LabConfigError(f"financing: {exc}") from None
    return financing, settlement


def _margin_policy(spec: object) -> MarginPolicy | None:
    if spec is None:
        return None
    spec = _object(
        spec,
        "margin",
        required=set(),
        optional={
            "initial",
            "maintenance",
            "futures_maintenance_ratio",
            "warn",
            "buffer",
            "order",
            "liquidation_fee_rate",
        },
    )
    defaults = MarginPolicy()
    kwargs: dict[str, Any] = {
        key: _decimal(spec[key], f"margin.{key}")
        for key in (
            "initial",
            "maintenance",
            "futures_maintenance_ratio",
            "warn",
            "buffer",
            "liquidation_fee_rate",
        )
        if key in spec
    }
    if "order" in spec:
        kwargs["order"] = _text(spec["order"], "margin.order")
    if "maintenance" not in kwargs and "initial" in kwargs:
        kwargs["maintenance"] = min(defaults.maintenance, kwargs["initial"])
    try:
        return MarginPolicy(**kwargs)
    except ValueError as exc:
        raise LabConfigError(f"margin: {exc}") from None


def _cash_flows(spec: object) -> dict[date, Decimal]:
    if spec is None:
        return {}
    if not isinstance(spec, dict):
        raise LabConfigError("cash_flows must be an object {date: amount}")
    return {
        _date(day, "cash_flows key"): _decimal(amount, f"cash_flows[{day}]", minimum=None)
        for day, amount in spec.items()
    }


def _initial_positions(spec: object, symbols: Sequence[str]) -> dict[str, tuple[Decimal, Decimal]]:
    if spec is None:
        return {}
    if not isinstance(spec, dict):
        raise LabConfigError("initial_positions must be an object keyed by symbol")
    _symbols_in(list(spec), symbols, "initial_positions")
    out = {}
    for symbol, entry in spec.items():
        entry = _object(
            entry, f"initial_positions.{symbol}", required={"quantity", "cost"}, optional=set()
        )
        out[symbol] = (
            _decimal(entry["quantity"], f"initial_positions.{symbol}.quantity", minimum=None),
            _decimal(entry["cost"], f"initial_positions.{symbol}.cost"),
        )
    return out


def _futures(spec: object, symbols: Sequence[str]) -> FuturesConfig | None:
    if spec is None:
        return None
    spec = _object(
        spec,
        "futures",
        required=set(),
        optional={
            "symbols",
            "settle_prices",
            "expiries",
            "final_prices",
            "investor_type",
            "roll",
            "auto_expiry",
        },
    )
    names = spec.get("symbols")
    if names is not None:
        if not isinstance(names, list) or not all(isinstance(s, str) for s in names):
            raise LabConfigError("futures.symbols must be a list of symbols")
        _symbols_in(names, symbols, "futures.symbols")
    settle = spec.get("settle_prices", {})
    expiries = spec.get("expiries", {})
    finals = spec.get("final_prices", {})
    for key, value in (("settle_prices", settle), ("expiries", expiries), ("final_prices", finals)):
        if not isinstance(value, dict):
            raise LabConfigError(f"futures.{key} must be an object keyed by symbol")
        _symbols_in(list(value), symbols, f"futures.{key}")
    rolls = spec.get("roll", [])
    if not isinstance(rolls, list):
        raise LabConfigError("futures.roll must be a list")
    specs = []
    for i, entry in enumerate(rolls):
        entry = _object(entry, f"futures.roll[{i}]", required={"day", "from", "to"}, optional=set())
        specs.append(
            RollSpec(
                _date(entry["day"], f"futures.roll[{i}].day"),
                _text(entry["from"], f"futures.roll[{i}].from"),
                _text(entry["to"], f"futures.roll[{i}].to"),
            )
        )
    investor = spec.get("investor_type")
    try:
        return FuturesConfig(
            symbols=None if names is None else frozenset(names),
            settle_prices={
                s: {
                    _date(d, f"futures.settle_prices.{s} key"): _decimal(
                        p, f"futures.settle_prices.{s}[{d}]"
                    )
                    for d, p in series.items()
                }
                for s, series in settle.items()
            },
            expiries={s: _date(d, f"futures.expiries.{s}") for s, d in expiries.items()},
            final_prices={s: _decimal(p, f"futures.final_prices.{s}") for s, p in finals.items()},
            investor_type=None if investor is None else _text(investor, "futures.investor_type"),
            roll=tuple(specs),
            auto_expiry=_flag(spec.get("auto_expiry"), "futures.auto_expiry", True),
        )
    except ValueError as exc:
        if isinstance(exc, LabConfigError):
            raise
        raise LabConfigError(f"futures: {exc}") from None


def _foreign(spec: object, symbols: Sequence[str]) -> ForeignAccount | None:
    if spec is None:
        return None
    spec = _object(spec, "foreign", required={"rooms"}, optional=set())
    rooms = spec["rooms"]
    if not isinstance(rooms, dict):
        raise LabConfigError("foreign.rooms must be an object {symbol: shares}")
    _symbols_in(list(rooms), symbols, "foreign.rooms")
    return ForeignAccount({s: _int(r, f"foreign.rooms.{s}", 0, 10**13) for s, r in rooms.items()})


def _statuses(spec: object, symbols: Sequence[str], base_dir: Path | None) -> StatusTimeline | None:
    """``statuses``: ``{"path": "status.csv"}`` or ``{"spells": [{symbol, start, status}]}``."""
    if spec is None:
        return None
    spec = _object(spec, "statuses", required=set(), optional={"path", "spells"})
    if ("path" in spec) == ("spells" in spec):
        raise LabConfigError("statuses needs exactly one of path or spells")
    try:
        if "path" in spec:
            path = Path(_text(spec["path"], "statuses.path"))
            if base_dir is not None and not path.is_absolute():
                path = base_dir / path
            timeline = load_status_csv(path)
        else:
            rows = spec["spells"]
            if not isinstance(rows, list):
                raise LabConfigError("statuses.spells must be a list")
            spells = []
            for i, row in enumerate(rows):
                row = _object(
                    row,
                    f"statuses.spells[{i}]",
                    required={"symbol", "start", "status"},
                    optional={"end", "code"},
                )
                end = row.get("end")
                spells.append(
                    StatusSpell(
                        _text(row["symbol"], "statuses.symbol"),
                        _date(row["start"], "statuses.start"),
                        None if end is None else _date(end, "statuses.end"),
                        parse_status(_text(row["status"], "statuses.status")),
                        _text(row.get("code"), "statuses.code"),
                    )
                )
            timeline = StatusTimeline(spells)
    except OSError as exc:
        raise LabConfigError(f"statuses.path: {exc.strerror or exc}") from None
    except (ValueError, TypeError) as exc:
        if isinstance(exc, LabConfigError):
            raise
        raise LabConfigError(f"statuses: {exc}") from None
    _symbols_in(list(timeline.symbols), symbols, "statuses")
    return timeline


def _fill_policy(spec: object) -> TouchFill:
    if spec is None:
        return TouchFill()
    if not isinstance(spec, dict):
        raise LabConfigError("execution.fill must be an object")
    try:
        return build_fill(spec)
    except ValueError as exc:
        raise LabConfigError(f"execution.fill: {exc}") from None


def _type_participation(spec: object) -> dict[str, Decimal]:
    if spec is None:
        return {}
    if not isinstance(spec, dict):
        raise LabConfigError("execution.type_participation must be an object")
    kinds = {kind.value for kind in OrderType}
    out: dict[str, Decimal] = {}
    for kind, cap in spec.items():
        value = _decimal(cap, f"execution.type_participation.{kind}")
        if kind not in kinds or not Decimal(0) < value <= 1:
            raise LabConfigError(f"execution.type_participation.{kind} must lie in (0, 1]")
        out[str(kind)] = value
    return out


_SLIP_TYPES = ("market", "at_open", "at_close", "mtl")


def _slip_types(spec: object) -> tuple[str, ...] | None:
    if spec is None:
        return None
    if not isinstance(spec, list) or not all(t in _SLIP_TYPES for t in spec):
        raise LabConfigError(f"execution.slip_types must be a list drawn from {list(_SLIP_TYPES)}")
    return tuple(spec)


def _share(value: object, name: str) -> Decimal | None:
    """A fraction in (0, 1], or ``None`` for no cap."""
    if value is None:
        return None
    out = _decimal(value, name)
    if not Decimal(0) < out <= 1:
        raise LabConfigError(f"{name} must lie in (0, 1]")
    return out


def _discount(value: object, name: str) -> Decimal:
    out = _decimal(value, name)
    if out >= 10_000:
        raise LabConfigError(f"{name} must be below 10000")
    return out


def _board_spec(spec: object, name: str, optional: set[str]) -> dict | None:
    """``null`` / ``false`` leave a board off, ``true`` turns it on with defaults."""
    if spec is None or spec is False:
        return None
    if spec is True:
        return {}
    return _object(spec, name, required=set(), optional=optional)


def _boards(execution: Mapping[str, Any]) -> Boards | None:
    """``execution.plo`` / ``negotiated`` / ``odd_lot``: the extra order boards."""
    plo = _board_spec(execution.get("plo"), "execution.plo", {"participation"})
    neg = _board_spec(
        execution.get("negotiated"),
        "execution.negotiated",
        {"min_quantity", "discount_bps", "cap_adv", "tick"},
    )
    odd = _board_spec(
        execution.get("odd_lot"), "execution.odd_lot", {"discount_bps", "participation"}
    )
    if plo is None and neg is None and odd is None:
        return None
    board_plo = board_neg = board_odd = None
    if plo is not None:
        board_plo = PloBoard(_share(plo.get("participation"), "execution.plo.participation"))
    if neg is not None:
        sizes = neg.get("min_quantity", {})
        if not isinstance(sizes, dict):
            raise LabConfigError(
                "execution.negotiated.min_quantity must be an object {market: shares}"
            )
        minimum = {
            str(k): _decimal(v, f"execution.negotiated.min_quantity.{k}", minimum=Decimal(1))
            for k, v in sizes.items()
        }
        block = BlockFill(
            _discount(neg.get("discount_bps", "0"), "execution.negotiated.discount_bps"),
            _share(neg.get("cap_adv"), "execution.negotiated.cap_adv"),
        )
        tick = _decimal(
            neg.get("tick", "1"), "execution.negotiated.tick", minimum=Decimal("0.0001")
        )
        board_neg = NegotiatedBoard(block, minimum, tick)
    if odd is not None:
        board_odd = OddLotBoard(
            _discount(odd.get("discount_bps", "0"), "execution.odd_lot.discount_bps"),
            _share(odd.get("participation"), "execution.odd_lot.participation"),
        )
    return Boards(board_plo, board_neg, board_odd)


def _oms(value: object) -> str:
    if value not in OMS_MODES:
        raise LabConfigError(f"account.oms must be one of {list(OMS_MODES)}")
    return str(value)


def _detail(spec: object, base_dir: Path | None) -> IntrabarData | None:
    """``detail``: ``{"bars": <data spec of finer bars>}`` (intrabar order resolution)."""
    if spec is None:
        return None
    spec = _object(spec, "detail", required={"bars"}, optional=set())
    finer = load_data(spec["bars"], base_dir=base_dir).data
    try:
        return IntrabarData([bar for symbol in finer.symbols for bar in finer.rows(symbol)])
    except ValueError as exc:
        raise LabConfigError(f"detail: {exc}") from None


def with_market_instruments(
    instruments: Mapping[str, Instrument], markets: Mapping[str, MarketRules | Rulebook]
) -> dict[str, Instrument]:
    """Ruled symbols take currency, lot, finest tick and multiplier from their venue.

    For a rulebook the finest tick over every version and the finest lot (one share when any
    version has an odd-lot board) are used; the engine conforms orders to the version in force."""
    out = dict(instruments)
    for symbol, source in markets.items():
        versions = all_rules(source)
        latest = versions[-1]
        out[symbol] = replace(
            out[symbol],
            currency=latest.currency,
            tick_size=min(tick for r in versions for _, tick in r.ticks.steps),
            lot_size=Decimal(1)
            if any(r.odd_lot_allowed for r in versions)
            else min(r.lot_size for r in versions),
            multiplier=latest.multiplier,
        )
    return out


def backtest_config(
    spec: Mapping[str, Any], symbols: Sequence[str], *, base_dir: Path | None = None
) -> BacktestConfig:
    account = _object(
        spec.get("account", {}),
        "account",
        required=set(),
        optional={"initial_cash", "currency", "max_leverage", "allow_short", "oms"},
    )
    execution = _object(
        spec.get("execution", {}),
        "execution",
        required=set(),
        optional={
            "max_participation",
            "rounding",
            "intrabar",
            "emulate_conditional",
            "stop_latency_bars",
            "trail_update",
            "fill",
            "type_participation",
            "slip_types",
            "auction_bps",
            "fill_zero_volume",
            "detail",
            "reject_prob",
            "reject_seed",
            "plo",
            "negotiated",
            "odd_lot",
        },
    )
    benchmark = spec.get("benchmark")
    if benchmark is not None and benchmark not in symbols:
        raise LabConfigError("benchmark must be one of the data symbols or null")
    allow_short = account.get("allow_short", False)
    if not isinstance(allow_short, bool):
        raise LabConfigError("account.allow_short must be a boolean")
    participation = execution.get("max_participation")
    rounding = execution.get("rounding", "round")
    if rounding not in ("round", "reject"):
        raise LabConfigError("execution.rounding must be 'round' or 'reject'")
    intrabar = execution.get("intrabar", "pessimistic")
    if intrabar not in INTRABAR_POLICIES:
        raise LabConfigError(f"execution.intrabar must be one of {list(INTRABAR_POLICIES)}")
    trail_update = execution.get("trail_update", "completed")
    if trail_update not in TRAIL_UPDATES:
        raise LabConfigError(f"execution.trail_update must be one of {list(TRAIL_UPDATES)}")
    emulate = execution.get("emulate_conditional", True)
    if not isinstance(emulate, bool):
        raise LabConfigError("execution.emulate_conditional must be a boolean")
    latency = _int(execution.get("stop_latency_bars", 0), "execution.stop_latency_bars", 0, 1000)
    markets = _market_rules(spec, symbols)
    currencies = sorted({rules.currency for rules in markets.values()})
    default_currency = currencies[0] if len(currencies) == 1 else "USD"
    actions: tuple[CorporateAction, ...] = ()
    dividend_tax, reinvest, rights_policy = Decimal(0), False, "subscribe"
    if spec.get("corporate_actions") is not None:
        actions, dividend_tax, reinvest, rights_policy = _corporate_actions(
            spec["corporate_actions"], base_dir
        )
    fill = _fill_policy(execution.get("fill"))
    type_participation = _type_participation(execution.get("type_participation"))
    slip_types = _slip_types(execution.get("slip_types"))
    auction_bps = _decimal(execution.get("auction_bps", "0"), "execution.auction_bps")
    fill_zero_volume = execution.get("fill_zero_volume", False)
    if not isinstance(fill_zero_volume, bool):
        raise LabConfigError("execution.fill_zero_volume must be a boolean")
    if execution.get("detail") is not None and spec.get("detail") is not None:
        raise LabConfigError("give detail at the top level or in execution, not both")
    detail = _detail(execution.get("detail", spec.get("detail")), base_dir)
    oms = _oms(account.get("oms", "netting"))
    reject_prob = _number(execution.get("reject_prob", 0), "execution.reject_prob", 0.0, 1.0)
    reject_seed = _int(execution.get("reject_seed", 0), "execution.reject_seed", 0, 2**63 - 1)
    boards = _boards(execution)
    financing, cash_settlement = _financing(spec.get("financing"), symbols)
    try:
        return BacktestConfig(
            initial_cash=_decimal(account.get("initial_cash", "1000000"), "account.initial_cash"),
            base_currency=_text(account.get("currency"), "account.currency", default_currency),
            cost=None if spec.get("costs") is None else _cost_model(spec["costs"]),
            slippage=_slippage_model(spec.get("slippage")),
            max_participation=None
            if participation is None
            else _decimal(participation, "execution.max_participation"),
            max_leverage=_decimal(account.get("max_leverage", "1"), "account.max_leverage"),
            allow_short=allow_short,
            benchmark=benchmark,
            markets=markets,
            rounding=rounding,
            intrabar=intrabar,
            emulate_conditional=emulate,
            stop_latency_bars=latency,
            trail_update=trail_update,
            corporate_actions=actions,
            dividend_tax=dividend_tax,
            reinvest_dividends=reinvest,
            rights_policy=rights_policy,
            fill=fill,
            type_participation=type_participation,
            slip_types=slip_types,
            auction_bps=auction_bps,
            fill_zero_volume=fill_zero_volume,
            detail=detail,
            financing=financing,
            cash_settlement=cash_settlement,
            margin=_margin_policy(spec.get("margin")),
            cash_flows=_cash_flows(spec.get("cash_flows")),
            initial_positions=_initial_positions(spec.get("initial_positions"), symbols),
            futures=_futures(spec.get("futures"), symbols),
            foreign=_foreign(spec.get("foreign"), symbols),
            statuses=_statuses(spec.get("statuses"), symbols, base_dir),
            boards=boards,
            oms=oms,
            reject_prob=reject_prob,
            reject_seed=reject_seed,
        )
    except ValueError as exc:
        if isinstance(exc, LabConfigError):
            raise
        raise LabConfigError(str(exc)) from None


# --------------------------------------------------------------------------- backtests

_BACKTEST_KEYS = {
    "title",
    "data",
    "strategy",
    "account",
    "costs",
    "slippage",
    "execution",
    "exits",
    "market",
    "instruments",
    "corporate_actions",
    "financing",
    "margin",
    "cash_flows",
    "initial_positions",
    "futures",
    "foreign",
    "statuses",
    "detail",
    "benchmark",
    "analysis",
    "sweep",
    "regime",
    "macro",
    "study",
}


@dataclass(frozen=True, slots=True)
class BacktestRun:
    """A completed run with its analytics and the dashboard payload.

    In Jupyter, VS Code and Colab the run renders as the full interactive dashboard.
    """

    result: BacktestResult
    summary: dict[str, Any]
    payload: dict[str, Any]
    instruments: dict[str, Instrument]
    data: MarketData

    def tables(self) -> dict[str, Table]:
        """Equity, weights, orders, fills, trades and positions as :class:`Table` objects."""
        from vietquant.backtest.tables import result_tables

        return result_tables(self.result, self.instruments)

    def _repr_html_(self) -> str:
        from vietquant.viz.notebook import show

        return show(self.payload)._repr_html_()

    def tearsheet(self) -> str:
        """A standalone, printable HTML report (no JavaScript needed)."""
        from vietquant.viz.svg import tearsheet

        return tearsheet(self)


def strategy_spec(spec: object) -> tuple[str, dict[str, Any]]:
    spec = _object(spec, "strategy", required={"name"}, optional={"params"})
    name = _text(spec["name"], "strategy.name")
    if name not in plugins.strategies:
        raise LabConfigError(f"strategy.name must be one of {plugins.strategies.names()}")
    return name, _params(spec, "strategy")


def resolve_file_params(params: dict[str, Any], base_dir: Path | None) -> dict[str, Any]:
    """Resolve relative ``*_file`` strategy parameters against the config file's directory."""
    if base_dir is None:
        return params
    resolved = dict(params)
    for key, value in params.items():
        if key.endswith("_file") and isinstance(value, str) and not Path(value).is_absolute():
            resolved[key] = str(base_dir / value)
    return resolved


# Private names kept for ``cli/audit.py``, which still imports them.
_strategy_spec = strategy_spec
_resolve_file_params = resolve_file_params


# ------------------------------------------------------------------- untrusted configs
#
# A lab-like config can name files in many places (``data``, ``execution.detail.bars``,
# ``corporate_actions.path``, ``statuses.path``, any ``*_file`` strategy parameter, nested
# strategies, ``study``, ``macro``, analysis stores, DuckDB SQL).  Callers that do not own the
# machine (the HTTP API, the desktop app, MCP tools, the local JSON tool) run every config through
# :func:`guard_untrusted_config` instead of keeping per-surface key lists.

UNTRUSTED_FORBIDDEN_KEYS = frozenset({"study", "macro", "store"})
UNTRUSTED_PATH_KEYS = frozenset(
    {"path", "paths", "file", "files", "csv", "parquet", "sql", "source", "database", "dir"}
)
_UNTRUSTED_DATA_FORMS = frozenset({"synthetic", "csv", "instruments"})
_UNTRUSTED_DEPTH = 64
SEARCH_ROOTS = frozenset(
    {
        "strategy", "costs", "slippage", "account", "execution", "exits", "market", "markets",
        "margin", "financing", "futures", "foreign", "benchmark", "instruments", "analysis",
    }
)  # fmt: skip
SEARCH_BLOCKED_SEGMENTS = frozenset(
    {
        "data", "detail", "bars", "path", "paths", "file", "files", "store", "csv", "parquet",
        "sql", "source", "database", "dir", "study", "macro", "sweep", "query", "dataset",
    }
)  # fmt: skip


def contain_workspace_file(
    name: object, where: str, *, workspace: Path | str | None, allow_absolute: bool = False
) -> str:
    """The resolved absolute path of ``name`` inside ``workspace`` (an existing file).

    Rejects absolute, ``~``, drive, backslash, NUL and ``..`` names (``allow_absolute`` admits an
    absolute name that already resolves inside the workspace, for re-checking a config this
    function has rewritten) and anything that resolves, through symlinks, outside the workspace."""
    if workspace is None:
        raise LabConfigError(f"{where} is disabled: start the server with --workspace.")
    root = Path(workspace).resolve()
    absolute = isinstance(name, str) and allow_absolute and Path(name).is_absolute()
    bad = (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or "\0" in name
        or (not absolute and (name.startswith(("/", "~")) or re.match(r"[A-Za-z]:", name)))
        or ".." in name.split("/")
    )
    if bad:
        raise LabConfigError(f"{where} must be a relative path inside the workspace.")
    assert isinstance(name, str)
    target = (root / name).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise LabConfigError(f"{where} was not found in the workspace.")
    return str(target)


def refuse_files(name: object, where: str) -> str:
    """The containment rule of surfaces that may not open any file."""
    raise LabConfigError(f"{where}: file access is not available here")


def check_search_name(name: object) -> None:
    """Allow a search/sweep parameter name: a bare strategy parameter or a dotted path under
    one of :data:`SEARCH_ROOTS`, with no file-bearing segment and no ``*_file`` name."""
    if not isinstance(name, str) or not name:
        raise LabConfigError("a search parameter name must be a non-empty string")
    parts = name.split(".")
    bad = (len(parts) > 1 and parts[0] not in SEARCH_ROOTS) or any(
        not part or part in SEARCH_BLOCKED_SEGMENTS or part.endswith("_file") for part in parts
    )
    if bad:
        raise LabConfigError(f"parameter {name!r} cannot be searched: it could name a file or data")


def _untrusted_data(value: object, where: str, contain: Any) -> object:
    if not isinstance(value, dict):
        return value  # the config parser reports the shape error
    extra = sorted(set(value) - _UNTRUSTED_DATA_FORMS)
    if extra:
        raise LabConfigError(
            f"{where}: only 'synthetic' or workspace 'csv' data is accepted here (got {extra})."
        )
    out = dict(value)
    if "csv" in out:
        out["csv"] = contain(out["csv"], f"{where}.csv")
    if "instruments" in out:
        out["instruments"] = _untrusted_walk(
            out["instruments"], (*_where_parts(where), "instruments"), contain
        )
    return out


def _where_parts(where: str) -> tuple[str, ...]:
    return tuple(where.split("."))


def _untrusted_walk(node: Any, path: tuple[str, ...], contain: Any) -> Any:
    if len(path) > _UNTRUSTED_DEPTH:
        raise LabConfigError("the config is nested too deeply")
    if isinstance(node, list):
        return [_untrusted_walk(item, (*path, str(i)), contain) for i, item in enumerate(node)]
    if not isinstance(node, dict):
        return node
    out: dict[str, Any] = {}
    for key, value in node.items():
        where = ".".join((*path, str(key)))
        if not isinstance(key, str):
            raise LabConfigError(f"{where}: keys must be strings")
        if key in UNTRUSTED_FORBIDDEN_KEYS:
            raise LabConfigError(f"{where} is not accepted here: it opens or writes a file.")
        parent = path[-1:]
        if (key == "data" and path in ((), ("env", "config"))) or (
            key == "bars" and parent == ("detail",)
        ):
            out[key] = _untrusted_data(value, where, contain)
        elif parent == ("analysis",) and (
            key == "report_currency" or (key == "risk_free" and isinstance(value, dict))
        ):
            raise LabConfigError(f"{where} reads a macro store, which is not accepted here.")
        elif key.endswith("_file") or key in UNTRUSTED_PATH_KEYS:
            if value is not None and not isinstance(value, str):
                raise LabConfigError(f"{where} must be a plain path string here.")
            out[key] = None if value is None else contain(value, where)
        else:
            if key == "param" and "sweep" in path:
                check_search_name(value)
            out[key] = _untrusted_walk(value, (*path, key), contain)
    return out


def guard_untrusted_config(config: Any, contain: Any) -> Any:
    """A sanitised deep copy of a lab-like config for an untrusted caller, or ``LabConfigError``.

    ``study``, ``macro``, any ``store`` and the analysis store forms are refused outright.  Every
    ``data`` (and ``detail.bars``) section may only be ``synthetic`` or ``csv``; every ``*_file``
    key and every ``path``/``csv``/``parquet``/``sql``/``source``/``database`` key anywhere else
    (nested strategies included) must be a string that ``contain(value, where) -> str`` accepts,
    and the returned copy carries the string ``contain`` returned (a resolved path), so the file
    that was checked is the file that is opened.  Sweep parameter names obey
    :func:`check_search_name`."""
    return _untrusted_walk(config, (), contain)


def strategy_catalog() -> dict[str, Any]:
    """Every resolvable strategy with its one-line description and default parameters.

    Strategies whose plugin fails to load are listed with an ``error`` instead.
    """
    import inspect

    catalog: dict[str, Any] = {}
    for name in plugins.strategies.names():
        try:
            cls = plugins.strategies.get(name)
        except plugins.PluginError as exc:
            catalog[name] = {"error": str(exc)}
            continue
        catalog[name] = {
            "description": (inspect.getdoc(cls) or "").split("\n", 1)[0],
            "params": {
                param.name: None if param.default is inspect.Parameter.empty else param.default
                for param in inspect.signature(cls).parameters.values()
                if param.kind in (param.KEYWORD_ONLY, param.POSITIONAL_OR_KEYWORD)
            },
        }
    return catalog


def _analysis(spec: object) -> dict[str, Any]:
    spec = _object(
        spec or {},
        "analysis",
        required=set(),
        optional={"periods_per_year", "rolling_window", "factor", "risk_free", "report_currency"},
    )
    factor = spec.get("factor")
    if factor is not None:
        factor = _object(
            factor, "analysis.factor", required={"type"}, optional={"lookback", "skip", "horizon"}
        )
        if factor["type"] != "momentum":
            raise LabConfigError("analysis.factor.type must be momentum")
        factor = {
            "lookback": _int(factor.get("lookback", 126), "analysis.factor.lookback", 2, 1000),
            "skip": _int(factor.get("skip", 21), "analysis.factor.skip", 0, 500),
            "horizon": _int(factor.get("horizon", 21), "analysis.factor.horizon", 1, 500),
        }
        if factor["skip"] >= factor["lookback"]:
            raise LabConfigError("analysis.factor.skip must be smaller than lookback")
    return {
        "periods_per_year": _int(
            spec.get("periods_per_year", 252), "periods_per_year", 1, 1_000_000
        ),
        "rolling_window": _int(spec.get("rolling_window", 63), "rolling_window", 5, 2_000),
        "factor": factor,
        "risk_free": _risk_free_spec(spec.get("risk_free", 0.0)),
        "report_currency": _report_currency_spec(spec.get("report_currency")),
    }


# --------------------------------------------------------------------------- macro data

_RISK_FREE_UNITS = ("percent_pa", "fraction_pa")
_QUOTE = re.compile(r"([A-Z]{3}) per ([A-Z]{3})")


def _risk_free_spec(value: object) -> float | dict[str, str]:
    """``analysis.risk_free``: an annual rate (fraction) or ``{"series", "store", "unit"}``."""
    if not isinstance(value, dict):
        return _number(value, "analysis.risk_free", -1.0, 1.0)
    value = _object(value, "analysis.risk_free", required={"series", "store"}, optional={"unit"})
    unit = value.get("unit", "percent_pa")
    if unit not in _RISK_FREE_UNITS:
        raise LabConfigError(f"analysis.risk_free.unit must be one of {list(_RISK_FREE_UNITS)}")
    return {
        "series": _required_text(value["series"], "analysis.risk_free.series"),
        "store": _required_text(value["store"], "analysis.risk_free.store"),
        "unit": unit,
    }


def _report_currency_spec(value: object) -> dict[str, str] | None:
    """``analysis.report_currency``: ``{"currency", "series", "quote", "store"}``."""
    if value is None:
        return None
    value = _object(
        value,
        "analysis.report_currency",
        required={"currency", "series", "quote", "store"},
        optional=set(),
    )
    currency = _text(value["currency"], "analysis.report_currency.currency")
    quote = _text(value["quote"], "analysis.report_currency.quote")
    match = _QUOTE.fullmatch(quote)
    if match is None:
        raise LabConfigError(
            "analysis.report_currency.quote must look like 'VND per USD' (units of the first "
            "currency per one unit of the second)"
        )
    if currency not in match.groups():
        raise LabConfigError(
            f"analysis.report_currency.currency {currency!r} must be one of the quote's "
            f"currencies {list(match.groups())}"
        )
    return {
        "currency": currency,
        "series": _required_text(value["series"], "analysis.report_currency.series"),
        "quote": quote,
        "store": _required_text(value["store"], "analysis.report_currency.store"),
    }


def _required_text(value: object, name: str) -> str:
    text = _text(value, name)
    if not text:
        raise LabConfigError(f"{name} must not be empty")
    return text


def _macro_config(value: object) -> dict[str, Any] | None:
    """Parse the ``macro`` block: ``{"store", "series": [{"name", "series", "transform",
    "strict"}], "strict"}`` (``None`` when absent)."""
    if value is None:
        return None
    from vietquant.macro.panel import TRANSFORMS

    value = _object(value, "macro", required={"store", "series"}, optional={"strict"})
    strict = value.get("strict", False)
    if not isinstance(strict, bool):
        raise LabConfigError("macro.strict must be a boolean")
    items = value["series"]
    if not isinstance(items, list) or not 1 <= len(items) <= 64:
        raise LabConfigError("macro.series must be a list of 1-64 series")
    specs: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        where = f"macro.series[{i}]"
        item = _object(item, where, required={"name", "series"}, optional={"transform", "strict"})
        name = _required_text(item["name"], f"{where}.name")
        if any(s["name"] == name for s in specs):
            raise LabConfigError(f"{where}.name {name!r} is duplicated")
        transform = item.get("transform", "level")
        if transform not in TRANSFORMS:
            raise LabConfigError(f"{where}.transform must be one of {list(TRANSFORMS)}")
        spec_strict = item.get("strict", strict)
        if not isinstance(spec_strict, bool):
            raise LabConfigError(f"{where}.strict must be a boolean")
        specs.append(
            {
                "name": name,
                "series": _required_text(item["series"], f"{where}.series"),
                "transform": transform,
                "strict": spec_strict,
            }
        )
    return {
        "store": _required_text(value["store"], "macro.store"),
        "series": specs,
        "strict": strict,
    }


def _open_macro_store(location: str, name: str, base_dir: Path | None) -> Any:
    """Open an existing macro store file (relative paths resolve against ``base_dir``)."""
    import sqlite3

    from vietquant.macro.model import MacroError
    from vietquant.macro.store import MacroStore

    path = Path(location).expanduser()
    if base_dir is not None and not path.is_absolute():
        path = base_dir / path
    if not path.is_file():
        raise LabConfigError(f"{name}: no macro store file at {path} (see 'vietquant macro fetch')")
    try:
        return MacroStore.open_readonly(path)
    except (MacroError, sqlite3.Error) as exc:
        raise LabConfigError(f"{name}: {exc}") from None


def _open_macro_feed(spec: object, base_dir: Path | None, stack: ExitStack) -> Any:
    """A :class:`~vietquant.macro.backtest.MacroFeed` over the ``macro`` block; the store closes
    when ``stack`` does."""
    from vietquant.macro.backtest import MacroFeed
    from vietquant.macro.model import MacroError

    parsed = _macro_config(spec)
    assert parsed is not None
    store = stack.enter_context(_open_macro_store(parsed["store"], "macro.store", base_dir))
    try:
        return MacroFeed(store, parsed["series"], strict=parsed["strict"])
    except MacroError as exc:
        raise LabConfigError(f"macro: {exc}") from None


def _attach_macro_coverage(summary: dict[str, Any], coverage: Mapping[str, Any] | None) -> None:
    """``summary["macro_coverage"]`` plus a warning when estimated rows served any lookup."""
    assert coverage is not None
    lookups = sum(c["lookups"] for c in coverage.values())
    estimated = sum(c["estimated"] for c in coverage.values())
    summary["macro_coverage"] = {
        "series": dict(coverage),
        "lookups": lookups,
        "missing": sum(c["missing"] for c in coverage.values()),
        "estimated": estimated,
    }
    if estimated:
        names = [n for n, c in coverage.items() if c["estimated"]]
        summary["warnings"].append(
            f"macro: {estimated} of {lookups} lookups used estimated rows ({', '.join(names)}); "
            "their publication dates are assumed from a lag, not stated by the source. "
            "Set macro.strict to ignore them."
        )


def _macro_values(
    location: str, name: str, series: str, instants: Sequence[datetime], base_dir: Path | None
) -> tuple[list[float | None], int]:
    """Point-in-time values of ``series`` at ``instants`` and how many used estimated rows."""
    from vietquant.macro.backtest import aligned_floats
    from vietquant.macro.model import MacroError

    with _open_macro_store(location, f"{name}.store", base_dir) as store:
        try:
            found = aligned_floats(store, series, instants)
        except MacroError as exc:
            raise LabConfigError(f"{name}: {exc}") from None
    return [v for v, _ in found], sum(1 for _, pit in found if pit == "estimated")


def _risk_free_rates(
    analysis: Mapping[str, Any], timestamps: Sequence[int], base_dir: Path | None
) -> tuple[float | list[float], dict[str, Any] | None]:
    """The risk-free input of :func:`summarize`: the configured annual rate, or one simple
    return per period from the series value visible at that period's start (``rate / periods
    per year``, the convention of the constant rate).  Periods with no visible value count as
    0 and are warned about."""
    spec = analysis["risk_free"]
    if not isinstance(spec, dict):
        return spec, None
    ppy = analysis["periods_per_year"]
    starts = [from_ns(t) for t in timestamps[:-1]]
    values, estimated = _macro_values(
        spec["store"], "analysis.risk_free", spec["series"], starts, base_dir
    )
    scale = 0.01 if spec["unit"] == "percent_pa" else 1.0
    annual = [0.0 if v is None else v * scale for v in values]
    missing = sum(1 for v in values if v is None)
    info: dict[str, Any] = {
        "series": spec["series"],
        "unit": spec["unit"],
        "periods": len(values),
        "missing": missing,
        "estimated": estimated,
        "mean_annual_rate": math.fsum(annual) / len(annual) if annual else None,
        "warnings": [],
    }
    if missing:
        info["warnings"].append(
            f"analysis.risk_free: no {spec['series']} value was public at the start of {missing} "
            f"of {len(values)} periods; those periods use a rate of 0."
        )
    if estimated:
        info["warnings"].append(
            f"analysis.risk_free: {estimated} of {len(values)} periods used estimated rows "
            f"(assumed publication lag) of {spec['series']}."
        )
    return [rate / ppy for rate in annual], info


def _report_currency(
    spec: Mapping[str, str],
    result: BacktestResult,
    base_currency: str,
    base_dir: Path | None,
    analysis: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Equity and returns in the report currency: equity times the conversion factor of the FX
    rate visible at each bar (``value / rate`` when the report currency is the quote's second
    currency, ``value * rate`` when it is the first).  Presentation only: fills, fees and
    every other number of the run stay in the base currency.  Returns ``(summary block,
    payload block)``."""
    numerator, denominator = _QUOTE.fullmatch(spec["quote"]).groups()  # type: ignore[union-attr]
    currency = spec["currency"]
    other = numerator if currency == denominator else denominator
    if other != base_currency:
        raise LabConfigError(
            f"analysis.report_currency: quote {spec['quote']!r} and currency {currency!r} do not "
            f"convert the account currency {base_currency!r}"
        )
    stamps = list(result.timestamps)
    rates, estimated = _macro_values(
        spec["store"],
        "analysis.report_currency",
        spec["series"],
        [from_ns(t) for t in stamps],
        base_dir,
    )
    if any(r is not None and not r > 0 for r in rates):
        raise LabConfigError(f"analysis.report_currency: {spec['series']} has a non-positive rate")
    divide = currency == denominator
    factors = [None if r is None else (1.0 / r if divide else r) for r in rates]
    base_equity = _equity_curve(result)
    equity = [None if f is None else e * f for e, f in zip(base_equity, factors, strict=True)]
    first = next((i for i, e in enumerate(equity) if e is not None), None)
    warnings: list[str] = []
    block: dict[str, Any] = {
        "currency": currency,
        "quote": spec["quote"],
        "series": spec["series"],
        "base_currency": base_currency,
        "note": "presentation only: fills, fees and equity of the run stay in the base currency",
        "estimated_rates": estimated,
        "equity": equity,
        "returns": [],
        "performance": None,
        "total_return_base": None,
        "total_return": None,
        "fx_contribution": None,
        "fx_effect": None,
        "warnings": warnings,
    }
    if first is None:
        warnings.append(
            f"analysis.report_currency: no {spec['series']} value was public during the run; "
            f"no {currency} curve."
        )
        return block, {**block, "t": [to_ms(t) for t in stamps]}
    last = first
    while last + 1 < len(equity) and equity[last + 1] is not None:
        last += 1
    if first > 0 or last < len(equity) - 1:
        warnings.append(
            f"analysis.report_currency: {spec['series']} covers bars {first}..{last} of "
            f"{len(equity)}; the {currency} statistics use that window."
        )
    window = [e for e in equity[first : last + 1] if e is not None]
    returns = va.simple_returns(window)
    perf = va.performance_summary(
        stamps[first : last + 1], window, periods_per_year=analysis["periods_per_year"]
    )
    base_return = base_equity[last] / base_equity[first] - 1.0
    report_return = window[-1] / window[0] - 1.0
    block.update(
        returns=returns,
        performance={
            k: perf.get(k) for k in ("total_return", "cagr", "volatility", "sharpe", "max_drawdown")
        },
        total_return_base=base_return,
        total_return=report_return,
        fx_contribution=report_return - base_return,
        fx_effect=(1.0 + report_return) / (1.0 + base_return) - 1.0,
        window=[first, last],
    )
    if estimated:
        warnings.append(
            f"analysis.report_currency: {estimated} bars used estimated rows (assumed "
            f"publication lag) of {spec['series']}."
        )
    return block, {**block, "t": [to_ms(t) for t in stamps]}


def _open_study(value: object, base_dir: Path | None) -> Any:
    """A :class:`~vietquant.research.study.Study` from a config ``study`` value: a name, or
    ``{"name": ..., "path": ..., "hypothesis": ...}`` (``path`` relative to ``base_dir``)."""
    from vietquant.research.study import Study

    if isinstance(value, str):
        value = {"name": value}
    value = _object(value, "study", required={"name"}, optional={"path", "hypothesis"})
    path = value.get("path")
    if path is not None:
        path = Path(_text(path, "study.path"))
        if base_dir is not None and not path.is_absolute():
            path = base_dir / path
    return Study.open(
        _text(value["name"], "study.name"),
        path=path,
        hypothesis=_text(value.get("hypothesis"), "study.hypothesis"),
    )


def _exit_rules(value: object) -> ExitRules | None:
    """Parse the ``exits`` block (``None`` when absent)."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise LabConfigError("exits must be an object")
    try:
        return ExitRules.from_mapping(value)
    except ValueError as exc:
        raise LabConfigError(f"exits: {exc}") from None


def _with_exits(strategy: Strategy, exits: ExitRules | None) -> Strategy:
    return strategy if exits is None else ExitStrategy(strategy, exits)


def run_backtest_config(
    spec: object,
    *,
    base_dir: Path | None = None,
    title: str | None = None,
    study: Any = None,
) -> BacktestRun:
    """Run one backtest (and an optional parameter sweep) described by a JSON config.

    ``study`` (a :class:`~vietquant.research.study.Study`) or the config key ``study`` (a name
    or ``{"name", "path", "hypothesis"}``) records the run -- and every sweep grid point -- as a
    trial, so the search effort behind a reported result is counted.  Giving both is an error.
    If the study has a sealed lockbox, the run only sees the bars before it
    (:meth:`~vietquant.research.study.Study.research_view`).

    The ``macro`` block opens a point-in-time macro store for ``Context.macro`` (and the
    ``macro_filter`` strategy); ``analysis.risk_free`` and ``analysis.report_currency`` read
    macro series too (see ``docs/configuration.md``).
    """
    with ExitStack() as stack:
        return _run_backtest_config(spec, base_dir, title, study, stack)


def _run_backtest_config(
    spec: object, base_dir: Path | None, title: str | None, study: Any, stack: ExitStack
) -> BacktestRun:
    """Body of :func:`run_backtest_config`; macro stores opened on ``stack`` close with it."""
    spec = _object(spec, "config", required={"data", "strategy"}, optional=_BACKTEST_KEYS)
    if spec.get("study") is not None:
        if study is not None:
            raise LabConfigError("pass the study as an argument or as config 'study', not both")
        study = _open_study(spec["study"], base_dir)
    with _LOAD_DATA:
        loaded = load_data(spec["data"], base_dir=base_dir)
    if study is not None and study.sealed_start_ns is not None:
        loaded = replace(loaded, data=study.research_view(loaded.data))
    name, params = strategy_spec(spec["strategy"])
    params = resolve_file_params(params, base_dir)
    config = backtest_config(spec, loaded.data.symbols, base_dir=base_dir)
    if config.detail is not None:
        problems = config.detail.validate(
            bar for symbol in loaded.data.symbols for bar in loaded.data.rows(symbol)
        )
        if problems:
            raise LabConfigError(
                "detail bars disagree with the main bars: " + "; ".join(problems[:5])
            )
    exits = _exit_rules(spec.get("exits"))
    if config.markets:
        loaded = replace(
            loaded, instruments=with_market_instruments(loaded.instruments, config.markets)
        )
    feed = None
    if spec.get("macro") is not None:
        feed = _open_macro_feed(spec["macro"], base_dir, stack)
        feed.prepare(loaded.data.timeline)
        config = replace(config, macro=feed)
    analysis = _analysis(spec.get("analysis"))
    regime = None
    if spec.get("regime") is not None:
        if spec.get("sweep") is not None:
            raise LabConfigError("regime cannot be combined with sweep")
        regime = _regime_config(spec["regime"], loaded.data, config.benchmark)
    try:
        strategy = _with_exits(build_strategy(name, params), exits)
    except (TypeError, ValueError) as exc:
        raise LabConfigError(f"invalid strategy params: {exc}") from None
    if feed is not None:
        feed.reset_coverage()
    result = run_backtest(loaded.data, loaded.instruments, strategy, config)
    coverage = None if feed is None else feed.coverage()
    risk_free, rf_info = _risk_free_rates(analysis, result.timestamps, base_dir)
    with _SUMMARIZE:
        summary = summarize(
            result,
            loaded.instruments,
            periods_per_year=analysis["periods_per_year"],
            risk_free=risk_free,
        )
    sweep = None
    if spec.get("sweep") is not None:
        sweep = run_sweep(
            spec["sweep"],
            loaded,
            name,
            params,
            config,
            analysis,
            study=study,
            study_config={k: v for k, v in spec.items() if k not in ("study", "sweep")},
            exits=exits,
        )
        summary["sweep"] = {k: v for k, v in sweep.items() if k != "matrix"}
    if regime is not None:
        unfiltered = result
        if feed is not None:
            feed.reset_coverage()
        result, gate = _run_regime_gated(
            regime, loaded, _with_exits(build_strategy(name, params), exits), config
        )
        if feed is not None:
            coverage = feed.coverage()
        with _SUMMARIZE:
            summary = summarize(
                result,
                loaded.instruments,
                periods_per_year=analysis["periods_per_year"],
                risk_free=risk_free,
            )
        summary["regime"] = _regime_summary(regime, gate, result, unfiltered, analysis)
        if regime["result"].look_ahead:
            summary["warnings"].append(
                "regime.spec.full_sample=true ranks indicators against the whole sample: "
                "look-ahead, for teaching only."
            )
    if feed is not None:
        _attach_macro_coverage(summary, coverage)
    if rf_info is not None:
        summary["risk_free"] = rf_info
        summary["warnings"].extend(rf_info.get("warnings", ()))
    report = None
    if analysis["report_currency"] is not None:
        report = _report_currency(
            analysis["report_currency"], result, config.base_currency, base_dir, analysis
        )
        summary["report_currency"] = report[0]
        summary["warnings"].extend(report[0].get("warnings", ()))
    with _PAYLOAD:
        payload = backtest_payload(
            result,
            loaded,
            summary,
            analysis,
            title=title or _text(spec.get("title"), "title", f"{name} backtest"),
            sweep=sweep,
        )
    if regime is not None:
        payload["regime"] = _regime_payload(regime)
    if report is not None:
        payload["report_currency"] = report[1]
    if study is not None:
        study.record_backtest(
            result,
            config={k: v for k, v in spec.items() if k != "study"},
            label=title or _text(spec.get("title"), "title", f"{name} backtest"),
        )
    return BacktestRun(result, summary, payload, loaded.instruments, loaded.data)


# --------------------------------------------------------------------------- regimes


def _regime_config(value: object, data: MarketData, benchmark: str | None) -> dict[str, Any]:
    """Parse the ``regime`` block and classify the regime symbol (causal unless the spec says
    ``full_sample``).  Returns the parsed fields plus the ``RegimeResult``."""
    from vietquant.regimes import REGIME_LABELS, RegimeSpec, classify_regimes

    value = _object(
        value,
        "regime",
        required=set(),
        optional={"symbol", "spec", "mode", "allow", "sizes"},
    )
    symbols = data.symbols
    symbol = value.get("symbol", benchmark or symbols[0])
    if symbol not in symbols:
        raise LabConfigError("regime.symbol must be one of the data symbols")
    mode = value.get("mode", "filter")
    if mode not in ("filter", "size"):
        raise LabConfigError("regime.mode must be filter or size")
    allow: list[str] = []
    sizes: dict[str, float] = {}
    if mode == "filter":
        if "sizes" in value:
            raise LabConfigError("regime.sizes applies only to mode size")
        allow = value.get("allow")  # type: ignore[assignment]
        if (
            not isinstance(allow, list)
            or not allow
            or not all(isinstance(x, str) and x in REGIME_LABELS for x in allow)
        ):
            raise LabConfigError(
                f"regime.allow must be a non-empty list from {list(REGIME_LABELS)}"
            )
    else:
        if "allow" in value:
            raise LabConfigError("regime.allow applies only to mode filter")
        raw = _object(
            value.get("sizes"), "regime.sizes", required=set(REGIME_LABELS), optional=set()
        )
        sizes = {label: _number(raw[label], f"regime.sizes.{label}", 0.0, 1.0) for label in raw}
    try:
        spec = RegimeSpec.from_dict(value.get("spec", {}))
    except ValueError as exc:
        raise LabConfigError(f"regime.spec: {exc}") from None
    if spec.shift < 1:
        raise LabConfigError("regime.spec.shift must be at least 1 (the engine trades next bar)")
    try:
        result = classify_regimes(data, symbol, spec)
    except ValueError as exc:
        raise LabConfigError(f"regime: {exc}") from None
    return {
        "symbol": symbol,
        "spec": spec,
        "mode": mode,
        "allow": allow,
        "sizes": sizes,
        "result": result,
    }


def _run_regime_gated(
    regime: Mapping[str, Any], loaded: LoadedData, inner: Any, config: BacktestConfig
) -> tuple[BacktestResult, Any]:
    """Run ``inner`` wrapped in :class:`~vietquant.regimes.RegimeGatedStrategy`."""
    from vietquant.regimes import RegimeGatedStrategy

    table = regime["result"].table
    try:
        gate = RegimeGatedStrategy(
            inner,
            [to_ns(t) for t in table["ts"]],
            table["regime"],
            mode=regime["mode"],
            allow=regime["allow"],
            sizes=regime["sizes"],
            shift=regime["spec"].shift,
        )
    except ValueError as exc:
        raise LabConfigError(f"regime: {exc}") from None
    return run_backtest(loaded.data, loaded.instruments, gate, config), gate


def _gross_weights(result: BacktestResult) -> list[float]:
    return [sum(abs(w) for w in weights.values()) for weights in result.weights]


def _regime_summary(
    regime: Mapping[str, Any],
    gate: Any,
    gated: BacktestResult,
    unfiltered: BacktestResult,
    analysis: Mapping[str, Any],
) -> dict[str, Any]:
    """Time share per regime, per-regime performance of the *unfiltered* strategy, exposure."""
    from vietquant.regimes import regime_performance

    ppy = analysis["periods_per_year"]
    stamps = list(unfiltered.timestamps)
    returns = va.simple_returns(_floats(unfiltered.equity))
    # return k spans stamps[k] -> stamps[k+1]; it is earned under the regime known at stamps[k].
    labels = [gate.regime_at(t) for t in stamps[:-1]]
    performance = regime_performance(returns, labels, periods_per_year=ppy)
    result = regime["result"]
    gated_gross, free_gross = _gross_weights(gated), _gross_weights(unfiltered)

    def headline(run: BacktestResult) -> dict[str, Any]:
        perf = va.performance_summary(
            list(run.timestamps), _floats(run.equity), periods_per_year=ppy
        )
        return {k: perf.get(k) for k in ("total_return", "cagr", "sharpe", "max_drawdown")}

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    return {
        "symbol": regime["symbol"],
        "mode": regime["mode"],
        "allow": list(regime["allow"]),
        "sizes": dict(regime["sizes"]),
        "spec": regime["spec"].to_dict(),
        "look_ahead": result.look_ahead,
        "n_switches": result.n_switches,
        "time_share": result.share(),
        "performance": [
            {
                k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in row.items()
            }
            for row in performance.rows()
        ],
        "exposure": {
            "gated_mean_gross": mean(gated_gross),
            "unfiltered_mean_gross": mean(free_gross),
            "gated_time_in_market": mean([1.0 if g > 1e-9 else 0.0 for g in gated_gross]),
            "unfiltered_time_in_market": mean([1.0 if g > 1e-9 else 0.0 for g in free_gross]),
        },
        "gated": headline(gated),
        "unfiltered": headline(unfiltered),
    }


def _regime_payload(regime: Mapping[str, Any]) -> dict[str, Any]:
    """The ``regime`` dashboard section: label and percentile series of the regime symbol."""
    from vietquant.regimes import REGIME_LABELS

    result = regime["result"]
    table = result.table
    spec = regime["spec"]
    return {
        "symbol": regime["symbol"],
        "mode": regime["mode"],
        "look_ahead": result.look_ahead,
        "labels": list(REGIME_LABELS),
        "t": [to_ms(to_ns(t)) for t in table["ts"]],
        "regime": list(table["regime"]),
        "vol_pct": _clean(list(table["vol_pct"])),
        "dir_pct": _clean(list(table["dir_pct"])),
        "thresholds": {
            "vol_quantile": spec.vol_quantile,
            "dir_quantile": spec.dir_quantile,
            "hysteresis": spec.hysteresis,
        },
    }


def _floats(values: Sequence[Decimal]) -> list[float]:
    return [float(value) for value in values]


def _equity_curve(result: BacktestResult) -> list[float]:
    """Equity as floats.  With external cash flows it is the time-weighted chain
    ``e[i] = e[i-1] * (1 + twr_return[i])``, so deposits and withdrawals are never performance."""
    equity = _floats(result.equity)
    if not any(result.flows):
        return equity
    chained = [equity[0]]
    for r in result.returns():
        chained.append(chained[-1] * (1.0 + r))
    return chained


def summarize(
    result: BacktestResult,
    instruments: Mapping[str, Instrument],
    *,
    periods_per_year: int = 252,
    risk_free: float | Sequence[float] = 0.0,
) -> dict[str, Any]:
    """Performance, statistical-significance and trading statistics for one run.

    ``risk_free`` is an annual rate (a number) or one simple risk-free return per return period
    (a sequence, for a time-varying rate); it feeds Sharpe and Sortino only."""
    equity = _equity_curve(result)
    benchmark = None if result.benchmark_equity is None else _floats(result.benchmark_equity)
    constant = risk_free if isinstance(risk_free, int | float) else 0.0
    performance = va.performance_summary(
        list(result.timestamps),
        equity,
        benchmark,
        periods_per_year=periods_per_year,
        risk_free=constant,
    )
    if not isinstance(risk_free, int | float):
        period_returns = va.simple_returns(equity)
        performance["sharpe"] = va.sharpe_ratio_series(period_returns, risk_free, periods_per_year)
        performance["sortino"] = va.sortino_ratio_series(
            period_returns, risk_free, periods_per_year
        )
    returns = va.simple_returns(equity)
    significance: dict[str, Any] = {"probabilistic_sharpe": None, "sharpe_ci": None}
    sr = va.sharpe_ratio(returns, periods_per_year=1) if len(returns) > 3 else None
    if sr is not None:
        significance["probabilistic_sharpe"] = va.probabilistic_sharpe_ratio(
            sr, 0.0, len(returns), _skew(returns), _kurtosis(returns)
        )
        significance["sharpe_ci"] = va.bootstrap_sharpe_interval(
            returns, n_boot=500, seed=0, block=5, periods_per_year=periods_per_year
        )
    fills = [_fill_dict(fill, instruments[fill.symbol]) for fill in result.fills]
    trading = dict(va.trade_statistics(va.round_trips(fills)))
    trading["fees"] = sum(fill["fee"] for fill in fills)
    trading["turnover"] = va.turnover(fills, equity)
    stamps = list(result.timestamps)
    out: dict[str, Any] = {
        "strategy": {"name": result.strategy_name, "params": result.strategy_params},
        "performance": performance,
        "significance": significance,
        "trading": trading,
        "drawdowns": insights.worst_drawdowns(stamps, equity),
        "annual_returns": insights.annual_returns(stamps, equity, benchmark),
        "fills": len(fills),
        "orders": len(result.orders),
        "warnings": [SIMULATION_WARNING, *result.warnings],
        "diagnostics": diagnose(result, instruments),
    }
    if result.zero_volume_refused or result.volume_unknown:
        out["zero_volume"] = {
            "refused": dict(result.zero_volume_refused),
            "volume_unknown": list(result.volume_unknown),
        }
    return out


def _skew(returns: Sequence[float]) -> float:
    return va.skewness(returns) or 0.0


def _kurtosis(returns: Sequence[float]) -> float:
    """Non-excess kurtosis as used by the PSR/DSR formulas."""
    return (va.excess_kurtosis(returns) or 0.0) + 3.0


def _fill_dict(fill: Fill, instrument: Instrument) -> dict[str, Any]:
    return {
        "ts_ns": fill.ts_ns,
        "symbol": fill.symbol,
        "side": fill.side.value,
        "quantity": float(fill.quantity),
        "price": float(fill.price),
        "fee": float(fill.fee),
        "multiplier": float(instrument.multiplier),
    }


def _grid_axis(spec: object, name: str) -> tuple[str, list[Any]]:
    spec = _object(spec, name, required={"param", "values"}, optional=set())
    values = spec["values"]
    if (
        not isinstance(spec["param"], str)
        or not isinstance(values, list)
        or not 1 <= len(values) <= 40
    ):
        raise LabConfigError(f"{name} needs a param name and 1-40 values")
    return spec["param"], values


def run_sweep(
    spec: object,
    loaded: LoadedData,
    name: str,
    params: Mapping[str, Any],
    config: BacktestConfig,
    analysis: Mapping[str, Any],
    study: Any = None,
    study_config: object = None,
    exits: ExitRules | None = None,
) -> dict[str, Any]:
    """Grid search with a deflated Sharpe ratio for the selected trial.

    With a ``study`` every evaluated grid point is recorded as a ``sweep`` trial, so the study's
    report deflates for the whole grid (this function's own DSR covers this grid only).
    """
    spec = _object(spec, "sweep", required={"x"}, optional={"y", "metric"})
    x_param, x_values = _grid_axis(spec["x"], "sweep.x")
    y_param, y_values = _grid_axis(spec["y"], "sweep.y") if "y" in spec else (None, [None])
    metric = spec.get("metric", "sharpe")
    if metric not in {"sharpe", "sortino", "cagr", "calmar", "total_return"}:
        raise LabConfigError("sweep.metric must be sharpe, sortino, cagr, calmar or total_return")
    if len(x_values) * len(y_values) > _MAX_SWEEP_TRIALS:
        raise LabConfigError(f"sweep exceeds {_MAX_SWEEP_TRIALS} trials")
    ppy = analysis["periods_per_year"]
    matrix: list[list[float | None]] = []
    trials: list[tuple[float, dict[str, Any], list[float]]] = []
    for y_value in y_values:
        row: list[float | None] = []
        for x_value in x_values:
            trial = {**params, x_param: x_value}
            if y_param is not None:
                trial[y_param] = y_value
            try:
                strategy = _with_exits(build_strategy(name, trial), exits)
            except (TypeError, ValueError):
                row.append(None)
                continue
            result = run_backtest(loaded.data, loaded.instruments, strategy, config)
            equity = _equity_curve(result)
            score = va.performance_summary(
                list(result.timestamps), equity, periods_per_year=ppy
            ).get(metric)
            row.append(score)
            returns = va.simple_returns(equity)
            per_period = va.sharpe_ratio(returns, periods_per_year=1)
            if score is not None and per_period is not None:
                trials.append((score, trial, returns))
            if study is not None and len(returns) >= 2:
                study.record(
                    returns,
                    config={"strategy": name, "params": trial, "fixed_config": study_config},
                    kind="sweep",
                    source="sweep",
                    label=", ".join(f"{k}={v}" for k, v in trial.items()),
                    periods_per_year=ppy,
                    timestamps=list(result.timestamps)[1:],
                )
        matrix.append(row)
    best = max(trials, key=lambda item: item[0], default=None)
    deflated = None
    if best is not None and len(trials) > 1:
        srs = [va.sharpe_ratio(returns, periods_per_year=1) for _, _, returns in trials]
        variance = statistics.variance(srs)
        returns = best[2]
        deflated = va.deflated_sharpe_ratio(
            va.sharpe_ratio(returns, periods_per_year=1),
            len(returns),
            _skew(returns),
            _kurtosis(returns),
            len(trials),
            variance,
        )
    return {
        "x_param": x_param,
        "y_param": y_param or "",
        "x_values": [float(v) if isinstance(v, int | float) else str(v) for v in x_values],
        "y_values": [float(v) if isinstance(v, int | float) else str(v) for v in y_values]
        if y_param
        else [""],
        "metric": metric,
        "matrix": matrix,
        "trials": len(x_values) * len(y_values),
        "best": None if best is None else {"score": best[0], "params": best[1]},
        "deflated_sharpe": deflated,
    }


# --------------------------------------------------------------------------- payloads


def _metric(key: str, label: str, value: Any, fmt: str) -> dict[str, Any]:
    if isinstance(value, float) and not math.isfinite(value):
        value = None
    return {"key": key, "label": label, "value": value, "format": fmt}


_PERFORMANCE_METRICS = (
    ("total_return", "Total return", "pct"),
    ("cagr", "CAGR", "pct"),
    ("volatility", "Volatility", "pct"),
    ("sharpe", "Sharpe", "ratio"),
    ("sortino", "Sortino", "ratio"),
    ("calmar", "Calmar", "ratio"),
    ("max_drawdown", "Max drawdown", "pct"),
    ("max_drawdown_duration", "Max DD length", "periods"),
    ("var_95", "VaR 95%", "pct"),
    ("cvar_95", "CVaR 95%", "pct"),
    ("hit_rate", "Hit rate", "pct"),
    ("beta", "Beta", "ratio"),
    ("alpha", "Alpha (ann.)", "pct"),
    ("information_ratio", "Information ratio", "ratio"),
)


_ALLOCATION_TOP = 8


def _clean(values: Sequence[float | None]) -> list[float | None]:
    return [None if v is None or not math.isfinite(v) else v for v in values]


def backtest_payload(
    result: BacktestResult,
    loaded: LoadedData,
    summary: Mapping[str, Any],
    analysis: Mapping[str, Any],
    *,
    title: str,
    sweep: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Map a backtest onto the ``kind = "backtest"`` dashboard schema."""
    ts = [to_ms(t) for t in result.timestamps]
    equity = _equity_curve(result)
    returns = va.simple_returns(equity)
    window = analysis["rolling_window"]
    ppy = analysis["periods_per_year"]
    performance = summary["performance"]
    metrics = [
        _metric(key, label, performance.get(key), fmt)
        for key, label, fmt in _PERFORMANCE_METRICS
        if key in performance
    ]
    significance = summary["significance"]
    metrics.append(_metric("psr", "Prob. Sharpe > 0", significance["probabilistic_sharpe"], "pct"))
    trading = summary["trading"]
    metrics.append(_metric("trades", "Round trips", trading.get("trades"), "int"))
    metrics.append(_metric("profit_factor", "Profit factor", trading.get("profit_factor"), "ratio"))
    metrics.append(_metric("turnover", "Turnover", trading.get("turnover"), "ratio"))
    metrics.append(_metric("win_rate", "Win rate", trading.get("win_rate"), "pct"))
    metrics.append(_metric("fees", "Fees paid", trading.get("fees"), "money"))
    if sweep is not None:
        metrics.append(_metric("dsr", "Deflated Sharpe", sweep.get("deflated_sharpe"), "pct"))

    rolling_sharpe = [None, *va.rolling_sharpe(returns, window, periods_per_year=ppy)]
    rolling_vol = [None, *va.rolling_volatility(returns, window, periods_per_year=ppy)]
    symbols = list(loaded.data.symbols)
    prices = {}
    for symbol in symbols:
        stamps, _ = loaded.data.series(symbol, "close")
        bars = [loaded.data.bar(symbol, t) for t in stamps]
        prices[symbol] = {
            "t": [to_ms(t) for t in stamps],
            "o": [float(b.open) for b in bars],
            "h": [float(b.high) for b in bars],
            "l": [float(b.low) for b in bars],
            "c": [float(b.close) for b in bars],
            "v": [float(b.volume) for b in bars],
        }
    closes = {symbol: prices[symbol]["c"] for symbol in symbols}
    # Pairwise-complete on timestamps: each pair uses the returns both symbols have in
    # common, so symbols with different listing dates or halts do not break the matrix.
    corr_symbols, corr = _pairwise_correlation(
        {
            symbol: dict(zip(prices[symbol]["t"][1:], va.simple_returns(values), strict=True))
            for symbol, values in closes.items()
            if len(values) > 2
        }
    )
    payload: dict[str, Any] = {
        "kind": "backtest",
        "title": title,
        "subtitle": (
            f"{result.strategy_name} · {len(symbols)} instruments · {loaded.source} · "
            f"{len(ts)} periods"
        ),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warnings": list(summary["warnings"]),
        "metrics": metrics,
        "series": {
            "t": ts,
            "equity": equity,
            "benchmark": None
            if result.benchmark_equity is None
            else _floats(result.benchmark_equity),
            "drawdown": va.drawdown_series(equity),
            "rolling_sharpe": _clean(rolling_sharpe),
            "rolling_vol": _clean(rolling_vol),
            "gross_exposure": _floats(result.gross_exposure),
            "net_exposure": _floats(result.net_exposure),
        },
        "returns": returns,
        "monthly_returns": va.monthly_returns(list(result.timestamps), equity),
        "prices": prices,
        "fills": [
            {
                "t": to_ms(fill.ts_ns),
                "symbol": fill.symbol,
                "side": fill.side.value,
                "qty": float(fill.quantity),
                "price": float(fill.price),
                "fee": float(fill.fee),
            }
            for fill in result.fills
        ],
        "weights": {
            "t": ts,
            "symbols": symbols,
            "values": [[weights.get(s, 0.0) for s in symbols] for weights in result.weights],
        },
        "correlation": {"symbols": list(corr_symbols), "matrix": corr},
        "factor": None,
        "sweep": None,
    }
    fill_rows = [_fill_dict(fill, loaded.instruments[fill.symbol]) for fill in result.fills]
    last_prices = {symbol: values[-1] for symbol, values in closes.items() if values}
    payload["drawdowns"] = (
        summary["drawdowns"]
        if "drawdowns" in summary
        else insights.worst_drawdowns(list(result.timestamps), equity)
    )
    payload["annual_returns"] = (
        summary["annual_returns"]
        if "annual_returns" in summary
        else insights.annual_returns(
            list(result.timestamps), equity, payload["series"]["benchmark"]
        )
    )
    payload["allocation"] = insights.allocation(
        ts, symbols, payload["weights"]["values"], top=_ALLOCATION_TOP
    )
    payload["contribution"] = insights.symbol_contribution(fill_rows, last_prices)
    payload["trades"] = insights.trade_table(fill_rows)
    payload["qq"] = insights.qq_points(returns)
    series_out = payload["series"]
    series_out["turnover"], series_out["cum_fees"] = insights.cost_series(
        list(result.timestamps), equity, fill_rows
    )
    benchmark_equity = series_out["benchmark"]
    if benchmark_equity is not None and len(returns) >= window >= 2:
        bench_returns = va.simple_returns(benchmark_equity)
        beta, corr_to_bench = insights.rolling_beta_correlation(returns, bench_returns, window)
        series_out["rolling_beta"] = _clean(beta)
        series_out["rolling_corr"] = _clean(corr_to_bench)
    if analysis["factor"] is not None:
        payload["factor"] = momentum_factor_panel(loaded.data, **analysis["factor"])
    if sweep is not None:
        payload["sweep"] = {
            key: sweep[key]
            for key in ("x_param", "y_param", "x_values", "y_values", "metric", "matrix")
        }
    return payload


def momentum_factor_panel(data: MarketData, *, lookback: int, skip: int, horizon: int) -> dict:
    """Cross-sectional momentum: return from ``t-lookback`` to ``t-skip`` (both ≤ ``t``),
    ranked against the forward ``horizon`` return; reports rank IC and quantile means."""
    if not 0 <= skip < lookback:
        raise ValueError("momentum factor requires 0 <= skip < lookback")
    series = {}
    for symbol in data.symbols:
        stamps, closes = data.series(symbol, "close")
        series[symbol] = (stamps, [float(c) for c in closes])
    factor: dict[int, dict[str, float]] = {}
    for symbol, (stamps, closes) in series.items():
        for index in range(lookback, len(closes)):
            end = closes[index - skip]
            start = closes[index - lookback]
            factor.setdefault(stamps[index], {})[symbol] = end / start - 1.0
    forward = va.forward_returns(series, horizon)
    ic = va.information_coefficients(factor, forward)
    quantiles = 5 if len(data.symbols) >= 5 else max(2, len(data.symbols))
    means = va.quantile_returns(factor, forward, quantiles=quantiles)
    decay_horizons: list[int] = []
    decay_ic: list[float] = []
    longest = max((len(closes) for _, closes in series.values()), default=0)
    for h in sorted({1, 2, 5, 10, 21, 42, 63, horizon}):
        if h >= longest:
            continue
        values = [v for _, v in va.information_coefficients(factor, va.forward_returns(series, h))]
        if values:
            decay_horizons.append(h)
            decay_ic.append(statistics.fmean(values))
    return {
        "name": f"Momentum {lookback}-{skip} → {horizon}d forward",
        "ic": {"t": [to_ms(t) for t, _ in ic], "value": [value for _, value in ic]},
        "quantiles": {"labels": [f"Q{i + 1}" for i in range(len(means))], "mean_return": means},
        "decay": {"horizons": decay_horizons, "ic": decay_ic},
    }


# --------------------------------------------------------------------------- order book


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
        return AvellanedaStoikovMaker(**values)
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


def _price(value: Decimal | None) -> float | None:
    return None if value is None else float(value)


def frame_dict(
    snapshot: BookSnapshot, trades: Sequence[Trade], ofi: float, previous_last: float | None
) -> dict[str, Any]:
    """One snapshot interval in the dashboard frame schema."""
    volume = sum(float(trade.quantity) for trade in trades)
    last = float(trades[-1].price) if trades else previous_last
    return {
        "t": to_ms(snapshot.ts_ns),
        "bids": [[float(level.price), float(level.quantity)] for level in snapshot.bids],
        "asks": [[float(level.price), float(level.quantity)] for level in snapshot.asks],
        "mid": _price(snapshot.mid),
        "microprice": _price(snapshot.microprice),
        "spread": _price(snapshot.spread),
        "imbalance": snapshot.imbalance(1),
        "ofi": ofi,
        "last_price": last,
        "volume": volume,
    }


def trade_dict(trade: Trade) -> dict[str, Any]:
    return {
        "t": to_ms(trade.ts_ns),
        "price": float(trade.price),
        "qty": float(trade.quantity),
        "side": trade.aggressor.value,
    }


def run_book(spec: BookSpec) -> MarketSimulation:
    from vietquant.market.flow import simulate_market

    return simulate_market(
        spec.instrument,
        spec.params,
        duration_s=spec.duration_s,
        seed=spec.seed,
        snapshot_interval_ms=spec.snapshot_interval_ms,
        depth=spec.depth,
        agent=spec.agent,
    )


def book_payload(spec: BookSpec, simulation: MarketSimulation) -> dict[str, Any]:
    """Map a market simulation onto the ``kind = "orderbook"`` dashboard schema."""
    snapshots = simulation.snapshots
    ofi = micro.order_flow_imbalance(snapshots)
    trades_by_frame = _bucket_trades(snapshots, simulation.trades)
    frames = []
    last: float | None = None
    for snapshot, frame_ofi, trades in zip(snapshots, ofi, trades_by_frame, strict=True):
        frame = frame_dict(snapshot, trades, frame_ofi, last)
        last = frame["last_price"]
        frames.append(frame)
    summary = micro.microstructure_summary(snapshots, simulation.trades)
    metrics = [_metric(key, label, summary.get(key), fmt) for key, label, fmt in _BOOK_METRICS]
    trades = [trade_dict(trade) for trade in simulation.trades]
    tick = float(spec.instrument.tick_size)
    agent = None
    report = simulation.agent_report
    if report is not None:
        agent = {
            "name": report.name,
            "t": [to_ms(t) for t in report.ts_ns],
            "inventory": [float(v) for v in report.inventory],
            "pnl": [float(v) for v in report.pnl],
            "bid": [_price(v) for v in report.bid],
            "ask": [_price(v) for v in report.ask],
            "fills": [
                {
                    "t": to_ms(fill.ts_ns),
                    "price": float(fill.price),
                    "qty": float(fill.quantity),
                    "side": fill.side.value,
                }
                for fill in report.fills
            ],
        }
        final_pnl = agent["pnl"][-1] if agent["pnl"] else None
        agent["spread_pnl"], agent["inventory_pnl"] = insights.maker_decomposition(
            list(report.ts_ns),
            agent["pnl"],
            [
                {
                    "ts_ns": fill.ts_ns,
                    "price": float(fill.price),
                    "qty": float(fill.quantity),
                    "side": fill.side.value,
                }
                for fill in report.fills
            ],
            [snapshot.ts_ns for snapshot in snapshots],
            [_price(snapshot.mid) for snapshot in snapshots],
        )
        metrics.append(_metric("agent_pnl", "Maker P&L", final_pnl, "money"))
        metrics.append(_metric("agent_fills", "Maker fills", len(report.fills), "int"))
        final_inventory = agent["inventory"][-1] if agent["inventory"] else None
        metrics.append(_metric("agent_inventory", "Maker inventory", final_inventory, "num"))
    return {
        "kind": "orderbook",
        "title": spec.title,
        "subtitle": (
            f"{spec.instrument.symbol} · {spec.duration_s:g}s · seed {spec.seed} · "
            f"{len(frames)} snapshots @ {spec.snapshot_interval_ms}ms"
        ),
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warnings": [SIMULATION_WARNING],
        "instrument": {
            "symbol": spec.instrument.symbol,
            "tick_size": float(spec.instrument.tick_size),
            "currency": spec.instrument.currency,
        },
        "metrics": metrics,
        "frames": frames,
        "trades": trades,
        "agent": agent,
        "volume_profile": insights.volume_profile(trades, tick),
        "spread_hist": insights.spread_histogram([frame["spread"] for frame in frames], tick),
    }


@dataclass(frozen=True, slots=True)
class BookRun:
    """A completed order-book simulation; renders as the interactive dashboard in notebooks."""

    spec: BookSpec
    simulation: MarketSimulation
    payload: dict[str, Any]

    def _repr_html_(self) -> str:
        from vietquant.viz.notebook import show

        return show(self.payload)._repr_html_()


def simulate_book(config: object) -> BookRun:
    """Validate an order-book config, simulate it, and keep spec, raw result and payload."""
    spec = book_spec(config)
    simulation = run_book(spec)
    return BookRun(spec, simulation, book_payload(spec, simulation))


_BOOK_METRICS = (
    ("trades", "Trades", "int"),
    ("volume", "Volume", "num"),
    ("vwap", "VWAP", "num"),
    ("mean_spread", "Mean spread", "num"),
    ("mean_spread_bps", "Mean spread", "bps"),
    ("mean_depth_imbalance", "Depth imbalance (5 lvl)", "ratio"),
    ("realized_volatility", "Realized volatility (session)", "pct"),
    ("trade_sign_autocorrelation_lag1", "Trade-sign autocorr", "ratio"),
    ("kyle_lambda", "Kyle λ", "num"),
    ("kyle_r2", "Kyle R²", "ratio"),
)


def _bucket_trades(snapshots: Sequence[BookSnapshot], trades: Sequence[Trade]) -> list[list[Trade]]:
    """Assign each trade to the first snapshot at or after it."""
    buckets: list[list[Trade]] = [[] for _ in snapshots]
    index = 0
    for trade in trades:
        while index < len(snapshots) - 1 and snapshots[index].ts_ns < trade.ts_ns:
            index += 1
        if snapshots and trade.ts_ns <= snapshots[index].ts_ns:
            buckets[index].append(trade)
    return buckets


def stream_frames(spec: BookSpec) -> Iterator[dict[str, Any]]:
    """Frames for live streaming, produced incrementally by the same simulator."""
    previous: BookSnapshot | None = None
    last: float | None = None
    agent = spec.agent
    for snapshot, trades, state in iter_market(
        spec.instrument,
        spec.params,
        duration_s=spec.duration_s,
        seed=spec.seed,
        snapshot_interval_ms=spec.snapshot_interval_ms,
        depth=spec.depth,
        agent=agent,
    ):
        ofi = 0.0 if previous is None else micro.order_flow_imbalance([previous, snapshot])[1]
        frame = frame_dict(snapshot, trades, ofi, last)
        last = frame["last_price"]
        frame["trades"] = [trade_dict(trade) for trade in trades]
        frame["agent"] = _agent_state(state)
        previous = snapshot
        yield frame


def _agent_state(state: Any) -> dict[str, Any] | None:
    if state is None:
        return None
    return {
        "inventory": float(state.inventory),
        "pnl": float(state.pnl),
        "bid": _price(state.bid),
        "ask": _price(state.ask),
    }


# --------------------------------------------------------------------------- dataset quality

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MAX_DATASET_ISSUES = 2_000
_MAX_DATASET_POINTS = 3_000
_MAX_DATASET_RETURNS = 20_000
_MAX_DATASET_CORRELATION = 30
_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
_SYMBOL_STAT_COLUMNS = (
    "rows",
    "first",
    "last",
    "missing",
    "duplicates",
    "invalid_ohlc",
    "zero_volume",
    "outliers",
    "stale",
    "coverage",
)


def _datetime_ms(value: object) -> int | None:
    if value is None:
        return None
    if not isinstance(value, datetime):
        raise TypeError("quality report timestamps must be datetimes")
    return (value - _EPOCH) // timedelta(milliseconds=1)


def _stride(values: Sequence[Any], limit: int) -> list[Any]:
    """At most ``limit`` evenly spaced items, always keeping the last."""
    if len(values) <= limit:
        return list(values)
    step = math.ceil(len(values) / limit)
    picked = list(values[::step])
    if (len(values) - 1) % step:
        picked.append(values[-1])
    return picked


def _pairwise_correlation(
    returns: Mapping[str, Mapping[int, float]],
) -> tuple[list[str], list[list[float | None]]]:
    names = list(returns)
    matrix: list[list[float | None]] = [[None] * len(names) for _ in names]
    for i, a in enumerate(names):
        for j in range(i, len(names)):
            common = sorted(returns[a].keys() & returns[names[j]].keys())
            value: float | None = None
            if len(common) >= 3:
                try:
                    value = statistics.correlation(
                        [returns[a][t] for t in common], [returns[names[j]][t] for t in common]
                    )
                except statistics.StatisticsError:
                    value = None
            matrix[i][j] = matrix[j][i] = value
    return names, matrix


def dataset_payload(report: Any, data: MarketData | None, *, title: str) -> dict[str, Any]:
    """Map a data-quality report (and optionally its bars) onto the ``kind = "dataset"`` schema.

    ``report`` is a :class:`vietquant.data.inspect.QualityReport`: ``summary`` (dict),
    ``symbols`` / ``issues`` / ``coverage`` (:class:`~vietquant.tables.Table`) and ``ok``.
    ``data`` adds the price, return-distribution and correlation panels; without it only the
    report's own tables are shown.
    """
    summary = report.summary
    stats = report.symbols
    names = [str(s) for s in stats["symbol"]]
    symbol_stats: dict[str, list] = {"symbol": names}
    for column in _SYMBOL_STAT_COLUMNS:
        values = list(stats[column]) if column in stats.columns else [None] * len(names)
        symbol_stats[column] = (
            [_datetime_ms(v) for v in values] if column in ("first", "last") else values
        )

    issues = report.issues
    kinds: dict[str, int] = {}
    severities = {"error": 0, "warning": 0, "info": 0}
    ordered = sorted(
        range(len(issues)), key=lambda i: (_SEVERITY_ORDER.get(issues["severity"][i], 3), i)
    )
    rows = []
    for i in range(len(issues)):
        kind, severity = str(issues["kind"][i]), str(issues["severity"][i])
        kinds[kind] = kinds.get(kind, 0) + 1
        severities[severity] = severities.get(severity, 0) + 1
    for i in ordered[:_MAX_DATASET_ISSUES]:
        rows.append(
            {
                "symbol": str(issues["symbol"][i]),
                "t": _datetime_ms(issues["ts"][i]),
                "kind": str(issues["kind"][i]),
                "severity": str(issues["severity"][i]),
                "detail": str(issues["detail"][i]),
            }
        )

    cov = report.coverage
    periods = sorted({str(p) for p in cov["period"]})
    cov_symbols = sorted({str(s) for s in cov["symbol"]})
    period_index = {p: k for k, p in enumerate(periods)}
    symbol_index = {s: k for k, s in enumerate(cov_symbols)}
    expected = [[0] * len(periods) for _ in cov_symbols]
    present = [[0] * len(periods) for _ in cov_symbols]
    for k in range(len(cov)):
        r, c = symbol_index[str(cov["symbol"][k])], period_index[str(cov["period"][k])]
        expected[r][c] = cov["expected"][k]
        present[r][c] = cov["present"][k]
    total_expected = sum(sum(row) for row in expected)
    total_present = sum(sum(row) for row in present)

    prices: dict[str, dict[str, list]] = {}
    returns: list[float] = []
    by_symbol: dict[str, dict[int, float]] = {}
    if data is not None:
        for symbol in data.symbols:
            stamps, _ = data.series(symbol, "close")
            bars = [data.bar(symbol, t) for t in stamps]
            keep = _stride(list(range(len(bars))), _MAX_DATASET_POINTS)
            prices[symbol] = {
                "t": [to_ms(stamps[i]) for i in keep],
                "o": [float(bars[i].open) for i in keep],
                "h": [float(bars[i].high) for i in keep],
                "l": [float(bars[i].low) for i in keep],
                "c": [float(bars[i].close) for i in keep],
                "v": [float(bars[i].volume) for i in keep],
            }
            closes = [float(b.close) for b in bars]
            if len(closes) > 2:
                symbol_returns = va.simple_returns(closes)
                by_symbol[symbol] = {t: r for t, r in zip(stamps[1:], symbol_returns, strict=True)}
                returns.extend(symbol_returns)
        returns = _stride(returns, _MAX_DATASET_RETURNS)
    corr_names, corr = _pairwise_correlation(
        dict(list(by_symbol.items())[:_MAX_DATASET_CORRELATION])
    )

    score = summary.get("score")
    coverage_value = total_present / total_expected if total_expected else None
    metrics = [
        _metric("score", "Quality score", score, "int"),
        _metric("symbols", "Symbols", len(names), "int"),
        _metric("rows", "Rows", sum(v for v in symbol_stats["rows"] if v is not None), "int"),
        _metric("coverage", "Coverage", coverage_value, "pct"),
        _metric("errors", "Errors", severities["error"], "int"),
        _metric("warnings", "Warnings", severities["warning"], "int"),
        _metric("info", "Info", severities["info"], "int"),
    ]
    firsts = [v for v in symbol_stats["first"] if v is not None]
    lasts = [v for v in symbol_stats["last"] if v is not None]
    frequency = summary.get("frequency")
    warnings = [] if report.ok else ["The dataset has quality errors; review the issues table."]
    if len(issues) > _MAX_DATASET_ISSUES:
        warnings.append(f"Showing the {_MAX_DATASET_ISSUES} most severe of {len(issues)} issues.")
    return {
        "kind": "dataset",
        "title": title,
        "subtitle": f"{len(names)} symbols · {frequency or 'unknown'} frequency",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "warnings": warnings,
        "metrics": metrics,
        "summary": {
            "ok": bool(report.ok),
            "frequency": None if frequency is None else str(frequency),
            "start": min(firsts) if firsts else None,
            "end": max(lasts) if lasts else None,
        },
        "symbol_stats": symbol_stats,
        "coverage": {
            "symbols": cov_symbols,
            "periods": periods,
            "expected": expected,
            "present": present,
        },
        "issues": {"total": len(issues), "kinds": kinds, "rows": rows},
        "prices": prices,
        "returns": returns,
        "correlation": {"symbols": corr_names, "matrix": corr},
    }


# --------------------------------------------------------------------------- RL baselines


def evaluate_market_making(
    *, episodes: int = 5, seed: int = 0, episode_s: float = 60.0
) -> dict[str, dict[str, float]]:
    """Score reference quoting policies on the market-making environment.

    These baselines anchor any learned policy: a trained agent is only interesting if it
    beats the inventory-aware heuristic on the same seeds.
    """
    from vietquant.rl import book_policies
    from vietquant.rl.market_making import MarketMakingEnv, run_policy

    _int(episodes, "episodes", 1, 100)
    env = MarketMakingEnv(
        Instrument("SIM-PERP", AssetClass.PERPETUAL),
        FlowParams(),
        episode_s=_number(episode_s, "episode_s", 1.0, 3_600.0),
        seed=_int(seed, "seed", 0, 2**32 - 1),
    )
    widest = max(bid for bid, _ in env.action_table if bid is not None)
    policies = {
        "tight_symmetric": book_policies.fixed_spread(env, 1),
        "wide_symmetric": book_policies.fixed_spread(env, widest - 1),
        "inventory_skew": book_policies.inventory_skew(env),
    }
    return {name: run_policy(env, policy, episodes, seed) for name, policy in policies.items()}


# --------------------------------------------------------------------------- demo suite


DEMO_BACKTESTS: dict[str, dict[str, Any]] = {
    "momentum": {
        "title": "Cross-sectional momentum · synthetic equities",
        "data": {
            "synthetic": {
                "symbols": [f"EQ{i:02d}" for i in range(1, 13)],
                "periods": 1260,
                "seed": 7,
                "start": "2019-01-02T00:00:00Z",
            }
        },
        "strategy": {
            "name": "xs_momentum",
            "params": {"lookback": 126, "skip": 21, "top": 3, "rebalance_every": 21},
        },
        "account": {"initial_cash": "1000000"},
        "costs": {"commission_bps": "3", "sell_tax_bps": "10"},
        "slippage": {"model": "sqrt_impact", "coefficient": "0.1"},
        "execution": {"max_participation": "0.05"},
        "analysis": {"factor": {"type": "momentum", "lookback": 126, "skip": 21, "horizon": 21}},
        "sweep": {
            "x": {"param": "lookback", "values": [42, 63, 126, 189, 252]},
            "y": {"param": "top", "values": [2, 3, 4, 6]},
            "metric": "sharpe",
        },
    },
    "trend": {
        "title": "SMA crossover trend · synthetic equities",
        "data": {
            "synthetic": {"symbols": ["IDX", "TECH", "BANK", "ENERGY"], "periods": 1260, "seed": 11}
        },
        "strategy": {"name": "sma_crossover", "params": {"fast": 20, "slow": 100}},
        "costs": {"commission_bps": "5"},
        "slippage": {"model": "fixed_bps", "bps": "2"},
        "benchmark": "IDX",
        "analysis": {"factor": {"type": "momentum", "lookback": 60, "skip": 5, "horizon": 10}},
        "sweep": {
            "x": {"param": "fast", "values": [5, 10, 20, 40]},
            "y": {"param": "slow", "values": [60, 100, 150, 200]},
            "metric": "sharpe",
        },
    },
}

DEMO_BOOK: dict[str, Any] = {
    "title": "Synthetic perpetual · Hawkes order flow + Avellaneda–Stoikov maker",
    "instrument": {"symbol": "SIM-PERP", "asset_class": "perpetual", "tick_size": "0.01"},
    "duration_s": 180,
    "seed": 42,
    "snapshot_interval_ms": 100,
    "depth": 25,
    "agent": {"type": "avellaneda_stoikov"},
}


def demo_dataset_payload() -> dict[str, Any]:
    """A synthetic universe with deliberate flaws (gaps, zero volume, a spike, a stale run)."""
    from vietquant.data.inspect import inspect_bars

    _, bars = synthetic_universe(
        ["VNA", "VNB", "VNC", "VND", "VNE"],
        start=datetime(2021, 1, 4, tzinfo=UTC),
        periods=520,
        seed=21,
    )
    by_symbol: dict[str, list[Any]] = {}
    for bar in sorted(bars, key=lambda b: (b.symbol, b.ts_ns)):
        by_symbol.setdefault(bar.symbol, []).append(bar)
    by_symbol["VNB"] = by_symbol["VNB"][:200] + by_symbol["VNB"][215:400] + by_symbol["VNB"][405:]
    for index in (100, 230):
        by_symbol["VNC"][index] = replace(by_symbol["VNC"][index], volume=Decimal(0))
    spike = by_symbol["VND"][300]
    by_symbol["VND"][300] = replace(
        spike, close=spike.close * Decimal("1.6"), high=spike.high * Decimal("1.6")
    )
    for index in range(60, 72):
        flat = by_symbol["VNE"][index - 1].close
        by_symbol["VNE"][index] = replace(
            by_symbol["VNE"][index], open=flat, high=flat, low=flat, close=flat
        )
    data = MarketData.from_bars([bar for series in by_symbol.values() for bar in series])
    title = "Data quality · synthetic universe with flaws"
    return dataset_payload(inspect_bars(data), data, title=title)


def run_demo(out_dir: Path) -> list[dict[str, str]]:
    """Write the demo dashboards and an index page; return the index entries."""
    from vietquant.viz import render_index, write_dashboard

    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for slug, config in DEMO_BACKTESTS.items():
        run = run_backtest_config(config)
        path = write_dashboard(run.payload, out_dir / f"backtest-{slug}.html")
        entries.append(
            {
                "title": run.payload["title"],
                "href": path.name,
                "kind": "backtest",
                "description": run.payload["subtitle"],
            }
        )
    spec = book_spec(DEMO_BOOK)
    payload = book_payload(spec, run_book(spec))
    path = write_dashboard(payload, out_dir / "orderbook.html")
    entries.append(
        {
            "title": payload["title"],
            "href": path.name,
            "kind": "orderbook",
            "description": payload["subtitle"],
        }
    )
    data_payload = demo_dataset_payload()
    path = write_dashboard(data_payload, out_dir / "dataset.html")
    entries.append(
        {
            "title": data_payload["title"],
            "href": path.name,
            "kind": "dataset",
            "description": data_payload["subtitle"],
        }
    )
    (out_dir / "index.html").write_text(
        render_index(entries, title="VietQuant Lab"), encoding="utf-8"
    )
    return entries
