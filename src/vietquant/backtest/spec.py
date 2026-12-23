"""Engine components from config blocks: costs, slippage, venue rules, corporate actions,
financing, margin, futures, statuses, fills and boards, each strictly parsed."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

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
from vietquant.backtest.financing import CashSettlement, Financing, FundingSchedule, RateSeries
from vietquant.backtest.futures_lifecycle import FuturesConfig, RollSpec
from vietquant.backtest.margin import MarginPolicy
from vietquant.core.domain import OrderType
from vietquant.core.spec import (
    LabConfigError,
    _call_plugin,
    _decimal,
    _enabled,
    _int,
    _object,
    _params,
    _plugin,
    _text,
)
from vietquant.data.corporate import (
    RIGHTS_POLICIES,
    CorporateAction,
    load_actions_csv,
    parse_action,
)
from vietquant.data.spec import load_data
from vietquant.data.universe import (
    Universe,
    load_listings_csv,
    load_memberships_csv,
    parse_listing,
    parse_membership,
)
from vietquant.markets import RULE_POLICIES, get_rulebook
from vietquant.markets.rulebook import Rulebook
from vietquant.markets.vn_status import StatusSpell, StatusTimeline, load_status_csv, parse_status

_EXTRA_SLIPPAGE = frozenset({"fixed_spread", "volume_share", "almgren_chriss", "transient"})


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


def _market(market: object, name: str) -> Rulebook:
    """A market id (its dated rulebook) or ``{"id": ..., "rules": policy}``: ``"dated"`` (the
    default), ``"strict"`` (only versions documented in full) or ``"current"`` (today's profile
    on every date, an explicit choice; see :func:`vietquant.markets.get_rulebook`)."""
    policy = "dated"
    if isinstance(market, dict):
        entry = _object(market, name, required={"id"}, optional={"rules"})
        market, policy = entry["id"], entry.get("rules", "dated")
        if policy not in RULE_POLICIES:
            raise LabConfigError(f"{name}.rules must be one of {list(RULE_POLICIES)}")
    if not isinstance(market, str):
        raise LabConfigError(
            f"{name} must be a market id such as 'vn.hose' or an object "
            '{"id": "vn.hose", "rules": "dated" | "strict" | "current"}'
        )
    try:
        return get_rulebook(market, policy=policy)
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


def _config_path(value: object, where: str, base_dir: Path | None) -> Path:
    """The file a config path string names: relative names resolve against ``base_dir`` (the
    config file's directory) when given.  Callers that identify a file's content (the search
    result cache) resolve it here too, so they read the file the engine reads."""
    path = Path(_text(value, where))
    if base_dir is not None and not path.is_absolute():
        path = base_dir / path
    return path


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
            actions = load_actions_csv(
                _config_path(spec["path"], "corporate_actions.path", base_dir)
            )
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
            timeline = load_status_csv(_config_path(spec["path"], "statuses.path", base_dir))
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


def _universe(spec: object, symbols: Sequence[str], base_dir: Path | None) -> Universe | None:
    """``universe``: the listings as ``listings`` (``[{symbol, market, start, end?,
    delist_value?, reason?, successor?, ratio?}]``) or ``listings_file`` (a listings CSV), and
    optionally the index memberships as ``memberships`` (``[{index, symbol, start, end?}]``) or
    ``memberships_file`` (a memberships CSV); files resolve against ``base_dir``.  Every data
    symbol needs a listing."""
    if spec is None:
        return None
    spec = _object(
        spec,
        "universe",
        required=set(),
        optional={"listings", "listings_file", "memberships", "memberships_file"},
    )
    if ("listings" in spec) == ("listings_file" in spec):
        raise LabConfigError("universe needs exactly one of listings or listings_file")
    if "memberships" in spec and "memberships_file" in spec:
        raise LabConfigError("universe takes memberships or memberships_file, not both")
    listings = _spell_rows(
        spec, "listings", base_dir, load_listings_csv, parse_listing, _LISTING_FIELDS
    )
    members = _spell_rows(
        spec, "memberships", base_dir, load_memberships_csv, parse_membership, _MEMBER_FIELDS
    )
    try:
        universe = Universe(listings, members)
    except ValueError as exc:
        raise LabConfigError(f"universe: {exc}") from None
    unknown = sorted(set(symbols) - set(universe.symbols))
    if unknown:
        raise LabConfigError(f"universe has no listing for the data symbols {unknown}")
    return universe


_LISTING_FIELDS = (
    {"symbol", "market", "start"},
    {"end", "delist_value", "reason", "successor", "ratio"},
)
_MEMBER_FIELDS = ({"index", "symbol", "start"}, {"end"})


def _spell_rows(
    spec: Mapping[str, Any],
    key: str,
    base_dir: Path | None,
    load: Callable[[Path], list[Any]],
    parse: Callable[..., Any],
    fields: tuple[set[str], set[str]],
) -> list[Any]:
    """The records of ``universe.<key>`` (a list of string-valued objects) or of the CSV that
    ``universe.<key>_file`` names; none when both are absent."""
    name = f"universe.{key}"
    try:
        if f"{key}_file" in spec:
            return load(_config_path(spec[f"{key}_file"], f"{name}_file", base_dir))
        rows = spec.get(key, [])
        if not isinstance(rows, list):
            raise LabConfigError(f"{name} must be a list of objects")
        out = []
        for i, row in enumerate(rows):
            where = f"{name}[{i}]"
            row = _object(row, where, required=fields[0], optional=fields[1])
            for field, value in row.items():
                if value is not None and not isinstance(value, str):
                    raise LabConfigError(f"{where}.{field} must be a string")
            out.append(parse(row, where=where))
        return out
    except OSError as exc:
        raise LabConfigError(f"{name}_file: {exc.strerror or exc}") from None
    except ValueError as exc:
        if isinstance(exc, LabConfigError):
            raise
        prefix = f"{name}_file: " if f"{key}_file" in spec else ""
        raise LabConfigError(f"{prefix}{exc}") from None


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
