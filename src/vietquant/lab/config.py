"""Strict parsing of a backtest config into engine settings, strategy and analysis options."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from vietquant import plugins
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.exits import ExitRules, ExitStrategy
from vietquant.backtest.orders import INTRABAR_POLICIES, TRAIL_UPDATES
from vietquant.backtest.spec import (
    _boards,
    _cash_flows,
    _corporate_actions,
    _cost_model,
    _detail,
    _fill_policy,
    _financing,
    _foreign,
    _futures,
    _initial_positions,
    _margin_policy,
    _market_rules,
    _oms,
    _slip_types,
    _slippage_model,
    _statuses,
    _type_participation,
    _universe,
)
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import Instrument
from vietquant.core.spec import LabConfigError, _decimal, _int, _number, _object, _params, _text
from vietquant.data.corporate import (
    CorporateAction,
)
from vietquant.lab.macro import _report_currency_spec, _risk_free_spec
from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import Rulebook, all_rules

DEFAULT_INITIAL_CASH = "1000000"
"""``account.initial_cash`` when a config leaves it out; the app's form shows the same value."""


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
            initial_cash=_decimal(
                account.get("initial_cash", DEFAULT_INITIAL_CASH), "account.initial_cash"
            ),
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
            universe=_universe(spec.get("universe"), symbols, base_dir),
            boards=boards,
            oms=oms,
            reject_prob=reject_prob,
            reject_seed=reject_seed,
        )
    except ValueError as exc:
        if isinstance(exc, LabConfigError):
            raise
        raise LabConfigError(str(exc)) from None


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
    "universe",
    "detail",
    "benchmark",
    "analysis",
    "sweep",
    "regime",
    "macro",
    "study",
}


def strategy_spec(spec: object) -> tuple[str, dict[str, Any]]:
    spec = _object(spec, "strategy", required={"name"}, optional={"params"})
    name = _text(spec["name"], "strategy.name")
    if name not in plugins.strategies:
        raise LabConfigError(f"strategy.name must be one of {plugins.strategies.names()}")
    return name, _params(spec, "strategy")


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
    ppy = spec.get("periods_per_year")
    return {
        # None: inferred from the bar timestamps (analytics.resolve_periods_per_year)
        "periods_per_year": None if ppy is None else _int(ppy, "periods_per_year", 1, 1_000_000),
        "rolling_window": _int(spec.get("rolling_window", 63), "rolling_window", 5, 2_000),
        "factor": factor,
        "risk_free": _risk_free_spec(spec.get("risk_free", 0.0)),
        "report_currency": _report_currency_spec(spec.get("report_currency")),
    }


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
