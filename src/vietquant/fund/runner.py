"""Fund runner: one strict JSON spec in, a complete simulated fund out.

``run_fund(spec)`` chains the pieces of :mod:`vietquant.fund` into one deterministic run:

1. **Universe.**  One ``universe`` block names a registered data source.  The built-in source is
   ``synthetic_global`` (:func:`vietquant.fund.data.synthetic_global_universe`: CME futures, G10
   FX, crypto perps and US ETFs with a regime-switching factor model).  Real data is an
   extension point: :func:`register_universe_source` adds a source that returns a
   :class:`~vietquant.fund.data.GlobalUniverse` (bars, instruments, market rules, carry and
   funding panels); nothing else in the runner changes.
2. **Pods.**  Every pod is a backtest (:func:`vietquant.backtest.engine.run_backtest`) of a
   registered strategy (``tsmom``, ``trend_following``, ``xs_momentum_ls``, ``carry``,
   ``risk_parity_vol_target`` or any plugin) on its own symbols, with its own costs.  Pod
   returns are compounded onto the fund timeline (weekdays when any weekday-only symbol is
   traded, else every day) so a 7-day crypto pod and a 5-day futures pod share one calendar.
   With a ``study`` block each pod backtest is recorded as a counted trial of a
   :class:`~vietquant.research.study.Study`.
3. **Platform.**  Pod returns go through :func:`vietquant.fund.platform.simulate_platform`
   (allocation rule, drawdown ladder, firm vol target, PM payout and pass-through costs).
4. **Administrator.**  The firm return series (net of platform costs, *before* fund fees) feeds
   :class:`vietquant.fund.administrator.FundAdministrator` with the spec's fee terms,
   equalisation method, dealing calendar, gates, lock-up and dated investor orders.
5. **Risk and analytics.**  The final pod books are netted into one position book
   (:mod:`vietquant.fund.risk`: exposures, VaR/ES, stress, liquidity, limits);
   :mod:`vietquant.fund.performance`, :mod:`vietquant.fund.attribution` and
   :func:`vietquant.analytics.performance_summary` summarise the net NAV path.

Conventions and limits
----------------------
* Money in the accounting layer is ``Decimal``; the platform, risk and analytics layers are
  ``float``.  The platform measures P&L on its **fixed initial capital** (no reinvestment); the
  administrator applies the resulting firm *return* series to the investors' NAV, so the fund is
  exposed ``NAV / platform capital`` times the platform books.  Book weights in the risk report
  are fractions of NAV on that basis.
* Fund net returns are the pooled time-weighted NAV returns
  ``dealing_nav[t] / nav[t-1] - 1`` (post-transaction ``nav[t-1]``), so subscriptions and
  redemptions are never performance.  Individual investors differ by their entry NAV and
  performance-fee timing; read the investor statements.
* Pod weights at the last bar are scaled by the pod's effective capital and divided by platform
  equity (initial capital plus cumulative net P&L); this ignores the ladder step of the very
  last period.
* Carry scope.  Each :class:`PodRun` lists its carry and financing components
  (:class:`CarryLine`): perpetual funding is booked by the engine; futures carry is inside the
  continuous (back-adjusted) price, with no roll trades or roll costs; collateral interest,
  margin-loan interest on negative cash and short borrow are booked only when the pod sets
  ``financing.cash_apr`` / ``margin_apr`` / ``borrow_apr``; FX spot rollover is never booked.
  A component that is not booked is reported, never estimated into NAV: the only figure
  attached to it is a labelled ``hypothetical`` collateral interest at ``analysis.risk_free``
  when that rate is above zero.  A pod that borrows (negative cash) without ``margin_apr``, or
  trades FX spot, adds a run warning, because its returns leave out a cost or carry it incurred.
* Everything is a simulation on synthetic data.  Nothing here is investment advice.

Spec (all keys strict; an unknown or ill-typed key raises :class:`FundConfigError` naming its
path, e.g. ``pods[1].strategy.params``)::

    title, seed, universe{synthetic_global{start, periods, symbols, etfs, annual_vol, regime,
    start_prices, base_volume}}, pods[{name, strategy{name, params}, symbols, capital,
    risk_budget, costs, max_leverage, financing{cash_apr, margin_apr, borrow_apr}}],
    platform{allocation, ladder, vol_target, costs},
    fund{terms, method, convention, initial_price, dealing, fund_gate, investor_gate, lockup,
    notice_days, expenses, crystallise_at_end, investors[{name, orders[{date, kind, amount |
    fraction}]}]}, risk{level, horizon, method, window, participation, impact_y, stress,
    limits}, analysis{periods_per_year, risk_free, benchmark, lags, unsmooth_order}, study

The strategy param ``"carry": "universe"`` (carry strategy) is replaced by the universe's carry
panel (annualised ``(S - F) / S``; perps use ``-365 * funding``), a dated mapping read causally.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vietquant import plugins
from vietquant.analytics import infer_periods_per_year, performance_summary
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.futures_lifecycle import FuturesConfig
from vietquant.backtest.result import BacktestResult
from vietquant.backtest.strategy import build_strategy
from vietquant.core.domain import AssetClass, from_ns
from vietquant.fund import administrator as _admin
from vietquant.fund import risk as _risk
from vietquant.fund import universe as _universe
from vietquant.fund.accounting import FeeTerms, as_decimal
from vietquant.fund.attribution import alpha_beta_hac, newey_west_lag
from vietquant.fund.data import (
    GlobalUniverse,
    RegimeSpec,
    compound_to_timeline,
    funding_schedules,
    synthetic_global_universe,
)
from vietquant.fund.performance import (
    cdar,
    fit_glo,
    lo_sharpe,
    monthly_return_table,
    smoothing_adjusted_sharpe,
)
from vietquant.fund.platform import (
    AllocationRule,
    LadderRule,
    PlatformCosts,
    PlatformResult,
    Pod,
    VolTarget,
    simulate_platform,
)
from vietquant.fund.terms import LockupTerms, PassThroughExpenses

if TYPE_CHECKING:
    from vietquant.fund.report import FundReport

__all__ = [
    "DEMO_SPEC",
    "CarryLine",
    "FundConfigError",
    "FundSimulation",
    "FundSpec",
    "PodRun",
    "RiskSnapshot",
    "UniverseSource",
    "demo_spec",
    "parse_fund_spec",
    "register_universe_source",
    "run_fund",
    "universe_sources",
]

MAX_POD_NAME = 40
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.\-]{0,39}")
_MAX_PERIODS = 20_000
_MAX_SYMBOLS = 64
_MAX_ORDERS = 500
_COST_KEYS = ("commission_bps", "min_commission", "per_unit", "sell_tax_bps")
_FINANCING_KEYS = ("cash_apr", "margin_apr", "borrow_apr")


class FundConfigError(ValueError):
    """A fund spec is malformed; the message starts with the offending field path."""


# --------------------------------------------------------------------------------------------
# Strict parsing helpers
# --------------------------------------------------------------------------------------------


def _obj(
    value: object, path: str, required: Sequence[str] = (), optional: Sequence[str] = ()
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise FundConfigError(f"{path} must be an object")
    missing = [k for k in required if k not in value]
    if missing:
        raise FundConfigError(f"{path} is missing {missing}")
    extra = sorted(set(value) - set(required) - set(optional))
    if extra:
        raise FundConfigError(f"{path} has unknown keys {extra}")
    return value


def _free(value: object, path: str) -> dict[str, Any]:
    """An object whose keys are chosen by the user (symbols, names, scenarios)."""
    if not isinstance(value, dict):
        raise FundConfigError(f"{path} must be an object")
    for key in value:
        if not isinstance(key, str) or not key or len(key) > 60:
            raise FundConfigError(f"{path} has an invalid key {key!r}")
    return value


def _list(value: object, path: str, low: int = 0, high: int = 10_000) -> list[Any]:
    if not isinstance(value, list):
        raise FundConfigError(f"{path} must be a list")
    if not low <= len(value) <= high:
        raise FundConfigError(f"{path} must have between {low} and {high} items")
    return value


def _num(value: object, path: str, lo: float = -math.inf, hi: float = math.inf) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FundConfigError(f"{path} must be a number")
    out = float(value)
    if not math.isfinite(out) or not lo <= out <= hi:
        raise FundConfigError(f"{path} must be a finite number in [{lo}, {hi}]")
    return out


def _int(value: object, path: str, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FundConfigError(f"{path} must be an integer")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise FundConfigError(f"{path} must be an integer in [{lo}, {hi}]")
    return value


def _bool(value: object, path: str) -> bool:
    if not isinstance(value, bool):
        raise FundConfigError(f"{path} must be true or false")
    return value


def _str(value: object, path: str, choices: Sequence[str] | None = None) -> str:
    if not isinstance(value, str) or not value or len(value) > 200:
        raise FundConfigError(f"{path} must be a non-empty string of at most 200 characters")
    if choices is not None and value not in choices:
        raise FundConfigError(f"{path} must be one of {list(choices)}")
    return value


def _name(value: object, path: str) -> str:
    if not isinstance(value, str) or _NAME.fullmatch(value) is None:
        raise FundConfigError(f"{path} must match {_NAME.pattern}")
    return value


def _date(value: object, path: str) -> date:
    if not isinstance(value, str):
        raise FundConfigError(f"{path} must be an ISO date string (YYYY-MM-DD)")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise FundConfigError(f"{path} must be an ISO date string (YYYY-MM-DD)") from None


def _dec(value: object, path: str, minimum: Decimal | None = Decimal(0)) -> Decimal:
    try:
        out = as_decimal(path, value)
    except ValueError:
        raise FundConfigError(f"{path} must be a decimal number or string") from None
    if minimum is not None and out < minimum:
        raise FundConfigError(f"{path} must be at least {minimum}")
    return out


def _symbols(value: object, path: str) -> list[str]:
    items = _list(value, path, 1, _MAX_SYMBOLS)
    out = [_str(v, f"{path}[{i}]") for i, v in enumerate(items)]
    if len(set(out)) != len(out):
        raise FundConfigError(f"{path} must not repeat symbols")
    return out


def _make(cls: Callable[..., Any], path: str, **kwargs: Any) -> Any:
    try:
        return cls(**kwargs)
    except (ValueError, TypeError) as exc:
        raise FundConfigError(f"{path}: {exc}") from None


def _fields(
    value: object, path: str, schema: Mapping[str, Callable[[object, str], Any]]
) -> dict[str, Any]:
    d = _obj(value, path, optional=tuple(schema))
    return {k: schema[k](v, f"{path}.{k}") for k, v in d.items()}


def _I(lo: int | None = None, hi: int | None = None) -> Callable[[object, str], Any]:
    return lambda v, p: _int(v, p, lo, hi)


def _N(lo: float = -math.inf, hi: float = math.inf) -> Callable[[object, str], Any]:
    return lambda v, p: _num(v, p, lo, hi)


def _C(*choices: str) -> Callable[[object, str], Any]:
    return lambda v, p: _str(v, p, choices)


def _D(minimum: Decimal | None = Decimal(0)) -> Callable[[object, str], Any]:
    return lambda v, p: _dec(v, p, minimum)


# --------------------------------------------------------------------------------------------
# Universe sources
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class UniverseSource:
    """A named data source of the runner.

    ``parse(value, path)`` validates the source's block and returns normalised JSON-safe
    parameters that must contain an integer ``"periods"`` (calendar days of history, used for
    size limits); ``build(params, seed)`` returns the :class:`~vietquant.fund.data.GlobalUniverse`.
    ``build`` must be deterministic in ``(params, seed)``.
    """

    name: str
    parse: Callable[[object, str], dict[str, Any]]
    build: Callable[[dict[str, Any], int], GlobalUniverse]


#: The ``universe_sources`` slot: every source a spec's ``universe`` block can name.
sources: plugins.Registry[UniverseSource] = plugins.Registry(
    "universe source",
    "vietquant.universe_sources",
    lambda value: isinstance(value, UniverseSource),
    "a vietquant.fund.runner.UniverseSource(name, parse, build): parse(value, path) -> "
    "JSON-safe params holding an integer 'periods', build(params, seed) -> GlobalUniverse, "
    "deterministic in (params, seed)",
    lambda: _BUILTIN_SOURCES,
    usage='fund spec: "universe": {N: {...params}}',
    name_pattern=_NAME.pattern,
)


def register_universe_source(source: UniverseSource) -> UniverseSource:
    """Add a universe source (for example one built from vendor bars); names are unique."""
    if not _NAME.fullmatch(source.name):
        raise ValueError(f"source name must match {_NAME.pattern}")
    if source.name in sources.known():
        raise ValueError(f"universe source {source.name!r} is already registered")
    return sources.register(source.name, source)


def universe_sources() -> list[str]:
    """Registered universe source names."""
    return sources.names()


def _parse_synthetic_global(value: object, path: str) -> dict[str, Any]:
    from vietquant.fund.data import DEFAULT_SYMBOLS

    d = _obj(
        value,
        path,
        required=("start", "periods"),
        optional=("symbols", "etfs", "annual_vol", "regime", "start_prices", "base_volume"),
    )
    out: dict[str, Any] = {
        "start": _date(d["start"], f"{path}.start").isoformat(),
        "periods": _int(d["periods"], f"{path}.periods", 3, _MAX_PERIODS),
        "symbols": _symbols(d.get("symbols", list(DEFAULT_SYMBOLS)), f"{path}.symbols"),
        "etfs": [],
        "annual_vol": {},
        "start_prices": {},
        "base_volume": _num(d.get("base_volume", 1e5), f"{path}.base_volume", 1.0, 1e12),
    }
    if "etfs" in d:
        out["etfs"] = _symbols(d["etfs"], f"{path}.etfs") if d["etfs"] else []
    for key, lo in (("annual_vol", 0.0), ("start_prices", 1e-12)):
        if key in d:
            block = _free(d[key], f"{path}.{key}")
            out[key] = {k: _num(v, f"{path}.{key}.{k}", lo, 1e12) for k, v in block.items()}
    regime: dict[str, Any] | None = {}
    if "regime" in d:
        if d["regime"] is None:
            regime = None
        else:
            regime = _fields(
                d["regime"],
                f"{path}.regime",
                {
                    "p_stay_calm": _N(0.0, 1.0),
                    "p_stay_stress": _N(0.0, 1.0),
                    "vol_mult": _N(1.0, 100.0),
                    "eq_drift_z": _N(-5.0, 5.0),
                },
            )
    out["regime"] = regime
    return out


def _build_synthetic_global(params: dict[str, Any], seed: int) -> GlobalUniverse:
    regime = None if params["regime"] is None else RegimeSpec(**params["regime"])
    return synthetic_global_universe(
        seed,
        date.fromisoformat(params["start"]),
        params["periods"],
        tuple(params["symbols"]),
        etfs=tuple(params["etfs"]),
        annual_vol=params["annual_vol"] or None,
        regime=regime,
        start_prices=params["start_prices"] or None,
        base_volume=params["base_volume"],
    )


_BUILTIN_SOURCES: dict[str, UniverseSource] = {
    "synthetic_global": UniverseSource(
        "synthetic_global", _parse_synthetic_global, _build_synthetic_global
    )
}


# --------------------------------------------------------------------------------------------
# Parsed spec
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PodSpec:
    name: str
    strategy: str
    params: dict[str, Any]
    symbols: tuple[str, ...]
    capital: float
    risk_budget: float | None
    costs: dict[str, Any]
    max_leverage: Decimal
    financing: dict[str, Decimal] = field(default_factory=dict)


@dataclass(frozen=True)
class InvestorSpec:
    name: str
    orders: tuple[_admin.Order, ...]


@dataclass(frozen=True)
class FundSpec:
    """A validated spec: objects of the layers it configures plus the raw JSON (``raw``)."""

    raw: dict[str, Any]
    title: str
    seed: int
    source: str
    universe: dict[str, Any]
    pods: tuple[PodSpec, ...]
    allocation: AllocationRule
    ladder: LadderRule | None
    vol_target: VolTarget | None
    platform_costs: PlatformCosts
    terms: FeeTerms
    method: str
    convention: str
    initial_price: Decimal
    dealing: str | tuple[date, ...]
    fund_gate: Decimal | None
    investor_gate: Decimal | None
    lockup: LockupTerms | None
    notice_days: int
    expenses: PassThroughExpenses | None
    crystallise_at_end: bool
    investors: tuple[InvestorSpec, ...]
    risk: dict[str, Any]
    limits: tuple[_risk.Limit, ...]
    periods_per_year: int | None
    risk_free: float
    benchmark: str | None
    lags: int | None
    unsmooth_order: int
    study: dict[str, Any] | None

    @property
    def periods(self) -> int:
        """Calendar days of history requested from the universe source."""
        return int(self.universe["periods"])

    @property
    def n_investors(self) -> int:
        return len(self.investors)


_TERMS_SCHEMA: dict[str, Callable[[object, str], Any]] = {
    "management_rate": _D(),
    "management_base": _C("GAV", "NAV"),
    "day_count": _C("ACT/365", "ACT/360", "BUS/252", "monthly"),
    "accrual_frequency": _C("daily", "monthly"),
    "performance_rate": _D(),
    "hurdle_kind": _C("none", "hard", "soft", "catch_up"),
    "hurdle_rate": _D(),
    "hurdle_compounding": _C("simple", "compound"),
    "catch_up": _D(),
    "crystallisation": _C("monthly", "quarterly", "annual"),
    "crystallise_on_redemption": _bool,
    "high_water_mark": _bool,
}


def _parse_pod(value: object, path: str) -> PodSpec:
    d = _obj(
        value,
        path,
        required=("name", "strategy", "symbols", "capital"),
        optional=("risk_budget", "costs", "max_leverage", "financing"),
    )
    strategy = _obj(d["strategy"], f"{path}.strategy", ("name",), ("params",))
    sname = _str(strategy["name"], f"{path}.strategy.name")
    if sname not in plugins.strategies:
        raise FundConfigError(f"{path}.strategy.name must be one of {plugins.strategies.names()}")
    params = strategy.get("params", {})
    if not isinstance(params, dict):
        raise FundConfigError(f"{path}.strategy.params must be an object")
    costs = _obj(d.get("costs", {}), f"{path}.costs", optional=_COST_KEYS)
    for key, v in costs.items():
        _dec(v, f"{path}.costs.{key}")
    fin = _obj(d.get("financing", {}), f"{path}.financing", optional=_FINANCING_KEYS)
    financing = {k: _dec(v, f"{path}.financing.{k}") for k, v in fin.items()}
    for key, rate in financing.items():
        if rate > 1:
            raise FundConfigError(f"{path}.financing.{key} must be an annual rate <= 1")
    return PodSpec(
        name=_name(d["name"], f"{path}.name"),
        strategy=sname,
        params=dict(params),
        symbols=tuple(_symbols(d["symbols"], f"{path}.symbols")),
        capital=_num(d["capital"], f"{path}.capital", 1.0, 1e15),
        risk_budget=(
            None
            if d.get("risk_budget") is None
            else _num(d["risk_budget"], f"{path}.risk_budget", 1e-12, 1e6)
        ),
        costs=dict(costs),
        max_leverage=_dec(d.get("max_leverage", 5), f"{path}.max_leverage", Decimal("0.01")),
        financing={k: v for k, v in financing.items() if v},
    )


def _parse_platform(
    value: object,
) -> tuple[AllocationRule, LadderRule | None, VolTarget | None, PlatformCosts]:
    d = _obj(value, "platform", optional=("allocation", "ladder", "vol_target", "costs"))
    alloc = _make(
        AllocationRule,
        "platform.allocation",
        **_fields(
            d.get("allocation", {}),
            "platform.allocation",
            {
                "kind": _C("fixed", "equal", "inverse_vol", "risk_budget", "performance"),
                "window": _I(2, 100_000),
                "min_obs": _I(2, 100_000),
                "max_weight": _N(1e-9, 1.0),
                "perf_floor": _N(0.0, 1e6),
                "periods_per_year": _I(1, 1_000_000),
            },
        ),
    )
    ladder: LadderRule | None
    raw_ladder = d.get("ladder", "millennium")
    if raw_ladder is None:
        ladder = None
    elif raw_ladder == "millennium":
        ladder = LadderRule()
    else:
        ladder = _make(
            LadderRule,
            "platform.ladder",
            **_fields(
                raw_ladder,
                "platform.ladder",
                {
                    "cut_loss": _N(1e-9, 1.0),
                    "terminate_loss": _N(1e-9, 1.0),
                    "cut_factor": _N(1e-9, 1.0),
                    "basis": _C("original", "current"),
                    "peak": _C("all_time", "rolling"),
                    "window": _I(1, 100_000),
                    "capital_base": _C("deployed", "nominal"),
                    "reinstate_gain": _N(1e-9, 1e6),
                    "restart_after": _I(1, 100_000),
                    "restart_multiplier": _N(1e-9, 1.0),
                },
            ),
        )
    vol: VolTarget | None = None
    if d.get("vol_target") is not None:
        fields = _fields(
            d["vol_target"],
            "platform.vol_target",
            {
                "target": _N(1e-9, 10.0),
                "window": _I(2, 100_000),
                "min_obs": _I(2, 100_000),
                "max_leverage": _N(1e-9, 100.0),
                "min_leverage": _N(0.0, 100.0),
                "initial_leverage": _N(0.0, 100.0),
            },
        )
        if "target" not in fields:
            raise FundConfigError("platform.vol_target is missing ['target']")
        vol = _make(VolTarget, "platform.vol_target", **fields)
    costs = _make(
        PlatformCosts,
        "platform.costs",
        **_fields(
            d.get("costs", {}),
            "platform.costs",
            {
                "payout_rate": _N(0.0, 1.0),
                "payout_period": _I(1, 100_000),
                "payout_carry_losses": _bool,
                "pass_through_bps": _N(0.0, 1e5),
                "ladder_net_of_costs": _bool,
            },
        ),
    )
    return alloc, ladder, vol, costs


def _parse_order(value: object, path: str, investor: str) -> _admin.Order:
    d = _obj(value, path, ("date", "kind"), ("amount", "fraction"))
    kind = _str(d["kind"], f"{path}.kind", ("subscribe", "redeem"))
    return _make(
        _admin.Order,
        path,
        investor=investor,
        date=_date(d["date"], f"{path}.date"),
        kind=kind,
        amount=_dec(d["amount"], f"{path}.amount", Decimal("1e-12")) if "amount" in d else None,
        fraction=(
            _dec(d["fraction"], f"{path}.fraction", Decimal("1e-12")) if "fraction" in d else None
        ),
    )


def _parse_fund(value: object) -> dict[str, Any]:
    d = _obj(
        value,
        "fund",
        required=("investors",),
        optional=(
            "terms",
            "method",
            "convention",
            "initial_price",
            "dealing",
            "fund_gate",
            "investor_gate",
            "lockup",
            "notice_days",
            "expenses",
            "crystallise_at_end",
        ),
    )
    terms = _make(
        FeeTerms, "fund.terms", **_fields(d.get("terms", {}), "fund.terms", _TERMS_SCHEMA)
    )
    method = _str(d.get("method", "series"), "fund.method", _admin.METHODS)
    convention = _str(d.get("convention", "trinity"), "fund.convention", ("crowe", "trinity"))
    dealing_raw = d.get("dealing", "monthly")
    dealing: str | tuple[date, ...]
    if isinstance(dealing_raw, str):
        dealing = _str(dealing_raw, "fund.dealing", ("daily", "monthly", "quarterly"))
    else:
        days = _list(dealing_raw, "fund.dealing", 1, 5_000)
        dealing = tuple(sorted({_date(v, f"fund.dealing[{i}]") for i, v in enumerate(days)}))
    lockup = None
    if d.get("lockup") is not None:
        lk = _fields(
            d["lockup"],
            "fund.lockup",
            {
                "hard_months": _I(0, 600),
                "soft_months": _I(0, 600),
                "soft_fee": _D(),
                "rolling": _bool,
            },
        )
        for key in ("hard_months", "soft_months", "soft_fee"):
            if key not in lk:
                raise FundConfigError(f"fund.lockup is missing {[key]}")
        lockup = _make(LockupTerms, "fund.lockup", **lk)
    expenses = None
    if d.get("expenses") is not None:
        items = _free(d["expenses"], "fund.expenses")
        expenses = _make(
            PassThroughExpenses,
            "fund.expenses",
            items={k: _dec(v, f"fund.expenses.{k}") for k, v in items.items()},
        )
    investors_raw = _list(d["investors"], "fund.investors", 1, 10_000)
    investors: list[InvestorSpec] = []
    seen: set[str] = set()
    n_orders = 0
    for i, inv in enumerate(investors_raw):
        path = f"fund.investors[{i}]"
        item = _obj(inv, path, ("name", "orders"))
        name = _name(item["name"], f"{path}.name")
        if name in seen:
            raise FundConfigError(f"{path}.name {name!r} is repeated")
        seen.add(name)
        orders = _list(item["orders"], f"{path}.orders", 1, _MAX_ORDERS)
        n_orders += len(orders)
        investors.append(
            InvestorSpec(
                name,
                tuple(_parse_order(o, f"{path}.orders[{k}]", name) for k, o in enumerate(orders)),
            )
        )
    if not any(o.kind == "subscribe" for inv in investors for o in inv.orders):
        raise FundConfigError("fund.investors needs at least one subscription")
    return {
        "terms": terms,
        "method": method,
        "convention": convention,
        "initial_price": _dec(d.get("initial_price", 100), "fund.initial_price", Decimal("1e-9")),
        "dealing": dealing,
        "fund_gate": _dec(d["fund_gate"], "fund.fund_gate", Decimal("1e-9"))
        if d.get("fund_gate") is not None
        else None,
        "investor_gate": _dec(d["investor_gate"], "fund.investor_gate", Decimal("1e-9"))
        if d.get("investor_gate") is not None
        else None,
        "lockup": lockup,
        "notice_days": _int(d.get("notice_days", 0), "fund.notice_days", 0, 3650),
        "expenses": expenses,
        "crystallise_at_end": _bool(d.get("crystallise_at_end", False), "fund.crystallise_at_end"),
        "investors": tuple(investors),
    }


_LIMIT_KEYS = (
    "name",
    "kind",
    "bound",
    "scope",
    "direction",
    "basis",
    "horizon_days",
    "warn_fraction",
)


def _parse_risk(value: object) -> tuple[dict[str, Any], tuple[_risk.Limit, ...]]:
    d = _obj(
        value,
        "risk",
        optional=(
            "level",
            "horizon",
            "method",
            "window",
            "ewma_lambda",
            "participation",
            "impact_y",
            "stress",
            "limits",
        ),
    )
    out: dict[str, Any] = {
        "level": _num(d.get("level", 0.99), "risk.level", 0.5, 0.9999),
        "horizon": _num(d.get("horizon", 1), "risk.horizon", 1.0, 252.0),
        "method": _str(
            d.get("method", "historical"),
            "risk.method",
            ("historical", "parametric", "ewma", "fhs"),
        ),
        "window": _int(d.get("window", 250), "risk.window", 10, 100_000),
        "ewma_lambda": _num(d.get("ewma_lambda", 0.94), "risk.ewma_lambda", 0.5, 0.9999),
        "participation": _num(d.get("participation", 0.2), "risk.participation", 1e-6, 1.0),
        "impact_y": _num(d.get("impact_y", 1.0), "risk.impact_y", 0.0, 100.0),
        "stress": None,
    }
    if d.get("stress") is not None:
        stress = _free(d["stress"], "risk.stress")
        out["stress"] = {}
        for name, shocks in stress.items():
            sp = f"risk.stress.{name}"
            block = _free(shocks, sp)
            out["stress"][_name(name, f"risk.stress key {name!r}")] = {
                k: _num(v, f"{sp}.{k}", -1.0, 10.0) for k, v in block.items()
            }
    limits: list[_risk.Limit] = []
    for i, item in enumerate(_list(d.get("limits", []), "risk.limits", 0, 100)):
        path = f"risk.limits[{i}]"
        lim = _obj(item, path, ("name", "kind", "bound"), _LIMIT_KEYS[3:])
        limits.append(
            _make(
                _risk.Limit,
                path,
                name=_str(lim["name"], f"{path}.name"),
                kind=_str(lim["kind"], f"{path}.kind"),
                bound=_num(lim["bound"], f"{path}.bound", 0.0, 1e9),
                scope=None if lim.get("scope") is None else _str(lim["scope"], f"{path}.scope"),
                direction=_str(lim.get("direction", "max"), f"{path}.direction", ("max", "min")),
                basis=_str(lim.get("basis", "net"), f"{path}.basis", ("net", "gross")),
                horizon_days=(
                    None
                    if lim.get("horizon_days") is None
                    else _num(lim["horizon_days"], f"{path}.horizon_days", 1e-9, 1e6)
                ),
                warn_fraction=_num(
                    lim.get("warn_fraction", 0.9), f"{path}.warn_fraction", 1e-9, 1.0
                ),
            )
        )
    return out, tuple(limits)


def parse_fund_spec(spec: object) -> FundSpec:
    """Validate ``spec`` (a decoded JSON object) and build the layer objects it configures.

    Raises :class:`FundConfigError` with the path of the first offending field.  Does not build
    the universe, so symbol names are checked by :func:`run_fund`.
    """
    d = _obj(
        spec,
        "spec",
        required=("universe", "pods", "fund"),
        optional=("title", "seed", "platform", "risk", "analysis", "study"),
    )
    uni = _free(d["universe"], "universe")
    if len(uni) != 1:
        raise FundConfigError(f"universe must hold exactly one of {universe_sources()}")
    (source,) = uni
    if source not in sources.known():
        raise FundConfigError(f"universe.{source} is not a registered source {universe_sources()}")
    try:
        src = sources.get(source)
    except plugins.PluginError as exc:
        raise FundConfigError(f"universe.{source}: {exc}") from None
    params = src.parse(uni[source], f"universe.{source}")
    if isinstance(params.get("periods"), bool) or not isinstance(params.get("periods"), int):
        raise FundConfigError(f"universe.{source} must normalise to an integer 'periods'")
    pods_raw = _list(d["pods"], "pods", 1, 1_000)
    pods = tuple(_parse_pod(p, f"pods[{i}]") for i, p in enumerate(pods_raw))
    names = [p.name for p in pods]
    if len(set(names)) != len(names):
        raise FundConfigError("pods must have distinct names")
    alloc, ladder, vol, costs = _parse_platform(d.get("platform", {}))
    fund = _parse_fund(d["fund"])
    risk, limits = _parse_risk(d.get("risk", {}))
    a = _obj(
        d.get("analysis", {}),
        "analysis",
        optional=("periods_per_year", "risk_free", "benchmark", "lags", "unsmooth_order"),
    )
    study = None
    if d.get("study") is not None:
        study = _obj(d["study"], "study", ("name",), ("path", "hypothesis"))
        for key, v in study.items():
            _str(v, f"study.{key}")
    return FundSpec(
        raw=d,
        title=_str(d.get("title", "Simulated fund"), "title"),
        seed=_int(d.get("seed", 0), "seed", 0, 2**63 - 1),
        source=source,
        universe=params,
        pods=pods,
        allocation=alloc,
        ladder=ladder,
        vol_target=vol,
        platform_costs=costs,
        terms=fund["terms"],
        method=fund["method"],
        convention=fund["convention"],
        initial_price=fund["initial_price"],
        dealing=fund["dealing"],
        fund_gate=fund["fund_gate"],
        investor_gate=fund["investor_gate"],
        lockup=fund["lockup"],
        notice_days=fund["notice_days"],
        expenses=fund["expenses"],
        crystallise_at_end=fund["crystallise_at_end"],
        investors=fund["investors"],
        risk=risk,
        limits=limits,
        periods_per_year=(
            None
            if a.get("periods_per_year") is None
            else _int(a["periods_per_year"], "analysis.periods_per_year", 1, 1_000_000)
        ),
        risk_free=_num(a.get("risk_free", 0.0), "analysis.risk_free", -0.5, 1.0),
        benchmark=None
        if a.get("benchmark") is None
        else _str(a["benchmark"], "analysis.benchmark"),
        lags=None if a.get("lags") is None else _int(a["lags"], "analysis.lags", 0, 1000),
        unsmooth_order=_int(a.get("unsmooth_order", 2), "analysis.unsmooth_order", 1, 4),
        study=study,
    )


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------


# Ledger kinds of the backtest engine that are carry or financing cash flows.
_CARRY_KINDS = ("funding", "cash_interest", "margin_interest", "borrow_fee")


@dataclass(frozen=True)
class CarryLine:
    """One carry or financing component of a pod and whether the pod's P&L contains it.

    ``status`` is ``booked`` (a cash flow posted by the backtest engine; ``amount`` is the
    signed total of the pod ledger, pod currency), ``in_price`` (earned inside the price series,
    no separate posting), ``not_booked`` (a real cash flow the simulation leaves out) or
    ``not_modelled``.  ``hypothetical`` is set only for unbooked collateral interest when
    ``analysis.risk_free > 0``: the first-order interest the pod's positive cash would have
    earned at that rate (calendar days / 365, no compounding, no change in sizing).  It is a
    disclosure: it is never added to the pod, platform or fund NAV.
    """

    component: str
    status: str
    symbols: tuple[str, ...]
    amount: Decimal | None
    note: str
    hypothetical: Decimal | None = None


@dataclass(frozen=True)
class PodRun:
    """One pod: its backtest, its returns on the fund timeline and its recorded trial.

    ``returns[k]`` is the pod's compounded return over ``(timeline[k], timeline[k + 1]]`` per
    unit of capital (0.0 where the pod had no observation).  ``summary`` is
    :func:`vietquant.analytics.performance_summary` of the pod's own equity curve.  ``carry``
    is the pod's carry scope (:class:`CarryLine`).
    """

    name: str
    strategy: str
    params: dict[str, Any]
    symbols: tuple[str, ...]
    capital: float
    result: BacktestResult
    returns: tuple[float, ...]
    summary: dict[str, float | int | None]
    trial_id: str | None = None
    carry: tuple[CarryLine, ...] = ()


@dataclass(frozen=True)
class RiskSnapshot:
    """Risk of the final netted book (``None`` fields = not computable, see ``notes``).

    ``weights`` are signed fractions of NAV per symbol; ``stress`` holds
    :class:`~vietquant.fund.risk.StressReport` objects of asset-level shocks.
    """

    as_of: date
    nav: float
    weights: dict[str, float]
    book: _risk.PositionBook | None
    exposures: _risk.ExposureReport | None
    var: _risk.RiskMeasure | None
    stress: tuple[_risk.StressReport, ...]
    liquidity: _risk.LiquidityProfile | None
    limits: _risk.BreachReport | None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FundSimulation:
    """Everything one :func:`run_fund` produced (all series aligned on ``dates``).

    ``net_returns[k]`` is the pooled time-weighted net NAV return over ``(dates[k-1], dates[k]]``
    (``None`` before the first subscription has dealt).  ``firm_returns`` has
    ``len(dates) - 1`` entries (periods 1..T-1).  ``benchmark_returns`` is aligned to
    ``firm_returns``.  ``analytics`` is a JSON-safe dict (see :mod:`vietquant.fund.report`).
    ``warnings`` has one line per distinct text, the pods it applies to first
    (``"pod_a, pod_b: text"``).
    """

    spec: FundSpec
    title: str
    seed: int
    timeline: tuple[int, ...]
    dates: tuple[date, ...]
    symbols: tuple[str, ...]
    pods: tuple[PodRun, ...]
    platform: PlatformResult
    firm_returns: tuple[float, ...]
    admin: _admin.FundRun
    net_returns: tuple[float | None, ...]
    benchmark_returns: tuple[float, ...] | None
    risk: RiskSnapshot
    analytics: dict[str, Any]
    periods_per_year: int
    study_name: str | None = None
    trial_ids: tuple[str, ...] = ()
    n_trials: int | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def report(self) -> FundReport:
        """The :class:`~vietquant.fund.report.FundReport` of this run."""
        from vietquant.fund.report import FundReport

        return FundReport.from_run(self)


# --------------------------------------------------------------------------------------------
# Pod backtests
# --------------------------------------------------------------------------------------------


def _carry_mapping(universe: GlobalUniverse, symbols: Sequence[str]) -> dict[str, Any]:
    """Dated carry per symbol for the ``carry`` strategy (``"universe"`` params)."""
    stamps = [from_ns(t).date().isoformat() for t in universe.timestamps]
    out: dict[str, dict[str, float]] = {}
    for s in symbols:
        if s in universe.carry:
            series = universe.carry[s]
            sign = 1.0
        elif s in universe.funding:
            series, sign = universe.funding[s], -365.0
        else:
            continue
        dated = {d: sign * v for d, v in zip(stamps, series, strict=True) if v is not None}
        if dated:
            out[s] = dated
    if not out:
        raise FundConfigError("carry: 'universe' found no carry or funding series for the symbols")
    return out


def _subset(universe: GlobalUniverse, data: Any, symbols: Sequence[str]) -> Any:
    from vietquant.data.bars import MarketData

    return MarketData({s: list(data.rows(s)) for s in symbols})


def _pod_config(pod: PodSpec, universe: GlobalUniverse) -> BacktestConfig:
    from vietquant.backtest.financing import Financing
    from vietquant.backtest.spec import _cost_model

    fields: dict[str, Any] = {
        "initial_cash": Decimal(repr(pod.capital))
        if pod.capital % 1
        else Decimal(int(pod.capital)),
        "max_leverage": pod.max_leverage,
        "markets": {s: universe.markets[s] for s in pod.symbols},
        "futures": FuturesConfig(),
        "cost": _cost_model(pod.costs),
    }
    financing: dict[str, Any] = {}
    perps = {s: sch for s, sch in funding_schedules(universe).items() if s in pod.symbols}
    if perps:
        financing["funding"] = perps
    if "cash_apr" in pod.financing:
        financing["cash_apr"] = pod.financing["cash_apr"]
    if "margin_apr" in pod.financing:
        financing["margin_apr"] = pod.financing["margin_apr"]
    if "borrow_apr" in pod.financing:
        # securities only: a short future, perp or FX position borrows nothing
        rate = pod.financing["borrow_apr"]
        financing["borrow"] = {
            s: rate
            for s in pod.symbols
            if universe.instruments[s].asset_class in (AssetClass.ETF, AssetClass.EQUITY)
        }
    if financing:
        fields["financing"] = Financing(**financing)
    return BacktestConfig(**fields)


def _carry_scope(
    pod: PodSpec, universe: GlobalUniverse, result: BacktestResult, risk_free: float
) -> tuple[CarryLine, ...]:
    """What carry and financing the pod's P&L contains (see :class:`CarryLine`)."""
    booked: dict[str, Decimal] = {}
    for e in result.ledger:
        if e.kind in _CARRY_KINDS:
            booked[e.kind] = booked.get(e.kind, Decimal(0)) + e.amount
    by_class: dict[AssetClass, list[str]] = {}
    for s in pod.symbols:
        by_class.setdefault(universe.instruments[s].asset_class, []).append(s)
    lines: list[CarryLine] = []

    def add(
        component: str,
        status: str,
        symbols: Sequence[str],
        note: str,
        amount: Decimal | None = None,
        hypothetical: Decimal | None = None,
    ) -> None:
        lines.append(CarryLine(component, status, tuple(symbols), amount, note, hypothetical))

    perps = by_class.get(AssetClass.PERPETUAL, [])
    funded = [s for s in perps if s in universe.funding]
    if funded:
        add("perp_funding", "booked", funded,
            "funding rate x mark notional, three settlements a day",
            amount=booked.get("funding", Decimal(0)))  # fmt: skip
    if len(funded) < len(perps):
        add("perp_funding", "not_booked", [s for s in perps if s not in universe.funding],
            "the universe has no funding series for these perps")  # fmt: skip
    futures = by_class.get(AssetClass.FUTURE, [])
    if futures:
        add("futures_carry", "in_price", futures,
            "the continuous futures price earns the basis; no separate posting")  # fmt: skip
        add("futures_roll", "not_modelled", futures,
            "continuous series: no roll trades, roll costs or calendar-spread risk")  # fmt: skip
    fx = by_class.get(AssetClass.FX, [])
    if fx:
        add("fx_rollover", "not_booked", fx,
            "spot rollover (interest differential) is not posted; the universe carry panel is "
            "a signal only")  # fmt: skip
    shortable = [*by_class.get(AssetClass.ETF, []), *by_class.get(AssetClass.EQUITY, [])]
    if shortable and "borrow_apr" in pod.financing:
        add("short_borrow", "booked", shortable,
            f"borrow fee {pod.financing['borrow_apr']} a year on short market value",
            amount=booked.get("borrow_fee", Decimal(0)))  # fmt: skip
    elif shortable:
        add("short_borrow", "not_booked", shortable,
            "short positions pay no borrow fee (set financing.borrow_apr)")  # fmt: skip
    if "margin_apr" in pod.financing:
        add("margin_loan", "booked", pod.symbols,
            f"negative cash pays {pod.financing['margin_apr']} a year",
            amount=booked.get("margin_interest", Decimal(0)))  # fmt: skip
    elif min(result.cash) < 0:
        borrowed = sum(1 for c in result.cash if c < 0)
        add("margin_loan", "not_booked", pod.symbols,
            f"cash was negative on {borrowed} of {len(result.cash)} bars (largest loan "
            f"{-min(result.cash):,.0f}) and the loan paid no interest (set "
            "financing.margin_apr)")  # fmt: skip
    if "cash_apr" in pod.financing:
        add("collateral_interest", "booked", pod.symbols,
            f"positive cash earns {pod.financing['cash_apr']} a year",
            amount=booked.get("cash_interest", Decimal(0)))  # fmt: skip
        return tuple(lines)
    hypothetical = None
    if risk_free > 0:
        rate = Decimal(repr(risk_free))
        stamps, cash = result.timestamps, result.cash
        hypothetical = Decimal(0)
        for k in range(1, len(stamps)):
            days = (from_ns(stamps[k]).date() - from_ns(stamps[k - 1]).date()).days
            if days > 0 and cash[k - 1] > 0:
                hypothetical += cash[k - 1] * rate * days / 365
    add("collateral_interest", "not_booked", pod.symbols,
        "cash and margin collateral earn 0% (set financing.cash_apr)",
        hypothetical=hypothetical)  # fmt: skip
    return tuple(lines)


def _to_timeline(result: BacktestResult, timeline: Sequence[int]) -> tuple[float, ...]:
    rets: list[float | None] = [None, *result.returns()]
    aligned = compound_to_timeline(result.timestamps, rets, timeline)
    return tuple(0.0 if r is None else r for r in aligned[1:])


def _weekday(ts_ns: int) -> bool:
    return from_ns(ts_ns).weekday() < 5


# --------------------------------------------------------------------------------------------
# Administrator
# --------------------------------------------------------------------------------------------


def _dealing_dates(kind: str | tuple[date, ...], dates: Sequence[date]) -> str | set[date]:
    if isinstance(kind, tuple):
        return set(kind)
    if kind == "daily":
        return "daily"
    out = {dates[0]}
    for a, b in zip(dates, dates[1:], strict=False):
        if (a.year, a.month) != (b.year, b.month) and (kind == "monthly" or a.month % 3 == 0):
            out.add(a)
    return out


def _net_returns(points: Sequence[_admin.NavPoint]) -> list[float | None]:
    out: list[float | None] = [None]
    for prev, cur in zip(points, points[1:], strict=False):
        out.append(
            float(cur.dealing_nav / prev.nav - 1) if prev.nav > 0 and cur.dealing_nav >= 0 else None
        )
    return out


# --------------------------------------------------------------------------------------------
# Risk
# --------------------------------------------------------------------------------------------

_DEFAULT_STRESS: dict[str, dict[str, float]] = {
    "equity_crash": {
        "equity_index": -0.20, "rates": 0.04, "energy": -0.15, "metals": 0.03,
        "agriculture": -0.05, "crypto": -0.40,
    },
    "rates_shock": {
        "rates": -0.05, "equity_index": -0.08, "metals": -0.04, "crypto": -0.10,
    },
    "usd_rally": {"fx": -0.08, "metals": -0.06, "energy": -0.05, "crypto": -0.15},
}  # fmt: skip


def _closes_on(data: Any, symbol: str, timeline: Sequence[int]) -> list[float | None]:
    ts, closes = data.series(symbol, "close")
    out: list[float | None] = []
    j, last = 0, None
    for t in timeline:
        while j < len(ts) and ts[j] <= t:
            last = float(closes[j])
            j += 1
        out.append(last)
    return out


def _returns_of(prices: Sequence[float | None]) -> list[float | None]:
    out: list[float | None] = [None]
    for a, b in zip(prices, prices[1:], strict=False):
        out.append(None if a is None or b is None or a <= 0 else b / a - 1.0)
    return out


def _beta(y: Sequence[float | None], x: Sequence[float | None]) -> float:
    pairs = [(a, b) for a, b in zip(y, x, strict=True) if a is not None and b is not None]
    if len(pairs) < 10:
        return 0.0
    mx = math.fsum(b for _, b in pairs) / len(pairs)
    my = math.fsum(a for a, _ in pairs) / len(pairs)
    var = math.fsum((b - mx) ** 2 for _, b in pairs)
    if var <= 0.0:
        return 0.0
    return math.fsum((a - my) * (b - mx) for a, b in pairs) / var


def _risk_snapshot(
    fs: FundSpec,
    universe: GlobalUniverse,
    data: Any,
    pods: Sequence[PodRun],
    platform: PlatformResult,
    timeline: Sequence[int],
    dates: Sequence[date],
    admin: _admin.FundRun,
    bench_prices: Sequence[float | None] | None,
) -> RiskSnapshot:
    notes: list[str] = []
    equity = platform.total_capital + math.fsum(platform.firm_net_pnl)
    final = admin.points[-1]
    nav = float(final.nav) if final.nav > 0 else equity
    if equity <= 0:
        notes.append("platform equity is not positive; no book")
        return RiskSnapshot(dates[-1], nav, {}, None, None, None, (), None, None, tuple(notes))
    weights: dict[str, float] = {}
    for pod in pods:
        cap = platform.capital[pod.name][-1]
        held = pod.result.weights[-1] if pod.result.weights else {}
        for sym, w in held.items():
            weights[sym] = weights.get(sym, 0.0) + cap * float(w) / equity
    weights = {s: w for s, w in sorted(weights.items()) if abs(w) > 1e-12}
    if not weights:
        notes.append("the final book is flat")
        return RiskSnapshot(dates[-1], nav, {}, None, None, None, (), None, None, tuple(notes))
    bench_r = None if bench_prices is None else _returns_of(bench_prices)
    if bench_r is None:
        notes.append("no benchmark: position betas are 0")
    positions: list[_risk.Position] = []
    panel: dict[str, list[float | None]] = {}
    for sym, w in weights.items():
        inst = universe.instruments[sym]
        prices = _closes_on(data, sym, timeline)
        price = prices[-1]
        if price is None or price <= 0:
            raise FundConfigError(f"no final price for {sym!r}")
        volumes = [float(v) for v in data.series(sym, "volume")[1][-20:]]
        ann = 365.0 if sym in _universe.PERPS else 252.0
        positions.append(
            _risk.Position(
                sym,
                price,
                weight=w,
                multiplier=float(inst.multiplier),
                asset_class=inst.asset_class.value,
                sector=_universe.member(sym).sector,
                beta=0.0 if bench_r is None else _beta(_returns_of(prices), bench_r),
                adv=max(math.fsum(volumes) / len(volumes), 1e-9),
                daily_vol=universe.vol_targets[sym] / math.sqrt(ann),
            )
        )
        panel[sym] = _returns_of(prices)[-fs.risk["window"] :]
    book = _risk.PositionBook(tuple(positions), nav)
    exposures = _risk.exposure_report(book)
    var = None
    try:
        var = _risk.value_at_risk(
            book,
            panel,
            method=fs.risk["method"],
            level=fs.risk["level"],
            horizon=fs.risk["horizon"],
            ewma_lambda=fs.risk["ewma_lambda"],
        )
    except ValueError as exc:
        notes.append(f"VaR not computed: {exc}")
    sectors = {p.symbol: p.sector for p in positions}
    scenarios = fs.risk["stress"] if fs.risk["stress"] is not None else _DEFAULT_STRESS
    stress = []
    for name, shocks in scenarios.items():
        per_symbol = {
            s: shocks.get(s, shocks.get(sectors[s], 0.0)) for s in weights
        }  # symbol overrides sector
        rep = _risk.apply_asset_shocks(book, per_symbol)
        stress.append(_risk.StressReport(name, rep.pnl, rep.pnl_amount, rep.asset_returns, {}, ()))
    liquidity = _risk.liquidity_profile(
        book, participation=fs.risk["participation"], impact_y=fs.risk["impact_y"]
    )
    breaches = None
    if fs.limits:
        history = _index(
            [r for r in _pooled_active(admin)[1] if r is not None]
        )  # net NAV index: subscriptions and redemptions are not performance
        betas = None
        if bench_r is not None:
            net = _pooled_active(admin)[1]
            betas = {"benchmark": _beta(net, bench_r)} if net else None
        breaches = _risk.evaluate_limits(
            fs.limits,
            book,
            var=var,
            factor_betas=betas,
            liquidity=liquidity,
            nav_history=history,
        )
    return RiskSnapshot(
        dates[-1],
        nav,
        weights,
        book,
        exposures,
        var,
        tuple(stress),
        liquidity,
        breaches,
        tuple(notes),
    )


def _pooled_active(admin: _admin.FundRun) -> tuple[int, list[float | None]]:
    """Index of the first date with positive post-transaction NAV and aligned net returns."""
    rets = _net_returns(admin.points)
    start = next((i for i, p in enumerate(admin.points) if p.nav > 0), len(admin.points) - 1)
    full: list[float | None] = [r if i > start else None for i, r in enumerate(rets)]
    return start, full


# --------------------------------------------------------------------------------------------
# Analytics
# --------------------------------------------------------------------------------------------


def _index(returns: Sequence[float]) -> list[float]:
    level, out = 1.0, [1.0]
    for r in returns:
        level *= 1.0 + r
        out.append(level)
    return out


def _clean(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


def _analytics(
    fs: FundSpec,
    timeline: Sequence[int],
    dates: Sequence[date],
    admin: _admin.FundRun,
    platform: PlatformResult,
    net: Sequence[float | None],
    start: int,
    bench: Sequence[float] | None,
    ppy: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    active = [float(r) for r in net[start + 1 :] if r is not None]
    stamps = list(timeline[start:])
    if len(stamps) == len(active) + 1 and len(active) >= 2:
        net_index = _index(active)
        bench_index = None if bench is None else _index(list(bench[start:]))
        out["net"] = _clean(
            performance_summary(
                stamps,
                net_index,
                bench_index,
                periods_per_year=ppy,
                risk_free=fs.risk_free,
                extended=True,
            )
        )
        firm_index = _index(platform.firm_returns[start:])
        out["firm"] = _clean(
            performance_summary(stamps, firm_index, periods_per_year=ppy, risk_free=fs.risk_free)
        )
        if bench_index is not None:
            out["benchmark"] = _clean(
                performance_summary(
                    stamps, bench_index, periods_per_year=ppy, risk_free=fs.risk_free
                )
            )
        out["cdar_95"] = cdar(active, 0.95, include_start=True)
    else:
        out["net"] = None
        out["firm"] = None
    rows = (
        monthly_return_table(
            [dates[i] for i in range(start + 1, len(dates)) if net[i] is not None],
            [r for r in net[start + 1 :] if r is not None],
        )
        if active
        else []
    )
    out["monthly"] = [
        {"year": r.year, "months": list(r.months), "year_total": r.year_total} for r in rows
    ]
    monthly = [m for r in rows for m in r.months if m is not None]
    out["smoothing"] = _smoothing(monthly, fs.unsmooth_order, fs.risk_free)
    out["hac"] = None
    if bench is not None and len(active) >= 12:
        r = alpha_beta_hac(
            active,
            [float(b) for b in bench[start:]][: len(active)],
            lags=fs.lags if fs.lags is not None else newey_west_lag(len(active)),
            risk_free=fs.risk_free / ppy,
        )
        out["hac"] = _clean(
            {
                "alpha_annual": r.coef("alpha") * ppy,
                "alpha_t": r.t_stats[0],
                "alpha_p": r.p_values[0],
                "beta": r.coef("beta"),
                "beta_t": r.t("beta"),
                "lags": r.lags,
                "n_obs": r.n_obs,
                "r_squared": r.r_squared,
            }
        )
    return out


def _smoothing(
    monthly: Sequence[float], order: int, risk_free: float = 0.0
) -> dict[str, Any] | None:
    """Monthly-return quality: Sharpe ratios are of monthly net returns in excess of
    ``risk_free / 12`` and annualised by sqrt(12), so they differ from the daily-based Sharpe."""
    n = len(monthly)
    out: dict[str, Any] = {"n_months": n, "risk_free": risk_free}
    if n >= 3:
        excess = [x - risk_free / 12.0 for x in monthly]
        mean = math.fsum(excess) / n
        sd = math.sqrt(math.fsum((x - mean) ** 2 for x in excess) / (n - 1))
        out["observed_sharpe"] = None if sd <= 0 else mean / sd * math.sqrt(12.0)
    else:
        out["observed_sharpe"] = None
    out.update(smoothing_index=None, adjusted_sharpe=None, thetas=None, lo_sharpe=None, note="")
    if n < 24:
        out["note"] = "fewer than 24 monthly observations: smoothing fit skipped"
    else:
        try:
            fit = fit_glo(monthly, order)
            xi = fit.smoothing_index
            out["smoothing_index"] = xi
            out["thetas"] = list(fit.thetas)
            if out["observed_sharpe"] is not None:
                out["adjusted_sharpe"] = smoothing_adjusted_sharpe(out["observed_sharpe"], xi)
        except (ValueError, ArithmeticError) as exc:
            out["note"] = f"smoothing fit failed: {exc}"
    if n > 12:
        try:
            lo = lo_sharpe(monthly, 12, risk_free / 12.0)
            out["lo_sharpe"] = {"annualised": lo.annualised, "naive": lo.naive, "eta": lo.eta}
        except (ValueError, ArithmeticError):
            pass
    return _clean(out)


# --------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------


def run_fund(
    spec: object,
    base_dir: Path | None = None,
    *,
    study: Any = None,
    study_source: str = "user",
    seed: int | None = None,
) -> FundSimulation:
    """Run the fund described by ``spec`` (a decoded JSON object or a parsed :class:`FundSpec`).

    ``base_dir`` resolves relative ``*_file`` strategy parameters.  ``study`` (a
    :class:`~vietquant.research.study.Study`) or the spec's ``study`` block records every pod
    backtest as a counted trial (``study_source`` labels the trials) carrying the
    :func:`vietquant.experiments.fingerprint` of the universe bars the fund saw; a sealed lockbox
    hides its bars from the run.  ``seed`` overrides the spec seed.  Deterministic per seed: the
    universe and every pod are seeded, and nothing reads the clock.  Raises
    :class:`FundConfigError`.
    """
    fs = spec if isinstance(spec, FundSpec) else parse_fund_spec(spec)
    seed = fs.seed if seed is None else seed
    if fs.study is not None:
        if study is not None:
            raise FundConfigError("pass the study as an argument or as spec 'study', not both")
        from vietquant.research.study import Study

        study = Study.from_config(fs.study, base_dir)

    src = sources.get(fs.source)
    try:
        universe = src.build(fs.universe, seed)
    except FundConfigError:
        raise
    except ValueError as exc:
        raise FundConfigError(f"universe.{fs.source}: {exc}") from None
    data = universe.data
    if study is not None and study.sealed_start_ns is not None:
        data = study.research_view(data)
    data_print = None
    if study is not None:
        from vietquant.experiments import fingerprint

        data_print = fingerprint(data)  # the universe after the research view, once per run
    have = set(data.symbols)
    for i, pod in enumerate(fs.pods):
        unknown = [s for s in pod.symbols if s not in have]
        if unknown:
            raise FundConfigError(
                f"pods[{i}].symbols {unknown} are not in the universe {sorted(have)}"
            )
    if fs.benchmark is not None and fs.benchmark not in have:
        raise FundConfigError(f"analysis.benchmark {fs.benchmark!r} is not in the universe")

    # ---- pod backtests
    pod_results: list[tuple[PodSpec, BacktestResult, str | None, int]] = []
    trial_ids: list[str] = []
    for i, pod in enumerate(fs.pods):
        params = _resolve_params(pod, universe, base_dir, f"pods[{i}].strategy.params")
        sub = _subset(universe, data, pod.symbols)
        config = _pod_config(pod, universe)
        try:
            strategy = build_strategy(pod.strategy, params)
        except ValueError as exc:
            raise FundConfigError(f"pods[{i}].strategy: {exc}") from None
        try:
            result = run_backtest(
                sub, {s: universe.instruments[s] for s in pod.symbols}, strategy, config
            )
        except (ValueError, TypeError, ArithmeticError) as exc:
            raise FundConfigError(f"pods[{i}] ({pod.name}): backtest failed: {exc}") from None
        # Each pod is recorded on its own grid before weekend returns are compounded
        # onto the firm's valuation dates. Never compare those grids as one study.
        pod_ppy = fs.periods_per_year or infer_periods_per_year(result.timestamps)
        trial_id = None
        if study is not None:
            trial = study.record_backtest(
                result,
                risk_free=fs.risk_free,
                periods_per_year=pod_ppy,
                config={
                    "fund": fs.title,
                    "seed": seed,
                    "universe": {fs.source: fs.universe},
                    "pod": {
                        "name": pod.name,
                        "symbols": list(pod.symbols),
                        "capital": pod.capital,
                        "costs": pod.costs,
                        "max_leverage": str(pod.max_leverage),
                        **(
                            {"financing": {k: str(v) for k, v in pod.financing.items()}}
                            if pod.financing
                            else {}
                        ),
                    },
                    "strategy": {"name": pod.strategy, "params": pod.params},
                },
                source=study_source,
                label=f"{fs.title} / {pod.name}: {pod.strategy}",
                data_fingerprint=data_print,
            )
            trial_id = str(trial.id)
            trial_ids.append(trial_id)
        pod_results.append((pod, result, trial_id, pod_ppy))

    # ---- fund timeline
    stamps = sorted({t for _, r, _, _ in pod_results for t in r.timestamps})
    weekday_only = any(s not in _universe.PERPS for pod in fs.pods for s in pod.symbols)
    timeline = [t for t in stamps if _weekday(t)] if weekday_only else stamps
    if len(timeline) < 3:
        raise FundConfigError("the pods share fewer than 3 valuation dates")
    dates = tuple(from_ns(t).date() for t in timeline)
    ppy = fs.periods_per_year or (252 if weekday_only else 365)
    pods: list[PodRun] = []
    for pod, result, trial_id, pod_ppy in pod_results:
        eq = [float(v) for v in result.equity]
        pods.append(
            PodRun(
                pod.name,
                pod.strategy,
                pod.params,
                pod.symbols,
                pod.capital,
                result,
                _to_timeline(result, timeline),
                _clean(
                    {
                        **performance_summary(
                            result.timestamps, eq, periods_per_year=pod_ppy, risk_free=fs.risk_free
                        ),
                        "periods_per_year": pod_ppy,
                        "risk_free": fs.risk_free,
                    }
                ),
                trial_id,
                _carry_scope(pod, universe, result, fs.risk_free),
            )
        )

    # ---- platform
    platform_pods = [
        Pod(
            p.name,
            p.returns,
            p.capital,
            spec_pod.risk_budget,
            timestamps=tuple(timeline[1:]),
        )
        for p, spec_pod in zip(pods, fs.pods, strict=True)
    ]
    try:
        platform = simulate_platform(
            platform_pods,
            allocation=fs.allocation,
            ladder=fs.ladder,
            vol_target=fs.vol_target,
            costs=fs.platform_costs,
            periods_per_year=ppy,
        )
    except ValueError as exc:
        raise FundConfigError(f"platform: {exc}") from None
    firm = tuple(platform.firm_returns)

    # ---- administrator
    try:
        administrator = _admin.FundAdministrator(
            fs.terms,
            fs.method,
            convention=fs.convention,
            initial_price=fs.initial_price,
            dealing=_dealing_dates(fs.dealing, dates),  # type: ignore[arg-type]
            fund_gate=fs.fund_gate,
            investor_gate_fraction=fs.investor_gate,
            lockup=fs.lockup,
            notice_days=fs.notice_days,
            pass_through=fs.expenses,
            crystallise_at_end=fs.crystallise_at_end,
        )
        admin_run = administrator.run(
            list(dates),
            returns=[0.0, *firm],
            orders=[o for inv in fs.investors for o in inv.orders],
        )
    except ValueError as exc:
        raise FundConfigError(f"fund: {exc}") from None
    start, net = _pooled_active(admin_run)

    # ---- benchmark, analytics, risk
    bench_prices = None if fs.benchmark is None else _closes_on(data, fs.benchmark, timeline)
    bench = None
    if bench_prices is not None:
        bench = tuple(0.0 if r is None else r for r in _returns_of(bench_prices)[1:])
    analytics = _analytics(fs, timeline, dates, admin_run, platform, net, start, bench, ppy)
    snapshot = _risk_snapshot(
        fs, universe, data, pods, platform, timeline, dates, admin_run, bench_prices
    )
    pods_of: dict[str, list[str]] = {}  # warning text -> the pods it applies to, in pod order
    for p in pods:
        texts = list(p.result.warnings)
        for c in p.carry:
            if c.component == "margin_loan" and c.status == "not_booked":
                texts.append(
                    f"margin loan not charged: {c.note}; the pod's returns and the fund NAV are "
                    "overstated by the missing interest"
                )
            elif c.component == "fx_rollover":
                held = sorted({f.symbol for f in p.result.fills}.intersection(c.symbols))
                if held:
                    texts.append(
                        f"trades FX spot ({', '.join(held)}) but no rollover is booked: the "
                        "interest differential earned or paid on the position is missing from "
                        "the pod's P&L and the fund NAV"
                    )
        for text in texts:
            names = pods_of.setdefault(text, [])
            if p.name not in names:
                names.append(p.name)
    # one line per text, the pods first: "pod_a, pod_b: text"
    warnings = [f"{', '.join(names)}: {text}" for text, names in pods_of.items()]
    unfunded = [
        p.name
        for p in pods
        if any(c.component == "collateral_interest" and c.status == "not_booked" for c in p.carry)
    ]
    if fs.risk_free > 0 and unfunded:
        warnings.append(
            f"{', '.join(unfunded)}: book no collateral interest, but analysis.risk_free "
            f"{fs.risk_free:g} is deducted in Sharpe and alpha, so their excess return is "
            "understated; the hypothetical interest in each pod's carry scope is not added to NAV "
            "(set pods[].financing.cash_apr to book it)"
        )
    return FundSimulation(
        spec=fs,
        title=fs.title,
        seed=seed,
        timeline=tuple(timeline),
        dates=dates,
        symbols=tuple(sorted({s for p in fs.pods for s in p.symbols})),
        pods=tuple(pods),
        platform=platform,
        firm_returns=firm,
        admin=admin_run,
        net_returns=tuple(net),
        benchmark_returns=bench,
        risk=snapshot,
        analytics=analytics,
        periods_per_year=ppy,
        study_name=None if study is None else study.name,
        trial_ids=tuple(trial_ids),
        n_trials=None if study is None else study.n_trials,
        warnings=tuple(warnings),
    )


def _resolve_params(
    pod: PodSpec, universe: GlobalUniverse, base_dir: Path | None, path: str
) -> dict[str, Any]:
    from vietquant.core.spec import resolve_file_params

    params = dict(pod.params)
    if params.get("carry") == "universe":
        params["carry"] = _carry_mapping(universe, pod.symbols)
    return resolve_file_params(params, base_dir)


# --------------------------------------------------------------------------------------------
# Bundled demo
# --------------------------------------------------------------------------------------------

#: The example fund of ``vietquant fund demo`` (kept equal to examples/fund/global_multistrat.json
#: by a test): four pods on the synthetic global universe, Millennium-style ladder, 2/20 with
#: HWM, series accounting, three investors and one gated redemption.
DEMO_SPEC: dict[str, Any] = {
    "title": "Global multi-strategy fund (simulation)",
    "seed": 7,
    "universe": {
        "synthetic_global": {
            "start": "2022-01-03",
            "periods": 1000,
            "symbols": [
                "ES",
                "NQ",
                "ZN",
                "ZB",
                "CL",
                "GC",
                "6E",
                "6J",
                "6B",
                "6A",
                "BTCUSDT",
                "ETHUSDT",
            ],
            "base_volume": 8000,
        }
    },
    "pods": [
        {
            "name": "tsmom_futures",
            "strategy": {
                "name": "tsmom",
                "params": {
                    "lookback": 126,
                    "vol_target": 0.1,
                    "max_leverage": 4,
                    "rebalance_every": 21,
                },
            },
            "symbols": ["ES", "NQ", "ZN", "ZB", "CL", "GC", "6E"],
            "capital": 25000000,
            "costs": {"commission_bps": "0.5"},
        },
        {
            "name": "carry_fx_futures",
            "strategy": {
                "name": "carry",
                "params": {
                    "carry": "universe",
                    "mode": "rank",
                    "gross": 1.5,
                    "rebalance_every": 21,
                },
            },
            "symbols": ["6E", "6J", "6B", "6A", "CL", "ZN", "GC"],
            "capital": 25000000,
            "costs": {"commission_bps": "0.5"},
        },
        {
            "name": "trend_following",
            "strategy": {
                "name": "trend_following",
                "params": {"lookbacks": [21, 63, 126], "vol_target": 0.1, "max_leverage": 4},
            },
            "symbols": ["ES", "NQ", "ZN", "ZB", "CL", "GC"],
            "capital": 25000000,
            "costs": {"commission_bps": "0.5"},
        },
        {
            "name": "crypto_risk_parity",
            "strategy": {
                "name": "risk_parity_vol_target",
                "params": {
                    "window": 63,
                    "method": "inverse_vol",
                    "target_vol": 0.15,
                    "max_leverage": 2,
                    "periods_per_year": 365,
                    "rebalance_every": 7,
                },
            },
            "symbols": ["BTCUSDT", "ETHUSDT"],
            "capital": 25000000,
            "costs": {"commission_bps": "4"},
        },
    ],
    "platform": {
        "allocation": {"kind": "inverse_vol", "window": 60, "min_obs": 20, "max_weight": 0.4},
        "ladder": "millennium",
        "vol_target": {"target": 0.1, "window": 60, "min_obs": 20, "max_leverage": 3},
        "costs": {"payout_rate": 0.15, "payout_period": 252, "pass_through_bps": 100},
    },
    "fund": {
        "terms": {
            "management_rate": "0.02",
            "performance_rate": "0.20",
            "high_water_mark": True,
            "crystallisation": "annual",
            "day_count": "ACT/365",
        },
        "method": "series",
        "initial_price": 100,
        "dealing": "quarterly",
        "fund_gate": "0.15",
        "notice_days": 45,
        "expenses": {"administration": 1000000, "audit_and_legal": 500000},
        "investors": [
            {
                "name": "Alpha Pension",
                "orders": [{"date": "2022-06-30", "kind": "subscribe", "amount": 1000000000}],
            },
            {
                "name": "Beta Endowment",
                "orders": [
                    {"date": "2022-09-30", "kind": "subscribe", "amount": 500000000},
                    {"date": "2023-11-15", "kind": "redeem", "fraction": 0.8},
                ],
            },
            {
                "name": "Gamma Family Office",
                "orders": [{"date": "2023-03-31", "kind": "subscribe", "amount": 750000000}],
            },
        ],
    },
    "risk": {
        "level": 0.99,
        "method": "historical",
        "window": 250,
        "participation": 0.2,
        "limits": [
            {"name": "gross leverage", "kind": "gross", "bound": 12},
            {"name": "net leverage", "kind": "net", "bound": 4},
            {"name": "99% one-day VaR", "kind": "var", "bound": 0.08},
            {
                "name": "liquidity in 5 days",
                "kind": "liquidity",
                "bound": 0.9,
                "direction": "min",
                "horizon_days": 5,
            },
            {"name": "fund drawdown", "kind": "drawdown", "bound": 0.2},
        ],
    },
    "analysis": {"benchmark": "ES", "risk_free": 0.03},
}


def demo_spec() -> dict[str, Any]:
    """A deep copy of :data:`DEMO_SPEC` (safe to edit)."""
    return copy.deepcopy(DEMO_SPEC)
