"""Run settings of the bar backtest engine (:class:`BacktestConfig`)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Any

from vietquant.backtest.account import ForeignAccount
from vietquant.backtest.boards import (
    Boards,
    check_faults,
)
from vietquant.backtest.detail import IntrabarData
from vietquant.backtest.execution import (
    CostModel,
    NoSlippage,
    SlippageModel,
    TouchFill,
)
from vietquant.backtest.financing import CashSettlement, Financing
from vietquant.backtest.futures_lifecycle import FuturesConfig
from vietquant.backtest.margin import (
    MarginPolicy,
)
from vietquant.backtest.orders import (
    BarPolicy,
)
from vietquant.data.corporate import (
    RIGHTS_POLICIES,
    CorporateAction,
)
from vietquant.data.universe import Universe
from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import Rulebook
from vietquant.markets.vn_status import StatusTimeline

_ZERO = Decimal(0)


@dataclass(frozen=True, slots=True)
class BacktestConfig:
    """Run settings.  The account-realism options (``financing``, ``cash_settlement``,
    ``margin``, ``cash_flows``, ``initial_positions``, ``futures``, ``foreign``, ``statuses``,
    ``rights_policy``) are all opt-in; with their defaults a run is exactly the plain engine."""

    initial_cash: Decimal = Decimal(100_000)
    base_currency: str = "USD"
    cost: CostModel | None = None
    slippage: SlippageModel = field(default_factory=NoSlippage)
    max_participation: Decimal | None = None
    benchmark: str | None = None
    max_leverage: Decimal = Decimal(1)
    allow_short: bool = True
    markets: Mapping[str, MarketRules | Rulebook] = field(default_factory=dict)
    rounding: str = "round"
    corporate_actions: tuple[CorporateAction, ...] = ()
    dividend_tax: Decimal = _ZERO
    reinvest_dividends: bool = False
    universe: Universe | None = None
    intrabar: str = "pessimistic"
    emulate_conditional: bool = True
    stop_latency_bars: int = 0
    trail_update: str = "completed"
    fill: TouchFill = field(default_factory=TouchFill)
    type_participation: Mapping[str, Decimal] = field(default_factory=dict)
    slip_types: tuple[str, ...] | None = None
    auction_bps: Decimal = _ZERO
    fill_zero_volume: bool = False
    detail: IntrabarData | None = None
    financing: Financing | None = None
    cash_settlement: CashSettlement | None = None
    margin: MarginPolicy | None = None
    cash_flows: Mapping[date, Decimal] = field(default_factory=dict)
    initial_positions: Mapping[str, tuple[Decimal, Decimal]] = field(default_factory=dict)
    futures: FuturesConfig | None = None
    foreign: ForeignAccount | None = None
    statuses: StatusTimeline | None = None
    rights_policy: str = "subscribe"
    boards: Boards | None = None
    oms: str = "netting"
    reject_prob: float = 0.0
    reject_seed: int = 0
    macro: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.initial_cash, Decimal) or not self.initial_cash > 0:
            raise ValueError("initial_cash must be a positive Decimal")
        if not isinstance(self.max_leverage, Decimal) or not self.max_leverage > 0:
            raise ValueError("max_leverage must be a positive Decimal")
        for symbol, rules in self.markets.items():
            if not isinstance(symbol, str) or not isinstance(rules, MarketRules | Rulebook):
                raise ValueError("markets must map symbol strings to MarketRules or Rulebook")
        if self.universe is not None and not isinstance(self.universe, Universe):
            raise ValueError("universe must be a Universe")
        if self.macro is not None and not (
            callable(getattr(self.macro, "value", None))
            and callable(getattr(self.macro, "names", None))
        ):
            raise ValueError("macro must have value(name, ts_ns) and names() methods")
        if self.rounding not in ("round", "reject"):
            raise ValueError("rounding must be 'round' or 'reject'")
        if not isinstance(self.emulate_conditional, bool):
            raise ValueError("emulate_conditional must be a boolean")
        BarPolicy(self.intrabar, self.trail_update, self.stop_latency_bars)  # validates
        if not isinstance(self.dividend_tax, Decimal) or not _ZERO <= self.dividend_tax < 1:
            raise ValueError("dividend_tax must be a Decimal in [0, 1)")
        for action in self.corporate_actions:
            if not isinstance(action, CorporateAction):
                raise ValueError("corporate_actions must be CorporateAction records")
        if self.rights_policy not in RIGHTS_POLICIES:
            raise ValueError(f"rights_policy must be one of {RIGHTS_POLICIES}")
        check_faults(self.reject_prob, self.oms)
        if isinstance(self.reject_seed, bool) or not isinstance(self.reject_seed, int):
            raise ValueError("reject_seed must be an integer")
        for name, kind in (
            ("financing", Financing),
            ("cash_settlement", CashSettlement),
            ("margin", MarginPolicy),
            ("futures", FuturesConfig),
            ("foreign", ForeignAccount),
            ("statuses", StatusTimeline),
            ("boards", Boards),
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, kind):
                raise ValueError(f"{name} must be a {kind.__name__}")
        for day, amount in self.cash_flows.items():
            if (
                not isinstance(day, date)
                or not isinstance(amount, Decimal)
                or not amount.is_finite()
            ):
                raise ValueError("cash_flows must map dates to finite Decimal amounts")
        for symbol, held in self.initial_positions.items():
            if (
                not isinstance(held, tuple)
                or len(held) != 2
                or not all(isinstance(v, Decimal) and v.is_finite() for v in held)
                or not held[1] > 0
            ):
                raise ValueError(
                    f"initial_positions[{symbol!r}] must be (quantity, cost) Decimals, cost > 0"
                )
