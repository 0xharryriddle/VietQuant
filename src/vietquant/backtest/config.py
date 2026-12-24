"""Run settings of the bar backtest engine (:class:`BacktestConfig`)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, date
from decimal import Decimal
from typing import TYPE_CHECKING, Any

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
from vietquant.backtest.venue import daily_timeline
from vietquant.core.domain import from_ns
from vietquant.data.corporate import (
    RIGHTS_POLICIES,
    CorporateAction,
)
from vietquant.data.universe import Universe
from vietquant.markets.base import MarketRules
from vietquant.markets.rulebook import Rulebook, latest_rules
from vietquant.markets.vn_status import StatusTimeline

if TYPE_CHECKING:
    from vietquant.data.bars import MarketData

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


def research_view_config(
    config: BacktestConfig,
    full: Iterable[str],
    view: MarketData,
    *,
    cut: bool = False,
) -> BacktestConfig:
    """``config`` for a run on ``view``, a research view of its data: the bars before a sealed
    lockbox (``Study.research_view``) or a window of them.  What belongs to a symbol of the
    ``full`` data that has no bar in the ``view`` is dropped: its market rules, corporate
    actions, status spells, foreign room, borrow, locate and funding terms, futures terms, and
    the futures rolls naming it.  Such a symbol has nothing to trade in the view.  Its listings
    stay in the universe, so a position whose ticker changes into it keeps the old ticker (with
    a warning).  A symbol in neither still stops the run, as do a benchmark or an initial
    position of a dropped one.

    With ``cut`` (the data goes on after the view, unseen: a lockbox, a later window), the view
    does not learn what happens after its last bar either: a listing whose end falls after the
    date of the view's last bar (the run's date of that bar in the venue of the listing's
    symbol) continues (:meth:`~vietquant.data.universe.Universe.known_before`), so no
    delisting, payoff or ticker change after the view reaches it, also not at the end of its
    data.  The rest of the config dated after the view (ex-dates, status spells, rates, futures
    terms, membership changes, later listings) takes effect only on a bar of its date, which
    the view does not have, and is kept."""
    hidden = frozenset(full) - frozenset(view.symbols)
    changes: dict[str, Any] = {}
    if cut and config.universe is not None:
        markets = config.markets
        timeline = view.timeline
        last = from_ns(timeline[-1] if daily_timeline(timeline) else timeline[-1] - 1)

        def known(symbol: str, day: date) -> bool:
            source = markets.get(symbol)
            tz = UTC if source is None else latest_rules(source).calendar.tz
            return day <= last.astimezone(tz).date()

        changes["universe"] = config.universe.known_before(known)
    if not hidden:
        return replace(config, **changes) if changes else config

    def keep(mapping: Mapping[str, Any]) -> dict[str, Any]:
        return {s: v for s, v in mapping.items() if s not in hidden}

    changes["markets"] = keep(config.markets)
    changes["corporate_actions"] = tuple(
        a for a in config.corporate_actions if a.symbol not in hidden
    )
    statuses = config.statuses
    if statuses is not None:
        kept = (
            s
            for symbol in statuses.symbols
            if symbol not in hidden
            for s in statuses.spells(symbol)
        )
        changes["statuses"] = StatusTimeline(kept)
    if config.foreign is not None:
        changes["foreign"] = replace(config.foreign, rooms=keep(config.foreign.rooms))
    financing = config.financing
    if financing is not None:
        changes["financing"] = replace(
            financing,
            borrow=keep(financing.borrow),
            locate=keep(financing.locate),
            funding=keep(financing.funding),
        )
    futures = config.futures
    if futures is not None:
        changes["futures"] = replace(
            futures,
            symbols=None if futures.symbols is None else futures.symbols - hidden,
            settle_prices=keep(futures.settle_prices),
            expiries=keep(futures.expiries),
            final_prices=keep(futures.final_prices),
            roll=tuple(r for r in futures.roll if not {r.from_symbol, r.to_symbol} & hidden),
        )
    return replace(config, **changes)
