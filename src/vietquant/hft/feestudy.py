"""Fee study: how much of a market maker's gross edge does a fee schedule take?

:func:`fee_study` replays a tape once with a strategy under **zero fees**, then re-prices every
fill under each fee scenario with the fill's own liquidity flag (maker or taker).  The result is
the gross P&L, the fees and the net P&L per scenario, the break-even maker fee, and the fee per
side next to the median spread.  :func:`spread_stats` measures the spread of the tape itself.

Re-pricing is exact only when the strategy's decisions do not depend on fees or cash.  The fills
of a replay come from the book, the queue model and the order stream, none of which read a fee,
so a strategy that never looks at ``bt.state.fee``, ``bt.state.balance`` or the equity (like
:class:`~vietquant.hft.strategies.TouchMaker` and
:class:`~vietquant.hft.strategies.MarketMaker`) trades the same orders at every fee level.  A
strategy that scales or stops its quotes with fees, cash or P&L would trade differently under each
schedule: its fills under one fee are not the fills under another, and this study then answers a
different question than a real run per fee.  ``tests/test_hft_feestudy.py`` checks the equality
of re-priced and real runs for ``TouchMaker``.

All of this is a replay of recorded data under a fill model, not live trading: whether a resting
order would have been filled depends on the queue and latency models
(``docs/hft.md``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant.hft import events as ev
from vietquant.hft.asset import FeeModel, HftAsset
from vietquant.hft.depth import Depth
from vietquant.hft.engine import HftBacktest
from vietquant.hft.strategies import make_strategy

if TYPE_CHECKING:
    from vietquant.hft.exchange import NoPartialFill, PartialFill
    from vietquant.hft.latency import LatencyModel
    from vietquant.hft.orders import Fill
    from vietquant.hft.queue import QueueModel

_D0 = Decimal(0)
_BPS = Decimal(10_000)
_BPS_F = 10_000.0
_NS = 1e9
_EVE_BPS = Decimal(280)

#: what a default scenario stands for; ``binance_regular`` is read from :mod:`vietquant.hft.fees`
SCENARIO_NOTES = {
    "binance_regular": "Binance USD-M regular tier, USDT-quoted (vietquant.hft.fees)",
    "zero": "no fee at all: the gross edge",
    "rebate": "a maker rebate of 0.5 bps with the regular 5 bps taker fee",
    "eve_half_round_trip": (
        "280 bps per side: half of a ~5.6% round trip. Our split of the buy-and-resell cost "
        "Project EVE reports; Anthropic did not print a per-side fee"
    ),
}


def default_scenarios() -> dict[str, tuple[Decimal, Decimal]]:
    """``{name: (maker_bps, taker_bps)}``: the Binance USD-M regular tier (read from
    :func:`vietquant.hft.fees.fee_tier`), zero, a 0.5 bps maker rebate, and 280 bps per side."""
    from vietquant.hft.fees import fee_tier

    tier = fee_tier("binance-usdm")
    return {
        "binance_regular": (tier.maker_bps, tier.taker_bps),
        "zero": (_D0, _D0),
        "rebate": (Decimal("-0.5"), Decimal(5)),
        "eve_half_round_trip": (_EVE_BPS, _EVE_BPS),
    }


# ---- spread statistics ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Dist:
    """Median, mean and 90th percentile (nearest rank) of one measure."""

    median: float
    mean: float
    p90: float

    def to_dict(self) -> dict[str, float]:
        return {"median": self.median, "mean": self.mean, "p90": self.p90}


@dataclass(frozen=True, slots=True)
class SpreadView:
    """One way of weighting the spread: in quote-currency price, in venue ticks, in bps of mid."""

    price: Dist
    ticks: Dist
    bps: Dist
    one_tick_share: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "price": self.price.to_dict(),
            "ticks": self.ticks.to_dict(),
            "bps": self.bps.to_dict(),
            "one_tick_share": self.one_tick_share,
        }


@dataclass(frozen=True, slots=True)
class SpreadStats:
    """Best-ask minus best-bid on the exchange clock of a tape.

    ``time_weighted`` weights each spread by how long the book held it; ``per_update`` counts it
    once per feed update that moved the best bid or best ask.  ``one_tick_share`` is the share
    of time (resp. of updates) the spread was exactly one venue tick.  ``duration_s`` is the span
    of the tape; ``quoted_s`` the part of it with a bid and an ask.
    """

    duration_s: float
    quoted_s: float
    updates: int
    time_weighted: SpreadView
    per_update: SpreadView

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_s": self.duration_s,
            "quoted_s": self.quoted_s,
            "updates": self.updates,
            "time_weighted": self.time_weighted.to_dict(),
            "per_update": self.per_update.to_dict(),
        }


def _quantile(pairs: list[tuple[float, float]], total: float, q: float) -> float:
    """Nearest-rank weighted quantile of ``(value, weight)`` pairs sorted by value."""
    need = q * total
    cum = 0.0
    for value, weight in pairs:
        cum += weight
        if cum >= need:
            return value
    return pairs[-1][0]


def _view(rows: list[tuple[float, float, float, float, bool]]) -> SpreadView:
    """``rows`` are ``(weight, price, ticks, bps, one_tick)``."""
    total = sum(r[0] for r in rows)
    dists = []
    for col in (1, 2, 3):
        pairs = sorted((r[col], r[0]) for r in rows)
        mean = sum(r[col] * r[0] for r in rows) / total
        dists.append(Dist(_quantile(pairs, total, 0.5), mean, _quantile(pairs, total, 0.9)))
    one = sum(r[0] for r in rows if r[4]) / total
    return SpreadView(dists[0], dists[1], dists[2], one)


def spread_stats(events: Iterable[ev.Event], asset: HftAsset) -> SpreadStats:
    """Spread statistics of a market-by-price tape (exchange clock).

    The book is rebuilt from the events with an exchange timestamp; the spread exists while it has
    a bid and an ask.  Raises ``ValueError`` for a tape without a two-sided book or one with
    market-by-order events.
    """
    book = Depth(asset.tick_size, asset.lot_size, asset)
    tape = [e for e in events if e.exch_ts >= 0]
    if not tape:
        raise ValueError("the tape has no events with an exchange timestamp")
    tape.sort(key=lambda e: e.exch_ts)  # stable: file order breaks ties
    tick = float(asset.tick_size)
    timed: list[tuple[float, float, float, float, bool]] = []
    updates: list[tuple[float, float, float, float, bool]] = []
    state: tuple[int, int] | None = None
    since = tape[0].exch_ts

    def row(bid: int, ask: int, weight: float) -> tuple[float, float, float, float, bool]:
        step = asset.tick_at(bid)
        spread = ask - bid
        return (
            weight,
            spread * tick,
            spread / step,
            spread / ((bid + ask) / 2.0) * _BPS_F,
            spread == step,
        )

    for e in tape:
        if e.kind > ev.TRADE:
            raise ValueError(
                "spread_stats needs a market-by-price tape (no ADD/CANCEL/MODIFY/FILL)"
            )
        if state is not None and e.exch_ts > since:
            timed.append(row(*state, float(e.exch_ts - since)))
        since = e.exch_ts
        if e.kind in (ev.DEPTH, ev.SNAPSHOT):
            book.set_level(e.side, e.price, e.qty)
        elif e.kind == ev.CLEAR:
            book.clear(e.side)
        new = (book.best_bid, book.best_ask) if book.has_bid and book.has_ask else None
        if new is not None and new != state:
            updates.append(row(*new, 1.0))
        state = new
    if not timed or not updates:
        raise ValueError("the tape never has a bid and an ask at the same time")
    return SpreadStats(
        duration_s=(tape[-1].exch_ts - tape[0].exch_ts) / _NS,
        quoted_s=sum(r[0] for r in timed) / _NS,
        updates=len(updates),
        time_weighted=_view(timed),
        per_update=_view(updates),
    )


# ---- the study -----------------------------------------------------------------------------


def _pair(name: str, rates: Sequence[Any]) -> tuple[Decimal, Decimal]:
    if len(rates) != 2:
        raise ValueError(f"scenario {name!r} must be (maker_bps, taker_bps)")
    model = FeeModel(maker_bps=rates[0], taker_bps=rates[1])  # rejects floats, bad numbers
    return model.maker_bps, model.taker_bps


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    """One fee scenario applied to the fills of the replay (money in quote currency).

    ``fee_to_spread`` is the maker fee per side in bps over the time-weighted median spread in
    bps (``None`` when the spread is zero).  A round trip earns at most one spread and pays two
    fees, so a ratio above 0.5 means the fees alone exceed the whole spread that a round trip can
    earn.  ``breakeven_maker_bps`` is the maker rate that makes ``net`` zero given this
    scenario's taker rate (``None`` without maker fills); ``net_bps`` is net over traded value.
    """

    name: str
    maker_bps: Decimal
    taker_bps: Decimal
    gross: Decimal
    fees: Decimal
    net: Decimal
    maker_fees: Decimal
    taker_fees: Decimal
    net_bps: Decimal | None
    fee_to_spread: float | None
    breakeven_maker_bps: Decimal | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "maker_bps": str(self.maker_bps),
            "taker_bps": str(self.taker_bps),
            "gross": str(self.gross),
            "fees": str(self.fees),
            "net": str(self.net),
            "maker_fees": str(self.maker_fees),
            "taker_fees": str(self.taker_fees),
            "net_bps": None if self.net_bps is None else str(self.net_bps),
            "fee_to_spread": self.fee_to_spread,
            "breakeven_maker_bps": (
                None if self.breakeven_maker_bps is None else str(self.breakeven_maker_bps)
            ),
        }


@dataclass(slots=True)
class FeeStudy:
    """Output of :func:`fee_study`.

    ``gross`` is the P&L of the zero-fee run (cash plus the final position at the exchange mid,
    minus initial cash).  ``breakeven_maker_bps`` is that of the ``reference`` scenario (the
    first one), i.e. with its taker rate applied to the taker fills.  ``fill_list`` holds the
    fills of the zero-fee run; :meth:`reprice` applies any other rates to them.
    """

    symbol: str
    events: int
    native: bool
    spread: SpreadStats
    fills: int
    maker_fills: int
    taker_fills: int
    traded_value: Decimal
    maker_value: Decimal
    taker_value: Decimal
    traded_qty: Decimal
    final_position_lots: int
    final_position: Decimal
    final_mark: Decimal
    max_abs_position_lots: int
    gross: Decimal
    reference: str
    breakeven_maker_bps: Decimal | None
    median_spread_bps: float
    scenarios: dict[str, ScenarioResult]
    fill_list: list[Fill] = field(repr=False)
    _tlm: Decimal = field(repr=False, default=_D0)

    def reprice(self, maker_bps: Any, taker_bps: Any, name: str = "custom") -> ScenarioResult:
        """The fills of the replay priced at ``maker_bps`` / ``taker_bps`` (negative: rebate)."""
        model = FeeModel(maker_bps=maker_bps, taker_bps=taker_bps)
        maker = taker = _D0
        for f in self.fill_list:
            fee = model.fee(f.side, f.price * f.qty * self._tlm, f.qty, f.maker)
            if f.maker:
                maker += fee
            else:
                taker += fee
        fees = maker + taker
        net = self.gross - fees
        be = None
        if self.maker_value:
            be = (self.gross - taker) * _BPS / self.maker_value
        mid_bps = self.median_spread_bps
        return ScenarioResult(
            name=name,
            maker_bps=model.maker_bps,
            taker_bps=model.taker_bps,
            gross=self.gross,
            fees=fees,
            net=net,
            maker_fees=maker,
            taker_fees=taker,
            net_bps=net * _BPS / self.traded_value if self.traded_value else None,
            fee_to_spread=float(model.maker_bps) / mid_bps if mid_bps > 0 else None,
            breakeven_maker_bps=be,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "events": self.events,
            "native": self.native,
            "spread": self.spread.to_dict(),
            "fills": self.fills,
            "maker_fills": self.maker_fills,
            "taker_fills": self.taker_fills,
            "traded_value": str(self.traded_value),
            "traded_qty": str(self.traded_qty),
            "final_position_lots": self.final_position_lots,
            "final_position": str(self.final_position),
            "final_mark": str(self.final_mark),
            "max_abs_position_lots": self.max_abs_position_lots,
            "gross": str(self.gross),
            "reference": self.reference,
            "breakeven_maker_bps": (
                None if self.breakeven_maker_bps is None else str(self.breakeven_maker_bps)
            ),
            "median_spread_bps": self.median_spread_bps,
            "scenarios": {k: v.to_dict() for k, v in self.scenarios.items()},
        }


def fee_study(
    events: Iterable[ev.Event],
    asset: HftAsset,
    strategy_spec: Mapping[str, Any] | Callable[[HftBacktest], None] | None = None,
    *,
    latency: LatencyModel | None = None,
    queue: str | dict[str, object] | QueueModel | None = "risk_averse",
    exchange: str | NoPartialFill | PartialFill | None = None,
    scenarios: Mapping[str, Sequence[Any]] | None = None,
    initial_cash: Decimal | int | str = 0,
    native: bool | None = None,
) -> FeeStudy:
    """Replay ``events`` once at zero fees and price the fills under every fee scenario.

    ``strategy_spec`` is a :func:`~vietquant.hft.strategies.make_strategy` mapping (default
    ``{"name": "touch_maker"}``) or a callable ``fn(bt)``.  ``scenarios`` is
    ``{name: (maker_bps, taker_bps)}`` (negative = rebate; default
    :func:`default_scenarios`); its first entry is the reference of ``breakeven_maker_bps``.
    The re-pricing is exact only for strategies whose decisions do not depend on fees or cash
    (module docstring).
    """
    tape = events if isinstance(events, list) else list(events)
    if not tape:
        raise ValueError("the tape has no events")
    pairs = {
        name: _pair(name, rates)
        for name, rates in (default_scenarios() if scenarios is None else scenarios).items()
    }
    if not pairs:
        raise ValueError("scenarios must not be empty")
    spread = spread_stats(tape, asset)
    if strategy_spec is None:
        strategy_spec = {"name": "touch_maker"}
    strategy = strategy_spec if callable(strategy_spec) else make_strategy(dict(strategy_spec))
    bt = HftBacktest(
        tape,
        asset,
        latency=latency,
        queue=queue,
        exchange=exchange,
        fees=FeeModel(),
        initial_cash=initial_cash,
        native=native,
    )
    strategy(bt)
    result = bt.finish()
    stats = result.stats  # type: ignore[attr-defined]
    fills = list(result.fills)  # type: ignore[attr-defined]
    maker_value = sum(
        (f.price * f.qty * bt._tlm for f in fills if f.maker),
        _D0,
    )
    taker_value = stats["traded_value"] - maker_value
    position = bt.x_state.position
    study = FeeStudy(
        symbol=asset.symbol,
        events=len(tape),
        native=bt.native,
        spread=spread,
        fills=len(fills),
        maker_fills=stats["maker_fills"],
        taker_fills=stats["taker_fills"],
        traded_value=stats["traded_value"],
        maker_value=maker_value,
        taker_value=taker_value,
        traded_qty=stats["traded_lots"] * asset.lot_size,
        final_position_lots=position,
        final_position=position * asset.lot_size,
        final_mark=bt.equity() - bt.x_state.balance,
        max_abs_position_lots=stats["max_abs_position_lots"],
        gross=stats["pnl"],
        reference=next(iter(pairs)),
        breakeven_maker_bps=None,
        median_spread_bps=spread.time_weighted.bps.median,
        scenarios={},
        fill_list=fills,
        _tlm=bt._tlm,
    )
    for name, (maker, taker) in pairs.items():
        study.scenarios[name] = study.reprice(maker, taker, name)
    study.breakeven_maker_bps = study.scenarios[study.reference].breakeven_maker_bps
    return study
