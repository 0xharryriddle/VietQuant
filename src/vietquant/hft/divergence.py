"""Sim-versus-real divergence: replay the orders of a real (paper/testnet/live) recording through
the HFT engine and report what differs.

Inputs are a runtime recording (``OrderEvent`` / ``FillEvent`` JSONL or lake events) and the
market tape of the same window.  The recording is turned into :class:`OrderIntent` s (what was sent
and when, in *local* time), the intents are replayed by :func:`replay_intents` on the tape with
the sim's latency, queue and fee settings, and :func:`compare` puts every real order next to its
simulated twin.

What an order contributes
-------------------------

* ``submit_ts``: ``ts_init`` of its first ``SUBMITTED`` event, the local clock at which the
  strategy sent it;
* the venue's first answer (``ACCEPTED`` or whatever comes first): its ``ts_event`` is the venue
  clock and ``ts_init`` the local receive time, so ``entry = ts_event - submit_ts`` and
  ``response = ts_init - ts_event`` (clock skew sits inside both, exactly as it sits in the feed
  latency of the tape, so the two stay consistent in the engine);
* fills (``FillEvent`` price, quantity, fee, liquidity, ``ts_event`` = venue time);
* a ``CANCELED`` event: a cancel was sent ``round trip`` earlier, estimated by the median
  submit-to-answer time of the recording (a recording has no "cancel sent" state).

``OrderEvent`` has no time-in-force, so a limit order is replayed as GTC unless ``tifs`` says
otherwise (``{"client-id": "post_only"}``, values ``gtc``, ``post_only``, ``ioc``, ``fok``);
``order_type == "market"`` is a market order.

Report
------

Per order: filled or not (real versus sim), filled quantity, time to first fill (venue time of the
first fill minus submit time), average fill price, fees.  Aggregate: the same sums, the share of
orders on which both agree, the signed price difference (positive = the sim paid more or received
less), fees, funding (the real position path charged with the sim's settlement prices and rates)
and PnL marked to the tape's last mid.  Everything is JSON-ready (:meth:`DivergenceReport.to_dict`)
and printable (:meth:`DivergenceReport.to_text`).  A sim compared with a recording *of itself*
reports zero everywhere; a more optimistic queue model or lower latency moves the numbers in the
expected direction (see ``tests/test_hft_divergence.py``).
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from vietquant import diagnostics as diag
from vietquant.core.domain import Side
from vietquant.hft.asset import FeeModel, HftAsset
from vietquant.hft.engine import HftBacktest
from vietquant.hft.events import Event
from vietquant.hft.fees import FundingSchedule
from vietquant.hft.latency import ConstantLatency, LatencyModel
from vietquant.hft.orders import OrderType, Status, TimeInForce
from vietquant.runtime import events as rt

D = Decimal
_D0 = D(0)
_REPLAY = diag.probe(__name__, "replay")
_COMPARE = diag.probe(__name__, "compare")
_PARSE = diag.probe(__name__, "parse")

TIFS = {
    "gtc": TimeInForce.GTC,
    "post_only": TimeInForce.GTX,
    "gtx": TimeInForce.GTX,
    "ioc": TimeInForce.IOC,
    "fok": TimeInForce.FOK,
}


# ---- the real recording -------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """An order as the strategy sent it (prices and sizes in venue units, times in local ns)."""

    client_order_id: str
    side: int  # 1 buy, -1 sell
    quantity: Decimal
    submit_ts: int
    price: Decimal | None = None  # None: market order
    tif: str = "gtc"
    cancel_ts: int | None = None  # local time a cancel was sent, if one was


@dataclass(frozen=True, slots=True)
class ObservedFill:
    exch_ts: int
    local_ts: int
    price: Decimal
    quantity: Decimal
    fee: Decimal
    liquidity: str


@dataclass(frozen=True, slots=True)
class RealOrder:
    """What the venue did with one intent."""

    intent: OrderIntent
    state: str  # last OrderState value seen
    answer_exch_ts: int | None  # venue time of the first answer
    answer_local_ts: int | None  # local time that answer arrived
    fills: tuple[ObservedFill, ...] = ()

    @property
    def filled(self) -> Decimal:
        return sum((f.quantity for f in self.fills), _D0)

    @property
    def entry_ns(self) -> int | None:
        if self.answer_exch_ts is None:
            return None
        return self.answer_exch_ts - self.intent.submit_ts

    @property
    def response_ns(self) -> int | None:
        if self.answer_exch_ts is None or self.answer_local_ts is None:
            return None
        return self.answer_local_ts - self.answer_exch_ts


def orders_from_events(
    events: Iterable[Any],
    *,
    instrument: str | None = None,
    tifs: Mapping[str, str] | None = None,
    cancel_lead_ns: int | None = None,
) -> list[RealOrder]:
    """Group the ``OrderEvent`` / ``FillEvent`` of a recording into :class:`RealOrder` s.

    ``cancel_lead_ns`` is how long before a ``CANCELED`` event the cancel was sent; the default is
    the median submit-to-answer round trip of the recording (0 when no order was answered).
    Orders without a ``SUBMITTED`` event start at their first event.
    """
    with _PARSE:
        by_order: dict[str, list[Any]] = defaultdict(list)
        fills: dict[str, list[Any]] = defaultdict(list)
        for e in events:
            if instrument is not None and getattr(e, "instrument", instrument) != instrument:
                continue
            if isinstance(e, rt.OrderEvent):
                by_order[e.client_order_id].append(e)
            elif isinstance(e, rt.FillEvent):
                fills[e.client_order_id].append(e)
        drafts = []
        trips: list[int] = []
        for cid, evs in by_order.items():
            evs.sort(key=lambda e: (e.ts_init, e.ts_event))
            first = next((e for e in evs if e.state is rt.OrderState.SUBMITTED), evs[0])
            answer = next((e for e in evs if e.state is not rt.OrderState.SUBMITTED), None)
            if answer is not None and first.state is rt.OrderState.SUBMITTED:
                trips.append(answer.ts_init - first.ts_init)
            drafts.append((cid, first, answer, evs))
        lead = (
            cancel_lead_ns
            if cancel_lead_ns is not None
            else (int(statistics.median(trips)) if trips else 0)
        )
        out: list[RealOrder] = []
        for cid, first, answer, evs in drafts:
            canceled = next((e for e in evs if e.state is rt.OrderState.CANCELED), None)
            market = first.order_type.lower() == "market"
            intent = OrderIntent(
                client_order_id=cid,
                side=first.side.sign,
                quantity=first.quantity,
                submit_ts=first.ts_init,
                price=None if market else first.price,
                tif=(tifs or {}).get(cid, "gtc"),
                cancel_ts=None if canceled is None else canceled.ts_init - lead,
            )
            seen = sorted(fills.get(cid, ()), key=lambda f: (f.ts_event, f.ts_init))
            obs = tuple(
                ObservedFill(f.ts_event, f.ts_init, f.price, f.quantity, f.fee, f.liquidity)
                for f in seen
            )
            # the first venue-stamped message may be a fill that came before any ACCEPTED event
            answer_ts = answer
            if obs and (answer is None or obs[0].exch_ts < answer.ts_event):
                a_exch, a_loc = obs[0].exch_ts, obs[0].local_ts
            elif answer_ts is not None:
                a_exch, a_loc = answer_ts.ts_event, answer_ts.ts_init
            else:
                a_exch = a_loc = None
            out.append(RealOrder(intent, evs[-1].state.value, a_exch, a_loc, obs))
        out.sort(key=lambda o: (o.intent.submit_ts, o.intent.client_order_id))
        return out


def load_orders(
    source: Any,
    *,
    instrument: str | None = None,
    tifs: Mapping[str, str] | None = None,
    cancel_lead_ns: int | None = None,
) -> list[RealOrder]:
    """Real orders from a JSONL(.gz) file or directory written by the recorder, or from a lake
    (``Lake.events`` of kinds ``order`` and ``fill``)."""
    if hasattr(source, "events") and not isinstance(source, str):
        stream = source.events(
            instruments=None if instrument is None else [instrument], kinds=["order", "fill"]
        )
    else:
        from vietquant.runtime.replay import read_jsonl

        stream = read_jsonl(source)
    return orders_from_events(
        stream, instrument=instrument, tifs=tifs, cancel_lead_ns=cancel_lead_ns
    )


# ---- settings implied by the recording ---------------------------------------------------------


def latency_from_orders(orders: Sequence[RealOrder]) -> ConstantLatency:
    """Constant latency from the median entry and response of the answered orders.

    A negative response (the venue clock runs ahead of the local clock) is moved into the entry,
    which keeps the round trip right.  Raises ``ValueError`` when no order was answered.
    """
    entries = [o.entry_ns for o in orders if o.entry_ns is not None]
    resps = [o.response_ns for o in orders if o.response_ns is not None]
    if not entries or not resps:
        raise ValueError("no answered order in the recording: pass latency= explicitly")
    entry = int(statistics.median(entries))
    resp = int(statistics.median(resps))
    if resp < 0:
        entry, resp = entry + resp, 0
    return ConstantLatency(max(entry, 0), resp)


def implied_fee_model(orders: Sequence[RealOrder], *, multiplier: Decimal) -> FeeModel:
    """Maker and taker bps implied by the recorded fees (median of ``fee / notional``, the
    notional being ``price * quantity * multiplier``, the contract multiplier of the asset).

    ``liquidity`` ``"maker"`` and ``"taker"`` are separated; fills with no label count for both
    when the other side has no sample.  Zero when nothing was filled.
    """
    rates: dict[str, list[Decimal]] = {"maker": [], "taker": [], "": []}
    for o in orders:
        for f in o.fills:
            notional = f.price * f.quantity * multiplier
            if notional > 0:
                rates.get(f.liquidity, rates[""]).append(f.fee / notional * 10_000)
    median = {k: statistics.median(v) if v else None for k, v in rates.items()}
    maker = median["maker"] if median["maker"] is not None else median[""]
    taker = median["taker"] if median["taker"] is not None else median[""]
    return FeeModel(maker_bps=maker or _D0, taker_bps=taker or _D0)


# ---- replay ------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SimFill:
    exch_ts: int
    price: Decimal
    quantity: Decimal
    fee: Decimal
    maker: bool


@dataclass(frozen=True, slots=True)
class SimOrder:
    client_order_id: str
    order_id: int
    state: str
    arrival_ts: int | None
    fills: tuple[SimFill, ...] = ()

    @property
    def filled(self) -> Decimal:
        return sum((f.quantity for f in self.fills), _D0)


@dataclass(slots=True)
class SimRun:
    """The outcome of :func:`replay_intents`."""

    orders: dict[str, SimOrder]
    backtest: HftBacktest
    result: Any
    mark: Decimal | None
    settings: dict[str, Any] = field(default_factory=dict)


def _tape_end(tape: Sequence[Event]) -> int:
    end = 0
    for e in tape:
        end = max(end, e.exch_ts, e.local_ts)
    return end


def replay_intents(
    tape: Sequence[Event],
    asset: HftAsset,
    intents: Sequence[OrderIntent],
    *,
    latency: LatencyModel | None = None,
    queue: Any = None,
    exchange: Any = None,
    fees: FeeModel | None = None,
    funding: FundingSchedule | None = None,
    initial_cash: Decimal | int | str = 0,
    record_interval_ns: int | None = None,
    native: bool | None = False,
) -> SimRun:
    """Send ``intents`` to the engine at their local submit times and run the tape to its end.

    Order ids are assigned by (submit time, client id).  A cancel is sent only if the simulated
    order is still alive (resting or in flight, not already finished or being cancelled).  Funding
    settlements after the end of the tape are not charged.  ``native=False`` (default) uses the
    Python loop; replay is not the hot path.
    """
    with _REPLAY:
        ordered = sorted(intents, key=lambda i: (i.submit_ts, i.client_order_id))
        ids = {i.client_order_id: n for n, i in enumerate(ordered, 1)}
        if len(ids) != len(ordered):
            raise ValueError("client_order_id must be unique")
        end = _tape_end(tape)
        if funding is not None:
            funding = FundingSchedule(
                tuple(p for p in funding.points if p.ts <= end), funding.convention
            )
        bt = HftBacktest(
            tape,
            asset,
            latency=latency,
            queue=queue,
            exchange=exchange,
            fees=fees,
            initial_cash=initial_cash,
            record_interval_ns=record_interval_ns,
            native=native if not funding else False,
            funding=funding if funding else None,
        )
        actions: list[tuple[int, int, int]] = []
        for n, i in enumerate(ordered):
            actions.append((i.submit_ts, 0, n))
            if i.cancel_ts is not None:
                actions.append((max(i.cancel_ts, i.submit_ts), 1, n))
        actions.sort()
        for ts, kind, n in actions:
            i = ordered[n]
            if ts > bt.now:
                bt.elapse(ts - bt.now)
            oid = ids[i.client_order_id]
            if kind == 0:
                tif = TIFS.get(i.tif)
                if tif is None:
                    raise ValueError(f"unknown time in force {i.tif!r}; use {sorted(TIFS)}")
                market = i.price is None
                otype = OrderType.MARKET if market else OrderType.LIMIT
                price = 0 if market else asset.to_ticks(i.price)  # type: ignore[arg-type]
                lots = asset.to_lots(i.quantity)
                if i.side > 0:
                    bt.submit_buy_ticks(oid, price, lots, tif, otype)
                else:
                    bt.submit_sell_ticks(oid, price, lots, tif, otype)
            else:
                order = bt.orders.get(oid)
                if order is not None and order.status.active and order.req.name in ("NONE", "NEW"):
                    bt.cancel(oid)
        bt.elapse(10**15)
        result = bt.finish()
        bt.equity()
        mark = bt._last_mid
        rows = {r[0]: r for r in result.orders}
        by_order: dict[int, list[SimFill]] = defaultdict(list)
        for f in result.fills:
            by_order[f.order_id].append(
                SimFill(f.exch_ts, asset.price(f.price), asset.quantity(f.qty), f.fee, f.maker)
            )
        orders: dict[str, SimOrder] = {}
        for i in ordered:
            oid = ids[i.client_order_id]
            row = rows.get(oid)
            orders[i.client_order_id] = SimOrder(
                i.client_order_id,
                oid,
                Status(row[5]).name.lower() if row else "none",
                row[7] if row and row[7] >= 0 else None,
                tuple(by_order.get(oid, ())),
            )
        return SimRun(orders, bt, result, mark)


# ---- the report ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OrderDiff:
    client_order_id: str
    side: int
    price: Decimal | None
    quantity: Decimal
    real_state: str
    sim_state: str
    real_filled: Decimal
    sim_filled: Decimal
    real_delay_ns: int | None
    sim_delay_ns: int | None
    real_avg_price: Decimal | None
    sim_avg_price: Decimal | None
    real_fee: Decimal
    sim_fee: Decimal

    @property
    def fill_match(self) -> bool:
        """Both filled something or neither did."""
        return (self.real_filled > 0) == (self.sim_filled > 0)

    @property
    def delay_diff_ns(self) -> int | None:
        if self.real_delay_ns is None or self.sim_delay_ns is None:
            return None
        return self.sim_delay_ns - self.real_delay_ns

    @property
    def price_diff(self) -> Decimal | None:
        """``side * (sim - real)`` average price: positive means the sim was worse."""
        if self.real_avg_price is None or self.sim_avg_price is None:
            return None
        return self.side * (self.sim_avg_price - self.real_avg_price)

    def to_dict(self) -> dict[str, Any]:
        return {
            "client_order_id": self.client_order_id,
            "side": "buy" if self.side > 0 else "sell",
            "price": None if self.price is None else str(self.price),
            "quantity": str(self.quantity),
            "real_state": self.real_state,
            "sim_state": self.sim_state,
            "real_filled": str(self.real_filled),
            "sim_filled": str(self.sim_filled),
            "fill_match": self.fill_match,
            "real_delay_ns": self.real_delay_ns,
            "sim_delay_ns": self.sim_delay_ns,
            "delay_diff_ns": self.delay_diff_ns,
            "real_avg_price": None if self.real_avg_price is None else str(self.real_avg_price),
            "sim_avg_price": None if self.sim_avg_price is None else str(self.sim_avg_price),
            "price_diff": None if self.price_diff is None else str(self.price_diff),
            "real_fee": str(self.real_fee),
            "sim_fee": str(self.sim_fee),
        }


def _avg(fills: Sequence[Any]) -> Decimal | None:
    qty = sum((f.quantity for f in fills), _D0)
    if not qty:
        return None
    return sum((f.price * f.quantity for f in fills), _D0) / qty


@dataclass(slots=True)
class DivergenceReport:
    orders: list[OrderDiff]
    aggregate: dict[str, Any]
    settings: dict[str, Any] = field(default_factory=dict)

    @property
    def identical(self) -> bool:
        """Every order has the same outcome, and times, prices, fees, funding and PnL agree
        within ``1e-9`` relative / one nanosecond."""
        a = self.aggregate
        return (
            a["fill_agreement"] == 1.0
            and a["qty_diff"] == "0"
            and a["max_abs_delay_diff_ns"] in (0, None)
            and abs(D(a["fee_diff"])) <= D("1e-9") * (1 + abs(D(a["real"]["fees"])))
            and abs(D(a["funding_diff"])) <= D("1e-9") * (1 + abs(D(a["real"]["funding"])))
            and abs(D(a["pnl_diff"])) <= D("1e-9") * (1 + abs(D(a["real"]["pnl"])))
            and abs(D(a["price_diff_bps"] or 0)) <= D("1e-9")
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "vietquant.hft.divergence/1",
            "identical": self.identical,
            "settings": self.settings,
            "aggregate": self.aggregate,
            "orders": [o.to_dict() for o in self.orders],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def to_text(self, *, max_orders: int = 20) -> str:
        a = self.aggregate
        r, s = a["real"], a["sim"]
        lines = [
            "sim vs real divergence" + ("  [identical]" if self.identical else ""),
            f"orders: {a['orders']}   fill agreement: {a['fill_agreement']:.3f}"
            f"   (both filled {a['both_filled']}, only real {a['only_real_filled']},"
            f" only sim {a['only_sim_filled']}, neither {a['neither_filled']})",
            f"{'':22}{'real':>16}{'sim':>16}{'sim - real':>16}",
        ]

        def row(label: str, real: Any, sim: Any, diff: Any) -> None:
            lines.append(f"{label:22}{real!s:>16}{sim!s:>16}{diff!s:>16}")

        row(
            "fill rate",
            f"{r['fill_rate']:.4f}",
            f"{s['fill_rate']:.4f}",
            f"{a['fill_rate_diff']:+.4f}",
        )
        row("filled quantity", r["filled_qty"], s["filled_qty"], a["qty_diff"])
        row("fees", r["fees"], s["fees"], a["fee_diff"])
        row("funding", r["funding"], s["funding"], a["funding_diff"])
        row(f"pnl (mark {a['mark']})", r["pnl"], s["pnl"], a["pnl_diff"])
        mean_delay = a["mean_delay_diff_ns"]
        lines.append(
            "time to first fill (orders filled in both): mean sim - real = "
            + ("n/a" if mean_delay is None else f"{mean_delay:+.0f} ns")
            + f"   max |diff| = {a['max_abs_delay_diff_ns']} ns"
        )
        pb = a["price_diff_bps"]
        lines.append(
            "fill price (qty-weighted, + = sim worse): "
            + ("n/a" if pb is None else f"{float(pb):+.4f} bp")
        )
        lines.append(f"settings: {json.dumps(self.settings, sort_keys=True)}")
        shown = [o for o in self.orders if not o.fill_match or (o.delay_diff_ns or 0)]
        shown = shown or self.orders
        lines.append(
            f"orders ({'differing' if shown is not self.orders else 'first'}, up to {max_orders}):"
        )
        for o in shown[:max_orders]:
            lines.append(
                f"  {o.client_order_id}  {'buy' if o.side > 0 else 'sell'} {o.quantity}"
                f" @ {o.price if o.price is not None else 'mkt'}  real {o.real_state}"
                f" {o.real_filled} sim {o.sim_state} {o.sim_filled}  delay "
                f"{o.real_delay_ns}->{o.sim_delay_ns} ns  fee {o.real_fee}->{o.sim_fee}"
            )
        return "\n".join(lines) + "\n"


def _position_pnl(
    fills: Sequence[tuple[int, int, Decimal, Decimal, Decimal]], multiplier: Decimal
) -> tuple[Decimal, Decimal]:
    """``(position, cash)`` of ``(ts, side, price, qty, fee)`` fills; cash includes fees."""
    pos = _D0
    cash = _D0
    for _, side, price, qty, fee in fills:
        pos += side * qty
        cash -= side * price * qty * multiplier + fee
    return pos, cash


def compare(
    real: Sequence[RealOrder],
    sim: SimRun,
    asset: HftAsset,
    *,
    settings: Mapping[str, Any] | None = None,
) -> DivergenceReport:
    """Per-order and aggregate differences between a recording and its simulated replay."""
    with _COMPARE:
        diffs: list[OrderDiff] = []
        real_fills: list[tuple[int, int, Decimal, Decimal, Decimal]] = []
        sim_fills: list[tuple[int, int, Decimal, Decimal, Decimal]] = []
        for ro in real:
            i = ro.intent
            so = sim.orders[i.client_order_id]
            real_delay = ro.fills[0].exch_ts - i.submit_ts if ro.fills else None
            sim_delay = so.fills[0].exch_ts - i.submit_ts if so.fills else None
            diffs.append(
                OrderDiff(
                    i.client_order_id,
                    i.side,
                    i.price,
                    i.quantity,
                    ro.state,
                    so.state,
                    ro.filled,
                    so.filled,
                    real_delay,
                    sim_delay,
                    _avg(ro.fills),
                    _avg(so.fills),
                    sum((f.fee for f in ro.fills), _D0),
                    sum((f.fee for f in so.fills), _D0),
                )
            )
            real_fills += [(f.exch_ts, i.side, f.price, f.quantity, f.fee) for f in ro.fills]
            sim_fills += [(f.exch_ts, i.side, f.price, f.quantity, f.fee) for f in so.fills]
        mult = asset.multiplier
        mark = sim.mark
        real_pos, real_cash = _position_pnl(real_fills, mult)
        sim_pos, sim_cash = _position_pnl(sim_fills, mult)
        real_fund = _real_funding(real_fills, sim.backtest.funding_log, mult)
        sim_fund = sim.backtest.x_state.funding
        real_pnl = real_cash + real_fund + (real_pos * mark * mult if mark is not None else _D0)
        sim_pnl = sim_cash + sim_fund + (sim_pos * mark * mult if mark is not None else _D0)

        n = len(diffs)
        both = sum(1 for d in diffs if d.real_filled > 0 and d.sim_filled > 0)
        only_real = sum(1 for d in diffs if d.real_filled > 0 and d.sim_filled == 0)
        only_sim = sum(1 for d in diffs if d.real_filled == 0 and d.sim_filled > 0)
        neither = n - both - only_real - only_sim
        delays = [d.delay_diff_ns for d in diffs if d.delay_diff_ns is not None]
        wsum = _D0
        wprice = _D0
        wbase = _D0
        for d in diffs:
            if d.price_diff is not None:
                q = min(d.real_filled, d.sim_filled)
                wsum += q
                wprice += d.price_diff * q
                wbase += (d.real_avg_price or _D0) * q
        real_fee = sum((d.real_fee for d in diffs), _D0)
        sim_fee = sum((d.sim_fee for d in diffs), _D0)
        real_qty = sum((d.real_filled for d in diffs), _D0)
        sim_qty = sum((d.sim_filled for d in diffs), _D0)
        real_rate = (both + only_real) / n if n else 0.0
        sim_rate = (both + only_sim) / n if n else 0.0
        aggregate = {
            "orders": n,
            "both_filled": both,
            "only_real_filled": only_real,
            "only_sim_filled": only_sim,
            "neither_filled": neither,
            "fill_agreement": (both + neither) / n if n else 1.0,
            "fill_rate_diff": sim_rate - real_rate,
            "qty_diff": str(sim_qty - real_qty),
            "mean_delay_diff_ns": statistics.fmean(delays) if delays else None,
            "max_abs_delay_diff_ns": max((abs(x) for x in delays), default=None),
            "mean_real_delay_ns": _mean_ns([d.real_delay_ns for d in diffs]),
            "mean_sim_delay_ns": _mean_ns([d.sim_delay_ns for d in diffs]),
            "price_diff_bps": None if not wbase else str(wprice / wbase * 10_000),
            "fee_diff": str(sim_fee - real_fee),
            "funding_diff": str(sim_fund - real_fund),
            "pnl_diff": str(sim_pnl - real_pnl),
            "mark": None if mark is None else str(mark),
            "real": {
                "fill_rate": real_rate,
                "filled_qty": str(real_qty),
                "fees": str(real_fee),
                "funding": str(real_fund),
                "pnl": str(real_pnl),
                "position": str(real_pos),
            },
            "sim": {
                "fill_rate": sim_rate,
                "filled_qty": str(sim_qty),
                "fees": str(sim_fee),
                "funding": str(sim_fund),
                "pnl": str(sim_pnl),
                "position": str(sim_pos),
            },
        }
        diag.gauge(__name__, "fill_agreement", aggregate["fill_agreement"])
        return DivergenceReport(diffs, aggregate, dict(settings or sim.settings))


def _mean_ns(values: Sequence[int | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.fmean(present) if present else None


def _real_funding(
    fills: Sequence[tuple[int, int, Decimal, Decimal, Decimal]],
    log: Sequence[tuple[int, int, Decimal | None, Decimal, Decimal]],
    multiplier: Decimal,
) -> Decimal:
    """Funding the real position path would have paid at the sim's settlement prices and rates.

    The position at a settlement is the signed quantity of fills stamped strictly before it, the
    same convention as the engine."""
    if not log:
        return _D0
    ordered = sorted(fills, key=lambda f: f[0])
    total = _D0
    pos = _D0
    k = 0
    for ts, _, price, rate, _ in log:
        while k < len(ordered) and ordered[k][0] < ts:
            pos += ordered[k][1] * ordered[k][3]
            k += 1
        if pos and price is not None:
            total -= pos * multiplier * price * rate
    return total


def diverge(
    real: Sequence[RealOrder],
    tape: Sequence[Event],
    asset: HftAsset,
    *,
    latency: LatencyModel | None = None,
    queue: Any = None,
    exchange: Any = None,
    fees: FeeModel | None = None,
    funding: FundingSchedule | None = None,
    initial_cash: Decimal | int | str = 0,
) -> DivergenceReport:
    """Replay ``real`` on ``tape`` and compare.

    Defaults come from the recording: constant latency from the median entry/response
    (:func:`latency_from_orders`), fees from the recorded fees (:func:`implied_fee_model`), queue
    ``risk_averse``.  Pass the calibrated settings to see what is left after calibration, or other
    settings to see what a change would have done.
    """
    lat = latency if latency is not None else latency_from_orders(real)
    fee = fees if fees is not None else implied_fee_model(real, multiplier=asset.multiplier)
    sim = replay_intents(
        tape,
        asset,
        [r.intent for r in real],
        latency=lat,
        queue=queue,
        exchange=exchange,
        fees=fee,
        funding=funding,
        initial_cash=initial_cash,
    )
    settings = {
        "latency": _describe(lat),
        "queue": _describe(sim.backtest.queue),
        "exchange": _describe(sim.backtest.exchange),
        "maker_bps": str(fee.maker_bps),
        "taker_bps": str(fee.taker_bps),
        "funding": None if funding is None else len(funding),
    }
    sim.settings = settings
    return compare(real, sim, asset, settings=settings)


def _describe(obj: Any) -> str:
    name = type(obj).__name__
    if isinstance(obj, ConstantLatency):
        return f"constant(entry={obj.entry_ns}ns, response={obj.response_ns}ns)"
    return name


# ---- a recording made from a simulation (tests, docs, dry runs) --------------------------------


def recording_from_sim(
    sim: SimRun,
    asset: HftAsset,
    intents: Sequence[OrderIntent],
    latency: LatencyModel,
    *,
    instrument: str,
    liquidity_labels: bool = True,
) -> list[Any]:
    """Runtime events (``SUBMITTED``, ``ACCEPTED``, fills, ``CANCELED`` ...) as a venue would have
    reported what the simulation did, in ``ts_init`` order.

    The venue clock is the tape's exchange clock; every message reaches the local side one
    ``latency.response`` after its venue time.  This is a *synthetic* recording: it is what a
    perfect paper broker would write for a world that behaves exactly like the sim.
    """
    rows = {r[0]: r for r in sim.result.orders}
    out: list[Any] = []
    by_id = {i.client_order_id: i for i in intents}
    fills_of: dict[str, list[SimFill]] = {c: list(o.fills) for c, o in sim.orders.items()}

    def resp(ts: int) -> int:
        return latency.response(ts, None)  # type: ignore[arg-type]

    for cid, so in sorted(sim.orders.items(), key=lambda kv: kv[1].order_id):
        i = by_id[cid]
        side = Side.BUY if i.side > 0 else Side.SELL
        market = i.price is None
        common = {
            "client_order_id": cid,
            "instrument": instrument,
            "side": side,
            "quantity": i.quantity,
            "order_type": "market" if market else "limit",
            "price": i.price,
        }
        out.append(
            rt.OrderEvent(
                ts_event=i.submit_ts, ts_init=i.submit_ts, state=rt.OrderState.SUBMITTED, **common
            )
        )
        row = rows.get(so.order_id)
        arrival = so.arrival_ts
        fills = fills_of[cid]
        if arrival is None:
            continue  # rejected on entry: no venue stamp to write
        accepted_at_arrival = row is not None and row[8] >= 0  # it rested
        if accepted_at_arrival:
            out.append(
                rt.OrderEvent(
                    ts_event=arrival,
                    ts_init=arrival + resp(arrival),
                    state=rt.OrderState.ACCEPTED,
                    venue_order_id=str(so.order_id),
                    **common,
                )
            )
        cum = _D0
        total = i.quantity
        for f in fills:
            cum += f.quantity
            state = rt.OrderState.FILLED if cum >= total else rt.OrderState.PARTIALLY_FILLED
            t_init = f.exch_ts + resp(f.exch_ts)
            label = ("maker" if f.maker else "taker") if liquidity_labels else ""
            out.append(
                rt.FillEvent(
                    ts_event=f.exch_ts,
                    ts_init=t_init,
                    client_order_id=cid,
                    instrument=instrument,
                    side=side,
                    price=f.price,
                    quantity=f.quantity,
                    fee=f.fee,
                    liquidity=label,
                    trade_id=f"{so.order_id}-{f.exch_ts}",
                )
            )
            out.append(
                rt.OrderEvent(
                    ts_event=f.exch_ts,
                    ts_init=t_init,
                    state=state,
                    filled=cum,
                    venue_order_id=str(so.order_id),
                    **common,
                )
            )
        status = so.state
        final_ts = row[10] if row is not None else -1
        terminal = {
            "canceled": rt.OrderState.CANCELED,
            "expired": rt.OrderState.EXPIRED,
            "rejected": rt.OrderState.REJECTED,
        }.get(status)
        if terminal is not None and final_ts >= 0:
            out.append(
                rt.OrderEvent(
                    ts_event=final_ts,
                    ts_init=final_ts + resp(final_ts),
                    state=terminal,
                    filled=cum,
                    venue_order_id=str(so.order_id),
                    **common,
                )
            )
    out.sort(key=lambda e: (e.ts_init, e.ts_event))
    return out
