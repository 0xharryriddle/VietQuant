"""Online statistics of one running trading node, for the operator in a chat.

:class:`SessionMonitor` subscribes to a node's bus and keeps, in bounded memory and with
constant work per event, what a high-frequency operator looks at all day:

* **P&L** - equity now, its peak and drawdown, realized and unrealized P&L, fees, turnover and
  net P&L per unit of turnover, sampled into an equity curve;
* **fills and edge** - per instrument: count, volume, the spread captured at the fill (the mid
  when the fill was heard against the fill price) and markouts after 1, 10 and 60 seconds,
  whose difference from the capture is the adverse selection;
* **latency** - feed delay (``ts_init - ts_event``: local receipt minus the venue's stamp, which
  includes the clock offset between the two) per venue as quantiles, order acknowledgement time
  (submitted to accepted), the message rate per second and the event-loop lag.  These are the
  graphs of Jeff Yan's thread on production HFT latency (feed delay against matching-engine time,
  order and cancel round trips, and the message rate to tell an overloaded exchange from a
  strategy that cannot keep up);
* **lead-lag** - for each traded instrument quoted from a reference, the correlation between the
  reference's mid move and the traded mid's move a lag later, from mids sampled every 250 ms;
* **alerts** - kill switch, drawdown, feed delay, a slow local clock, rejection bursts, position
  near its limit, silent feeds (one alert per venue and outage, escalating, with a recovery
  message) and a session that neither orders nor fills, each with a cooldown.

Rates, feed-delay quantiles and silence are measured to *now*, not to the last event, so a dead
feed shows as a dead feed.

Every handler runs on the node's event loop; nothing here blocks or allocates per event beyond
appending to bounded deques.
"""

from __future__ import annotations

import bisect
import math
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vietquant.core.domain import Side
from vietquant.runtime.events import (
    AccountEvent,
    BookDelta,
    BookSnapshot,
    FillEvent,
    LogEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    TradeTick,
)

if TYPE_CHECKING:
    from vietquant.bot.config import AlertConfig
    from vietquant.runtime.kernel import Runtime

__all__ = ["Alert", "SessionMonitor", "quantiles", "welch"]

_NS = 1_000_000_000
_MS = 1_000_000
MARKOUTS_S = (1, 10, 60)
_MARKET = (TradeTick, QuoteTick, BookSnapshot, BookDelta)
_ZERO = Decimal(0)
_DELAY_WINDOW_NS = 300 * _NS  # feed-delay statistics cover the last five minutes
_SILENCE_STEPS_S = (300.0, 1800.0, 7200.0)  # escalation after the first silence alert
_CLOCK_BEHIND_MS = 20.0  # a 5th-percentile receive delay below minus this is not physical
_CLOCK_MIN_SAMPLES = 50
_DAY_S = 86_400.0


def quantiles(values: Iterable[float], qs: Sequence[float] = (0.5, 0.9, 0.99)) -> list[float]:
    """Nearest-rank quantiles (``nan`` for no data)."""
    data = sorted(values)
    if not data:
        return [math.nan for _ in qs]
    n = len(data)
    return [data[min(n - 1, max(0, math.ceil(q * n) - 1))] for q in qs]


class _Moments:
    """Count, mean and variance by Welford's update."""

    __slots__ = ("n", "mean", "m2")

    def __init__(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, x: float) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)

    @property
    def sd(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else math.nan

    @property
    def t(self) -> float:
        sd = self.sd
        return self.mean / (sd / math.sqrt(self.n)) if self.n > 1 and sd > 0 else math.nan


def welch(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """``(mean a - mean b, standard error, t)`` of two independent samples (Welch)."""
    if len(a) < 2 or len(b) < 2:
        return math.nan, math.nan, math.nan
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    se = math.sqrt(va / len(a) + vb / len(b))
    diff = ma - mb
    return diff, se, (diff / se if se > 0 else math.nan)


@dataclass
class _Book:
    """Per-instrument fill statistics."""

    fills: int = 0
    buys: Decimal = _ZERO
    sells: Decimal = _ZERO
    turnover: Decimal = _ZERO
    fees: Decimal = _ZERO
    maker: int = 0
    capture: _Moments = field(default_factory=_Moments)
    markouts: dict[int, _Moments] = field(
        default_factory=lambda: {h: _Moments() for h in MARKOUTS_S}
    )
    # quote-currency value of the matured markouts, sum of side * (mid later - price) * quantity
    markout_value: dict[int, float] = field(default_factory=lambda: {h: 0.0 for h in MARKOUTS_S})


@dataclass(frozen=True)
class Alert:
    """``kind`` is unique per condition (cooldowns key on it); ``key`` and ``fields`` name the
    sentence that describes it (``alert_<key>`` in :mod:`vietquant.bot.text`).  ``dedupe_s`` > 0
    marks a condition of the whole bot (a venue outage, the host clock): the bot sends one alert
    of that ``kind`` for all sessions within that many seconds, without a session name."""

    kind: str
    key: str
    fields: dict[str, Any] = field(default_factory=dict)
    urgent: bool = False
    dedupe_s: float = 0.0


class SessionMonitor:
    """Bus subscriber that keeps a running session's statistics (see the module docstring).

    ``pairs`` are ``(traded, reference)`` instruments for the lead-lag view; ``limits`` the
    position limit per instrument for the position alert; ``instruments`` every instrument the
    session subscribes to: one that never sends data counts as silent from the start."""

    def __init__(
        self,
        runtime: Runtime,
        *,
        pairs: Sequence[tuple[str, str]] = (),
        limits: dict[str, Decimal] | None = None,
        instruments: Sequence[str] = (),
        equity_every_s: float = 10.0,
        lead_samples: int = 2400,
        wall: Callable[[], int] = time.time_ns,
    ) -> None:
        self.rt = runtime
        self.pairs = list(pairs)
        self.limits = dict(limits or {})
        self.wall = wall
        self.started_ns = wall()
        self.start_equity = runtime.accounting.equity
        self.peak_equity = self.start_equity
        self.trough_drawdown = _ZERO
        self.events = 0
        self.market_events = 0
        self._per_second: deque[list[int]] = deque(maxlen=600)
        self._delays: dict[str, deque[float]] = {}
        self._delay_ts: dict[str, deque[int]] = {}
        self._last_seen: dict[str, int] = {i: self.started_ns for i in instruments}
        self._silence_fired: dict[str, int] = {}
        self._silence_peak: dict[str, float] = {}
        self.last_order_ns = 0
        self.last_fill_ns = 0
        self._pending_ack: dict[str, int] = {}
        self._acks: deque[float] = deque(maxlen=2048)
        self.order_counts: Counter[str] = Counter()
        self.reject_reasons: Counter[str] = Counter()
        self._rejects: deque[int] = deque(maxlen=1000)
        self.books: dict[str, _Book] = {}
        self.fees = _ZERO
        self.turnover = _ZERO
        self.recent_fills: deque[FillEvent] = deque(maxlen=200)
        self._unreported_fills: list[FillEvent] = []
        # one queue per horizon, each in due order:
        # (due ns, instrument, side sign, fill price, quantity)
        self._pending_markouts: dict[int, deque[tuple[int, str, int, float, float]]] = {
            h: deque() for h in MARKOUTS_S
        }
        self.equity_curve: deque[tuple[int, float]] = deque(maxlen=8640)
        self._equity_every_ns = int(equity_every_s * _NS)
        self._next_equity = 0
        self.logs: deque[LogEvent] = deque(maxlen=50)
        self.loop_lag_ms: deque[float] = deque(maxlen=600)
        self._lead: dict[tuple[str, str], tuple[deque[float], deque[float]]] = {
            pair: (deque(maxlen=lead_samples), deque(maxlen=lead_samples)) for pair in self.pairs
        }
        self._alerted: dict[str, float] = {}
        self._exits: list[LogEvent] = []  # held-back market closes since the last alerts()
        self._kill_reported = False
        self.account: AccountEvent | None = None

    # -- wiring -------------------------------------------------------------------------------

    def attach(self) -> None:
        bus = self.rt.bus
        bus.subscribe(_MARKET, self._on_market, priority=1_000_000)
        bus.subscribe(OrderEvent, self._on_order, priority=1_000_000)
        bus.subscribe(FillEvent, self._on_fill, priority=1_000_000)
        bus.subscribe(LogEvent, self._on_log, priority=1_000_000)
        bus.subscribe(AccountEvent, self._on_account, priority=1_000_000)

    def _count(self, ts: int) -> None:
        self.events += 1
        second = ts // _NS
        buckets = self._per_second
        if buckets and buckets[-1][0] == second:
            buckets[-1][1] += 1
        else:
            buckets.append([second, 1])

    def _on_market(self, event: Any) -> None:
        ts = event.ts_init
        self._count(ts)
        self.market_events += 1
        instrument = event.instrument
        self._last_seen[instrument] = ts
        if event.ts_event > 0:
            venue = instrument.split(":", 1)[0]
            ring = self._delays.get(venue)
            if ring is None:
                ring = self._delays[venue] = deque(maxlen=4096)
                self._delay_ts[venue] = deque(maxlen=4096)
            ring.append((ts - event.ts_event) / _MS)
            self._delay_ts[venue].append(ts)

    def _on_order(self, event: OrderEvent) -> None:
        self._count(event.ts_init)
        state = event.state
        self.order_counts[state.value] += 1
        cid = event.client_order_id
        if state is OrderState.SUBMITTED:
            self._pending_ack[cid] = event.ts_init
            self.last_order_ns = event.ts_init
            return
        sent = self._pending_ack.pop(cid, None)
        if sent is not None and state is not OrderState.REJECTED:
            self._acks.append((event.ts_init - sent) / _MS)
        if state is OrderState.REJECTED:
            self._rejects.append(event.ts_init)
            self.reject_reasons[_reason(event.reason)] += 1
        if len(self._pending_ack) > 10_000:  # orders that never got an answer: forget the oldest
            for key in list(self._pending_ack)[:5_000]:
                del self._pending_ack[key]

    def _on_fill(self, fill: FillEvent) -> None:
        self._count(fill.ts_init)
        self.last_fill_ns = fill.ts_init
        book = self.books.get(fill.instrument)
        if book is None:
            book = self.books[fill.instrument] = _Book()
        book.fills += 1
        notional = fill.price * fill.quantity
        if fill.side is Side.BUY:
            book.buys += fill.quantity
        else:
            book.sells += fill.quantity
        book.turnover += notional
        book.fees += fill.fee
        book.maker += fill.liquidity == "maker"
        self.fees += fill.fee
        self.turnover += notional
        self.recent_fills.append(fill)
        self._unreported_fills.append(fill)
        sign = 1 if fill.side is Side.BUY else -1
        price = float(fill.price)
        size = float(fill.quantity)
        mid = self.rt.cache.mid(fill.instrument)
        if mid is not None and price > 0:
            book.capture.add(sign * (float(mid) - price) / price * 1e4)
        for h, queue in self._pending_markouts.items():
            item = (fill.ts_init + h * _NS, fill.instrument, sign, price, size)
            if queue and item[0] < queue[-1][0]:  # a late-stamped fill: keep the queue sorted
                queue.insert(bisect.bisect(queue, item), item)
            else:
                queue.append(item)

    def _on_log(self, event: LogEvent) -> None:
        if event.level in ("warning", "error"):
            self.logs.append(event)
        if event.data.get("exit_waits"):  # an executor's close waits, goes or is blocked
            self._exits.append(event)

    def _on_account(self, event: AccountEvent) -> None:
        self.account = event

    # -- periodic work (called by the session manager every 250 ms) -----------------------------

    def tick(self, now_ns: int | None = None, *, loop_lag_ms: float | None = None) -> None:
        now = self.rt.clock.now_ns if now_ns is None else now_ns
        if loop_lag_ms is not None:
            self.loop_lag_ms.append(loop_lag_ms)
        mid_of = self.rt.cache.mid
        for h, queue in self._pending_markouts.items():
            while queue and queue[0][0] <= now:
                _, instrument, sign, price, size = queue.popleft()
                mid = mid_of(instrument)
                book = self.books.get(instrument)
                if mid is not None and book is not None:
                    book.markouts[h].add(sign * (float(mid) - price) / price * 1e4)
                    book.markout_value[h] += sign * (float(mid) - price) * size
        equity = self.rt.accounting.equity
        if equity > self.peak_equity:
            self.peak_equity = equity
        drawdown = self.peak_equity - equity
        if drawdown > self.trough_drawdown:
            self.trough_drawdown = drawdown
        if now >= self._next_equity:
            self.equity_curve.append((now, float(equity)))
            self._next_equity = now + self._equity_every_ns
        cache = self.rt.cache
        for pair, (traded, ref) in self._lead.items():
            a, b = cache.mid(pair[0]), cache.mid(pair[1])
            if a is not None and b is not None and a > 0 and b > 0:
                traded.append(math.log(float(a)))
                ref.append(math.log(float(b)))

    # -- views ------------------------------------------------------------------------------------

    def pnl(self) -> dict[str, Any]:
        acct = self.rt.accounting
        equity = acct.equity
        net = equity - self.start_equity
        # The peak and trough are sampled; fold in the equity of this instant so the current
        # drawdown never exceeds the maximum or goes negative between samples.
        peak = max(self.peak_equity, equity)
        drawdown = peak - equity
        return {
            "equity": equity,
            "start_equity": self.start_equity,
            "net": net,
            "realized": acct.realized_pnl,
            "unrealized": acct.unrealized_pnl,
            "fees": self.fees,
            "turnover": self.turnover,
            "net_bps": float(net / self.turnover) * 1e4 if self.turnover else math.nan,
            "peak": peak,
            "drawdown": drawdown,
            "max_drawdown": max(self.trough_drawdown, drawdown),
            "fills": sum(b.fills for b in self.books.values()),
            "gross": net + self.fees,
        }

    def markout_value(self, horizon_s: int = 10) -> float:
        """Value, in the quote currency, of every markout matured so far at ``horizon_s``: the
        sum over fills of side * (mid after the horizon - fill price) * quantity.  The A/B test
        differences it between block boundaries."""
        if horizon_s not in MARKOUTS_S:
            raise ValueError(f"markout horizon must be one of {MARKOUTS_S}, got {horizon_s!r}")
        return sum(book.markout_value[horizon_s] for book in self.books.values())

    def positions(self) -> list[dict[str, Any]]:
        out = []
        for snap in self.rt.accounting.positions():
            limit = self.limits.get(snap.instrument)
            out.append(
                {
                    "instrument": snap.instrument,
                    "quantity": snap.quantity,
                    "average_price": snap.average_price,
                    "mark": snap.mark,
                    "unrealized": snap.unrealized_pnl,
                    "limit": limit,
                    "used_pct": float(abs(snap.quantity) / limit * 100) if limit else math.nan,
                }
            )
        return out

    def fill_table(self) -> list[dict[str, Any]]:
        rows = []
        for instrument, book in sorted(self.books.items()):
            row: dict[str, Any] = {
                "instrument": instrument,
                "fills": book.fills,
                "maker_share": book.maker / book.fills if book.fills else math.nan,
                "bought": book.buys,
                "sold": book.sells,
                "turnover": book.turnover,
                "fees": book.fees,
                "capture_bps": book.capture.mean if book.capture.n else math.nan,
            }
            for h, stats in book.markouts.items():
                row[f"markout_{h}s"] = stats.mean if stats.n else math.nan
                row[f"markout_{h}s_t"] = stats.t
                row[f"markout_{h}s_n"] = stats.n
            rows.append(row)
        return rows

    def rate(self, window_s: int = 10, now_ns: int | None = None) -> tuple[float, int]:
        """(messages a second over the ``window_s`` whole seconds before now, peak second in
        10 min).  The window ends now, so a feed that died reads 0."""
        if not self._per_second:
            return 0.0, 0
        now = (self.rt.clock.now_ns if now_ns is None else now_ns) // _NS
        recent = [c for s, c in self._per_second if now - window_s < s <= now]
        peak = max(c for _, c in self._per_second)
        return sum(recent) / window_s, peak

    def _recent_delays(self, venue: str, now: int) -> list[float]:
        """Feed delays (ms) of ``venue`` seen in the last five minutes, newest first."""
        cut = now - _DELAY_WINDOW_NS
        out: list[float] = []
        for ts, delay in zip(
            reversed(self._delay_ts[venue]), reversed(self._delays[venue]), strict=True
        ):
            if ts < cut:
                break
            out.append(delay)
        return out

    def latency(self, now_ns: int | None = None) -> dict[str, Any]:
        now = self.rt.clock.now_ns if now_ns is None else now_ns
        feeds = {}
        for venue in sorted(self._delays):
            recent = self._recent_delays(venue, now)
            p50, p90, p99 = quantiles(recent)
            feeds[venue] = {
                "p50": p50,
                "p90": p90,
                "p99": p99,
                "max": max(recent) if recent else math.nan,
                "n": len(recent),
                "age_s": self.data_age_s(venue, now),
            }
        a50, a90, a99 = quantiles(self._acks)
        rate, peak = self.rate(now_ns=now)
        lags = list(self.loop_lag_ms)
        l50, l99 = quantiles(lags, (0.5, 0.99))
        return {
            "feeds": feeds,
            "ack": {"p50": a50, "p90": a90, "p99": a99, "n": len(self._acks)},
            "rate": rate,
            "peak_rate": peak,
            "loop_lag": {"p50": l50, "p99": l99, "max": max(lags) if lags else math.nan},
            "events": self.events,
            "clock_behind_ms": self.clock_behind(now),
        }

    def data_age_s(self, venue: str, now_ns: int | None = None) -> float:
        """Seconds since any instrument of ``venue`` last sent data (``nan``: none known)."""
        now = self.rt.clock.now_ns if now_ns is None else now_ns
        seen = [ts for i, ts in self._last_seen.items() if i.split(":", 1)[0] == venue]
        return (now - max(seen)) / _NS if seen else math.nan

    def clock_behind(self, now_ns: int | None = None) -> dict[str, float]:
        """Venues whose receive delay says the local clock is slow: the 5th percentile of
        ``ts_init - ts_event`` over the last five minutes is below ``-20 ms``, which no network
        can do (a message cannot arrive before it was sent).  Maps the venue to the least the
        clock is behind, in ms (minus that percentile)."""
        now = self.rt.clock.now_ns if now_ns is None else now_ns
        out: dict[str, float] = {}
        for venue in self._delays:
            recent = self._recent_delays(venue, now)
            if len(recent) >= _CLOCK_MIN_SAMPLES:
                p5 = quantiles(recent, (0.05,))[0]
                if p5 < -_CLOCK_BEHIND_MS:
                    out[venue] = -p5
        return out

    def lead(
        self, max_lag: int = 8, step_ms: int = 250, min_samples: int = 240
    ) -> dict[str, list[tuple[int, float]]]:
        """Per pair: ``[(lag ms, corr(ref move, traded move lag later)), ...]`` over the sampled
        window; lag 0 is the same 250 ms step.  Empty until ``min_samples`` steps (a minute at
        250 ms) are in, because a few dozen mostly-zero moves give spurious correlations."""
        out: dict[str, list[tuple[int, float]]] = {}
        for (traded_id, ref_id), (traded, ref) in self._lead.items():
            x = list(ref)
            y = list(traded)
            n = min(len(x), len(y))
            if n < max(min_samples, 3 * (max_lag + 2)):
                out[f"{traded_id} vs {ref_id}"] = []
                continue
            dx = [x[i + 1] - x[i] for i in range(n - 1)]
            dy = [y[i + 1] - y[i] for i in range(n - 1)]
            rows = []
            for lag in range(max_lag + 1):
                a = dx[: len(dx) - lag]
                b = dy[lag:]
                rows.append((lag * step_ms, _corr(a, b)))
            out[f"{traded_id} vs {ref_id}"] = rows
        return out

    def lead_samples(self, pair: str) -> int:
        """Moves behind :meth:`lead` for ``pair`` (its ``"traded vs ref"`` key)."""
        for (traded_id, ref_id), (traded, ref) in self._lead.items():
            if f"{traded_id} vs {ref_id}" == pair:
                return max(0, min(len(traded), len(ref)) - 1)
        return 0

    def silence_s(self, now_ns: int) -> dict[str, float]:
        return {i: (now_ns - ts) / _NS for i, ts in sorted(self._last_seen.items())}

    def max_silence_s(self, now_ns: int | None = None) -> float:
        """The longest any subscribed instrument has been silent (0 when none is known)."""
        now = self.rt.clock.now_ns if now_ns is None else now_ns
        return max(self.silence_s(now).values(), default=0.0)

    def last_fill_age_s(self, now_ns: int | None = None) -> float | None:
        """Seconds since the last fill, ``None`` before the first one."""
        now = self.rt.clock.now_ns if now_ns is None else now_ns
        return (now - self.last_fill_ns) / _NS if self.last_fill_ns else None

    def take_fills(self) -> list[FillEvent]:
        out, self._unreported_fills = self._unreported_fills, []
        return out

    # -- alerts -----------------------------------------------------------------------------------

    def _kill_reason(self) -> str:
        """The kill switch's reason, with the error text of the handler that tripped it (the
        node's own reason names only the exception class, which hides a full disk)."""
        reason = str(self.rt.risk.kill_reason)
        if reason.startswith("handler error"):
            for log in reversed(self.logs):
                if log.message.startswith("handler failed"):
                    return f"{reason} ({log.message})"
        return reason

    def exit_alerts(self, cfg: AlertConfig) -> list[Alert]:
        """One alert per held-back market close logged since the last call (an executor's
        close that waits, goes after a wait, or cannot be sent: urgent), no cooldown; none with
        ``alerts.exits`` off.  :meth:`alerts` includes them; the bot also takes them when a
        session ends, so a close the stopping node gives up is told."""
        exits, self._exits = self._exits, []
        if not cfg.exits:
            return []
        out = []
        for event in exits:
            state = event.data["exit_waits"]
            out.append(
                Alert(
                    f"exit:{event.data.get('executor', '')}:{state}",
                    f"exit_{state}",
                    {k: event.data.get(k, "") for k in ("symbol", "reason", "executor")},
                    urgent=state == "blocked",
                )
            )
        return out

    def alerts(self, cfg: AlertConfig, now_ns: int | None = None) -> list[Alert]:
        now = self.rt.clock.now_ns if now_ns is None else now_ns
        out: list[Alert] = []
        risk = self.rt.risk
        if risk.killed and not self._kill_reported:
            self._kill_reported = True
            out.append(Alert("kill", "kill", {"reason": self._kill_reason()}, urgent=True))
        elif not risk.killed:
            self._kill_reported = False
        out.extend(self.exit_alerts(cfg))

        def fire(
            kind: str,
            key: str,
            *,
            cooldown_s: float | None = None,
            dedupe_s: float = 0.0,
            **fields: Any,
        ) -> None:
            last = self._alerted.get(kind)
            wait = cfg.cooldown_s if cooldown_s is None else cooldown_s
            if last is not None and now - last < wait * _NS:
                return
            self._alerted[kind] = now
            out.append(Alert(kind, key, fields, dedupe_s=dedupe_s))

        dd = self.peak_equity - self.rt.accounting.equity
        if cfg.drawdown_usd is not None and dd >= Decimal(str(cfg.drawdown_usd)):
            fire("drawdown", "drawdown", value=f"{float(dd):.2f}")
        if cfg.drawdown_pct is not None and self.peak_equity > 0:
            pct = float(dd / self.peak_equity * 100)
            if pct >= cfg.drawdown_pct:
                fire("drawdown_pct", "drawdown_pct", value=f"{pct:.2f}")
        if cfg.feed_delay_ms is not None:
            for venue in self._delays:
                recent = self._recent_delays(venue, now)[:200]
                if len(recent) >= 50:
                    p90 = quantiles(recent, (0.9,))[0]
                    if p90 > cfg.feed_delay_ms:
                        fire(f"delay:{venue}", "delay", venue=venue, value=f"{p90:.0f}")
        for venue, behind in self.clock_behind(now).items():
            fire(
                f"clock:{venue}",
                "clock",
                cooldown_s=_DAY_S,
                dedupe_s=_DAY_S,
                venue=venue,
                value=f"{behind:.0f}",
            )
        if cfg.rejects_per_min is not None:
            recent_rejects = sum(1 for ts in self._rejects if ts > now - 60 * _NS)
            if recent_rejects >= cfg.rejects_per_min:
                top = ", ".join(f"{r} ×{n}" for r, n in self.reject_reasons.most_common(2))
                fire("rejects", "rejects", value=recent_rejects, top=top)
        if cfg.position_pct is not None:
            for pos in self.positions():
                used = pos["used_pct"]
                if not math.isnan(used) and used >= cfg.position_pct:
                    fire(
                        f"position:{pos['instrument']}",
                        "position",
                        instrument=pos["instrument"],
                        quantity=pos["quantity"],
                        value=f"{used:.0f}",
                    )
        ages = self.silence_s(now)
        if cfg.silence_s is not None:
            out.extend(self._silence_alerts(ages, cfg.silence_s))
        if cfg.idle_min is not None and not risk.killed:
            limit = cfg.silence_s if cfg.silence_s is not None else 30.0
            fresh = all(age <= limit for age in ages.values())
            idle_s = (now - max(self.started_ns, self.last_order_ns, self.last_fill_ns)) / _NS
            if fresh and idle_s >= cfg.idle_min * 60:
                fire(
                    "idle",
                    "idle",
                    cooldown_s=max(cfg.cooldown_s, cfg.idle_min * 60),
                    value=f"{idle_s / 60:.0f}",
                )
        return out

    def _silence_alerts(self, ages: dict[str, float], first_s: float) -> list[Alert]:
        """One alert per venue (every instrument of it silent) or per instrument (its venue
        still talks) and outage, at ``first_s`` and again at 5 min, 30 min and 2 h; a message
        when the data is back."""
        steps = [first_s] + [x for x in _SILENCE_STEPS_S if x > first_s]
        venues: dict[str, list[tuple[str, float]]] = {}
        for instrument, age in ages.items():
            venues.setdefault(instrument.split(":", 1)[0], []).append((instrument, age))
        silent: dict[str, tuple[float, dict[str, Any]]] = {}
        for venue, items in venues.items():
            down = [(i, a) for i, a in items if a > first_s]
            if len(down) == len(items):
                silent[f"venue:{venue}"] = (min(a for _, a in items), {"venue": venue})
            else:
                for instrument, age in down:
                    silent[f"instrument:{instrument}"] = (age, {"instrument": instrument})
        out: list[Alert] = []
        for key, (age, fields) in silent.items():
            self._silence_peak[key] = age
            level = sum(1 for step in steps if age >= step)
            if level > self._silence_fired.get(key, 0):
                self._silence_fired[key] = level
                scope = key.split(":", 1)[0]
                out.append(
                    Alert(
                        f"silence:{key}:{level}",
                        "silence_venue" if scope == "venue" else "silence",
                        {**fields, "value": _span(age)},
                        urgent=level >= 3,
                        dedupe_s=600.0 if scope == "venue" else 0.0,
                    )
                )
        for key in [k for k in self._silence_fired if k not in silent]:
            del self._silence_fired[key]
            peak = self._silence_peak.pop(key, 0.0)
            scope, _, name = key.partition(":")
            out.append(
                Alert(
                    f"silence_back:{key}",
                    "silence_back",
                    {"name": name, "value": _span(peak)},
                    dedupe_s=600.0 if scope == "venue" else 0.0,
                )
            )
        return out


def _span(seconds: float) -> str:
    """``45 s``, ``12 min`` or ``3.5 h``."""
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _corr(a: Sequence[float], b: Sequence[float]) -> float:
    n = min(len(a), len(b))
    if n < 3:
        return math.nan
    ma, mb = sum(a[:n]) / n, sum(b[:n]) / n
    sab = saa = sbb = 0.0
    for i in range(n):
        da, db = a[i] - ma, b[i] - mb
        sab += da * db
        saa += da * da
        sbb += db * db
    return sab / math.sqrt(saa * sbb) if saa > 0 and sbb > 0 else math.nan


def _reason(text: str) -> str:
    """A short class of a rejection reason (numbers dropped) for counting."""
    words = []
    for word in text.split():
        if any(ch.isdigit() for ch in word):
            break
        words.append(word)
        if len(words) == 5:
            break
    return " ".join(words) or "unspecified"
