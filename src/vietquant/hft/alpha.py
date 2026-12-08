"""Short-horizon alpha signals on an hft event tape, and their out-of-sample evaluation.

Signals (every value at sample time ``t`` uses only events with ``local_ts <= t``):

========================= ==============================================================
``ofi``                   best-level order-flow imbalance over a trailing window
                          (Cont, Kukanov and Stoikov 2014)
``ofi_ml``                the mean of the order-flow imbalances of the best ``levels`` levels
                          (Xu, Gould and Howison 2019)
``queue_imbalance``       ``(Qb - Qa) / (Qb + Qa)`` at the best level
``depth_imbalance``       the same over the best ``levels`` levels
``microprice``            micro-price minus mid, in ticks (Stoikov 2018), fitted on the
                          first ``fit_s`` seconds with :func:`vietquant.optimal.fit_microprice`
``trade_imbalance``       signed trade volume over a trailing window, scaled to ``[-1, 1]``
``hawkes``                buy-minus-sell intensity of a two-type exponential Hawkes process
                          fitted on the first ``fit_s`` seconds
                          (:func:`vietquant.pointprocess.fit_trade_sign_hawkes`)
``ref_lead``              how far a *reference* book (another venue or instrument) moved
                          over the trailing window beyond this book, in bps:
                          ``log(R_t / R_{t-w}) - log(M_t / M_{t-w})`` of the two mids; needs
                          ``ref_events`` and is not part of the default set
========================= ==============================================================

Sampling is on a **time grid** (``sample_ms``), not on the event clock: the book changes at
irregular times and event-time sampling over-weights bursts.  The grid starts when the book
first has both sides.  A signal that needs a fit (``microprice``, ``hawkes``) is ``NaN`` until
``fit_s`` seconds after the start: the model is fitted once, on events up to that time, and
used afterwards, so no value ever depends on a later event.  :func:`evaluate` then compares
each signal with the forward mid-price return at several horizons: the Spearman information
coefficient in contiguous folds with an embargo, a one-sided fold *t* test, and a hit rate
net of half the spread and the taker fee.

:class:`SignalEngine` is the sans-IO core (events and sample times in, signal values out, no
clock, no I/O), so the same code can run on a tape or on a live feed.

References:
    Cont, Kukanov and Stoikov (2014), *The Price Impact of Order Book Events*, Journal of
    Financial Econometrics 12(1), 47-88, doi:10.1093/jjfinec/nbt003.
    Xu, Gould and Howison (2019), *Multi-Level Order-Flow Imbalance in a Limit Order Book*,
    arXiv:1907.06230 (Market Microstructure and Liquidity 4, 1950011,
    doi:10.1142/S2382626619500114).
    Stoikov (2018), *The micro-price: a high-frequency estimator of future prices*,
    Quantitative Finance 18(12), 1959-1966, doi:10.1080/14697688.2018.1489139.
    Bacry, Mastromatteo and Muzy (2015), *Hawkes Processes in Finance*, Market Microstructure
    and Liquidity 1, 1550005, doi:10.1142/S2382626615500057.
"""

from __future__ import annotations

import heapq
import math
import random
from bisect import bisect_left, bisect_right, insort
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import TYPE_CHECKING

from vietquant import diagnostics as diag
from vietquant.hft import events as ev
from vietquant.hft.asset import HftAsset
from vietquant.hft.events import Event

if TYPE_CHECKING:
    from vietquant.optimal.microprice import MicroPriceModel

__all__ = [
    "REF_SIGNALS",
    "SIGNALS",
    "HorizonResult",
    "SignalConfig",
    "SignalEngine",
    "SignalPanel",
    "StudyResult",
    "TopBook",
    "audit_causality",
    "compute_signals",
    "decay_curve",
    "evaluate",
    "forward_returns_bps",
    "planted_events",
    "spearman",
]

SIGNALS = (
    "ofi",
    "ofi_ml",
    "queue_imbalance",
    "depth_imbalance",
    "microprice",
    "trade_imbalance",
    "hawkes",
)
REF_SIGNALS = ("ref_lead",)
"""Signals that need a reference tape (``compute_signals(..., ref_events=...)``)."""
_FITTED = ("microprice", "hawkes")
_NAN = math.nan
_NO_BID = 0
_NO_ASK = 1 << 62
_PROBE_COMPUTE = diag.probe(__name__, "compute_signals")
_PROBE_FIT = diag.probe(__name__, "fit")
_PROBE_EVALUATE = diag.probe(__name__, "evaluate")
_PROBE_SAMPLE = diag.probe(__name__, "sample")


# ------------------------------------------------------------------------------- order book
class TopBook:
    """Market-by-price book with sorted price lists, so the best ``n`` levels are cheap.

    The same rules as :class:`vietquant.hft.depth.Depth`: a bid at or above the best ask purges
    the asks it crosses (and the other way round), because a consistent feed never rests
    crossed, so those levels are stale.
    """

    __slots__ = ("_ap", "_bp", "asks", "bids")

    def __init__(self) -> None:
        self.bids: dict[int, int] = {}
        self.asks: dict[int, int] = {}
        self._bp: list[int] = []  # ascending
        self._ap: list[int] = []  # ascending

    def set_level(self, side: int, price: int, qty: int) -> None:
        """Set one level's absolute size (``0`` deletes it)."""
        if side > 0:
            levels, prices = self.bids, self._bp
        else:
            levels, prices = self.asks, self._ap
        if qty > 0:
            if price not in levels:
                insort(prices, price)
            levels[price] = qty
            if side > 0:
                if self._ap and price >= self._ap[0]:
                    cut = bisect_right(self._ap, price)
                    for p in self._ap[:cut]:
                        del self.asks[p]
                    del self._ap[:cut]
            elif self._bp and price <= self._bp[-1]:
                cut = bisect_left(self._bp, price)
                for p in self._bp[cut:]:
                    del self.bids[p]
                del self._bp[cut:]
        elif price in levels:
            del levels[price]
            del prices[bisect_left(prices, price)]

    def clear(self, side: int = 0) -> None:
        """Drop one side (``1`` bids, ``-1`` asks) or both (``0``)."""
        if side >= 0:
            self.bids.clear()
            self._bp.clear()
        if side <= 0:
            self.asks.clear()
            self._ap.clear()

    def top(self, n: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Best-first ``(price, qty)`` pairs per side, padded to ``n`` with empty levels
        (bids ``(0, 0)``, asks ``(2**62, 0)``)."""
        bids = [(p, self.bids[p]) for p in self._bp[: -n - 1 : -1]]
        asks = [(p, self.asks[p]) for p in self._ap[:n]]
        bids += [(_NO_BID, 0)] * (n - len(bids))
        asks += [(_NO_ASK, 0)] * (n - len(asks))
        return bids, asks


# ----------------------------------------------------------------------------------- config
@dataclass(frozen=True, slots=True)
class SignalConfig:
    """What to compute and how.

    ``sample_ms`` is the grid step; ``window_ms`` the trailing window of ``ofi``, ``ofi_ml`` and
    ``trade_imbalance`` (a multiple of ``sample_ms``); ``levels`` the depth of ``ofi_ml`` and
    ``depth_imbalance``; ``fit_s`` the calibration time of ``microprice`` and ``hawkes``.
    """

    signals: tuple[str, ...] = SIGNALS
    sample_ms: int = 100
    window_ms: int = 1000
    levels: int = 5
    fit_s: float = 300.0
    n_imbalance: int = 11
    max_spread_ticks: int = 3
    hawkes_method: str = "em"

    def __post_init__(self) -> None:
        object.__setattr__(self, "signals", tuple(self.signals))
        unknown = [s for s in self.signals if s not in SIGNALS and s not in REF_SIGNALS]
        if unknown or not self.signals:
            raise ValueError(
                f"signals must be a non-empty subset of {', '.join(SIGNALS + REF_SIGNALS)}"
            )
        if len(set(self.signals)) != len(self.signals):
            raise ValueError("signals must not repeat")
        if self.sample_ms < 1:
            raise ValueError("sample_ms must be a positive whole number")
        if self.window_ms < self.sample_ms or self.window_ms % self.sample_ms:
            raise ValueError("window_ms must be a positive multiple of sample_ms")
        if self.levels < 1:
            raise ValueError("levels must be at least 1")
        if not (math.isfinite(self.fit_s) and self.fit_s > 0.0):
            raise ValueError("fit_s must be positive")
        if self.hawkes_method not in ("em", "mle"):
            raise ValueError("hawkes_method must be 'em' or 'mle'")

    @property
    def step_ns(self) -> int:
        return self.sample_ms * 1_000_000

    @property
    def window_steps(self) -> int:
        return self.window_ms // self.sample_ms

    @property
    def fit_steps(self) -> int:
        return max(1, math.ceil(self.fit_s * 1000.0 / self.sample_ms - 1e-9))


@dataclass(slots=True)
class SignalPanel:
    """Signals sampled on a time grid, with the mid and spread they are judged against.

    ``times_ns[j]`` is the grid time (local clock), ``mid[j]`` the mid price in ticks and
    ``spread_ticks[j]`` the quoted spread (``NaN`` when a side is empty).  ``values[name][j]`` is
    the signal (``NaN`` while it is warming up, being fitted, or undefined).  ``notes`` says why
    a signal has no values (e.g. too few trades to fit a Hawkes process); ``fit`` holds what was
    fitted.
    """

    config: SignalConfig
    times_ns: list[int] = field(default_factory=list)
    mid: list[float] = field(default_factory=list)
    spread_ticks: list[float] = field(default_factory=list)
    values: dict[str, list[float]] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)
    fit: dict[str, dict[str, float]] = field(default_factory=dict)
    n_events: int = 0
    n_skipped: int = 0

    def __len__(self) -> int:
        return len(self.times_ns)

    @property
    def duration_s(self) -> float:
        return (self.times_ns[-1] - self.times_ns[0]) / 1e9 if len(self.times_ns) > 1 else 0.0


# --------------------------------------------------------------------------------- Hawkes
class _HawkesFilter:
    """Online intensities of a fitted exponential multivariate Hawkes process.

    ``state[i][j] = sum_{t_k^j <= t} exp(-beta_ij (t - t_k^j))``, so
    ``lambda_i(t) = mu_i + sum_j alpha_ij state[i][j]``.  Types: 0 buy, 1 sell.
    """

    __slots__ = ("alpha", "beta", "last", "mu", "state")

    def __init__(
        self, mu: Sequence[float], alpha: Sequence[Sequence[float]], beta: Sequence[Sequence[float]]
    ) -> None:
        self.mu = tuple(mu)
        self.alpha = tuple(tuple(r) for r in alpha)
        self.beta = tuple(tuple(r) for r in beta)
        self.state = [[0.0, 0.0], [0.0, 0.0]]
        self.last = 0.0

    def _decay(self, t: float) -> None:
        dt = t - self.last
        if dt > 0.0:
            for i in (0, 1):
                row, rate = self.state[i], self.beta[i]
                row[0] *= math.exp(-rate[0] * dt)
                row[1] *= math.exp(-rate[1] * dt)
            self.last = t

    def update(self, t: float, kind: int) -> None:
        """A trade of type ``kind`` (0 buy, 1 sell) at time ``t`` seconds."""
        self._decay(t)
        self.state[0][kind] += 1.0
        self.state[1][kind] += 1.0

    def intensities(self, t: float) -> tuple[float, float]:
        dt = max(t - self.last, 0.0)
        out = []
        for i in (0, 1):
            row, rate, jump = self.state[i], self.beta[i], self.alpha[i]
            out.append(
                self.mu[i]
                + jump[0] * row[0] * math.exp(-rate[0] * dt)
                + jump[1] * row[1] * math.exp(-rate[1] * dt)
            )
        return out[0], out[1]


# -------------------------------------------------------------------------------- engine
class SignalEngine:
    """Streaming computation of the signals of a :class:`SignalConfig`.

    Feed events in ``local_ts`` order with :meth:`on_event`; call :meth:`sample` at each grid
    time after every event with ``local_ts <=`` that time has been fed.  The first call that
    finds both sides of the book sets the origin of the grid (``origin_ns``); events before it
    are not counted in any window.  Not thread-safe; no I/O, no clock reads.
    """

    def __init__(self, config: SignalConfig | None = None) -> None:
        self.config = config or SignalConfig()
        cfg = self.config
        self._want = frozenset(cfg.signals)
        self._levels = cfg.levels if self._want & {"ofi_ml", "depth_imbalance"} else 1
        self._book = TopBook()
        self._bids: list[tuple[int, int]] = [(_NO_BID, 0)] * self._levels
        self._asks: list[tuple[int, int]] = [(_NO_ASK, 0)] * self._levels
        self.origin_ns: int | None = None
        self.n_events = 0
        self.n_skipped = 0
        self.notes: dict[str, str] = {}
        self.fit: dict[str, dict[str, float]] = {}
        self._step = 0
        # bucket accumulators (events since the previous sample)
        self._ofi = [0] * self._levels
        self._buy = 0
        self._sell = 0
        self._ofi_win: deque[tuple[list[int], int, int]] = deque()
        self._win_ofi = [0] * self._levels
        self._win_buy = 0
        self._win_sell = 0
        # fitted models (set at the sample ``fit_steps`` after the origin)
        self._fit_end_ns: int | None = None
        self._rows: list[tuple[int, int, int, int]] = []
        self._trades: list[tuple[float, int]] = []
        self._micro: MicroPriceModel | None = None
        self._hawkes: _HawkesFilter | None = None
        self._fit_done = not (self._want & set(_FITTED))
        self.fit_ns = 0  # time the last sample spent fitting, when diagnostics are on
        # reference book (``ref_lead``): best levels and the log mids of the window
        self._ref = TopBook() if "ref_lead" in self._want else None
        self._ref_hist: deque[tuple[float, float]] = deque()

    # ------------------------------------------------------------------ events
    def on_event(self, e: Event) -> None:
        """Apply one event (its ``local_ts`` is its time)."""
        kind = e.kind
        book = self._book
        if kind == ev.DEPTH or kind == ev.SNAPSHOT:
            if e.side == 0:
                self.n_skipped += 1
                return
            self.n_events += 1
            if self._affects(e.side, e.price):
                old_b, old_a = self._bids, self._asks
                book.set_level(e.side, e.price, e.qty)
                self._refresh(old_b, old_a)
            else:
                book.set_level(e.side, e.price, e.qty)
        elif kind == ev.CLEAR:
            self.n_events += 1
            old_b, old_a = self._bids, self._asks
            book.clear(e.side)
            self._refresh(old_b, old_a)
        elif kind == ev.TRADE:
            self.n_events += 1
            if self.origin_ns is None or e.side == 0:
                return
            if e.side > 0:
                self._buy += e.qty
            else:
                self._sell += e.qty
            if "hawkes" in self._want:
                kind_index = 0 if e.side > 0 else 1
                seconds = (e.local_ts - self.origin_ns) / 1e9
                if self._hawkes is not None:
                    self._hawkes.update(seconds, kind_index)
                elif not self._fit_done:
                    self._trades.append((seconds, kind_index))
            return
        else:
            self.n_skipped += 1  # market-by-order kinds are not used by these signals
            return
        if self.origin_ns is None and self._bids[0][1] > 0 and self._asks[0][1] > 0:
            self.origin_ns = e.local_ts
            self._fit_end_ns = e.local_ts + self.config.fit_steps * self.config.step_ns

    def on_ref_event(self, e: Event) -> None:
        """Apply one event of the reference book (only ``ref_lead`` uses it)."""
        book = self._ref
        if book is None:
            return
        kind = e.kind
        if (kind == ev.DEPTH or kind == ev.SNAPSHOT) and e.side != 0:
            book.set_level(e.side, e.price, e.qty)
        elif kind == ev.CLEAR:
            book.clear(e.side)

    def _affects(self, side: int, price: int) -> bool:
        """Whether a level change can alter the cached best levels (or cross the book)."""
        if side > 0:
            return price >= self._bids[-1][0] or price >= self._asks[0][0]
        return price <= self._asks[-1][0] or price <= self._bids[0][0]

    def _refresh(self, old_b: list[tuple[int, int]], old_a: list[tuple[int, int]]) -> None:
        new_b, new_a = self._book.top(self._levels)
        self._bids, self._asks = new_b, new_a
        if self.origin_ns is None:
            return
        if "ofi" in self._want or "ofi_ml" in self._want:
            acc = self._ofi
            for k in range(self._levels):
                (pb0, qb0), (pb1, qb1) = old_b[k], new_b[k]
                (pa0, qa0), (pa1, qa1) = old_a[k], new_a[k]
                flow = 0
                if pb1 >= pb0:
                    flow += qb1
                if pb1 <= pb0:
                    flow -= qb0
                if pa1 <= pa0:
                    flow -= qa1
                if pa1 >= pa0:
                    flow += qa0
                acc[k] += flow
        if (
            "microprice" in self._want
            and not self._fit_done
            and self._bids[0][1] > 0
            and self._asks[0][1] > 0
        ):
            row = (self._bids[0][0], self._asks[0][0], self._bids[0][1], self._asks[0][1])
            if not self._rows or self._rows[-1] != row:
                self._rows.append(row)

    # ------------------------------------------------------------------ sampling
    def sample(self, ts: int) -> tuple[float, float, dict[str, float]] | None:
        """Close the bucket ending at ``ts``: ``(mid, spread_ticks, values)``.

        ``None`` until the book has had both sides.  ``mid`` and ``spread_ticks`` are ``NaN``
        when a side is empty.  The first call only starts the grid.
        """
        if self.origin_ns is None:
            return None
        first = self._step == 0
        if first:
            self._ofi = [0] * self._levels
            self._buy = self._sell = 0
        else:
            self._ofi_win.append((self._ofi, self._buy, self._sell))
            for k, v in enumerate(self._ofi):
                self._win_ofi[k] += v
            self._win_buy += self._buy
            self._win_sell += self._sell
            if len(self._ofi_win) > self.config.window_steps:
                old, ob, os_ = self._ofi_win.popleft()
                for k, v in enumerate(old):
                    self._win_ofi[k] -= v
                self._win_buy -= ob
                self._win_sell -= os_
            self._ofi = [0] * self._levels
            self._buy = self._sell = 0
        self._step += 1
        if not self._fit_done and self._step - 1 >= self.config.fit_steps:
            self._fit_models()
        (bid, bq), (ask, aq) = self._bids[0], self._asks[0]
        two_sided = bq > 0 and aq > 0
        mid = (bid + ask) / 2.0 if two_sided else _NAN
        spread = float(ask - bid) if two_sided else _NAN
        warm = self._step - 1 >= self.config.window_steps
        if self._ref is not None:
            self._push_ref_mids(mid)
        out: dict[str, float] = {}
        for name in self.config.signals:
            out[name] = self._value(name, ts, two_sided, warm)
        return mid, spread, out

    def _push_ref_mids(self, mid: float) -> None:
        """Keep the log mids of this and the reference book over the window (``NaN`` when a
        side is empty)."""
        assert self._ref is not None
        bids, asks = self._ref.top(1)
        (rb, rbq), (ra, raq) = bids[0], asks[0]
        ref_mid = (rb + ra) / 2.0 if rbq > 0 and raq > 0 else _NAN
        hist = self._ref_hist
        hist.append(
            (
                math.log(mid) if mid == mid and mid > 0 else _NAN,
                math.log(ref_mid) if ref_mid == ref_mid and ref_mid > 0 else _NAN,
            )
        )
        if len(hist) > self.config.window_steps + 1:
            hist.popleft()

    def _value(self, name: str, ts: int, two_sided: bool, warm: bool) -> float:
        (bid, bq), (ask, aq) = self._bids[0], self._asks[0]
        if name == "ofi":
            return float(self._win_ofi[0]) if warm else _NAN
        if name == "ofi_ml":
            return sum(self._win_ofi) / self._levels if warm else _NAN
        if name == "queue_imbalance":
            return (bq - aq) / (bq + aq) if two_sided else _NAN
        if name == "depth_imbalance":
            b = sum(q for _, q in self._bids)
            a = sum(q for _, q in self._asks)
            return (b - a) / (b + a) if b + a > 0 else _NAN
        if name == "trade_imbalance":
            total = self._win_buy + self._win_sell
            if not warm:
                return _NAN
            return (self._win_buy - self._win_sell) / total if total else 0.0
        if name == "microprice":
            model = self._micro
            if model is None or not two_sided or ask <= bid:
                return _NAN
            try:
                return model.adjustment(
                    float(bid), float(ask), float(bq), float(aq), unseen="nearest"
                )
            except ValueError:
                return _NAN
        if name == "hawkes":
            filt = self._hawkes
            if filt is None or self.origin_ns is None:
                return _NAN
            lam_b, lam_s = filt.intensities((ts - self.origin_ns) / 1e9)
            total = lam_b + lam_s
            return (lam_b - lam_s) / total if total > 0.0 else _NAN
        if name == "ref_lead":
            hist = self._ref_hist
            if not warm or len(hist) <= self.config.window_steps:
                return _NAN
            (m0, r0), (m1, r1) = hist[0], hist[-1]
            return ((r1 - r0) - (m1 - m0)) * 1e4  # NaN propagates from an empty side
        raise ValueError(f"unknown signal {name!r}")

    # ------------------------------------------------------------------ fitting
    def _fit_models(self) -> None:
        """Fit the micro-price chain and the Hawkes process on what was seen so far."""
        self._fit_done = True
        started = _clock() if diag.enabled() else 0
        with _PROBE_FIT:
            if "microprice" in self._want:
                self._fit_microprice()
            if "hawkes" in self._want:
                self._fit_hawkes()
        self._rows = []
        self._trades = []
        if started:
            self.fit_ns = _clock() - started

    def _fit_microprice(self) -> None:
        from vietquant.optimal.microprice import fit_microprice

        cfg = self.config
        rows = self._rows
        try:
            model = fit_microprice(
                [float(r[0]) for r in rows],
                [float(r[1]) for r in rows],
                [float(r[2]) for r in rows],
                [float(r[3]) for r in rows],
                tick=1.0,
                n_imbalance=cfg.n_imbalance,
                max_spread_ticks=cfg.max_spread_ticks,
            )
        except (ValueError, ArithmeticError) as exc:
            diag.record_error(__name__, "fit_microprice", exc)
            self.notes["microprice"] = f"micro-price fit failed: {exc}"
            return
        self._micro = model
        self.fit["microprice"] = {
            "rows": float(len(rows)),
            "transitions": float(model.n_transitions),
            "states": float(len(model.adjustments)),
        }

    def _fit_hawkes(self) -> None:
        from vietquant.pointprocess.multivariate import fit_trade_sign_hawkes

        cfg = self.config
        times = [t for t, _ in self._trades]
        signs = [1 if k == 0 else -1 for _, k in self._trades]
        buys = signs.count(1)
        if buys < 20 or len(signs) - buys < 20:
            self.notes["hawkes"] = (
                f"Hawkes fit needs at least 20 buys and 20 sells in the first {cfg.fit_s:g} s; "
                f"got {buys} and {len(signs) - buys}"
            )
            return
        horizon = cfg.fit_steps * cfg.sample_ms / 1000.0
        try:
            fit, summary = fit_trade_sign_hawkes(times, signs, horizon, method=cfg.hawkes_method)
        except (ValueError, ArithmeticError) as exc:
            diag.record_error(__name__, "fit_hawkes", exc)
            self.notes["hawkes"] = f"Hawkes fit failed: {exc}"
            return
        model = fit.model
        if not model.is_stationary:
            self.notes["hawkes"] = "Hawkes fit is not stationary"
            return
        filt = _HawkesFilter(model.mu, model.alpha, model.beta)
        for t, kind in zip(times, (0 if s > 0 else 1 for s in signs), strict=True):
            filt.update(t, kind)
        self._hawkes = filt
        self.fit["hawkes"] = {
            "self_branching": summary.self_branching,
            "cross_branching": summary.cross_branching,
            "spectral_radius": summary.spectral_radius,
            "buys": float(buys),
            "sells": float(len(signs) - buys),
        }


def _in_local_order(events: Iterable[Event]) -> tuple[list[Event], int]:
    """Events with a local clock, in ``local_ts`` order (stable), and how many were dropped."""
    items = events if isinstance(events, list) else list(events)
    kept = [e for e in items if e.local_ts >= 0]
    if any(a.local_ts > b.local_ts for a, b in zip(kept, kept[1:], strict=False)):
        kept.sort(key=lambda e: e.local_ts)
    return kept, len(items) - len(kept)


def compute_signals(
    events: Iterable[Event],
    config: SignalConfig | None = None,
    *,
    ref_events: Iterable[Event] | None = None,
) -> SignalPanel:
    """Sample the signals of ``config`` every ``sample_ms`` over a tape.

    Events are used in ``local_ts`` order (what a strategy could have seen); events that exist
    only on the exchange clock (``local_ts < 0``) are ignored.  ``ref_events`` is the reference
    book of ``ref_lead`` (:mod:`vietquant.hft.reference`), replayed on the same local clock (at a
    tied stamp the traded event goes first).  The grid spans the traded tape.  Raises
    ``ValueError`` when the book never has both sides, or ``ref_lead`` has no reference.
    """
    cfg = config or SignalConfig()
    if ref_events is None and any(s in REF_SIGNALS for s in cfg.signals):
        raise ValueError("ref_lead needs a reference tape (ref_events)")
    engine = SignalEngine(cfg)
    panel = SignalPanel(cfg)
    panel.values = {name: [] for name in cfg.signals}
    ordered, dropped = _in_local_order(events)
    refs, _ = _in_local_order(ref_events) if ref_events is not None else ([], 0)
    stream = heapq.merge(
        ((e.local_ts, 0, k, e) for k, e in enumerate(ordered)),
        ((e.local_ts, 1, k, e) for k, e in enumerate(refs)),
    )
    timed = diag.enabled()
    step = cfg.step_ns
    next_ts: int | None = None

    def emit(ts: int) -> None:
        t0 = _clock() if timed else 0
        row = engine.sample(ts)
        if row is None:  # pragma: no cover - guarded by next_ts
            return
        mid, spread, values = row
        panel.times_ns.append(ts)
        panel.mid.append(mid)
        panel.spread_ticks.append(spread)
        for name, v in values.items():
            panel.values[name].append(v)
        if timed:
            _PROBE_SAMPLE.observe(max(0, _clock() - t0 - engine.fit_ns))  # the fit has its own
            engine.fit_ns = 0

    with _PROBE_COMPUTE:
        last_own = ordered[-1].local_ts if ordered else -1
        for ts, is_ref, _, e in stream:
            if ts > last_own:
                break  # the grid spans the traded tape
            if next_ts is not None:
                while next_ts < ts:
                    emit(next_ts)
                    next_ts += step
            if is_ref:
                engine.on_ref_event(e)
                continue
            engine.on_event(e)
            if next_ts is None and engine.origin_ns is not None:
                next_ts = engine.origin_ns
        if next_ts is not None and ordered:
            last = ordered[-1].local_ts
            while next_ts <= last:
                emit(next_ts)
                next_ts += step
    if engine.origin_ns is None:
        raise ValueError("the tape never has both sides of the book; nothing to sample")
    panel.notes = dict(engine.notes)
    panel.fit = {k: dict(v) for k, v in engine.fit.items()}
    panel.n_events = engine.n_events
    panel.n_skipped = engine.n_skipped + dropped
    diag.count(__name__, "events", engine.n_events)
    diag.count(__name__, "samples", len(panel.times_ns))
    if panel.n_skipped:
        diag.count(__name__, "events_skipped", panel.n_skipped)
    for name in cfg.signals:
        if name in panel.notes:
            diag.count(__name__, f"signal_unavailable.{name}")
    return panel


def _clock() -> int:
    import time

    return time.perf_counter_ns()


# ------------------------------------------------------------------------------ evaluation
def forward_returns_bps(panel: SignalPanel, horizon_ms: int) -> list[float]:
    """Forward mid return in basis points at ``horizon_ms`` after each grid time.

    ``NaN`` where the mid is missing at either end or the tape ends first.  The horizon must be
    a multiple of the grid step.  This is a **label**: it looks forward by construction and is
    only ever used to judge a signal, never to compute one.
    """
    step = panel.config.sample_ms
    if horizon_ms < step or horizon_ms % step:
        raise ValueError(f"horizon {horizon_ms} ms must be a positive multiple of {step} ms")
    k = horizon_ms // step
    mid = panel.mid
    n = len(mid)
    out = [_NAN] * n
    for j in range(n - k):
        a, b = mid[j], mid[j + k]
        if a == a and b == b and a > 0.0:
            out[j] = (b - a) / a * 1e4
    return out


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=values.__getitem__)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = mean
        i = j + 1
    return ranks


def _pearson(x: Sequence[float], y: Sequence[float]) -> float | None:
    n = len(x)
    if n < 3:
        return None
    mx, my = math.fsum(x) / n, math.fsum(y) / n
    sxx = math.fsum((a - mx) ** 2 for a in x)
    syy = math.fsum((b - my) ** 2 for b in y)
    if sxx <= 0.0 or syy <= 0.0:
        return None
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman rank correlation (average ranks for ties); ``None`` for fewer than 3 points or
    a constant series."""
    if len(x) != len(y):
        raise ValueError("series must have equal length")
    if len(x) < 3:
        return None
    return _pearson(_average_ranks(x), _average_ranks(y))


@dataclass(frozen=True, slots=True)
class HorizonResult:
    """One signal at one horizon.

    ``ic`` is the mean of the fold Spearman correlations between the signal and the forward mid
    return; ``fold_ics`` are the folds that had enough samples.  ``t_stat`` and ``p_value`` are
    a one-sided test that the mean fold IC is positive (Student *t*, ``len(fold_ics) - 1``
    degrees of freedom); ``None`` with fewer than 3 folds.  The hit rates are over the
    ``trade_fraction`` of samples (per fold) with the largest ``|signal|``: ``hit_gross`` the
    share of those that moved whose forward return had the signal's sign, ``hit_net`` the
    share of all of them whose gross return covered ``cost_bps`` (``legs`` times half the
    quoted spread plus the taker fee); ``mean_gross_bps`` and ``mean_net_bps`` are their
    mean returns.
    """

    signal: str
    horizon_ms: int
    n: int
    ic: float | None
    ic_pooled: float | None
    fold_ics: tuple[float, ...]
    t_stat: float | None
    p_value: float | None
    n_traded: int
    hit_gross: float | None
    hit_net: float | None
    mean_gross_bps: float | None
    mean_net_bps: float | None
    cost_bps: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "signal": self.signal,
            "horizon_ms": self.horizon_ms,
            "n": self.n,
            "ic": self.ic,
            "ic_pooled": self.ic_pooled,
            "fold_ics": list(self.fold_ics),
            "t_stat": self.t_stat,
            "p_value": self.p_value,
            "n_traded": self.n_traded,
            "hit_gross": self.hit_gross,
            "hit_net": self.hit_net,
            "mean_gross_bps": self.mean_gross_bps,
            "mean_net_bps": self.mean_net_bps,
            "cost_bps": self.cost_bps,
        }


@dataclass(frozen=True, slots=True)
class StudyResult:
    """The grid of :class:`HorizonResult` of a study and the rule that judges it.

    The rule (stated before the run): the verdict is ``supported`` when at least one signal at
    one horizon has a positive mean fold IC and a one-sided fold *t* test below
    ``alpha / n_tests`` (Bonferroni over every signal and horizon tried); ``inconclusive``
    when no cell had ``min_folds`` usable folds; otherwise ``not_supported``.  Costs are
    reported, not part of the verdict.
    """

    results: tuple[HorizonResult, ...]
    folds: int
    embargo_ms: int | None
    alpha: float
    n_tests: int
    min_folds: int
    min_fold_samples: int
    min_fold_horizons: int
    taker_fee_bps: float
    legs: int
    trade_fraction: float

    @property
    def threshold(self) -> float:
        return self.alpha / self.n_tests

    @property
    def passing(self) -> tuple[HorizonResult, ...]:
        thr = self.threshold
        return tuple(
            r
            for r in self.results
            if r.p_value is not None and r.ic is not None and r.ic > 0.0 and r.p_value < thr
        )

    @property
    def best(self) -> HorizonResult | None:
        """Cell with the largest *t* statistic among those that have one."""
        scored = [r for r in self.results if r.t_stat is not None]
        return max(scored, key=lambda r: r.t_stat or 0.0) if scored else None

    @property
    def verdict(self) -> str:
        if self.passing:
            return "supported"
        if any(r.p_value is not None for r in self.results):
            return "not_supported"
        return "inconclusive"

    def for_signal(self, signal: str) -> tuple[HorizonResult, ...]:
        return tuple(r for r in self.results if r.signal == signal)

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict,
            "folds": self.folds,
            "embargo_ms": self.embargo_ms,
            "alpha": self.alpha,
            "n_tests": self.n_tests,
            "threshold": self.threshold,
            "taker_fee_bps": self.taker_fee_bps,
            "legs": self.legs,
            "trade_fraction": self.trade_fraction,
            "results": [r.to_dict() for r in self.results],
        }


def decay_curve(result: StudyResult, signal: str) -> list[tuple[int, float | None]]:
    """``(horizon_ms, mean fold IC)`` of one signal, shortest horizon first."""
    return sorted(((r.horizon_ms, r.ic) for r in result.for_signal(signal)), key=lambda p: p[0])


def _fold_slices(first: int, last: int, folds: int) -> list[tuple[int, int]]:
    """Split grid indices ``first..last`` (inclusive) into ``folds`` contiguous blocks."""
    n = last - first + 1
    return [(first + n * k // folds, first + n * (k + 1) // folds) for k in range(folds)]


def _top_fraction(abs_values: list[float], fraction: float) -> float:
    ordered = sorted(abs_values)
    index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * (1.0 - fraction)) - 1))
    return ordered[index]


def evaluate(
    panel: SignalPanel,
    horizons_ms: Sequence[int],
    *,
    folds: int = 6,
    embargo_ms: int | None = None,
    taker_fee_bps: float = 0.0,
    legs: int = 1,
    trade_fraction: float = 0.2,
    alpha: float = 0.05,
    min_folds: int = 3,
    min_fold_samples: int = 50,
    min_fold_horizons: int = 10,
) -> StudyResult:
    """Judge every signal of ``panel`` at every horizon.

    The grid span of a signal (first to last sample where both it and the label exist) is cut
    into ``folds`` contiguous blocks.  Inside a block, the last ``max(horizon, embargo)`` ms of
    samples are dropped, so no forward-return window crosses into the next block, and so are
    the first ``embargo`` ms of every block after the first (``embargo_ms`` defaults to the
    horizon).  A fold is ignored when it keeps fewer than ``min_fold_samples`` samples or fewer
    than ``min_fold_horizons`` horizons of time: overlapping forward returns make a rank
    correlation over a few horizons biased towards negative values, so short folds are refused
    rather than read.  Signals are not trained on these folds: a fitted signal
    (``microprice``, ``hawkes``) was calibrated on events before its first value, so every fold
    is out of sample.  Raises ``ValueError`` on invalid arguments.
    """
    if folds < 2 or legs < 1 or not 0.0 < trade_fraction <= 1.0 or not 0.0 < alpha < 1.0:
        raise ValueError("need folds >= 2, legs >= 1, 0 < trade_fraction <= 1 and 0 < alpha < 1")
    if not horizons_ms:
        raise ValueError("at least one horizon is required")
    if embargo_ms is not None and embargo_ms < 0:
        raise ValueError("embargo_ms must not be negative")
    if not (math.isfinite(taker_fee_bps) and taker_fee_bps >= -100.0):
        raise ValueError("taker_fee_bps must be a finite number of basis points")
    from vietquant.stats.distributions import t_sf

    step = panel.config.sample_ms
    names = [n for n in panel.config.signals if n in panel.values]
    out: list[HorizonResult] = []
    with _PROBE_EVALUATE:
        for h in horizons_ms:
            fwd = forward_returns_bps(panel, int(h))
            h_steps = int(h) // step
            emb_steps = h_steps if embargo_ms is None else -(-embargo_ms // step)
            cell = _Cell(
                folds=folds,
                head_trim=emb_steps,
                tail_trim=max(h_steps, emb_steps),
                min_members=max(min_fold_samples, min_fold_horizons * h_steps),
                min_folds=min_folds,
                fee_bps=taker_fee_bps,
                legs=legs,
                trade_fraction=trade_fraction,
                t_sf=t_sf,
            )
            for name in names:
                out.append(_evaluate_cell(panel, name, int(h), fwd, cell))
    diag.count(__name__, "evaluated_cells", len(out))
    return StudyResult(
        tuple(out),
        folds,
        embargo_ms,
        alpha,
        len(names) * len(horizons_ms),
        min_folds,
        min_fold_samples,
        min_fold_horizons,
        taker_fee_bps,
        legs,
        trade_fraction,
    )


@dataclass(frozen=True, slots=True)
class _Cell:
    folds: int
    head_trim: int
    tail_trim: int
    min_members: int
    min_folds: int
    fee_bps: float
    legs: int
    trade_fraction: float
    t_sf: Callable[[float, float], float]


def _evaluate_cell(
    panel: SignalPanel, name: str, horizon_ms: int, fwd: list[float], rules: _Cell
) -> HorizonResult:
    sig = panel.values[name]
    valid = [j for j in range(len(sig)) if sig[j] == sig[j] and fwd[j] == fwd[j]]
    none = (None,) * 5
    empty = HorizonResult(name, horizon_ms, 0, None, None, (), None, None, 0, *none)
    if len(valid) < rules.folds:
        return empty
    ics: list[float] = []
    xs_all: list[float] = []
    ys_all: list[float] = []
    traded = wins = losses = covered = 0
    gross_sum = net_sum = cost_sum = 0.0
    n_total = 0
    pos = 0
    for k, (a, b) in enumerate(_fold_slices(valid[0], valid[-1], rules.folds)):
        lo = a + (rules.head_trim if k > 0 else 0)
        hi = b - rules.tail_trim
        while pos < len(valid) and valid[pos] < lo:
            pos += 1
        members = []
        while pos < len(valid) and valid[pos] < b:
            if valid[pos] < hi:
                members.append(valid[pos])
            pos += 1
        if len(members) < rules.min_members:
            continue
        x = [sig[j] for j in members]
        y = [fwd[j] for j in members]
        rho = spearman(x, y)
        if rho is None:
            continue
        ics.append(rho)
        xs_all.extend(x)
        ys_all.extend(y)
        n_total += len(members)
        cut = _top_fraction([abs(v) for v in x], rules.trade_fraction)
        for j, s in zip(members, x, strict=True):
            if s == 0.0 or abs(s) < cut:
                continue
            spread, mid = panel.spread_ticks[j], panel.mid[j]
            half = 0.5 * spread / mid * 1e4 if spread == spread and mid > 0.0 else 0.0
            cost = rules.legs * (half + rules.fee_bps)
            gross = fwd[j] if s > 0.0 else -fwd[j]
            traded += 1
            gross_sum += gross
            net_sum += gross - cost
            cost_sum += cost
            wins += gross > 0.0
            losses += gross < 0.0
            covered += gross - cost > 0.0
    if not ics:
        return empty
    mean_ic = math.fsum(ics) / len(ics)
    t_stat = p_value = None
    if len(ics) >= rules.min_folds:
        var = math.fsum((v - mean_ic) ** 2 for v in ics) / (len(ics) - 1)
        if var > 0.0:
            t_stat = mean_ic / math.sqrt(var / len(ics))
            p_value = rules.t_sf(t_stat, len(ics) - 1)
        else:
            t_stat = math.inf if mean_ic > 0 else (-math.inf if mean_ic < 0 else 0.0)
            p_value = 0.0 if mean_ic > 0 else 1.0
    return HorizonResult(
        name,
        horizon_ms,
        n_total,
        mean_ic,
        spearman(xs_all, ys_all),
        tuple(ics),
        t_stat,
        p_value,
        traded,
        wins / (wins + losses) if wins + losses else None,
        covered / traded if traded else None,
        gross_sum / traded if traded else None,
        net_sum / traded if traded else None,
        cost_sum / traded if traded else None,
    )


# ----------------------------------------------------------------------------- causality audit
def audit_causality(
    events: Iterable[Event],
    panel: SignalPanel,
    *,
    fraction: float = 0.5,
    ref_events: Iterable[Event] | None = None,
) -> list[str]:
    """Check that ``panel`` does not look ahead: recompute it on the tape cut at ``fraction`` of
    its length and compare every sample up to the cut.

    A signal at time ``t`` that uses only events with ``local_ts <= t`` is identical whether or
    not later events exist.  Returns the problems found (an empty list means the audit passed).
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be between 0 and 1")
    if not panel.times_ns:
        return ["the panel has no samples"]
    ordered, _ = _in_local_order(events)
    first, last = ordered[0].local_ts, ordered[-1].local_ts
    cut = first + int((last - first) * fraction)
    refs = None if ref_events is None else [e for e in ref_events if 0 <= e.local_ts <= cut]
    head = [e for e in ordered if e.local_ts <= cut]
    try:
        again = compute_signals(head, panel.config, ref_events=refs)
    except ValueError as exc:
        return [f"the cut tape cannot be sampled: {exc}"]
    problems: list[str] = []
    n = len(again.times_ns)
    if again.times_ns != panel.times_ns[:n]:
        return ["sample times differ between the cut tape and the full tape"]
    for label, a, b in (
        ("mid", again.mid, panel.mid),
        ("spread_ticks", again.spread_ticks, panel.spread_ticks),
        *((name, again.values[name], panel.values[name]) for name in panel.config.signals),
    ):
        for j in range(n):
            x, y = a[j], b[j]
            if not (x == y or (x != x and y != y)):
                problems.append(f"{label} at sample {j} changes when later events are removed")
                break
    diag.count(__name__, "causality_audits")
    if problems:
        diag.count(__name__, "causality_failures", len(problems))
    return problems


# --------------------------------------------------------------------- synthetic planted tape
def planted_events(
    *,
    seed: int = 0,
    duration_s: float = 300.0,
    strength: float = 0.4,
    step_ms: int = 100,
    persistence: float = 0.9,
    move_prob: float = 0.35,
    base_qty: int = 100,
    trade_prob: float = 0.5,
    latency_ns: int = 1_000_000,
    initial_price: str = "100.00",
) -> tuple[HftAsset, list[Event]]:
    """Seeded L2 tape whose book imbalance is a known predictor of the next mid moves.

    A hidden state ``I`` (AR(1), standard deviation about 0.5, range ``[-0.95, 0.95]``) sets
    the sizes of the three best levels of each side (more on the bid when ``I > 0``) and the
    share of buy trades.  At each ``step_ms`` the mid moves one tick with probability
    ``move_prob``, up with probability ``0.5 + strength * I`` where ``I`` is the state shown on
    the **previous** step.  ``strength = 0`` is a pure random walk: the same book and trade
    features, no predictive power.  Same arguments, same tape.  The spread is two ticks.
    """
    if not 0.0 <= strength <= 1.0 or not 0.0 <= persistence < 1.0:
        raise ValueError("need 0 <= strength <= 1 and 0 <= persistence < 1")
    asset = HftAsset(symbol="PLANTED", tick_size=Decimal("0.01"), lot_size=Decimal(1))
    rng = random.Random(seed)
    step_ns = step_ms * 1_000_000
    bid = int(Decimal(initial_price) / asset.tick_size)
    imb = 0.0
    depth = 3
    prev: dict[int, dict[int, int]] = {1: {}, -1: {}}
    events: list[Event] = []
    noise = math.sqrt(1.0 - persistence**2) * 0.5
    for k in range(max(1, int(duration_s * 1000 / step_ms))):
        ts = (k + 1) * step_ns
        if k and rng.random() < move_prob:
            p_up = min(0.95, max(0.05, 0.5 + strength * imb))
            bid += 1 if rng.random() < p_up else -1
        imb = max(-0.95, min(0.95, persistence * imb + noise * rng.gauss(0.0, 1.0)))
        book: dict[int, dict[int, int]] = {1: {}, -1: {}}
        for lvl in range(depth):
            skew = imb * 0.8**lvl
            book[1][bid - lvl] = max(1, round(base_qty * (1.0 + skew) * (0.7 + 0.6 * rng.random())))
            book[-1][bid + 2 + lvl] = max(
                1, round(base_qty * (1.0 - skew) * (0.7 + 0.6 * rng.random()))
            )
        for side in (1, -1):
            old, new = prev[side], book[side]
            for price in sorted(set(old) | set(new)):
                qty = new.get(price, 0)
                if old.get(price, 0) != qty:
                    events.append(
                        ev.depth_event(ts, ts + latency_ns, side, price, qty, snapshot=not k)
                    )
            prev[side] = new
        for _ in range(2):
            if rng.random() < trade_prob:
                when = ts + int((0.05 + 0.9 * rng.random()) * step_ns)
                buy = rng.random() < 0.5 + 0.3 * imb
                price = bid + 2 if buy else bid
                events.append(
                    ev.trade_event(
                        when,
                        when + latency_ns,
                        ev.BUY if buy else ev.SELL,
                        price,
                        rng.randint(1, 5),
                    )
                )
    events.sort(key=lambda e: (e.local_ts, 0 if e.kind != ev.TRADE else 1))
    return asset, events
