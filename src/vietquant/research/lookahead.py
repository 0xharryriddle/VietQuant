"""Strategy audits: does user code peek at the future, and do its indicators depend on warm-up?

The engine is causal, but strategy code can still leak: a signal panel precomputed from the whole
sample (``shift(-1)``, full-sample z-scores, global maxima) or a closure over data that goes
beyond ``ctx.ts_ns``.  Two audits follow freqtrade's commands ``lookahead-analysis`` and
``recursive-analysis`` (https://www.freqtrade.io/en/stable/lookahead-analysis/,
https://www.freqtrade.io/en/stable/recursive-analysis/):

:func:`audit_lookahead`
    Run the backtest on all the data and record, per timestamp, the orders the strategy submits
    and the values it passes to ``ctx.record``.  Re-run it on data truncated at sampled decision
    times ``t`` (same config, a fresh strategy built from the truncated data) and compare the
    decisions at ``t``.  Causal code behaves identically; a difference means the decision at ``t``
    used information after ``t``.  The strategy factory receives the data of each run, so
    strategies that precompute from ``data`` are audited on what they would have seen.

:func:`audit_recursive`
    Compute a feature at evaluation timestamps from a window of only ``startup`` bars and compare
    it with the value computed from the full history.  Recursive indicators (EMA, RSI, ...) keep
    a memory of the start of the window; the deviation shrinks with the warm-up length.  A
    feature is *biased* when it deviates beyond ``tolerance`` at the strategy's declared
    ``warmup``.

What it cannot see: leakage that does not change when the data after ``t`` is removed, for
example a signal file that was produced offline from a model trained on the future; use a
purged walk-forward for that.  Truncation keeps the same instruments, so decisions are compared
only from the first timestamp at which every symbol has started; backward-adjusted prices
(corporate actions) are correct only if the factory applies the adjustment to the data it is
given, as of that data's last date.
"""

from __future__ import annotations

import inspect
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.orders import OrderSpec
from vietquant.backtest.strategy import Context, OrderSink, Strategy
from vietquant.core.domain import Fill, Instrument, OrderType, Side, TimeInForce, from_ns
from vietquant.data.bars import MarketData

StrategyFactory = Callable[..., Strategy]
FeatureFn = Callable[[MarketData], Mapping[str, float]]

DEFAULT_STARTUPS = (50, 100, 200, 500, 1000)


# ---------------------------------------------------------------------------- recording


@dataclass(frozen=True, slots=True)
class OrderTrace:
    """One order request as the strategy made it (signed quantity, not yet conformed)."""

    symbol: str
    quantity: Decimal  # signed
    type: str
    limit: Decimal | None
    tag: str
    kind: str  # "entry" opens or adds to a position, "exit" reduces it


@dataclass(slots=True)
class DecisionLog:
    """Decisions per timestamp: the orders submitted and the values recorded."""

    orders: dict[int, list[OrderTrace]] = field(default_factory=dict)
    records: dict[int, dict[str, float]] = field(default_factory=dict)


class _Tap:
    """Order channel that logs ``submit`` and ``record`` and forwards everything."""

    def __init__(self, sink: OrderSink, ctx: Context, log: DecisionLog) -> None:
        self._sink, self._ctx, self._log = sink, ctx, log

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sink, name)

    def submit(
        self,
        symbol: str,
        side: Side,
        quantity: Decimal,
        limit_price: Decimal | None,
        tif: TimeInForce,
        tag: str,
        order_type: OrderType = OrderType.MARKET,
        spec: OrderSpec | None = None,
    ) -> int:
        ctx = self._ctx
        held = ctx.portfolio.position(symbol).quantity
        signed = quantity * side.sign
        reduce = spec is not None and spec.reduce_only
        kind = "exit" if reduce or not (held == 0 or (held > 0) == (signed > 0)) else "entry"
        order_id = self._sink.submit(
            symbol, side, quantity, limit_price, tif, tag, order_type, spec
        )
        kind_name = OrderType.LIMIT if limit_price is not None else order_type
        self._log.orders.setdefault(ctx.ts_ns, []).append(
            OrderTrace(symbol, signed, kind_name.value, limit_price, tag, kind)
        )
        return order_id

    def record(self, ts_ns: int, values: Mapping[str, float]) -> None:
        self._log.records.setdefault(ts_ns, {}).update(values)
        self._sink.record(ts_ns, values)


class _Recorder(Strategy):
    """Runs ``inner`` and logs its decisions."""

    name = "audit_recorder"

    def __init__(self, inner: Strategy, log: DecisionLog) -> None:
        super().__init__()
        self.inner, self.log = inner, log
        self._bar_ts: int | None = None

    def _wrap(self, ctx: Context) -> Context:
        return ctx.with_sink(_Tap(ctx.sink, ctx, self.log), owner=self.inner)  # type: ignore[arg-type]

    def _vq_wrap_inner(self, ctx: Context) -> Context:
        return self._wrap(ctx)

    def on_start(self, ctx: Context) -> None:
        self._bar_ts = None
        self.inner.on_start(self._wrap(ctx))

    def on_bar(self, ctx: Context) -> None:
        self._bar_ts = ctx.ts_ns
        self.inner.on_bar(self._wrap(ctx))

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        # a fill after this bar's on_bar is the engine's end-of-data delisting close: not a decision
        after_bar = self._bar_ts == ctx.ts_ns
        self.inner.on_fill(ctx if after_bar else self._wrap(ctx), fill)

    def on_end(self, ctx: Context) -> None:
        self.inner.on_end(ctx)


def _build(factory: StrategyFactory | Strategy, data: MarketData) -> Strategy:
    if isinstance(factory, Strategy):
        return factory
    try:
        parameters = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        parameters = {}
    required = [
        p
        for p in parameters.values()
        if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    strategy = factory(data) if required else factory()
    if not isinstance(strategy, Strategy):
        raise ValueError("strategy_factory must return a Strategy")
    return strategy


def record_decisions(
    factory: StrategyFactory | Strategy,
    data: MarketData,
    instruments: Mapping[str, Instrument],
    config: BacktestConfig,
) -> DecisionLog:
    """Backtest ``data`` with a fresh strategy and return its logged decisions."""
    log = DecisionLog()
    run_backtest(data, instruments, _Recorder(_build(factory, data), log), config)
    return log


def truncate(
    data: MarketData, config: BacktestConfig, end_ns: int
) -> tuple[MarketData, BacktestConfig]:
    """``data`` up to ``end_ns`` inclusive and a config that only names symbols still present."""
    cut = data.between(data.timeline[0], end_ns)
    symbols = set(cut.symbols)
    return cut, replace(
        config,
        markets={s: r for s, r in config.markets.items() if s in symbols},
        benchmark=config.benchmark if config.benchmark in symbols else None,
        corporate_actions=tuple(a for a in config.corporate_actions if a.symbol in symbols),
    )


# ---------------------------------------------------------------------------- lookahead


@dataclass(frozen=True, slots=True)
class Difference:
    """A decision that changed when the future was removed."""

    ts_ns: int
    field: str  # "orders" or the name of a recorded series
    category: str  # "entry", "exit" or "quiet"
    full: object
    truncated: object

    @property
    def time(self) -> str:
        return from_ns(self.ts_ns).isoformat()


@dataclass(frozen=True, slots=True)
class FieldBias:
    """A recorded series (or ``"orders"``) that differs, with its first offending timestamp."""

    field: str
    first_ts_ns: int
    count: int

    @property
    def first_time(self) -> str:
        return from_ns(self.first_ts_ns).isoformat()


@dataclass(frozen=True, slots=True)
class LookaheadReport:
    status: str  # "pass", "biased" or "inconclusive"
    message: str
    n_decision_times: int
    n_order_times: int
    n_sampled: int
    n_runs: int
    biased_entry_signals: int
    biased_exit_signals: int
    biased_quiet: int
    biased_fields: tuple[FieldBias, ...]
    differences: tuple[Difference, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "message": self.message,
            "n_decision_times": self.n_decision_times,
            "n_order_times": self.n_order_times,
            "n_sampled": self.n_sampled,
            "n_runs": self.n_runs,
            "biased_entry_signals": self.biased_entry_signals,
            "biased_exit_signals": self.biased_exit_signals,
            "biased_quiet": self.biased_quiet,
            "biased_fields": [
                {"field": b.field, "first_time": b.first_time, "count": b.count}
                for b in self.biased_fields
            ],
            "differences": [
                {
                    "time": d.time,
                    "field": d.field,
                    "category": d.category,
                    "full": _plain(d.full),
                    "truncated": _plain(d.truncated),
                }
                for d in self.differences[:50]
            ],
        }

    def __str__(self) -> str:
        lines = [
            f"lookahead audit: {self.status.upper()} - {self.message}",
            f"  sampled {self.n_sampled} of {self.n_decision_times} decision times "
            f"({self.n_order_times} with orders), {self.n_runs} backtests",
            f"  biased entry signals {self.biased_entry_signals}, "
            f"exit signals {self.biased_exit_signals}, quiet times {self.biased_quiet}",
        ]
        for bias in self.biased_fields:
            lines.append(
                f"  field {bias.field}: first differs at {bias.first_time} ({bias.count}x)"
            )
        return "\n".join(lines)


def _plain(value: object) -> object:
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, OrderTrace):
        return {
            "symbol": value.symbol,
            "quantity": str(value.quantity),
            "type": value.type,
            "limit": None if value.limit is None else str(value.limit),
            "tag": value.tag,
            "kind": value.kind,
        }
    return value


def _close(a: float, b: float, tolerance: float) -> bool:
    return math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance)


def _compare(ts: int, full: DecisionLog, cut: DecisionLog, tolerance: float) -> list[Difference]:
    out = []
    a, b = full.orders.get(ts, []), cut.orders.get(ts, [])
    kinds = {o.kind for o in (*a, *b)}
    category = "entry" if "entry" in kinds else "exit" if kinds else "quiet"
    if a != b:
        out.append(Difference(ts, "orders", category, tuple(a), tuple(b)))
    ra, rb = full.records.get(ts, {}), cut.records.get(ts, {})
    for name in sorted(set(ra) | set(rb)):
        x, y = ra.get(name), rb.get(name)
        if x is None or y is None or not _close(x, y, tolerance):
            out.append(Difference(ts, name, category, x, y))
    return out


def audit_lookahead(
    strategy_factory: StrategyFactory | Strategy,
    data: MarketData,
    instruments: Mapping[str, Instrument],
    config: BacktestConfig,
    *,
    n_signals: int = 20,
    n_quiet: int | None = None,
    min_signals: int = 5,
    seed: int = 0,
    tolerance: float = 1e-9,
) -> LookaheadReport:
    """Freqtrade-style lookahead analysis of one strategy.

    ``strategy_factory(data)`` (or ``factory()``) must return a **fresh** strategy built from the
    data of the run it is for.  ``n_signals`` timestamps with orders and ``n_quiet`` (default
    ``max(1, n_signals // 4)``) timestamps without orders are sampled with ``seed`` from the
    decision times at which every symbol has started; each costs one truncated backtest.  Orders
    are compared exactly, recorded values to ``tolerance`` (relative and absolute).

    Status ``"biased"`` if any sampled decision differs; ``"inconclusive"`` if none differs but the
    full run has fewer than ``min_signals`` timestamps with orders; else ``"pass"``."""
    for name, value in (("n_signals", n_signals), ("min_signals", min_signals)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not (math.isfinite(tolerance) and tolerance >= 0):
        raise ValueError("tolerance must be a finite nonnegative number")
    quiet_count = max(1, n_signals // 4) if n_quiet is None else n_quiet
    if isinstance(quiet_count, bool) or not isinstance(quiet_count, int) or quiet_count < 0:
        raise ValueError("n_quiet must be a nonnegative integer")
    full = record_decisions(strategy_factory, data, instruments, config)
    timeline = data.timeline
    gate = max(data.rows(s)[0].ts_ns for s in data.symbols)
    decision_times = [t for t in timeline[:-1] if t >= gate]
    ordered = [t for t in decision_times if full.orders.get(t)]
    quiet = [t for t in decision_times if not full.orders.get(t)]
    rng = random.Random(seed)
    sampled = sorted(
        [
            *rng.sample(ordered, min(n_signals, len(ordered))),
            *rng.sample(quiet, min(quiet_count, len(quiet))),
        ]
    )
    differences: list[Difference] = []
    for ts in sampled:
        cut_data, cut_config = truncate(data, config, ts)
        cut = record_decisions(strategy_factory, cut_data, instruments, cut_config)
        differences.extend(_compare(ts, full, cut, tolerance))
    by_field: dict[str, list[int]] = {}
    for d in differences:
        by_field.setdefault(d.field, []).append(d.ts_ns)
    biased_fields = tuple(
        FieldBias(name, min(times), len(times)) for name, times in sorted(by_field.items())
    )

    def count(category: str) -> int:
        return len({d.ts_ns for d in differences if d.category == category})

    if differences:
        status, message = (
            "biased",
            "decisions changed when data after the decision time was removed",
        )
    elif len(ordered) < min_signals:
        status = "inconclusive"
        message = f"only {len(ordered)} timestamps with orders (min_signals={min_signals})"
    else:
        status, message = "pass", "no sampled decision depends on later data"
    return LookaheadReport(
        status,
        message,
        len(decision_times),
        len(ordered),
        len(sampled),
        len(sampled) + 1,
        count("entry"),
        count("exit"),
        count("quiet"),
        biased_fields,
        tuple(differences),
    )


# ---------------------------------------------------------------------------- recursive


@dataclass(frozen=True, slots=True)
class FieldRecursion:
    """How one feature depends on warm-up length."""

    field: str
    deviation_pct: dict[int, float]  # startup -> largest relative deviation (%) over the points
    min_safe_startup: int | None  # smallest startup from which every longer one is within tolerance
    biased: bool  # deviates beyond tolerance at the declared warmup
    first_ts_ns: int | None  # first evaluation timestamp at which the warmup deviates


@dataclass(frozen=True, slots=True)
class RecursiveReport:
    status: str  # "pass" or "biased"
    warmup: int
    startups: tuple[int, ...]
    tolerance: float
    eval_ts_ns: tuple[int, ...]
    fields: tuple[FieldRecursion, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "warmup": self.warmup,
            "startups": list(self.startups),
            "tolerance": self.tolerance,
            "eval_times": [from_ns(t).isoformat() for t in self.eval_ts_ns],
            "fields": [
                {
                    "field": f.field,
                    "deviation_pct": {str(k): v for k, v in f.deviation_pct.items()},
                    "min_safe_startup": f.min_safe_startup,
                    "biased": f.biased,
                    "first_time": None
                    if f.first_ts_ns is None
                    else from_ns(f.first_ts_ns).isoformat(),
                }
                for f in self.fields
            ],
        }

    def __str__(self) -> str:
        head = " ".join(f"{s:>9}" for s in self.startups)
        lines = [
            f"recursive audit: {self.status.upper()} (warmup {self.warmup}, "
            f"tolerance {self.tolerance:g}, {len(self.eval_ts_ns)} evaluation points)",
            f"  {'field':<24}{head}   safe_from  biased",
        ]
        for f in self.fields:
            cells = " ".join(f"{f.deviation_pct.get(s, math.nan):>8.4f}%" for s in self.startups)
            safe = "-" if f.min_safe_startup is None else str(f.min_safe_startup)
            first = "" if f.first_ts_ns is None else f" first {from_ns(f.first_ts_ns).isoformat()}"
            lines.append(
                f"  {f.field:<24}{cells}   {safe:>9}  {'YES' if f.biased else 'no'}{first}"
            )
        return "\n".join(lines)


def indicator_feature(indicator: Callable[..., Any], *args: Any, field: str = "close") -> FeatureFn:
    """Feature function for :func:`audit_recursive` from a list-in/list-out indicator such as
    ``vietquant.features.indicators.ema``: ``indicator_feature(ema, 20)`` evaluates
    ``ema(closes, 20)`` per symbol and returns its last value as ``"<symbol>"`` (a tuple-valued
    indicator gives ``"<symbol>[i]"``).  ``None``/NaN values are left out."""

    def feature(window: MarketData) -> dict[str, float]:
        out: dict[str, float] = {}
        for symbol in window.symbols:
            _, values = window.series(symbol, field)
            result = indicator([float(v) for v in values], *args)
            parts = result if isinstance(result, tuple) else (result,)
            for i, part in enumerate(parts):
                last = part[-1] if len(part) else None
                if last is not None and math.isfinite(last):
                    out[symbol if len(parts) == 1 else f"{symbol}[{i}]"] = float(last)
        return out

    return feature


def strategy_feature(
    strategy_factory: StrategyFactory | Strategy,
    instruments: Mapping[str, Instrument],
    config: BacktestConfig,
) -> FeatureFn:
    """Feature function that backtests a strategy on the window and returns the values it
    recorded with ``ctx.record`` at the window's last timestamp."""

    def feature(window: MarketData) -> dict[str, float]:
        cut_config = truncate(window, config, window.timeline[-1])[1]
        log = record_decisions(strategy_factory, window, instruments, cut_config)
        return dict(log.records.get(window.timeline[-1], {}))

    return feature


def audit_recursive(
    feature_fn: FeatureFn,
    data: MarketData,
    *,
    warmup: int,
    startups: Sequence[int] = DEFAULT_STARTUPS,
    n_points: int = 5,
    tolerance: float = 1e-4,
) -> RecursiveReport:
    """Freqtrade-style recursive analysis of ``feature_fn(window) -> {name: value at last bar}``.

    At ``n_points`` evenly spaced evaluation bars ``e`` (from the first with enough history for
    the longest ``startup`` to the last bar) the feature is computed from the full history up to
    ``e`` (the reference) and from a window of the latest ``s`` timeline bars for each ``s`` in
    ``startups`` plus ``warmup``.  A field deviates at ``s`` when
    ``|v - ref| > tolerance * max(|ref|, 1e-12)`` or when it is missing from the window.  The
    field is *biased* if it deviates at ``warmup`` at any point; ``first_ts_ns`` is the earliest
    such evaluation timestamp.  Startups longer than the data are dropped."""
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 1:
        raise ValueError("warmup must be a positive integer")
    if isinstance(n_points, bool) or not isinstance(n_points, int) or n_points < 1:
        raise ValueError("n_points must be a positive integer")
    if not (math.isfinite(tolerance) and tolerance >= 0):
        raise ValueError("tolerance must be a finite nonnegative number")
    timeline = data.timeline
    n = len(timeline)
    if warmup >= n:
        raise ValueError(f"warmup {warmup} needs more than {n} bars")
    used = sorted({int(s) for s in (*startups, warmup) if 0 < int(s) < n})
    top = used[-1]
    points = sorted(
        {round(top + (n - 1 - top) * k / max(n_points - 1, 1)) for k in range(n_points)}
    )
    deviations: dict[str, dict[int, float]] = {}
    exceeded: dict[str, dict[int, bool]] = {}
    first_bad: dict[str, int] = {}
    names: set[str] = set()
    for e in points:
        reference = dict(feature_fn(data.between(timeline[0], timeline[e])))
        names |= set(reference)
        for s in used:
            window = dict(feature_fn(data.between(timeline[e - s + 1], timeline[e])))
            names |= set(window)
            for name in set(reference) | set(window):
                ref, val = reference.get(name), window.get(name)
                if ref is None or val is None:
                    dev, bad = math.inf, True
                else:
                    scale = max(abs(ref), 1e-12)
                    dev = abs(val - ref) / scale
                    bad = abs(val - ref) > tolerance * scale
                slot = deviations.setdefault(name, {})
                slot[s] = max(slot.get(s, 0.0), dev)
                flag = exceeded.setdefault(name, {})
                flag[s] = flag.get(s, False) or bad
                if s == warmup and bad:
                    first_bad.setdefault(name, timeline[e])
    fields = []
    for name in sorted(names):
        flags = exceeded.get(name, {})
        safe = None
        for s in reversed(used):
            if flags.get(s, True):
                break
            safe = s
        fields.append(
            FieldRecursion(
                name,
                {s: dev * 100 for s, dev in sorted(deviations.get(name, {}).items())},
                safe,
                flags.get(warmup, True),
                first_bad.get(name),
            )
        )
    status = "biased" if any(f.biased for f in fields) else "pass"
    return RecursiveReport(
        status, warmup, tuple(used), tolerance, tuple(timeline[e] for e in points), tuple(fields)
    )
