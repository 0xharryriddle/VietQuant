"""Strategy time features: higher timeframes, schedules, warm-up, consolidators, lifecycle."""

from __future__ import annotations

import random
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal as D

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.protect import ProtectedStrategy
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import NS_PER_DAY, Bar, from_ns, to_ns
from vietquant.core.schedule import after_open, at, every, month_end, month_start, week_start
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.data.consolidate import CountBars, TimeBars
from vietquant.data.io import resample_bars
from vietquant.markets import get_market
from vietquant.markets.base import Phase
from vietquant.research.lookahead import audit_lookahead

CAL = get_market("vn.hose").calendar
CONFIG = BacktestConfig(initial_cash=D(1_000_000))
HOUR = 3600 * 10**9


def _daily(periods: int = 120, symbols=("AAA", "BBB")):
    instruments, bars = synthetic_universe(
        list(symbols), start=datetime(2024, 1, 1, tzinfo=UTC), periods=periods, seed=7
    )
    return instruments, MarketData.from_bars(bars), bars


def _local_ns(day: date, clock: time) -> int:
    return to_ns(datetime.combine(day, clock, tzinfo=CAL.tz))


def _vn_intraday(first: date, n_days: int, seed: int = 1):
    """5-minute continuous bars plus an ATO bar (09:15) and an ATC bar (14:45) per HOSE day."""
    rng = random.Random(seed)
    instruments, _ = synthetic_universe(
        ["AAA"], start=datetime(2024, 1, 1, tzinfo=UTC), periods=2, seed=1
    )
    bars: list[Bar] = []
    price = D("50.00")
    days: list[date] = []
    day = first
    while len(days) < n_days:
        if CAL.is_trading_day(day):
            days.append(day)
        day += timedelta(days=1)
    for d in days:
        stamps = [time(9, 15)]
        for lo, hi in ((time(9, 20), time(11, 30)), (time(13, 5), time(14, 30))):
            cur = datetime.combine(d, lo)
            while cur.time() <= hi:
                stamps.append(cur.time())
                cur += timedelta(minutes=5)
        stamps.append(time(14, 45))
        for t in stamps:
            close = max(D("1.00"), price + D(rng.randint(-30, 30)) / 100)
            bars.append(
                Bar(
                    "AAA",
                    _local_ns(d, t),
                    price,
                    max(price, close) + D("0.05"),
                    min(price, close) - D("0.05"),
                    close,
                    D(rng.randint(100, 900)),
                )
            )
            price = close
    return instruments, MarketData.from_bars(bars), bars, days


def _agg(edge: int, group: list[Bar]) -> Bar:
    return Bar(
        "AAA",
        edge,
        group[0].open,
        max(b.high for b in group),
        min(b.low for b in group),
        group[-1].close,
        sum((b.volume for b in group), D(0)),
    )


def _session_buckets(bars: list[Bar], unit: str) -> list[tuple[Bar, list[Bar]]]:
    """Brute-force session-anchored buckets ("1h" or "1d") with their member bars."""
    groups: dict[object, list[Bar]] = {}
    edges: dict[object, int] = {}
    for b in bars:
        local = from_ns(b.ts_ns - 1).astimezone(CAL.tz)
        day = local.date()
        sessions = [s for s in CAL.sessions(day) if s.phase is not Phase.BREAK]
        if unit == "1d":
            key, edge = day, _local_ns(day, sessions[-1].end)
        else:
            for i, s in enumerate(sessions):
                if s.start <= local.time() < s.end:
                    start = _local_ns(day, s.start)
                    k = (to_ns(local) - start) // HOUR
                    key = (day, i, k)
                    edge = min(start + (k + 1) * HOUR, _local_ns(day, s.end))
                    break
        groups.setdefault(key, []).append(b)
        edges[key] = edge
    return [(_agg(edges[k], g), g) for k, g in groups.items()]


# ------------------------------------------------------------------ higher timeframes


class Htf(Strategy):
    name = "htf"

    def __init__(self, timeframe: str, **kw) -> None:
        super().__init__(timeframe=timeframe)
        self.tf = timeframe
        self.seen: list[tuple[int, list[Bar], Bar | None]] = []
        self.informative(timeframe, **kw)

    def on_start(self, ctx: Context) -> None:
        self.seen = []

    def on_bar(self, ctx: Context) -> None:
        self.seen.append(
            (ctx.ts_ns, ctx.bars("AAA", 10_000, self.tf), ctx.bar("AAA", self.tf, partial=True))
        )


def test_weekly_bars_equal_resample_of_bars_before_the_incomplete_period():
    instruments, data, _ = _daily(100)
    strategy = Htf("1w")
    run_backtest(data, instruments, strategy, CONFIG)
    assert len(strategy.seen) == len(data.timeline)
    most = 0
    for ts, got, _ in strategy.seen:
        cut = resample_bars(data.between(data.timeline[0], ts), "1w").rows("AAA")
        assert got == [b for b in cut if b.ts_ns <= ts], from_ns(ts)
        most = max(most, len(got))
    assert most >= 10


def test_history_columns_match_bars_and_never_include_the_forming_bar():
    instruments, data, _ = _daily(60)
    out: list[tuple[int, list[D], list[D]]] = []

    class S(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.informative("1w")

        def on_bar(self, ctx: Context) -> None:
            out.append(
                (
                    ctx.ts_ns,
                    ctx.history("AAA", 3, "high", timeframe="1w"),
                    ctx.history("AAA", 3, "close"),
                )
            )

    run_backtest(data, instruments, S(), CONFIG)
    for ts, htf_high, base_close in out:
        cut = resample_bars(data.between(data.timeline[0], ts), "1w").rows("AAA")
        assert htf_high == [b.high for b in cut if b.ts_ns <= ts][-3:]
        assert base_close[-1] == data.bar("AAA", ts).close  # the base series stays current


def test_session_aware_hourly_and_daily_bars_match_brute_force():
    instruments, data, bars, _ = _vn_intraday(date(2025, 1, 20), 8)
    for tf in ("1h", "1d"):
        strategy = Htf(tf, calendar="vn.hose")
        run_backtest(data, instruments, strategy, CONFIG)
        buckets = _session_buckets(bars, tf)
        assert strategy.seen
        n_partial = 0
        for ts, got, partial in strategy.seen:
            assert got == [b for b, _ in buckets if b.ts_ns <= ts], (tf, from_ns(ts))
            forming = next(((b, m) for b, m in buckets if b.ts_ns > ts), None)
            so_far = [] if forming is None else [m for m in forming[1] if m.ts_ns <= ts]
            if so_far:
                assert partial == _agg(forming[0].ts_ns, so_far)
                n_partial += 1
            else:
                assert partial is None
        assert n_partial > 10
    hourly = [b for b, _ in _session_buckets(bars, "1h")]
    for b in hourly:  # no 1h bar ends inside the lunch break
        local = from_ns(b.ts_ns).astimezone(CAL.tz).time()
        assert not (time(11, 30) < local < time(13, 0))
    assert {from_ns(b.ts_ns).astimezone(CAL.tz).time() for b in hourly} >= {
        time(9, 15),
        time(10, 15),
        time(11, 30),
        time(14, 0),
        time(14, 30),
    }


def test_lookahead_audit_passes_causal_htf_and_flags_a_leaky_variant():
    instruments, data, _ = _daily(200, ("AAA",))

    class Causal(Strategy):
        name = "causal_htf"

        def __init__(self) -> None:
            super().__init__()
            self.informative("1w")

        def on_bar(self, ctx: Context) -> None:
            bar = ctx.bar("AAA", "1w")
            ctx.order_target_percent("AAA", 0.5 if bar and bar.close > bar.open else 0.0)

    class Leaky(Strategy):
        """Reads the weekly bar *containing* now from a resample of the whole sample."""

        name = "leaky_htf"

        def __init__(self, whole: MarketData) -> None:
            super().__init__()
            self.weekly = {b.ts_ns: b for b in resample_bars(whole, "1w").rows("AAA")}
            self.edges = sorted(self.weekly)

        def on_bar(self, ctx: Context) -> None:
            edge = next(e for e in self.edges if e >= ctx.ts_ns)
            bar = self.weekly[edge]
            ctx.order_target_percent("AAA", 0.5 if bar.close > bar.open else 0.0)

    ok = audit_lookahead(lambda _d: Causal(), data, instruments, CONFIG, n_signals=10, seed=3)
    assert ok.status == "pass", str(ok)
    bad = audit_lookahead(Leaky, data, instruments, CONFIG, n_signals=10, seed=3)
    assert bad.status == "biased"


def test_undeclared_timeframe_and_bad_arguments_are_rejected():
    instruments, data, _ = _daily(30)
    errors: list[str] = []

    class S(Strategy):
        def on_bar(self, ctx: Context) -> None:
            for call in (
                lambda: ctx.history("AAA", 2, timeframe="1w"),
                lambda: ctx.bar("AAA", partial=True),
                lambda: ctx.history("AAA", 0),
                lambda: ctx.bars("AAA", 0),
                lambda: ctx.position("ZZZ"),
            ):
                try:
                    call()
                except (ValueError, RuntimeError) as exc:
                    errors.append(str(exc))

    run_backtest(data, instruments, S(), CONFIG)
    assert any("not declared" in e for e in errors[:5])
    assert len(errors) == 5 * len(data.timeline)

    with pytest.raises(Exception, match="invalid rule"):
        Htf("banana")
    with pytest.raises(ValueError, match="calendar"):
        Htf("1w", calendar="vn.hose")  # calendar-aware bars support s, min, h and d only
    with pytest.raises(ValueError, match="unknown symbols"):
        run_backtest(data, instruments, Htf("1w", symbols=["ZZZ"]), CONFIG)


# ------------------------------------------------------------------ schedules


def _brute_fires(bars: list[Bar], first: date, rule: str, at_time: time | None) -> list[int]:
    stamps = sorted({b.ts_ns for b in bars})
    last = from_ns(stamps[-1]).astimezone(CAL.tz).date()
    origin = first.replace(day=1)  # period ranks count from the start of the month
    trading = [
        origin + timedelta(n)
        for n in range((last - origin).days + 45)
        if CAL.is_trading_day(origin + timedelta(n))
    ]
    by_month: dict[tuple[int, int], list[date]] = {}
    by_week: dict[tuple[int, int], list[date]] = {}
    for d in trading:
        by_month.setdefault((d.year, d.month), []).append(d)
        by_week.setdefault(d.isocalendar()[:2], []).append(d)
    if rule == "month_end":
        chosen = [v[-1] for v in by_month.values()]
    elif rule == "month_start1":
        chosen = [v[1] for v in by_month.values()]
    else:
        chosen = [v[0] for v in by_week.values()]
    fired = set()
    for d in chosen:
        if d < first:
            continue
        moment = _local_ns(d, at_time or time(0))
        later = [s for s in stamps if s >= moment]
        if later:
            fired.add(later[0])
    return sorted(fired)


class Scheduled(Strategy):
    name = "scheduled"

    def __init__(self) -> None:
        super().__init__()
        self.hits: dict[str, list[int]] = {k: [] for k in ("me", "ws", "ms", "ev")}
        for key, date_rule, time_rule in (
            ("me", month_end(), at("14:00")),
            ("ws", week_start(), after_open(30)),
            ("ms", month_start(1), None),
            ("ev", None, every(60)),
        ):
            self.schedule(
                date_rule,
                time_rule,
                lambda c, k=key: self.hits[k].append(c.ts_ns),
                calendar="vn.hose",
            )

    def on_start(self, ctx: Context) -> None:
        for v in self.hits.values():
            v.clear()

    def on_bar(self, ctx: Context) -> None:
        pass


@pytest.fixture(scope="module")
def vn_world():
    return _vn_intraday(date(2025, 1, 20), 30)


def test_schedule_fire_times_equal_brute_force_over_the_vn_calendar(vn_world):
    instruments, data, bars, _ = vn_world
    first = date(2025, 1, 20)
    s = Scheduled()
    run_backtest(data, instruments, s, CONFIG)
    assert s.hits["me"] == _brute_fires(bars, first, "month_end", time(14, 0))
    assert s.hits["ws"] == _brute_fires(bars, first, "week_start", time(9, 45))
    assert s.hits["ms"] == _brute_fires(bars, first, "month_start1", None)
    # Tet 2025 closes 27-31 Jan: the January month end is Friday 24 Jan
    assert from_ns(s.hits["me"][0]).astimezone(CAL.tz).date() == date(2025, 1, 24)
    assert len(s.hits["me"]) == 2 and len(s.hits["ms"]) == 2
    # every(60): hourly marks 09:15, 10:15, 11:15, 13:15, 14:15 each day, none in the break
    assert len(s.hits["ev"]) == 5 * 30
    for ts in s.hits["ev"]:
        local = from_ns(ts).astimezone(CAL.tz).time()
        assert local in {time(9, 15), time(10, 15), time(11, 15), time(13, 15), time(14, 15)}


def test_schedule_fires_identically_in_the_runtime(vn_world):
    from vietquant.runtime.kernel import Runtime
    from vietquant.runtime.replay import bar_events
    from vietquant.runtime.rules import rules_from_instrument
    from vietquant.runtime.strategy import BarStrategyAdapter
    from vietquant.runtime.venues.sim import SimulatedVenue

    instruments, data, bars, _ = vn_world
    expected = Scheduled()
    run_backtest(data, instruments, expected, CONFIG)
    rules = {"SIM:AAA": rules_from_instrument("SIM", instruments["AAA"], currency="USD")}
    rt = Runtime(
        rules=rules,
        venue=SimulatedVenue(rules.__getitem__, max_leverage=D(1)),
        initial_cash=D(1_000_000),
        currency="USD",
    )
    live = Scheduled()
    rt.add_strategy(BarStrategyAdapter(live, instruments=["SIM:AAA"], specs=instruments))
    rt.run(bar_events(bars))
    assert live.hits == expected.hits
    assert all(live.hits.values())


def test_schedule_arguments_are_validated():
    s = Scheduled()
    with pytest.raises(ValueError, match="callable"):
        s.schedule(None, None, "nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        s.schedule("fortnightly", None, lambda c: None)


# ------------------------------------------------------------------ warm-up


class Warm(Strategy):
    name = "warm"

    def __init__(self, n: int | None = None, timeframe: str | None = None) -> None:
        super().__init__()
        if timeframe:
            self.informative(timeframe)
        if n is not None:
            self.set_warmup(n, timeframe)
        self.bars: list[int] = []
        self.warm: list[int] = []
        self.refused = 0

    def on_start(self, ctx: Context) -> None:
        self.bars, self.warm, self.refused = [], [], 0

    def on_warmup(self, ctx: Context) -> None:
        self.warm.append(ctx.ts_ns)
        assert ctx.warming_up
        try:
            ctx.order("AAA", D(1))
        except RuntimeError:
            self.refused += 1

    def on_bar(self, ctx: Context) -> None:
        assert not ctx.warming_up
        self.bars.append(ctx.ts_ns)


def test_warmup_gates_exactly_n_bars():
    instruments, data, _ = _daily(40)
    for n in (0, 1, 7):
        s = Warm(n)
        result = run_backtest(data, instruments, s, CONFIG)
        assert s.warm == list(data.timeline[:n])
        assert s.bars == list(data.timeline[n:])
        assert s.refused == n
        assert not result.fills


def test_warmup_bars_class_attribute_and_timeframe_warmup():
    instruments, data, _ = _daily(100)

    class ClassWarm(Warm):
        warmup_bars = 4

    s = ClassWarm()
    run_backtest(data, instruments, s, CONFIG)
    assert s.bars == list(data.timeline[4:])

    def completed(symbol: str, t: int) -> int:
        cut = resample_bars(data.between(data.timeline[0], t), "1w").rows(symbol)
        return len([b for b in cut if b.ts_ns <= t])

    s = Warm(3, "1w")
    run_backtest(data, instruments, s, CONFIG)
    first = next(t for t in data.timeline if min(completed(x, t) for x in ("AAA", "BBB")) >= 3)
    assert s.bars == [t for t in data.timeline if t >= first]
    assert s.warm == [t for t in data.timeline if t < first]


def test_warmup_rejects_bad_values():
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError, match="warm-up"):
            Warm(bad)  # type: ignore[arg-type]


def test_wrapped_strategy_warms_up_and_schedules_through_the_wrapper():
    instruments, data, _ = _daily(40)
    seen: list[tuple[int, str]] = []

    class Inner(Warm):
        def on_start(self, ctx: Context) -> None:
            super().on_start(ctx)
            self.schedule(None, None, lambda c: seen.append((c.ts_ns, type(c.sink).__name__)))

    inner = Inner(5)
    wrapped = ProtectedStrategy(
        inner, [{"method": "CooldownPeriod", "stop_duration": "2 bars"}], bar_ns=NS_PER_DAY
    )
    run_backtest(data, instruments, wrapped, CONFIG)
    assert inner.bars == list(data.timeline[5:])
    weekdays = [t for t in data.timeline[5:] if from_ns(t).weekday() < 5]
    assert [t for t, _ in seen] == weekdays  # the default calendar is Monday-Friday
    assert {name for _, name in seen} == {"_GuardSink"}  # fired through the protection wrapper


# ------------------------------------------------------------------ consolidators


def test_consolidator_outputs_equal_batch_results():
    instruments, data, bars = _daily(90, ("AAA",))
    got: dict[str, list[Bar]] = {"week": [], "count": []}

    class S(Strategy):
        def on_start(self, ctx: Context) -> None:
            ctx.consolidate("AAA", TimeBars("1w", symbol="AAA"), lambda c, b: got["week"].append(b))
            ctx.consolidate("AAA", CountBars(4, symbol="AAA"), lambda c, b: got["count"].append(b))

        def on_bar(self, ctx: Context) -> None:
            pass

    run_backtest(data, instruments, S(), CONFIG)
    week = TimeBars("1w", symbol="AAA").feed(bars, flush=False)
    count = CountBars(4, symbol="AAA").feed(bars, flush=False)
    assert got["week"] == week and len(week) >= 10
    assert got["count"] == count and len(count) == len(bars) // 4


def test_declared_consolidator_is_reset_between_runs():
    instruments, data, bars = _daily(40, ("AAA",))
    out: list[Bar] = []

    class S(Strategy):
        def __init__(self) -> None:
            super().__init__()
            self.consolidate("AAA", CountBars(5, symbol="AAA"), lambda c, b: out.append(b))

        def on_bar(self, ctx: Context) -> None:
            pass

    s = S()
    run_backtest(data, instruments, s, CONFIG)
    first = list(out)
    out.clear()
    run_backtest(data, instruments, s, CONFIG)
    assert out == first == CountBars(5, symbol="AAA").feed(bars, flush=False)


def test_consolidate_rejects_non_consolidators():
    instruments, data, _ = _daily(10, ("AAA",))

    class S(Strategy):
        def on_start(self, ctx: Context) -> None:
            ctx.consolidate("AAA", object(), lambda c, b: None)  # type: ignore[arg-type]

        def on_bar(self, ctx: Context) -> None:
            pass

    with pytest.raises(ValueError, match="consolidator"):
        run_backtest(data, instruments, S(), CONFIG)


# ------------------------------------------------------------------ lifecycle and accessors


class Lifecycle(Strategy):
    name = "lifecycle"

    def __init__(self, plan: dict[int, int] | None = None) -> None:
        super().__init__()
        self.plan = plan or {0: 100, 3: 50, 6: -30, 9: -120}
        self.events: list[tuple[str, D]] = []
        self.i = -1

    def on_start(self, ctx: Context) -> None:
        self.events, self.i = [], -1

    def on_bar(self, ctx: Context) -> None:
        self.i += 1
        if self.i in self.plan:
            ctx.order("AAA", D(self.plan[self.i]))

    def _log(self, name: str, ctx: Context) -> None:
        self.events.append((name, ctx.position("AAA").quantity))

    def on_open_position(self, ctx, fill):
        self._log("open", ctx)

    def on_close_position(self, ctx, fill):
        self._log("close", ctx)

    def on_increased(self, ctx, fill):
        self._log("increased", ctx)

    def on_reduced(self, ctx, fill):
        self._log("reduced", ctx)


def test_lifecycle_events_follow_the_position():
    instruments, data, _ = _daily(30, ("AAA",))
    s = Lifecycle()
    run_backtest(data, instruments, s, CONFIG)
    assert s.events == [
        ("open", D(100)),
        ("increased", D(150)),
        ("reduced", D(120)),
        ("close", D(0)),
    ]
    flip = Lifecycle({0: 100, 3: -250, 6: 400})
    config = BacktestConfig(initial_cash=D(1_000_000), allow_short=True)
    run_backtest(data, instruments, flip, config)
    assert flip.events == [
        ("open", D(100)),
        ("close", D(-150)),  # a flip reports the close of the old side, then the new open
        ("open", D(-150)),
        ("close", D(250)),
        ("open", D(250)),
    ]


def test_lifecycle_events_match_in_the_runtime():
    from vietquant.runtime.kernel import Runtime
    from vietquant.runtime.replay import bar_events
    from vietquant.runtime.rules import rules_from_instrument
    from vietquant.runtime.strategy import BarStrategyAdapter
    from vietquant.runtime.venues.sim import SimulatedVenue

    instruments, data, bars = _daily(30, ("AAA",))
    expected = Lifecycle()
    run_backtest(data, instruments, expected, CONFIG)
    rules = {"SIM:AAA": rules_from_instrument("SIM", instruments["AAA"], currency="USD")}
    rt = Runtime(
        rules=rules,
        venue=SimulatedVenue(rules.__getitem__, max_leverage=D(1)),
        initial_cash=D(1_000_000),
        currency="USD",
    )
    live = Lifecycle()
    rt.add_strategy(BarStrategyAdapter(live, instruments=["SIM:AAA"], specs=instruments))
    rt.run(bar_events(bars))
    assert live.events == expected.events and len(live.events) == 4


def test_public_context_accessors():
    instruments, data, _ = _daily(20)
    checks: list[bool] = []

    class S(Strategy):
        def on_bar(self, ctx: Context) -> None:
            view = ctx.data
            checks.append(ctx.now == from_ns(ctx.ts_ns))
            checks.append(view.symbols == ctx.symbols)
            checks.append(view.bar("AAA").ts_ns == ctx.ts_ns)
            checks.append(view.rows("AAA")[-1].ts_ns == ctx.ts_ns)
            checks.append(len(view.rows("AAA")) == len(ctx.bars("AAA", 10_000)))
            checks.append(ctx.bars("AAA", 3)[-1] == ctx.bar("AAA"))
            checks.append(ctx.is_flat("AAA") and not ctx.is_long("AAA") and not ctx.is_short("AAA"))
            with pytest.raises(ValueError, match="past"):
                view.bar("AAA", ctx.ts_ns + 1)
            checks.append(view.view("AAA")[1] == len(view.rows("AAA")))

    run_backtest(data, instruments, S(), CONFIG)
    assert len(checks) == 8 * len(data.timeline) and all(checks)


def test_exit_strategy_wrapper_runs_inner_warmup_lifecycle_and_schedule():
    from vietquant.backtest.exits import ExitRules, ExitStrategy

    instruments, data, _ = _daily(30, ("AAA",))
    fired: list[int] = []

    class Inner(Lifecycle):
        def __init__(self) -> None:
            super().__init__({2: 100})
            self.set_warmup(2)
            self.schedule(None, None, lambda c: fired.append(c.ts_ns))

    inner = Inner()
    run_backtest(data, instruments, ExitStrategy(inner, ExitRules(time_stop_bars=3)), CONFIG)
    assert inner.i == len(data.timeline) - 2 - 1  # on_bar ran only after the two warm-up bars
    assert [name for name, _ in inner.events] == ["open", "close"]  # the time stop closed it
    assert fired and min(fired) >= data.timeline[2]
