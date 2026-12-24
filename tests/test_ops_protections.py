"""Protections: closed-form lock windows, tracker accounting and the bar-engine wrapper."""

from __future__ import annotations

import itertools
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal as D

import pytest

from vietquant import layers
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.protect import ProtectedStrategy
from vietquant.backtest.strategy import Context, Strategy
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument, to_ns
from vietquant.data.bars import MarketData
from vietquant.markets.base import TradingCalendar
from vietquant.plugins import PluginError
from vietquant.runtime.protections import (
    ClosedTrade,
    ConsecutiveLimitDownGuard,
    CooldownPeriod,
    Duration,
    Lock,
    LowProfitPairs,
    MaxDrawdown,
    Protection,
    ProtectionHook,
    ProtectionManager,
    StoplossGuard,
    TradeTracker,
    build_protection,
    protections,
)

HOUR = 3600 * 10**9


def trade(symbol="AAA", close_h=1.0, profit=-0.02, reason="stop_loss", side="long") -> ClosedTrade:
    close = round(close_h * HOUR)
    return ClosedTrade(symbol, side, close - HOUR, close, profit, profit * 100, reason)


def manager(*protections, **env) -> ProtectionManager:
    return ProtectionManager(list(protections), **env)


# ------------------------------------------------------------------ durations


def test_duration_parsing_and_rejection():
    assert Duration.parse("30m") == Duration(30, "m")
    assert Duration.parse("3 bars") == Duration(3, "bars")
    assert Duration.parse("2 sessions") == Duration(2, "sessions")
    for bad in ("", "5", "-1h", "1.5h", 5, "3 weeks", None):
        with pytest.raises(ValueError):
            Duration.parse(bad)


def test_bars_duration_needs_bar_length():
    m = manager(CooldownPeriod("2 bars"))
    m.record_trade(trade())
    with pytest.raises(ValueError, match="bar_ns"):
        m.allows("AAA", 2 * HOUR)


# ------------------------------------------------------------------ StoplossGuard


def test_stoploss_guard_window_is_exactly_stop_duration_after_nth_stopout():
    guard = StoplossGuard("24h", 2, "6h")
    m = manager(guard)
    m.record_trade(trade("AAA", 1.0))
    assert m.allows("BBB", 1 * HOUR) == (True, "")  # one stop-out is below the limit
    m.record_trade(trade("BBB", 3.0))
    ok, reason = m.allows("CCC", 3 * HOUR)  # global lock, any symbol
    assert not ok and "StoplossGuard" in reason
    assert not m.allows("AAA", 9 * HOUR - 1)[0]
    assert m.allows("AAA", 9 * HOUR)[0]  # base 3h + 6h, end exclusive
    (lock,) = m.locks
    assert (lock.start_ns, lock.until_ns, lock.symbol) == (3 * HOUR, 9 * HOUR, None)
    # asked before the second stop-out closed, the answer is still "allowed"
    fresh = manager(StoplossGuard("24h", 2, "6h"))
    fresh.record_trade(trade("AAA", 1.0))
    fresh.record_trade(trade("BBB", 3.0))
    assert fresh.allows("CCC", 2 * HOUR)[0]


def test_stoploss_guard_counts_only_stop_exits_with_loss_inside_lookback():
    m = manager(StoplossGuard("24h", 2, "6h"))
    m.record_trade(trade("AAA", 1.0, reason="roi"))  # wrong reason
    m.record_trade(trade("AAA", 2.0, profit=0.01))  # a "stop" that made money
    m.record_trade(trade("AAA", 3.0))
    assert m.allows("AAA", 3 * HOUR)[0]
    m2 = manager(StoplossGuard("24h", 2, "6h"))
    m2.record_trade(trade("AAA", 1.0))
    m2.record_trade(trade("AAA", 30.0))  # 29h later: the first left the 24h lookback
    assert m2.allows("AAA", 30 * HOUR)[0]
    # required_profit raises the bar: a -0.02 trade is not below -0.05
    m3 = manager(StoplossGuard("24h", 1, "6h", required_profit=-0.05))
    m3.record_trade(trade("AAA", 1.0))
    assert m3.allows("AAA", 1 * HOUR)[0]


def test_stoploss_guard_per_symbol_and_per_side_scopes():
    per_symbol = manager(StoplossGuard("24h", 2, "6h", only_per_symbol=True))
    per_symbol.record_trade(trade("AAA", 1.0))
    per_symbol.record_trade(trade("AAA", 2.0))
    assert not per_symbol.allows("AAA", 2 * HOUR)[0]
    assert per_symbol.allows("BBB", 2 * HOUR)[0]

    per_side = manager(StoplossGuard("24h", 2, "6h", only_per_side=True))
    per_side.record_trade(trade("AAA", 1.0, side="long"))
    per_side.record_trade(trade("BBB", 2.0, side="long"))
    assert not per_side.allows("CCC", 2 * HOUR, "long")[0]
    assert per_side.allows("CCC", 2 * HOUR, "short")[0]
    assert not per_side.allows("CCC", 2 * HOUR)[0]  # no side given: the long lock blocks


# ------------------------------------------------------------------ Cooldown


def test_cooldown_blocks_reentry_for_exactly_k_bars():
    bar = NS_PER_DAY
    m = manager(CooldownPeriod("3 bars"), bar_ns=bar)
    m.record_trade(ClosedTrade("AAA", "long", 0, 10 * bar, 0.01, 1.0, "roi"))
    for k in range(3):
        assert not m.allows("AAA", 10 * bar + k * bar)[0]
    assert m.allows("AAA", 13 * bar)[0]
    assert m.allows("BBB", 10 * bar)[0]  # per symbol only


def test_cooldown_in_sessions_uses_the_calendar():
    cal = TradingCalendar("test", UTC, [])  # Monday-Friday, 24h sessions
    friday = to_ns(datetime(2026, 1, 9, 15, tzinfo=UTC))
    for sessions, free_from in ((1, date(2026, 1, 12)), (2, date(2026, 1, 13))):
        m = manager(CooldownPeriod(f"{sessions} sessions"), calendar=cal)
        m.record_trade(ClosedTrade("AAA", "long", friday - HOUR, friday, 0.0, 0.0, "roi"))
        assert not m.allows("AAA", friday + HOUR)[0]
        free = to_ns(datetime.combine(free_from, datetime.min.time(), tzinfo=UTC))
        assert not m.allows("AAA", free - 1)[0]
        assert m.allows("AAA", free)[0]


def test_cooldown_sessions_skip_the_cme_sunday_evening():
    """CME trades on Sunday evening but books it on Monday: "2 sessions" after a Friday stop-out
    lock through Monday, as on a weekday calendar."""
    from vietquant.markets import get_market

    cal = get_market("futures.cme").calendar
    friday = to_ns(datetime(2025, 3, 7, 21, tzinfo=UTC))  # 15:00 Chicago
    m = manager(CooldownPeriod("2 sessions"), calendar=cal, tz=cal.tz)
    m.record_trade(ClosedTrade("AAA", "long", friday - HOUR, friday, 0.0, 0.0, "roi"))
    tuesday = to_ns(datetime(2025, 3, 11, tzinfo=cal.tz))
    assert not m.allows("AAA", tuesday - 1)[0]
    assert m.allows("AAA", tuesday)[0]


# ------------------------------------------------------------------ MaxDrawdown


def brute_drawdown(profits):
    cum = [0.0, *itertools.accumulate(profits)]
    return max(cum[i] - cum[j] for i in range(len(cum)) for j in range(i, len(cum)))


def test_max_drawdown_matches_brute_force_and_locks_globally():
    profits = [0.05, -0.03, -0.04, 0.02]
    assert brute_drawdown(profits) == pytest.approx(0.07)
    rule = MaxDrawdown("24h", 3, "4h", 0.06)
    assert rule.drawdown([trade(profit=p, close_h=i + 1) for i, p in enumerate(profits)]) == (
        pytest.approx(0.07)
    )
    m = manager(rule)
    for i, p in enumerate(profits[:2]):
        m.record_trade(trade(profit=p, close_h=i + 1, reason="roi"))
    assert m.allows("AAA", 2 * HOUR)[0]  # fewer than trade_limit trades
    m.record_trade(trade(profit=profits[2], close_h=3, reason="roi"))
    assert not m.allows("ZZZ", 3 * HOUR)[0]  # 0.07 > 0.06
    assert m.allows("ZZZ", 7 * HOUR)[0]  # 3h + 4h
    loose = manager(MaxDrawdown("24h", 3, "4h", 0.08))
    for i, p in enumerate(profits[:3]):
        loose.record_trade(trade(profit=p, close_h=i + 1, reason="roi"))
    assert loose.allows("AAA", 3 * HOUR)[0]


def test_max_drawdown_equity_mode_is_relative():
    rule = MaxDrawdown("24h", 1, "1h", 0.1, mode="equity", starting_equity=1000.0)
    trades = [
        ClosedTrade("A", "long", 0, HOUR, 0.1, 100.0, ""),
        ClosedTrade("A", "long", HOUR, 2 * HOUR, -0.15, -150.0, ""),
    ]
    assert rule.drawdown(trades) == pytest.approx(150 / 1100)


# ------------------------------------------------------------------ LowProfitPairs


def test_low_profit_pairs_locks_only_the_weak_symbol():
    m = manager(LowProfitPairs("24h", 2, "5h", required_profit=0.0))
    m.record_trade(trade("AAA", 1.0, profit=0.02, reason="roi"))
    m.record_trade(trade("BBB", 1.5, profit=0.03, reason="roi"))
    m.record_trade(trade("AAA", 2.0, profit=-0.05, reason="roi"))
    m.record_trade(trade("BBB", 2.5, profit=0.01, reason="roi"))
    assert not m.allows("AAA", 2 * HOUR)[0]  # 0.02 - 0.05 < 0
    assert m.allows("BBB", 2.5 * HOUR)[0]
    assert m.allows("AAA", 7 * HOUR)[0]
    (lock,) = m.locks
    assert lock.symbol == "AAA" and lock.until_ns == 7 * HOUR


# ------------------------------------------------------------------ limit-down guard


def bar(symbol, day, close, *, open_=None, tick=D(1)) -> Bar:
    o = D(open_ if open_ is not None else close)
    c = D(close)
    return Bar(symbol, day * NS_PER_DAY, o, max(o, c), min(o, c), c, D(1000))


def hose():
    from vietquant.markets import get_rulebook

    return get_rulebook("vn.hose")


def test_limit_down_guard_uses_market_rules_and_the_engine_lock_definition():
    book = hose()
    day = date(2026, 3, 2)
    prev = D(100_000)
    floor, _ = book.at(day).rules.limits(prev)
    assert floor == D(93_000)  # 7% band on a 100 VND-tick stock
    guard = ConsecutiveLimitDownGuard(2, "2 bars")
    m = manager(guard, bar_ns=NS_PER_DAY, rules={"AAA": book})

    def flat(d, close):
        t = to_ns(datetime.combine(d, datetime.min.time(), tzinfo=UTC)) + 8 * HOUR
        c = D(close)
        return Bar("AAA", t, c, c, c, c, D(1000))

    d1, d2, d3 = (
        flat(day, 93_000),
        flat(day + timedelta(1), 86_500),
        flat(day + timedelta(2), 90_000),
    )
    # day 2: floor of 93_000 is ceil(86_490 / 100) * 100 = 86_500
    m.observe_bar("AAA", d1.ts_ns, d1, prev, D(100))
    assert m.locks == ()  # streak 1
    m.observe_bar("AAA", d2.ts_ns, d2, d1.close, D(100))
    (lock,) = m.locks
    assert (lock.start_ns, lock.until_ns) == (d2.ts_ns, d2.ts_ns + 2 * NS_PER_DAY)
    m.observe_bar("AAA", d3.ts_ns, d3, d2.close, D(100))  # recovered: streak resets
    assert len(m.locks) == 1
    assert not m.allows("AAA", d2.ts_ns + NS_PER_DAY)[0]
    assert m.allows("AAA", d2.ts_ns + 2 * NS_PER_DAY)[0]


def test_limit_down_requires_a_locked_bar_by_default_and_rules_for_the_symbol():
    book = hose()
    env = ProtectionManager([], rules={"AAA": book}).env
    guard = ConsecutiveLimitDownGuard(1, "1 bars")
    t = to_ns(datetime(2026, 3, 2, 8, tzinfo=UTC))

    def mk(o, c):
        o, c = D(o), D(c)
        return Bar("AAA", t, o, max(o, c), min(o, c), c, D(1))

    assert guard.is_limit_down("AAA", mk(93_000, 93_000), D(100_000), D(100), env)
    assert not guard.is_limit_down("AAA", mk(95_000, 93_000), D(100_000), D(100), env)  # not flat
    assert not guard.is_limit_down(
        "AAA", mk(93_100, 93_100), D(100_000), D(100), env
    )  # above floor
    assert not guard.is_limit_down("AAA", mk(93_000, 93_000), None, D(100), env)
    assert not guard.is_limit_down("ZZZ", mk(93_000, 93_000), D(100_000), D(100), env)  # no rules
    loose = ConsecutiveLimitDownGuard(1, "1 bars", require_locked=False)
    assert loose.is_limit_down("AAA", mk(95_000, 93_000), D(100_000), D(100), env)


def test_limit_down_numeric_band_override_ignores_rules():
    guard = ConsecutiveLimitDownGuard(1, "1 bars", band=0.10)
    env = ProtectionManager([]).env  # no rules at all
    t = to_ns(datetime(2026, 3, 2, 8, tzinfo=UTC))
    c = D(90)
    flat = Bar("A", t, c, c, c, c, D(1))
    assert guard.is_limit_down("A", flat, D(100), D(1), env)  # floor 90
    c2 = D(91)
    assert not guard.is_limit_down("A", Bar("A", t, c2, c2, c2, c2, D(1)), D(100), D(1), env)
    with pytest.raises(ValueError):
        ConsecutiveLimitDownGuard(1, "1 bars", band=1.0)


# ------------------------------------------------------------------ tracker


def test_tracker_round_trips_average_cost_and_flips():
    t = TradeTracker()
    assert t.update("A", D(10), D(100), 1) == []
    assert t.update("A", D(10), D(110), 2) == []  # avg 105
    (closed,) = t.update("A", D(-20), D(120), 3, fee=D(30), tag="roi")
    # pnl = 20 * 15 = 300; fees 30; entry notional 2100
    assert closed.side == "long" and closed.exit_reason == "roi"
    assert closed.profit_abs == pytest.approx(270.0)
    assert closed.profit_ratio == pytest.approx(270 / 2100)
    assert (closed.open_ns, closed.close_ns) == (1, 3)
    # flip: long 10 then sell 25 -> closes the long, opens a 15 short
    t.update("B", D(10), D(50), 1)
    (flip,) = t.update("B", D(-25), D(40), 2, fee=D(25), tag="stop_loss")
    assert flip.profit_abs == pytest.approx(10 * -10 - 25 * 10 / 25)  # fee share = 10
    assert t.open_symbols() == ("B",)
    (short,) = t.update("B", D(15), D(30), 5)
    assert short.side == "short" and short.profit_abs == pytest.approx(
        15 * 10 - 15
    )  # minus its fee share


def test_build_protection_rejects_unknown_and_bad_specs():
    assert isinstance(
        build_protection({"method": "Cooldown", "stop_duration": "1h"}), CooldownPeriod
    )
    with pytest.raises(ValueError, match="unknown protection"):
        build_protection({"method": "Nope"})
    with pytest.raises(ValueError, match="invalid parameters"):
        build_protection({"method": "StoplossGuard", "lookback": "1d"})
    with pytest.raises(ValueError):
        StoplossGuard("1d", 0, "1h")
    with pytest.raises(ValueError):
        MaxDrawdown("1d", 1, "1h", 0)


def test_hook_check_order_lets_reductions_through():
    hook = ProtectionHook([CooldownPeriod("5h")])
    hook.on_fill("A", D(10), D(10), HOUR)
    hook.on_fill("A", D(-10), D(9), 2 * HOUR, tag="roi")
    assert hook.check_order("A", D(5), D(0), 3 * HOUR) is not None  # entry blocked
    assert hook.check_order("A", D(-5), D(10), 3 * HOUR) is None  # reduces a long
    assert hook.check_order("A", D(5), D(-10), 3 * HOUR) is None  # reduces a short
    assert hook.check_order("A", D(-15), D(10), 3 * HOUR) is not None  # flips into a locked short
    assert hook.check_order("B", D(5), D(0), 3 * HOUR) is None


# ------------------------------------------------------------------ engine wrapper


def falling_data(n=16):
    bars = []
    for i in range(n):
        price = D(200 - i)
        bars.append(Bar("AAA", (i + 1) * NS_PER_DAY, price, price, price, price, D(1_000_000)))
    return MarketData.from_bars(bars), bars


class RoundTrip(Strategy):
    """Buy when flat; sell the next bar with a stop-loss tag (prices fall, so every trip loses)."""

    name = "round_trip"

    def on_bar(self, ctx: Context) -> None:
        held = ctx.portfolio.position("AAA").quantity
        if held == 0:
            ctx.order("AAA", D(10))
        else:
            ctx.order("AAA", -held, tag="stop_loss")


def run(strategy):
    data, _ = falling_data()
    instruments = {"AAA": Instrument("AAA")}
    return run_backtest(
        data, instruments, strategy, BacktestConfig(initial_cash=D(1_000_000), allow_short=False)
    )


def entry_days(result):
    return [f.ts_ns // NS_PER_DAY for f in result.fills if f.side.value == "buy"]


def test_protected_strategy_blocks_entries_deterministically():
    free = run(RoundTrip())
    assert entry_days(free) == [2, 4, 6, 8, 10, 12, 14, 16]
    protected = ProtectedStrategy(
        RoundTrip(), [{"method": "CooldownPeriod", "stop_duration": "3 bars"}], bar_ns=NS_PER_DAY
    )
    result = run(protected)
    # the stop-out fills and closes on day 3, so the lock covers the decisions of days 3, 4, 5;
    # the entry decided on day 6 fills on day 7, and the cycle repeats (lock 8-10, entry day 12)
    assert [b.ts_ns // NS_PER_DAY for b in protected.blocked][:6] == [3, 4, 5, 8, 9, 10]
    assert entry_days(result) == [2, 7, 12]
    again = ProtectedStrategy(
        RoundTrip(), [{"method": "CooldownPeriod", "stop_duration": "3 bars"}], bar_ns=NS_PER_DAY
    )
    second = run(again)
    assert [f.ts_ns for f in second.fills] == [f.ts_ns for f in result.fills]
    assert [(b.ts_ns, b.symbol) for b in again.blocked] == [
        (b.ts_ns, b.symbol) for b in protected.blocked
    ]
    assert result.strategy_name == "protected_round_trip"
    assert result.strategy_params["protections"][0]["method"] == "CooldownPeriod"


def test_protected_strategy_stoploss_guard_uses_order_tags():
    protected = ProtectedStrategy(
        RoundTrip(),
        [
            {
                "method": "StoplossGuard",
                "lookback": "30 bars",
                "trade_limit": 2,
                "stop_duration": "4 bars",
            }
        ],
        bar_ns=NS_PER_DAY,
    )
    run(protected)
    # stop-outs close on days 3 and 5; the second one starts a lock until day 9
    (lock, *_) = protected.locks
    assert (lock.start_ns // NS_PER_DAY, lock.until_ns // NS_PER_DAY) == (5, 9)
    assert [b.ts_ns // NS_PER_DAY for b in protected.blocked][:4] == [5, 6, 7, 8]
    untagged = ProtectedStrategy(
        _Untagged(),
        [
            {
                "method": "StoplossGuard",
                "lookback": "30 bars",
                "trade_limit": 2,
                "stop_duration": "4 bars",
            }
        ],
        bar_ns=NS_PER_DAY,
    )
    run(untagged)
    assert untagged.locks == ()  # exits without a stop tag are not stop-outs


class _Untagged(RoundTrip):
    def on_bar(self, ctx: Context) -> None:
        held = ctx.portfolio.position("AAA").quantity
        ctx.order("AAA", D(10) if held == 0 else -held)


# ------------------------------------------------------------------ the protections slot


class LossLimit(Protection):
    """Lock everything for ``stop_duration`` once ``trade_limit`` losing trades have closed."""

    kind = "LossLimit"

    def __init__(self, *, trade_limit: int, stop_duration: str) -> None:
        super().__init__({"trade_limit": trade_limit, "stop_duration": stop_duration})
        self.trade_limit, self.stop_duration = trade_limit, Duration.parse(stop_duration)

    def lookback_ns(self, now_ns, env):
        return 0

    def check_global(self, trades, now_ns, side, env):
        losses = [t for t in trades if t.profit_ratio < 0]
        if len(losses) < self.trade_limit:
            return None
        base = max(t.close_ns for t in losses)
        return Lock(self.kind, None, None, base, self.stop_duration.after(base, env), "losses")


def test_protections_slot_lists_the_built_ins_and_their_aliases():
    assert layers.slot("protections") is protections
    assert protections.group == "vietquant.protections"
    assert protections.names() == sorted(
        [
            "ConsecutiveLimitDownGuard",
            "Cooldown",
            "CooldownPeriod",
            "LowProfitPairs",
            "LowProfitSymbols",
            "MaxDrawdown",
            "StoplossGuard",
        ]
    )
    low = {"lookback": "1d", "stop_duration": "1h", "trade_limit": 1}
    assert isinstance(build_protection({"method": "LowProfitSymbols", **low}), LowProfitPairs)
    assert isinstance(build_protection({"method": "LowProfitPairs", **low}), LowProfitPairs)
    with pytest.raises(ValueError, match="unknown protection"):
        build_protection({"method": ["Cooldown"]})


def test_a_plugged_in_protection_locks_entries_through_the_manager(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.plug("protections", "LossLimit", LossLimit)
    try:
        spec = {"method": "LossLimit", "trade_limit": 2, "stop_duration": "3h"}
        m = manager(spec)
        assert m.protections[0].config() == spec
        m.record_trade(trade(close_h=1.0))
        assert m.allows("BBB", HOUR)[0]
        m.record_trade(trade(close_h=2.0))
        assert not m.allows("BBB", 2 * HOUR)[0] and not m.allows("AAA", 5 * HOUR - 1)[0]
        assert m.allows("BBB", 5 * HOUR)[0]
        with pytest.raises(ValueError, match="invalid parameters for LossLimit"):
            build_protection({"method": "LossLimit", "trade_limit": 2})
    finally:
        layers.unplug("protections", "LossLimit")
    with pytest.raises(ValueError, match="unknown protection 'LossLimit'"):
        build_protection({"method": "LossLimit", "trade_limit": 2, "stop_duration": "3h"})


def test_a_switched_off_protection_is_refused_under_every_spelling(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    layers.disable("protections", "CooldownPeriod")
    try:
        assert "CooldownPeriod" not in protections.names()
        for method in ("CooldownPeriod", "Cooldown"):
            with pytest.raises(ValueError, match="switched off"):
                manager({"method": method, "stop_duration": "1h"})
    finally:
        layers.enable("protections", "CooldownPeriod")
    layers.disable("protections", "Cooldown")
    try:
        with pytest.raises(ValueError, match="switched off"):
            build_protection({"method": "Cooldown", "stop_duration": "1h"})
        assert isinstance(
            build_protection({"method": "CooldownPeriod", "stop_duration": "1h"}), CooldownPeriod
        )
    finally:
        layers.enable("protections", "Cooldown")
    assert isinstance(
        build_protection({"method": "Cooldown", "stop_duration": "1h"}), CooldownPeriod
    )


@pytest.mark.parametrize("value", [CooldownPeriod(stop_duration="1h"), ProtectionManager, len])
def test_only_protection_classes_plug_into_the_slot(value):
    with pytest.raises(PluginError, match="Protection subclass"):
        layers.plug("protections", "NotAProtection", value)
    for taken in ("StoplossGuard", "Cooldown"):
        with pytest.raises(PluginError, match="already defined"):
            layers.plug("protections", taken, LossLimit)
    with pytest.raises(PluginError, match="names must match"):
        layers.plug("protections", "loss-limit", LossLimit)
