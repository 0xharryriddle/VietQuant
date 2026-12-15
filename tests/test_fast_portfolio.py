"""Fast engine: signals, orders, stops, tradability, cash flows, broadcasting and parity."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal

import pytest

np = pytest.importorskip("numpy", reason="install the optional fast extra")

from vietquant.backtest.config import BacktestConfig  # noqa: E402
from vietquant.backtest.engine import run_backtest  # noqa: E402
from vietquant.backtest.execution import BpsCommission, CompositeCost, FixedBpsSlippage, SellTax  # noqa: E402
from vietquant.backtest.strategy import Strategy  # noqa: E402
from vietquant.data.bars import MarketData, synthetic_universe  # noqa: E402
from vietquant.fast import (  # noqa: E402
    Panel,
    StopSpec,
    backtest,
    from_orders,
    from_signals,
    limit_lock_mask,
)

CASH = 1_000_000.0


def panel_of(o, h=None, l=None, c=None) -> Panel:  # noqa: E741
    o = np.asarray(o, dtype=float)
    c = o.copy() if c is None else np.asarray(c, dtype=float)
    if o.ndim == 1:
        o, c = o[:, None], c[:, None]
    h = None if h is None else np.asarray(h, dtype=float).reshape(o.shape)
    l = None if l is None else np.asarray(l, dtype=float).reshape(o.shape)  # noqa: E741
    return Panel.from_arrays(o, c, high=h, low=l)


def flags(length: int, *at: int) -> np.ndarray:
    out = np.zeros((length, 1), dtype=bool)
    out[list(at)] = True
    return out


# ------------------------------------------------------------------ hand-computed oracles

OPEN10 = [10, 11, 12, 11, 10, 9, 10, 11, 12, 13]
CLOSE10 = [10.5, 11.5, 12, 10.5, 9.5, 9.5, 10.5, 11.5, 12.5, 13]


def test_long_short_both_on_a_ten_bar_path() -> None:
    panel = panel_of(OPEN10, c=CLOSE10)
    entries, exits = flags(10, 0, 5), flags(10, 2, 7)
    kwargs = {"size": 100, "size_type": "amount", "init_cash": CASH}
    # long: buy 11 (bar 1), sell 11 (bar 3); buy 10 (bar 6), sell 12 (bar 8): +200
    long = from_signals(panel, entries, exits, direction="long", **kwargs)
    assert long.equity[0, -1] == pytest.approx(CASH + 200)
    assert [round(x, 9) for x in long.trades["pnl"]] == [0.0, 200.0]
    assert list(long.trades["entry_idx"]) == [1, 6] and list(long.trades["exit_idx"]) == [3, 8]
    # short: the mirror trades: sell 11 / cover 11, sell 10 / cover 12: -200
    short = from_signals(panel, entries, exits, direction="short", **kwargs)
    assert short.equity[0, -1] == pytest.approx(CASH - 200)
    assert list(short.trades["direction"]) == [-1, -1]
    # both with reversal signals: long@11, flip short@11, flip long@10, flip short@12, mark 13
    both = from_signals(panel, entries, exits, direction="both", **kwargs)
    assert both.equity[0, -1] == pytest.approx(CASH + 200)
    assert list(both.trades["direction"]) == [1, -1, 1, -1]
    assert [round(x, 9) for x in both.trades["pnl"]] == [0.0, 100.0, 200.0, -100.0]
    assert list(both.trades["reason"]) == [0, 0, 0, 5]  # the last trade is still open
    assert both.trades.is_open.tolist() == [False, False, False, True]
    # explicit short signals give the same result as the reversal default
    explicit = from_signals(
        panel, entries, exits, short_entries=exits, short_exits=entries, direction="both", **kwargs
    )
    assert np.array_equal(explicit.equity, both.equity)


def test_equity_path_of_a_single_long_trade_with_costs() -> None:
    panel = panel_of(OPEN10, c=CLOSE10)
    result = from_signals(
        panel,
        flags(10, 0),
        flags(10, 4),
        size=100,
        size_type="amount",
        fees=0.001,
        sell_tax=0.002,
        slippage=0.01,
        init_cash=CASH,
    )
    buy_px, sell_px = 11 * 1.01, 9 * 0.99  # open of bar 1 (slipped up), open of bar 5 (down)
    cash = CASH - 100 * buy_px * 1.001
    expected = [CASH, cash + 100 * 11.5, cash + 100 * 12, cash + 100 * 10.5, cash + 100 * 9.5]
    assert result.equity[0, :5] == pytest.approx(expected)
    cash += 100 * sell_px * (1 - 0.001 - 0.002)
    assert result.equity[0, 5:] == pytest.approx([cash] * 5)
    assert result.trades["pnl"][0] == pytest.approx(cash - CASH)
    assert result.turnover[0, 1] == pytest.approx(100 * buy_px / CASH)


def test_accumulate_and_target_percent() -> None:
    panel = panel_of(OPEN10, c=CLOSE10)
    entries = flags(10, 0, 2)
    plain = from_signals(panel, entries, size=10, size_type="amount", init_cash=CASH)
    more = from_signals(panel, entries, size=10, size_type="amount", accumulate=True)
    assert plain.equity[0, -1] == pytest.approx(CASH + 10 * (13 - 11))  # second entry ignored
    # buy 10 @ 11 (bar 1) and 10 @ 11 (bar 3): marked at 13
    assert more.equity[0, -1] == pytest.approx(CASH + 10 * 2 + 10 * 2)
    assert more.trades["size"][0] == 20 and more.trades["entry_price"][0] == pytest.approx(11)
    # target_percent re-sizes to the target on every accumulated entry
    target = from_signals(
        panel, entries, size=0.5, size_type="target_percent", accumulate=True, init_cash=CASH
    )
    first = 0.5 * CASH / CLOSE10[0]  # decided at close 0, filled at open 1
    equity2 = (CASH - first * 11) + first * CLOSE10[2]  # decision close of bar 2
    held = target.weights[0, 3, 0] * target.equity[0, 3] / CLOSE10[3]  # after the open-3 fill
    assert held == pytest.approx(0.5 * equity2 / CLOSE10[2])


def test_value_and_percent_sizes() -> None:
    panel = panel_of(OPEN10, c=CLOSE10)
    value = from_signals(panel, flags(10, 0), size=5_000, size_type="value", init_cash=CASH)
    assert value.trades["size"][0] == pytest.approx(5_000 / 10.5)
    pct = from_signals(panel, flags(10, 0), size=0.2, size_type="percent", init_cash=CASH)
    assert pct.trades["size"][0] == pytest.approx(0.2 * CASH / 10.5)


def test_conflicting_signals_cancel() -> None:
    panel = panel_of(OPEN10, c=CLOSE10)
    both_bars = from_signals(panel, flags(10, 0, 3), flags(10, 3), size=1, size_type="amount")
    assert list(both_bars.trades["entry_idx"]) == [1]  # the bar-3 entry/exit tie is ignored
    assert both_bars.trades.is_open.tolist() == [True]


# ------------------------------------------------------------------ stops: hand-computed bars


def path(rows: list[tuple[float, float, float, float]]) -> Panel:
    arr = np.array(rows, dtype=float)
    return panel_of(arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3])


def run_long(rows, stops, *, size=10, **kwargs):
    panel = path(rows)
    entries = flags(len(rows), 0)
    return from_signals(
        panel, entries, size=size, size_type="amount", stops=stops, init_cash=CASH, **kwargs
    )


FLAT = (100, 101, 99, 100)


def test_stop_gap_fills_at_the_open_not_the_level() -> None:
    rows = [FLAT, FLAT, (90, 91, 88, 89), FLAT]  # decide 0, fill open 100 at bar 1, gap at bar 2
    r = run_long(rows, StopSpec(sl=0.05))
    assert r.trades["exit_idx"][0] == 2 and r.trades["reason"][0] == 1
    assert r.trades["exit_price"][0] == 90  # the open, not the 95 level
    assert r.equity[0, -1] == pytest.approx(CASH + 10 * (90 - 100))


def test_stop_inside_the_bar_fills_at_the_level() -> None:
    rows = [FLAT, FLAT, (99, 100, 94, 96), FLAT]
    r = run_long(rows, StopSpec(sl=0.05))
    assert r.trades["exit_price"][0] == pytest.approx(95)
    assert r.trades["pnl"][0] == pytest.approx(-50)


def test_not_checked_on_the_entry_bar() -> None:
    rows = [FLAT, (100, 101, 80, 90), FLAT, FLAT]  # entry fills at bar 1 open; low 80 is ignored
    r = run_long(rows, StopSpec(sl=0.05))
    assert r.trades.is_open[0] and r.trades["exit_idx"][0] == 3
    # armed from bar 2 onward: the entry bar's own low never stops the position out


def test_both_levels_hit_in_one_bar_is_pessimistic() -> None:
    rows = [FLAT, FLAT, (100, 110, 94, 100), FLAT]
    r = run_long(rows, StopSpec(sl=0.05, tp=0.05))
    assert r.trades["reason"][0] == 1 and r.trades["exit_price"][0] == pytest.approx(95)


def test_take_profit_gap_open_beats_the_stop_in_the_same_bar() -> None:
    rows = [FLAT, FLAT, (106, 107, 94, 100), FLAT]  # open above tp 105 and low through sl 95
    r = run_long(rows, StopSpec(sl=0.05, tp=0.05))
    assert r.trades["reason"][0] == 2 and r.trades["exit_price"][0] == 106


def test_take_profit_alone_fills_at_the_level_without_slippage() -> None:
    rows = [FLAT, FLAT, (100, 110, 99, 108), FLAT]
    r = run_long(rows, StopSpec(tp=0.05), slippage=0.01)
    assert r.trades["exit_price"][0] == pytest.approx(101 * 1.05)  # limit: no slippage
    stop = run_long([FLAT, FLAT, (99, 100, 90, 96), FLAT], StopSpec(sl=0.05), slippage=0.01)
    # entry fill 100 * 1.01 = 101 -> level 95.95; slipped sell 95.95 * 0.99, clamped to [90, 100]
    assert stop.trades["exit_price"][0] == pytest.approx(95.95 * 0.99)


def test_trailing_stop_uses_completed_bars_only() -> None:
    rows = [
        FLAT,
        (100, 104, 100, 103),  # entry bar: high 104 counts for later bars
        (103, 120, 101, 118),  # level = 104 * 0.9 = 93.6 (not touched); high 120 is not used yet
        (118, 119, 100, 101),  # level = 120 * 0.9 = 108 -> low 100 hits, gap? open 118 > 108
        FLAT,
    ]
    r = run_long(rows, StopSpec(tsl=0.10))
    assert r.trades["reason"][0] == 3
    assert r.trades["exit_idx"][0] == 3 and r.trades["exit_price"][0] == pytest.approx(108)


def test_trailing_stop_with_activation_and_absolute_delta() -> None:
    rows = [FLAT, (100, 102, 99, 101), (101, 104, 100, 103), (103, 104, 96, 97), FLAT, FLAT]
    # activation +3 (price 103): not active until a completed bar's high reaches 103 (bar 2)
    r = run_long(rows, StopSpec(tsl=5.0, tsl_activation=3.0, delta="absolute"))
    # at bar 3 the best completed high is 104 -> level 99; open 103 > 99; low 96 hits -> 99
    assert r.trades["reason"][0] == 3 and r.trades["exit_price"][0] == pytest.approx(99)
    # without reaching the activation the trail never starts
    quiet = run_long(
        [FLAT, (100, 102, 99, 101), (101, 102, 99, 100), (100, 101, 90, 91), FLAT],
        StopSpec(tsl=5.0, tsl_activation=3.0, delta="absolute"),
    )
    assert quiet.trades.is_open[0]


def test_fixed_stop_and_trail_the_tighter_level_wins() -> None:
    rows = [FLAT, (100, 110, 100, 108), (108, 109, 95, 96), FLAT]
    # fixed sl 0.20 -> 80; trail 0.05 off best 110 -> 104.5: the trail is the stop
    r = run_long(rows, StopSpec(sl=0.20, tsl=0.05))
    assert r.trades["reason"][0] == 3 and r.trades["exit_price"][0] == pytest.approx(104.5)


def test_short_stops_mirror_the_long_ones() -> None:
    panel = path([FLAT, FLAT, (100, 106, 99, 104), FLAT])
    r = from_signals(
        panel,
        flags(4, 0),
        direction="short",
        size=10,
        size_type="amount",
        stops=StopSpec(sl=0.05, tp=0.05),
        init_cash=CASH,
    )
    assert r.trades["reason"][0] == 1 and r.trades["exit_price"][0] == pytest.approx(105)
    assert r.trades["pnl"][0] == pytest.approx(-50)
    gap = path([FLAT, FLAT, (93, 94, 90, 92), FLAT])  # open already below the short's tp (95)
    g = from_signals(
        gap,
        flags(4, 0),
        direction="short",
        size=10,
        size_type="amount",
        stops=StopSpec(tp=0.05),
        init_cash=CASH,
    )
    assert g.trades["reason"][0] == 2 and g.trades["exit_price"][0] == 93


def test_time_stop_exits_at_the_next_open_after_n_bars() -> None:
    rows = [
        FLAT,
        (100, 101, 99, 100),
        (101, 102, 100, 101),
        (102, 103, 101, 102),
        (105, 106, 104, 105),
    ]
    r = run_long(rows, StopSpec(time_bars=2))
    # filled at bar 1 open; completed bars 1 and 2 -> exit at the open of bar 3
    assert r.trades["reason"][0] == 4 and r.trades["exit_idx"][0] == 3
    assert r.trades["exit_price"][0] == 102


def test_reentry_after_a_stop_waits_for_the_next_signal() -> None:
    rows = [FLAT, FLAT, (99, 100, 90, 96), FLAT, FLAT, FLAT]
    panel = path(rows)
    r = from_signals(
        panel, flags(6, 0, 3), size=10, size_type="amount", stops=StopSpec(sl=0.05), init_cash=CASH
    )
    assert list(r.trades["entry_idx"]) == [1, 4] and list(r.trades["reason"]) == [1, 5]


# ------------------------------------------------------------------ stops: scalar-loop oracle


def oracle(
    o,
    h,
    l,  # noqa: E741
    c,
    entries,
    exits,
    *,
    side=1,
    size=0.4,
    sl=None,
    tp=None,
    tsl=None,
    act=None,
    time_bars=None,
    fee=0.0,
    slip=0.0,
    tax=0.0,
):
    """Reference loop of the conditional-order contract for one symbol (float, no vectors)."""
    cash, pos, pend = CASH, 0.0, None
    entry = best = 0.0
    e_bar = -1
    equity = []
    for t in range(len(o)):
        if pend is not None:
            delta = pend - pos
            if delta:
                px = o[t] * (1 + slip * np.sign(delta))
                px = min(max(px, l[t]), h[t]) if slip else px
                cash -= (
                    delta * px + fee * abs(delta * px) + (tax * abs(delta * px) if delta < 0 else 0)
                )
                if pos == 0:
                    entry, e_bar, best = px, t, px
                pos += delta
            pend = None
        if pos != 0 and e_bar < t:
            s = np.sign(pos)
            stop = None
            if sl is not None:
                stop = entry * (1 - s * sl)
            trail = None
            if tsl is not None and (act is None or s * (best - (entry * (1 + s * act))) >= 0):
                trail = best * (1 - s * tsl)
            for level in (trail,):
                if level is not None and (stop is None or s * level > s * stop):
                    stop = level
            tpl = None if tp is None else entry * (1 + s * tp)
            adverse, favourable = (l[t], h[t]) if s > 0 else (h[t], l[t])
            stop_hit = stop is not None and s * (stop - adverse) >= 0
            tp_hit = tpl is not None and s * (favourable - tpl) >= 0
            fill = None
            if tp_hit and (s * (o[t] - tpl) >= 0 or not stop_hit):
                fill, slipped = (o[t] if s * (o[t] - tpl) >= 0 else tpl), False
            elif stop_hit:
                fill = o[t] if s * (stop - o[t]) >= 0 else stop
                slipped = True
            if fill is not None:
                px = fill * (1 - s * slip) if slipped else fill
                px = min(max(px, l[t]), h[t]) if slipped and slip else px
                delta = -pos
                cash -= (
                    delta * px + fee * abs(delta * px) + (tax * abs(delta * px) if delta < 0 else 0)
                )
                pos = 0.0
            if pos != 0:
                best = max(best, h[t]) if s > 0 else min(best, l[t])
        elif pos != 0:
            best = max(best, h[t]) if pos > 0 else min(best, l[t])
        eq = cash + pos * c[t]
        equity.append(eq)
        if time_bars is not None and pos != 0 and t - e_bar + 1 >= time_bars:
            pend = 0.0
        if t < len(o) - 1:
            if pos * side <= 0 and entries[t]:
                pend = side * size * eq / c[t]
            elif pos != 0 and exits[t]:
                pend = 0.0
    return np.array(equity)


def random_path(seed: int, length: int = 160):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, length)))
    gap = np.exp(rng.normal(0, 0.012, length))
    open_ = np.concatenate([[100.0], close[:-1]]) * gap
    spread = np.abs(rng.normal(0, 0.012, (2, length)))
    high = np.maximum(open_, close) * (1 + spread[0])
    low = np.minimum(open_, close) * (1 - spread[1])
    entries = rng.random(length) < 0.08
    exits = rng.random(length) < 0.05
    return open_, high, low, close, entries, exits


STOP_CASES = [
    {"sl": 0.03},
    {"tp": 0.04},
    {"tsl": 0.04},
    {"sl": 0.05, "tp": 0.05},
    {"sl": 0.02, "tsl": 0.03},
    {"tsl": 0.03, "act": 0.02},
    {"sl": 0.04, "tp": 0.08, "tsl": 0.05, "time_bars": 9},
    {"time_bars": 4},
]


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("case", STOP_CASES, ids=str)
def test_random_paths_match_the_scalar_oracle(case: dict, side: int, seed: int) -> None:
    o, h, l, c, entries, exits = random_path(seed)  # noqa: E741
    costs = {"fee": 0.0007, "slip": 0.002, "tax": 0.001}
    expected = oracle(o, h, l, c, entries, exits, side=side, **case, **costs)
    spec = StopSpec(
        sl=case.get("sl"),
        tp=case.get("tp"),
        tsl=case.get("tsl"),
        tsl_activation=case.get("act"),
        time_bars=case.get("time_bars"),
    )
    result = from_signals(
        panel_of(o, h, l, c),
        entries[:, None],
        exits[:, None],
        direction="long" if side > 0 else "short",
        size=0.4,
        stops=spec,
        fees=costs["fee"],
        slippage=costs["slip"],
        sell_tax=costs["tax"],
        init_cash=CASH,
        leverage=None,
    )
    assert np.abs(result.equity[0] / expected - 1).max() < 1e-9
    assert len(result.trades) > 2  # the case really trades


# ------------------------------------------------------------------ tradable masks


def test_ceiling_lock_blocks_the_buy_until_it_unlocks() -> None:
    panel = panel_of(OPEN10, c=CLOSE10)
    can_buy = np.ones((10, 1), dtype=bool)
    can_buy[1] = False
    r = from_signals(
        panel, flags(10, 0), size=10, size_type="amount", tradable=(can_buy, np.ones((10, 1), bool))
    )
    assert r.trades["entry_idx"][0] == 2 and r.trades["entry_price"][0] == 12  # open of bar 2
    both = from_signals(panel, flags(10, 0), size=10, size_type="amount", tradable=can_buy)
    assert both.trades["entry_idx"][0] == 2


def test_floor_lock_blocks_a_sell_and_a_stop_exit_waits_for_the_next_open() -> None:
    rows = [FLAT, FLAT, (99, 100, 90, 92), (92, 93, 90, 91), (91, 92, 90, 91), FLAT]
    can_sell = np.ones((6, 1), dtype=bool)
    can_sell[2] = False  # the stop triggers on bar 2 but the bar is floor-locked
    r = from_signals(
        path(rows),
        flags(6, 0),
        size=10,
        size_type="amount",
        stops=StopSpec(sl=0.05),
        tradable=(np.ones((6, 1), bool), can_sell),
        init_cash=CASH,
    )
    assert r.trades["exit_idx"][0] == 3 and r.trades["exit_price"][0] == 92  # next open
    assert r.trades["reason"][0] == 1
    # a sell *signal* on a floor-locked fill bar is retried the next bar
    panel = panel_of(OPEN10, c=CLOSE10)
    locked = np.ones((10, 1), dtype=bool)
    locked[3] = False
    s = from_signals(
        panel,
        flags(10, 0),
        flags(10, 2),
        size=10,
        size_type="amount",
        tradable=(np.ones((10, 1), bool), locked),
    )
    assert s.trades["exit_idx"][0] == 4


def test_limit_lock_mask_finds_ceiling_and_floor_bars() -> None:
    close = np.array([100.0, 107.0, 107.0, 99.51, 99.51, 100.0])
    open_ = np.array([100.0, 107.0, 107.0, 99.51, 99.51, 100.0])
    panel = Panel.from_arrays(open_, close, high=close, low=close)
    can_buy, can_sell = limit_lock_mask(panel, band=0.07)
    assert can_buy[:, 0].tolist() == [True, False, True, True, True, True]
    assert can_sell[:, 0].tolist() == [True, True, True, False, True, True]
    with pytest.raises(ValueError, match="band"):
        limit_lock_mask(panel, band=1.5)


# ------------------------------------------------------------------ from_orders


def test_from_orders_open_close_and_array_prices() -> None:
    panel = panel_of(OPEN10, c=CLOSE10)
    size = np.full((10, 1), np.nan)
    size[0], size[4] = 10, -4
    at_open = from_orders(panel, size, init_cash=CASH)
    # 10 shares at open 11 (bar 1), -4 at open 9 (bar 5); marked at 13
    assert at_open.equity[0, -1] == pytest.approx(CASH + 10 * (13 - 11) - 4 * (13 - 9) * 1)
    at_close = from_orders(panel, size, price="close", init_cash=CASH)
    assert at_close.equity[0, -1] == pytest.approx(CASH + 10 * (13 - 10.5) - 4 * (13 - 9.5))
    prices = np.asarray(CLOSE10)[:, None] + 1
    given = from_orders(panel, size, price=prices, init_cash=CASH)
    assert given.equity[0, -1] == pytest.approx(CASH + 10 * (13 - 11.5) - 4 * (13 - 10.5))
    nan_price = prices.copy()
    nan_price[0] = np.nan  # no price, no order
    skipped = from_orders(panel, size, price=nan_price, init_cash=CASH)
    assert skipped.equity[0, -1] == pytest.approx(CASH - 4 * (13 - 10.5))


def test_from_orders_target_forms() -> None:
    panel = panel_of(OPEN10, c=CLOSE10)
    size = np.full((10, 1), np.nan)
    size[0], size[3] = 0.5, 0.25
    r = from_orders(panel, size, size_type="target_percent", init_cash=CASH)
    first = 0.5 * CASH / 10.5
    equity3 = (CASH - first * 11) + first * CLOSE10[3]
    second = 0.25 * equity3 / CLOSE10[3]
    assert r.weights[0, 4, 0] * r.equity[0, 4] / CLOSE10[4] == pytest.approx(second)
    assert r.trades["size"][0] == pytest.approx(first)  # one trade: shares reduced to the target
    amount = np.full((10, 1), np.nan)
    amount[0], amount[2] = 7, 3
    t_amt = from_orders(panel, amount, size_type="target_amount", init_cash=CASH)
    assert t_amt.equity[0, -1] == pytest.approx(CASH + 3 * (13 - 11))


# ------------------------------------------------------------------ cash, flows and auto cash


def test_init_cash_auto_is_the_largest_cumulative_net_purchase() -> None:
    panel = panel_of(OPEN10, c=CLOSE10)
    size = np.full((10, 1), np.nan)
    size[0], size[2], size[4], size[6] = 100, 50, -120, 10
    # fills at opens 11, 11, 9, 11: cash 1100, 1650 out, then 1080 back, then 110 out
    r = from_orders(panel, size, init_cash="auto")
    assert r.init_cash[0] == pytest.approx(1650.0)
    assert r.equity[0, 0] == pytest.approx(1650.0)
    with pytest.raises(ValueError, match="auto"):
        from_orders(panel, np.full((10, 1), 0.5), size_type="target_percent", init_cash="auto")
    with pytest.raises(ValueError, match="no cash"):
        from_orders(panel, np.full((10, 1), np.nan), init_cash="auto")


def test_deposits_are_neutral_for_time_weighted_returns() -> None:
    flat = panel_of([10.0] * 8)
    flows = np.zeros(8)
    flows[3] = 500.0
    r = from_signals(flat, np.zeros((8, 1), bool), cash_flows=flows, init_cash=1000.0)
    assert r.equity[0].tolist() == [1000, 1000, 1000, 1500, 1500, 1500, 1500, 1500]
    assert np.all(r.returns == 0)
    stats = r.fast(0).stats
    assert stats["total_return"] == pytest.approx(0.0)
    # with a position: returns equal (equity_t - flow_t) / equity_{t-1} - 1 by hand
    o = [10.0, 10, 11, 12, 11, 12, 13, 13]
    panel = panel_of(o, c=[10.0, 10.5, 11.5, 11.5, 11.5, 12.5, 13, 13])
    deposit = np.zeros(8)
    deposit[4] = 1000.0
    run = from_signals(
        panel, flags(8, 0), size=50, size_type="amount", cash_flows=deposit, init_cash=1000.0
    )
    by_hand = (run.equity[0, 1:] - deposit[1:]) / run.equity[0, :-1] - 1
    assert run.returns[0] == pytest.approx(by_hand)
    # the flow-neutral curve ignores the deposit: same compounding as the run without it
    control = from_signals(panel, flags(8, 0), size=50, size_type="amount", init_cash=1000.0)
    growth = np.prod(1 + run.returns[0, :3])
    assert growth == pytest.approx(np.prod(1 + control.returns[0, :3]))
    assert run.fast(0).stats["total_return"] == pytest.approx(np.prod(1 + run.returns[0]) - 1)
    withdrawal = from_signals(flat, np.zeros((8, 1), bool), cash_flows=-flows, init_cash=1000.0)
    assert np.all(withdrawal.returns == 0) and withdrawal.equity[0, -1] == 500


# ------------------------------------------------------------------ broadcasting


def _grid_inputs(seed: int = 5, length: int = 120, n: int = 3):
    rng = np.random.default_rng(seed)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.015, (length, n)), axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.004, (length, n)))
    high = np.maximum(open_, close) * 1.004
    low = np.minimum(open_, close) * 0.996
    entries = rng.random((length, n)) < 0.1
    exits = rng.random((length, n)) < 0.08
    return Panel.from_arrays(open_, close, high=high, low=low), entries, exits


def test_scalar_cost_equals_a_constant_matrix_and_a_per_set_array() -> None:
    panel, entries, exits = _grid_inputs()
    base = from_signals(panel, entries, exits, size=0.25, fees=0.001, slippage=0.002)
    full = from_signals(
        panel,
        entries,
        exits,
        size=0.25,
        fees=np.full(panel.shape, 0.001),
        slippage=np.full((1, *panel.shape), 0.002),
    )
    per_column = from_signals(
        panel, entries, exits, size=0.25, fees=np.full((1, 3), 0.001), slippage=0.002
    )
    assert np.array_equal(base.equity, full.equity)
    assert np.array_equal(base.equity, per_column.equity)
    # three fee levels in one call equal three single calls
    levels = [0.0, 0.001, 0.005]
    batch = from_signals(panel, entries, exits, size=0.25, fees=levels, slippage=0.002)
    assert batch.equity.shape == (3, 120)
    for i, fee in enumerate(levels):
        single = from_signals(panel, entries, exits, size=0.25, fees=fee, slippage=0.002)
        assert np.array_equal(batch.equity[i], single.equity[0])
    assert batch.metrics()["total_return"][0] > batch.metrics()["total_return"][2]


def test_stop_grids_and_batched_signals_equal_separate_runs() -> None:
    panel, entries, exits = _grid_inputs()
    sls = [0.02, 0.05, 0.1]
    batch = from_signals(panel, entries, exits, size=0.2, stops=StopSpec(sl=sls, tp=0.08))
    stacked = np.stack([entries, np.roll(entries, 3, axis=0), entries])
    multi = from_signals(panel, stacked, exits, size=0.2, stops=StopSpec(sl=sls, tp=0.08))
    for i, sl in enumerate(sls):
        single = from_signals(panel, entries, exits, size=0.2, stops=StopSpec(sl=sl, tp=0.08))
        assert np.array_equal(batch.equity[i], single.equity[0])
    single1 = from_signals(panel, stacked[1], exits, size=0.2, stops=StopSpec(sl=sls[1], tp=0.08))
    assert np.array_equal(multi.equity[1], single1.equity[0])
    assert len(batch.trades.select(set=2)) == len(
        from_signals(panel, entries, exits, size=0.2, stops=StopSpec(sl=0.1, tp=0.08)).trades
    )
    with pytest.raises(ValueError, match="parameter-set"):
        from_signals(panel, stacked, exits, stops=StopSpec(sl=[0.01, 0.02]))


def test_chunking_does_not_change_results() -> None:
    panel, entries, exits = _grid_inputs()
    kwargs = {"size": 0.2, "stops": StopSpec(sl=[0.02, 0.03, 0.05, 0.08, 0.1], tsl=0.06)}
    big = from_signals(panel, entries, exits, **kwargs)
    tiny = from_signals(panel, entries, exits, max_chunk_mb=0.001, **kwargs)
    assert np.array_equal(big.equity, tiny.equity)
    assert np.array_equal(big.trades["pnl"], tiny.trades["pnl"])
    assert np.array_equal(big.trades["set"], tiny.trades["set"])


# ------------------------------------------------------------------ weights engine via the core


def test_backtest_through_the_order_core_matches_the_weight_engine() -> None:
    panel, _, _ = _grid_inputs(seed=9)
    rng = np.random.default_rng(3)
    weights = np.where(rng.random(panel.shape) < 0.2, rng.normal(0, 0.3, panel.shape), np.nan)
    kwargs = {"costs_bps": 5, "slippage_bps": 3, "sell_tax_bps": 10, "initial_cash": 500_000.0}
    plain = backtest(panel, weights, **kwargs)
    core = backtest(panel, weights, cash_flows=np.zeros(panel.shape[0]), **kwargs)
    assert np.abs(core.equity / plain.equity - 1).max() < 1e-12
    assert np.abs(core.turnover - plain.turnover).max() < 1e-12
    assert np.abs(core.weights - plain.weights).max() < 1e-12
    quiet = backtest(panel, weights, stops=StopSpec(sl=0.9), **kwargs)  # never triggers
    assert np.abs(quiet.equity / plain.equity - 1).max() < 1e-12
    stopped = backtest(panel, weights, stops=StopSpec(sl=0.02, tp=0.03), **kwargs)
    assert len(stopped.trades) > 0 and not np.allclose(stopped.equity, plain.equity)
    assert plain.trades is None


def test_backtest_deposits_keep_returns_time_weighted() -> None:
    panel = panel_of([10.0, 10, 10, 10, 10, 10])
    weights = np.full((6, 1), np.nan)
    weights[0] = 0.5
    flows = np.zeros(6)
    flows[3] = 100_000.0
    r = backtest(panel, weights, initial_cash=100_000.0, cash_flows=flows)
    assert r.equity[-1] == pytest.approx(200_000.0)
    assert np.allclose(r.returns, 0.0)
    assert r.stats["total_return"] == pytest.approx(0.0)


# ------------------------------------------------------------------ parity with the event engine

START = datetime(2024, 1, 1, tzinfo=UTC)
SYMBOLS = ["AAA", "BBB", "CCC"]


class Scripted(Strategy):
    """The ``from_signals`` rules (percent size, long and short, reversal) in the event engine."""

    name = "scripted"

    def __init__(self, entries, exits, size, mode) -> None:
        super().__init__()
        self.entries, self.exits, self.size, self.mode = entries, exits, size, mode
        self.bar = 0

    def on_bar(self, ctx) -> None:
        t = self.bar
        self.bar += 1
        for j, symbol in enumerate(ctx.symbols):
            held = ctx._held(symbol)
            long_in, long_out = bool(self.entries[t, j]), bool(self.exits[t, j])
            if self.mode == "long":
                if long_in and not long_out and held <= 0:
                    ctx.order_target_percent(symbol, self.size)
                elif long_out and not long_in and held > 0:
                    ctx.order_target_quantity(symbol, Decimal(0))
            else:  # both: entries are long entries and short exits, exits the mirror
                if long_in and not long_out and held <= 0:
                    ctx.order_target_percent(symbol, self.size)
                elif long_out and not long_in and held >= 0:
                    ctx.order_target_percent(symbol, -self.size)


@pytest.mark.parametrize("mode", ["long", "both"])
@pytest.mark.parametrize("costs", [False, True])
def test_from_signals_matches_the_event_engine(mode: str, costs: bool) -> None:
    instruments, bars = synthetic_universe(SYMBOLS, start=START, periods=250, seed=21)
    instruments = {
        s: type(i)(
            s, i.asset_class, i.currency, Decimal("0.0000001"), Decimal("0.000001"), i.multiplier
        )
        for s, i in instruments.items()
    }
    data = MarketData.from_bars(bars)
    panel = Panel.from_market_data(data)
    rng = np.random.default_rng(4)
    entries = rng.random(panel.shape) < 0.07
    exits = rng.random(panel.shape) < 0.07
    cost = CompositeCost(BpsCommission(Decimal(5)), SellTax(Decimal(10))) if costs else None
    config = BacktestConfig(
        initial_cash=Decimal(1_000_000),
        cost=cost,
        slippage=FixedBpsSlippage(Decimal(3)) if costs else BacktestConfig().slippage,
        max_leverage=Decimal(3),
        allow_short=True,
    )
    event = run_backtest(data, instruments, Scripted(entries, exits, 0.3, mode), config)
    assert not [w for w in event.warnings if "rejected" in w]
    assert len(event.fills) > 20
    result = from_signals(
        panel,
        entries,
        exits,
        size=0.3,
        size_type="percent",
        direction="long" if mode == "long" else "both",
        fees=5e-4 if costs else 0.0,
        sell_tax=1e-3 if costs else 0.0,
        slippage=3e-4 if costs else 0.0,
        leverage=None,
        init_cash=1_000_000.0,
    )
    expected = np.array([float(x) for x in event.equity])
    assert np.abs(result.equity[0] / expected - 1).max() < 1e-8


# ------------------------------------------------------------------ rejected input


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda p, e: from_signals(p, e, size=-1), "nonnegative"),
        (lambda p, e: from_signals(p, e, size_type="bogus"), "size_type"),
        (lambda p, e: from_signals(p, e, direction="sideways"), "direction"),
        (lambda p, e: from_signals(p, e, short_entries=e), "direction='both'"),
        (lambda p, e: from_signals(p, e[:5]), "rows"),
        (lambda p, e: from_signals(p, e.astype(float) * 2), "boolean"),
        (lambda p, e: from_signals(p, e, fees=-0.1), "nonnegative"),
        (lambda p, e: from_signals(p, e, slippage=1.5), "fraction"),
        (lambda p, e: from_signals(p, e, init_cash=0), "positive"),
        (lambda p, e: from_signals(p, e, init_cash="max"), "auto"),
        (lambda p, e: from_signals(p, e, cash_flows=np.zeros(3)), "cash_flows"),
        (lambda p, e: from_signals(p, e, leverage=0), "leverage"),
        (lambda p, e: from_signals(p, e, freq="fortnight"), "freq"),
        (lambda p, e: from_signals(p, e, stops=StopSpec(sl=0.05)), "high/low"),
        (lambda p, e: from_signals(p, e, stops={"sl": 0.05}), "StopSpec"),
        (lambda p, e: from_orders(p, np.full((10, 1), 1.0), price="vwap"), "price"),
        (lambda p, e: from_orders(p, np.full((10, 1), 1.0), size_type="shares"), "size_type"),
        (lambda p, e: from_orders(p, np.full((10, 1), np.inf)), "infinit"),
    ],
)
def test_rejected_input(call, match: str) -> None:
    panel = panel_of(OPEN10, c=CLOSE10)
    with pytest.raises((ValueError, TypeError), match=match):
        call(panel, flags(10, 0))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sl": 0},
        {"sl": -0.1},
        {"tp": float("inf")},
        {"tsl_activation": 0.02},
        {"time_bars": 2.5},
        {"delta": "ticks"},
    ],
)
def test_stop_spec_rejects_bad_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        StopSpec(**kwargs)
    assert not StopSpec().enabled and StopSpec(time_bars=3).enabled


def test_result_accessors() -> None:
    panel, entries, exits = _grid_inputs()
    r = from_signals(panel, entries, exits, size=0.2, stops=StopSpec(sl=[0.03, 0.06]), freq="D")
    one = r.fast(1)
    assert one.equity.shape == (120,) and len(one.trades) == len(r.trades.select(set=1))
    assert one.stats["total_return"] == pytest.approx(r.metrics()["total_return"][1])
    table = r.trades.to_table()
    assert set(table.columns) >= {"symbol", "reason", "pnl"}
    assert r.trades.select(symbol=panel.symbols[0])["symbol"].tolist() == [0] * len(
        r.trades.select(symbol=panel.symbols[0])
    )
    with pytest.raises(ValueError, match="set index"):
        r.fast(5)
    assert from_signals(panel, entries, exits, freq=12).periods_per_year == 12


# ------------------------------------------------------------------ stop parity: event engine


class StopScript(Strategy):
    """Entries by signal; each entry fill releases a protective stop / limit / trailing stop."""

    name = "stop_script"

    def __init__(self, entries, side, size, sl=None, tp=None, tsl=None) -> None:
        super().__init__()
        self.entries, self.side, self.size = entries, side, size
        self.sl, self.tp, self.tsl = sl, tp, tsl
        self.bar = 0

    def on_bar(self, ctx) -> None:
        t = self.bar
        self.bar += 1
        for j, symbol in enumerate(ctx.symbols):
            if ctx._held(symbol) == 0:
                for order in ctx.open_orders(symbol):
                    ctx.cancel(order.id)  # the sibling of the exit that filled
                if self.entries[t, j] and not ctx.open_orders(symbol):
                    if self.tsl is not None:  # the bracket releases a trail from the fill price
                        qty = Decimal(str(self.side * self.size)) * ctx.portfolio.equity
                        qty /= ctx.price(symbol)
                        ctx.bracket(symbol, qty, trail=f"{self.tsl * 1e4:.6f}bps")
                    else:
                        ctx.order_target_percent(symbol, self.side * self.size)

    def on_fill(self, ctx, fill) -> None:
        if self.tsl is not None or ctx._held(fill.symbol) != fill.signed_quantity:
            return
        s, qty, px = self.side, -fill.signed_quantity, fill.price
        if self.sl is not None:
            ctx.stop(
                fill.symbol, qty, px * (1 - s * Decimal(str(self.sl))), reduce_only=True, tag="x"
            )
        if self.tp is not None:
            ctx.order(
                fill.symbol,
                qty,
                limit=px * (1 + s * Decimal(str(self.tp))),
                reduce_only=True,
                tag="x",
            )


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize(
    "case",
    [{"sl": 0.03}, {"tp": 0.03}, {"sl": 0.04, "tp": 0.05}, {"tsl": 0.03}],
    ids=str,
)
def test_stops_match_the_event_engine(case: dict, side: int) -> None:
    instruments, bars = synthetic_universe(
        SYMBOLS, start=START, periods=250, seed=33, annual_vol=0.45
    )
    instruments = {
        s: type(i)(
            s, i.asset_class, i.currency, Decimal("0.000000001"), Decimal("0.000001"), i.multiplier
        )
        for s, i in instruments.items()
    }
    data = MarketData.from_bars(bars)
    panel = Panel.from_market_data(data)
    entries = np.random.default_rng(8).random(panel.shape) < 0.05
    config = BacktestConfig(
        initial_cash=Decimal(1_000_000), max_leverage=Decimal(3), allow_short=True
    )
    event = run_backtest(data, instruments, StopScript(entries, side, 0.25, **case), config)
    assert not [w for w in event.warnings if "rejected" in w]
    result = from_signals(
        panel,
        entries,
        direction="long" if side > 0 else "short",
        size=0.25,
        stops=StopSpec(sl=case.get("sl"), tp=case.get("tp"), tsl=case.get("tsl")),
        leverage=None,
        init_cash=1_000_000.0,
    )
    assert len(result.trades) > 5
    expected = np.array([float(x) for x in event.equity])
    assert np.abs(result.equity[0] / expected - 1).max() < 1e-8


# ------------------------------------------------------------------ price-band locks: exact rules


def _hose_locked_panel():
    """Two HOSE symbols, twelve trading days: ceiling lock on day 3, floor lock on day 5."""
    from datetime import date, time, timedelta
    from decimal import Decimal as D

    from vietquant.core.domain import Bar, to_ns
    from vietquant.markets import vn

    rules = vn.hose()
    days, day = [], date(2026, 11, 9)
    while len(days) < 12:
        if rules.calendar.is_trading_day(day):
            days.append(day)
        day += timedelta(days=1)
    rows = {  # (open, high, low, close): ref 25,000 -> ceiling 26,750; ref 26,500 -> floor 24,650
        0: (25000, 25200, 24900, 25000),
        1: (25000, 25200, 24900, 25000),
        2: (25000, 25200, 24900, 25000),
        3: (26750,) * 4,
        4: (26750, 27000, 26000, 26500),
        5: (24650,) * 4,
        6: (24650, 25000, 24400, 24800),
    }
    for k in range(7, 12):
        rows[k] = (24800, 25000, 24600, 24800)
    bars = [
        Bar(
            symbol,
            to_ns(datetime.combine(days[k], time(0), tzinfo=UTC)),
            D(o),
            D(h),
            D(low),
            D(c),
            D(1_000_000),
        )
        for symbol in ("AAA", "BBB")
        for k, (o, h, low, c) in rows.items()
    ]
    return rules, MarketData.from_bars(bars)


def test_exact_lock_mask_matches_the_bar_engine_refusals() -> None:
    from dataclasses import replace

    from vietquant.backtest.strategy import Context
    from vietquant.core.domain import Instrument
    from vietquant.markets.base import FeeSchedule

    rules, data = _hose_locked_panel()
    rules = replace(rules, fees=FeeSchedule(commission_bps=Decimal(0), sell_tax_bps=Decimal(0)))
    panel = Panel.from_market_data(data)
    can_buy, can_sell = limit_lock_mask(panel, rules)
    assert (~can_buy).nonzero()[0].tolist() == [3, 3] and (~can_buy).nonzero()[1].tolist() == [0, 1]
    assert (~can_sell).nonzero()[0].tolist() == [5, 5]
    # decided at the close of the listed bar, filled the bar after (lots of 100, T+2 settled)
    orders = {  # bar -> {symbol: signed shares}
        0: {"AAA": 1000, "BBB": 1000},
        2: {"AAA": 500, "BBB": -200},  # buy fills into the ceiling lock (refused); sell is fine
        4: {"AAA": 100, "BBB": -800},  # buy into the floor lock is fine; sell is refused
    }
    size = np.full(panel.shape, np.nan)
    for bar, per_symbol in orders.items():
        for symbol, qty in per_symbol.items():
            size[bar, panel.symbols.index(symbol)] = qty

    class Plan(Strategy):
        name = "plan"

        def __init__(self) -> None:
            super().__init__()
            self.bar = -1

        def on_bar(self, ctx: Context) -> None:
            self.bar += 1
            for symbol, qty in orders.get(self.bar, {}).items():
                ctx.order(symbol, Decimal(qty))

    instruments = {s: Instrument(s, currency="VND", tick_size=Decimal(10)) for s in ("AAA", "BBB")}
    config = BacktestConfig(
        initial_cash=Decimal(1_000_000_000),
        base_currency="VND",
        markets={"AAA": rules, "BBB": rules},
        max_leverage=Decimal(3),
    )
    event = run_backtest(data, instruments, Plan(), config)
    fills = sorted(
        (data.timeline.index(f.ts_ns), f.symbol, float(f.signed_quantity), float(f.price))
        for f in event.fills
    )
    result = from_orders(
        panel, size, tradable=(can_buy, can_sell), leverage=None, init_cash=1_000_000_000.0
    )
    shares = result.weights[0] * result.equity[0][:, None] / panel.close
    delta = np.diff(np.vstack([np.zeros((1, 2)), shares]), axis=0)
    fast_fills = sorted(
        (int(t), panel.symbols[j], float(round(delta[t, j], 6)), float(panel.open[t, j]))
        for t, j in zip(*np.nonzero(np.abs(delta) > 1e-6), strict=True)
    )
    assert fills == fast_fills
    # the refused orders filled one bar later, at the next open
    assert (4, "AAA", 500.0, 26750.0) in fills and (6, "BBB", -800.0, 24650.0) in fills
    assert (4, "AAA", 500.0, 26750.0) in fast_fills
    expected = np.array([float(x) for x in event.equity])
    assert np.abs(result.equity[0] / expected - 1).max() < 1e-10
    # without the mask the fast engine would have bought into the ceiling lock
    free = from_orders(panel, size, leverage=None, init_cash=1_000_000_000.0)
    free_shares = free.weights[0] * free.equity[0][:, None] / panel.close
    assert free_shares[3, 0] - free_shares[2, 0] == pytest.approx(500)  # bought into the lock
    assert shares[3, 0] - shares[2, 0] == pytest.approx(0)


def test_lock_mask_inputs_and_overrides() -> None:
    from dataclasses import replace

    from vietquant.markets.base import PriceBand

    rules, data = _hose_locked_panel()
    panel = Panel.from_market_data(data)
    by_symbol = limit_lock_mask(panel, {"AAA": rules})  # BBB has no rules: never locked
    assert by_symbol[0][3].tolist() == [False, True]
    narrow = limit_lock_mask(panel, rules, band=0.05)  # a 5% band: 25,000 -> ceiling 26,250
    assert not narrow[0][3, 0] and narrow[1].all() is not None
    assert replace(rules, band=PriceBand(Decimal("0.07"))).band is not None
    with pytest.raises(ValueError, match="rules"):
        limit_lock_mask(panel)
    with pytest.raises(TypeError, match="rules"):
        limit_lock_mask(panel, {"AAA": 5})
    with pytest.raises(ValueError, match="wide"):
        limit_lock_mask(panel, rules, wide=np.zeros((2, 2), dtype=bool))
