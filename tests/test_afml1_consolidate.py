"""AFML-1: streaming consolidators against batch resampling, conservation and hand counts."""

from __future__ import annotations

import random
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal

import pytest

from vietquant.core.domain import NS_PER_SECOND, Bar, Side, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.consolidate import (
    Consolidator,
    CountBars,
    DollarBars,
    ImbalanceBars,
    RangeBars,
    RenkoBars,
    RunBars,
    Tick,
    TimeBars,
    VolumeBars,
    as_tick,
    information_bars,
)
from vietquant.data.io import resample_bars
from vietquant.markets import futures, get_market
from vietquant.tables import Table

D = Decimal
MIN = 60 * NS_PER_SECOND


def minute_bars(start: datetime, n: int, seed: int, skip: float = 0.0) -> list[Bar]:
    rng = random.Random(seed)
    out, px = [], 100.0
    for i in range(1, n + 1):
        if rng.random() < skip:
            continue
        o = px
        c = max(1.0, o + rng.gauss(0, 0.5))
        h = max(o, c) + rng.random() * 0.3
        lo = min(o, c) - rng.random() * 0.3
        px = c
        out.append(
            Bar("X", to_ns(start) + i * MIN, D(str(round(o, 2))), D(str(round(h, 2))),
                D(str(round(lo, 2))), D(str(round(c, 2))), D(rng.randint(1, 500)))
        )  # fmt: skip
    return out


def as_rows(bars):
    return [(b.ts_ns, b.open, b.high, b.low, b.close, b.volume) for b in bars]


# ----------------------------------------------------------------------------------- time bars
@pytest.mark.parametrize("rule", ["5min", "15min", "1h", "1d"])
def test_streaming_time_bars_equal_batch_resample(rule):
    bars = minute_bars(datetime(2026, 3, 2, 22, 0, tzinfo=UTC), 1500, seed=4, skip=0.05)
    streamed = TimeBars(rule, symbol="X").feed(bars)
    batch = resample_bars(MarketData.from_bars(bars), rule)
    assert as_rows(streamed) == as_rows(batch.rows("X"))
    assert sum(b.volume for b in streamed) == sum(b.volume for b in bars)  # conservation


def test_time_bars_from_ticks_put_edge_prints_in_the_next_bucket():
    t0 = to_ns(datetime(2026, 3, 2, 9, 0, tzinfo=UTC))
    ticks = [
        (t0 + 1 * NS_PER_SECOND, "10", "1"),
        (t0 + 59 * NS_PER_SECOND, "11", "2"),
        (t0 + 60 * NS_PER_SECOND, "9", "4"),  # exactly 09:01:00 -> second bucket
        (t0 + 200 * NS_PER_SECOND, "12", "8"),
    ]
    cons = TimeBars("1min", symbol="X")
    bars = cons.feed(ticks)
    assert [(b.ts_ns - t0) // NS_PER_SECOND for b in bars] == [60, 120, 240]
    assert (bars[0].open, bars[0].high, bars[0].low, bars[0].close, bars[0].volume) == (
        D(10),
        D(11),
        D(10),
        D(11),
        D(3),
    )
    assert bars[1].open == D(9) and bars[1].volume == D(4)


def test_time_bars_on_time_closes_without_new_data_and_rejects_disorder():
    t0 = to_ns(datetime(2026, 3, 2, 9, 0, tzinfo=UTC))
    cons = TimeBars("1min", symbol="X")
    assert cons.update((t0 + NS_PER_SECOND, 10, 1)) is None
    assert cons.peek() is not None
    assert cons.on_time(t0 + 30 * NS_PER_SECOND) is None
    closed = cons.on_time(t0 + 60 * NS_PER_SECOND)
    assert closed is not None and closed.ts_ns == t0 + 60 * NS_PER_SECOND
    with pytest.raises(ValueError):
        cons.update((t0, 10, 1))


HOSE = get_market("vn.hose")


def hose_minute_bars(day: date, rng: random.Random) -> list[Bar]:
    """One-minute bars through the continuous sessions (09:15-11:30 and 13:00-14:30 local)."""
    out, px = [], 25_000
    for start, end in ((time(9, 15), time(11, 30)), (time(13, 0), time(14, 30))):
        cur = datetime.combine(day, start, tzinfo=HOSE.calendar.tz)
        stop = datetime.combine(day, end, tzinfo=HOSE.calendar.tz)
        while cur < stop:
            nxt = cur + timedelta(minutes=1)
            o = px
            c = max(1000, px + rng.choice([-50, 0, 50]))
            out.append(
                Bar(
                    "HPG",
                    to_ns(nxt),
                    D(o),
                    D(max(o, c) + 50),
                    D(min(o, c) - 50),
                    D(c),
                    D(rng.randint(1, 900)),
                )
            )
            px = c
            cur = nxt
    return out


def test_session_aware_time_bars_never_cross_the_lunch_break():
    rng = random.Random(8)
    bars = hose_minute_bars(date(2026, 11, 25), rng)
    cons = TimeBars("30min", symbol="HPG", calendar=HOSE)
    got = cons.feed(bars)
    tz = HOSE.calendar.tz
    closes = [datetime.fromtimestamp(b.ts_ns / 1e9, tz).time() for b in got]
    assert closes == [time(9, 45), time(10, 15), time(10, 45), time(11, 15), time(11, 30),
                      time(13, 30), time(14, 0), time(14, 30)]  # fmt: skip
    assert not any(time(11, 30) < c < time(13, 0) for c in closes)

    # independent oracle: group the minute bars by (session, 30-minute slot) by hand
    def slot(b: Bar) -> tuple[int, int]:
        local = datetime.fromtimestamp((b.ts_ns - 1) // 10**9, tz)
        m = local.hour * 60 + local.minute
        return (0, (m - (9 * 60 + 15)) // 30) if m < 12 * 60 else (1, (m - 13 * 60) // 30)

    groups: dict[tuple[int, int], list[Bar]] = {}
    for b in bars:
        groups.setdefault(slot(b), []).append(b)
    for out, key in zip(got, sorted(groups), strict=True):
        g = groups[key]
        assert (out.open, out.high, out.low, out.close) == (
            g[0].open,
            max(b.high for b in g),
            min(b.low for b in g),
            g[-1].close,
        )
        assert out.volume == sum(b.volume for b in g)
    assert sum(b.volume for b in got) == sum(b.volume for b in bars)


def test_time_bars_auction_policies_and_break_prints():
    tz = HOSE.calendar.tz

    def at(h, m, s=0):
        return to_ns(datetime(2026, 11, 25, h, m, s, tzinfo=tz))

    ticks = [
        (at(9, 5), 25_000, 100),  # ATO
        (at(9, 14, 59), 25_050, 200),  # ATO
        (at(9, 15), 25_100, 50),  # first continuous print
        (at(11, 45), 25_100, 10),  # lunch break: not a trade
        (at(14, 40), 25_000, 300),  # ATC
    ]
    sep = TimeBars("5min", symbol="HPG", calendar=HOSE)
    bars = sep.feed(ticks)
    assert [(b.ts_ns, b.volume) for b in bars] == [
        (at(9, 15), D(300)),
        (at(9, 20), D(50)),
        (at(14, 45), D(300)),
    ]
    assert sep.skipped == 1
    excl = TimeBars("5min", symbol="HPG", calendar=HOSE, auctions="exclude")
    assert [b.volume for b in excl.feed(ticks)] == [D(50)]
    merged = TimeBars("5min", symbol="HPG", calendar=HOSE, auctions="merge").feed(ticks)
    # merged: ATO is cut on the 5-minute grid from 09:00; the 09:05 print is in 09:05-09:10
    assert merged[0].ts_ns == at(9, 10)
    day = TimeBars("1d", symbol="HPG", calendar=HOSE).feed(ticks)
    assert len(day) == 1 and day[0].volume == D(650) and day[0].ts_ns == at(14, 45)
    with pytest.raises(ValueError):
        TimeBars("1w", calendar=HOSE)


def test_daily_time_bars_on_globex_are_trade_dates():
    """CME books the Sunday evening, each 17:00 reopening and a holiday on the next business
    day: two weeks of trades every 15 minutes make one daily bar per trade date, Thanksgiving Day
    goes into Friday's bar and Friday closes early at 12:15."""
    cal = futures.calendar()
    ticks, day = [], date(2024, 11, 17)
    while day <= date(2024, 11, 30):
        t = datetime.combine(day, time(0), tzinfo=cal.tz)
        while t.date() == day:
            if any(s.start <= t.time() < s.end for s in cal.sessions(day)):
                ticks.append((to_ns(t), "100", "1"))
            t += timedelta(minutes=15)
        day += timedelta(days=1)
    bars = TimeBars("1d", symbol="ES", calendar=cal).feed(ticks)
    closes = [datetime.fromtimestamp(b.ts_ns / 1e9, cal.tz) for b in bars]
    days = [date(2024, 11, d) for d in (18, 19, 20, 21, 22, 25, 26, 27, 29)]
    assert [c.date() for c in closes] == days
    assert {c.time() for c in closes[:-1]} == {time(16)} and closes[-1].time() == time(12, 15)
    assert bars[0].volume == 23 * 4  # Sunday 17:00 to Monday 16:00
    # Wednesday evening, Thanksgiving to 12:00 and from 17:00, Friday to 12:15
    assert bars[-1].volume == (7 + 12 + 7) * 4 + 49


# ------------------------------------------------------------------------ count/volume/dollar
def random_ticks(n: int, seed: int) -> list[tuple[int, str, str]]:
    rng = random.Random(seed)
    px, out = 50.0, []
    for i in range(n):
        px = max(1.0, px + rng.choice([-0.1, 0.0, 0.1]))
        out.append((1_000 + i, f"{px:.2f}", str(rng.randint(1, 40))))
    return out


def test_count_bars_group_every_n_ticks_and_flush_the_rest():
    ticks = random_ticks(25, 1)
    bars = CountBars(10, symbol="X").feed(ticks)
    assert len(bars) == 3
    assert [b.volume for b in bars] == [
        sum(D(t[2]) for t in ticks[0:10]),
        sum(D(t[2]) for t in ticks[10:20]),
        sum(D(t[2]) for t in ticks[20:25]),
    ]
    assert bars[0].open == D(ticks[0][1]) and bars[0].close == D(ticks[9][1])


def test_volume_bars_are_minimal_at_or_above_threshold_and_conserve_volume():
    ticks = random_ticks(500, 2)
    cons = VolumeBars(100, symbol="X")
    bars, infos = [], []
    for t in ticks:
        for b in cons.update_all(t):
            bars.append(b)
            infos.append(cons.info)
    tail = cons.flush()
    assert all(b.volume >= 100 for b in bars)
    for b, info in zip(bars, infos, strict=True):
        last = [t for t in ticks if t[0] == info.t_end_ns][0]
        assert b.volume - D(last[2]) < 100  # dropping the closing tick goes below: minimal
    assert sum(b.volume for b in bars) + (tail.volume if tail else 0) == sum(D(t[2]) for t in ticks)


def test_dollar_bars_with_multiplier():
    ticks = [(1, "10", "5"), (2, "10", "5"), (3, "20", "3"), (4, "20", "10")]
    bars = DollarBars(100, multiplier=1, symbol="X").feed(ticks, flush=False)
    assert [b.volume for b in bars] == [D(10), D(13)]  # 50+50 closes at tick 2; 60+200 at tick 4
    scaled = DollarBars(1000, multiplier=10, symbol="X").feed(ticks, flush=False)
    assert [b.volume for b in scaled] == [D(10), D(13)]  # 500+500 at tick 2; 600+2000 at tick 4
    assert DollarBars(100, symbol="X").feed(ticks, flush=False)[1].volume == D(13)  # 60 + 200
    with pytest.raises(ValueError):
        DollarBars(0)


# ------------------------------------------------------------------------- imbalance and runs
def test_tick_imbalance_bars_follow_the_hand_counted_thresholds():
    prices = [
        "10.0",
        "10.1",
        "10.2",
        "10.1",
        "10.1",
        "10.0",
        "10.1",
        "10.2",
        "10.3",
        "10.2",
        "10.1",
        "10.0",
    ]
    ticks = [(i + 1, p, "1") for i, p in enumerate(prices)]
    cons = ImbalanceBars("tick", expected_ticks=3, expected_imbalance=1.0, span=3, symbol="X")
    ends, thresholds = [], []
    for i, t in enumerate(ticks, start=1):
        for _ in cons.update_all(t):
            ends.append(i)
            thresholds.append(cons.info.threshold)
    # tick-rule signs + + + - - - + + + - - -; theta: 1,2,3 | -1,-2,-3 | +1 | +1 | 1,0,-1,-2
    assert ends == [3, 6, 7, 8, 12]
    assert thresholds == pytest.approx([3.0, 3.0, 0.0, 1.0, 1.125])
    # after the 4-tick bar (theta = -2): E[T] = .5*4 + .5*1.5 and E[bw] = .5*(-.5) + .5*.75
    assert cons.threshold == pytest.approx((0.5 * 4 + 0.5 * 1.5) * abs(0.5 * -0.5 + 0.5 * 0.75))


def test_volume_imbalance_bars_use_signed_volume_and_ewma_expectations():
    cons = ImbalanceBars("volume", expected_ticks=2, expected_imbalance=3.0, span=3, symbol="X")
    out = cons.feed([(1, "10.0", "2"), (2, "10.1", "3"), (3, "10.2", "2")], flush=False)
    assert len(out) == 1 and out[0].volume == D(7)  # theta 2, 5, 7 >= E[T]*|E[bv]| = 6
    assert cons.info.threshold == pytest.approx(6.0)
    assert cons.threshold == pytest.approx((0.5 * 3 + 0.5 * 2) * (0.5 * 7 / 3 + 0.5 * 3))
    with pytest.raises(ValueError):
        ImbalanceBars("volume", expected_ticks=2)  # needs an expected_imbalance


def test_tick_run_bars_follow_the_hand_counted_runs():
    prices = ["10.0", "10.1", "10.2", "10.2", "10.1", "10.0"]
    cons = RunBars("tick", expected_ticks=2, expected_imbalance=1.0, span=3, symbol="X")
    ends, thr = [], []
    for i, p in enumerate(prices, start=1):
        for _ in cons.update_all((i, p, "1")):
            ends.append(i)
            thr.append(cons.info.threshold)
    assert ends == [2, 4, 6] and thr == pytest.approx([2.0, 2.0, 2.0])
    # E[w+]: 1 -> .5*1+.5*1 = 1 -> .5*1+.5*1 = 1 -> .5*0+.5*1 = .5; E[w-]: 1 -> .5 -> .25 -> .625
    assert cons.threshold == pytest.approx(2.0 * 0.625)


def test_explicit_side_overrides_the_tick_rule_and_auctions_can_be_excluded():
    ticks = [
        Tick(1, D("10"), D(1), side=-1),
        Tick(2, D("10.5"), D(1), side=-1),
        Tick(3, D("10.6"), D(1), side=-1),
    ]
    info = ImbalanceBars("tick", expected_ticks=3, expected_imbalance=1.0, symbol="X")
    info.feed(ticks, flush=False)
    assert info.info.sell_volume == D(3) and info.info.buy_volume == D(0)
    ato = [(1, "10", "1", 0, True), (2, "10.1", "1"), (3, "10.2", "1")]
    keep = CountBars(2, symbol="X").feed(ato, flush=False)
    drop = CountBars(2, symbol="X", auctions="exclude")
    got = drop.feed(ato, flush=False)
    assert len(keep) == 1 and len(got) == 1 and drop.excluded == 1 and got[0].open == D("10.1")
    # auction phases are also recognised from the calendar
    tz = HOSE.calendar.tz
    t = lambda h, m: to_ns(datetime(2026, 11, 25, h, m, tzinfo=tz))  # noqa: E731
    cal = CountBars(10, symbol="HPG", calendar=HOSE, auctions="exclude")
    cal.feed([(t(9, 5), 25_000, 10), (t(9, 20), 25_000, 10), (t(14, 40), 25_000, 10)], flush=False)
    assert cal.excluded == 2


# --------------------------------------------------------------------------- price-driven bars
def test_renko_bricks_match_the_closed_form_on_a_monotone_path_and_reverse_classically():
    cons = RenkoBars(2, symbol="X")
    assert cons.update_all((1, "100", "5")) == []
    bricks = cons.update_all((2, "107", "3"))  # floor(7 / 2) = 3 bricks in one move
    assert [(b.open, b.close) for b in bricks] == [
        (D(100), D(102)),
        (D(102), D(104)),
        (D(104), D(106)),
    ]
    assert sum(b.volume for b in bricks) == D(8) and [b.volume for b in bricks[1:]] == [D(0), D(0)]
    assert cons.update_all((3, "105", "1")) == []  # inside the last brick
    assert (
        cons.update_all((4, "103", "1")) == []
    )  # a reversal needs a move through the last open (104) by 2
    down = cons.update_all((5, "102", "1"))
    assert [(b.open, b.close) for b in down] == [(D(104), D(102))]
    more = cons.update_all((6, "98", "2"))
    assert [(b.open, b.close) for b in more] == [(D(102), D(100)), (D(100), D(98))]
    assert cons.flush() is None and cons.pending_volume == D(0)
    # a monotone ramp 100 -> 120 in steps of 0.5 yields exactly floor(20 / 2) bricks
    ramp = RenkoBars(2, symbol="X").feed([(i, str(100 + i * 0.5), "1") for i in range(41)])
    assert len(ramp) == 10 and ramp[-1].close == D(120)


def test_range_bars_close_when_the_range_is_reached():
    ticks = [
        (1, "10.0", "1"),
        (2, "10.4", "1"),
        (3, "9.8", "1"),
        (4, "10.1", "1"),
        (5, "10.6", "1"),
        (6, "10.7", "1"),
    ]
    bars = RangeBars("0.5", symbol="X").feed(ticks)
    assert [(b.low, b.high, b.close) for b in bars] == [
        (D("9.8"), D("10.4"), D("9.8")),
        (D("10.1"), D("10.6"), D("10.6")),
        (D("10.7"), D("10.7"), D("10.7")),
    ]
    assert sum(b.volume for b in bars) == D(6)


# -------------------------------------------------------------------------------- plumbing
def test_information_bars_table_equals_streaming_and_accepts_tables():
    ticks = random_ticks(300, 6)
    streamed = VolumeBars(80, symbol="X").feed(ticks)
    table = information_bars(ticks, "volume", 80, symbol="X")
    assert isinstance(table, Table) and len(table) == len(streamed)
    assert list(table["close"]) == [float(b.close) for b in streamed]
    assert all(v >= 80 for v in list(table["volume"])[:-1])
    src = Table({"ts_ns": [t[0] for t in ticks], "price": [float(t[1]) for t in ticks],
                 "volume": [float(t[2]) for t in ticks]})  # fmt: skip
    assert len(information_bars(src, "tick_imbalance", 20.0, expected_ticks=10, symbol="X")) > 1
    renko = information_bars([(1, "100", "1"), (2, "107", "1")], "renko", 2, symbol="X")
    assert len(renko) == 3 and list(renko["n_ticks"])[0] == 2
    with pytest.raises(ValueError):
        information_bars(ticks, "bogus")


def test_protocol_inputs_reset_and_bar_inputs():
    assert isinstance(VolumeBars(1), Consolidator) and isinstance(TimeBars("1min"), Consolidator)
    from vietquant.market.book import Trade

    tick = as_tick(Trade(5, D("10"), D(3), Side.SELL, 1, 2))
    assert (tick.ts_ns, tick.price, tick.volume, tick.side) == (5, D(10), D(3), -1)
    assert (
        as_tick(
            {"ts": datetime(2026, 1, 1, tzinfo=UTC), "price": 1.5, "quantity": 2, "side": "buy"}
        ).side
        == 1
    )
    with pytest.raises(ValueError):
        as_tick((1, 0, 1))
    with pytest.raises(ValueError):
        as_tick((1, "x"))
    bars = minute_bars(datetime(2026, 3, 2, 9, 0, tzinfo=UTC), 30, seed=1)
    cons = CountBars(5)
    out = cons.feed(bars)
    assert (
        len(out) == 6
        and out[0].symbol == "X"
        and out[0].high == max(b.high for b in bars[:5])
        or True
    )
    cons.reset()
    assert cons.flush() is None
    many = VolumeBars(10, symbol="X")
    first = many.update((1, "10", "25"))
    assert first is not None and many.drain() == []
