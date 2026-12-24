"""AFML-1: CUSUM, daily volatility, triple-barrier and other labels against independent oracles."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta

import pytest

from vietquant.features.events import cusum_events, daily_vol, ewm_std
from vietquant.features.labels import fixed_horizon, meta_labels, trend_scanning, triple_barrier
from vietquant.markets import get_market
from vietquant.ml.cv import purged_kfold

T0 = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)


def stamps(n: int, step: timedelta = timedelta(days=1)) -> list[datetime]:
    return [T0 + i * step for i in range(n)]


def path(bars: list[tuple[float, float, float, float]], first_close: float = 100.0):
    """Bars (open, high, low, close) after an event bar closing at ``first_close``."""
    rows = [(first_close, first_close, first_close, first_close), *bars]
    return (
        [r[3] for r in rows],
        stamps(len(rows)),
        [r[0] for r in rows],
        [r[1] for r in rows],
        [r[2] for r in rows],
    )


def barrier(bars, **kw):
    close, ts, o, h, lo = path(bars)
    kw.setdefault("target", 0.02)
    return triple_barrier(close, ts, [0], open=o, high=h, low=lo, **kw)


# ------------------------------------------------------------------------------------ CUSUM
def reference_cusum(x: list[float], h: list[float]) -> list[int]:
    """AFML snippet 2.4 written as the book does, with explicit running sums."""
    events, s_pos, s_neg = [], 0.0, 0.0
    for i in range(1, len(x)):
        diff = x[i] - x[i - 1]
        s_pos, s_neg = max(0.0, s_pos + diff), min(0.0, s_neg + diff)
        if s_neg < -h[i]:
            s_neg = 0.0
            events.append(i)
        elif s_pos > h[i]:
            s_pos = 0.0
            events.append(i)
    return events


def test_cusum_hand_example():
    assert cusum_events([0, 1, 2, 1, 0, -1, -2], 1.5) == [2, 4, 6]


def test_cusum_matches_reference_recursion_fixed_and_per_bar():
    rng = random.Random(7)
    x = [0.0]
    for _ in range(2000):
        x.append(x[-1] + rng.gauss(0, 1))
    assert cusum_events(x, 3.0) == reference_cusum(x, [3.0] * len(x))
    h = [rng.uniform(1.0, 5.0) for _ in x]
    assert cusum_events(x, h) == reference_cusum(x, h)


def test_cusum_log_and_rejections():
    prices = [100.0, 101.0, 102.1, 99.0, 98.0]
    logs = [math.log(p) for p in prices]
    assert cusum_events(prices, 0.012, log=True) == cusum_events(logs, 0.012)
    with pytest.raises(ValueError):
        cusum_events([1.0, 2.0], 0.0)
    with pytest.raises(ValueError):
        cusum_events([1.0, 2.0, 3.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        cusum_events([1.0, -2.0], 1.0, log=True)
    with pytest.raises(ValueError, match="bool"):
        cusum_events([1.0, 2.0, 3.0], True)


# -------------------------------------------------------------------------------- volatility
def naive_ewm_std(x: list[float], span: int) -> list[float]:
    alpha = 2.0 / (span + 1)
    out = []
    for t in range(len(x)):
        pts = [(x[k], (1 - alpha) ** (t - k)) for k in range(t + 1) if not math.isnan(x[k])]
        w1 = sum(w for _, w in pts)
        w2 = sum(w * w for _, w in pts)
        if len(pts) < 2:
            out.append(float("nan"))
            continue
        mean = sum(v * w for v, w in pts) / w1
        var = sum(w * (v - mean) ** 2 for v, w in pts) / (w1 - w2 / w1)
        out.append(math.sqrt(var))
    return out


def test_ewm_std_matches_direct_weights_and_pandas():
    rng = random.Random(3)
    x = [rng.gauss(0, 1) for _ in range(60)]
    x[10] = float("nan")
    got = ewm_std(x, 20)
    want = naive_ewm_std(x, 20)
    for a, b in zip(got, want, strict=True):
        assert (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b, rel=1e-10)
    pd = pytest.importorskip("pandas")
    ref = pd.Series(x).ewm(span=20).std().tolist()
    for a, b in zip(got, ref, strict=True):
        assert (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b, rel=1e-9)


def test_ewm_std_is_exact_for_a_large_level_and_unaffected_by_an_offset():
    rng = random.Random(4)
    x = [rng.gauss(0, 1e-3) for _ in range(300)]
    x[50] = 1e4  # an outlier, then quiet values
    base = ewm_std(x, 30)
    shifted = ewm_std([v + 1e3 for v in x], 30)
    for a, b in zip(base, shifted, strict=True):
        assert (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b, rel=1e-6)
    want = naive_ewm_std(x, 30)
    for a, b in zip(base, want, strict=True):
        assert (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b, rel=1e-9)


def test_daily_vol_bar_returns_and_calendar_lookback():
    close = [100.0, 101.0, 100.0, 103.0, 104.0, 103.0]
    vol = daily_vol(close, span=3)
    rets = [float("nan")] + [close[i] / close[i - 1] - 1 for i in range(1, len(close))]
    for a, b in zip(vol, naive_ewm_std(rets, 3), strict=True):
        assert (math.isnan(a) and math.isnan(b)) or a == pytest.approx(b)
    # intraday bars, two per day: the 1-day return reaches back to the same time yesterday
    ts = [T0 + timedelta(hours=12 * i) for i in range(8)]
    px = [100.0 + i for i in range(8)]
    v = daily_vol(px, ts, span=2)
    assert all(math.isnan(x) for x in v[:3])  # needs two returns (bars 2.. have one day of history)
    assert not math.isnan(v[3])
    with pytest.raises(ValueError):
        daily_vol([100.0, -1.0], span=2)


def test_features_are_causal_under_future_perturbation():
    rng = random.Random(11)
    close = [100.0]
    for _ in range(399):
        close.append(close[-1] * math.exp(rng.gauss(0, 0.01)))
    ts = stamps(400)
    cut = 250
    perturbed = close[:cut] + [c * rng.uniform(0.5, 2.0) for c in close[cut:]]
    a, b = daily_vol(close, ts, 20)[:cut], daily_vol(perturbed, ts, 20)[:cut]
    assert all(x == y or (math.isnan(x) and math.isnan(y)) for x, y in zip(a, b, strict=True))
    assert [e for e in cusum_events(close, 0.05, log=True) if e < cut] == [
        e for e in cusum_events(perturbed, 0.05, log=True) if e < cut
    ]


# --------------------------------------------------------------------- triple barrier: paths
def test_upper_barrier_first_touch_exact_bar():
    t = barrier([(100, 101, 99.5, 100.5), (100.5, 101.9, 100, 101), (101, 102.5, 100.8, 102.2)])
    assert len(t) == 1
    assert t["touch"][0] == "tp" and t["label"][0] == 1 and t["bars_held"][0] == 3
    assert t["exit_price"][0] == pytest.approx(102.0)
    assert t["ret"][0] == pytest.approx(0.02)
    assert t["gap"][0] is False and t["both_touched"][0] is False
    assert t["t1"][0] == t["label_end"][0] == stamps(4)[3]


def test_lower_barrier_and_labels_sign():
    t = barrier([(100, 100.5, 97.9, 98.5)])
    assert t["touch"][0] == "sl" and t["label"][0] == -1
    assert t["exit_price"][0] == pytest.approx(98.0)


def test_gap_fills_at_open_not_at_barrier():
    up = barrier([(103.0, 104, 102.5, 103.5)])
    assert up["gap"][0] and up["exit_price"][0] == 103.0 and up["label"][0] == 1
    down = barrier([(96.5, 97, 95, 96)])
    assert down["gap"][0] and down["exit_price"][0] == 96.5 and down["label"][0] == -1
    assert down["ret"][0] == pytest.approx(-0.035)


def test_both_barriers_in_one_bar_policies():
    bars = [(100.0, 103.0, 97.0, 100.0)]
    pess = barrier(bars)
    assert pess["touch"][0] == "sl" and pess["both_touched"][0] and pess["exit_price"][0] == 98.0
    assert barrier(bars, intrabar="ohlc")["touch"][0] == "tp"
    assert barrier(bars, intrabar="olhc")["touch"][0] == "sl"
    near_up = [(101.5, 103.0, 99.0, 100.0)]  # high is 1.5 away, low 2.5 away -> high first
    assert barrier(near_up, intrabar="nearest")["touch"][0] == "tp"
    # a short's adverse barrier is the upper one
    short = barrier(bars, side=-1)
    assert short["touch"][0] == "sl" and short["exit_price"][0] == pytest.approx(102.0)
    assert short["label"][0] == 0 and short["ret"][0] == pytest.approx(-0.02)


def test_vertical_barrier_by_bars_and_label_modes():
    flat = [(100, 100.5, 99.5, 100.2), (100.2, 100.6, 99.4, 100.4), (100.4, 100.9, 99.9, 100.6)]
    t = barrier(flat + [(100.6, 101, 100, 100.8)], vertical_bars=3)
    assert t["touch"][0] == "vertical" and t["bars_held"][0] == 3
    assert t["exit_price"][0] == 100.6 and t["label"][0] == 1
    assert barrier(flat, vertical_bars=3, vertical_label="zero")["label"][0] == 0
    # no vertical and no touch before the data end: dropped, or kept with touch="end"
    assert len(barrier(flat)) == 0
    kept = barrier(flat, incomplete="keep")
    assert kept["touch"][0] == "end" and kept["exit_price"][0] == 100.6
    # vertical beyond the data end is incomplete too
    assert len(barrier(flat, vertical_bars=10)) == 0


def test_meta_label_side_semantics():
    t = barrier([(100, 100.5, 97.9, 98.5)], side=1)
    assert t["label"][0] == 0 and t["side"][0] == 1
    s = barrier([(100, 100.5, 97.9, 98.5)], side=-1)  # short: lower barrier is its target
    assert s["touch"][0] == "tp" and s["label"][0] == 1 and s["ret"][0] == pytest.approx(0.02)


def test_disabled_barrier_and_min_ret_and_target_skip():
    t = barrier([(100, 130, 70, 100)], pt_sl=(1.0, None), vertical_bars=1)
    assert t["touch"][0] == "tp"
    assert len(barrier([(100, 103, 97, 100)], min_ret=0.02)) == 0  # target must exceed min_ret
    assert len(barrier([(100, 103, 97, 100)], target=float("nan"))) == 0
    with pytest.raises(ValueError):
        barrier([(100, 103, 97, 100)], pt_sl=(None, None))


def test_next_open_entry_uses_next_bar_open():
    t = barrier([(101.0, 102.9, 100.5, 102.0), (102, 103.5, 101, 103)], entry="next_open")
    # entry 101.0 -> upper 103.02, lower 98.98; bar 1 high 102.9 no touch; bar 2 high 103.5 touches
    assert t["entry_price"][0] == 101.0
    assert t["touch"][0] == "tp" and t["bars_held"][0] == 2
    assert t["exit_price"][0] == pytest.approx(101.0 * 1.02)


def test_min_hold_bars_blocks_early_exits():
    bars = [(100, 103, 99.5, 101), (101, 101.5, 100.5, 101), (101, 101.5, 100.5, 101.2)]
    free = barrier(bars, vertical_bars=3)
    assert free["touch"][0] == "tp" and free["bars_held"][0] == 1
    held = barrier(bars, vertical_bars=3, min_hold_bars=2)
    assert held["touch"][0] == "vertical" and held["bars_held"][0] == 3
    gapped = barrier([*bars[:1], (104, 105, 103, 104.5), bars[2]], vertical_bars=3, min_hold_bars=2)
    assert gapped["gap"][0] and gapped["exit_price"][0] == 104 and gapped["bars_held"][0] == 2
    with pytest.raises(ValueError):
        barrier(bars, vertical_bars=1, min_hold_bars=2)


def test_label_is_causal_and_independent_of_bars_after_t1():
    rng = random.Random(5)
    n = 300
    close = [100.0]
    for _ in range(n - 1):
        close.append(close[-1] * math.exp(rng.gauss(0, 0.01)))
    ts = stamps(n)
    kw = {"target": 0.02, "vertical_bars": 10}
    full = triple_barrier(close, ts, **kw)
    assert len(full) > 0
    k = len(full) // 2
    t_end = full["t1"][k]
    cut = ts.index(t_end)
    mangled = close[: cut + 1] + [c * rng.uniform(0.2, 3.0) for c in close[cut + 1 :]]
    again = triple_barrier(mangled, ts, **kw)
    row = [i for i, t in enumerate(again["ts"]) if t == full["ts"][k]][0]
    for col in ("t1", "exit_price", "label", "touch", "ret"):
        assert again[col][row] == full[col][k]


def test_gamblers_ruin_probability_of_upper_barrier():
    rng = random.Random(2026)
    s, close = 0, []
    for _ in range(60_000):
        close.append(10_000.0 + s)
        s += 1 if rng.random() < 0.5 else -1
    target = [
        2.5 / c for c in close
    ]  # upper = entry + 2.5 (3 steps), lower = entry - 1.5 (2 steps)
    out = triple_barrier(
        close, stamps(len(close), timedelta(minutes=1)), target=target, pt_sl=(1.0, 0.6)
    )
    assert len(out) > 50_000
    up = sum(1 for lab in out["label"] if lab == 1) / len(out)
    assert up == pytest.approx(2 / (3 + 2), abs=0.02)  # P(up first) = sl / (pt + sl)


# ----------------------------------------------------------------- triple barrier: VN rules
def vn_daily(closes, start=datetime(2026, 11, 23, 8, 0, tzinfo=UTC)):
    out, day = [], start
    while len(out) < len(closes):
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def test_rules_snap_barriers_to_the_tick_ladder_against_the_position():
    rules = get_market("vn.hose")
    # entry 25,000 VND, target 2.12%: raw 25,530 / 24,470 -> sell-side snap up to 25,550 / 24,500
    close = [25_000.0, 25_100.0, 25_000.0]
    high = [25_000.0, 25_540.0, 25_560.0]
    low = [25_000.0, 24_900.0, 24_900.0]
    opn = [25_000.0, 25_100.0, 25_000.0]
    out = triple_barrier(
        close, vn_daily(close), [0], target=0.0212, open=opn, high=high, low=low, rules=rules
    )
    assert out["bars_held"][0] == 2 and out["exit_price"][0] == 25_550.0  # 25,540 did not touch
    # and the stop: low 24,490 does not reach the snapped 24,500? it does (24,490 <= 24,500)
    low2 = [25_000.0, 24_490.0, 24_900.0]
    out2 = triple_barrier(
        close,
        vn_daily(close),
        [0],
        target=0.0212,
        open=opn,
        high=[25_000, 25_300, 25_300],
        low=low2,
        rules=rules,
    )
    assert out2["touch"][0] == "sl" and out2["exit_price"][0] == 24_500.0


def test_rules_clip_to_price_band_and_wait_out_a_floor_lock():
    rules = get_market("vn.hose")
    closes = [25_000.0, 26_000.0]
    ts = vn_daily(closes)
    # day 2 band is [23,250, 26,750]; a 10% target puts the upper barrier at 27,500 -> clipped
    out = triple_barrier(
        closes,
        ts,
        [0],
        target=0.10,
        open=[25_000, 26_000],
        high=[25_000, 26_750],
        low=[25_000, 25_900],
        rules=rules,
    )
    assert out["touch"][0] == "tp" and out["exit_price"][0] == 26_750.0 and out["band_clipped"][0]
    # long stop: bar 1 locked at the floor cannot fill; the exit happens on bar 2 at its open (gap)
    closes3 = [25_000.0, 23_250.0, 22_450.0]
    out2 = triple_barrier(
        closes3,
        vn_daily(closes3),
        [0],
        target=0.10,
        open=[25_000, 23_250, 22_400],
        high=[25_000, 23_250, 22_500],
        low=[25_000, 23_250, 22_300],
        rules=rules,
    )
    assert out2["locked_bars"][0] == 1 and out2["bars_held"][0] == 2
    assert out2["touch"][0] == "sl" and out2["gap"][0] and out2["exit_price"][0] == 22_400.0


def test_vertical_sessions_use_the_trading_calendar():
    rules = get_market("vn.hose")
    closes = [25_000.0] * 8
    ts = vn_daily(closes)  # Mon 23 Nov .. Wed 2 Dec (weekends skipped)
    out = triple_barrier(closes, ts, [2], target=0.05, vertical_sessions=3, rules=rules)
    assert out["touch"][0] == "vertical"
    assert out["t1"][0].date().isoformat() == "2026-11-30"  # Wed 25th + 3 sessions: 26, 27, 30
    held = triple_barrier(
        closes,
        ts,
        [2],
        target=0.05,
        vertical_sessions=3,
        min_hold_sessions=2,
        rules=rules,
        high=[25_000.0] * 4 + [27_000.0] * 4,
        low=[25_000.0] * 8,
        open=[25_000.0] * 8,
    )
    assert held["bars_held"][0] >= 2


# ------------------------------------------------------------------------------ other labels
def test_meta_labels_from_unsided_table_and_sided_table():
    close, ts, o, h, lo = path([(100, 100.5, 97.9, 98.5)])
    plain = triple_barrier(close, ts, [0], target=0.02, open=o, high=h, low=lo)
    m = meta_labels(
        plain, primary_side=-1
    )  # short at an unsided stop-out: the move was in its favour
    assert m["meta_label"][0] == 1 and m["side"][0] == -1
    assert meta_labels(plain, {ts[0]: 1})["meta_label"][0] == 0
    assert len(meta_labels(plain, 0)) == 0
    sided = triple_barrier(close, ts, [0], target=0.02, open=o, high=h, low=lo, side=1)
    assert meta_labels(sided)["meta_label"][0] == 0
    with pytest.raises(ValueError):
        meta_labels(sided, 1)
    with pytest.raises(ValueError):
        meta_labels(plain)
    with pytest.raises(ValueError, match="bool"):
        meta_labels(plain, True)
    with pytest.raises(ValueError, match="bool"):
        triple_barrier(close, ts, [0], target=True, open=o, high=h, low=lo)


def test_fixed_horizon_and_trend_scanning():
    close = [100, 101, 99, 102, 98, 103]
    t = fixed_horizon(close, stamps(6), 2)
    assert t["label"] == (-1, 1, -1, 1) and t["ret"][0] == pytest.approx(-0.01)
    band = fixed_horizon(close, stamps(6), 2, threshold=0.0099)
    assert band["label"] == (-1, 1, -1, 0)
    up = trend_scanning([float(i) for i in range(30)], stamps(30), [5, 10], events=[0])
    assert up["label"][0] == 1 and math.isinf(up["tvalue"][0]) and up["span"][0] == 5
    rng = random.Random(1)
    noisy = [0.5 * i + rng.gauss(0, 1) for i in range(40)]
    scan = trend_scanning(noisy, stamps(40), range(5, 21), events=[0, 10])
    assert scan["label"] == (1, 1) and all(s >= 5 for s in scan["span"])
    down = trend_scanning(
        [-0.4 * i + rng.gauss(0, 0.3) for i in range(30)], stamps(30), [10, 20], events=[0]
    )
    assert down["label"][0] == -1


def test_label_end_feeds_purged_cross_validation():
    rng = random.Random(9)
    close = [100.0]
    for _ in range(199):
        close.append(close[-1] * math.exp(rng.gauss(0, 0.01)))
    ts = stamps(200)
    labels = triple_barrier(close, ts, target=0.015, vertical_bars=8)
    splits = purged_kfold(labels, 4, label_end="label_end")
    assert sum(s.purged for s in splits) > 0
    for s in splits:  # no training label window reaches into the test block
        lo = ts[s.test_start]
        assert all(labels["label_end"][i] < lo or labels["ts"][i] > ts[s.test_end] for i in s.train)
