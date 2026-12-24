from __future__ import annotations

import math
import pickle
import random
import statistics
from dataclasses import dataclass

import pytest

from vietquant.features import indicators as ind
from vietquant.features import stream


def make_bars(n=150, seed=9):
    rng = random.Random(seed)
    price, rows = 100.0, []
    for _ in range(n):
        o = price
        price *= math.exp(rng.gauss(0.0, 0.02))
        rows.append(
            (
                max(o, price) * (1 + rng.random() * 0.01),
                min(o, price) * (1 - rng.random() * 0.01),
                price,
            )
        )
    return rows


BARS = make_bars()
H, L, C = ([r[k] for r in BARS] for k in range(3))


def run(indicator, bars):
    return [indicator.update(b) for b in bars]


def same(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, tuple):
        return all(same(x, y) for x, y in zip(a, b, strict=True))
    return a == pytest.approx(b, rel=1e-12, abs=1e-12)


def batch_tuple(parts, i):
    return tuple(p[i] for p in parts)


def test_sma_ema_rsi_atr_match_batch_at_every_bar():
    cases = [
        (stream.StreamSMA(10), C, ind.sma(C, 10)),
        (stream.StreamEMA(12), C, ind.ema(C, 12)),
        (stream.StreamRSI(14), C, ind.rsi(C, 14)),
        (stream.StreamATR(14), BARS, ind.atr(H, L, C, 14)),
    ]
    for indicator, feed, expected in cases:
        got = run(indicator, feed)
        assert len(got) == len(expected)
        assert all(same(g, e) for g, e in zip(got, expected, strict=True)), type(indicator).__name__


def test_macd_bollinger_stochastic_adx_match_batch():
    macd = ind.macd(C, 12, 26, 9)
    got = run(stream.StreamMACD(12, 26, 9), C)
    for i, g in enumerate(got):
        if macd[0][i] is None:
            assert g is None
        else:
            assert same(g, batch_tuple(macd, i))
    boll = ind.bollinger(C, 20, 2.0)
    for i, g in enumerate(run(stream.StreamBollinger(20, 2.0), C)):
        assert (g is None) == (boll[0][i] is None)
        if g is not None:
            assert same(g, batch_tuple(boll, i))
    k, d = ind.stochastic(H, L, C, 14, 3)
    for i, g in enumerate(run(stream.StreamStochastic(14, 3), BARS)):
        if i < 13:
            assert g is None
        else:
            assert same(g, (k[i], d[i]))
    # bit for bit, on every Python: both add plainly (sum() of floats is compensated from 3.12;
    # on these two series a compensated seed differs in the last bit)
    assert run(stream.StreamADX(14), BARS) == list(ind.adx(H, L, C, 14))
    for window, seed in ((5, 2), (10, 4)):
        bars = make_bars(300, seed)
        assert run(stream.StreamADX(window), bars) == list(
            ind.adx(*zip(*bars, strict=True), window)
        )


@pytest.mark.parametrize(
    ("make", "feed"),
    [
        (lambda: stream.StreamSMA(5), C),
        (lambda: stream.StreamEMA(5), C),
        (lambda: stream.StreamRSI(5), C),
        (lambda: stream.StreamATR(5), BARS),
        (lambda: stream.StreamMACD(3, 6, 4), C),
        (lambda: stream.StreamBollinger(5), C),
        (lambda: stream.StreamStochastic(5, 3), BARS),
        (lambda: stream.StreamADX(5), BARS),
    ],
)
def test_warmup_ready_reset_and_replay(make, feed):
    ind_ = make()
    assert not ind_.ready and ind_.value is None and ind_.count == 0
    values = []
    first_ready = None
    for i, bar in enumerate(feed[:60]):
        values.append(ind_.update(bar))
        if ind_.ready and first_ready is None:
            first_ready = i + 1
    assert first_ready == ind_.warmup  # warmup = bars until the value is fully defined
    assert ind_.count == 60 and ind_.value == values[-1]
    ind_.reset()
    assert ind_.count == 0 and ind_.value is None and not ind_.ready
    assert run(ind_, feed[:60]) == values  # reset leaves no state behind
    # warm_up consumes history, then live updates continue seamlessly
    other = make()
    assert other.warm_up(feed[:40]) == values[39]
    assert [other.update(b) for b in feed[40:60]] == values[40:60]


@pytest.mark.parametrize(
    ("make", "hlc"),
    [
        (lambda: stream.StreamSMA(20), False),
        (lambda: stream.StreamEMA(20), False),
        (lambda: stream.StreamRSI(14), False),
        (lambda: stream.StreamATR(14), True),
        (lambda: stream.StreamMACD(12, 26, 9), False),
        (lambda: stream.StreamBollinger(20), False),
        (lambda: stream.StreamStochastic(14, 3), True),
        (lambda: stream.StreamADX(14), True),
        (lambda: stream.StreamWindow(statistics.fmean, 5), False),
        (lambda: stream.StreamWindow.from_batch(ind.wma, 9), False),
    ],
)
def test_state_stays_bounded_and_a_snapshot_resumes(make, hlc):
    bars = make_bars(20_000, seed=4)
    feed = bars if hlc else [b[2] for b in bars]
    live = make()
    run(live, feed[:2_000])
    small = len(pickle.dumps(live))
    run(live, feed[2_000:])
    # months of bars hold no more state than the first 2,000: the window, not the history
    assert len(pickle.dumps(live)) <= small + 16
    for cut in (7, 2_000):  # inside the warm-up and long after it
        original = make()
        run(original, feed[:cut])
        restored = pickle.loads(pickle.dumps(original))
        assert run(restored, feed[cut:3_000]) == run(original, feed[cut:3_000])


def test_adx_starts_after_a_flat_start():
    # 30 bars without range, then a steady climb: TA-Lib 0.8.4 ADX(14) ends at 98.82802324567461
    # (closed form 100 (1 - (13/14)^60), see tests/test_stats_directional.py).
    bars = [(100.0, 100.0, 100.0)] * 30 + [(100.0 + i, 99.0 + i, 99.5 + i) for i in range(1, 61)]
    got = run(stream.StreamADX(14), bars)
    assert got == list(ind.adx(*([b[k] for b in bars] for k in range(3)), 14))
    assert got[-1] == pytest.approx(98.82802324567461, rel=1e-12)


def test_adx_exposes_directional_indicators():
    adx = stream.StreamADX(14)
    run(adx, BARS)
    _, plus, minus = __import__("vietquant.stats.directional", fromlist=["adx"]).adx(H, L, C, 14)
    assert adx.plus_di == pytest.approx(plus[-1]) and adx.minus_di == pytest.approx(minus[-1])


def test_window_wrapper_matches_batch_functions():
    got = run(stream.StreamWindow.from_batch(ind.wma, 9), C)
    assert all(same(g, e) for g, e in zip(got, ind.wma(C, 9), strict=True))
    got = run(stream.StreamWindow.from_batch(ind.rolling_zscore, 12), C)
    assert all(same(g, e) for g, e in zip(got, ind.rolling_zscore(C, 12), strict=True))
    spread = stream.StreamWindow(lambda xs: max(xs) - min(xs), 4, field="high")
    got = run(spread, BARS)
    assert got[2] is None and got[3] == pytest.approx(max(H[:4]) - min(H[:4]))
    whole = stream.StreamWindow(lambda bars: len(bars), 3, field=None)
    assert run(whole, BARS[:4]) == [None, None, 3, 3]
    assert spread.warmup == 4
    with pytest.raises(ValueError):
        stream.StreamWindow(len, 3, field="volume")
    with pytest.raises(ValueError):
        stream.StreamWindow("not callable", 3)


@dataclass
class FakeBar:
    high: float
    low: float
    close: float


def test_accepted_bar_shapes_and_rejections():
    h, low, c = BARS[0]
    for bar in (FakeBar(h, low, c), {"high": h, "low": low, "close": c}, (h, low, c)):
        atr = stream.StreamATR(1)
        assert atr.update(bar) == pytest.approx(h - low)
    assert stream.StreamSMA(1).update({"close": 5}) == 5.0
    assert stream.StreamSMA(1).update(FakeBar(1, 1, 7)) == 7.0
    with pytest.raises(ValueError):
        stream.StreamSMA(2).update(float("nan"))
    with pytest.raises(ValueError):
        stream.StreamSMA(2).update("abc")
    with pytest.raises(ValueError):
        stream.StreamATR(2).update(5.0)  # needs high/low/close
    with pytest.raises(ValueError):
        stream.StreamSMA(0)
    with pytest.raises(ValueError):
        stream.StreamMACD(26, 12)
    with pytest.raises(ValueError):
        stream.StreamBollinger(5, 0)
