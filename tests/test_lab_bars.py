from __future__ import annotations

import io
import math
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.core.domain import NS_PER_DAY, Bar
from vietquant.data.bars import (
    MarketData,
    RegimeParams,
    load_bars_csv,
    synthetic_universe,
    write_bars_csv,
)

D = Decimal
START = datetime(2020, 1, 1, tzinfo=UTC)


def make_bar(symbol: str, day: int, close: str, volume: str = "100") -> Bar:
    c = D(close)
    return Bar(symbol, day * NS_PER_DAY, c, c + 1, c - 1, c, D(volume))


def small_data() -> MarketData:
    bars = [make_bar("A", d, str(10 + d)) for d in (1, 2, 3, 5)]
    bars += [make_bar("B", d, str(50 + d)) for d in (2, 3, 4)]
    return MarketData.from_bars(reversed(bars))


def test_csv_roundtrip_preserves_bars():
    bars = [
        Bar("AAA", NS_PER_DAY, D("10.01"), D("10.50"), D("9.90"), D("10.25"), D("1234")),
        Bar("BBB", 2 * NS_PER_DAY, D("1"), D("2"), D("1"), D("2"), D("0")),
    ]
    buffer = io.StringIO()
    write_bars_csv(bars, buffer)
    assert load_bars_csv(io.StringIO(buffer.getvalue())) == bars


def test_csv_accepts_offset_timestamps():
    text = "symbol,timestamp,open,high,low,close,volume\nX,1970-01-02T07:00:00+07:00,1,2,1,2,5\n"
    (bar,) = load_bars_csv(io.StringIO(text))
    assert bar.ts_ns == NS_PER_DAY


@pytest.mark.parametrize(
    "text",
    [
        "symbol,time,open,high,low,close,volume\n",
        "symbol,timestamp,open,high,low,close,volume\nX,2020-01-01T00:00:00,1,2,1,2,5\n",
        "symbol,timestamp,open,high,low,close,volume\nX,2020-01-01T00:00:00+00:00,1,2,1\n",
        "symbol,timestamp,open,high,low,close,volume\nX,2020-01-01T00:00:00+00:00,1,2,1,x,5\n",
        "symbol,timestamp,open,high,low,close,volume\nX,2020-01-01T00:00:00+00:00,5,2,1,2,5\n",
    ],
)
def test_csv_rejects_malformed_input(text):
    with pytest.raises(ValueError):
        load_bars_csv(io.StringIO(text))


def test_market_data_history_is_inclusive_and_bounded():
    data = small_data()
    assert data.history("A", 3 * NS_PER_DAY, 2) == [D("12"), D("13")]
    assert data.history("A", 3 * NS_PER_DAY, 10) == [D("11"), D("12"), D("13")]
    # between bars: the latest bar at or before the end, never a later one
    assert data.history("A", 4 * NS_PER_DAY, 1) == [D("13")]
    assert data.history("A", 0, 3) == []
    assert data.history("A", 5 * NS_PER_DAY, 1, field="high") == [D("16")]


def test_market_data_lookup_semantics():
    data = small_data()
    assert data.symbols == ("A", "B")
    assert data.timeline == tuple(d * NS_PER_DAY for d in (1, 2, 3, 4, 5))
    assert data.bar("A", 4 * NS_PER_DAY) is None
    assert data.bar("A", 3 * NS_PER_DAY).close == D("13")
    assert data.last_bar("A", 4 * NS_PER_DAY).close == D("13")
    assert data.last_bar("B", NS_PER_DAY) is None
    ts, closes = data.series("B", "close")
    assert ts == [2 * NS_PER_DAY, 3 * NS_PER_DAY, 4 * NS_PER_DAY]
    assert closes == [D("52"), D("53"), D("54")]


def test_market_data_between_is_inclusive_and_rejects_empty():
    data = small_data().between(2 * NS_PER_DAY, 3 * NS_PER_DAY)
    assert data.timeline == (2 * NS_PER_DAY, 3 * NS_PER_DAY)
    assert data.symbols == ("A", "B")
    with pytest.raises(ValueError):
        small_data().between(100 * NS_PER_DAY, 200 * NS_PER_DAY)


def test_market_data_rejects_invalid_requests():
    data = small_data()
    with pytest.raises(ValueError):
        data.history("A", NS_PER_DAY, 0)
    with pytest.raises(ValueError):
        data.history("A", NS_PER_DAY, 1, field="vwap")
    with pytest.raises(ValueError):
        data.bar("ZZZ", NS_PER_DAY)
    with pytest.raises(ValueError):
        MarketData.from_bars([])
    with pytest.raises(ValueError):
        MarketData.from_bars([make_bar("A", 1, "10"), make_bar("A", 1, "11")])


def universe(seed: int = 7, periods: int = 300, **kwargs):
    symbols = [f"S{i:02d}" for i in range(8)]
    return synthetic_universe(symbols, start=START, periods=periods, seed=seed, **kwargs)


def test_synthetic_is_deterministic_and_seed_sensitive():
    first = universe()
    assert universe() == first
    assert universe(seed=8)[1] != first[1]


def test_synthetic_bars_are_consistent_and_on_tick_grid():
    instruments, bars = universe()
    assert set(instruments) == {f"S{i:02d}" for i in range(8)}
    assert len(bars) == 8 * 300
    assert all(inst.tick_size == D("0.01") and inst.lot_size == 1 for inst in instruments.values())
    for bar in bars:
        assert bar.low <= min(bar.open, bar.close) and bar.high >= max(bar.open, bar.close)
        assert bar.low > 0 and bar.volume >= 1
        for price in (bar.open, bar.high, bar.low, bar.close):
            assert price % D("0.01") == 0
    data = MarketData.from_bars(bars)
    assert data.timeline[0] == int(START.timestamp()) * 10**9
    assert data.timeline[1] - data.timeline[0] == NS_PER_DAY
    assert len(data.timeline) == 300


def test_synthetic_open_gaps_stay_near_previous_close():
    _, bars = universe(periods=500)
    data = MarketData.from_bars(bars)
    gaps = []
    for symbol in data.symbols:
        series = [data.bar(symbol, t) for t in data.timeline]
        gaps += [abs(float(b.open / a.close) - 1) for a, b in zip(series, series[1:], strict=False)]
    assert max(gaps) < 0.15
    assert sum(gaps) / len(gaps) < 0.01


def mean_pairwise_correlation(data: MarketData) -> float:
    returns = {}
    for symbol in data.symbols:
        _, closes = data.series(symbol, "close")
        returns[symbol] = [math.log(float(b / a)) for a, b in zip(closes, closes[1:], strict=False)]

    def corr(x: list[float], y: list[float]) -> float:
        mx, my = sum(x) / len(x), sum(y) / len(y)
        cov = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
        return cov / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))

    names = list(returns)
    pairs = [corr(returns[a], returns[b]) for i, a in enumerate(names) for b in names[i + 1 :]]
    return sum(pairs) / len(pairs)


def test_synthetic_factor_model_induces_positive_correlation():
    _, correlated = universe(periods=800)
    assert mean_pairwise_correlation(MarketData.from_bars(correlated)) > 0.15


def test_synthetic_volume_rises_with_absolute_return():
    _, bars = universe(periods=800)
    data = MarketData.from_bars(bars)
    big, small = [], []
    for symbol in data.symbols:
        series = [data.bar(symbol, t) for t in data.timeline]
        moves = [
            (abs(math.log(float(b.close / a.close))), float(b.volume))
            for a, b in zip(series, series[1:], strict=False)
        ]
        cutoff = sorted(m for m, _ in moves)[len(moves) // 2]
        big += [math.log(v) for m, v in moves if m > cutoff]
        small += [math.log(v) for m, v in moves if m <= cutoff]
    assert sum(big) / len(big) > sum(small) / len(small)


def test_stress_regime_raises_volatility():
    calm = RegimeParams(stress_multiplier=1.0)
    stressed = RegimeParams(stress_multiplier=3.0, p_enter=1.0, p_exit=0.0)

    def realized(regime: RegimeParams) -> float:
        _, bars = universe(periods=400, regime=regime)
        _, closes = MarketData.from_bars(bars).series("S00", "close")
        r = [math.log(float(b / a)) for a, b in zip(closes, closes[1:], strict=False)]
        return math.sqrt(sum(x * x for x in r) / len(r))

    assert realized(stressed) > 2 * realized(calm)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"symbols": []},
        {"symbols": ["A", "A"]},
        {"periods": 0},
        {"annual_vol": 0.0},
        {"n_sectors": 0},
        {"start": datetime(2020, 1, 1)},
    ],
)
def test_synthetic_rejects_invalid_arguments(kwargs):
    args = {"symbols": ["A", "B"], "start": START, "periods": 10, "seed": 1} | kwargs
    with pytest.raises(ValueError):
        synthetic_universe(**args)


def test_regime_params_validate():
    with pytest.raises(ValueError):
        RegimeParams(p_enter=1.5)
    with pytest.raises(ValueError):
        RegimeParams(stress_multiplier=0)
