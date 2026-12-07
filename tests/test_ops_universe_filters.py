"""Point-in-time universe filter chains on a hand-computed synthetic universe."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal as D

import pytest

from vietquant.core.domain import Bar, to_ns
from vietquant.data.bars import MarketData
from vietquant.data.universe import Listing, Membership, Universe
from vietquant.data.universe_filters import (
    AgeFilter,
    LimitFilter,
    PriceFilter,
    ShuffleFilter,
    SpreadFilter,
    StatusFilter,
    UniverseFilterChain,
    VolatilityFilter,
    VolumeFilter,
    build_filter,
    corwin_schultz_spread,
)
from vietquant.markets import get_market

D0 = date(2026, 1, 5)


def day(i: int) -> date:
    return D0 + timedelta(days=i)


def ts(i: int) -> int:
    return to_ns(datetime.combine(day(i), datetime.min.time(), tzinfo=UTC))


def make(rows: dict[str, list[tuple]]) -> MarketData:
    """rows: symbol -> [(close, volume[, high, low])] one per day from D0."""
    bars = []
    for symbol, series in rows.items():
        for i, row in enumerate(series):
            close, volume = D(str(row[0])), D(str(row[1]))
            high = D(str(row[2])) if len(row) > 2 else close
            low = D(str(row[3])) if len(row) > 3 else close
            bars.append(Bar(symbol, ts(i), close, max(high, close), min(low, close), close, volume))
    return MarketData.from_bars(bars)


# A: 10 x 1000 = 10_000; B: 50 x 300 = 15_000; C: 20 x 400 = 8_000; D: 100 x 50 = 5_000
BASE = {
    "A": [(10, 1000)] * 10,
    "B": [(50, 300)] * 10,
    "C": [(20, 400)] * 10,
    "D": [(100, 50)] * 10,
}


def test_volume_filter_top_n_by_traded_value_needs_full_lookback():
    chain = UniverseFilterChain(make(BASE), [VolumeFilter(top_n=2, lookback=5)])
    assert chain.select(day(3)) == []  # only 4 bars known: below min_obs
    assert chain.select(day(4)) == ["B", "A"]  # 15_000, 10_000
    floor = UniverseFilterChain(make(BASE), [VolumeFilter(lookback=5, min_value=9000)])
    assert floor.select(day(9)) == ["B", "A"]
    multiplied = UniverseFilterChain(
        make(BASE), [VolumeFilter(lookback=5, min_value=9_000_000, value_multiplier=1000)]
    )
    assert multiplied.select(day(9)) == ["B", "A"]
    median = VolumeFilter(lookback=3, statistic="median")
    spiky = make({"A": [(10, 1), (10, 100), (10, 3), (10, 5)]})
    env_chain = UniverseFilterChain(spiky, [median])
    assert env_chain.select(day(3)) == ["A"]
    assert median.traded_value("A", _env(spiky, day(3))) == D(50)  # median of 100, 30, 50


def _env(data, d):
    from vietquant.data.universe_filters import FilterEnv

    return FilterEnv(d, data, universe=None, lag=0, tz=UTC, ticks=None, quotes=None)


def test_membership_uses_only_data_up_to_the_date():
    rows = {k: list(v) for k, v in BASE.items()}
    rows["D"][8] = (100, 100_000)  # a future volume spike: 10M traded value on day 8
    rows["D"][9] = (100, 100_000)
    spiky = UniverseFilterChain(make(rows), [VolumeFilter(top_n=1, lookback=2)])
    calm = UniverseFilterChain(make(BASE), [VolumeFilter(top_n=1, lookback=2)])
    for i in range(1, 8):  # up to day 7 the spike is invisible
        assert spiky.select(day(i)) == calm.select(day(i)) == ["B"]
    assert spiky.select(day(9)) == ["D"]
    lagged = UniverseFilterChain(make(rows), [VolumeFilter(top_n=1, lookback=1)], lag=1)
    assert lagged.select(day(8)) == ["B"]  # lag=1: day 8's own bar is not used
    assert lagged.select(day(9)) == ["D"]


def test_filter_order_matters():
    data = make(BASE)
    volume_then_price = UniverseFilterChain(
        data, [VolumeFilter(top_n=2, lookback=5), PriceFilter(min_price=15)]
    )
    price_then_volume = UniverseFilterChain(
        data, [PriceFilter(min_price=15), VolumeFilter(top_n=2, lookback=5)]
    )
    assert volume_then_price.select(day(9)) == ["B"]  # top 2 = B, A; A is below 15
    assert price_then_volume.select(day(9)) == ["B", "C"]  # B, C, D pass; top 2 by value
    assert volume_then_price.fingerprint() != price_then_volume.fingerprint()


def test_price_filter_range_and_fixed_tick_ratio():
    data = make(BASE)
    assert UniverseFilterChain(data, [PriceFilter(15, 60)]).select(day(0)) == ["B", "C"]
    ticks = {s: D(1) for s in BASE}  # tick/price: A 0.1, B 0.02, C 0.05, D 0.01
    chain = UniverseFilterChain(data, [PriceFilter(max_tick_ratio=0.04)], ticks=ticks)
    assert chain.select(day(0)) == ["B", "D"]
    with pytest.raises(ValueError, match="tick source"):
        UniverseFilterChain(data, [PriceFilter(max_tick_ratio=0.04)]).select(day(0))
    with pytest.raises(ValueError):
        PriceFilter(10, 5)


def test_price_filter_tick_ratio_follows_the_venue_ladder():
    rules = get_market("vn.hose")
    prices = {"X": 9_990, "Y": 10_000, "Z": 100_000}
    assert [rules.ticks.tick(D(p)) for p in prices.values()] == [D(10), D(50), D(100)]
    data = make({s: [(p, 1000)] for s, p in prices.items()})
    # tick / price: X 10/9990, Y 50/10000 = 0.005, Z 100/100000 = 0.001
    ticks = {s: rules for s in prices}
    keep = UniverseFilterChain(data, [PriceFilter(max_tick_ratio=0.002)], ticks=ticks)
    assert keep.select(day(0)) == ["X", "Z"]
    exact = UniverseFilterChain(data, [PriceFilter(max_tick_ratio=10 / 9990)], ticks=ticks)
    assert exact.select(day(0)) == ["X", "Z"]  # <= keeps the boundary
    tight = UniverseFilterChain(data, [PriceFilter(max_tick_ratio=0.001)], ticks=ticks)
    assert tight.select(day(0)) == ["Z"]


def test_corwin_schultz_matches_the_closed_form_for_a_constant_range():
    r = 1.02
    k = 3 - 2 * math.sqrt(2)
    ln = math.log(r)
    alpha = ln * ((2 - math.sqrt(2)) / k - 1 / math.sqrt(k))
    expected = 2 * (math.exp(alpha) - 1) / (1 + math.exp(alpha))
    got = corwin_schultz_spread([102.0, 102.0, 102.0], [100.0, 100.0, 100.0])
    assert got == pytest.approx([expected, expected], rel=1e-12)
    assert expected > 0
    # a gap up (non-overlapping ranges) can make the raw estimate negative: floored at zero
    assert corwin_schultz_spread([101.0, 120.0], [100.0, 118.0]) == [0.0]
    with pytest.raises(ValueError):
        corwin_schultz_spread([1.0], [1.0, 1.0])


def test_spread_filter_quotes_and_corwin_schultz():
    wide = (to_ns(datetime(2026, 1, 1, tzinfo=UTC)), D("99.5"), D("100.5"))  # 100 bps
    tight = (to_ns(datetime(2026, 1, 1, tzinfo=UTC)), D("99.9"), D("100.1"))  # 20 bps
    future = (ts(5), D("1"), D("200"))
    data = make({"A": [(100, 10)] * 6, "B": [(100, 10)] * 6})
    quotes = {"A": [wide, future], "B": [tight]}
    chain = UniverseFilterChain(
        data, [SpreadFilter(50, lookback=1, source="quotes")], quotes=quotes
    )
    assert chain.select(day(2)) == ["B"]
    assert chain.select(day(5)) == ["B"]  # lookback=1 now reads A's last quote: a huge spread
    # corwin-schultz: wide-range symbol is dropped, a tight one kept
    rows = {
        "T": [(100, 1, "100.1", "100")] * 5,
        "W": [(100, 1, 106, 100)] * 5,
    }
    cs = UniverseFilterChain(make(rows), [SpreadFilter(50, lookback=3, source="corwin_schultz")])
    assert cs.select(day(2)) == []  # needs lookback + 1 = 4 bars
    est_t = corwin_schultz_spread([100.1] * 4, [100.0] * 4)
    assert sum(est_t) / 3 * 1e4 < 50
    assert cs.select(day(4)) == ["T"]
    keep = UniverseFilterChain(
        make(rows), [SpreadFilter(50, lookback=3, source="corwin_schultz", on_missing="keep")]
    )
    assert keep.select(day(2)) == ["T", "W"]


def test_volatility_filter_matches_alternating_closed_form():
    up = D("1.01")
    closes = [D(100)]
    for i in range(8):
        closes.append(closes[-1] * up if i % 2 == 0 else closes[-1] / up)
    rows = {"ALT": [(c, 100) for c in closes], "FLAT": [(100, 100)] * 9}
    data = make(rows)
    # last 4 returns alternate +/- ln(1.01): mean 0, sample std = ln(1.01) * sqrt(4/3)
    expected = math.log(1.01) * math.sqrt(4 / 3) * math.sqrt(252)
    flt = VolatilityFilter(lookback=4)
    assert flt.volatility("ALT", _env(data, day(8))) == pytest.approx(expected, rel=1e-9)
    assert flt.volatility("FLAT", _env(data, day(8))) == 0.0
    assert flt.volatility("ALT", _env(data, day(3))) is None
    chain = lambda **kw: UniverseFilterChain(data, [VolatilityFilter(lookback=4, **kw)])  # noqa: E731
    assert chain(min_vol=expected * 0.99).select(day(8)) == ["ALT"]
    assert chain(max_vol=expected * 1.01).select(day(8)) == ["ALT", "FLAT"]
    assert chain(max_vol=expected * 0.99).select(day(8)) == ["FLAT"]


def test_age_filter_counts_days_since_listing_from_the_universe():
    universe = Universe(
        [
            Listing("OLD", "vn.hose", date(2026, 1, 1)),
            Listing("NEW", "vn.hose", date(2026, 1, 8)),
            Listing("GONE", "vn.hose", date(2025, 1, 1), date(2026, 1, 9)),
        ]
    )
    data = make({s: [(10, 100)] * 10 for s in ("OLD", "NEW", "GONE")})
    chain = UniverseFilterChain(data, [AgeFilter(min_days=5)], universe=universe)
    # on 2026-01-10 OLD is 9 days old, NEW 2; GONE was delisted on 01-09 and is not in the base
    assert chain.select(date(2026, 1, 10)) == ["OLD"]
    assert chain.select(date(2026, 1, 8)) == ["GONE", "OLD"]
    assert AgeFilter(min_days=0).age("NEW", _env_u(data, universe, date(2026, 1, 8))) == 0
    capped = UniverseFilterChain(data, [AgeFilter(max_days=3)], universe=universe)
    assert capped.select(date(2026, 1, 10)) == ["NEW"]
    nouniverse = UniverseFilterChain(data, [AgeFilter(min_days=3)])
    assert nouniverse.select(day(2)) == []  # first bar is today (age 2 < 3)... all too young
    assert nouniverse.select(day(5)) == ["GONE", "NEW", "OLD"]


def _env_u(data, universe, d):
    from vietquant.data.universe_filters import FilterEnv

    return FilterEnv(d, data, universe=universe, lag=0, tz=UTC, ticks=None, quotes=None)


def test_shuffle_is_seeded_and_a_permutation():
    data = make({s: [(10, 100)] * 4 for s in "ABCDEFGH"})
    a = UniverseFilterChain(data, [ShuffleFilter(7)])
    b = UniverseFilterChain(data, [ShuffleFilter(7)])
    first = a.select(day(1))
    assert first == b.select(day(1)) and sorted(first) == list("ABCDEFGH")
    assert first != a.select(day(2))  # daily reseed
    fixed = UniverseFilterChain(data, [ShuffleFilter(7, frequency="fixed")])
    assert fixed.select(day(1)) == fixed.select(day(2))
    assert UniverseFilterChain(data, [ShuffleFilter(8)]).select(day(1)) != first
    with pytest.raises(ValueError):
        ShuffleFilter(True)


def test_limit_and_status_filters():
    data = make(BASE)
    chain = UniverseFilterChain(
        data,
        [
            StatusFilter.from_halts({"B": [(day(3), day(6))]}),
            LimitFilter(2, offset=1),
        ],
    )
    assert chain.select(day(2)) == ["B", "C"]  # sorted base A,B,C,D then offset 1, count 2
    assert chain.select(day(3)) == ["C", "D"]  # B halted: A, C, D -> offset 1
    assert chain.select(day(6)) == ["B", "C"]  # halt spell is half-open


def test_universe_base_index_and_market():
    universe = Universe(
        [
            Listing("A", "vn.hose", date(2026, 1, 1)),
            Listing("B", "vn.hnx", date(2026, 1, 1)),
            Listing("C", "vn.hose", date(2026, 1, 1)),
        ],
        [Membership("VN30", "A", date(2026, 1, 1)), Membership("VN30", "B", date(2026, 1, 1))],
    )
    data = make({s: [(10, 100)] * 3 for s in "ABC"})
    assert UniverseFilterChain(data, universe=universe, index="VN30").select(day(1)) == ["A", "B"]
    both = UniverseFilterChain(data, universe=universe, index="VN30", market="vn.hose")
    assert both.select(day(1)) == ["A"]
    with pytest.raises(ValueError):
        UniverseFilterChain(data, index="VN30")


def test_run_builds_dated_membership_and_a_universe():
    rows = {
        "A": [(10, 1000)] * 6,
        "B": [(10, 100)] * 3 + [(10, 5000)] * 3,  # overtakes A on day 3 (lookback 1)
    }
    data = make(rows)
    chain = UniverseFilterChain(data, [VolumeFilter(top_n=1, lookback=1)])
    result = chain.run()
    assert [result.symbols(day(i)) for i in range(6)] == [("A",)] * 3 + [("B",)] * 3
    assert result.symbols(day(0) - timedelta(days=1)) == ()  # before the first evaluation
    assert result.is_listed("B", day(4)) and not result.is_listed("A", day(4))
    uni = result.to_universe()
    assert uni.members("filtered", day(2)) == ("A",)
    assert uni.members("filtered", day(3)) == ("B",)
    assert uni.members("filtered", day(5)) == ("B",)
    assert uni.members("filtered", day(6)) == ()  # last spell ends the day after the last date
    sparse = chain.run([day(0), day(3)])  # a coarse schedule: the evaluation stays in force
    assert sparse.symbols(day(2)) == ("A",) and sparse.symbols(day(4)) == ("B",)


def test_fingerprint_is_stable_and_sensitive_to_every_parameter():
    data = make(BASE)
    spec = [
        {"method": "VolumeFilter", "top_n": 2, "lookback": 5},
        {"method": "ShuffleFilter", "seed": 1},
    ]
    a = UniverseFilterChain(data, spec)
    assert a.fingerprint() == UniverseFilterChain(data, spec).fingerprint()
    changed = UniverseFilterChain(
        data, [{"method": "VolumeFilter", "top_n": 3, "lookback": 5}, spec[1]]
    )
    assert changed.fingerprint() != a.fingerprint()
    assert a.spec()[1]["method"] == "VolumeFilter"
    with pytest.raises(ValueError, match="unknown filter"):
        build_filter({"method": "Nope"})
    with pytest.raises(ValueError, match="invalid parameters"):
        build_filter({"method": "VolumeFilter", "bogus": 1})
    with pytest.raises(ValueError):
        VolumeFilter(top_n=0)


# ---------------------------------------------------------------- the universe_filters slot


def test_universe_filters_slot_lists_the_builtins() -> None:
    from vietquant import layers

    registry = layers.slot("universe_filters")
    assert registry.names() == [
        "AgeFilter",
        "LimitFilter",
        "PriceFilter",
        "ShuffleFilter",
        "SpreadFilter",
        "VolatilityFilter",
        "VolumeFilter",
    ]
    assert registry.group == "vietquant.universe_filters"
    assert registry.get("VolumeFilter") is VolumeFilter


def test_universe_filters_slot_plug_disable_and_type_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vietquant import layers
    from vietquant.data.universe_filters import Filter
    from vietquant.plugins import PluginError

    monkeypatch.setattr(layers, "_session", {})

    class ReverseFilter(Filter):
        kind = "ReverseFilter"

        def __init__(self, count: int) -> None:
            self.count = count
            super().__init__({"count": count})

        def select(self, symbols, env):
            return sorted(symbols, reverse=True)[: self.count]

    data = make(BASE)
    spec = [{"method": "ReverseFilter", "count": 2}]
    layers.plug("universe_filters", "ReverseFilter", ReverseFilter)
    try:
        chain = UniverseFilterChain(data, spec)
        assert chain.select(day(9)) == ["D", "C"]
        assert chain.spec()[1] == {"method": "ReverseFilter", "count": 2}
        with pytest.raises(ValueError, match="invalid parameters for ReverseFilter"):
            build_filter({"method": "ReverseFilter", "bogus": 1})
    finally:
        layers.unplug("universe_filters", "ReverseFilter")
    with pytest.raises(ValueError, match="unknown filter 'ReverseFilter'"):
        UniverseFilterChain(data, spec)

    limit = {"method": "LimitFilter", "count": 1}
    layers.disable("universe_filters", "LimitFilter")
    try:
        with pytest.raises(ValueError, match="switched off"):
            build_filter(limit)
        with pytest.raises(ValueError, match="switched off"):
            UniverseFilterChain(data, [limit])
    finally:
        layers.enable("universe_filters", "LimitFilter")
    assert UniverseFilterChain(data, [limit]).select(day(9)) == ["A"]

    for wrong in (ReverseFilter(1), lambda symbols, env: list(symbols), dict):
        with pytest.raises(PluginError, match="is not a vietquant.data.universe_filters.Filter"):
            layers.plug("universe_filters", "WrongType", wrong)
    assert "WrongType" not in layers.slot("universe_filters").known()
