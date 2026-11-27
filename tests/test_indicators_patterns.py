from __future__ import annotations

import random

import pytest

from vietquant.features import patterns

# History: twelve identical bars, so every trailing average is exact:
# body 1, range 2, shadows 0.5 each -> doji / very-short-shadow limit 0.2, near 0.4,
# short-shadow limit 0.5
HIST = [(100.0, 101.5, 99.5, 101.0)] * 12


def candles(*extra):
    rows = [*HIST, *extra]
    return tuple([r[k] for r in rows] for k in range(4))


def signal(name, *extra):
    o, h, low, c = candles(*extra)
    return patterns.detect(name, o, h, low, c)[-1]


def bar(o, c, h=None, low=None):
    return (o, h if h is not None else max(o, c), low if low is not None else min(o, c), c)


# name -> (final candles, expected last signal)
CASES = {
    "doji": ([(100.0, 101.5, 98.5, 100.05)], 100),
    "dragonfly_doji": ([(100.0, 100.1, 98.0, 100.05)], 100),
    "gravestone_doji": ([(100.0, 102.0, 99.98, 100.05)], 100),
    "long_legged_doji": ([(100.0, 102.0, 98.0, 100.05)], 100),
    "rickshaw_man": ([(100.0, 102.0, 98.0, 100.05)], 100),
    "takuri": ([(100.0, 100.1, 98.0, 100.05)], 100),
    "marubozu": ([(100.0, 103.01, 99.99, 103.0)], 100),
    "closing_marubozu": ([(100.0, 103.05, 98.0, 103.0)], 100),
    "belt_hold": ([(100.0, 104.0, 99.95, 103.0)], 100),
    "spinning_top": ([(100.0, 101.5, 99.0, 100.5)], 100),
    "high_wave": ([(100.0, 102.0, 98.5, 100.5)], 100),
    "long_line": ([(100.0, 103.3, 99.7, 103.0)], 100),
    "short_line": ([(100.0, 100.6, 99.9, 100.5)], 100),
    "hammer": ([(99.8, 100.1, 98.0, 100.0)], 100),
    "hanging_man": ([(101.3, 101.6, 99.5, 101.5)], -100),
    "inverted_hammer": ([(99.5, 101.5, 99.45, 99.7)], 100),
    "shooting_star": ([(102.0, 104.0, 102.0, 102.2)], -100),
    "engulfing": ([bar(101.0, 99.5), bar(99.0, 101.5)], 100),
    "harami": ([bar(104.0, 100.0), bar(101.0, 101.5)], 100),
    "harami_cross": ([bar(104.0, 100.0), (102.0, 102.5, 101.5, 102.02)], 100),
    "piercing": ([(104.0, 104.5, 99.8, 100.0), (99.0, 102.7, 98.9, 102.5)], 100),
    "dark_cloud_cover": ([(100.0, 104.2, 99.9, 104.0), (104.5, 104.6, 101.4, 101.5)], -100),
    "doji_star": ([bar(100.0, 104.0), (104.6, 105.0, 104.0, 104.65)], -100),
    "kicking": (
        [(104.0, 104.01, 99.99, 100.0), (105.0, 109.01, 104.99, 109.0)],
        100,
    ),
    "matching_low": ([bar(102.0, 100.0), bar(101.0, 100.01)], 100),
    "homing_pigeon": ([bar(104.0, 100.0), bar(102.5, 101.5)], 100),
    "morning_star": ([bar(106.0, 100.0), bar(99.0, 99.3), bar(99.8, 104.0)], 100),
    "morning_doji_star": ([bar(106.0, 100.0), (99.0, 99.5, 98.5, 99.02), bar(99.8, 104.0)], 100),
    "evening_star": ([bar(100.0, 106.0), bar(107.0, 106.7), bar(106.2, 102.0)], -100),
    "evening_doji_star": (
        [bar(100.0, 106.0), (107.0, 107.5, 106.5, 106.98), bar(106.2, 102.0)],
        -100,
    ),
    "three_white_soldiers": (
        [
            (100.0, 104.05, 99.95, 104.0),
            (102.0, 106.05, 101.95, 106.0),
            (104.0, 108.05, 103.95, 108.0),
        ],
        100,
    ),
    "three_black_crows": (
        [
            bar(100.0, 110.0),
            (109.0, 109.05, 104.95, 105.0),
            (107.0, 107.05, 102.95, 103.0),
            (105.0, 105.05, 100.95, 101.0),
        ],
        -100,
    ),
    "three_inside": ([bar(106.0, 100.0), bar(101.0, 102.2), bar(102.0, 107.0)], 100),
    "three_outside": ([bar(103.0, 101.0), bar(100.5, 103.5), bar(103.6, 105.0)], 100),
    "abandoned_baby": (
        [
            (106.0, 106.1, 99.9, 100.0),
            (98.0, 98.5, 97.5, 98.02),
            (99.0, 104.1, 98.9, 104.0),
        ],
        100,
    ),
    "three_line_strike": (
        [bar(100.0, 102.0), bar(102.0, 104.0), bar(104.0, 106.0), bar(106.5, 99.5)],
        100,
    ),
    "tristar": (
        [(100.0, 100.5, 99.5, 100.02), (98.0, 98.5, 97.5, 98.02), (100.0, 100.5, 99.5, 100.02)],
        100,
    ),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_pattern_fires_on_constructed_candles(name):
    extra, expected = CASES[name]
    assert signal(name, *extra) == expected


def test_mirror_images_give_the_opposite_sign():
    assert signal("marubozu", (103.0, 103.01, 99.99, 100.0)) == -100
    assert signal("belt_hold", (103.0, 103.05, 99.0, 100.0)) == -100
    assert signal("closing_marubozu", (103.0, 104.0, 99.95, 100.0)) == -100
    assert signal("engulfing", bar(99.0, 101.0), bar(102.0, 98.5)) == -100
    assert signal("harami", bar(100.0, 104.0), bar(103.0, 102.5)) == -100
    assert signal("piercing", bar(104.0, 100.0), bar(99.0, 102.5)) == 100
    assert signal("three_inside", bar(100.0, 106.0), bar(105.0, 103.8), bar(104.0, 99.0)) == -100
    assert (
        signal(
            "abandoned_baby",
            (100.0, 106.1, 99.9, 106.0),
            (108.0, 108.5, 107.5, 108.02),
            (107.0, 107.1, 101.9, 102.0),
        )
        == -100
    )
    assert signal("kicking", (100.0, 104.01, 99.99, 104.0), (99.0, 99.01, 94.99, 95.0)) == -100
    # with body 6 vs 4 the earlier marubozu is the longer: by-length follows its (white) colour
    prev, cur = (100.0, 106.01, 99.99, 106.0), (99.0, 99.01, 94.99, 95.0)
    assert signal("kicking", prev, cur) == -100
    assert signal("kicking_by_length", prev, cur) == 100
    assert (
        signal(
            "tristar",
            (100.0, 100.5, 99.5, 100.02),
            (102.0, 102.5, 101.5, 102.02),
            (100.0, 100.5, 99.5, 100.02),
        )
        == -100
    )
    assert (
        signal(
            "three_line_strike",
            bar(106.0, 104.0),
            bar(104.0, 102.0),
            bar(102.0, 100.0),
            bar(99.5, 106.5),
        )
        == -100
    )
    assert signal("doji_star", bar(104.0, 100.0), (99.4, 100.0, 99.0, 99.38)) == 100


def test_ordinary_bars_do_not_trigger_directional_patterns():
    o, h, low, c = candles(*[HIST[0]] * 5)
    result = patterns.detect_all(o, h, low, c)
    quiet = [n for n, sig in result.items() if n not in ("long_line", "short_line", "spinning_top")]
    for name in quiet:
        assert set(result[name]) <= {0}, name
    # identical bars have body == average body, so only the line / top patterns may fire
    assert set(result["short_line"]) <= {0, 100}


def test_negative_cases_are_zero():
    # long white after a doji is not a doji star; a short body is not a harami of a short body
    assert signal("harami", bar(100.0, 100.3), bar(100.1, 100.2)) == 0
    assert signal("engulfing", bar(101.0, 99.5), bar(100.0, 100.5)) == 0
    assert signal("hammer", (101.3, 101.6, 99.5, 101.5)) == 0  # same shape high up is a hanging man
    assert signal("marubozu", (100.0, 101.5, 99.5, 101.0)) == 0
    assert signal("doji", (100.0, 101.5, 99.5, 101.0)) == 0


def test_warmup_and_alignment():
    rng = random.Random(5)
    rows = []
    price = 100.0
    for _ in range(80):
        o = price
        price *= 1 + rng.gauss(0, 0.01)
        rows.append((o, max(o, price) * 1.004, min(o, price) * 0.996, price))
    o, h, low, c = ([r[k] for r in rows] for k in range(4))
    for name, pattern in patterns.PATTERNS.items():
        out = patterns.detect(name, o, h, low, c)
        assert len(out) == 80 and set(out) <= {-100, 0, 100}
        assert not any(out[: 9 + pattern.bars])


def test_every_pattern_is_causal_and_has_a_function():
    rng = random.Random(8)
    rows, price = [], 100.0
    for _ in range(300):
        o = price
        price *= 1 + rng.gauss(0, 0.015)
        rows.append(
            (
                o,
                max(o, price) * (1 + rng.random() * 0.01),
                min(o, price) * (1 - rng.random() * 0.01),
                price,
            )
        )
    o, h, low, c = ([r[k] for r in rows] for k in range(4))
    full = patterns.detect_all(o, h, low, c)
    part = patterns.detect_all(o[:170], h[:170], low[:170], c[:170])
    assert len(patterns.pattern_names()) >= 30
    fired = 0
    for name in patterns.PATTERNS:
        assert full[name][:170] == part[name]
        assert getattr(patterns, f"cdl_{name}")(o, h, low, c) == full[name]
        fired += any(full[name])
    assert fired >= 12  # random data exercises a good share of the family


def test_validation():
    with pytest.raises(ValueError):
        patterns.detect("doji", [1.0], [1.0, 2.0], [1.0], [1.0])
    with pytest.raises(ValueError):
        patterns.detect("doji", [10.0], [9.0], [8.0], [10.0])  # high below open
    with pytest.raises(ValueError):
        patterns.detect("doji", [1.0], [1.0], [float("nan")], [1.0])
    with pytest.raises(ValueError):
        patterns.detect_all([], [], [], [], ["nonsense"])
    assert patterns.detect("doji", [], [], [], []) == []
