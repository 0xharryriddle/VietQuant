from __future__ import annotations

import random
from decimal import Decimal

import pytest

from vietquant.core.domain import NS_PER_DAY, Bar
from vietquant.data.bars import MarketData
from vietquant.regimes import (
    REGIME_LABELS,
    RegimeSpec,
    apply_hysteresis,
    apply_regime,
    classify_regimes,
    regime_performance,
)


def switching_market(
    segments: list[tuple[int, float, float]], seed: int = 3, symbol: str = "IDX"
) -> MarketData:
    """Bars whose log returns follow ``(n, drift, vol)`` segments in order."""
    rng = random.Random(seed)
    price = 100.0
    bars = []
    day = 0
    for n, drift, vol in segments:
        for _ in range(n):
            ret = drift + rng.gauss(0.0, vol)
            new = price * (1.0 + ret)
            spread = abs(rng.gauss(0.0, vol)) * price
            hi, lo = max(price, new) + spread, max(0.01, min(price, new) - spread)
            bars.append(
                Bar(
                    symbol,
                    day * NS_PER_DAY,
                    Decimal(f"{price:.4f}"),
                    Decimal(f"{hi:.4f}"),
                    Decimal(f"{lo:.4f}"),
                    Decimal(f"{new:.4f}"),
                    Decimal(1000),
                )
            )
            price, day = new, day + 1
    return MarketData.from_bars(bars)


SEGMENTS = [(150, 0.004, 0.004), (150, 0.0, 0.004), (150, 0.0, 0.02), (150, 0.012, 0.02)] * 2
FAST = RegimeSpec(
    vol_window=10, dir_window=10, percentile_window=120, vol_quantile=0.5, dir_quantile=0.5
)


def noisy_score(n: int = 600, seed: int = 1) -> list[float]:
    rng = random.Random(seed)
    return [0.7 + rng.gauss(0.0, 0.06) for _ in range(n)]


def spells(states: list[bool | None]) -> list[int]:
    lengths, run = [], 0
    previous = None
    for s in states:
        if s is None:
            continue
        if s == previous:
            run += 1
        else:
            if previous is not None:
                lengths.append(run)
            run = 1
        previous = s
    return lengths  # completed spells only


# ----------------------------------------------------------------------------- hysteresis


def test_hysteresis_reduces_switches_against_single_threshold() -> None:
    score = noisy_score()
    single = apply_hysteresis(score, enter=0.7, exit=0.7, min_duration=1)
    banded = apply_hysteresis(score, enter=0.78, exit=0.62, min_duration=1)
    n_single = sum(a != b for a, b in zip(single, single[1:], strict=False))
    n_banded = sum(a != b for a, b in zip(banded, banded[1:], strict=False))
    assert n_single > 100
    assert n_banded < n_single / 3


def test_min_duration_is_respected() -> None:
    score = noisy_score()
    out = apply_hysteresis(score, enter=0.7, exit=0.7, min_duration=7)
    assert min(spells(out)) >= 7
    assert len(spells(out)) < len(
        spells(apply_hysteresis(score, enter=0.7, exit=0.7, min_duration=1))
    )


def test_hysteresis_semantics_and_none_handling() -> None:
    out = apply_hysteresis(
        [None, 0.2, 0.5, 0.9, 0.5, 0.1, 0.5, None, 0.95],
        enter=0.8,
        exit=0.3,
        min_duration=1,
    )
    # first state: 0.2 > (0.8+0.3)/2 is False; 0.5 holds; 0.9 enters; 0.5 holds; 0.1 exits
    assert out == [None, False, False, True, True, False, False, None, True]


def test_hysteresis_is_causal() -> None:
    score = noisy_score(200)
    full = apply_hysteresis(score, enter=0.75, exit=0.65, min_duration=3)
    prefix = apply_hysteresis(score[:120], enter=0.75, exit=0.65, min_duration=3)
    assert full[:120] == prefix


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enter": 0.4, "exit": 0.6, "min_duration": 1},
        {"enter": 0.5, "exit": 0.5, "min_duration": 0},
        {"enter": float("nan"), "exit": 0.5, "min_duration": 1},
    ],
)
def test_hysteresis_rejects_bad_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        apply_hysteresis([0.1, 0.9], **kwargs)


# ----------------------------------------------------------------------------- spec


def test_spec_from_dict_accepts_and_roundtrips() -> None:
    spec = RegimeSpec.from_dict({"vol_window": 30, "direction": "adx", "full_sample": False})
    assert spec.vol_window == 30 and spec.direction == "adx"
    assert RegimeSpec.from_dict(spec.to_dict()) == spec


@pytest.mark.parametrize(
    ("bad", "field"),
    [
        ({"bogus": 1}, "bogus"),
        ({"volatility": "vix"}, "volatility"),
        ({"direction": "rsi"}, "direction"),
        ({"vol_quantile": 1.5}, "vol_quantile"),
        ({"dir_quantile": 0}, "dir_quantile"),
        ({"hysteresis": 0.7}, "hysteresis"),
        ({"min_duration": 0}, "min_duration"),
        ({"vol_window": True}, "vol_window"),
        ({"dir_window": 1.5}, "dir_window"),
        ({"percentile_window": 3}, "percentile_window"),
        ({"shift": -1}, "shift"),
        ({"full_sample": "yes"}, "full_sample"),
    ],
)
def test_spec_from_dict_rejects_naming_the_field(bad: dict, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        RegimeSpec.from_dict(bad)


@pytest.mark.parametrize(
    ("direction", "smallest"),
    [("hurst", 32), ("variance_ratio", 4), ("regression_r2", 3), ("efficiency_ratio", 2)],
)
def test_spec_rejects_a_dir_window_the_indicator_cannot_use(direction: str, smallest: int) -> None:
    # rolling_hurst needs 32 returns, variance_ratio a window of 2q with q >= 2, a rolling
    # regression three points; the spec says so instead of classify_regimes failing later
    with pytest.raises(ValueError, match=f"dir_window must be an integer >= {smallest}"):
        RegimeSpec(direction=direction, dir_window=smallest - 1)
    data = switching_market(SEGMENTS[:2])
    spec = RegimeSpec(direction=direction, dir_window=smallest, percentile_window=50)
    assert any(v is not None for v in classify_regimes(data, "IDX", spec).table["direction"])


def test_spec_from_dict_rejects_non_mapping() -> None:
    with pytest.raises(ValueError, match="object"):
        RegimeSpec.from_dict([1, 2])  # type: ignore[arg-type]


# ----------------------------------------------------------------------------- classify


def test_classify_table_shape_and_warmup() -> None:
    data = switching_market(SEGMENTS)
    result = classify_regimes(data, "IDX", FAST)
    table = result.table
    assert table.columns == (
        "ts", "close", "ret", "vol", "direction", "vol_pct", "dir_pct",
        "high_vol", "trending", "regime",
    )  # fmt: skip
    assert len(table) == 1200
    assert table["regime"][0] is None and table["ret"][0] is None
    labelled = [r for r in table["regime"] if r is not None]
    assert labelled and set(labelled) <= set(REGIME_LABELS)
    assert len(set(labelled)) == 4
    assert sum(result.share().values()) == pytest.approx(1.0)
    assert result.n_switches == sum(a != b for a, b in zip(labelled, labelled[1:], strict=False))
    for row in table.rows():
        if row["regime"] is not None:
            assert row["regime"].startswith("trend" if row["trending"] else "range")
            assert row["regime"].endswith("volatile" if row["high_vol"] else "quiet")


def test_classify_separates_trending_from_ranging_segments() -> None:
    data = switching_market(SEGMENTS)
    table = classify_regimes(data, "IDX", FAST).table
    trending, high_vol = table["trending"], table["high_vol"]

    def share(flags: tuple, lo: int, hi: int) -> float:
        return sum(1 for f in flags[lo:hi] if f) / (hi - lo)

    # percentiles are relative to the trailing window, so judge the bars right after a change
    assert share(trending, 165, 200) < 0.2  # quiet trend -> quiet range
    assert share(trending, 465, 500) > 0.6  # range -> volatile trend (ER jumps)
    assert share(high_vol, 325, 360) > 0.8  # quiet -> volatile


def test_classification_is_causal() -> None:
    data = switching_market(SEGMENTS)
    full = classify_regimes(data, "IDX", FAST).table
    cut_ns = 700 * NS_PER_DAY
    head = classify_regimes(data.between(0, cut_ns), "IDX", FAST).table
    n = len(head)
    assert n == 701
    for column in ("vol", "direction", "vol_pct", "dir_pct", "high_vol", "trending", "regime"):
        assert full[column][:n] == head[column]


@pytest.mark.parametrize(
    ("volatility", "direction"),
    [
        ("atr_pct", "adx"),
        ("realized_vol", "regression_r2"),
        ("atr_pct", "variance_ratio"),
        ("realized_vol", "hurst"),
    ],
)
def test_indicator_choices_produce_regimes(volatility: str, direction: str) -> None:
    data = switching_market(SEGMENTS)
    spec = RegimeSpec(
        volatility=volatility,
        direction=direction,
        vol_window=10,
        dir_window=40,
        percentile_window=120,
        vol_quantile=0.5,
        dir_quantile=0.5,
    )
    result = classify_regimes(data, "IDX", spec)
    assert len({r for r in result.table["regime"] if r is not None}) >= 2


def test_adx_direction_survives_a_flat_start() -> None:
    # 50 bars with high = low = close, then a moving market.  TA-Lib 0.8.4
    # talib.ADX(high, low, close, timeperiod=20) on these bars: 361 values from index 39,
    # ADX[60] = 36.850719210081785, ADX[399] = 37.63681754012862
    data = switching_market([(50, 0.0, 0.0), (350, 0.0, 0.01)])
    direction = classify_regimes(data, "IDX", RegimeSpec(direction="adx")).table["direction"]
    assert [i for i, v in enumerate(direction) if v is not None] == list(range(39, 400))
    assert direction[60] == pytest.approx(36.850719210081785, abs=1e-9)
    assert direction[399] == pytest.approx(37.63681754012862, abs=1e-9)


def test_garch_volatility_is_causal_and_responds() -> None:
    data = switching_market([(400, 0.0, 0.005), (300, 0.0, 0.03)], seed=5)
    spec = RegimeSpec(volatility="garch", dir_window=10, percentile_window=100, vol_quantile=0.5)
    table = classify_regimes(data, "IDX", spec).table
    vol = table["vol"]
    assert vol[100] is None  # warm-up: not enough returns to fit
    calm = [v for v in vol[300:400] if v is not None]
    wild = [v for v in vol[600:700] if v is not None]
    assert calm and wild and min(wild) > max(calm) * 0.9
    assert sum(wild) / len(wild) > 2 * sum(calm) / len(calm)
    head = classify_regimes(data.between(0, 550 * NS_PER_DAY), "IDX", spec).table
    assert table["vol"][: len(head)] == head["vol"]


def test_full_sample_differs_from_causal_and_is_flagged() -> None:
    data = switching_market(SEGMENTS)
    causal = classify_regimes(data, "IDX", FAST)
    teaching = classify_regimes(data, "IDX", RegimeSpec(**{**FAST.to_dict(), "full_sample": True}))
    assert not causal.look_ahead and teaching.look_ahead
    assert teaching.to_dict()["look_ahead"] is True
    assert causal.table["vol_pct"] != teaching.table["vol_pct"]
    # full-sample percentiles of the early bars change when the future changes
    calm_future = switching_market(SEGMENTS[:4] + [(600, 0.0, 0.004)])
    cut = RegimeSpec(**{**FAST.to_dict(), "full_sample": True})
    other = classify_regimes(calm_future, "IDX", cut).table
    assert other["vol_pct"][:600] != teaching.table["vol_pct"][:600]
    other_causal = classify_regimes(calm_future, "IDX", FAST).table
    assert other_causal["vol_pct"][:600] == causal.table["vol_pct"][:600]


def test_result_mask_lags_by_shift() -> None:
    data = switching_market(SEGMENTS)
    result = classify_regimes(data, "IDX", FAST)
    labels = result.labels
    mask = result.mask(["trend_quiet"])
    assert mask[0] is None
    for t in range(1, len(labels)):
        assert mask[t] == (None if labels[t - 1] is None else labels[t - 1] == "trend_quiet")
    assert result.mask(["trend_quiet"], shift=0)[500] == (labels[500] == "trend_quiet")
    with pytest.raises(ValueError, match="unknown regime"):
        result.mask(["sideways"])


def test_result_mask_with_a_shift_beyond_the_series_is_all_unknown() -> None:
    result = classify_regimes(switching_market(SEGMENTS), "IDX", FAST)
    labels = result.labels
    n = len(labels)
    for shift in (n, n + 1, 10 * n):
        assert result.mask(["trend_quiet"], shift=shift) == [None] * n
    last = result.mask(["trend_quiet"], shift=n - 1)
    assert len(last) == n and last[:-1] == [None] * (n - 1)
    assert last[-1] == (None if labels[0] is None else labels[0] == "trend_quiet")


def test_result_to_dict_is_json_safe() -> None:
    import json

    data = switching_market(SEGMENTS[:4])
    payload = classify_regimes(data, "IDX", FAST).to_dict()
    json.dumps(payload, allow_nan=False)
    assert payload["spec"]["vol_window"] == 10
    assert len(payload["table"]["ts"]) == 600


def test_classify_rejects_bad_input() -> None:
    data = switching_market(SEGMENTS[:2])
    with pytest.raises(ValueError, match="unknown symbol"):
        classify_regimes(data, "NOPE", FAST)


# ----------------------------------------------------------------------------- regime returns


def test_apply_regime_uses_previous_close_regime() -> None:
    returns = [0.01, -0.02, 0.03, 0.04, None]
    assert apply_regime(returns, [True, False, True, True, True]) == [0.0, -0.02, 0.0, 0.04, 0.0]
    assert apply_regime(returns, [True, False, True, True, True], shift=0) == [
        0.01, 0.0, 0.03, 0.04, 0.0,
    ]  # fmt: skip
    sized = apply_regime(returns, [1.0, 0.5, None, 1.0, 1.0])
    assert sized == pytest.approx([0.0, -0.02, 0.015, 0.0, 0.0])


def test_apply_regime_never_sees_the_same_bar() -> None:
    returns = [0.01 * ((-1) ** i) for i in range(50)]
    flags = [r > 0 for r in returns]  # an oracle that peeks at the same bar
    oracle = sum(apply_regime(returns, flags, shift=0))
    honest = sum(apply_regime(returns, flags, shift=1))
    assert oracle == pytest.approx(0.25)
    assert honest <= 0.0


def test_apply_regime_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="equal length"):
        apply_regime([0.1, 0.2], [True])
    with pytest.raises(ValueError, match="shift"):
        apply_regime([0.1], [True], shift=-1)
    with pytest.raises(ValueError, match="allowed_or_weights"):
        apply_regime([0.1], ["yes"])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="returns"):
        apply_regime([float("nan")], [True])


def test_regime_performance_hand_computed() -> None:
    returns = [0.01, -0.02, 0.03, 0.01, None, 0.05]
    labels = ["trend_quiet", "trend_quiet", "range_quiet", "range_quiet", "range_quiet", None]
    table = regime_performance(returns, labels, periods_per_year=252)
    rows = {r["regime"]: r for r in table.rows()}
    assert list(rows) == ["trend_quiet", "range_quiet"]
    tq = rows["trend_quiet"]
    assert tq["bars"] == 2 and tq["share"] == pytest.approx(0.5)
    assert tq["ann_return"] == pytest.approx(-0.005 * 252)
    assert tq["ann_vol"] == pytest.approx(0.021213203435596427 * 252**0.5)
    assert tq["hit_rate"] == 0.5
    assert tq["max_drawdown"] == pytest.approx(0.98 - 1.0)
    rq = rows["range_quiet"]
    assert rq["max_drawdown"] == 0.0 and rq["hit_rate"] == 1.0
    assert rq["sharpe"] == pytest.approx(0.02 / 0.014142135623730951 * 252**0.5)


def test_regime_performance_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="equal length"):
        regime_performance([0.1], ["a", "b"])
    with pytest.raises(ValueError, match="periods_per_year"):
        regime_performance([0.1], ["a"], periods_per_year=0)
    assert len(regime_performance([None, 0.1], [None, None])) == 0
