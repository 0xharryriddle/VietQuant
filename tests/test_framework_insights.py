"""Insights, scoring and alpha models (hand-computed paths)."""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.framework import (
    AlphaModel,
    CompositeAlpha,
    Direction,
    EmaCrossAlpha,
    EqualWeighting,
    FrameworkStrategy,
    Insight,
    MeanReversionAlpha,
    MomentumAlpha,
    summarize_insights,
)
from vietquant.core.domain import NS_PER_DAY, Bar, Instrument
from vietquant.data.bars import MarketData

D = Decimal


def flat_bars(closes, symbol="A"):
    """Bars with open = high = low = close, one per day."""
    return [
        Bar(symbol, (i + 1) * NS_PER_DAY, D(str(c)), D(str(c)), D(str(c)), D(str(c)), D(1_000_000))
        for i, c in enumerate(closes)
    ]


class Script(AlphaModel):
    """Emit the listed insights at the given step (1-based call count)."""

    name = "script"

    def __init__(self, plan):
        self.plan, self.calls = plan, 0

    def update(self, ctx, symbols):
        self.calls += 1
        return list(self.plan.get(self.calls, []))


def run(closes, alpha, **kwargs):
    strategy = FrameworkStrategy(alpha, EqualWeighting(gross=0.5), **kwargs)
    result = run_backtest(
        MarketData.from_bars(flat_bars(closes)),
        {"A": Instrument("A")},
        strategy,
        BacktestConfig(initial_cash=D(1_000_000)),
    )
    return strategy, result


CLOSES = [100, 102, 104, 103, 106, 108, 107]


def test_scores_match_hand_computation():
    # step 1: UP 5% over 3 steps (price 100, expires at step 4 where the close is 103)
    # step 2: DOWN 1% over 2 steps (price 102, expires at step 4)
    # step 3: FLAT over 1 step (price 104, expires at step 4)
    plan = {
        1: [Insight("A", Direction.UP, 0.05, 0.9, 3, source="s1")],
        2: [Insight("A", Direction.DOWN, 0.01, period=2, source="s2")],
        3: [Insight("A", Direction.FLAT, period=1, source="s3")],
    }
    strategy, result = run(CLOSES, Script(plan), flat_tolerance=0.01)
    scores = {s.source: s for s in strategy.scores()}
    assert set(scores) == {"s1", "s2", "s3"}
    up, down, flat = scores["s1"], scores["s2"], scores["s3"]
    assert up.realized == pytest.approx(103 / 100 - 1)
    assert up.hit and up.magnitude_error == pytest.approx(0.03 - 0.05)
    assert down.realized == pytest.approx(103 / 102 - 1)
    assert not down.hit and down.magnitude_error == pytest.approx((103 / 102 - 1) + 0.01)
    assert flat.realized == pytest.approx(103 / 104 - 1)
    assert flat.hit  # |-0.96%| <= 1% tolerance
    assert flat.magnitude_error is None
    assert up.closed_ns == 4 * NS_PER_DAY and up.generated_ns == 1 * NS_PER_DAY
    summary = strategy.summary()
    assert summary["count"] == 3 and summary["hit_rate"] == pytest.approx(2 / 3)
    assert summary["mean_abs_magnitude_error"] == pytest.approx(
        (0.02 + abs((103 / 102 - 1) + 0.01)) / 2
    )
    assert summary["by_source"]["s1"]["hit_rate"] == 1.0
    assert summary["by_source"]["s2"]["hit_rate"] == 0.0
    assert summary["generated"] == 3
    assert result.records["insight_hit_rate"][-1][1] == pytest.approx(2 / 3)
    assert result.records["insight_abs_error"][-1][1] == pytest.approx(
        summary["mean_abs_magnitude_error"]
    )


def test_flat_insight_misses_without_tolerance():
    plan = {3: [Insight("A", Direction.FLAT, period=1)]}
    strategy, _ = run(CLOSES, Script(plan))
    assert [s.hit for s in strategy.scores()] == [False]


def test_insights_expire_after_their_period_and_open_ones_stay_unscored():
    plan = {1: [Insight("A", Direction.UP, period=2)], 6: [Insight("A", Direction.UP, period=5)]}
    strategy, _ = run(CLOSES, Script(plan))
    # the step-1 insight (period 2) expires at step 3; the step-6 one is still open at the end
    assert [(s.generated_ns, s.closed_ns) for s in strategy.scores()] == [
        (1 * NS_PER_DAY, 3 * NS_PER_DAY)
    ]
    assert strategy.summary()["open"] == 1
    assert [i.generated_step for i in strategy.active_insights()] == [6]


def test_timedelta_period_expires_by_time():
    plan = {1: [Insight("A", Direction.UP, 0.01, period=timedelta(days=2))]}
    strategy, _ = run(CLOSES, Script(plan))
    (score,) = strategy.scores()
    assert score.closed_ns == 3 * NS_PER_DAY  # first step at or after t1 + 2 days
    assert score.realized == pytest.approx(104 / 100 - 1)


def test_active_view_keeps_latest_per_symbol_and_source():
    plan = {
        1: [Insight("A", Direction.UP, period=5, source="x")],
        2: [Insight("A", Direction.DOWN, period=5, source="x")],
        3: [Insight("A", Direction.UP, period=5, source="y")],
    }
    strategy, _ = run(CLOSES[:3], Script(plan))
    active = strategy.active_insights()
    assert [(i.source, i.direction) for i in active] == [("x", Direction.DOWN), ("y", Direction.UP)]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"direction": 2}, "direction"),
        ({"direction": 1, "magnitude": -0.1}, "magnitude"),
        ({"direction": 1, "confidence": 1.5}, "confidence"),
        ({"direction": 1, "period": 0}, "period"),
        ({"direction": 1, "period": timedelta(0)}, "period"),
        ({"direction": 1, "weight": -1.0}, "weight"),
        ({"direction": 1, "magnitude": float("nan")}, "magnitude"),
    ],
)
def test_insight_validation_names_the_field(kwargs, message):
    with pytest.raises(ValueError, match=message):
        Insight("A", **kwargs)


def test_alpha_must_return_insights():
    class Bad(AlphaModel):
        name = "bad"

        def update(self, ctx, symbols):
            return ["up"]

    with pytest.raises(ValueError, match="Insight"):
        run(CLOSES, Bad())


# -- built-in alphas, hand-computed on a fake context ------------------------------------------


def fake_ctx(series):
    return SimpleNamespace(
        history=lambda s, n, field="close": [D(str(c)) for c in series[s][-n:]],
        price=lambda s: D(str(series[s][-1])),
    )


def test_momentum_alpha_direction_and_magnitude():
    ctx = fake_ctx({"U": [100, 101, 102, 103, 110], "D": [100, 99, 98, 97, 90], "F": [100] * 5})
    insights = MomentumAlpha(lookback=4, period=2, threshold=0.05).update(ctx, ["U", "D", "F"])
    by = {i.symbol: i for i in insights}
    assert by["U"].direction == Direction.UP and by["U"].magnitude == pytest.approx(0.10 * 2 / 4)
    assert by["D"].direction == Direction.DOWN and by["D"].magnitude == pytest.approx(0.10 * 2 / 4)
    assert by["F"].direction == Direction.FLAT
    assert MomentumAlpha(lookback=10).update(ctx, ["U"]) == []  # not enough history


def test_mean_reversion_alpha_uses_the_zscore():
    series = [10, 10, 10, 10, 14]
    ctx = fake_ctx({"A": series})
    mean = sum(series) / 5
    std = (sum((v - mean) ** 2 for v in series) / 4) ** 0.5
    z = (14 - mean) / std
    (insight,) = MeanReversionAlpha(window=5, entry_z=1.0, period=3).update(ctx, ["A"])
    assert insight.direction == Direction.DOWN
    assert insight.magnitude == pytest.approx((14 - mean) / 14)
    assert insight.confidence == pytest.approx(min(1.0, z / 2))
    quiet = fake_ctx({"A": [10, 10.1, 9.9, 10, 10.05]})
    (flat,) = MeanReversionAlpha(window=5, entry_z=2.0).update(quiet, ["A"])
    assert flat.direction == Direction.FLAT


def test_ema_cross_alpha_follows_the_trend():
    up = fake_ctx({"A": [100 + i for i in range(60)]})
    down = fake_ctx({"A": [200 - i for i in range(60)]})
    alpha = EmaCrossAlpha(fast=3, slow=10)
    assert alpha.update(up, ["A"])[0].direction == Direction.UP
    assert alpha.update(down, ["A"])[0].direction == Direction.DOWN
    with pytest.raises(ValueError, match="fast"):
        EmaCrossAlpha(fast=10, slow=5)


def test_composite_alpha_concatenates_sources():
    ctx = fake_ctx({"A": [100 + i for i in range(60)]})
    alpha = CompositeAlpha(["momentum", {"name": "ema_cross", "fast": 3, "slow": 10}])
    assert [i.source for i in alpha.update(ctx, ["A"])] == ["momentum", "ema_cross"]
    with pytest.raises(ValueError, match="empty"):
        CompositeAlpha(())


def test_summary_of_nothing_is_undefined_not_zero():
    out = summarize_insights([])
    assert out["count"] == 0 and out["hit_rate"] is None and out["by_source"] == {}
