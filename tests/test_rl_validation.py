"""Walk-forward RL validation and overfitting statistics (CSCV, PBO, DSR)."""

from __future__ import annotations

import itertools
import math
import random
import statistics
from datetime import UTC, datetime

import pytest

from vietquant.core.domain import from_ns
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.rl.agents import QLearningAgent
from vietquant.rl.validation import (
    bar_env_factory,
    cscv,
    episode_metrics,
    overfitting_report,
    plan_folds,
    policy_returns,
    walk_forward,
)

T0 = datetime(2020, 1, 1, tzinfo=UTC)


def market(periods: int = 330, seed: int = 1) -> MarketData:
    _, bars = synthetic_universe(["AAA"], start=T0, periods=periods, seed=seed)
    return MarketData.from_bars(bars)


def q_agent(env):
    return QLearningAgent(env.observation_space, env.action_space, bins=4)


FEATURES = ["returns:1", "rsi:14"]


# ---------------------------------------------------------------------- folds


def test_plan_folds_rolling_anchored_and_embargo():
    rolling = plan_folds(100, train_bars=40, test_bars=20, step=20, embargo=2)
    assert [(p.train_start, p.train_end, p.test_start, p.test_end) for p in rolling] == [
        (0, 40, 42, 62),
        (20, 60, 62, 82),
    ]  # a third fold would end at 102 > 100
    anchored = plan_folds(100, train_bars=40, test_bars=20, anchored=True)
    assert [(p.train_start, p.train_end, p.test_start, p.test_end) for p in anchored] == [
        (0, 40, 40, 60),
        (0, 60, 60, 80),
        (0, 80, 80, 100),
    ]
    with pytest.raises(ValueError, match="too few"):
        plan_folds(50, train_bars=40, test_bars=20)
    with pytest.raises(ValueError, match="step"):
        plan_folds(100, train_bars=40, test_bars=20, step=0)


# ---------------------------------------------------------------------- walk-forward


def test_walk_forward_is_causal_disjoint_and_stitches():
    data = market()
    seen = []

    def factory(sliced, start, end):
        env = bar_env_factory(features=FEATURES, commission_bps=2.0)(sliced, start, end)
        seen.append((start, end, env.timeline))
        return env

    result = walk_forward(
        factory, q_agent, data, train_bars=150, test_bars=50, embargo=3, episodes=3, seed=4
    )
    n_folds = result.config["n_folds"]
    assert n_folds == 3  # 330 bars: folds end at 203, 253, 303 (a 4th would need 353)
    seen = seen[1:]  # the first call builds the whole-data env whose calendar plans the folds
    # per fold: a train env then a test env, in order, strictly later and separated by embargo
    for k in range(n_folds):
        train, test = seen[2 * k], seen[2 * k + 1]
        assert train[2][-1] < test[2][0]  # last train decision precedes first test decision
        ts = {d.isoformat(): i for i, d in enumerate(_iso_times(data))}
        # 3 embargo bars skipped: the test decides from the close of the last one
        assert ts[test[0]] - ts[train[1]] == 3
    tests = [seen[2 * k + 1][2] for k in range(n_folds)]
    for a, b in itertools.pairwise(tests):
        assert not set(a) & set(b)  # test periods are disjoint
    # the stitched curve compounds the fold returns exactly
    for name in ("agent", "buy_and_hold", "flat"):
        rows = [r for r in result.folds if r["policy"] == name]
        compound = math.prod(1.0 + r["total_return"] for r in rows)
        assert result.stitched[name][-1] == pytest.approx(compound)
        assert len(result.stitched[name]) == 1 + sum(r["steps"] for r in rows)
        assert [r["steps"] for r in rows] == [50] * n_folds  # one return per test bar
    assert len(result.stitched_ts) == len(result.stitched["agent"])
    assert result.stitched_ts == sorted(result.stitched_ts)
    # flat never trades: zero return, zero cost
    flat = [r for r in result.folds if r["policy"] == "flat"]
    assert all(r["total_return"] == 0.0 and r["cost"] == 0.0 for r in flat)
    comparison = result.comparison.to_dict()
    assert comparison["policy"] == ["agent", "buy_and_hold", "flat"]
    assert comparison["diff_mean"][1] is None  # buy_and_hold is the default baseline
    assert comparison["diff_pvalue"][0] is not None
    assert result.table().to_dict()["fold"] == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_walk_forward_deterministic_and_frozen_agent():
    data = market()
    factory = bar_env_factory(features=FEATURES)
    built = []

    def agent_factory(env):
        built.append(1)
        return q_agent(env)

    kwargs = {"train_bars": 150, "test_bars": 60, "episodes": 3, "seed": 2}
    first = walk_forward(factory, agent_factory, data, retrain=False, **kwargs)
    assert len(built) == 1  # frozen: trained once on the first window
    second = walk_forward(factory, q_agent, data, retrain=False, **kwargs)
    assert first.to_dict() == second.to_dict()
    retrained = walk_forward(factory, q_agent, data, retrain=True, **kwargs)
    assert retrained.config["retrain"] is True
    # fold 0 is identical with or without retraining
    f0 = lambda r: [x for x in r.folds if x["fold"] == 0 and x["policy"] == "agent"]  # noqa: E731
    assert f0(first) == f0(retrained)


def test_walk_forward_stitches_every_test_bar_once_after_costs():
    data = market()
    factory = bar_env_factory(
        features=FEATURES,
        commission_bps=5.0,
        slippage_bps=3.0,
        episode_length=30,  # training episodes are random 30-bar windows ...
        random_start=True,
    )
    result = walk_forward(factory, q_agent, data, train_bars=150, test_bars=60, episodes=2)
    # ... but each test is the whole 60-bar window: it decides at the close of bar s - 1 and buys
    # at the open of bar s, paying 8 bps on the whole equity once, then holds, so the equity at
    # the close of bar t is (1 - 8 bps) * close[t] / open[s]; folds start at 150, 210, 270
    closes = [float(c) for c in data.series("AAA", "close")[1]]
    opens = [float(c) for c in data.series("AAA", "open")[1]]
    keep = 1.0 - 8.0 / 1e4
    rows = [r for r in result.folds if r["policy"] == "buy_and_hold"]
    assert [(r["steps"], r["ruined"]) for r in rows] == [(60, False)] * 3
    by_hand, level = [1.0], 1.0
    for row, s in zip(rows, (150, 210, 270), strict=True):
        assert row["total_return"] == pytest.approx(keep * closes[s + 59] / opens[s] - 1.0)
        by_hand += [level * keep * closes[t] / opens[s] for t in range(s, s + 60)]
        level = by_hand[-1]
    assert result.stitched["buy_and_hold"] == pytest.approx(by_hand, rel=1e-12)
    stamps = [d.isoformat() for d in _iso_times(data)]
    assert result.stitched_ts == stamps[149:330]  # the close before the first test bar, then each
    assert all(len(curve) == 181 for curve in result.stitched.values())


def test_walk_forward_counts_the_bars_of_the_environment_not_of_every_symbol():
    # AAA misses one bar (a halted day) that BBB has: Trading-v0 on AAA and PairsTrading-v0 on
    # both trade only on AAA's 329 bars, so the folds are planned on those and the test windows
    # hold each of those bars once (the union timeline has 330)
    _, bars = synthetic_universe(["AAA", "BBB"], start=T0, periods=330, seed=1)
    halted = sorted({b.ts_ns for b in bars})[200]
    data = MarketData.from_bars([b for b in bars if not (b.symbol == "AAA" and b.ts_ns == halted)])
    own = [from_ns(t).isoformat() for t in data.series("AAA", "close")[0]]
    assert len(data.timeline) == 330 and len(own) == 329
    trading = bar_env_factory(symbol="AAA", features=FEATURES, commission_bps=0.0, slippage_bps=0.0)
    pairs = bar_env_factory("vietquant/PairsTrading-v0", symbols=["AAA", "BBB"])
    results = {}
    for name, factory in (("trading", trading), ("pairs", pairs)):
        result = walk_forward(factory, q_agent, data, train_bars=150, test_bars=50, episodes=1)
        assert result.config["n_folds"] == 3  # (329 - 150) // 50; folds start at 150, 200, 250
        assert {r["steps"] for r in result.folds} == {50}
        assert result.stitched_ts == own[149:300]
        assert from_ns(halted).isoformat() not in result.stitched_ts
        results[name] = result
    # Trading-v0, zero costs: buy and hold earns close / open over AAA's own bars
    closes = [float(c) for c in data.series("AAA", "close")[1]]
    opens = [float(c) for c in data.series("AAA", "open")[1]]
    expected = math.prod(closes[s + 49] / opens[s] for s in (150, 200, 250))
    assert results["trading"].stitched["buy_and_hold"][-1] == pytest.approx(expected, rel=1e-12)


def test_walk_forward_keeps_a_ruined_test_episode_flat_to_the_end_of_its_window():
    data = market()
    factory = bar_env_factory(
        features=FEATURES, commission_bps=0.0, slippage_bps=0.0, stop_equity=0.95
    )
    result = walk_forward(factory, q_agent, data, train_bars=150, test_bars=60, episodes=1)
    # zero costs: buy-and-hold equity is close[t] / open[s] until it first falls to 0.95
    closes = [float(c) for c in data.series("AAA", "close")[1]]
    opens = [float(c) for c in data.series("AAA", "open")[1]]
    rows = [r for r in result.folds if r["policy"] == "buy_and_hold"]
    by_hand, level, seen = [1.0], 1.0, []
    for row, s in zip(rows, (150, 210, 270), strict=True):
        path = [closes[t] / opens[s] for t in range(s, s + 60)]
        end = next((i for i, e in enumerate(path) if e <= 0.95), None)
        if end is not None:
            path = path[: end + 1] + [path[end]] * (59 - end)
        seen.append((row["ruined"], row["steps"]))
        assert (row["ruined"], row["steps"]) == (end is not None, 60 if end is None else end + 1)
        assert row["total_return"] == pytest.approx(path[-1] - 1.0)
        by_hand += [level * e for e in path]
        level = by_hand[-1]
    assert [r for r, _ in seen] == [False, True, True]  # this market path ruins folds 1 and 2
    assert result.stitched["buy_and_hold"] == pytest.approx(by_hand, rel=1e-12)
    assert all(len(curve) == 181 for curve in result.stitched.values())


def test_walk_forward_rejects_test_episodes_that_do_not_cover_the_window():
    data = market()
    short = bar_env_factory(features=FEATURES, episode_length=30)

    def factory(sliced, start, end):  # no test_env method: its test episodes have 30 bars
        return short(sliced, start, end)

    expected = "fold 0: the test episode of 'agent' took 30 steps but the test window has 60 bars"
    with pytest.raises(ValueError, match=expected):
        walk_forward(factory, q_agent, data, train_bars=150, test_bars=60, episodes=1)
    with pytest.raises(ValueError, match="step must be >= test_bars"):
        walk_forward(short, q_agent, data, train_bars=150, test_bars=60, step=30, episodes=1)


def test_episode_metrics_requires_equity_and_reports_costs():
    env = bar_env_factory(features=FEATURES, commission_bps=5.0, slippage_bps=5.0)(
        market(), "2020-04-01T00:00:00+00:00", "2020-06-30T00:00:00+00:00"
    )
    state = {"i": 0}

    def alternate(obs, info=None):
        state["i"] += 1
        return 0 if state["i"] % 2 else 2

    m = episode_metrics(env, alternate, seed=0)
    assert m["turnover"] > 10 and m["cost"] > 0 and m["cost_pct"] == pytest.approx(m["cost"])
    assert m["max_drawdown"] > 0 and len(m["equity"]) == m["steps"] + 1


def _iso_times(data):
    return [from_ns(t) for t in data.timeline]


# ---------------------------------------------------------------------- CSCV / PBO


def test_cscv_worked_example_by_hand():
    # Two configs, two blocks (2 rows each).  Config 0 wins block A and loses block B, config 1
    # the opposite.  IS=A picks config 0, which is the worse of two in B -> rank 1,
    # omega = 1/3, lambda = ln(0.5) < 0; the symmetric combination gives the same.  PBO = 1.
    a = [0.02, 0.01, -0.02, -0.01]
    b = [-0.02, -0.01, 0.02, 0.01]
    result = cscv([a, b], n_splits=2, metric="mean")
    assert result.n_combinations == 2
    assert result.logits == pytest.approx([math.log(0.5)] * 2)
    assert result.pbo == 1.0
    assert result.selected == [1, 1] or sorted(result.selected) == [1, 1]

    # Config 0 is better in both halves: the IS winner stays the OOS winner -> omega = 2/3.
    good = [0.02, 0.01, 0.02, 0.01]
    bad = [-0.01, -0.02, -0.01, -0.02]
    result = cscv([good, bad], n_splits=2, metric="mean")
    assert result.logits == pytest.approx([math.log(2.0)] * 2)
    assert result.pbo == 0.0


def test_cscv_matches_brute_force_sharpe():
    rng = random.Random(5)
    matrix = [[rng.gauss(0.0005 * n, 0.01) for _ in range(72)] for n in range(5)]
    n_splits = 6

    def sharpe(xs):
        return statistics.fmean(xs) / statistics.stdev(xs)

    block = 72 // n_splits
    lambdas = []
    for combo in itertools.combinations(range(n_splits), n_splits // 2):
        rest = [j for j in range(n_splits) if j not in combo]
        pick = lambda row, js: [x for j in js for x in row[j * block : (j + 1) * block]]  # noqa: E731
        perf_is = [sharpe(pick(r, combo)) for r in matrix]
        perf_oos = [sharpe(pick(r, rest)) for r in matrix]
        star = perf_is.index(max(perf_is))
        rank = 1 + sum(v < perf_oos[star] for v in perf_oos)
        omega = rank / (len(matrix) + 1)
        lambdas.append(math.log(omega / (1 - omega)))
    result = cscv(matrix, n_splits=n_splits)
    assert sorted(result.logits) == pytest.approx(sorted(lambdas))
    assert result.pbo == pytest.approx(sum(x <= 0 for x in lambdas) / len(lambdas))
    assert result.n_combinations == math.comb(6, 3)
    # a callable metric agrees with the built-in Sharpe
    again = cscv(matrix, n_splits=n_splits, metric=sharpe)
    assert sorted(again.logits) == pytest.approx(sorted(lambdas))


def noise_matrix(n_configs: int, length: int, seed: int, edge: float = 0.0, who: int = 0):
    rng = random.Random(seed)
    return {
        f"c{n}": [rng.gauss(edge if n == who else 0.0, 0.01) for _ in range(length)]
        for n in range(n_configs)
    }


def test_pbo_noise_is_about_half_and_selection_does_not_generalise():
    pbos, slopes = [], []
    for seed in range(30):
        result = cscv(noise_matrix(20, 480, seed), n_splits=8)
        pbos.append(result.pbo)
        slopes.append(result.degradation["slope"])
    # the IS winner's OOS rank is uniform (PBO ~ 0.5; 0.52 over these 30 seeds), very noisy
    assert 0.3 < statistics.fmean(pbos) < 0.7
    assert statistics.fmean(slopes) < 0.05  # the in-sample edge does not carry over
    # most selected IS winners lose their edge: mean OOS Sharpe far below mean IS Sharpe
    result = cscv(noise_matrix(20, 480, 0), n_splits=8)
    assert statistics.fmean(result.oos_of_best) < 0.4 * statistics.fmean(result.is_best)


def test_pbo_low_when_one_config_has_edge():
    data = noise_matrix(20, 480, 3, edge=0.004, who=7)  # daily Sharpe 0.4
    result = cscv(data, n_splits=8)
    assert result.pbo < 0.05
    assert result.selected[7] > 0.9 * result.n_combinations
    assert result.degradation["prob_oos_loss"] < 0.1


def test_overfitting_report_dsr_separates_luck_from_edge():
    luck = overfitting_report(noise_matrix(50, 250, 11), n_splits=8)
    edge = overfitting_report(noise_matrix(50, 250, 11, edge=0.0035, who=3), n_splits=8)
    assert edge.selected == "c3"
    assert edge.deflated_sharpe > 0.95
    assert luck.deflated_sharpe < 0.95 and luck.deflated_sharpe < edge.deflated_sharpe
    assert luck.expected_max_sharpe > 0.0 and luck.n_trials == 50
    assert luck.sharpe < luck.expected_max_sharpe * 1.6  # best of 50 is about the expected max
    assert math.isfinite(edge.to_dict()["pbo"])


def test_cscv_max_combinations_is_seeded_subsample():
    data = noise_matrix(4, 160, 1)
    a = cscv(data, n_splits=16, max_combinations=50, seed=3)
    b = cscv(data, n_splits=16, max_combinations=50, seed=3)
    assert a.n_combinations <= 50 and a.logits == b.logits
    full = cscv(data, n_splits=16, max_combinations=None)
    assert full.n_combinations == math.comb(16, 8)


def test_cscv_validation_errors():
    ok = noise_matrix(3, 40, 0)
    with pytest.raises(ValueError, match="at least 2"):
        cscv([[0.0] * 40])
    with pytest.raises(ValueError, match="even"):
        cscv(ok, n_splits=5)
    with pytest.raises(ValueError, match="same length"):
        cscv([[0.0] * 40, [0.0] * 39])
    with pytest.raises(ValueError, match="too few"):
        cscv(ok, n_splits=40)
    with pytest.raises(ValueError, match="metric"):
        cscv(ok, n_splits=4, metric="nope")
    with pytest.raises(ValueError, match="finite"):
        cscv([[0.0, math.nan] * 20, [0.0] * 40], n_splits=4)


def test_policy_returns_feed_the_report():
    from vietquant.rl import policies

    env = bar_env_factory(features=FEATURES)(
        market(), "2020-03-01T00:00:00+00:00", "2020-11-01T00:00:00+00:00"
    )
    pols = {f"sma{f}": policies.sma_trend(env.unwrapped, fast=f, slow=40) for f in (3, 5, 8, 12)}
    pols["hold"] = policies.buy_and_hold(env.unwrapped)
    series = policy_returns(env, pols, seed=0)
    assert len({len(v) for v in series.values()}) == 1
    report = overfitting_report(series, n_splits=4)
    assert 0.0 <= report.cscv.pbo <= 1.0 and report.selected in series


# ---------------------------------------------------------------------- leakage regressions


def test_walk_forward_actions_ignore_future_bars():
    """Scaling every bar after bar T leaves observations and actions up to T unchanged."""
    from decimal import Decimal

    from vietquant.core.domain import Bar
    from vietquant.rl.validation import _stamp

    _, bars = synthetic_universe(["AAA"], start=T0, periods=330, seed=1)
    data = MarketData.from_bars(bars)
    timeline = data.timeline
    factory = bar_env_factory(features=FEATURES)
    plan = plan_folds(330, train_bars=150, test_bars=60, embargo=2)[0]

    def scaled(after: int) -> MarketData:
        f = Decimal("3")
        return MarketData.from_bars(
            [
                Bar(b.symbol, b.ts_ns, b.open * f, b.high * f, b.low * f, b.close * f, b.volume)
                if i > after
                else b
                for i, b in enumerate(bars)
            ]
        )

    def test_env(source: MarketData):  # as walk_forward builds it: first decision at bar s - 1
        sliced = source.between(timeline[plan.train_start], timeline[plan.test_end - 1])
        return factory(
            sliced, _stamp(timeline[plan.test_start - 1]), _stamp(timeline[plan.test_end - 1])
        )

    train = factory(
        data.between(timeline[0], timeline[plan.test_end - 1]),
        _stamp(timeline[0]),
        _stamp(timeline[plan.train_end - 1]),
    )
    agent = q_agent(train)
    agent.learn(train, 5, seed=0)
    policy = agent.policy()

    def trace(env):
        obs, info = env.reset(seed=0)
        observations, actions = [obs], []
        while True:
            actions.append(policy(obs, {**info, "action_mask": env.action_mask()}))
            obs, _, done, _, info = env.step(actions[-1])
            observations.append(obs)
            if done:
                return observations, actions

    base_obs, base_act = trace(test_env(data))
    for k in (0, 10, 30):
        obs, act = trace(test_env(scaled(plan.test_start - 1 + k)))
        assert obs[: k + 1] == base_obs[: k + 1]
        assert act[: k + 1] == base_act[: k + 1]
        assert obs[k + 1] != base_obs[k + 1]  # the perturbation is visible once it is the past


def test_walk_forward_finds_no_edge_on_iid_returns():
    """On i.i.d. GBM returns no learner can have an edge: net of costs it must not beat flat."""
    from vietquant.synth import models, scenarios

    diffs = []
    for seed in range(6):
        rng = random.Random(seed)
        path = models.gbm_paths(100.0, 0.0, 0.2, 1 / 252, 599, 1, rng)[0]
        data = scenarios.to_market_data(path, ["X"], T0, rng=rng)
        result = walk_forward(
            bar_env_factory(features=FEATURES),
            q_agent,
            data,
            train_bars=200,
            test_bars=80,
            embargo=2,
            episodes=10,
            seed=seed,
        )
        table = result.comparison.to_dict()
        agent_return = table["mean_fold_return"][table["policy"].index("agent")]
        diffs.append(agent_return)  # flat earns exactly 0
    assert statistics.fmean(diffs) < 0.02  # observed -0.04: costs and noise, never a +24% "edge"
    assert sum(d > 0.10 for d in diffs) <= 1
