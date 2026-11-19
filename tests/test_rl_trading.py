"""TradingEnv: timing and causality, accounting identities, costs, determinism, validation."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.core.domain import NS_PER_DAY, Bar, to_ns
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.rl import policies
from vietquant.rl.core import check_env
from vietquant.rl.registry import make
from vietquant.rl.trading import TradingEnv

T0 = datetime(2020, 1, 1, tzinfo=UTC)
LONG, SHORT = 2, 0  # discrete3 actions: short, flat, long
FLAT = 1


def hand_data(opens: list[float], closes: list[float], symbol: str = "X") -> MarketData:
    bars = []
    for i, (o, c) in enumerate(zip(opens, closes, strict=True)):
        o_d, c_d = Decimal(str(o)), Decimal(str(c))
        bars.append(Bar(symbol, to_ns(T0) + i * NS_PER_DAY, o_d, max(o_d, c_d), min(o_d, c_d), c_d))
    return MarketData.from_bars(bars)


def hand_env(opens: list[float], closes: list[float], **kwargs) -> TradingEnv:
    """Only ``returns:1`` as a feature (first bar missing) so the first decision is bar 1."""
    kwargs.setdefault("commission_bps", 0.0)
    kwargs.setdefault("slippage_bps", 0.0)
    return TradingEnv(hand_data(opens, closes), features=["returns:1"], normalize="none", **kwargs)


def synthetic(periods: int = 300, seed: int = 1) -> tuple[MarketData, list[Bar]]:
    _, bars = synthetic_universe(["AAA"], start=T0, periods=periods, seed=seed)
    return MarketData.from_bars(bars), bars


def run(env: TradingEnv, actions) -> list[tuple]:
    env.reset(seed=0)
    out = []
    for a in actions:
        obs, reward, terminated, _, info = env.step(a)
        out.append((obs, reward, info))
        if terminated:
            break
    return out


# ------------------------------------------------------------------ timing


def test_reward_follows_gap_on_old_position_and_open_to_close_on_new():
    opens = [100, 100, 100, 121, 121]
    closes = [100, 100, 110, 121, 110]
    env = hand_env(opens, closes)
    assert env.n_steps == 3
    env.reset(seed=0)
    # t=1 long: fills at open[2]=100, earns 100->110.
    obs, r1, done, _, i1 = env.step(LONG)
    assert (r1, done) == (pytest.approx(math.log(1.1)), False)
    assert i1["ts"] == "2020-01-03T00:00:00+00:00" and i1["price"] == 110.0
    assert i1["equity"] == pytest.approx(1.1) and i1["position"] == pytest.approx(1.0)
    # t=2 short: long position earns the 110->121 gap, the short fills at 121 and then
    # earns nothing (121->121).
    _, r2, _, _, i2 = env.step(SHORT)
    assert i2["equity"] == pytest.approx(1.21)
    assert r2 == pytest.approx(math.log(1.21 / 1.1))
    # t=3 short again: no gap, short earns 121->110.
    _, r3, done, _, i3 = env.step(SHORT)
    assert i3["equity"] == pytest.approx(1.21 * (1 + (1 - 110 / 121)))
    assert done


@pytest.mark.parametrize("late", [True, False])
def test_action_at_t_cannot_profit_from_bar_t_but_earns_bar_t_plus_one(late):
    # Bar 6 jumps 100 -> 150 inside the bar; every later bar is flat at 150.
    opens = [100] * 7 + [150] * 5
    closes = [100] * 6 + [150] * 6
    env = hand_env(opens, closes)
    env.reset(seed=0)
    # Decisions at bars 1.. : step k is the decision at bar k+1.
    first_long_step = 5 if late else 4  # decision at bar 6 (sees the jump) or bar 5
    equity = 1.0
    for k in range(env.n_steps):
        _, _, done, _, info = env.step(LONG if k >= first_long_step else FLAT)
        equity = info["equity"]
        if done:
            break
    assert equity == pytest.approx(1.0 if late else 1.5)


def test_observations_do_not_change_when_later_bars_are_perturbed():
    data, bars = synthetic()
    cut = 200
    perturbed = [
        b
        if i <= cut
        else Bar(
            b.symbol,
            b.ts_ns,
            b.open * Decimal("1.3"),
            b.high * Decimal("1.3"),
            b.low * Decimal("1.3"),
            b.close * Decimal("1.3"),
            b.volume,
        )
        for i, b in enumerate(bars)
    ]
    a = TradingEnv(data, window=3)
    b = TradingEnv(MarketData.from_bars(perturbed), window=3)
    cutoff = from_iso(bars[cut].ts_ns)
    rng = random.Random(4)
    obs_a, info_a = a.reset(seed=0)
    obs_b, _ = b.reset(seed=0)
    compared = 0
    differed = False
    while info_a["ts"] <= cutoff:
        assert obs_a == obs_b
        compared += 1
        action = rng.randrange(3)
        obs_a, r_a, _, _, info_a = a.step(action)
        obs_b, r_b, _, _, _ = b.step(action)
        if info_a["ts"] <= cutoff:
            assert r_a == r_b
    assert compared > 50
    while True:  # the perturbation is visible afterwards, so the check above has teeth
        action = rng.randrange(3)
        obs_a, _, done, _, _ = a.step(action)
        obs_b, *_ = b.step(action)
        differed |= obs_a != obs_b
        if done:
            break
    assert differed


def from_iso(ts_ns: int) -> str:
    from vietquant.core.domain import from_ns

    return from_ns(ts_ns).isoformat()


def test_features_are_normalised_with_history_only():
    data, bars = synthetic()
    env = TradingEnv(data, features=["returns:5"])  # expanding z-score
    obs, _ = env.reset(seed=0)
    # Drop every bar after the first decision bar: the first observation must be identical.
    first_ts = env.timeline[0]
    kept = [b for b in bars if from_iso(b.ts_ns) <= first_ts]
    short = TradingEnv(
        MarketData.from_bars(kept + bars[len(kept) : len(kept) + 1]), features=["returns:5"]
    )
    assert short.reset(seed=0)[0] == obs


def test_warmup_bars_are_not_tradable_and_observations_are_finite():
    data, bars = synthetic()
    env = TradingEnv(data)  # realized_volatility:21 needs 22 bars; +20 for the statistics
    obs, info = env.reset(seed=0)
    assert info["ts"] == from_iso(bars[41].ts_ns)
    assert all(math.isfinite(v) for v in obs)
    assert env.n_steps == len(bars) - 41 - 1
    with pytest.raises(ValueError, match="not enough bars"):
        TradingEnv(hand_data([1.0] * 10, [1.0] * 10))


# ------------------------------------------------------------------ accounting


def test_pnl_minus_cost_is_equity_change_every_step_and_overall():
    data, _ = synthetic()
    env = TradingEnv(data, commission_bps=7.0, slippage_bps=3.0, initial_equity=5.0)
    rng = random.Random(2)
    rows = run(env, [rng.randrange(3) for _ in range(250)])
    previous = 5.0
    total_pnl = total_cost = 0.0
    for _, reward, info in rows:
        assert info["pnl"] - info["cost"] == pytest.approx(info["equity"] - previous, abs=1e-12)
        assert reward == pytest.approx(math.log(info["equity"] / previous))
        previous = info["equity"]
        total_pnl += info["pnl"]
        total_cost += info["cost"]
    assert total_cost > 0
    assert total_pnl - total_cost == pytest.approx(previous - 5.0, abs=1e-10)


def test_buy_and_hold_without_costs_earns_open_to_last_close():
    data, bars = synthetic()
    env = TradingEnv(data, commission_bps=0.0, slippage_bps=0.0)
    rows = run(env, [LONG] * env.n_steps)
    final = rows[-1][2]
    first_fill = float(bars[41 + 1].open)  # decision at bar 41 fills at the open of bar 42
    assert final["equity"] == pytest.approx(float(bars[-1].close) / first_fill, rel=1e-12)
    assert rows[-1][1] == pytest.approx(math.log(float(bars[-1].close) / float(bars[-2].close)))


def test_cost_is_commission_plus_slippage_on_turnover():
    env = hand_env([100, 100, 100, 100], [100, 100, 100, 100], commission_bps=10, slippage_bps=5)
    env.reset(seed=0)
    _, _, _, _, info = env.step(LONG)
    assert info["turnover"] == 1.0 and info["cost"] == pytest.approx(15e-4)
    assert info["equity"] == pytest.approx(1.0 - 15e-4)
    _, _, _, _, hold = env.step(LONG)  # no drift, no trade
    assert hold["turnover"] == pytest.approx(0.0, abs=1e-12) and hold["cost"] == pytest.approx(0.0)
    env.reset(seed=0)
    env.step(SHORT)
    _, _, _, _, flip = env.step(LONG)  # short -> long trades 2x equity
    assert flip["turnover"] == pytest.approx(2.0, rel=1e-6)


def test_higher_costs_lower_equity_and_raise_paid_costs():
    data, _ = synthetic()
    rng = random.Random(9)
    actions = [rng.randrange(3) for _ in range(250)]
    results = []
    for bps in (0.0, 5.0, 25.0):
        rows = run(TradingEnv(data, commission_bps=bps, slippage_bps=bps), actions)
        results.append((rows[-1][2]["equity"], sum(r[2]["cost"] for r in rows)))
    equities = [e for e, _ in results]
    costs = [c for _, c in results]
    assert equities[0] > equities[1] > equities[2]
    assert costs[0] == 0.0 < costs[1] < costs[2]


def test_ruin_terminates_when_equity_falls_to_the_stop():
    closes = [100.0, 100.0] + [100.0 * 0.5**k for k in range(1, 8)]
    opens = closes[:1] + closes[:-1]  # no gaps: each bar falls 50% open to close
    env = hand_env(opens, closes, stop_equity=0.3)
    env.reset(seed=0)
    steps = 0
    done = False
    while not done:
        _, _, done, truncated, info = env.step(LONG)
        steps += 1
        assert not truncated
    assert steps == 2 and info["equity"] <= 0.3  # 1 -> 0.5 -> 0.25
    with pytest.raises(RuntimeError, match="reset"):
        env.step(LONG)


@pytest.mark.parametrize(
    "reward",
    ["log_return", "pnl", "differential_sharpe", {"type": "risk_adjusted"}],
)
def test_reward_definitions(reward):
    data, _ = synthetic()
    rng = random.Random(1)
    env = TradingEnv(data, reward=reward, initial_equity=2.0, episode_length=80)
    rows = run(env, [rng.randrange(3) for _ in range(80)])
    previous = 2.0
    for _, r, info in rows:
        ret = info["equity"] / previous - 1
        if reward == "pnl":
            assert r == pytest.approx(ret * previous / 2.0)
        elif reward != "differential_sharpe":
            assert r == pytest.approx(math.log1p(ret))
        else:
            assert abs(r) <= 10.0
        previous = info["equity"]
    if reward == "differential_sharpe":
        assert any(r != 0.0 for _, r, _ in rows)


def test_risk_adjusted_reward_charges_drawdown_and_turnover():
    data, _ = synthetic()
    spec = {"type": "risk_adjusted", "drawdown_penalty": 0.5, "turnover_penalty": 0.01}
    rng = random.Random(3)
    actions = [rng.randrange(3) for _ in range(120)]
    plain = run(TradingEnv(data, episode_length=120), actions)
    penal = run(TradingEnv(data, episode_length=120, reward=spec), actions)
    total = sum(r for _, r, _ in penal)
    expected = (
        math.log(plain[-1][2]["equity"])
        - 0.5 * plain[-1][2]["drawdown"]
        - 0.01 * sum(i["turnover"] for *_, i in plain)
    )
    assert total == pytest.approx(expected, abs=1e-9)


# ------------------------------------------------------------------ determinism and splits


def test_seeded_episode_sequence_is_reproducible_and_random_starts_vary():
    data, _ = synthetic(500)
    config = {"episode_length": 60, "random_start": True}

    def starts(seed):
        env = TradingEnv(data, **config)
        out = [env.reset(seed=seed)[1]]
        out += [env.reset()[1] for _ in range(5)]
        return [i["ts"] for i in out], [i["episode_seed"] for i in out]

    assert starts(7) == starts(7)
    assert starts(7) != starts(8)
    ts, seeds = starts(7)
    assert len(set(ts)) > 1 and len(set(seeds)) == 6
    env = TradingEnv(data, **config)
    first = env.reset(seed=7)[1]
    env.reset()
    assert env.reset(seed=7)[1] == first  # reseeding restarts the sequence


def test_equal_actions_give_equal_trajectories():
    data, _ = synthetic()
    rng = random.Random(5)
    actions = [rng.randrange(3) for _ in range(100)]
    assert run(TradingEnv(data), actions) == run(TradingEnv(data), actions)


def test_split_gives_disjoint_time_ranges_on_shared_data():
    data, bars = synthetic(400)
    env = TradingEnv(data)
    cut = from_iso(bars[250].ts_ns)
    train = env.split(end=from_iso(bars[250].ts_ns))
    test = env.split(start=from_iso(bars[251].ts_ns))
    assert train.timeline[-1] < cut < test.timeline[0]
    assert train.n_steps + test.n_steps == env.n_steps - 1
    # the test split sees the same observations as a full-history env at the same bar
    obs, info = test.reset(seed=0)
    full = TradingEnv(data, start=from_iso(bars[251].ts_ns))
    assert full.reset(seed=0) == (obs, info)
    # nothing after `end` is ever used: the last training step closes at or before it
    done = False
    train.reset(seed=0)
    while not done:
        _, _, done, _, step_info = train.step(FLAT)
    assert step_info["ts"] <= cut


# ------------------------------------------------------------------ contract and config


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"actions": "long_flat", "allow_short": False},
        {"actions": {"positions": [-1, -0.5, 0, 0.5, 1]}, "window": 3},
        {"actions": "continuous"},
        {"actions": "continuous", "allow_short": False, "reward": "differential_sharpe"},
        {"reward": {"type": "risk_adjusted", "drawdown_penalty": 1.0, "turnover_penalty": 0.1}},
        {"episode_length": 50, "random_start": True, "normalize": "none", "reward": "pnl"},
    ],
)
def test_check_env_passes(config):
    check_env(make("vietquant/Trading-v0", config))


def test_default_config_describes_itself_and_runs_on_synthetic_data():
    env = make("vietquant/Trading-v0")
    desc = env.describe()
    assert desc["observation"]["size"] == len(env.observation_names) == 9
    assert desc["action"]["names"] == ["short", "flat", "long"]
    assert env.timeline[0] < env.timeline[-1] and env.n_steps > 1000


def test_continuous_action_bounds_follow_allow_short():
    assert make("vietquant/Trading-v0", actions="continuous").action_space.low == (-1.0,)
    long_only = make("vietquant/Trading-v0", actions="continuous", allow_short=False)
    assert long_only.action_space.low == (0.0,)
    long_only.reset(seed=0)
    with pytest.raises(ValueError, match="action"):
        long_only.step((-0.5,))
    _, _, _, _, info = long_only.step((0.25,))
    assert info["target_position"] == 0.25


@pytest.mark.parametrize(
    ("config", "field"),
    [
        ({"bogus": 1}, "bogus"),
        ({"window": 0}, "window"),
        ({"actions": "nope"}, "actions"),
        ({"allow_short": False}, "allow_short"),
        ({"actions": {"positions": [0.0, 2.0]}}, "positions"),
        ({"actions": {"positions": [0.0]}}, "positions"),
        ({"commission_bps": -1}, "commission_bps"),
        ({"slippage_bps": "x"}, "slippage_bps"),
        ({"reward": "sharpe"}, "reward"),
        ({"reward": {"type": "pnl", "eta": 0.1}}, "reward"),
        ({"features": []}, "features"),
        ({"features": ["nonsense:3"]}, "features"),
        ({"episode_length": 0}, "episode_length"),
        ({"episode_length": 10**6}, "episode_length"),
        ({"random_start": True}, "random_start"),
        ({"start": "2020-06-01"}, "UTC offset"),
        ({"start": "2090-01-01T00:00:00Z"}, "no tradable bars"),
        ({"initial_equity": 0}, "initial_equity"),
        ({"stop_equity": 1.0}, "stop_equity"),
        ({"normalize": "zscore"}, "normalize"),
        (
            {"symbol": "ZZZ", "data": {"synthetic": {"symbols": ["A"], "periods": 99, "seed": 1}}},
            "ZZZ",
        ),
        ({"data": {"synthetic": {"symbols": ["A", "B"], "periods": 100, "seed": 1}}}, "symbol"),
    ],
)
def test_invalid_configs_name_the_field(config, field):
    with pytest.raises(ValueError, match=field):
        TradingEnv.from_config(config)


def test_invalid_actions_and_lifecycle_are_rejected():
    env = make("vietquant/Trading-v0")
    with pytest.raises(RuntimeError, match="reset"):
        env.step(0)
    env.reset(seed=0)
    for bad in (3, -1, True, 1.0):
        with pytest.raises(ValueError, match="action"):
            env.step(bad)
    with pytest.raises(ValueError, match="options"):
        env.reset(options={"x": 1})


# ------------------------------------------------------------------ baseline policies


def test_baseline_policies_use_only_past_prices_and_track_their_rules():
    data, bars = synthetic()
    env = TradingEnv(data, commission_bps=0.0, slippage_bps=0.0)
    assert policies.flat(env)((), None) == FLAT
    assert policies.buy_and_hold(env)((), None) == LONG
    cut = 200
    future_shifted = MarketData.from_bars(
        [
            b
            if i <= cut
            else Bar(b.symbol, b.ts_ns, b.open * 2, b.high * 2, b.low * 2, b.close * 2, b.volume)
            for i, b in enumerate(bars)
        ]
    )
    envs = [TradingEnv(d, commission_bps=0.0, slippage_bps=0.0) for d in (data, future_shifted)]
    pols = [(policies.sma_trend(e, 5, 20), policies.momentum(e, 10)) for e in envs]
    obs = [e.reset(seed=0) for e in envs]
    decisions = 0
    while obs[0][1]["ts"] <= from_iso(bars[cut].ts_ns):
        for which in range(2):
            a = [p(obs[k][0], obs[k][1]) for k, p in ((0, pols[0][which]), (1, pols[1][which]))]
            assert a[0] == a[1]
        decisions += 1
        for k, e in enumerate(envs):
            action = pols[k][0](obs[k][0], obs[k][1])
            o, _, _, _, i = e.step(action)
            obs[k] = (o, i)
    assert decisions > 100
    sma_env = TradingEnv(data, actions="long_flat", allow_short=False)
    rising = policies.sma_trend(sma_env, 2, 4)
    sma_env.reset(seed=0)
    assert rising((), None) in (0, 1)  # never short without allow_short


def test_buy_and_hold_beats_flat_only_when_the_asset_rises():
    up = [100.0 * 1.01**k for k in range(60)]
    env = hand_env(up, up, actions="long_flat", allow_short=False)
    for policy, expected in ((policies.buy_and_hold(env), True), (policies.flat(env), False)):
        obs, info = env.reset(seed=0)
        done = False
        while not done:
            obs, _, done, _, info = env.step(policy(obs, info))
        assert (info["equity"] > 1.0) is expected
