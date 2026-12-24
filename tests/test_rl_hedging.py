from __future__ import annotations

import math
import random
import statistics

import pytest

from vietquant.derivatives import bs_delta, bs_price
from vietquant.rl.agents import make_agent
from vietquant.rl.core import check_env
from vietquant.rl.hedging import (
    HedgingEnv,
    baseline_policies,
    cvar,
    entropic_risk,
    evaluate_hedger,
    indifference_price,
    terminal_pnls,
)

VARIANTS = [
    {},
    {"model": "heston", "observe_variance": True, "bs_delta_feature": True},
    {"model": "merton", "cost": 0.001},
    {"hedge_option": True, "option_cost": 0.01, "cost": 0.001},
    {"action": "discrete", "n_actions": 7, "kind": "put", "hedge_range": [-1, 0]},
    {"reward": "mean_variance", "risk_aversion": 0.5, "rate": 0.03},
    {"reward": "entropic", "utility_aversion": 0.5},
    {"options": [{"kind": "call", "strike": 100, "quantity": 2}, {"kind": "put", "strike": 90}]},
]


@pytest.mark.parametrize("config", VARIANTS, ids=lambda c: ",".join(c) or "default")
def test_contract(config: dict) -> None:
    env = HedgingEnv.from_config(config)
    check_env(env, steps=env.n_steps + 5)
    description = env.describe()
    assert description["id"] == "vietquant/Hedging-v0"
    assert len(description["observation"]["names"]) == env.observation_space.shape[0]


def test_resets_follow_a_reproducible_sequence() -> None:
    a, b = HedgingEnv(), HedgingEnv()
    first = [a.reset(seed=3)[1]["spot"]] + [a.reset()[1]["spot"] for _ in range(2)]
    again = [b.reset(seed=3)[1]["spot"]] + [b.reset()[1]["spot"] for _ in range(2)]
    assert first == again
    assert first[0] == a.reset(seed=3)[1]["spot"]
    assert len(set(a._path)) > 1


def _play(env: HedgingEnv, policy, seed: int) -> list[dict]:
    observation, info = env.reset(seed=seed)
    infos = []
    while True:
        observation, reward, done, truncated, info = env.step(policy(observation, info))
        infos.append(info)
        if done:
            return infos


@pytest.mark.parametrize(
    "config",
    [
        {"cost": 0.002, "rate": 0.03},
        {"model": "heston", "cost": 0.001, "hedge_option": True, "option_cost": 0.02},
        {"model": "merton", "options": [{"kind": "put", "strike": 105, "quantity": -3}]},
        {"premium": 1.0, "cost": 0.001},
    ],
)
def test_pnl_components_reconcile_every_step(config: dict) -> None:
    env = HedgingEnv(n_steps=12, **config)
    rng = random.Random(0)
    size = env.action_space.shape[0]
    infos = _play(env, lambda o, i=None: tuple(rng.uniform(-1, 1) for _ in range(size)), 4)
    total = 0.0
    for info in infos:
        parts = (
            info["option_value_change"] + info["hedge_pnl"] + info["carry"]
            - info["cost"] + info["premium_edge"]
        )  # fmt: skip
        assert info["pnl"] == pytest.approx(parts, abs=1e-12)
        assert info["hedge_pnl"] == pytest.approx(info["stock_pnl"] + info["hedge_option_pnl"])
        total += info["pnl"]
        assert info["cumulative_pnl"] == pytest.approx(total, abs=1e-9)
    assert infos[-1]["terminal_pnl"] == pytest.approx(total, abs=1e-9)
    assert all(i["terminal_pnl"] is None for i in infos[:-1])
    assert infos[-1]["unwind_cost"] == pytest.approx(
        env.cost * abs(env._shares) * infos[-1]["spot"]
    )


@pytest.mark.parametrize("rate", [0.0, 0.04])
def test_terminal_pnl_is_terminal_wealth_minus_payoff(rate: float) -> None:
    """Independent recomputation of the cash account, whatever the marks are."""
    env = HedgingEnv(n_steps=10, cost=0.003, rate=rate, premium=2.5, model="heston")
    rng = random.Random(1)
    observation, info = env.reset(seed=8)
    spots = [info["spot"]]
    holdings = []
    while True:
        h = rng.uniform(0, 1)
        observation, _, done, _, info = env.step((h,))
        holdings.append(h)
        spots.append(info["spot"])
        if done:
            break
    cash, shares = 2.5, 0.0
    for i, h in enumerate(holdings):
        cash -= (h - shares) * spots[i] + env.cost * abs(h - shares) * spots[i]
        cash *= math.exp(rate * env.dt)
        shares = h
    wealth = cash + shares * spots[-1] - env.cost * abs(shares) * spots[-1]
    expected = wealth - max(spots[-1] - env.options[0][1], 0.0)
    assert info["terminal_pnl"] == pytest.approx(expected, abs=1e-9)
    assert info["terminal_payoff"] == pytest.approx(max(spots[-1] - 100.0, 0.0))


def test_observation_is_causal_and_consistent_with_the_state() -> None:
    env = HedgingEnv(bs_delta_feature=True, rate=0.02, n_steps=8)
    observation, info = env.reset(seed=1)
    names = env.observation_names
    for step in range(8):
        spot = info["spot"]
        tau = env.maturity - step * env.dt
        assert observation[names.index("time_to_maturity")] == pytest.approx(tau / env.maturity)
        assert observation[names.index("log_moneyness")] == pytest.approx(math.log(spot / 100.0))
        assert observation[names.index("bs_delta")] == pytest.approx(
            bs_delta(spot, 100.0, tau, 0.02, 0.2), abs=1e-12
        )
        assert observation[names.index("hedge")] == (0.0 if step == 0 else 0.5)
        observation, _, _, _, info = env.step((0.5,))


def test_premium_defaults_to_the_model_price() -> None:
    env = HedgingEnv(rate=0.03, strike=105.0, kind="put")
    assert env.premium == pytest.approx(bs_price(100.0, 105.0, 1 / 12, 0.03, 0.2, 0.0, "put"))


def test_delta_hedging_error_shrinks_with_rebalancing_frequency() -> None:
    stds = {}
    for n in (4, 16, 64):
        env = HedgingEnv(n_steps=n)
        stats = evaluate_hedger(env, baseline_policies(env)["bs_delta"], episodes=400, seed=11)
        stds[n] = stats["std_pnl"]
        assert abs(stats["mean_pnl"]) < 4 * stats["std_pnl"] / math.sqrt(400) + 1e-9
    assert stds[4] > stds[16] > stds[64]
    assert stds[4] / stds[64] > 2.5  # ideal ratio 4 (error ~ 1/sqrt(n))
    env = HedgingEnv(n_steps=16)
    unhedged = evaluate_hedger(env, baseline_policies(env)["no_hedge"], episodes=400, seed=11)
    assert unhedged["std_pnl"] > 5 * stds[16]


def test_costs_make_delta_hedging_lossy_and_bands_trade_less() -> None:
    env = HedgingEnv(n_steps=42, cost=0.002)
    policies = baseline_policies(env)
    stats = {k: evaluate_hedger(env, p, episodes=250, seed=5) for k, p in policies.items()}
    delta = stats["bs_delta"]
    assert delta["mean_cost"] > 0.3
    assert delta["mean_pnl"] == pytest.approx(-delta["mean_cost"], abs=0.15)
    assert stats["whalley_wilmott"]["mean_turnover"] < 0.6 * delta["mean_turnover"]
    assert stats["whalley_wilmott"]["mean_cost"] < 0.7 * delta["mean_cost"]
    assert stats["leland"]["mean_turnover"] < delta["mean_turnover"]
    assert stats["whalley_wilmott"]["entropic_risk"] < delta["entropic_risk"]
    assert stats["no_hedge"]["mean_cost"] == 0.0


@pytest.mark.parametrize("model", ["heston", "merton"])
def test_delta_hedge_beats_no_hedge_under_other_models(model: str) -> None:
    env = HedgingEnv(model=model)
    policies = baseline_policies(env)
    episodes = 60 if model == "heston" else 200  # a Heston episode prices one integral per date
    hedged = evaluate_hedger(env, policies["bs_delta"], episodes=episodes, seed=2)
    bare = evaluate_hedger(env, policies["no_hedge"], episodes=episodes, seed=2)
    assert hedged["std_pnl"] < {"heston": 0.5, "merton": 1.0}[model] * bare["std_pnl"]
    if model == "heston":  # jumps leave the tail of the Merton book unhedged
        assert hedged["cvar"] < bare["cvar"]


# Heston (v0 = theta = 0.04, kappa 1.5, xi 0.5, rho -0.7) call prices from an independent
# Gil-Pelaez integration of the Albrecher et al. characteristic function (scipy.integrate.quad);
# QuantLib's AnalyticHestonEngine gives 4.184377 at T = 0.249315 where the old marks gave 4.3512.
@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"maturity": 0.25, "rate": 0.03}, 4.190264743425807),
        ({"maturity": 0.25, "rate": 0.03, "strike": 110.0}, 0.5298662902323841),
        ({"maturity": 1.0}, 7.024291416814599),
    ],
)
def test_heston_premium_is_the_heston_price(config: dict, expected: float) -> None:
    assert HedgingEnv(model="heston", **config).premium == pytest.approx(expected, abs=1e-8)


# QuantLib's AnalyticHestonEngine (v0 = theta = 0.04, kappa 1.5, xi 4, rho -0.99, r = 0): the
# 1-year call, then the calls at the dates seed 0 visits with maturity 36 days and 3-day steps,
# 33 to 3 days left at spot 101.70545364028933 and variance at zero (QuantLib at 1e-12), where
# the COS range check refused to price.  scipy's QAWF integration of the Lewis formula agrees.
HESTON_ZERO_VARIANCE_CALLS = [
    1.798331599811316, 1.7882575923813862, 1.7782237123644213, 1.7682488917483854,
    1.7583607140715283, 1.7486007771493202, 1.7390346541233774, 1.7297719081563039,
    1.7210107672071557, 1.7131542138054725, 1.7071870883149385,
]  # fmt: skip


def test_heston_with_a_large_vol_of_vol_prices_every_date_like_quantlib() -> None:
    env = HedgingEnv(model="heston", xi=4.0, rho=-0.99, maturity=1.0, n_steps=12)
    assert env.premium == pytest.approx(2.027043758930583, abs=1e-8)
    env = HedgingEnv(model="heston", xi=4.0, rho=-0.99, maturity=36 / 365, n_steps=12)
    env.reset(seed=0)
    marks = []
    for _ in range(11):
        _, _, _, _, info = env.step((0.5,))
        assert info["spot"] == 101.70545364028933 and info["variance"] <= 0.0
        marks.append(info["option_value"])
    assert marks == pytest.approx(HESTON_ZERO_VARIANCE_CALLS, abs=1e-8)


def test_heston_marks_and_reference_delta_are_the_heston_ones() -> None:
    env = HedgingEnv(model="heston", options=[{"kind": "put", "strike": 95.0}], rate=0.03,
                     maturity=0.25)  # fmt: skip
    _, info = env.reset(seed=0)
    assert info["option_value"] == pytest.approx(1.8611465280422266, abs=1e-8)  # call by parity
    call = HedgingEnv(model="heston", bs_delta_feature=True)
    observation, _ = call.reset(seed=0)
    # central difference (h = 1e-3) of the same independent price at T = 1/12, r = 0
    assert observation[-1] == pytest.approx(0.5614006673937411, abs=1e-6)
    flat = HedgingEnv(model="heston", xi=0.0)  # deterministic variance v0 = theta: Black-Scholes
    assert flat.premium == pytest.approx(bs_price(100.0, 100.0, 1 / 12, 0.0, 0.2), abs=1e-12)


def test_a_tiny_vol_of_vol_costs_no_more_than_a_large_one() -> None:
    env = HedgingEnv(model="heston", xi=1e-4)
    env.reset(seed=0)
    _, _, _, _, info = env.step((0.5,))
    average = 0.04 + (info["variance"] - 0.04) * (1 - math.exp(-1.5 * env._tau(1))) / (
        1.5 * env._tau(1)
    )  # the limit xi -> 0 is Black-Scholes at the average variance
    limit = bs_price(info["spot"], 100.0, env._tau(1), 0.0, math.sqrt(average))
    assert info["option_value"] == pytest.approx(limit, abs=1e-4)
    # the Lewis integral needs a number of nodes that grows like 1 / xi (39,000 here)
    assert len(env._cf_cache) < 5_000


def test_vega_hedge_with_a_second_option_removes_most_of_the_risk() -> None:
    env = HedgingEnv(
        model="heston", hedge_option=True, strike=105.0, hedge_strike=100.0, n_steps=21
    )
    policies = baseline_policies(env)
    assert "delta_vega" in policies
    vega = evaluate_hedger(env, policies["delta_vega"], episodes=60, seed=9)
    delta = evaluate_hedger(env, policies["bs_delta"], episodes=60, seed=9)
    assert vega["std_pnl"] < delta["std_pnl"]


def test_discrete_actions_map_to_the_grid() -> None:
    env = HedgingEnv(action="discrete", n_actions=11, hedge_range=[0, 1])
    assert env.grid()[0] == 0.0 and env.grid()[-1] == 1.0
    observation, _ = env.reset(seed=0)
    policy = baseline_policies(env)["bs_delta"]
    action = policy(observation)
    assert isinstance(action, int)
    _, _, _, _, info = env.step(action)
    assert info["hedge"] == pytest.approx(env.grid()[action])
    assert abs(info["hedge"] - bs_delta(100.0, 100.0, 1 / 12, 0.0, 0.2)) <= 0.05 + 1e-12


def test_cvar_is_the_tail_mean_of_losses() -> None:
    pnl = [-3.0, -2.0, -1.0, 0.0, 1.0]
    assert cvar(pnl, 0.4) == pytest.approx(2.5)
    assert cvar(pnl, 0.5) == pytest.approx((3 + 2 + 0.5 * 1) / 2.5)
    assert cvar(pnl, 1.0) == pytest.approx(-statistics.fmean(pnl))
    assert cvar(pnl, 0.01) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="alpha"):
        cvar(pnl, 0.0)


def test_entropic_risk_and_indifference_price_closed_forms() -> None:
    normal = statistics.NormalDist(0.5, 2.0)
    grid = [normal.inv_cdf((i + 0.5) / 40000) for i in range(40000)]
    a = 0.7
    assert entropic_risk(grid, a) == pytest.approx(-0.5 + a * 4.0 / 2.0, abs=2e-3)
    assert entropic_risk([1.5] * 5, 3.0) == pytest.approx(-1.5)
    # a writer whose hedge leaves liability noise X ~ N(-p0, s^2) wants p0 + a s^2 / 2
    pnl = [x + 3.0 for x in grid]  # premium 3 + hedged result N(0.5 - 3 ... ) -> X = x
    assert indifference_price(pnl, 3.0, a) == pytest.approx(entropic_risk(grid, a))
    assert entropic_risk([1000.0, 1001.0], 1.0) == pytest.approx(
        -1000.0 + math.log(1 + math.e**-1) - math.log(2) + 0.0, abs=1e-9
    )


def test_indifference_price_of_a_good_hedge_is_close_to_black_scholes() -> None:
    env = HedgingEnv(n_steps=42)
    pnl = terminal_pnls(env, baseline_policies(env)["bs_delta"], episodes=300, seed=3)
    price = indifference_price(pnl, env.premium_fv, 1.0)
    assert price == pytest.approx(env.premium, abs=0.1)
    assert price > env.premium - 0.05  # risk-averse writer needs at least the replication cost


def test_a_learned_hedge_beats_not_hedging() -> None:
    config = {
        "n_steps": 10, "reward": "mean_variance", "bs_delta_feature": True,
        "hedge_range": [0.0, 1.0],
    }  # fmt: skip
    env = HedgingEnv(**config)
    agent = make_agent("cem", env, population=16, rollouts_per_candidate=6, init_std=0.5, seed=0)
    agent.learn(env, 16 * 6 * 8, seed=100)
    fresh = HedgingEnv(**config)
    learned = evaluate_hedger(fresh, agent.policy(), episodes=300, seed=9000)
    bare = evaluate_hedger(fresh, baseline_policies(fresh)["no_hedge"], episodes=300, seed=9000)
    assert learned["std_pnl"] < 0.6 * bare["std_pnl"]
    assert learned["cvar"] < bare["cvar"]


@pytest.mark.parametrize(
    ("config", "field"),
    [
        ({"bogus": 1}, "bogus"),
        ({"model": "sabr"}, "model"),
        ({"cost": -0.1}, "cost"),
        ({"cost": "high"}, "cost"),
        ({"n_steps": 0}, "n_steps"),
        ({"n_steps": 2.5}, "n_steps"),
        ({"maturity": 0}, "maturity"),
        ({"s0": float("nan")}, "s0"),
        ({"reward": "sharpe"}, "reward"),
        ({"action": "box"}, "action"),
        ({"hedge_range": [1, 0]}, "hedge_range"),
        ({"hedge_range": [0, 2]}, "hedge_range"),
        ({"kappa": 1.0}, "kappa"),
        ({"model": "heston", "sigma": 0.2}, "sigma"),
        ({"model": "heston", "rho": -1.0}, "rho"),
        ({"observe_variance": True}, "observe_variance"),
        ({"action": "discrete", "hedge_option": True}, "discrete"),
        ({"options": []}, "options"),
        ({"options": [{"kind": "call", "typo": 1}]}, "typo"),
        ({"options": [{"kind": "swap"}]}, "options.kind"),
        ({"options": [{"quantity": 0}]}, "quantity"),
        ({"options": [{"strike": 90}], "strike": 100.0}, "options"),
        ({"premium": "free"}, "premium"),
        ({"seed": -1}, "seed"),
        ({"hedge_option": 1}, "hedge_option"),
    ],
)
def test_config_validation_names_the_field(config: dict, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        HedgingEnv.from_config(config)


def test_step_validation() -> None:
    env = HedgingEnv()
    with pytest.raises(RuntimeError, match="reset"):
        env.step((0.5,))
    env.reset(seed=0)
    with pytest.raises(ValueError, match="component"):
        env.step((0.5, 0.5))
    with pytest.raises(ValueError, match="finite"):
        env.step((float("nan"),))
    env = HedgingEnv(action="discrete", n_actions=5)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="action"):
        env.step(5)
    done = False
    env = HedgingEnv(n_steps=3)
    env.reset(seed=0)
    while not done:
        done = env.step((0.5,))[2]
    with pytest.raises(RuntimeError, match="finished"):
        env.step((0.5,))


def test_baseline_policies_reject_other_envs() -> None:
    with pytest.raises(ValueError, match="HedgingEnv"):
        baseline_policies(object())  # type: ignore[arg-type]
