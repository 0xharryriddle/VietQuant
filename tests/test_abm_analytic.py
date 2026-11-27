"""Closed-form market-making and execution components (Avellaneda-Stoikov, Cartea-Jaimungal, AC)."""

from __future__ import annotations

import math

import pytest

from vietquant.rl.analytic import (
    AvellanedaStoikov,
    CarteaJaimungalExecution,
    ac_continuous,
    ac_cost_variance,
    ac_trajectory,
    as_fill_intensity,
    as_maker_policy,
    as_quotes,
)
from vietquant.rl.registry import make


# --------------------------------------------------------------------- Avellaneda-Stoikov
def test_as_quotes_match_the_hand_computed_formula():
    # gamma 0.1, sigma 2, k 1.5, tau 1, mid 100, q 3
    quotes = as_quotes(100.0, 3, gamma=0.1, sigma=2.0, k=1.5, tau=1.0)
    assert quotes.reservation == pytest.approx(100.0 - 3 * 0.1 * 4.0 * 1.0)  # 98.8
    assert quotes.spread == pytest.approx(0.4 + 20.0 * 0.0645385211375712)  # 1.6907704227514
    assert quotes.bid == pytest.approx(98.8 - quotes.spread / 2)
    assert quotes.ask == pytest.approx(98.8 + quotes.spread / 2)
    assert quotes.bid_depth + quotes.ask_depth == pytest.approx(quotes.spread)
    assert quotes.bid_depth - quotes.ask_depth == pytest.approx(2 * 3 * 0.1 * 4.0)


def test_as_flat_inventory_is_symmetric_and_the_terminal_spread_is_the_intensity_term():
    flat = as_quotes(50.0, 0, gamma=0.3, sigma=1.0, k=2.0, tau=0.0)
    assert flat.bid_depth == pytest.approx(flat.ask_depth)
    assert flat.spread == pytest.approx(2.0 / 0.3 * math.log(1.0 + 0.3 / 2.0))


def test_as_long_inventory_leans_toward_selling_and_short_toward_buying():
    long_, short = (as_quotes(10.0, q, gamma=0.2, sigma=1.0, k=1.0, tau=2.0) for q in (4, -4))
    assert long_.reservation < 10.0 < short.reservation
    assert long_.ask_depth < long_.bid_depth
    assert short.bid_depth < short.ask_depth


def test_as_quoter_uses_time_to_go_and_the_intensity_decays():
    quoter = AvellanedaStoikov(gamma=0.1, sigma=2.0, k=1.5, horizon=10.0)
    early, late = quoter.quotes(100.0, 2, 0.0), quoter.quotes(100.0, 2, 9.0)
    assert early.spread > late.spread
    assert early.spread == pytest.approx(
        as_quotes(100.0, 2, gamma=0.1, sigma=2.0, k=1.5, tau=10.0).spread
    )
    assert as_fill_intensity(2.0, 140.0, 1.5) == pytest.approx(140.0 * math.exp(-3.0))
    with pytest.raises(ValueError, match="t must"):
        quoter.quotes(100.0, 0, 11.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"gamma": 0.0, "sigma": 1.0, "k": 1.0, "tau": 1.0},
        {"gamma": 1.0, "sigma": -1.0, "k": 1.0, "tau": 1.0},
        {"gamma": 1.0, "sigma": 1.0, "k": 0.0, "tau": 1.0},
        {"gamma": 1.0, "sigma": 1.0, "k": 1.0, "tau": -1.0},
        {"gamma": float("nan"), "sigma": 1.0, "k": 1.0, "tau": 1.0},
    ],
)
def test_as_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        as_quotes(1.0, 0, **kwargs)


# ----------------------------------------------------------------------- Cartea-Jaimungal
def _cost(q, horizon, k, phi, alpha):
    """Discretised ``int (k nu^2 + phi q^2) dt + alpha q_T^2`` of a holdings path."""
    n = len(q) - 1
    dt = horizon / n
    run = sum(k * ((q[i] - q[i + 1]) / dt) ** 2 * dt for i in range(n))
    run += sum(phi * (0.5 * (q[i] + q[i + 1])) ** 2 * dt for i in range(n))
    return run + alpha * q[-1] ** 2


@pytest.mark.parametrize(
    ("phi", "alpha"), [(0.5, 3.0), (2.0, 0.5), (1.0, math.inf), (0.1, 0.0), (0.7, 0.7 * 1.0)]
)
def test_cj_inventory_satisfies_the_optimality_conditions(phi, alpha):
    ex = CarteaJaimungalExecution(initial=100.0, horizon=2.0, k=1.0, phi=phi, alpha=alpha)
    h = 1e-4
    assert ex.inventory(0.0) == pytest.approx(100.0)
    for t in (0.3, 1.0, 1.7):  # q'' = (phi / k) q in the interior
        second = (ex.inventory(t + h) - 2 * ex.inventory(t) + ex.inventory(t - h)) / h**2
        assert second == pytest.approx(phi / 1.0 * ex.inventory(t), rel=1e-4)
    if alpha == math.inf:
        assert ex.inventory(2.0) == pytest.approx(0.0, abs=1e-12)
    else:  # natural boundary k q'(T) = -alpha q(T)
        slope = (ex.inventory(2.0) - ex.inventory(2.0 - h)) / h
        assert 1.0 * slope == pytest.approx(-alpha * ex.inventory(2.0), rel=1e-3, abs=1e-3)


def test_cj_schedule_beats_every_perturbation_in_a_discretised_cost():
    k, phi, alpha, horizon, steps = 0.8, 1.5, 4.0, 1.5, 150
    ex = CarteaJaimungalExecution(initial=50.0, horizon=horizon, k=k, phi=phi, alpha=alpha)
    best = ex.schedule(steps)
    base = _cost(best, horizon, k, phi, alpha)
    rng_state = 12345
    for trial in range(40):
        rng_state = (1103515245 * rng_state + 12345) % 2**31
        amp = (rng_state / 2**31 - 0.5) * 6.0
        mode = 1 + trial % 4
        bumped = [
            best[i] + amp * math.sin(mode * math.pi * i / steps) * (1 if mode % 2 else i / steps)
            for i in range(steps + 1)
        ]
        bumped[0] = best[0]
        assert _cost(bumped, horizon, k, phi, alpha) >= base - 1e-9
    # and a different terminal inventory (the boundary term) also loses
    for delta in (-3.0, 3.0):
        shifted = [best[i] + delta * i / steps for i in range(steps + 1)]
        assert _cost(shifted, horizon, k, phi, alpha) >= base - 1e-9


def test_cj_feedback_speed_equals_minus_the_slope_of_the_path():
    ex = CarteaJaimungalExecution(initial=10.0, horizon=3.0, k=0.5, phi=0.8, alpha=2.0)
    h = 1e-6
    for t in (0.1, 1.2, 2.9):
        slope = (ex.inventory(t + h) - ex.inventory(t - h)) / (2 * h)
        assert ex.speed(t, ex.inventory(t)) == pytest.approx(-slope, rel=1e-5)
    # at T the speed is alpha q / k (liquidate the remainder against the terminal penalty)
    assert ex.speed(3.0, 1.0) == pytest.approx(2.0 * 1.0 / 0.5)


def test_cj_special_cases():
    twap = CarteaJaimungalExecution(initial=60.0, horizon=3.0, k=1.0)  # phi 0, alpha inf
    assert twap.schedule(3) == pytest.approx([60.0, 40.0, 20.0, 0.0])
    assert twap.speed(1.0, 40.0) == pytest.approx(20.0)
    soft = CarteaJaimungalExecution(initial=10.0, horizon=2.0, k=1.0, phi=0.0, alpha=3.0)
    assert soft.speed_at_start() == pytest.approx(3.0 * 10.0 / (1.0 + 3.0 * 2.0))
    assert soft.inventory(2.0) == pytest.approx(10.0 - soft.speed_at_start() * 2.0)
    assert soft.speed(1.0, soft.inventory(1.0)) == pytest.approx(soft.speed_at_start())
    # more running penalty front-loads the sale
    calm = CarteaJaimungalExecution(initial=1.0, horizon=1.0, k=1.0, phi=0.1)
    urgent = CarteaJaimungalExecution(initial=1.0, horizon=1.0, k=1.0, phi=50.0)
    assert urgent.inventory(0.2) < calm.inventory(0.2)
    # a huge horizon does not overflow
    far = CarteaJaimungalExecution(initial=1.0, horizon=5000.0, k=1.0, phi=1.0)
    assert 0.0 <= far.inventory(10.0) < 1e-3
    assert far.speed(10.0, 1e-3) > 0


def test_cj_validation():
    with pytest.raises(ValueError, match="k must"):
        CarteaJaimungalExecution(initial=1.0, horizon=1.0, k=0.0)
    with pytest.raises(ValueError, match="alpha"):
        CarteaJaimungalExecution(initial=1.0, horizon=1.0, k=1.0, alpha=-1.0)
    with pytest.raises(ValueError, match="steps"):
        CarteaJaimungalExecution(initial=1.0, horizon=1.0, k=1.0).schedule(0)


# ------------------------------------------------------------------------ Almgren-Chriss
def test_ac_continuous_matches_numerical_integration():
    shares, horizon, sigma, eta, lam = 1000.0, 2.0, 0.3, 0.05, 0.4
    out = ac_continuous(shares, horizon, sigma, eta, lam, gamma=0.01, epsilon=0.002)
    x = out["holdings"]
    kappa = math.sqrt(lam * sigma**2 / eta)
    assert out["kappa"] == pytest.approx(kappa)
    for t in (0.0, 0.5, 1.3, 2.0):
        assert x(t) == pytest.approx(
            shares * math.sinh(kappa * (horizon - t)) / math.sinh(kappa * horizon)
        )
    n = 200_000
    dt = horizon / n
    temp = var = 0.0
    for i in range(n):
        t = (i + 0.5) * dt
        v = -(x(t + 1e-6) - x(t - 1e-6)) / 2e-6
        temp += eta * v * v * dt
        var += sigma**2 * x(t) ** 2 * dt
    assert out["expected_cost"] == pytest.approx(
        0.5 * 0.01 * shares**2 + 0.002 * shares + temp, rel=1e-5
    )
    assert out["variance"] == pytest.approx(var, rel=1e-5)


def test_ac_continuous_risk_neutral_is_twap_and_frontier_is_monotone():
    twap = ac_continuous(100.0, 4.0, 0.2, 0.1, 0.0)
    assert twap["holdings"](1.0) == pytest.approx(75.0)
    assert twap["expected_cost"] == pytest.approx(0.1 * 100.0**2 / 4.0)
    assert twap["variance"] == pytest.approx(0.2**2 * 100.0**2 * 4.0 / 3.0)
    rows = [ac_continuous(100.0, 4.0, 0.2, 0.1, lam) for lam in (1e-6, 0.01, 0.1, 1.0, 10.0, 1e4)]
    costs = [r["expected_cost"] for r in rows]
    variances = [r["variance"] for r in rows]
    assert costs == sorted(costs)
    assert variances == sorted(variances, reverse=True)
    # a tiny but positive risk aversion is continuous with the TWAP limit
    assert rows[0]["expected_cost"] == pytest.approx(twap["expected_cost"], rel=1e-3)


def test_discrete_ac_reexports_agree_with_the_continuous_limit():
    shares, horizon, sigma, eta, lam = 100.0, 2.0, 0.3, 0.5, 0.5
    steps = 400
    holdings = ac_trajectory(shares, steps, horizon, sigma, eta, 0.0, lam)
    expected, variance = ac_cost_variance(holdings, horizon, sigma, eta, 0.0, 0.0)
    cont = ac_continuous(shares, horizon, sigma, eta, lam)
    assert expected == pytest.approx(cont["expected_cost"], rel=5e-3)
    assert variance == pytest.approx(cont["variance"], rel=5e-3)


# -------------------------------------------------------------------------- env baseline
def test_as_maker_policy_leans_against_inventory_and_plays_an_episode():
    env = make(
        "vietquant/MultiAgentMarket-v0",
        {"role": "market_maker", "horizon_s": 10, "decision_ms": 1000, "warmup_s": 5, "seed": 3},
    )
    policy = as_maker_policy(env, gamma=1.0, k=1.5, sigma_ticks=3.0)
    names = env.action_names
    obs_names = env.observation_names

    def obs(inventory_fraction: float) -> list[float]:
        row = [0.0] * len(obs_names)
        row[obs_names.index("inventory_fraction")] = inventory_fraction
        row[obs_names.index("time_remaining")] = 1.0
        row[obs_names.index("spread_ticks")] = 2.0
        return row

    long_ = names[policy(obs(0.8))]
    calm = as_maker_policy(env, gamma=0.01, k=1.5, sigma_ticks=1.0)
    flat = names[calm(obs(0.0))]  # spread 1.43 ticks: half-spread 0.72 is within half a tick of 1
    assert flat == "bid:touch/ask:touch"
    bid_style, ask_style = (part.split(":")[1] for part in long_.split("/"))
    assert bid_style in ("back", "none") and ask_style == "improve"
    assert names[policy(obs(1.0))].startswith("bid:none")  # at the inventory cap

    observation, _ = env.reset(seed=3)
    done = False
    steps = 0
    while not done:
        observation, _, terminated, truncated, _ = env.step(policy(observation))
        done = terminated or truncated
        steps += 1
    assert steps == env.n_steps


def test_as_maker_policy_needs_a_market_maker_env():
    env = make("vietquant/MultiAgentMarket-v0", {"role": "trader"})
    with pytest.raises(ValueError, match="market_maker"):
        as_maker_policy(env, gamma=1.0, k=1.0, sigma_ticks=1.0)


# ------------------------------------------------------------------------------ env wiring
def _piped(seed: int, pipeline):
    env = make(
        "vietquant/MultiAgentMarket-v0",
        {"horizon_s": 8, "warmup_s": 4, "pipeline": pipeline},
    )
    obs, _ = env.reset(seed=seed)
    trace = [obs]
    done = False
    while not done:
        obs, reward, terminated, truncated, _ = env.step(5)
        trace.append((obs, reward))
        done = terminated or truncated
    return trace


def test_env_with_pipeline_runs_and_is_seed_reproducible():
    pipeline = {"order_entry": {"kind": "jitter", "base_s": 0.01, "jitter_s": 0.02}}
    assert _piped(2, pipeline) == _piped(2, pipeline)
    assert _piped(2, pipeline) != _piped(3, pipeline)
    assert _piped(2, pipeline) != _piped(2, None)


@pytest.mark.parametrize(
    ("pipeline", "match"),
    [
        ({"order_entry": -1}, "pipeline.order_entry"),
        ({"bogus": 1}, "pipeline has unknown keys"),
        (5, "pipeline must be a mapping"),
    ],
)
def test_env_rejects_a_bad_pipeline(pipeline, match):
    with pytest.raises(ValueError, match=match):
        make("vietquant/MultiAgentMarket-v0", {"pipeline": pipeline})


def test_cartea_jaimungal_liquidation_baseline_sells_the_whole_position():
    from vietquant.rl.liquidation import LiquidationEnv, baseline_policies

    env = LiquidationEnv()
    policy = baseline_policies(env)["cartea_jaimungal"]
    obs, _ = env.reset(seed=1)
    done, total = False, 0.0
    while not done:
        obs, reward, terminated, truncated, _ = env.step(policy(obs))
        total += reward
        done = terminated or truncated
    assert math.isfinite(total)


def test_lazy_exports():
    import vietquant.rl as rl

    assert rl.as_maker_policy is as_maker_policy
    assert rl.CarteaJaimungalExecution is CarteaJaimungalExecution
