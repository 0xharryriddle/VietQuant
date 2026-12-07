"""Reward shaping: closed forms of the online estimators, utilities, and the wrapper contract."""

from __future__ import annotations

import math
import random

import pytest

from vietquant import layers
from vietquant.plugins import PluginError
from vietquant.rl.core import Env, check_env
from vietquant.rl.rewards import (
    SHAPERS,
    CostAware,
    CVaRPenalty,
    DifferentialDownsideDeviation,
    DifferentialSharpe,
    RewardWrapper,
    Shaper,
    UtilityIncrement,
    cara_utility,
    crra_utility,
    make_shaper,
    shaped_returns,
    shapers,
)
from vietquant.rl.spaces import Box, Discrete
from vietquant.rl.trading import TradingEnv


def _returns(n: int = 200, seed: int = 1) -> list[float]:
    rng = random.Random(seed)
    return [rng.gauss(0.001, 0.01) for _ in range(n)]


def _ew(returns: list[float], eta: float, transform) -> float:
    """Exponentially weighted moment recursion ``m <- m + eta (f(r) - m)`` from 0."""
    m = 0.0
    for r in returns:
        m += eta * (transform(r) - m)
    return m


def test_differential_sharpe_is_the_derivative_of_the_ew_sharpe_ratio() -> None:
    """D_t equals dS_t/d eta at eta = 0, checked by a finite difference of the definition."""
    returns = _returns(60)
    eta = 0.05
    shaper = DifferentialSharpe(eta=eta)
    values = [shaper(r) for r in returns]
    for t in (5, 20, 59):
        past, r = returns[:t], returns[t]
        a, b = _ew(past, eta, lambda x: x), _ew(past, eta, lambda x: x * x)

        def sharpe(h: float, a: float = a, b: float = b, r: float = r) -> float:
            a1, b1 = a + h * (r - a), b + h * (r * r - b)
            return a1 / math.sqrt(b1 - a1 * a1)

        h = 1e-7
        numeric = (sharpe(h) - sharpe(-h)) / (2 * h)
        assert values[t] == pytest.approx(numeric, rel=1e-5)


def test_differential_sharpe_matches_the_paper_formula_and_first_step_is_zero() -> None:
    shaper = DifferentialSharpe(eta=0.1)
    assert shaper(0.02) == 0.0  # degenerate variance: no signal yet
    a, b = 0.1 * 0.02, 0.1 * 0.0004
    r = -0.01
    expected = (b * (r - a) - 0.5 * a * (r * r - b)) / (b - a * a) ** 1.5
    assert shaper(r) == pytest.approx(expected, rel=1e-12)
    shaper.reset()
    assert shaper(0.02) == 0.0
    assert shaper.sharpe() == pytest.approx(0.002 / math.sqrt(0.00004 - 0.002**2))
    shaper.reset()
    assert shaper.sharpe() == 0.0


def test_differential_sharpe_rewards_a_gain_more_when_it_lifts_the_sharpe_ratio() -> None:
    warm = _returns(100)
    low, high = DifferentialSharpe(0.05), DifferentialSharpe(0.05)
    for r in warm:
        low(r)
        high(r)
    assert high(0.03) > low(-0.03)
    # a loss of the same size as the running mean's scale lowers the estimate
    assert DifferentialSharpe(0.05)(0.0) == 0.0


def test_differential_downside_deviation_is_the_derivative_of_the_ew_sortino_ratio() -> None:
    returns = _returns(80, seed=4)
    eta = 0.05
    shaper = DifferentialDownsideDeviation(eta=eta)
    values = [shaper(r) for r in returns]
    for t in (10, 40, 79):
        past, r = returns[:t], returns[t]
        a = _ew(past, eta, lambda x: x)
        dd2 = _ew(past, eta, lambda x: min(x, 0.0) ** 2)

        def sortino(h: float, a: float = a, dd2: float = dd2, r: float = r) -> float:
            return (a + h * (r - a)) / math.sqrt(dd2 + h * (min(r, 0.0) ** 2 - dd2))

        h = 1e-7
        numeric = (sortino(h) - sortino(-h)) / (2 * h)
        assert values[t] == pytest.approx(numeric, rel=1e-5)
    assert DifferentialDownsideDeviation()(0.01) == 0.0  # no loss seen yet


def test_downside_deviation_ignores_upside_volatility() -> None:
    a, b = DifferentialDownsideDeviation(0.1), DifferentialDownsideDeviation(0.1)
    for r in (-0.01, 0.01, -0.02, 0.02):
        a(r)
        b(r)
    assert a.dd2 == b.dd2
    a(0.5)
    b(0.01)
    assert a.dd2 == pytest.approx(b.dd2, rel=1e-12)  # a big gain moves dd2 like a small one


def test_utilities_match_closed_forms() -> None:
    assert crra_utility(2.0, 1.0) == pytest.approx(math.log(2.0))
    assert crra_utility(2.0, 2.0) == pytest.approx(1.0 - 0.5)  # (w^-1 - 1)/(-1) = 1 - 1/w
    assert crra_utility(3.0, 0.0) == pytest.approx(2.0)
    assert crra_utility(1.0 + 1e-9, 1.0 + 1e-9) == pytest.approx(0.0, abs=1e-8)
    assert cara_utility(1.0, 2.0) == pytest.approx((1 - math.exp(-2.0)) / 2.0)
    assert cara_utility(0.7, 0.0) == 0.7
    with pytest.raises(ValueError, match="positive wealth"):
        crra_utility(0.0, 2.0)
    # concavity: a risk-averse agent prefers the sure wealth to a fair gamble
    for u in (lambda w: crra_utility(w, 3.0), lambda w: cara_utility(w, 3.0)):
        assert u(1.0) > 0.5 * u(0.6) + 0.5 * u(1.4)


def test_utility_increment_sums_to_the_utility_of_final_wealth() -> None:
    returns = _returns(50, seed=7)
    wealth = math.prod(1 + r for r in returns)
    assert sum(shaped_returns(returns, "crra", risk_aversion=1.0)) == pytest.approx(
        math.log(wealth)
    )
    assert sum(shaped_returns(returns, "crra", risk_aversion=4.0)) == pytest.approx(
        crra_utility(wealth, 4.0)
    )
    assert sum(shaped_returns(returns, "cara", risk_aversion=3.0)) == pytest.approx(
        cara_utility(1.0 + sum(returns), 3.0) - cara_utility(1.0, 3.0)
    )
    assert shaped_returns([0.01], "log_return") == [pytest.approx(math.log(1.01))]
    assert shaped_returns([-1.5], "log_return")[0] == pytest.approx(
        math.log(1e-6)
    )  # ruin is finite


def test_risk_aversion_prices_a_fair_gamble_increasingly_negatively() -> None:
    """E[u(W)] - u(E[W]) for a 50/50 gamble over 0.5 / 1.5 falls as risk aversion grows."""
    gaps = []
    for gamma in (0.0, 1.0, 2.0, 6.0):
        win = sum(shaped_returns([0.5], "crra", risk_aversion=gamma))
        lose = sum(shaped_returns([-0.5], "crra", risk_aversion=gamma))
        gaps.append(0.5 * win + 0.5 * lose)  # u(1) = 0 so u(E[W]) - u(1) = 0
    assert gaps[0] == pytest.approx(0.0, abs=1e-12)
    assert gaps[0] > gaps[1] > gaps[2] > gaps[3]
    assert gaps[1] == pytest.approx(0.5 * math.log(1.5) + 0.5 * math.log(0.5))


def test_drawdown_penalty_sums_to_return_minus_final_drawdown() -> None:
    returns = [0.05, -0.04, -0.03, 0.02, 0.06, -0.01]
    out = shaped_returns(returns, "drawdown", coef=2.0)
    wealth, peak = 1.0, 1.0
    for r in returns:
        wealth *= 1 + r
        peak = max(peak, wealth)
    assert sum(out) == pytest.approx(sum(returns) - 2.0 * (1 - wealth / peak))
    # no drawdown, no penalty
    assert shaped_returns([0.01, 0.02], "drawdown", coef=5.0) == [0.01, 0.02]
    level = shaped_returns([0.1, -0.1], "drawdown", coef=1.0, mode="level")
    assert level[0] == pytest.approx(0.1) and level[1] == pytest.approx(-0.1 - 0.1)


def test_cvar_penalty_uses_only_past_returns_and_matches_the_empirical_tail() -> None:
    history = [float(i) / 100 for i in range(-20, 20)]  # 40 returns, -0.20 .. 0.19
    shaper = CVaRPenalty(alpha=0.1, coef=0.5, window=100, min_obs=20)
    for r in history:
        shaper(r)
    q = sorted(history)[math.ceil(0.1 * 40) - 1]
    assert q == pytest.approx(-0.17)
    assert shaper.var() == pytest.approx(0.17)
    assert shaper.cvar() == pytest.approx(sum(sorted(history)[:4]) / 4)
    r = -0.30
    assert shaper(r) == pytest.approx(r - 0.5 * (q - r) / 0.1)
    assert shaper(0.05) == pytest.approx(0.05)  # above the quantile: untouched
    fresh = CVaRPenalty(min_obs=20)
    assert fresh(-0.5) == -0.5  # no history yet: no penalty and no look-ahead


def test_cost_aware_reads_pnl_and_cost() -> None:
    shaper = CostAware(cost_weight=3.0)
    assert shaper(0.0, {"pnl": 10.0, "cost": 1.0}, 100.0) == pytest.approx((10 - 3) / 100)
    with pytest.raises(ValueError, match="info"):
        shaper(0.0, {"pnl": 1.0}, 100.0)
    with pytest.raises(ValueError, match="previous equity"):
        shaper(0.0)


def test_make_shaper_validation() -> None:
    with pytest.raises(ValueError, match="unknown reward"):
        make_shaper("sharpe")
    with pytest.raises(ValueError, match="eta"):
        make_shaper("dsr", eta=0.0)
    with pytest.raises(ValueError, match="bogus"):
        make_shaper("dsr", bogus=1)
    with pytest.raises(ValueError, match="kind"):
        UtilityIncrement(kind="power")
    assert make_shaper("cara", risk_aversion=2.0).kind == "cara"  # type: ignore[attr-defined]


# ----------------------------------------------------------------------------- wrapper
def _trading() -> TradingEnv:
    return TradingEnv.from_config(
        {"episode_length": 40, "features": ["returns:1"], "actions": "long_flat", "seed": 3}
    )


@pytest.mark.parametrize(
    ("reward", "params"),
    [
        ("dsr", {}),
        ("dsr_downside", {"eta": 0.05}),
        ("log_return", {}),
        ("crra", {"risk_aversion": 2.0}),
        ("cara", {"risk_aversion": 3.0}),
        ("drawdown", {"coef": 1.0}),
        ("cvar", {"alpha": 0.2, "min_obs": 5}),
        ("cost_aware", {"cost_weight": 2.0}),
    ],
)
def test_wrapper_keeps_the_env_contract_and_reports_the_original_reward(reward, params) -> None:
    env = RewardWrapper(_trading(), reward, **params)
    check_env(env, steps=40)
    inner = _trading()
    env.reset(seed=5)
    inner.reset(seed=5)
    for action in (1, 0, 1, 1, 0):
        _, shaped, _, _, info = env.step(action)
        _, original, _, _, base = inner.step(action)
        assert info["original_reward"] == original
        assert info["shaped_reward"] == shaped
        assert info["reward_source"] == "equity"
        assert {k: info[k] for k in base} == base


def test_wrapper_period_return_is_the_equity_change_and_shaped_matches_the_shaper() -> None:
    env = RewardWrapper(_trading(), "log_return")
    env.reset(seed=1)
    equity = env.unwrapped._equity  # noqa: SLF001
    for action in (1, 1, 0, 1):
        _, shaped, _, _, info = env.step(action)
        new = info["equity"]
        assert info["period_return"] == pytest.approx(new / equity - 1.0)
        assert shaped == pytest.approx(math.log(new / equity))
        equity = new


def test_wrapper_cost_aware_with_unit_weight_is_the_net_return() -> None:
    env = RewardWrapper(_trading(), "cost_aware", cost_weight=1.0)
    env.reset(seed=2)
    for action in (1, 0, 1, 0, 1):
        _, shaped, _, _, info = env.step(action)
        assert shaped == pytest.approx(info["period_return"], rel=1e-9, abs=1e-12)
    heavy = RewardWrapper(_trading(), "cost_aware", cost_weight=5.0)
    heavy.reset(seed=2)
    total_light = total_heavy = 0.0
    light = RewardWrapper(_trading(), "cost_aware", cost_weight=1.0)
    light.reset(seed=2)
    for action in (1, 0, 1, 0, 1):
        total_heavy += heavy.step(action)[1]
        total_light += light.step(action)[1]
    assert total_heavy < total_light


def test_wrapper_resets_estimator_state_each_episode() -> None:
    env = RewardWrapper(_trading(), "dsr", eta=0.1)

    def run() -> list[float]:
        env.reset(seed=9)
        out = []
        for i in range(10):
            out.append(env.step(i % 2)[1])
        return out

    assert run() == run()
    env.reset()
    assert env.shaper.a == 0.0  # type: ignore[attr-defined]


class Noise(Env):
    """Reward-only environment (no equity in info): the wrapper falls back to the reward."""

    id = "test/Noise-v0"
    observation_space = Box((0.0,), (1.0,))
    action_space = Discrete(2)
    observation_names = ("o",)
    action_names = ("a", "b")

    def __init__(self) -> None:
        self._rng = random.Random(0)
        self._t = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(f"noise{seed}")
        self._t = 0
        return (0.5,), {}

    def step(self, action):
        self._t += 1
        return (0.5,), self._rng.gauss(0.01, 0.05), self._t >= 20, False, {}


def test_wrapper_falls_back_to_the_environment_reward() -> None:
    env = RewardWrapper(Noise(), "log_return")
    check_env(env, steps=20)
    env.reset(seed=1)
    _, shaped, _, _, info = env.step(0)
    assert info["reward_source"] == "reward"
    assert shaped == pytest.approx(math.log(1.0 + info["original_reward"]))
    with pytest.raises(ValueError, match="equity"):
        bad = RewardWrapper(Noise(), "dsr", source="equity")
        bad.reset(seed=1)
        bad.step(0)
    with pytest.raises(ValueError, match="source"):
        RewardWrapper(Noise(), "dsr", source="nope")


# ----------------------------------------------------------------------------------- slot
class HalfReturn(Shaper):
    """A third-party shaper: ``scale`` times the period return."""

    name = "half_return"

    def __init__(self, scale: float = 0.5) -> None:
        self.scale = scale

    def __call__(self, period_return, info=None, prev_equity=None) -> float:
        return self.scale * period_return


def test_shaper_slot_lists_the_builtin_names() -> None:
    assert shapers.slot == "reward_shapers"
    assert shapers.names() == sorted(SHAPERS) and len(SHAPERS) == 10
    assert all(shapers.get(name) is cls for name, cls in SHAPERS.items())


def test_plugged_shaper_is_used_by_the_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layers, "_session", {})
    layers.plug("reward_shapers", "half_return", HalfReturn)
    try:
        assert shaped_returns([0.02, -0.04], "half_return") == [0.01, -0.02]
        assert shaped_returns([0.02], "half_return", scale=2.0) == [0.04]
        with pytest.raises(ValueError, match="bogus"):
            make_shaper("half_return", bogus=1)
        env = RewardWrapper(_trading(), "half_return")
        env.reset(seed=1)
        _, reward, _, _, info = env.step(1)
        assert reward == pytest.approx(0.5 * info["period_return"])
    finally:
        layers.unplug("reward_shapers", "half_return")
    with pytest.raises(ValueError, match="unknown reward"):
        make_shaper("half_return")


def test_switched_off_shaper_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layers, "_session", {})
    layers.disable("reward_shapers", "cvar")
    try:
        with pytest.raises(ValueError, match="switched off"):
            make_shaper("cvar")
        with pytest.raises(ValueError, match="switched off"):
            RewardWrapper(_trading(), "cvar")
        with pytest.raises(ValueError, match="unknown reward.*'crra'"):
            make_shaper("sharpe")
    finally:
        layers.enable("reward_shapers", "cvar")
    assert isinstance(make_shaper("cvar"), CVaRPenalty)


def test_shaper_slot_refuses_wrong_objects() -> None:
    with pytest.raises(PluginError, match="Shaper subclass"):
        layers.plug("reward_shapers", "a_function", lambda r: r)
    with pytest.raises(PluginError, match="Shaper subclass"):
        layers.plug("reward_shapers", "an_instance", HalfReturn())
    with pytest.raises(PluginError, match="already defined"):
        layers.plug("reward_shapers", "dsr", HalfReturn)
    assert "a_function" not in shapers.known()
