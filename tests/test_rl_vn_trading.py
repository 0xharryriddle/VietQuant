from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.core.domain import NS_PER_DAY, Bar
from vietquant.data.bars import MarketData, load_bars_csv
from vietquant.markets import get_market
from vietquant.rl.core import check_env
from vietquant.rl.evaluate import evaluate_policy
from vietquant.rl.registry import list_envs
from vietquant.rl.registry import make as registry_make
from vietquant.rl.vn_trading import VNTradingEnv, baseline_policies

BUNDLED = Path(__file__).resolve().parents[1] / "examples" / "lab" / "vn_hose_bars.csv"
WARMUP = 21  # the first decision is on bar 21, so the first fill is on bar 22


def build(**config) -> VNTradingEnv:
    if "vietquant/VNTrading-v0" in list_envs():
        env = registry_make("vietquant/VNTrading-v0", config)
    else:
        env = VNTradingEnv.from_config(config)
    assert isinstance(env, VNTradingEnv)
    return env


def market(series: dict[str, list[tuple[float, float]]]) -> MarketData:
    """Daily bars from ``{symbol: [(open, close), ...]}``."""
    bars = []
    for symbol, days in series.items():
        for i, (o, c) in enumerate(days):
            bars.append(
                Bar(
                    symbol,
                    (i + 1) * NS_PER_DAY,
                    Decimal(repr(o)),
                    Decimal(repr(max(o, c))),
                    Decimal(repr(min(o, c))),
                    Decimal(repr(c)),
                    Decimal(1000),
                )
            )
    return MarketData.from_bars(bars)


def flat_env(days=45, price=20000.0, overrides=None, **config) -> VNTradingEnv:
    series = [(price, price)] * days
    for index, (o, c) in (overrides or {}).items():
        series[index] = (o, c)
    return VNTradingEnv(market({"AAA": series}), warmup=WARMUP, **config)


# --------------------------------------------------------------------------- contract
@pytest.mark.parametrize(
    "config",
    [
        {},
        {"n_assets": 2, "levels": 2},
        {"market": "vn.hnx", "jump_intensity": 0.0},
        {"market": "vn.upcom", "slippage_bps": 5.0},
        {
            "order_types": ["ATC"],
            "corporate_actions": [{"day": 50, "symbol": "SYN0", "kind": "cash", "amount": 500}],
        },
    ],
)
def test_check_env(config):
    check_env(build(**config), steps=300)


def test_check_env_on_bundled_bars_and_config():
    data = MarketData.from_bars(load_bars_csv(BUNDLED.open()))
    env = VNTradingEnv(data)
    check_env(env, steps=400)
    assert env.symbols == ("VNA", "VNB", "VNC")
    again = VNTradingEnv.from_config({"data": {"csv": str(BUNDLED)}, "symbols": ["VNA"]})
    check_env(again, steps=100)
    assert again.k == 1 and again.describe()["action"]["names"][0] == "hold"


@pytest.mark.parametrize(
    "config",
    [
        {"bogus": 1},
        {"market": "vn.vn30f"},
        {"market": "us.equity"},
        {"market": "vn.hnx", "order_types": ["ATO"]},  # HNX has no ATO
        {"order_types": ["MKT"]},
        {"levels": 1},
        {"levels": 10, "n_assets": 5},  # too many joint actions
        {"commission_bps": -1},
        {"price_unit": "k"},
        {"symbols": ["A"]},
        {"corporate_actions": [{"day": 40, "symbol": "NOPE", "kind": "cash", "amount": 1}]},
        {"corporate_actions": [{"day": 40, "symbol": "SYN0", "kind": "rights", "amount": 1}]},
        {"corporate_actions": [{"day": 40}]},
        {"warmup": 5},
    ],
)
def test_config_validation(config):
    with pytest.raises(ValueError):
        VNTradingEnv.from_config(config)


# --------------------------------------------------------------------------- T+2 settlement
def test_mask_forbids_selling_unsettled_shares():
    env = flat_env(order_types=["ATO", "ATC"])
    env.reset()
    sell_all = {o: env.action_for([0], o) for o in ("ATO", "ATC")}
    assert env.action_mask()[sell_all["ATC"]]  # nothing held: selling zero is a no-op
    _, _, _, _, info = env.step(env.action_for([2], "ATO"))  # buy on bar 22
    assert info["shares_AAA"] > 0
    bought = info["shares_AAA"]
    # decision bar 22 -> fill on bar 23: bought on T=22, settled in the afternoon of T+2=24
    mask = env.action_mask()
    assert not mask[sell_all["ATC"]] and not mask[sell_all["ATO"]]
    assert not mask[env.action_for([1], "ATC")]  # a partial sale needs sellable shares too
    assert mask[0] and mask[env.action_for([2], "ATC")]  # hold and top-up buys remain legal
    # an unmasked execution sells nothing and says why
    _, _, _, _, info = env.step(sell_all["ATC"])
    assert info["shares_AAA"] == bought
    assert info["rejected_unsettled"] == bought and info["tax"] == 0.0
    # decision bar 23 -> fill on bar 24 = T+2: ATC may sell (afternoon), ATO may not (morning)
    mask = env.action_mask()
    assert mask[sell_all["ATC"]] and not mask[sell_all["ATO"]]
    env.step(0)  # decision bar 24 -> fill on bar 25 = T+3: both open
    mask = env.action_mask()
    assert mask[sell_all["ATC"]] and mask[sell_all["ATO"]]
    _, _, _, _, info = env.step(sell_all["ATO"])
    assert info["shares_AAA"] == 0 and info["rejected_unsettled"] == 0


def test_settlement_days_option_and_fifo_lots():
    env = flat_env(settlement_days=0, order_types=["ATC"])
    env.reset()
    env.step(env.action_for([1], "ATC"))
    assert env.action_mask()[env.action_for([0], "ATC")]  # T+0: sellable on the next day
    quick = flat_env(settlement_days=3, order_types=["ATC"])
    quick.reset()
    quick.step(quick.action_for([1], "ATC"))  # bought bar 22
    quick.step(0)  # decision 23, fill bar 24
    assert not quick.action_mask()[quick.action_for([0], "ATC")]  # T+3 = 25 > 24
    quick.step(0)  # decision 24, fill bar 25
    assert quick.action_mask()[quick.action_for([0], "ATC")]
    # selling half then buying again: the old lot is sold first, the new lot stays locked
    env = flat_env(order_types=["ATC"])
    env.reset()
    env.step(env.action_for([1], "ATC"))
    env.step(0)
    env.step(0)  # decision 24, bar 22's lot is sellable
    env.step(env.action_for([2], "ATC"))  # buy more on bar 25
    held, free = env.holdings()[0], env.sellable(0, "ATC")
    assert 0 < free < held


# --------------------------------------------------------------------------- price limits
def test_limit_up_blocks_buys_and_limit_down_blocks_sells():
    ceiling = float(get_market("vn.hose").limits(Decimal(20000))[1])
    floor = float(get_market("vn.hose").limits(Decimal(20000))[0])
    assert (floor, ceiling) == (18600.0, 21400.0)
    # bar 22 is locked at the ceiling: neither ATO nor ATC buys fill
    for order in ("ATO", "ATC"):
        env = flat_env(overrides={22: (ceiling, ceiling)}, order_types=["ATO", "ATC"])
        obs, _ = env.reset()
        _, _, _, _, info = env.step(env.action_for([2], order))
        assert info["shares_AAA"] == 0 and info["cash"] == env.initial_cash
        assert info["rejected_locked_buy"] > 0 and info["commission"] == 0.0
    # an open at the ceiling that closes lower: the ATO is rejected, the ATC fills
    env = flat_env(overrides={22: (ceiling, 21000.0)}, order_types=["ATO", "ATC"])
    env.reset()
    assert env.step(env.action_for([2], "ATO"))[4]["shares_AAA"] == 0
    env = flat_env(overrides={22: (ceiling, 21000.0)}, order_types=["ATO", "ATC"])
    env.reset()
    assert env.step(env.action_for([2], "ATC"))[4]["shares_AAA"] > 0
    # the limit-up close is visible the next day as limit_state = +1
    env = flat_env(overrides={22: (ceiling, ceiling)})
    env.reset()
    obs, *_ = env.step(0)
    assert obs[6] == 1.0 and obs[0] == pytest.approx(0.07)
    # floor: hold shares (bought bar 22), bar 28 locked down -> the sale cannot fill
    env = flat_env(overrides={d: (floor, floor) for d in range(28, 45)}, order_types=["ATC"])
    env.reset()
    env.step(env.action_for([1], "ATC"))
    held = env.holdings()[0]
    for _ in range(5):
        env.step(0)  # decisions 22..26
    obs, _, _, _, info = env.step(env.action_for([0], "ATC"))  # decision 27 -> fill on bar 28
    assert info["rejected_locked_sell"] == held and info["shares_AAA"] == held
    assert info["tax"] == 0.0 and obs[6] == -1.0  # closed at the floor
    # bar 29 trades at the floor of the old day, but the new floor is 17300: the sale fills
    _, _, _, _, info = env.step(env.action_for([0], "ATC"))
    assert info["rejected_locked_sell"] == 0 and info["shares_AAA"] == 0


def test_synthetic_prices_respect_band_and_ticks():
    env = build(jump_intensity=60.0, jump_std=0.09, sigma=0.6, n_assets=2, episode_length=400)
    env.reset(seed=3)
    rules = get_market("vn.hose")
    locked = 0
    for k in range(env.k):
        close, opens = env._close[k], env._open[k]
        for d in range(1, len(close)):
            floor, ceiling = rules.limits(Decimal(repr(close[d - 1])))
            for price in (opens[d], close[d]):
                assert float(floor) <= price <= float(ceiling)
                assert rules.ticks.on_grid(Decimal(repr(price)))
            locked += close[d] == float(ceiling) or close[d] == float(floor)
    assert locked > 3  # the fat tails do hit the limits


# --------------------------------------------------------------------------- costs and accounting
def test_buy_sell_round_trip_costs_and_tax():
    env = flat_env(order_types=["ATC"])
    env.reset()
    _, r1, _, _, buy = env.step(env.action_for([2], "ATC"))
    shares = buy["shares_AAA"]
    assert shares % 100 == 0 and buy["cash_limited"] == 1  # full level needs the fee too
    value = shares * 20000.0
    assert buy["commission"] == pytest.approx(value * 15 / 1e4)
    assert buy["tax"] == 0.0
    assert r1 == pytest.approx(-buy["commission"] / env.initial_cash)
    assert (shares + 100) * 20000.0 * 1.0015 > env.initial_cash  # one more lot was unaffordable
    env.step(0)
    env.step(0)
    _, r2, _, _, sell = env.step(env.action_for([0], "ATC"))
    assert sell["shares_AAA"] == 0
    assert sell["tax"] == pytest.approx(value * 10 / 1e4)  # 0.1% on the sale value
    assert sell["commission"] == pytest.approx(value * 15 / 1e4)
    assert sell["cash"] == pytest.approx(env.initial_cash - 2 * value * 15 / 1e4 - value * 10 / 1e4)
    assert sell["equity"] == pytest.approx(sell["cash"])


def test_ato_fills_at_the_open_and_atc_at_the_close():
    for order, price in (("ATO", 20100.0), ("ATC", 20300.0)):
        env = flat_env(overrides={22: (20100.0, 20300.0)}, order_types=["ATO", "ATC"], levels=2)
        env.reset()
        _, _, _, _, info = env.step(env.action_for([1], order))
        shares = info["shares_AAA"]
        assert info["cum_buy_value"] == pytest.approx(shares * price)


def test_slippage_worsens_both_sides():
    env = flat_env(order_types=["ATC"], slippage_bps=50.0, levels=2)
    env.reset()
    _, _, _, _, buy = env.step(env.action_for([1], "ATC"))
    assert buy["cum_buy_value"] == pytest.approx(buy["shares_AAA"] * 20000.0 * 1.005)


def test_accounting_identity_under_random_play():
    env = build(n_assets=2, episode_length=150, jump_intensity=30.0)
    rng = random.Random(1)
    for seed in range(3):
        obs, info = env.reset(seed=seed)
        total, done, steps = 0.0, False, 0
        while not done:
            mask = env.action_mask()
            action = rng.choice([i for i, ok in enumerate(mask) if ok])
            obs, reward, done, _, info = env.step(action)
            total += reward
            steps += 1
            assert info["cash"] >= -1e-6
            for symbol in env.symbols:
                assert info[f"shares_{symbol}"] >= 0
            assert info["rejected_unsettled"] == 0  # the mask is exact
        assert steps == 150
        expected_cash = (
            env.initial_cash
            - info["cum_buy_value"]
            + info["cum_sell_value"]
            - info["cum_commission"]
            - info["cum_tax"]
            + info["cum_dividends"]
        )
        assert info["cash"] == pytest.approx(expected_cash)
        marks = sum(info[f"shares_{s}"] * info[f"price_{s}"] for s in env.symbols)
        assert info["equity"] == pytest.approx(info["cash"] + marks)
        assert total == pytest.approx((info["equity"] - env.initial_cash) / env.initial_cash)
        assert info["net_liquidation_equity"] <= info["equity"]
        assert info["cum_tax"] > 0 and info["cum_commission"] > 0


def test_ignored_mask_never_oversells():
    env = build(episode_length=120)
    rng = random.Random(7)
    rejected = 0
    env.reset(seed=1)
    done = False
    while not done:
        _, _, done, _, info = env.step(rng.randrange(env.action_space.n))
        rejected += info["rejected_unsettled"]
        assert info["shares_SYN0"] >= 0 and info["sellable_SYN0"] <= info["shares_SYN0"]
    assert rejected > 0  # unmasked random play does hit T+2


# --------------------------------------------------------------------------- corporate actions
def test_cash_dividend_is_paid_and_lowers_the_reference():
    drop = 1000.0
    series = [(20000.0, 20000.0)] * 30 + [(19000.0, 19000.0)] * 15  # ex-date: bar 30
    env = VNTradingEnv(
        market({"AAA": series}),
        warmup=WARMUP,
        order_types=["ATC"],
        corporate_actions=[{"day": 30, "symbol": "AAA", "kind": "cash", "amount": drop}],
    )
    env.reset()
    _, _, _, _, buy = env.step(env.action_for([2], "ATC"))
    shares = buy["shares_AAA"]
    for _ in range(7):
        env.step(0)  # decisions 23..29
    # the next fill day is the ex-date: reference 19000 -> the data's 19000 is not a drop
    # against the band; equity is unchanged because the dividend offsets the price fall
    before = env._equity
    _, reward, _, _, info = env.step(0)
    assert info["dividends"] == pytest.approx(shares * drop)
    assert reward * env.initial_cash == pytest.approx(0.0, abs=1e-6)
    assert env._equity == pytest.approx(before)
    ceiling = float(get_market("vn.hose").limits(Decimal(19000))[1])
    assert env._ceiling[0][30] == ceiling  # band around the adjusted reference


def test_stock_dividend_adds_sellable_shares():
    series = [(20000.0, 20000.0)] * 30 + [(18200.0, 18200.0)] * 15
    env = VNTradingEnv(
        market({"AAA": series}),
        warmup=WARMUP,
        order_types=["ATC"],
        corporate_actions=[{"day": 30, "symbol": "AAA", "kind": "stock", "amount": 0.1}],
    )
    env.reset()
    _, _, _, _, buy = env.step(env.action_for([2], "ATC"))
    shares = buy["shares_AAA"]
    for _ in range(8):
        _, _, _, _, info = env.step(0)
    assert info["shares_AAA"] == shares + int(shares * 0.1)
    assert env.sellable(0, "ATO", 31) == info["shares_AAA"]


def test_synthetic_ex_dividend_drop():
    env = build(
        corporate_actions=[{"day": 60, "symbol": "SYN0", "kind": "cash", "amount": 1500}],
        sigma=0.01,
        jump_intensity=0.0,
        mu=0.0,
    )
    env.reset(seed=2)
    close = env._close[0]
    assert close[60] < close[59] - 1000  # the reference fell by the dividend


# --------------------------------------------------------------------------- causality
def test_observations_do_not_depend_on_later_bars():
    rng = random.Random(5)
    prices, price = [], 20000.0
    for _ in range(120):
        price = max(5000.0, round(price * (1 + rng.gauss(0, 0.02)) / 50) * 50)
        prices.append((price, price))
    full = VNTradingEnv(market({"AAA": prices}))
    short = VNTradingEnv(market({"AAA": prices[:90]}))
    o_full, _ = full.reset()
    o_short, _ = short.reset()
    for _ in range(60):
        action = rng.choice([i for i, ok in enumerate(full.action_mask()) if ok])
        o_full, r_full, *_ = full.step(action)
        o_short, r_short, *_ = short.step(action)
        assert o_full[:-1] == o_short[:-1]  # the last component is time_remaining
        assert r_full == r_short


def test_fills_use_the_next_day_not_the_decision_bar():
    env = flat_env(
        overrides={21: (20000.0, 20000.0), 22: (20500.0, 20700.0)}, order_types=["ATC"], levels=2
    )
    env.reset()
    _, _, _, _, info = env.step(env.action_for([1], "ATC"))
    shares = info["shares_AAA"]
    assert info["cum_buy_value"] == pytest.approx(shares * 20700.0)  # not the 20000 it saw
    # sized at the 20000 close it saw (500 lots), then cut to what 20700 plus fees can pay
    assert info["cash_limited"] == 1 and 0 < shares < 50_000


# --------------------------------------------------------------------------- baselines
def test_baselines_run_and_respect_the_mask():
    env = build(n_assets=2, episode_length=200, jump_intensity=20.0)
    policies = baseline_policies(env)
    assert set(policies) == {"cash", "buy_and_hold", "sma_trend", "equal_weight_monthly"}
    for name, policy in policies.items():
        observation, info = env.reset(seed=4)
        done, unsettled, traded = False, 0, 0.0
        while not done:
            observation, _, done, _, info = env.step(policy(observation, info))
            unsettled += info["rejected_unsettled"]
            traded += info["traded_value"]
        assert unsettled == 0, name
        assert (traded == 0.0) == (name == "cash")
    stats = evaluate_policy(env, policies["cash"], episodes=3, seed=0)
    assert stats["mean_return"] == 0.0


def test_buy_and_hold_and_sma_on_known_paths():
    up = [(20000.0 + 50 * i, 20000.0 + 50 * i) for i in range(60)]
    env = VNTradingEnv(market({"AAA": up}), warmup=WARMUP, order_types=["ATO", "ATC"])
    policies = baseline_policies(env)
    results = {}
    for name in ("buy_and_hold", "sma_trend"):
        obs, info = env.reset()
        done, total = False, 0.0
        while not done:
            obs, reward, done, _, info = env.step(policies[name](obs, info))
            total += reward
        results[name] = (total, info)
    total, info = results["buy_and_hold"]
    shares = info["shares_AAA"]
    assert shares > 0
    first_fill = 20000.0 + 50 * 22  # ATO fill at the open of bar 22
    expected = (
        shares * (up[-1][1] - first_fill) / env.initial_cash
        - info["cum_commission"] / env.initial_cash
    )
    assert total == pytest.approx(expected)
    assert results["sma_trend"][0] > 0  # long in a steady uptrend, after the first signal
    assert results["sma_trend"][0] < total + 1e-9  # but one day later, with ATC fills


def test_hnx_defaults_to_the_atc_and_wider_band():
    env = build(market="vn.hnx")
    assert env.order_types == ("ATC",)
    env.reset(seed=0)
    floor, ceiling = env._floor[0][30], env._ceiling[0][30]
    ref = env._close[0][29]
    assert ceiling == pytest.approx(ref * 1.10, rel=0.01) and floor == pytest.approx(
        ref * 0.90, rel=0.01
    )


# --------------------------------------------------------------------------- train/test split
def iso(i: int) -> str:
    """Timestamp of bar ``i`` of ``market()`` (bar ``i`` closes at day ``i + 1``)."""
    return (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(days=i + 1)).isoformat()


def walk_data(n=200, seed=5, shock_from=None):
    rng = random.Random(seed)
    days, price = [], 20000.0
    for i in range(n):
        move = rng.gauss(0, 0.02) + (0.05 if shock_from is not None and i >= shock_from else 0.0)
        price = max(5000.0, round(price * (1 + move) / 50) * 50)
        days.append((price, price))
    return market({"AAA": days})


def decision_bars(env, seed):
    _, info = env.reset(seed=seed)
    bars, done = [], False
    while not done:
        bars.append(info["bar"])
        _, _, done, _, info = env.step(0)
    return bars


def test_split_windows_are_disjoint_and_decisions_stay_inside():
    env = VNTradingEnv(walk_data())
    assert env.uses_fixed_data
    train, test = env.split(end=iso(119)), env.split(start=iso(120))
    assert decision_bars(env, 0) == list(range(25, 199))
    train_bars, test_bars = decision_bars(train, 0), decision_bars(test, 0)
    assert train_bars == list(range(25, 119))  # the fill of the last decision is bar 119 = end
    assert test_bars == list(range(120, 199))
    assert not set(train_bars) & set(test_bars)
    assert train._n == 120 and len(train._close[0]) == 120  # no test bar exists in the train env
    windowed = VNTradingEnv(walk_data(), episode_length=30, random_start=True)
    inside = windowed.split(start=iso(60), end=iso(139))
    for seed in range(8):
        bars = decision_bars(inside, seed)
        assert len(bars) == 30 and min(bars) >= 60 and max(bars) <= 138


def test_split_features_equal_the_full_series_and_never_see_test_bars():
    env = VNTradingEnv(walk_data())
    test = env.split(start=iso(120))
    first, _ = test.reset()
    full, _ = env.reset()
    for _ in range(120 - 25):
        full, *_ = env.step(0)
    assert first[:-1] == full[:-1]  # all but time_remaining: features from the whole past
    clean = VNTradingEnv(walk_data()).split(end=iso(119))
    poisoned = VNTradingEnv(walk_data(shock_from=120)).split(end=iso(119))
    o1, _ = clean.reset()
    o2, _ = poisoned.reset()
    rng = random.Random(3)
    done = False
    while not done:
        action = rng.choice([i for i, ok in enumerate(clean.action_mask()) if ok])
        r1, r2 = clean.step(action), poisoned.step(action)
        assert r1[:4] == r2[:4]
        done = r1[2]


def test_split_errors_and_synthetic_episode_seeds():
    env = VNTradingEnv(walk_data(), episode_length=100)
    with pytest.raises(ValueError, match="too few"):
        env.split(start=iso(190))
    with pytest.raises(ValueError, match="too few"):
        env.split(start=iso(100), end=iso(150))
    with pytest.raises(ValueError):
        env.split(end="yesterday")
    synthetic = build(n_assets=2)
    assert not synthetic.uses_fixed_data
    with pytest.raises(ValueError, match="split needs data"):
        synthetic.split(end=iso(100))
    synthetic.reset(seed=1)
    first = [list(c) for c in synthetic._close]
    synthetic.reset(seed=1)
    assert [list(c) for c in synthetic._close] == first
    synthetic.reset(seed=2)
    second = [list(c) for c in synthetic._close]
    assert second != first
    synthetic.reset()  # episode 1 of seed 2: yet another path
    assert [list(c) for c in synthetic._close] not in (first, second)
