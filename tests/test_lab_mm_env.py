from __future__ import annotations

import math
from decimal import Decimal

import pytest

from vietquant.core.domain import Instrument
from vietquant.market.flow import FlowParams
from vietquant.market.profile import SimulationError
from vietquant.rl.market_making import MarketMakingEnv, run_policy

INST = Instrument("SIM", tick_size=Decimal("0.01"))


def make(**overrides) -> MarketMakingEnv:
    values = dict(episode_s=20.0, decision_ms=500, max_inventory=15.0, seed=3)
    values.update(overrides)
    return MarketMakingEnv(INST, FlowParams(), **values)


def rollout(env: MarketMakingEnv, actions) -> list:
    obs, _ = env.reset()
    out = [obs]
    for a in actions:
        obs, reward, terminated, truncated, info = env.step(a)
        out.append((obs, reward, terminated, truncated, tuple(sorted(info.items()))))
        if terminated:
            break
    return out


def action_index(env: MarketMakingEnv, bid: int | None, ask: int | None) -> int:
    return env.action_table.index((bid, ask))


def test_action_table_layout() -> None:
    env = make(max_offset_ticks=3)
    assert env.action_table[0] == (None, None)
    assert env.action_count == len(env.action_table) == 1 + 9 + 3 + 3
    assert len(set(env.action_table)) == env.action_count
    two_sided = [a for a in env.action_table if None not in a]
    assert len(two_sided) == 9 and all(1 <= x <= 3 for pair in two_sided for x in pair)


def test_observation_shape_and_finiteness() -> None:
    env = make()
    obs, info = env.reset()
    assert len(obs) == len(env.observation_names) == 7
    assert obs[env.observation_names.index("time_remaining")] == 1.0
    assert obs[env.observation_names.index("inventory")] == 0.0
    assert info["episode_seed"] == env.episode_seed
    for i in range(env.n_steps):
        obs, *_ = env.step(action_index(env, 1, 1) if i % 3 else 0)
        assert len(obs) == 7 and all(math.isfinite(v) for v in obs)
        assert -1.0 <= obs[2] <= 1.0 and -1.0 <= obs[3] <= 1.0 and -1.0 <= obs[4] <= 1.0
        assert obs[1] >= 1.0


def test_deterministic_given_seed_and_distinct_across_seeds() -> None:
    plan = [action_index(make(), 1, 1)] * 40
    assert rollout(make(seed=5), plan) == rollout(make(seed=5), plan)
    assert rollout(make(seed=5), plan) != rollout(make(seed=6), plan)

    env = make()
    first = rollout(env, plan)
    obs, _ = env.reset(seed=3)  # explicit reseed restarts the episode sequence
    assert obs == first[0]
    second = rollout(env, plan)  # next episode differs
    assert second != first


def test_reward_decomposition_and_pnl_accounting() -> None:
    env = make(inventory_penalty=0.02)
    env.reset()
    tight = action_index(env, 1, 1)
    total_pnl = 0.0
    previous_pnl = 0.0
    done = False
    fills = 0
    while not done:
        _, reward, done, truncated, info = env.step(tight)
        assert not truncated
        penalty = 0.02 * (info["inventory"] / env.order_size) ** 2
        assert info["inventory_penalty"] == pytest.approx(penalty)
        assert reward == pytest.approx(info["pnl_change"] - info["inventory_penalty"])
        assert info["pnl"] - previous_pnl == pytest.approx(info["pnl_change"])
        previous_pnl = info["pnl"]
        total_pnl += info["pnl_change"]
        fills += info["fills"]
    assert total_pnl == pytest.approx(previous_pnl)
    assert fills > 0


def test_inventory_never_exceeds_limit_and_mask_tracks_capacity() -> None:
    env = make(episode_s=60.0, max_inventory=10.0, order_size=5.0)
    env.reset()
    table = env.action_table
    bid_only, ask_only = action_index(env, 1, None), action_index(env, None, 1)
    seen_masked = False
    for _ in range(env.n_steps):
        inventory = env._state.inventory
        mask = env.action_mask()
        assert mask[0]
        for action, (bid, ask) in zip(range(env.action_count), table, strict=True):
            expected = (bid is None or inventory < 10) and (ask is None or inventory > -10)
            assert mask[action] == expected
        seen_masked |= not all(mask)
        # Deliberately ignore the mask and keep pressing the same side.
        _, _, done, _, info = env.step(bid_only if inventory >= 0 else ask_only)
        assert abs(info["inventory"]) <= 10.0
        if done:
            break
    assert seen_masked, "inventory limit was never reached; test would be vacuous"


def test_terminates_exactly_at_horizon_and_rejects_further_steps() -> None:
    env = make(episode_s=5.0, decision_ms=500)
    env.reset()
    assert env.n_steps == 10
    for i in range(10):
        obs, _, terminated, truncated, info = env.step(0)
        assert terminated == (i == 9) and truncated is False
        assert info["step"] == i + 1
    assert obs[env.observation_names.index("time_remaining")] == 0.0
    with pytest.raises(ValueError):
        env.step(0)
    env.reset()
    assert env.step(0)[2] is False


def test_input_validation() -> None:
    for bad in (
        dict(decision_ms=0),
        dict(episode_s=0.1, decision_ms=500),
        dict(depth=4),
        dict(order_size=0.0),
        dict(order_size=20.0, max_inventory=10.0),
        dict(inventory_penalty=-1.0),
        dict(max_offset_ticks=0),
    ):
        with pytest.raises(ValueError):
            make(**bad)
    env = make()
    with pytest.raises(ValueError):
        env.step(0)
    with pytest.raises(ValueError):
        env.action_mask()
    env.reset()
    for action in (-1, env.action_count, True, 1.0):
        with pytest.raises(ValueError):
            env.step(action)


def test_tight_symmetric_quotes_capture_more_fills_than_wide() -> None:
    env = make(episode_s=60.0, max_inventory=50.0)
    tight = action_index(env, 1, 1)
    wide = action_index(env, 5, 5)
    tight_stats = run_policy(env, lambda obs: tight, episodes=3, seed=11)
    wide_stats = run_policy(env, lambda obs: wide, episodes=3, seed=11)
    assert tight_stats["mean_fills_per_step"] > wide_stats["mean_fills_per_step"]
    assert set(tight_stats) >= {"mean_reward", "std_reward", "mean_final_pnl", "mean_abs_inventory"}
    assert tight_stats["mean_abs_inventory"] >= 0.0
    with pytest.raises(ValueError):
        run_policy(env, lambda obs: 0, episodes=0, seed=1)


def test_run_policy_is_deterministic() -> None:
    env = make()
    a = run_policy(env, lambda obs: 0, episodes=2, seed=4)
    b = run_policy(make(), lambda obs: 0, episodes=2, seed=4)
    assert a == b
    assert a["mean_final_pnl"] == 0.0 and a["mean_abs_inventory"] == 0.0 and a["std_reward"] == 0.0


def test_gymnasium_wrapper_passes_env_checker() -> None:
    pytest.importorskip("gymnasium", reason="install the optional rl extra")
    np = pytest.importorskip("numpy", reason="install the optional rl extra")
    from gymnasium.utils.env_checker import check_env

    from vietquant.rl.gym import MarketMakingGymEnv

    env = MarketMakingGymEnv(make(episode_s=10.0))
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=9)
    assert obs.dtype == np.float64 and obs.shape == (7,)
    assert info["action_mask"].dtype == np.int8 and info["action_mask"][0] == 1
    assert env.action_space.n == env.unwrapped._environment.action_count
    again, _ = env.reset(seed=9)
    assert np.array_equal(obs, again)
    terminated = False
    while not terminated:
        obs, reward, terminated, truncated, info = env.step(env.action_space.n - 1)
        assert env.observation_space.contains(obs) and not truncated
    with pytest.raises(SimulationError):
        env.step(env.action_space.n)
    env.close()


def test_each_action_governs_the_interval_after_it_is_chosen() -> None:
    env = make(episode_s=30.0, seed=3)
    env.reset()
    tight, silent = action_index(env, 1, 1), action_index(env, None, None)
    fills = {tight: 0.0, silent: 0.0}
    for step in range(40):
        action = tight if step % 2 == 0 else silent
        _, _, terminated, _, info = env.step(action)
        fills[action] += info["fills"]
        if terminated:
            break
    assert fills[silent] == 0 and fills[tight] > 0


def test_registry_config_passes_the_env_contract_and_labels_actions() -> None:
    from vietquant.rl.core import check_env
    from vietquant.rl.registry import make

    env = make("vietquant/MarketMaking-v0", {"episode_s": 20.0, "seed": 4})
    check_env(env)
    assert env.action_names[0] == "none" and "bid-2/ask+3" in env.action_names
    assert env.action_names[-1] == "ask+5" and "bid-1" in env.action_names
    assert len(env.action_names) == env.action_space.n == env.action_count
    flow = {"market_rate": 6.0}
    check_env(make("vietquant/MarketMaking-v0", {"flow": flow, "reward": "pnl", "episode_s": 10}))


def play_rewards(env: MarketMakingEnv, action: int) -> list[tuple[float, dict]]:
    env.reset(seed=8)
    out, done = [], False
    while not done:
        _, reward, done, _, info = env.step(action)
        out.append((reward, info))
    return out


def test_pnl_reward_has_no_inventory_term() -> None:
    env = make(episode_s=30.0, reward="pnl", inventory_penalty=5.0)
    steps = play_rewards(env, action_index(env, 1, 1))
    assert any(info["inventory"] != 0 for _, info in steps)
    for reward, info in steps:
        assert info["inventory_penalty"] == 0.0 and reward == info["pnl_change"]


def test_asymmetric_reward_damps_only_inventory_gains() -> None:
    eta = 0.8
    env = make(episode_s=30.0, reward={"type": "asymmetric", "eta": eta})
    tight = action_index(env, 1, 1)
    env.reset(seed=8)
    previous_inventory = 0.0
    damped = gains = losses = 0
    for _ in range(env.n_steps):
        mid_before = env._mids[-1]
        _, reward, _, _, info = env.step(tight)
        mid_after = env._mids[-1]
        # inventory PnL is the position held at the start of the step times the mid move
        assert info["inventory_pnl"] == pytest.approx(previous_inventory * (mid_after - mid_before))
        assert info["dampening"] == pytest.approx(max(0.0, eta * info["inventory_pnl"]))
        assert reward == pytest.approx(
            info["pnl_change"] - info["dampening"] - info["inventory_penalty"]
        )
        gains += info["inventory_pnl"] > 0
        losses += info["inventory_pnl"] < 0
        damped += info["dampening"] > 0
        assert info["dampening"] == 0.0 or info["inventory_pnl"] > 0  # losses are never softened
        previous_inventory = info["inventory"]
    assert gains and losses and damped, "episode exercised no inventory gain and loss"
    full = make(episode_s=30.0, reward={"type": "asymmetric", "eta": 0.0})
    default = make(episode_s=30.0)
    assert [r for r, _ in play_rewards(full, tight)] == [r for r, _ in play_rewards(default, tight)]


def test_terminal_penalty_charges_leftover_inventory_once_at_the_end() -> None:
    tight = action_index(make(), 1, 1)
    base = play_rewards(make(episode_s=30.0), tight)
    charged = play_rewards(make(episode_s=30.0, terminal_penalty=3.0), tight)
    final_inventory = abs(base[-1][1]["inventory"])
    assert final_inventory > 0
    for (r0, _), (r1, info) in zip(base[:-1], charged[:-1], strict=True):
        assert r0 == r1 and info["terminal_penalty"] == 0.0
    expected = 3.0 * 0.01 * final_inventory
    assert charged[-1][1]["terminal_penalty"] == pytest.approx(expected)
    assert base[-1][0] - charged[-1][0] == pytest.approx(expected)


def test_from_config_rejects_invalid_values_naming_the_field() -> None:
    from vietquant.rl.registry import make as make_env

    for bad, field in (
        ({"reward": "sharpe"}, "reward"),
        ({"reward": {"type": "asymmetric"}}, "reward"),
        ({"reward": {"type": "asymmetric", "eta": 1.5}}, "eta"),
        ({"reward": 3}, "reward"),
        ({"terminal_penalty": -1}, "terminal_penalty"),
        ({"episode_s": "60"}, "episode_s"),
        ({"decision_ms": 0}, "decision_ms"),
        ({"depth": 4}, "depth"),
        ({"order_size": 20.0, "max_inventory": 10.0}, "order_size"),
        ({"seed": True}, "seed"),
        ({"flow": {"cancel_rate": 0}}, "cancel_rate"),
        ({"instrument": {"tick_size": "x"}}, "tick_size"),
        ({"nope": 1}, "nope"),
    ):
        with pytest.raises(ValueError, match=field):
            make_env("vietquant/MarketMaking-v0", bad)


def test_baseline_policies_map_onto_the_action_table() -> None:
    from vietquant.rl import book_policies

    env = make(episode_s=30.0, max_inventory=50.0)
    table = env.action_table
    fixed = book_policies.fixed_spread(env, 2)
    assert table[fixed((0.0,) * 7)] == (2, 2)
    for bad in (0, 6):
        with pytest.raises(ValueError, match="offsets"):
            book_policies.fixed_spread(env, bad)
    with pytest.raises(ValueError):
        book_policies.avellaneda_stoikov(env, gamma=0.0)

    flat = (0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    long_, short_ = (0.8, *flat[1:]), (-0.8, *flat[1:])
    for factory in (book_policies.inventory_skew, book_policies.avellaneda_stoikov):
        policy = factory(env)
        bid, ask = table[policy(flat)]
        assert bid == ask  # no inventory, no skew
        bid, ask = table[policy(long_)]
        assert bid > ask  # long: quote the ask closer so it sells first
        bid, ask = table[policy(short_)]
        assert bid < ask
    # the lab reports the same inventory-skew result the policy gives directly
    from vietquant import lab

    lab_env = MarketMakingEnv.from_config({})
    direct = run_policy(lab_env, book_policies.inventory_skew(lab_env), 2, 0)
    assert direct == lab.evaluate_market_making(episodes=2, seed=0)["inventory_skew"]
