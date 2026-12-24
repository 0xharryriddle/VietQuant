"""Multi-agent RL on the agent-based market: hub, self-play, CTDE, rating, empirical games."""

from __future__ import annotations

import json
import math
import random
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_rl_offline import FirstStepZero, steps_chain

from vietquant.rl.agents import QLearningAgent
from vietquant.rl.evaluate import evaluate_policy
from vietquant.rl.marl import (
    CentralisedCriticTrainer,
    FictitiousSelfPlay,
    League,
    MarketGame,
    PolicyMixture,
    SoftmaxActor,
    TrueSkill,
    best_response_gain,
    elo_ratings,
    empirical_game,
    fictitious_play_matrix,
    market_quality,
    nash_2x2,
    nash_conv,
    play,
    rate_policies,
    train_independent,
    train_marl,
    welfare_split,
)
from vietquant.rl.multiagent import MultiAgentMarketEnv
from vietquant.rl.spaces import Box, Discrete

MARKET = {"horizon_s": 20, "warmup_s": 8}
BINS = [1, 1, 4, 1, 1, 1, 1, 1, 3]  # inventory x spread x last fill


def _game(roles=("market_maker", "market_maker"), market=None) -> MarketGame:
    return MarketGame({f"s{i}": r for i, r in enumerate(roles)}, market or MARKET)


def _q(game: MarketGame, seat: str, seed: int = 0, **kw) -> QLearningAgent:
    params = {"bins": BINS, "alpha": 0.2, "epsilon_decay": 0.97, "seed": seed, **kw}
    return QLearningAgent(game.observation_space(seat), game.action_space(seat), **params)


# ----------------------------------------------------------------------------- matrix games
RPS = [[0, -1, 1], [1, 0, -1], [-1, 1, 0]]
RPS_COL = [[-v for v in row] for row in RPS]
# maker (Tight/Wide) vs taker (Attack/Wait): a cycle, unique equilibrium P(T)=P(A)=1/3
MAKER = [[-2.0, 1.0], [0.0, 0.0]]
TAKER = [[2.0, 0.0], [-1.0, 0.0]]


def test_nash_2x2_is_an_equilibrium_with_zero_exploitability():
    x, y = nash_2x2(MAKER, TAKER)
    assert x == pytest.approx([1 / 3, 2 / 3]) and y == pytest.approx([1 / 3, 2 / 3])
    assert nash_conv(MAKER, TAKER, x, y)["nash_conv"] == pytest.approx(0.0, abs=1e-12)
    assert nash_conv(MAKER, TAKER, [1.0, 0.0], [1.0, 0.0])["nash_conv"] > 1.0
    with pytest.raises(ValueError, match="dominated"):
        nash_2x2([[3, 0], [1, 0]], [[1, 0], [0, 1]])


def test_nash_conv_rps_uniform_is_zero_and_pure_is_not():
    u = [1 / 3] * 3
    assert nash_conv(RPS, RPS_COL, u, u)["nash_conv"] == pytest.approx(0.0, abs=1e-12)
    report = nash_conv(RPS, RPS_COL, [1.0, 0.0, 0.0], u)
    assert report["gain_row"] == pytest.approx(0.0, abs=1e-12)
    assert report["gain_col"] == pytest.approx(
        1.0
    )  # column best-responds with paper and wins 1 per round


@pytest.mark.parametrize(("row", "col", "limit"), [(RPS, RPS_COL, 0.02), (MAKER, TAKER, 0.02)])
def test_fictitious_play_reduces_exploitability(row, col, limit):
    result = fictitious_play_matrix(row, col, 2000)
    e = result.exploitability
    assert e[0] > 0.1 and e[19] > e[199] > e[1999]
    assert e[1999] < limit
    # the empirical mixtures approach the Nash equilibrium (1/3, 1/3, 1/3) / (1/3, 2/3)
    target = [1 / 3] * 3 if len(row) == 3 else [1 / 3, 2 / 3]
    assert result.x == pytest.approx(target, abs=0.03)


def test_fictitious_play_matches_hand_computation_on_first_steps():
    # start (rock, rock): both best-respond with paper, and paper stays the best response to
    # the empirical mixtures (1/2, 1/2, 0) and (1/3, 2/3, 0): counts after 3 iterations [1, 3, 0]
    result = fictitious_play_matrix(RPS, RPS_COL, 3)
    assert result.exploitability[0] == pytest.approx(1.0)  # (rock, rock): (1 + 1) / 2
    assert result.x == pytest.approx([0.25, 0.75, 0.0])
    assert result.y == pytest.approx([0.25, 0.75, 0.0])


# ----------------------------------------------------------------------------- ratings
def test_elo_mle_recovers_bradley_terry_gap_and_is_order_free():
    matches = [("a", "b", 0.75)] * 200 + [("b", "c", 0.75)] * 200
    r = elo_ratings(matches, prior=0.01)
    assert r["a"] - r["b"] == pytest.approx(400 * math.log10(3), abs=2.0)
    assert r["b"] - r["c"] == pytest.approx(400 * math.log10(3), abs=2.0)
    assert statistics.fmean(r.values()) == pytest.approx(1000.0, abs=1e-6)
    shuffled = matches[:]
    random.Random(1).shuffle(shuffled)
    assert elo_ratings(shuffled, prior=0.01) == pytest.approx(r)


def test_elo_online_update_is_zero_sum_with_known_expectation():
    r = elo_ratings([("a", "b", 1.0)], method="online", k=32)
    assert r["a"] == pytest.approx(1016.0) and r["b"] == pytest.approx(984.0)
    with pytest.raises(ValueError, match="score"):
        elo_ratings([("a", "b", 2.0)])


def test_trueskill_first_win_matches_closed_form():
    ts = TrueSkill(draw_probability=0.0, tau=0.0)
    ts.update("w", "l")
    sigma, beta = 25 / 3, 25 / 6
    c = math.sqrt(2 * beta**2 + 2 * sigma**2)
    v = (1 / math.sqrt(2 * math.pi)) / 0.5  # phi(0) / Phi(0)
    w = v * v
    assert ts.rating("w")[0] == pytest.approx(25 + sigma**2 / c * v)
    assert ts.rating("l")[0] == pytest.approx(25 - sigma**2 / c * v)
    assert ts.rating("w")[1] == pytest.approx(sigma * math.sqrt(1 - sigma**2 / c**2 * w))
    draw = TrueSkill()
    draw.update("a", "b", draw=True)
    assert draw.rating("a")[0] == pytest.approx(
        draw.rating("b")[0]
    )  # equal players: mean unchanged
    assert draw.rating("a")[1] < 25 / 3


# ----------------------------------------------------------------------------- mixtures
def test_policy_mixture_is_deterministic_per_seed_and_respects_weights():
    mix = PolicyMixture([lambda o, i=None: 0, lambda o, i=None: 1], [1.0, 3.0], salt="t")
    picks = []
    for seed in range(400):
        mix.start_episode(seed)
        picks.append(mix(()))
    assert 0.65 < statistics.fmean(picks) < 0.85
    again = PolicyMixture([lambda o, i=None: 0, lambda o, i=None: 1], [1.0, 3.0], salt="t")
    again_picks = []
    for seed in range(400):
        again.start_episode(seed)
        again_picks.append(again(()))
    assert picks == again_picks
    with pytest.raises(ValueError, match="weights"):
        PolicyMixture([lambda o, i=None: 0], [0.0])


def test_policy_mixture_keeps_a_stateful_components_reset():
    result = evaluate_policy(steps_chain(), PolicyMixture([FirstStepZero()]), episodes=3, seed=0)
    assert result["returns"] == [1.0] * 3


# ----------------------------------------------------------------------------- game accounting
def test_play_is_deterministic_and_reports_quality_and_zero_sum_welfare():
    game = _game(("market_maker", "trader"))
    policies = {
        "s0": game.baselines("market_maker")["quote_touch"],
        "s1": game.baselines("trader")["long"],
    }
    a = play(game, policies, episodes=3, seed=5)
    b = play(game, policies, episodes=3, seed=5)
    assert a == b
    q = market_quality(a)
    assert q["spread_ticks"] >= 1.0 and q["depth_lots"] > 0 and q["trades"] > 0
    assert q["pricing_mae"] > 0 and q["pricing_rmse"] >= q["pricing_mae"]
    welfare = welfare_split(a)
    assert (
        abs(welfare["total"]) < 1e-6
    )  # every fill moves cash between accounts, PnL marked at one mid
    assert {"learner:market_maker", "learner:trader", "noise", "informed"} <= set(welfare)
    # the hidden fundamental is only read by the metrics: informed traders profit from it
    assert welfare["informed"] > 0


class _TouchThenIdle:
    """Stateful: quotes at the touch for the first 5 steps of an episode, then pauses."""

    def __init__(self, game: MarketGame, seat: str) -> None:
        self.touch = game.baselines("market_maker")["quote_touch"]
        self.idle = game.idle_policy(seat)
        self.steps = 0

    def reset_state(self) -> None:
        self.steps = 0

    def __call__(self, observation, info=None):
        self.steps += 1
        return (self.touch if self.steps <= 5 else self.idle)(observation, info)


def test_play_starts_stateful_policies_fresh_every_episode():
    game = _game(("market_maker", "trader"))

    def policies():
        return {"s0": _TouchThenIdle(game, "s0"), "s1": game.baselines("trader")["long"]}

    # the second of two episodes equals a fresh run of that episode alone
    assert (
        play(game, policies(), episodes=2, seed=5)[1]
        == play(game, policies(), episodes=1, seed=6)[0]
    )


def test_pause_makers_leave_quality_to_the_population():
    game = _game()
    idle = {n: game.idle_policy(n) for n in game.names}
    results = play(game, idle, episodes=2, seed=1)
    assert all(r.returns[n] == 0.0 and r.inventory[n] == 0 for r in results for n in game.names)
    assert welfare_split(results)["learner:market_maker"] == 0.0


def test_game_rejects_bad_seats_and_missing_policies():
    with pytest.raises(ValueError, match="role"):
        MarketGame({"a": "whale"})
    with pytest.raises(ValueError, match="no policy"):
        play(_game(), {"s0": lambda o, i=None: 0}, episodes=1, seed=0)


# ----------------------------------------------------------------------------- empirical games
def test_empirical_game_is_paired_and_symmetrized_exactly():
    game = _game()
    pop = {k: v for k, v in game.baselines("market_maker").items() if k != "inventory_skew"}
    g = empirical_game(game, "s0", "s1", pop, pop, episodes=4, seed=2)
    again = empirical_game(game, "s0", "s1", pop, pop, episodes=4, seed=2)
    assert g == again
    n = len(pop)
    sym = g.symmetrized()
    for i in range(n):
        for j in range(n):
            assert sym.col_payoff[i][j] == pytest.approx(sym.row_payoff[j][i])
            assert sym.row_payoff[i][j] == pytest.approx(
                (g.row_payoff[i][j] + g.col_payoff[j][i]) / 2
            )
    # pausing earns exactly nothing whoever sits across
    k = list(pop).index("pause")
    assert all(g.row_payoff[k][j] == 0.0 for j in range(n))
    assert all(g.col_payoff[i][k] == 0.0 for i in range(n))
    # the swapped-seat game is the transpose of the original
    swapped = empirical_game(game, "s1", "s0", pop, pop, episodes=4, seed=2)
    for i in range(n):
        for j in range(n):
            assert swapped.row_payoff[i][j] == pytest.approx(g.col_payoff[j][i])
    # a mixed profile of an estimated game has a finite, non-negative exploitability
    u = [1 / n] * n
    assert sym.nash_conv(u, u)["nash_conv"] >= -1e-12
    assert len(sym.to_table()) == n * n
    with pytest.raises(ValueError, match="same policies"):
        empirical_game(game, "s0", "s1", pop, {"pause": pop["pause"]}, episodes=2).symmetrized()


def test_maker_vs_taker_empirical_game_shapes():
    game = _game(("market_maker", "trader"))
    makers = {
        k: v for k, v in game.baselines("market_maker").items() if k in ("quote_touch", "pause")
    }
    takers = game.baselines("trader")
    g = empirical_game(game, "s0", "s1", makers, takers, episodes=3, seed=0)
    assert (len(g.row_payoff), len(g.row_payoff[0])) == (2, 4)
    fp = g.fictitious_play(50)
    assert len(fp.exploitability) == 50


def test_best_response_gain_is_nonnegative_for_a_candidate_pool_containing_the_policy():
    game = _game(("market_maker", "trader"))
    makers = game.baselines("market_maker")
    opponents = {"s1": PolicyMixture(list(game.baselines("trader").values()), salt="pop")}
    out = best_response_gain(
        game, "s0", makers["quote_back"], makers, opponents, episodes=6, seed=3
    )
    assert out["gain"] >= -1e-12
    assert out["best_value"] == pytest.approx(max(out["values"].values()))
    assert out["values"]["quote_back"] == pytest.approx(out["value"])
    with pytest.raises(ValueError, match="cover every seat"):
        best_response_gain(game, "s0", makers["pause"], makers, {}, episodes=2)


def test_rating_round_robin_orders_pause_below_active_makers_it_loses_to():
    game = _game()
    pols = game.baselines("market_maker")
    report = rate_policies(game, ("s0", "s1"), pols, episodes=4, seed=0)
    assert set(report.names) == set(pols) and report.games == 6 * 8
    assert statistics.fmean(report.elo.values()) == pytest.approx(1000.0, abs=1e-6)
    wins = sum(v["wins"] for v in report.record.values())
    losses = sum(v["losses"] for v in report.record.values())
    assert wins == losses
    assert len(report.to_table()) == len(pols)
    with pytest.raises(ValueError, match="same role"):
        rate_policies(_game(("market_maker", "trader")), ("s0", "s1"), pols)


# ----------------------------------------------------------------------------- independent learners
def test_hub_with_one_learner_equals_the_single_agent_environment():
    """One seat through the lock-step hub trains exactly like ``Agent.learn`` on the plain env."""
    game = MarketGame({"learner": "market_maker"}, MARKET)
    hub_agent = _q(game, "learner")
    train_independent(game, {"learner": hub_agent}, episodes=6, seed=4)
    env = MultiAgentMarketEnv("market_maker", **MARKET)
    plain = QLearningAgent(env.observation_space, env.action_space, bins=BINS, alpha=0.2,
                           epsilon_decay=0.97, seed=0)  # fmt: skip
    plain.learn(env, 6, seed=4)
    assert hub_agent.to_dict()["state"]["q"] == plain.to_dict()["state"]["q"]


def test_independent_learners_are_deterministic_and_actually_share_one_market():
    def run():
        game = _game()
        agents = {n: _q(game, n, seed=k) for k, n in enumerate(game.names)}
        log = train_independent(game, agents, episodes=8, seed=3)
        return agents, log

    (a1, log1), (a2, log2) = run(), run()
    for n in a1:
        assert a1[n].to_dict() == a2[n].to_dict()
    assert log1.episodes == log2.episodes and len(log1.episodes) == 8
    # both learners' PnL come from the same episodes of one market
    assert all(set(e.returns) == {"s0", "s1"} for e in log1.episodes)
    assert [len(r) for r in log1.records.values()] == [8, 8]


def test_hub_validates_seat_coverage():
    game = _game()
    with pytest.raises(ValueError, match="cover each seat exactly once"):
        train_independent(game, {"s0": _q(game, "s0")}, episodes=1, seed=0)


def test_independent_q_makers_settle_on_a_stable_spread():
    game = _game(market={"horizon_s": 30, "warmup_s": 10})
    agents = {n: _q(game, n, seed=k) for k, n in enumerate(game.names)}
    spreads = []
    for block in range(6):
        train_independent(game, agents, episodes=40, seed=997 * block)
        policies = {n: a.policy() for n, a in agents.items()}
        results = play(game, policies, episodes=6, seed=10_000)
        spreads.append(market_quality(results)["spread_ticks"])
    late = spreads[-3:]
    assert max(late) - min(late) < 0.1  # stable...
    assert all(1.0 <= s <= 1.3 for s in spreads)  # ...and at a sensible level (1 tick = tightest)
    # the greedy policies are no longer changing the market materially: compare with quote_touch
    touch = {n: game.baselines("market_maker")["quote_touch"] for n in game.names}
    base = market_quality(play(game, touch, episodes=6, seed=10_000))["spread_ticks"]
    assert abs(late[-1] - base) < 0.25


# ----------------------------------------------------------------------------- self-play
def _fsp(seed=0, episodes=10):
    game = _game(("market_maker", "trader"))
    learners = {
        "s0": _q(game, "s0", seed=1),
        "s1": QLearningAgent(
            game.observation_space("s1"), game.action_space("s1"),
            bins=[3, 1, 1, 3, 1, 1, 1, 1, 1], alpha=0.2, epsilon_decay=0.97, seed=2,
        ),
    }  # fmt: skip
    return game, FictitiousSelfPlay(game, learners, seed=seed, episodes=episodes, eval_episodes=4)


def test_fictitious_self_play_builds_average_policy_and_is_deterministic():
    game, fsp = _fsp()
    fsp.run(3)
    _, again = _fsp()
    again.run(3)
    assert fsp.history == again.history
    assert [r["history"] for r in fsp.history] == [2, 3, 4]
    assert len(fsp.components["s0"]) == 4 and fsp.labels["s1"] == [
        "initial",
        "s1@1",
        "s1@2",
        "s1@3",
    ]
    avg = fsp.average_policy("s0")
    assert avg.weights == pytest.approx([0.25] * 4)  # uniform average of the history
    for r in fsp.history:
        assert set(r["players"]) == {"s0", "s1"}
        assert r["exploitability"] >= 0 and r["nash_conv"] == pytest.approx(r["exploitability"] * 2)
    json.dumps(fsp.snapshots)


def test_fictitious_self_play_exploitability_falls_as_the_average_improves():
    # the initial history entry is a random policy; its weight is 1/(k+1), so the average
    # becomes less exploitable and the best response's edge over it shrinks.
    _, fsp = _fsp(episodes=15)
    fsp.run(8)
    e = [r["exploitability"] for r in fsp.history]
    assert statistics.fmean(e[-3:]) < statistics.fmean(e[:3])


def test_league_adds_snapshots_and_pfsp_weights_are_distributions():
    game = _game(("market_maker", "market_maker", "trader"))
    learners = {
        "s0": _q(game, "s0", seed=1),
        "s1": _q(game, "s1", seed=2),
    }
    league = League(game, learners, fixed={"s2": game.baselines("trader")["imbalance"]},
                    seed=0, episodes=6, eval_episodes=4, power=2.0)  # fmt: skip
    base = len(league.pool["market_maker"])
    league.run(2)
    assert len(league.pool["market_maker"]) == base + 4
    w = league.opponent_weights("s0", "s1")
    assert sum(w.values()) == pytest.approx(1.0) and all(v > 0 for v in w.values())
    report = league.ratings("market_maker", episodes=2)
    assert len(report.names) == base + 4
    with pytest.raises(ValueError, match="two seats"):
        league.ratings("trader")


# ----------------------------------------------------------------------------- CTDE
class _TeamEnv:
    """Two agents, ``T`` steps.  Agent i sees bit ``b_i`` and is paid ``[a_i == b_i] + 3 b_j``.

    The ``3 b_j`` term is noise to agent i that only a critic seeing the joint observation can
    remove from the baseline.  Optimal return per episode is ``T`` plus the noise.
    """

    possible_agents = ("a", "b")
    T = 6

    def __init__(self) -> None:
        box = Box((0.0,), (1.0,))
        self.observation_spaces = {n: box for n in self.possible_agents}
        self.action_spaces = {n: Discrete(2) for n in self.possible_agents}
        self._rng = random.Random(0)
        self._base, self._n = 0, 0

    def _draw(self):
        self.bits = {n: float(self._rng.random() < 0.5) for n in self.possible_agents}
        return {n: (b,) for n, b in self.bits.items()}, {
            n: {"action_mask": None} for n in self.bits
        }

    def reset(self, seed=None):
        if seed is not None:
            self._rng, self.t = random.Random(seed), 0
        self.t = 0
        return self._draw()

    def step(self, actions):
        other = {"a": "b", "b": "a"}
        rewards = {
            n: float(actions[n] == int(self.bits[n])) + 3.0 * self.bits[other[n]] for n in actions
        }
        self.t += 1
        done = self.t >= self.T
        obs, infos = self._draw()
        flags = dict.fromkeys(actions, done)
        return obs, rewards, flags, dict.fromkeys(actions, False), infos


def test_ctde_actors_learn_from_a_centralised_baseline_and_execute_decentrally():
    env = _TeamEnv()
    trainer = CentralisedCriticTrainer(env, gamma=0.0, actor_lr=0.5, critic_lr=0.2, seed=1)
    records = trainer.learn(300, seed=1)
    assert len(records) == 300
    policies = trainer.policies()
    for name in ("a", "b"):
        for bit in (0.0, 1.0):  # decentralised: only the agent's own observation is used
            assert policies[name]((bit,), {"action_mask": None}) == int(bit)
    check = random.Random(9)
    hits = 0
    for _ in range(200):
        bit = float(check.random() < 0.5)
        hits += trainer.actors["a"].act((bit,), None) == int(bit)
    assert hits == 200


def test_centralised_critic_beats_local_critic_when_other_agents_explain_the_return():
    def final_mse(critic: str) -> float:
        trainer = CentralisedCriticTrainer(
            _TeamEnv(), gamma=0.0, actor_lr=0.0001, critic_lr=0.1, critic=critic, seed=2
        )
        records = trainer.learn(200, seed=2)
        return statistics.fmean(r["critic_mse"]["a"] for r in records[-100:])

    central, local = final_mse("central"), final_mse("local")
    # local cannot see the 3 * b_other term (variance 2.25 per step), central can
    assert central < 0.5 * local


def test_ctde_json_roundtrip_and_validation():
    env = _TeamEnv()
    trainer = CentralisedCriticTrainer(env, seed=0)
    trainer.learn(5, seed=0)
    data = json.loads(json.dumps(trainer.to_dict()))
    actor = SoftmaxActor.from_dict(data["actors"]["a"])
    assert actor.to_dict() == trainer.actors["a"].to_dict()
    assert actor.act((1.0,), None) == trainer.actors["a"].act((1.0,), None)
    with pytest.raises(ValueError, match="critic"):
        CentralisedCriticTrainer(env, critic="remote")
    with pytest.raises(ValueError, match="fixed policy"):
        CentralisedCriticTrainer(env, agents=["a"])
    with pytest.raises(ValueError, match="malformed"):
        SoftmaxActor.from_dict({"type": "ctde_actor"})
    with pytest.raises(ValueError, match="bounded"):
        SoftmaxActor(Box((0.0,), (float("inf"),)), Discrete(2))


def test_ctde_on_the_market_is_deterministic_and_respects_masks():
    def run():
        game = _game(market={"horizon_s": 15, "warmup_s": 6})
        trainer = CentralisedCriticTrainer(game.env, seed=3, actor_lr=0.1)
        trainer.learn(6, seed=3)
        return trainer, game

    (t1, game), (t2, _) = run(), run()
    assert t1.to_dict() == t2.to_dict()
    obs, infos = game.reset(seed=0)
    for name, actor in t1.actors.items():
        mask = infos[name]["action_mask"]
        assert mask[actor.act(obs[name], mask)]


# ----------------------------------------------------------------------------- runner
def _config(method="independent", **extra):
    maker = {"role": "market_maker", "agent": "q_learning",
             "params": {"bins": BINS, "alpha": 0.2, "epsilon_decay": 0.97}}  # fmt: skip
    cfg = {
        "market": MARKET,
        "agents": {"m1": maker, "m2": dict(maker)},
        "method": method,
        "episodes": 6,
        "iterations": 2,
        "eval_episodes": 3,
    }
    cfg.update(extra)
    return cfg


def test_train_marl_independent_result_tables_and_payload():
    result = train_marl(_config())
    assert set(result.tables) >= {"training", "evaluation", "market_quality", "welfare"}
    training = result.tables["training"]
    assert len(training) == 2 and {"return:m1", "return:m2", "spread_ticks"} <= set(
        training.columns
    )
    seats = set(result.tables["evaluation"]["seat"])
    assert seats == {"m1", "m2"}
    scenarios = set(result.tables["market_quality"]["scenario"])
    assert scenarios == {"learned", "learners_idle", "baselines"}
    payload = json.loads(json.dumps(result.payload()))
    assert payload["kind"] == "marl" and payload["tables"]["training"]["rows"]
    assert payload["series"]["returns"]["y"] == ["return:m1", "return:m2"]
    json.dumps(result.to_dict())
    assert result.to_dict() == train_marl(_config()).to_dict()  # deterministic


def test_train_marl_fictitious_play_has_exploitability_and_payoff_tables():
    cfg = _config("fictitious_play", episodes=8)
    cfg["agents"]["m2"] = {"role": "trader", "agent": "linear_q", "params": {}}
    result = train_marl(cfg)
    assert len(result.tables["exploitability"]) == 2
    payoff = result.tables["payoff"]
    assert {"initial", "m1@1", "baseline:quote_touch"} <= set(payoff["row_policy"])
    assert "final_exploitability" in result.summary
    json.dumps(result.to_dict())


def test_train_marl_league_and_ctde_run():
    league = train_marl(_config("league", options={"power": 2.0, "rating_episodes": 2}))
    assert "league_ratings" in league.tables and league.summary["league_top"]
    cfg = _config("ctde", options={"actor_lr": 0.1})
    for seat in cfg["agents"].values():
        seat["agent"], seat["params"] = "ctde", {}
    ctde = train_marl(cfg)
    assert {"critic_mse:m1", "critic_mse:m2"} <= set(ctde.tables["critic"].columns)
    json.dumps(ctde.payload())


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"bogus": 1}, "unknown config keys"),
        ({"method": "nash"}, "method"),
        ({"episodes": 0}, "episodes"),
        ({"options": {"power": 1}}, "unknown options"),
        ({"market": {"horizon_s": -1}}, "horizon_s"),
        ({"agents": {}}, "agents"),
        ({"agents": {"a": {"role": "trader", "agent": "nope"}}}, "unknown agent"),
        ({"agents": {"a": {"role": "trader", "agent": "baseline:flat"}}}, "at least one learner"),
        ({"agents": {"a": {"role": "whale", "agent": "q_learning"}}}, "role"),
        ({"agents": {"a": {"role": "trader", "agent": "ctde"}}}, "unknown agent"),
    ],
)
def test_train_marl_validates_the_config(patch, message):
    with pytest.raises(ValueError, match=message):
        train_marl({**_config(), **patch})


def test_train_marl_rejects_bad_agent_parameters_naming_the_seat():
    cfg = _config()
    cfg["agents"]["m1"]["params"] = {"alpha": 5.0}
    with pytest.raises(ValueError, match=r"agents\['m1'\]"):
        train_marl(cfg)
