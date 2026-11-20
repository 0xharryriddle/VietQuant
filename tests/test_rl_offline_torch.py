"""Deep offline agents (``[drl]``): learn the finite MDP, stay conservative, round-trip."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parent))
from test_rl_offline import COVER, GAMMA, POOR, behaviour_value, chain, value  # noqa: E402

from vietquant.rl.agents import Agent  # noqa: E402
from vietquant.rl.offline import collect  # noqa: E402
from vietquant.rl.offline_torch import (  # noqa: E402
    DeepBCAgent,
    DeepBCQAgent,
    DeepCQLAgent,
    DeepFQIAgent,
    IQLAgent,
)

ENV = chain()
KW = {"hidden": (32, 32), "gamma": GAMMA, "lr": 3e-3, "batch_size": 128, "seed": 0}


def make(cls, **extra):
    return cls(ENV.observation_space, ENV.action_space, **{**KW, **extra})


def test_deep_fqi_cql_and_iql_improve_on_the_behaviour():
    data = collect(ENV, COVER, 300, seed=1)
    behave = behaviour_value(ENV, COVER)
    optimum = ENV.policy_value([[1.0, 0.0, 0.0]] * 4, GAMMA, horizon=ENV.horizon)
    for cls, extra in (
        (DeepFQIAgent, {"steps": 1500}),
        (DeepCQLAgent, {"steps": 1500, "alpha": 0.5}),
        (IQLAgent, {"steps": 1500}),
    ):
        agent = make(cls, **extra)
        records = agent.fit(data)
        assert records and all(isinstance(v, float) for k, v in records[-1].items() if k != "step")
        assert value(ENV, agent) > behave + 0.8 * (optimum - behave), cls.__name__


def test_deep_cql_is_more_conservative_than_deep_fqi_on_unseen_actions():
    data = collect(ENV, POOR, 300, seed=1)
    q_star = ENV.optimal_q(GAMMA)
    fqi, cql = make(DeepFQIAgent, steps=1500), make(DeepCQLAgent, steps=1500, alpha=1.0)
    fqi.fit(data)
    cql.fit(data)
    # trap (action 2) is never logged in states 1 and 2
    over = lambda a: sum(a.q_values((float(s),))[2] - q_star[s][2] for s in (1, 2)) / 2  # noqa: E731
    assert over(cql) < over(fqi) - 2.0
    assert cql.act((1.0,)) == 0 and cql.act((2.0,)) == 0


def test_bc_and_bcq_agents():
    data = collect(ENV, POOR, 300, seed=1)
    bc = make(DeepBCAgent, steps=600)
    bc.fit(data)
    assert sum(bc.probs((1.0,))) == pytest.approx(1.0)
    assert bc.probs((1.0,))[2] < 0.1
    bcq = make(DeepBCQAgent, steps=1500, threshold=0.3)
    bcq.fit(data)
    assert [bcq.act((float(s),)) for s in (1, 2)] == [0, 0]
    with pytest.raises(ValueError, match="no Q network"):
        bc.q_values((0.0,))


def test_deterministic_training_and_json_round_trip():
    data = collect(ENV, COVER, 60, seed=1)
    for cls in (DeepFQIAgent, DeepCQLAgent, IQLAgent, DeepBCAgent, DeepBCQAgent):
        a, b = make(cls, steps=30), make(cls, steps=30)
        a.fit(data)
        b.fit(data)
        assert a.to_dict() == b.to_dict(), cls.__name__
        clone = Agent.from_dict(json.loads(json.dumps(a.to_dict())))
        assert type(clone) is cls
        for s in range(4):
            assert clone._scores((float(s),)) == a._scores((float(s),))


def test_learn_and_validation():
    agent = make(DeepFQIAgent, steps=100)
    records = agent.learn(ENV, 20, seed=2)
    assert len(records) == 20 and agent.episodes_done == 20
    with pytest.raises(ValueError, match="expectile"):
        make(IQLAgent, expectile=1.0)
    with pytest.raises(ValueError, match="n_actions"):
        DeepFQIAgent(ENV.observation_space, ENV.action_space.__class__(5)).fit(
            collect(ENV, COVER, 3, seed=0)
        )
