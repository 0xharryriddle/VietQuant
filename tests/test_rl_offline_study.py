"""The offline study runner: config validation, contract shape, exact-value agreement."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from test_rl_offline import GAMMA, chain

from vietquant.lab import LabConfigError
from vietquant.rl.agents import agent_names
from vietquant.rl.offline import FiniteMDP, TransitionDataset
from vietquant.rl.offline_study import OfflineStudy, run_offline_study

HORIZON = 12
EPSILON = 0.6
EXAMPLE = Path(__file__).parent.parent / "examples" / "rl" / "offline.json"


def factory():
    return chain(HORIZON)


def config(**over):
    base = {
        "title": "chain study",
        "seed": 3,
        "behaviour": {"policy": "optimal", "epsilon": EPSILON},
        "dataset": {"episodes": 400},
        "agents": [
            {"name": "fitted_q", "params": {"iterations": 25}},
            {"name": "cql", "label": "cql_a", "params": {"iterations": 10}},
            {"name": "behaviour_cloning", "label": "bc"},
        ],
        "evaluate": {
            "methods": ["wis", "pdis", "dr", "fqe"],
            "gamma": GAMMA,
            "n_boot": 40,
            "online_episodes": 300,
        },
    }
    base.update(over)
    return base


@pytest.fixture(scope="module")
def study() -> OfflineStudy:
    return run_offline_study(config(), env_factory=factory)


def greedy_matrix(agent, env):
    out = []
    for s in range(env.n_states):
        row = [0.0] * env.n_actions
        row[agent.act((float(s),))] = 1.0
        out.append(row)
    return out


def estimates(study: OfflineStudy) -> dict[tuple[str, str], dict]:
    return {(r["policy"], r["method"]): r for r in study.tables["estimates"].rows()}


# ------------------------------------------------------------------------- contract shape
def test_tables_and_summary_follow_the_contract(study):
    s = study.summary
    json.dumps(s)  # JSON-safe
    assert s["title"] == "chain study" and s["seed"] == 3
    assert s["env_id"] == "vietquant/FiniteMDP-v0"
    assert s["behaviour"] == {"policy": "optimal", "epsilon": EPSILON}
    assert s["policies"] == ["behaviour", "fitted_q", "cql_a", "bc"]
    assert s["methods"] == ["wis", "pdis", "dr", "fqe"] and s["gamma"] == GAMMA
    assert s["dataset"]["episodes"] == 400 and s["dataset"]["n_actions"] == 3
    assert s["dataset"]["transitions"] == len(study.dataset)
    assert s["best_online"] in s["policies"]
    assert isinstance(s["ope_ranking_agrees"], bool)
    assert any("Simulation study" in w for w in s["warnings"])

    est = study.tables["estimates"]
    assert list(est.columns) == [
        "policy",
        "method",
        "estimate",
        "ci_low",
        "ci_high",
        "ess_fraction",
        "n_episodes",
    ]
    rows = estimates(study)
    assert {(p, m) for p, m in rows if p == "behaviour"} == {
        ("behaviour", "behaviour"),
        ("behaviour", "online"),
    }
    for label in ("fitted_q", "cql_a", "bc"):
        assert {m for p, m in rows if p == label} == {"wis", "pdis", "dr", "fqe", "online"}
    assert rows[("bc", "online")]["n_episodes"] == 300
    assert rows[("bc", "dr")]["n_episodes"] == 400
    assert rows[("bc", "fqe")]["ess_fraction"] is None

    ds = study.tables["dataset"]
    assert list(ds.columns) == ["episode", "return", "steps"] and len(ds) == 400
    fit = study.tables["fit"]
    assert list(fit.columns[:2]) == ["agent", "iteration"]
    assert {"td_loss", "cql_penalty", "mean_q"} <= set(fit.columns)
    cql = [r for r in fit.rows() if r["agent"] == "cql_a"]
    assert len(cql) == 10 and all(r["td_loss"] is not None for r in cql)
    assert all(r["cql_penalty"] is None for r in fit.rows() if r["agent"] == "fitted_q")
    assert set(study.agents) == {"fitted_q", "cql_a", "bc"}


def covers(row, exact, slack=1.5):
    """``exact`` lies in the bootstrap interval widened by ``slack`` (a 95% CI misses 1 in 20)."""
    mid, half = (row["ci_low"] + row["ci_high"]) / 2, (row["ci_high"] - row["ci_low"]) / 2
    return abs(mid - exact) <= slack * half


def test_ope_covers_exact_values_and_online_matches(study):
    env = factory()
    rows = estimates(study)
    exact_behaviour = env.policy_value(
        [
            [EPSILON / 3 + ((1 - EPSILON) if a == 0 else 0.0) for a in range(3)]
            for _ in range(env.n_states)
        ],
        GAMMA,
        horizon=HORIZON,
    )
    row = rows[("behaviour", "online")]
    assert covers(row, exact_behaviour)
    row = rows[("behaviour", "behaviour")]
    assert covers(row, exact_behaviour)
    for label, agent in study.agents.items():
        exact = env.policy_value(greedy_matrix(agent, env), GAMMA, horizon=HORIZON)
        online = rows[(label, "online")]
        assert covers(online, exact), label
        for method in ("wis", "pdis", "dr"):
            r = rows[(label, method)]
            assert covers(r, exact), (label, method)
        # the learned policies beat the exact value of always trapping
        assert exact > -5.0 * 12


def test_study_is_deterministic_for_a_seed():
    a = run_offline_study(config(), env_factory=factory)
    b = run_offline_study(config(), env_factory=factory)
    assert a.tables["estimates"].to_dict() == b.tables["estimates"].to_dict()  # deterministic
    assert a.summary == b.summary


def test_low_ess_and_ranking_warnings():
    cfg = config(
        behaviour={"policy": "random"},
        dataset={"episodes": 30},
        evaluate={"methods": ["is", "dr"], "gamma": GAMMA, "n_boot": 10, "online_episodes": 10},
    )
    study = run_offline_study(cfg, env_factory=factory)
    assert study.summary["behaviour"] == {"policy": "random", "epsilon": 1.0}
    assert any("effective sample size" in w for w in study.summary["warnings"])


def test_summary_reports_the_fqe_horizon():
    cfg = config(
        evaluate={"methods": ["dr"], "gamma": 1.0, "n_boot": 10, "online_episodes": 10},
        agents=[{"name": "behaviour_cloning"}],
    )
    # episodes that have not reached the terminal state after 3 steps are cut
    assert run_offline_study(cfg, env_factory=lambda: chain(3)).summary["fqe_horizon"] == 3
    # within 500 steps every episode ends in the terminal state: stationary fit
    assert run_offline_study(cfg, env_factory=lambda: chain(500)).summary["fqe_horizon"] is None


def test_behaviour_row_respects_action_masks():
    # action 0 is masked in state 1; the behaviour row's placeholder target must stay legal
    class Masked(FiniteMDP):
        def action_mask(self):
            return (False, True) if self._state == 1 else None

    moves = [[[(1.0, 1, 0.0)], [(1.0, 2, 1.0)]], [[(1.0, 2, 0.0)], [(1.0, 2, 0.5)]]]
    cfg = config(
        behaviour={"policy": "random"},
        dataset={"episodes": 40},
        agents=[{"name": "fitted_q", "params": {"iterations": 5}}],
        evaluate={"methods": ["wis", "dr"], "gamma": GAMMA, "n_boot": 10, "online_episodes": 10},
    )
    study = run_offline_study(
        cfg,
        env_factory=lambda: Masked(
            [*moves, [[(1.0, 2, 0.0)], [(1.0, 2, 0.0)]]], terminal={2}, start=[1.0, 0, 0]
        ),
    )
    behaviour = estimates(study)[("behaviour", "behaviour")]
    returns = study.dataset.returns(GAMMA)
    assert behaviour["estimate"] == pytest.approx(sum(returns) / len(returns))


# ------------------------------------------------------------------------- dataset files
def test_save_and_load_round_trip(tmp_path):
    cfg = config(
        dataset={"episodes": 40, "save": "logs/chain.jsonl"},
        agents=[{"name": "behaviour_cloning"}],
        evaluate={"methods": ["wis"], "gamma": GAMMA, "n_boot": 10, "online_episodes": 10},
    )
    (tmp_path / "logs").mkdir()
    first = run_offline_study(cfg, tmp_path, env_factory=factory)
    saved = tmp_path / "logs" / "chain.jsonl"
    assert saved.exists()
    loaded = TransitionDataset.load(saved)
    assert len(loaded) == len(first.dataset) and loaded.actions == first.dataset.actions
    assert loaded.behaviour_probs == first.dataset.behaviour_probs

    cfg2 = copy.deepcopy(cfg)
    del cfg2["behaviour"]
    cfg2["dataset"] = {"file": "logs/chain.jsonl"}
    second = run_offline_study(cfg2, tmp_path, env_factory=factory)
    assert second.summary["behaviour"] == {"policy": "dataset", "epsilon": None}
    assert second.summary["dataset"] == first.summary["dataset"]
    assert ("behaviour", "online") not in estimates(second)
    est1, est2 = estimates(first), estimates(second)
    assert (
        est1[("behaviour", "behaviour")]["estimate"] == est2[("behaviour", "behaviour")]["estimate"]
    )


def test_dataset_must_match_the_environment(tmp_path):
    first = run_offline_study(
        config(
            dataset={"episodes": 20, "save": "d.jsonl"},
            agents=[{"name": "behaviour_cloning"}],
            evaluate={"methods": ["wis"], "gamma": GAMMA, "n_boot": 10, "online_episodes": 10},
        ),
        tmp_path,
        env_factory=factory,
    )
    assert first.dataset.n_actions == 3
    cfg = {
        "env": {"id": "vietquant/OrderRouting-v0"},
        "dataset": {"file": "d.jsonl"},
        "agents": [{"name": "behaviour_cloning"}],
    }
    with pytest.raises(LabConfigError, match="dataset:"):
        run_offline_study(cfg, tmp_path)


# ------------------------------------------------------------------------- validation
@pytest.mark.parametrize(
    ("patch", "field"),
    [
        ({"agents": []}, "agents"),
        ({"agents": [{"name": "ppo"}]}, r"agents\[0\]\.name"),
        ({"agents": [{"name": "cql"}, {"name": "cql"}]}, r"agents\[1\]\.label"),
        ({"agents": [{"name": "cql", "label": "behaviour"}]}, r"agents\[0\]\.label"),
        ({"agents": [{"name": "cql", "params": 3}]}, r"agents\[0\]\.params"),
        ({"agents": [{"name": "cql", "params": {"bogus": 1}}]}, r"agents\[0\]"),
        ({"dataset": {}}, "dataset"),
        ({"dataset": {"episodes": 10, "file": "x.jsonl"}}, "dataset"),
        ({"dataset": {"episodes": 1}}, "dataset.episodes"),
        ({"behaviour": {"policy": "random", "epsilon": 0.2}}, "behaviour.epsilon"),
        ({"behaviour": {"policy": "optimal", "epsilon": 2}}, "behaviour.epsilon"),
        ({"behaviour": {"policy": "nope"}}, "behaviour.policy"),
        ({"behaviour": None}, "behaviour"),
        ({"evaluate": {"methods": ["bogus"]}}, "evaluate.methods"),
        ({"evaluate": {"methods": ["behaviour"]}}, "evaluate.methods"),
        ({"evaluate": {"gamma": 2}}, "evaluate.gamma"),
        ({"evaluate": {"n_boot": 3}}, "evaluate.n_boot"),
        ({"evaluate": {"online_episodes": 1}}, "evaluate.online_episodes"),
        ({"seed": -1}, "seed"),
        ({"bogus": 1}, "bogus"),
    ],
)
def test_config_errors_name_the_field(patch, field):
    cfg = config(**patch)
    if patch.get("behaviour", 0) is None:
        del cfg["behaviour"]
    with pytest.raises(ValueError, match=field):
        run_offline_study(cfg, env_factory=factory)


def test_env_selection_errors():
    with pytest.raises(LabConfigError, match="env"):
        run_offline_study(config())  # neither env nor factory
    with pytest.raises(LabConfigError, match="env must be omitted"):
        run_offline_study(config(env={"id": "vietquant/OrderRouting-v0"}), env_factory=factory)
    with pytest.raises(LabConfigError, match=r"env\.id"):
        run_offline_study(config(env={"id": "nope"}))
    with pytest.raises(LabConfigError, match="config must be an object"):
        run_offline_study([])  # type: ignore[arg-type]


def test_continuous_action_envs_are_rejected():
    cfg = config(behaviour={"policy": "random"}, env={"id": "vietquant/Hedging-v0"})
    with pytest.raises(LabConfigError, match="discrete"):
        run_offline_study(cfg)


# ------------------------------------------------------------------------- torch + example
def test_torch_agent_path():
    cfg = config(
        agents=[{"name": "torch:cql", "params": {"steps": 20, "hidden": [8]}}],
        evaluate={"methods": ["wis"], "gamma": GAMMA, "n_boot": 10, "online_episodes": 10},
    )
    if "torch:cql" not in agent_names():
        with pytest.raises(LabConfigError, match=r"agents\[0\].*\[drl\]"):
            run_offline_study(cfg, env_factory=factory)
        return
    study = run_offline_study(cfg, env_factory=factory)
    assert ("torch:cql", "online") in estimates(study)


def test_example_config_runs():
    study = run_offline_study(json.loads(EXAMPLE.read_text()), EXAMPLE.parent)
    assert study.summary["env_id"] == "vietquant/OrderRouting-v0"
    assert study.summary["policies"] == ["behaviour", "fitted_q", "cql", "bc"]
    assert len(study.tables["estimates"]) > 10


# ------------------------------------------------------------------------- zero weights
SELECTION = {
    "seed": 1,
    "env": {"id": "vietquant/StrategySelection-v0", "config": {"episode_length": 20}},
    "split": {"train_end": "2021-01-01T00:00:00Z", "test_start": "2021-01-02T00:00:00Z"},
    "behaviour": {"policy": "trailing_best", "epsilon": 0.5},
    "dataset": {"episodes": 40},
    "agents": [{"name": "behaviour_cloning", "label": "bc"}],
    "evaluate": {
        "methods": ["is", "wis", "pdis", "wpdis", "dr"],
        "gamma": 0.95,
        "n_boot": 10,
        "online_episodes": 10,
    },
}


def test_zero_weight_estimates_are_omitted_with_a_warning():
    study = run_offline_study(SELECTION)
    rows = estimates(study)
    assert ("bc", "online") in rows
    # a deterministic target never follows a 20-step log: nothing importance-weighted is defined
    for method in ("is", "wis", "pdis", "wpdis", "dr"):
        assert ("bc", method) not in rows, method
        assert any(w.startswith(f"bc/{method}:") for w in study.summary["warnings"]), method
    assert any("no logged trajectory has non-zero weight" in w for w in study.summary["warnings"])
    # low but non-zero ESS rows stay (see test_low_ess_and_ranking_warnings)


# ------------------------------------------------------------------------- fixed-data envs
def test_fixed_data_env_collects_before_and_evaluates_after_the_split():
    study = run_offline_study(SELECTION)
    assert study.summary["split"] == {
        "train_end": "2021-01-01T00:00:00+00:00",
        "test_start": "2021-01-02T00:00:00+00:00",
    }
    assert any("out-of-period" in w for w in study.summary["warnings"])
    assert study.summary["dataset"]["episodes"] == 40
    assert ("behaviour", "online") in estimates(study)


def test_fixed_data_env_requires_split():
    cfg = {k: v for k, v in SELECTION.items() if k != "split"}
    with pytest.raises(LabConfigError, match="split"):
        run_offline_study(cfg)


def test_split_is_rejected_for_envs_that_redraw_paths():
    cfg = config(split=SELECTION["split"])
    with pytest.raises(LabConfigError, match="split"):
        run_offline_study(cfg, env_factory=factory)


def test_split_validation():
    bad = {
        **SELECTION,
        "split": {"train_end": "2021-01-01T00:00:00Z", "test_start": "2020-01-01T00:00:00Z"},
    }
    with pytest.raises(LabConfigError, match=r"split\.test_start"):
        run_offline_study(bad)
    with pytest.raises(LabConfigError, match=r"split\.train_end"):
        run_offline_study({**SELECTION, "split": {"train_end": "2021-01-01"}})
    with pytest.raises(LabConfigError, match="split"):
        run_offline_study({**SELECTION, "split": {"train_end": "2020-03-01T00:00:00Z"}})
