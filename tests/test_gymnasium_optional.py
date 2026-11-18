"""Gymnasium integration checks run only when the optional RL extra is installed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_gymnasium_adapter_scalar_and_vector() -> None:
    gym = pytest.importorskip("gymnasium", reason="install the optional rl extra")
    np = pytest.importorskip("numpy", reason="install the optional rl extra")
    from gymnasium.utils.env_checker import check_env

    from vietquant.rl.gym import QuoteGymEnv

    root = Path(__file__).resolve().parents[1]
    scenario = json.loads((root / "examples/synthetic_episode.json").read_text())
    config = {key: value for key, value in scenario.items() if key != "actions"}
    env = QuoteGymEnv(config)
    check_env(env, skip_render_check=True)
    observation, info = env.reset(seed=7)
    assert observation.tolist() == [100.0, 1000.0, 0.0]
    assert info["action_mask"].tolist() == [1, 1, 0]
    observation, reward, terminated, truncated, info = env.step(1)
    assert observation.tolist() == [110.0, 799.0, 2.0]
    assert reward == 19.0 and info["economic_pnl"] == "19"
    assert not terminated and not truncated
    observation, reward, terminated, truncated, info = env.step(2)
    assert observation.tolist() == [120.0, 1018.0, 0.0]
    assert reward == -1.0 and info["economic_pnl"] == "18"
    assert terminated and not truncated
    env.reset()
    invalid = env.step(2)
    assert invalid[-1]["action_accepted"] is False
    assert invalid[-1]["effective_action"] == "hold"
    assert invalid[1] == 0.0
    env.close()

    short = dict(config, max_steps=1)
    vector = gym.vector.SyncVectorEnv(
        [lambda: QuoteGymEnv(short)], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP
    )
    vector.reset(seed=11)
    observation, rewards, terminated, truncated, info = vector.step(np.asarray([1]))
    assert terminated.tolist() == [False] and truncated.tolist() == [True]
    assert rewards.tolist() == [19.0]
    assert observation[0].tolist() == [100.0, 1000.0, 0.0]
    assert info["final_obs"][0].tolist() == [110.0, 799.0, 2.0]
    vector.close()
    modified = dict(config, quotes=[dict(quote) for quote in config["quotes"]])
    modified["quotes"][-1]["price"] = "999"
    original_env, changed_env = QuoteGymEnv(config), QuoteGymEnv(modified)
    original_obs, original_info = original_env.reset(seed=123)
    changed_obs, changed_info = changed_env.reset(seed=123)
    assert np.array_equal(original_obs, changed_obs)
    assert np.array_equal(original_info["action_mask"], changed_info["action_mask"])
    first, altered = original_env.step(1), changed_env.step(1)
    assert np.array_equal(first[0], altered[0])
    assert first[1:4] == altered[1:4]
    assert first[4]["economic_pnl"] == altered[4]["economic_pnl"]
    assert np.array_equal(first[4]["action_mask"], altered[4]["action_mask"])
    original_env.close()
    changed_env.close()


def test_tabular_train_eval_is_repeatable_and_rejects_overlap() -> None:
    pytest.importorskip("gymnasium", reason="install the optional rl extra")
    from vietquant.rl.tabular_q import train_evaluate

    root = Path(__file__).resolve().parents[1]
    scenario = json.loads((root / "examples/synthetic_training.json").read_text())
    kwargs = {
        key: value for key, value in scenario.items() if key not in {"train", "validation", "test"}
    }
    result = train_evaluate(scenario["train"], scenario["test"], **kwargs)
    assert result == train_evaluate(scenario["train"], scenario["test"], **kwargs)
    assert result["config"]["instrument"] == scenario["train"]["instrument"]
    assert result["config"]["currency"] == scenario["train"]["currency"]
    assert result["config"]["quantity"] == scenario["train"]["quantity"]
    assert result["config"]["initial_cash"] == scenario["train"]["initial_cash"]
    assert result["config"]["fee_per_fill"] == scenario["train"]["fee"]
    assert result["evaluation"]["terminated"] is True
    assert len(result["evaluation"]["actions"]) == 2
    with pytest.raises(ValueError, match="strictly after"):
        train_evaluate(scenario["train"], scenario["train"], **kwargs)
    scenario["test"]["currency"] = "OTHER"
    with pytest.raises(ValueError, match="same instrument"):
        train_evaluate(scenario["train"], scenario["test"], **kwargs)


def test_training_compares_decimal_assumptions_by_value(tmp_path: Path) -> None:
    pytest.importorskip("gymnasium", reason="install the optional rl extra")
    import subprocess
    import sys
    from copy import deepcopy
    from decimal import Decimal

    from vietquant.rl.tabular_q import train_evaluate

    root = Path(__file__).resolve().parents[1]
    scenario = json.loads((root / "examples/synthetic_training.json").read_text())
    train, validation, test = (scenario[key] for key in ("train", "validation", "test"))
    expected = train_evaluate(train, test, validation_config=validation, episodes=2)
    validation.update(quantity="2.0", fee="1.00", initial_cash="1000.00", slippage="0.0")
    test.update(quantity="2.000", fee="1.0", initial_cash="1e3", slippage="0.00")
    actual = train_evaluate(train, test, validation_config=validation, episodes=2)
    assert actual["selection"]["selected_episode"] == expected["selection"]["selected_episode"]
    assert actual["evaluation"]["actions"] == expected["evaluation"]["actions"]
    assert Decimal(actual["evaluation"]["economic_pnl_exact"]) == Decimal(
        expected["evaluation"]["economic_pnl_exact"]
    )
    assert actual["config"]["initial_cash"] == "1000"
    for field, unequal in (("quantity", "3"), ("fee", "2"), ("initial_cash", "999")):
        for name in ("validation", "test"):
            changed = deepcopy(scenario)
            changed[name][field] = unequal
            with pytest.raises(ValueError, match="same instrument and assumptions"):
                train_evaluate(
                    changed["train"],
                    changed["test"],
                    validation_config=changed["validation"],
                    episodes=2,
                )
    for invalid in ("NaN", "Infinity", "-1", "0", 2, "2 ", "2.00000000000000000000"):
        changed = deepcopy(scenario)
        changed["test"]["quantity"] = invalid
        with pytest.raises(ValueError):
            train_evaluate(
                changed["train"],
                changed["test"],
                validation_config=changed["validation"],
                episodes=2,
            )
    scenario["episodes"] = 2
    config_file = tmp_path / "training.json"
    config_file.write_text(json.dumps(scenario))
    cli = subprocess.run(
        [sys.executable, "-m", "vietquant", "train-q", str(config_file)],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    report = json.loads(cli.stdout)
    assert report["evaluation"]["actions"] == actual["evaluation"]["actions"]


def test_validation_selection_is_frozen_before_test() -> None:
    pytest.importorskip("gymnasium", reason="install the optional rl extra")
    from copy import deepcopy

    from vietquant.rl.tabular_q import train_evaluate

    root = Path(__file__).resolve().parents[1]
    scenario = json.loads((root / "examples/synthetic_training.json").read_text())
    train, validation, test = (scenario[key] for key in ("train", "validation", "test"))
    options = {
        "validation_config": validation,
        "episodes": scenario["episodes"],
        "seed": scenario["seed"],
    }
    result = train_evaluate(train, test, **options)
    assert result["selection"]["selected_episode"] == 7
    assert result["selection"]["validation_pnl_exact"] == "5"
    assert result["evaluation"]["actions"] == [0, 1]

    changed_test = deepcopy(test)
    changed_test["quotes"][-1]["price"] = "50"
    changed_result = train_evaluate(train, changed_test, **options)
    assert changed_result["selection"] == result["selection"]
    assert changed_result["training_last"] == result["training_last"]
    assert (
        changed_result["evaluation"]["economic_pnl_exact"]
        != result["evaluation"]["economic_pnl_exact"]
    )

    falling = deepcopy(validation)
    falling["quotes"][1]["price"] = "105"
    falling["quotes"][2]["price"] = "100"
    selected = train_evaluate(train, test, **dict(options, validation_config=falling))
    assert selected["selection"]["selected_episode"] == 1
    assert selected["evaluation"]["actions"] == [0, 0]
    with pytest.raises(ValueError, match="strictly after"):
        train_evaluate(train, test, **dict(options, validation_config=train))
    incompatible = deepcopy(validation)
    incompatible["currency"] = "OTHER"
    with pytest.raises(ValueError, match="same instrument"):
        train_evaluate(train, test, **dict(options, validation_config=incompatible))

    truncated = deepcopy(validation)
    truncated["max_steps"] = 1
    report = train_evaluate(train, test, **dict(options, validation_config=truncated))
    observation = report["selection"]["validation_history"][0]
    assert observation["truncated"] is True and observation["terminated"] is False
    assert observation["last_observed_at"] == "2025-01-12T00:00:00+00:00"
    assert report["input_tape_intervals"]["validation"]["end"] == "2025-01-13T00:00:00+00:00"


def test_multi_seed_trials_are_frozen_bounded_and_cli_accessible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("gymnasium", reason="install the optional rl extra")
    import subprocess
    import sys
    from copy import deepcopy
    from datetime import UTC, datetime, timedelta
    from decimal import Decimal

    from vietquant.rl import tabular_q

    root = Path(__file__).resolve().parents[1]
    fixture = root / "examples/synthetic_training.json"
    scenario = json.loads(fixture.read_text())
    train, validation, test = (scenario[name] for name in ("train", "validation", "test"))
    seeds = [7, 0, 1]
    options = {"seeds": seeds, "episodes": scenario["episodes"], "validation_config": validation}
    result = tabular_q.train_evaluate_many(train, test, **options)
    assert result == tabular_q.train_evaluate_many(train, test, **options)
    assert [row["seed"] for row in result["trials"]] == seeds
    assert result["summary"]["trial_count"] == len(seeds)
    pnl = [Decimal(row["evaluation"]["economic_pnl_exact"]) for row in result["trials"]]
    assert Decimal(result["summary"]["test_economic_pnl_min"]) == min(pnl)
    assert Decimal(result["summary"]["test_economic_pnl_max"]) == max(pnl)
    assert sum(
        result["summary"][name]
        for name in ("positive_test_count", "zero_test_count", "negative_test_count")
    ) == len(seeds)
    for trial in result["trials"]:
        single = tabular_q.train_evaluate(
            train,
            test,
            validation_config=validation,
            episodes=scenario["episodes"],
            seed=trial["seed"],
        )
        assert trial["selection"] == single["selection"]
        assert trial["training_last"] == single["training_last"]
        assert trial["evaluation"] == single["evaluation"]
    changed_test = deepcopy(test)
    changed_test["quotes"][-1]["price"] = "50"
    changed = tabular_q.train_evaluate_many(train, changed_test, **options)
    assert [row["selection"] for row in changed["trials"]] == [
        row["selection"] for row in result["trials"]
    ]
    assert [row["training_last"] for row in changed["trials"]] == [
        row["training_last"] for row in result["trials"]
    ]
    assert changed["trials"][0]["evaluation"]["economic_pnl_exact"] != pnl[0].to_eng_string()

    fits = []
    original_fit = tabular_q._fit_q
    original_episode = tabular_q._run_episode

    def fit_spy(*args, **kwargs):
        value = original_fit(*args, **kwargs)
        fits.append(kwargs["seed"])
        return value

    def episode_spy(factory, *args, **kwargs):
        environment = factory()
        try:
            _, info = environment.reset()
            if info["at"] == "2025-02-01T00:00:00+00:00":
                assert fits == seeds
        finally:
            environment.close()
        return original_episode(factory, *args, **kwargs)

    monkeypatch.setattr(tabular_q, "_fit_q", fit_spy)
    monkeypatch.setattr(tabular_q, "_run_episode", episode_spy)
    assert tabular_q.train_evaluate_many(train, test, **options) == result
    for invalid in ([], [7, 7], [True], [2**32], ["7"], list(range(33))):
        with pytest.raises(ValueError, match="seeds"):
            tabular_q.train_evaluate_many(train, test, seeds=invalid, episodes=1)
    assert fits == seeds

    long_train = deepcopy(train)
    long_train["quotes"] = []
    for day in range(20):
        stamp = (datetime(2025, 1, 1, tzinfo=UTC) + timedelta(days=day)).isoformat()
        long_train["quotes"].append(
            {
                "at": stamp,
                "effective_at": stamp,
                "available_at": stamp,
                "ingested_at": stamp,
                "price": "100",
            }
        )
    with pytest.raises(ValueError, match="work limit"):
        tabular_q.train_evaluate_many(long_train, test, seeds=list(range(32)), episodes=1000)
    assert fits == seeds
    first = datetime(2025, 1, 1, tzinfo=UTC)
    sessions = [
        [
            (first + timedelta(minutes=2 * i)).isoformat(),
            (first + timedelta(minutes=2 * i + 1)).isoformat(),
        ]
        for i in range(6000)
    ]
    profiled = deepcopy(scenario)
    for name in ("train", "validation", "test"):
        profiled[name]["profile"] = {
            "name": "synthetic",
            "version": "1",
            "coverage_start": first.isoformat(),
            "coverage_end": "2025-03-01T00:00:00Z",
            "sessions": sessions,
        }
    with pytest.raises(ValueError, match="profile replay work limit"):
        tabular_q.train_evaluate_many(
            profiled["train"],
            profiled["test"],
            validation_config=profiled["validation"],
            seeds=seeds,
            episodes=8,
        )
    assert fits == seeds

    monkeypatch.setattr(tabular_q, "_fit_q", original_fit)
    monkeypatch.setattr(tabular_q, "_run_episode", original_episode)
    single_seed = tabular_q.train_evaluate_many(train, test, seeds=[7], episodes=1)
    assert len(single_seed["trials"]) == 1 and "selection" not in single_seed["trials"][0]
    assert any("no validation" in warning for warning in single_seed["warnings"])
    bounded_profile = {
        "name": "synthetic",
        "version": "1",
        "sessions": None,
        "coverage_start": "2025-01-01T00:00:00Z",
        "coverage_end": "2025-03-01T00:00:00Z",
    }
    for name in ("train", "validation", "test"):
        profiled[name]["profile"] = bounded_profile
    profiled_report = tabular_q.train_evaluate_many(
        profiled["train"],
        profiled["test"],
        validation_config=profiled["validation"],
        seeds=[0, 1],
        episodes=1,
    )
    assert set(profiled_report["profiles"]) == {"train", "validation", "test"}
    assert all(profile["name"] == "synthetic" for profile in profiled_report["profiles"].values())
    run = subprocess.run(
        [sys.executable, "-m", "vietquant", "train-q", str(fixture), "--seeds", "7,0,1"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(run.stdout) == result
    for bad_seeds in ("7,7", "7,,1", "01", "-1"):
        bad = subprocess.run(
            [sys.executable, "-m", "vietquant", "train-q", str(fixture), "--seeds", bad_seeds],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert bad.returncode == 2 and not bad.stdout
    malformed = deepcopy(scenario)
    malformed["seed"] = "not-a-seed"
    bad_path = tmp_path / "bad-seed.json"
    bad_path.write_text(json.dumps(malformed))
    bad = subprocess.run(
        [sys.executable, "-m", "vietquant", "train-q", str(bad_path), "--seeds", "0,1"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2 and not bad.stdout


def test_profile_mask_and_train_test_profile_assumptions() -> None:
    pytest.importorskip("gymnasium", reason="install the optional rl extra")
    from vietquant.rl.gym import QuoteGymEnv
    from vietquant.rl.tabular_q import train_evaluate

    root = Path(__file__).resolve().parents[1]
    episode = json.loads((root / "examples/synthetic_episode.json").read_text())
    profile = {
        "name": "synthetic",
        "version": "1",
        "sessions": None,
        "coverage_start": "2025-01-01T00:00:00Z",
        "coverage_end": "2025-03-01T00:00:00Z",
        "tick_size": "5",
        "lot_size": "1",
    }
    config = {key: value for key, value in episode.items() if key != "actions"}
    config["profile"] = profile
    config["quotes"][0]["price"] = "101"
    env = QuoteGymEnv(config)
    _, info = env.reset()
    assert info["action_mask"].tolist() == [1, 0, 0]
    _, _, _, _, info = env.step(1)
    assert info["action_accepted"] is False and info["effective_action"] == "hold"
    assert info["refusal"] == "profile_constraint"
    env.close()

    scenario = json.loads((root / "examples/synthetic_training.json").read_text())
    scenario["train"]["profile"] = dict(profile, tick_size="1")
    scenario["test"]["profile"] = dict(profile, tick_size="1.00")
    result = train_evaluate(scenario["train"], scenario["test"], episodes=2)
    assert result["profiles"]["test"]["tick_size"] == "1.00"
    scenario["test"]["profile"]["lot_size"] = "3"
    with pytest.raises(ValueError, match="matching profiles"):
        train_evaluate(scenario["train"], scenario["test"], episodes=2)
    scenario["test"]["profile"]["lot_size"] = "1"
    scenario["train"]["slippage"] = "0.5"
    with pytest.raises(ValueError, match="same slippage"):
        train_evaluate(scenario["train"], scenario["test"], episodes=2)
    scenario["test"]["slippage"] = "0.50"
    assert (
        train_evaluate(scenario["train"], scenario["test"], episodes=2)["config"][
            "absolute_adverse_slippage"
        ]
        == "0.5"
    )

    config.pop("profile")
    config["quotes"][0]["price"] = "100"
    config["slippage"] = "110"
    env = QuoteGymEnv(config)
    env.reset()
    env.step(1)
    _, _, _, _, refusal = env.step(2)
    assert refusal["action_accepted"] is False
    assert refusal["refusal"] == "invalid_fill_price"
    env.close()


def test_gym_hold_precision_refusal_and_atomic_step(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("gymnasium", reason="install the optional rl extra")
    from vietquant.rl.gym import QuoteGymEnv
    from vietquant.sim.stream import QuoteTapeEnvironment, SimulationError

    def quote(at: str, price: str) -> dict[str, str]:
        return {"at": at, "effective_at": at, "available_at": at, "ingested_at": at, "price": price}

    config = {
        "initial_cash": "1000",
        "currency": "SYN",
        "instrument": "synthetic",
        "quantity": "999999999999999999e12",
        "fee": "0.000000000001",
        "quotes": [
            quote("2025-01-01T09:00:00Z", "1"),
            quote("2025-01-01T10:00:00Z", "999999999999999999e12"),
            quote("2025-01-01T11:00:00Z", "1"),
        ],
    }
    env = QuoteGymEnv(config)
    env.reset()
    observation, _, terminated, truncated, info = env.step(0)
    assert not terminated and not truncated
    assert info["action_mask"].tolist() == [1, 0, 0]
    assert observation[0] > 1
    _, _, terminated, _, info = env.step(1)
    assert terminated and not info["action_accepted"]
    assert info["refusal"] == "arithmetic_exceeds_supported_precision"
    env.close()

    env = QuoteGymEnv(config)
    initial, _ = env.reset()
    original = QuoteTapeEnvironment.action_mask

    def fail_next_mask(tape: QuoteTapeEnvironment):
        if tape._index == 1:
            raise SimulationError("synthetic observation failure")
        return original(tape)

    monkeypatch.setattr(QuoteTapeEnvironment, "action_mask", fail_next_mask)
    with pytest.raises(SimulationError, match="synthetic observation failure"):
        env.step(0)
    assert env._environment._index == 0
    assert env._current["price"] == str(int(initial[0]))
    monkeypatch.setattr(QuoteTapeEnvironment, "action_mask", original)
    _, _, terminated, _, _ = env.step(0)
    assert not terminated and env._environment._index == 1
    env.close()

    episode = json.loads(
        (Path(__file__).resolve().parents[1] / "examples/synthetic_episode.json").read_text()
    )
    trade_env = QuoteGymEnv({key: value for key, value in episode.items() if key != "actions"})
    initial, _ = trade_env.reset()
    core_before = trade_env._environment._snapshot_state()
    monkeypatch.setattr(QuoteTapeEnvironment, "action_mask", fail_next_mask)
    with pytest.raises(SimulationError, match="synthetic observation failure"):
        trade_env.step(1)
    assert trade_env._environment._snapshot_state() == core_before
    assert trade_env._current["cash"] == "1000" and initial.tolist() == [100.0, 1000.0, 0.0]
    monkeypatch.setattr(QuoteTapeEnvironment, "action_mask", original)
    _, reward, _, _, info = trade_env.step(1)
    assert reward == 19 and info["action_accepted"]
    before_reset = trade_env._environment._snapshot_state()

    def fail_reset_mask(tape: QuoteTapeEnvironment):
        if tape._index == 0:
            raise SimulationError("synthetic reset failure")
        return original(tape)

    monkeypatch.setattr(QuoteTapeEnvironment, "action_mask", fail_reset_mask)
    with pytest.raises(SimulationError, match="synthetic reset failure"):
        trade_env.reset(seed=7)
    assert trade_env._environment._snapshot_state() == before_reset
    assert trade_env._current["cash"] == "799"
    monkeypatch.setattr(QuoteTapeEnvironment, "action_mask", original)
    _, _, terminated, _, _ = trade_env.step(2)
    assert terminated
    trade_env.close()

    overflow = QuoteGymEnv(
        {
            **config,
            "initial_cash": "999999999999999999e12",
            "fee": "0.000000000001",
            "quotes": [
                quote("2025-01-01T09:00:00Z", "0.000000000001"),
                quote("2025-01-01T10:00:00Z", "999999999999999999e12"),
            ],
        }
    )
    overflow.reset()
    snapshot = overflow._environment._snapshot_state()
    with pytest.raises(SimulationError, match="episode arithmetic"):
        overflow.step(1)
    assert overflow._environment._snapshot_state() == snapshot
    assert overflow.step(0)[2] is True
    overflow.close()


def test_training_reports_missing_constraints_for_each_tape() -> None:
    pytest.importorskip("gymnasium", reason="install the optional rl extra")
    from copy import deepcopy

    from vietquant.rl.tabular_q import train_evaluate

    root = Path(__file__).resolve().parents[1]
    scenario = json.loads((root / "examples/synthetic_training.json").read_text())

    def run() -> dict:
        return train_evaluate(
            scenario["train"],
            scenario["test"],
            validation_config=scenario["validation"],
            episodes=2,
        )

    warnings = run()["warnings"]
    for name in ("train", "validation", "test"):
        assert any(name in item and "session and coverage not checked" in item for item in warnings)
        assert any(name in item and "lot_size" in item for item in warnings)
        assert any(name in item and "tick_size" in item for item in warnings)
    profile = {
        "name": "synthetic",
        "version": "1",
        "sessions": None,
        "coverage_start": "2025-01-01T00:00:00Z",
        "coverage_end": "2025-03-01T00:00:00Z",
    }
    for name in ("train", "validation", "test"):
        scenario[name]["profile"] = deepcopy(profile)
    warnings = run()["warnings"]
    for name in ("train", "validation", "test"):
        assert any(name in item and "lot_size" in item for item in warnings)
        assert any(name in item and "tick_size" in item for item in warnings)
        assert not any(
            name in item and "session and coverage not checked" in item for item in warnings
        )


def test_training_limits_repeated_profile_work() -> None:
    pytest.importorskip("gymnasium", reason="install the optional rl extra")
    from datetime import UTC, datetime, timedelta

    from vietquant.rl.tabular_q import train_evaluate

    root = Path(__file__).resolve().parents[1]
    scenario = json.loads((root / "examples/synthetic_training.json").read_text())
    first = datetime(2025, 1, 1, tzinfo=UTC)
    sessions = [
        [
            (first + timedelta(minutes=i * 2)).isoformat(),
            (first + timedelta(minutes=i * 2 + 1)).isoformat(),
        ]
        for i in range(6000)
    ]
    profile = {
        "name": "synthetic",
        "version": "1",
        "coverage_start": first.isoformat(),
        "coverage_end": "2025-03-01T00:00:00Z",
        "sessions": sessions,
    }
    for tape in ("train", "validation", "test"):
        scenario[tape]["profile"] = profile
    with pytest.raises(ValueError, match="work limit"):
        train_evaluate(
            scenario["train"],
            scenario["test"],
            validation_config=scenario["validation"],
            episodes=100,
        )
    from vietquant.sim.quote_backtest import cost_sensitivity

    backtest = json.loads((root / "examples/synthetic_backtest.json").read_text())
    backtest["profile"] = profile
    cost = {"fee": "1", "slippage": "0"}
    assert len(cost_sensitivity({"scenario": backtest, "costs": [cost]})["cases"]) == 1
    with pytest.raises(ValueError, match="profile replay work limit"):
        cost_sensitivity({"scenario": backtest, "costs": [cost] * 16})
    from vietquant.rl.gym import QuoteGymEnv

    long_tape = dict(scenario["train"])
    start = datetime(2025, 1, 1, tzinfo=UTC)
    long_tape["quotes"] = []
    for index in range(100):
        at = (start + timedelta(minutes=index)).isoformat()
        long_tape["quotes"].append(
            {"at": at, "effective_at": at, "available_at": at, "ingested_at": at, "price": "100"}
        )
    with pytest.raises(ValueError, match="episode profile replay work limit"):
        QuoteGymEnv(long_tape)
